//! Parallel multi-trace `diff_seq_kl_batch` sharing immutable `Ref`/`Cand` `PreparedOperands`
//! and `--ref-cache` across trace workers (`std::thread::scope`).

use std::sync::atomic::{AtomicUsize, Ordering};

use larql_vindex::format::vindex3::opplan::exec::controls::with_sim_bf16_residual;
use serde::Serialize;

use super::diff_seq_kl::{diff_seq_kl_with_resolved, DiffSeqKlReport, SeqKlFlipDla, SeqKlTeacher};
use super::diff_trace_divergence::aggregate_divergence_culprits;
use super::prefix_plan::plan_prefix_trie_order;
use super::ref_overlay::{
    best_cand_resume_dirty_layer, first_dirty_layer_between, resolve_diff_baseline,
    CompareBaseline,
};
use super::{encode_raw_prompt, prepared_operands_for_session};
use crate::ast::{CaptureLayers, DlaTarget};
use crate::error::LqlError;
use crate::executor::Session;

/// One trace item inside [`DiffSeqKlBatchOptions`].
#[derive(Debug, Clone)]
pub struct SeqKlBatchItem {
    pub id: String,
    pub prompt: String,
    pub start_pos: Option<isize>,
    pub end_pos: Option<isize>,
}

/// Options controlling [`Session::diff_seq_kl_batch`].
#[derive(Debug, Clone)]
pub struct DiffSeqKlBatchOptions {
    pub items: Vec<SeqKlBatchItem>,
    pub teacher_side: SeqKlTeacher,
    pub top_k: usize,
    pub top_tokens: usize,
    pub buckets: usize,
    pub include_per_token: bool,
    /// Number of concurrent trace workers (`1` = sequential, `2..=8` = parallel over shared Ref/Cand).
    pub workers: usize,
    /// Baseline to compare Candidate against (`Ref` default, `ResumeRef`, or `Base`).
    pub compare_against: CompareBaseline,
}

impl Default for DiffSeqKlBatchOptions {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            teacher_side: SeqKlTeacher::Reference,
            top_k: 3,
            top_tokens: 3,
            buckets: 4,
            include_per_token: false,
            workers: 2,
            compare_against: CompareBaseline::Ref,
        }
    }
}

/// One trace result entry inside [`DiffSeqKlBatchReport`].
#[derive(Debug, Clone, Serialize)]
pub struct DiffSeqKlBatchEntry {
    pub id: String,
    pub report: DiffSeqKlReport,
}

/// Aggregated output of [`Session::diff_seq_kl_batch`].
#[derive(Debug, Clone, Serialize)]
pub struct DiffSeqKlBatchReport {
    pub items_scored: usize,
    pub workers_used: usize,
    pub total_positions: usize,
    pub mean_kl_weighted: f64,
    pub max_kl: f64,
    pub top1_agreement: f32,
    pub total_top1_flips: usize,
    pub total_borderline_flips: usize,
    pub max_abs_logit_diff: f32,
    pub p99_abs_logit_diff: f32,
    pub total_bf16_ulp_exceed: usize,
    pub max_margin_erosion: f32,
    pub ref_ram_hits: usize,
    pub ref_disk_hits: usize,
    pub results: Vec<DiffSeqKlBatchEntry>,
    pub elapsed_ms: f64,
}

impl super::V3ReadOnlyView<'_> {
    /// Thread-safe (`Sync`) `diff_seq_kl` over a read-only VINDEX3 view with configurable
    /// comparison baseline (`Ref` | `ResumeRef` | `Base`).
    #[allow(clippy::too_many_arguments)]
    pub fn diff_seq_kl_with_baseline(
        &self,
        prompt: &str,
        start_pos: Option<isize>,
        end_pos: Option<isize>,
        teacher_side: SeqKlTeacher,
        top_k: usize,
        top_tokens: usize,
        buckets: usize,
        include_per_token: bool,
        compare_against: CompareBaseline,
    ) -> Result<DiffSeqKlReport, LqlError> {
        self.diff_seq_kl_with_options(
            prompt,
            start_pos,
            end_pos,
            teacher_side,
            top_k,
            top_tokens,
            buckets,
            include_per_token,
            compare_against,
            0,
            None,
            None,
            None,
            None,
        )
    }

    /// Thread-safe (`Sync`) `diff_seq_kl` with configurable baseline AND optional automatic
    /// `DIFF DLA (Cand - Ref)` on the top `dla_top_k_flips` argmax-flipped positions (`KL_WITH_DLA`).
    #[allow(clippy::too_many_arguments)]
    pub fn diff_seq_kl_with_options(
        &self,
        prompt: &str,
        start_pos: Option<isize>,
        end_pos: Option<isize>,
        teacher_side: SeqKlTeacher,
        top_k: usize,
        top_tokens: usize,
        buckets: usize,
        include_per_token: bool,
        compare_against: CompareBaseline,
        dla_top_k_flips: usize,
        dla_layers: Option<&CaptureLayers>,
        dla_top_columns: Option<u32>,
        dla_top_heads: Option<u32>,
        dla_top_channels: Option<u32>,
    ) -> Result<DiffSeqKlReport, LqlError> {
        let (runtime, tokenizer, overlay, bos_token, prepared_cache) = (
            self.runtime,
            self.tokenizer,
            self.overlay,
            self.bos_token,
            self.prepared_cache,
        );
        let ref_state = resolve_diff_baseline(runtime, prepared_cache, compare_against)?;
        let (cand_ops, cand_overrides, cand_key) =
            prepared_operands_for_session(runtime, overlay, prepared_cache)?;
        let soft_prompt = prepared_cache.soft_prompt();
        let dirty_layer = if soft_prompt.is_some() {
            None
        } else {
            first_dirty_layer_between(
                runtime,
                &cand_ops,
                cand_overrides.as_ref(),
                cand_key.as_ref(),
                &ref_state,
            )
        };
        let cand_dirty_layer = if soft_prompt.is_some() {
            None
        } else {
            best_cand_resume_dirty_layer(
                runtime,
                prepared_cache,
                &cand_ops,
                cand_overrides.as_ref(),
                cand_key.as_ref(),
                &ref_state,
            )
        };
        let t0 = std::time::Instant::now();
        let mut rep = with_sim_bf16_residual(self.sim_bf16, || {
            diff_seq_kl_with_resolved(
                runtime,
                tokenizer,
                bos_token,
                prepared_cache,
                &ref_state,
                &cand_ops,
                cand_key.as_ref(),
                soft_prompt.as_deref(),
                dirty_layer,
                cand_dirty_layer,
                prompt,
                start_pos,
                end_pos,
                teacher_side,
                top_k,
                top_tokens,
                buckets,
                include_per_token,
                true,
            )
        })?;
        if dla_top_k_flips > 0 && !rep.flipped_candidates.is_empty() {
            let mut ranked = rep.flipped_candidates.clone();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            ranked.truncate(dla_top_k_flips);
            let mut flip_dlas = Vec::with_capacity(ranked.len());
            for (pos, kl, ref_tok, cand_tok) in ranked {
                let prefix_ids = rep.prompt_ids[..=pos].to_vec();
                let dla = self.diff_dla_against_ref_state_ids(
                    &ref_state,
                    prefix_ids,
                    DlaTarget::Id(cand_tok),
                    DlaTarget::Id(ref_tok),
                    dla_layers,
                    dla_top_columns.or(Some(16)),
                    dla_top_heads.or(Some(16)),
                    dla_top_channels.or(Some(8)),
                    None,
                )?;
                let tok_str = tokenizer
                    .decode(&[rep.prompt_ids[pos]], false)
                    .unwrap_or_default();
                flip_dlas.push(SeqKlFlipDla {
                    pos,
                    token: tok_str,
                    kl,
                    ref_token_id: ref_tok,
                    ref_token: dla.target_b.clone(),
                    cand_token_id: cand_tok,
                    cand_token: dla.target_a.clone(),
                    dla,
                });
            }
            let dla_refs: Vec<&super::DlaDiffReport> = flip_dlas.iter().map(|f| &f.dla).collect();
            rep.flip_culprits = Some(aggregate_divergence_culprits(&dla_refs, 16));
            rep.flip_dlas = flip_dlas;
            rep.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        }
        Ok(rep)
    }
}

impl Session {
    /// Profile full-sequence per-token teacher–student divergence (`KL(P_teacher || P_student)`,
    /// `reverse_kl`, `JSD`, `exact_top1_flip_count`, `margin_erosion`, positional buckets, and
    /// top-`k` competing-token breakdowns) in ONE forward pass per side + batched `lm_head`.
    #[allow(clippy::too_many_arguments)]
    pub fn diff_seq_kl(
        &self,
        prompt: &str,
        start_pos: Option<isize>,
        end_pos: Option<isize>,
        teacher_side: SeqKlTeacher,
        top_k: usize,
        top_tokens: usize,
        buckets: usize,
        include_per_token: bool,
    ) -> Result<DiffSeqKlReport, LqlError> {
        self.diff_seq_kl_with_baseline(
            prompt,
            start_pos,
            end_pos,
            teacher_side,
            top_k,
            top_tokens,
            buckets,
            include_per_token,
            CompareBaseline::Ref,
        )
    }

    /// Same as [`Session::diff_seq_kl`] with explicit comparison baseline and optional
    /// `dla_top_k_flips` (`KL_WITH_DLA`).
    #[allow(clippy::too_many_arguments)]
    pub fn diff_seq_kl_with_options(
        &self,
        prompt: &str,
        start_pos: Option<isize>,
        end_pos: Option<isize>,
        teacher_side: SeqKlTeacher,
        top_k: usize,
        top_tokens: usize,
        buckets: usize,
        include_per_token: bool,
        compare_against: CompareBaseline,
        dla_top_k_flips: usize,
        dla_layers: Option<&CaptureLayers>,
        dla_top_columns: Option<u32>,
        dla_top_heads: Option<u32>,
        dla_top_channels: Option<u32>,
    ) -> Result<DiffSeqKlReport, LqlError> {
        self.v3_read_only_raw("DIFF SEQ KL")?
            .diff_seq_kl_with_options(
                prompt,
                start_pos,
                end_pos,
                teacher_side,
                top_k,
                top_tokens,
                buckets,
                include_per_token,
                compare_against,
                dla_top_k_flips,
                dla_layers,
                dla_top_columns,
                dla_top_heads,
                dla_top_channels,
            )
    }

    /// Same as [`Session::diff_seq_kl`] with explicit comparison baseline (`Ref`, `ResumeRef`, `Base`).
    #[allow(clippy::too_many_arguments)]
    pub fn diff_seq_kl_with_baseline(
        &self,
        prompt: &str,
        start_pos: Option<isize>,
        end_pos: Option<isize>,
        teacher_side: SeqKlTeacher,
        top_k: usize,
        top_tokens: usize,
        buckets: usize,
        include_per_token: bool,
        compare_against: CompareBaseline,
    ) -> Result<DiffSeqKlReport, LqlError> {
        self.v3_read_only_raw("DIFF SEQ KL")?
            .diff_seq_kl_with_baseline(
                prompt,
                start_pos,
                end_pos,
                teacher_side,
                top_k,
                top_tokens,
                buckets,
                include_per_token,
                compare_against,
            )
    }

    /// Score a batch of traces with `diff_seq_kl` sharing the immutable `Ref` + `Cand`
    /// `PreparedOperands`, prefix-trie KV snapshots (partitioned by independent top-level
    /// subtrees), and RAM/disk caches across `opts.workers` threads.
    pub fn diff_seq_kl_batch(
        &self,
        opts: &DiffSeqKlBatchOptions,
    ) -> Result<DiffSeqKlBatchReport, LqlError> {
        if opts.items.is_empty() {
            return Err(LqlError::Execution(
                "diff_seq_kl_batch requires at least one trace item".into(),
            ));
        }
        let start = std::time::Instant::now();
        let n = opts.items.len();

        let (runtime, tokenizer, overlay, bos_token, prepared_cache) =
            self.v3_text_program("DIFF SEQ KL BATCH")?;
        let ref_state = resolve_diff_baseline(runtime, prepared_cache, opts.compare_against)?;
        let (cand_ops, cand_overrides, cand_key) =
            prepared_operands_for_session(runtime, overlay, prepared_cache)?;
        let soft_prompt = prepared_cache.soft_prompt();
        let dirty_layer = if soft_prompt.is_some() {
            None
        } else {
            first_dirty_layer_between(
                runtime,
                &cand_ops,
                cand_overrides.as_ref(),
                cand_key.as_ref(),
                &ref_state,
            )
        };
        let cand_dirty_layer = if soft_prompt.is_some() {
            None
        } else {
            best_cand_resume_dirty_layer(
                runtime,
                prepared_cache,
                &cand_ops,
                cand_overrides.as_ref(),
                cand_key.as_ref(),
                &ref_state,
            )
        };

        // Plan prefix-trie order and partition into independent top-level subtrees so
        // system-prompt / shared-context KV reuse works cleanly even with `workers > 1`!
        let mut token_seqs = Vec::with_capacity(n);
        for it in &opts.items {
            token_seqs.push(encode_raw_prompt(tokenizer, &it.prompt, bos_token)?);
        }
        let trie = plan_prefix_trie_order(&token_seqs);
        let splits: Vec<Vec<u32>> = trie.shared_prefixes.into_iter().map(|(p, _)| p).collect();
        let _splits_guard = (!splits.is_empty())
            .then(|| prepared_cache.prefix().set_planned_splits_guard(splits));
        let subtrees = trie.subtrees;
        let workers = opts.workers.clamp(1, subtrees.len().clamp(1, 8));

        let sim_bf16 = self.sim_bf16;
        let run_one = |it: &SeqKlBatchItem| -> Result<DiffSeqKlReport, LqlError> {
            with_sim_bf16_residual(sim_bf16, || {
                diff_seq_kl_with_resolved(
                    runtime,
                    tokenizer,
                    bos_token,
                    prepared_cache,
                    &ref_state,
                    &cand_ops,
                    cand_key.as_ref(),
                    soft_prompt.as_deref(),
                    dirty_layer,
                    cand_dirty_layer,
                    &it.prompt,
                    it.start_pos,
                    it.end_pos,
                    opts.teacher_side,
                    opts.top_k,
                    opts.top_tokens,
                    opts.buckets,
                    opts.include_per_token,
                    true,
                )
            })
        };

        let reports_res: Result<Vec<DiffSeqKlReport>, LqlError> =
            if workers <= 1 || subtrees.len() <= 1 {
                let mut ordered: Vec<Option<DiffSeqKlReport>> = vec![None; n];
                let mut err: Option<LqlError> = None;
                for idx in trie.execution_order {
                    match run_one(&opts.items[idx]) {
                        Ok(rep) => ordered[idx] = Some(rep),
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                match err {
                    Some(e) => Err(e),
                    None => Ok(ordered
                        .into_iter()
                        .map(|r| r.expect("populated KL report"))
                        .collect()),
                }
            } else {
                let next_st = AtomicUsize::new(0);
                let slots: Vec<std::sync::Mutex<Option<Result<DiffSeqKlReport, LqlError>>>> =
                    (0..n).map(|_| std::sync::Mutex::new(None)).collect();
                std::thread::scope(|scope| {
                    for _ in 0..workers {
                        let next_ref = &next_st;
                        let st_ref = &subtrees;
                        let slots_ref = &slots;
                        let run_ref = &run_one;
                        scope.spawn(move || loop {
                            let si = next_ref.fetch_add(1, Ordering::Relaxed);
                            if si >= st_ref.len() {
                                break;
                            }
                            // Execute each subtree strictly sequentially so intra-subtree LCP
                            // snapshots warm before sibling traces arrive.
                            for &i in &st_ref[si] {
                                let res = run_ref(&opts.items[i]);
                                *slots_ref[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                            }
                        });
                    }
                });
                let mut out = Vec::with_capacity(n);
                for slot in slots {
                    let res = slot
                        .into_inner()
                        .unwrap_or_else(|e| e.into_inner())
                        .ok_or_else(|| {
                            LqlError::Execution("diff_seq_kl_batch missing worker result".into())
                        })?;
                    out.push(res?);
                }
                Ok(out)
            };
        drop(_splits_guard);
        let reports = reports_res?;

        let mut total_positions = 0usize;
        let mut kl_weighted_sum = 0.0f64;
        let mut max_kl = 0.0f64;
        let mut total_flips = 0usize;
        let mut total_bflips = 0usize;
        let mut max_abs_ld = 0.0f32;
        let mut pooled_abs_diffs: Vec<f32> = Vec::new();
        let mut total_ulp_exceed = 0usize;
        let mut max_eros = f32::NEG_INFINITY;
        let mut ram_hits = 0usize;
        let mut disk_hits = 0usize;
        let mut results = Vec::with_capacity(n);

        for (it, rep) in opts.items.iter().zip(reports) {
            total_positions += rep.positions_scored;
            kl_weighted_sum += rep.mean_kl * rep.positions_scored as f64;
            if rep.max_kl > max_kl {
                max_kl = rep.max_kl;
            }
            total_flips += rep.exact_top1_flip_count;
            total_bflips += rep.borderline_flip_count;
            if rep.max_abs_logit_diff > max_abs_ld {
                max_abs_ld = rep.max_abs_logit_diff;
            }
            pooled_abs_diffs.extend_from_slice(&rep.pos_max_abs_logit_diffs);
            total_ulp_exceed += rep.bf16_ulp_exceed_count;
            if rep.max_margin_erosion > max_eros {
                max_eros = rep.max_margin_erosion;
            }
            match rep.ref_cache_tier {
                "ram" => ram_hits += 1,
                "disk" => disk_hits += 1,
                _ => {}
            }
            results.push(DiffSeqKlBatchEntry {
                id: it.id.clone(),
                report: rep,
            });
        }

        let mean_kl_weighted = if total_positions > 0 {
            kl_weighted_sum / total_positions as f64
        } else {
            0.0
        };
        let top1_agreement = if total_positions > 0 {
            (total_positions - total_flips) as f32 / total_positions as f32
        } else {
            1.0
        };
        if !max_eros.is_finite() {
            max_eros = 0.0;
        }

        let pooled_p99_ld = if pooled_abs_diffs.is_empty() {
            0.0
        } else {
            pooled_abs_diffs.sort_by(|a, b| a.total_cmp(b));
            let idx = ((pooled_abs_diffs.len().saturating_sub(1)) as f64 * 0.99).round() as usize;
            pooled_abs_diffs[idx.min(pooled_abs_diffs.len() - 1)]
        };

        Ok(DiffSeqKlBatchReport {
            items_scored: n,
            workers_used: workers,
            total_positions,
            mean_kl_weighted,
            max_kl,
            top1_agreement,
            total_top1_flips: total_flips,
            total_borderline_flips: total_bflips,
            max_abs_logit_diff: max_abs_ld,
            p99_abs_logit_diff: pooled_p99_ld,
            total_bf16_ulp_exceed: total_ulp_exceed,
            max_margin_erosion: max_eros,
            ref_ram_hits: ram_hits,
            ref_disk_hits: disk_hits,
            results,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}
