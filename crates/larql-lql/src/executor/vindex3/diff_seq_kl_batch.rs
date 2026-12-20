//! Parallel multi-trace `diff_seq_kl_batch` sharing immutable `Ref`/`Cand` `PreparedOperands`
//! and `--ref-cache` across trace workers (`std::thread::scope`).

use std::sync::atomic::{AtomicUsize, Ordering};

use larql_vindex::format::vindex3::opplan::exec::controls::with_sim_bf16_residual;
use serde::Serialize;

use super::diff_seq_kl::{diff_seq_kl_with_resolved, DiffSeqKlReport, SeqKlTeacher};
use super::prepared_operands_for_session;
use super::ref_overlay::{
    best_cand_resume_dirty_layer, first_dirty_layer_between, resolve_diff_ref,
};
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
        let (runtime, tokenizer, overlay, bos_token, prepared_cache) =
            self.v3_text_program("DIFF SEQ KL")?;
        let ref_state = resolve_diff_ref(runtime, prepared_cache)?;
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
        with_sim_bf16_residual(self.sim_bf16, || {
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
        })
    }

    /// Score a batch of traces with `diff_seq_kl` sharing the immutable `Ref` + `Cand`
    /// `PreparedOperands` and RAM/disk caches across `opts.workers` threads.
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
        let workers = opts.workers.clamp(1, n.min(8));

        let (runtime, tokenizer, overlay, bos_token, prepared_cache) =
            self.v3_text_program("DIFF SEQ KL BATCH")?;
        let ref_state = resolve_diff_ref(runtime, prepared_cache)?;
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
                    workers == 1,
                )
            })
        };

        let reports: Vec<DiffSeqKlReport> = if workers == 1 {
            opts.items
                .iter()
                .map(run_one)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            let next_idx = AtomicUsize::new(0);
            let slots: Vec<std::sync::Mutex<Option<Result<DiffSeqKlReport, LqlError>>>> =
                (0..n).map(|_| std::sync::Mutex::new(None)).collect();
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    let next_ref = &next_idx;
                    let slots_ref = &slots;
                    let run_ref = &run_one;
                    scope.spawn(move || loop {
                        let i = next_ref.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        let res = run_ref(&opts.items[i]);
                        *slots_ref[i].lock().unwrap() = Some(res);
                    });
                }
            });
            let mut out = Vec::with_capacity(n);
            for slot in slots {
                let res = slot.into_inner().unwrap().ok_or_else(|| {
                    LqlError::Execution("diff_seq_kl_batch missing worker result".into())
                })?;
                out.push(res?);
            }
            out
        };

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
