//! Full-sequence teacher–student divergence profiler (`diff_seq_kl`).
//!
//! Runs ONE forward pass per side (reusing RAM `Ref` logits, disk-persisted `Ref` final-normed
//! states, cached frozen-prefix layer checkpoints for `first_dirty_layer` resume, and shared
//! KV/conv prefixes), projects every position in `[start_pos..end_pos]` through `lm_head` via
//! weight-stationary batched GEMM (`head_over_normed_many`), and reports 6+ decimal `KL`,
//! `reverse_kl`, `JSD`, `exact_top1_flip_count`, `borderline_flip_count`, `margin_erosion`,
//! positional buckets, and top-`k` competing-token breakdowns.

use larql_inference::vindex3::PlaneEvent;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_embeds, prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest,
    Plane, ResumePoint,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::diff_seq_kl_math::{
    build_buckets, compute_pos_divergence, decode_competing, MarginErosionEntry, RawPosStats,
    DEFAULT_BORDERLINE_MARGIN,
};
use super::ref_overlay::{first_dirty_layer_between, resolve_diff_ref};
use super::{
    encode_raw_prompt, prefix_cache, prepared_operands_for_session, v3_continuation,
    PreparedCacheKey, V3Runtime,
};
use crate::error::LqlError;
use crate::executor::Session;

/// Which side acts as the teacher distribution `P_teacher` in `KL(P_teacher || P_student)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeqKlTeacher {
    /// Active Candidate (e.g. `Champion + sp16` teacher vs `Champion` Reference student).
    Candidate,
    /// Reference (mounted `set_ref_overlay` or untouched Base teacher vs Candidate student).
    Reference,
}

/// One competing vocabulary token at a high-divergence position.
#[derive(Debug, Clone, Serialize)]
pub struct CompetingToken {
    pub token_id: u32,
    pub token: String,
    pub teacher_prob: f32,
    pub student_prob: f32,
    pub logit_diff: f32,
}

/// Per-position teacher–student divergence record.
#[derive(Debug, Clone, Serialize)]
pub struct SeqKlPosition {
    pub pos: usize,
    pub token_id: u32,
    pub token: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_token_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_token: Option<String>,
    /// `KL(P_teacher || P_student)` in nats (full `f64` precision for `1e-6`+ telemetry).
    pub kl: f64,
    /// `KL(P_student || P_teacher)` in nats.
    pub reverse_kl: f64,
    /// Jensen-Shannon divergence `0.5 * (KL(P_t || M) + KL(P_s || M))` in nats (`0..=ln 2`).
    pub jsd: f64,
    pub max_abs_logit_diff: f32,
    pub teacher_top1_id: u32,
    pub teacher_top1: String,
    pub teacher_top1_prob: f32,
    pub student_top1_id: u32,
    pub student_top1: String,
    pub student_top1_prob: f32,
    pub teacher_prob_of_student_top1: f32,
    pub student_prob_of_teacher_top1: f32,
    pub ref_margin: f32,
    pub cand_margin: f32,
    pub margin_erosion: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub competing: Vec<CompetingToken>,
}

/// Segment-level divergence summary across a contiguous span of sequence positions.
#[derive(Debug, Clone, Serialize)]
pub struct SeqKlBucket {
    pub bucket: usize,
    pub start_pos: usize,
    pub end_pos: usize,
    pub count: usize,
    pub mean_kl: f64,
    pub max_kl: f64,
    pub mean_jsd: f64,
}

/// Compact, human-readable top-K token shift entry (`ref_top1_str -> cand_top1_str`).
#[derive(Debug, Clone, Serialize)]
pub struct TopTokenDiff {
    pub pos: usize,
    pub token_str: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_token_str: Option<String>,
    pub kl: f64,
    pub ref_top1_str: String,
    pub ref_top1_prob: f32,
    pub cand_top1_str: String,
    pub cand_top1_prob: f32,
    pub ref_margin: f32,
    pub cand_margin: f32,
    pub margin_erosion: f32,
    pub transition: String,
}

/// Structured output of [`Session::diff_seq_kl`].
#[derive(Debug, Clone, Serialize)]
pub struct DiffSeqKlReport {
    pub prompt_ids: Vec<u32>,
    pub start_pos: usize,
    pub end_pos: usize,
    pub positions_scored: usize,
    pub teacher_side: SeqKlTeacher,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_source: Option<String>,
    pub ref_cached: bool,
    /// Cache tier that satisfied Reference: `"ram"`, `"disk"`, or `"miss"`.
    pub ref_cache_tier: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume_layer: Option<usize>,
    pub mean_kl: f64,
    pub max_kl: f64,
    pub p90_kl: f64,
    pub mean_jsd: f64,
    pub top1_agreement: f32,
    /// Exact count of scored positions where `ref_top1_id != cand_top1_id`.
    pub exact_top1_flip_count: usize,
    /// Count of flips occurring on borderline positions (`ref_margin < 0.3` logits).
    pub borderline_flip_count: usize,
    /// Worst drop in Reference's `top1 - top2` logit margin (`max(ref_margin - cand_margin)`).
    pub max_margin_erosion: f32,
    /// Minimum Candidate signed margin `cand[ref_top1] - max_{j != ref_top1} cand[j]`.
    pub min_cand_margin: f32,
    pub buckets: Vec<SeqKlBucket>,
    /// Compact human-readable top-K token transitions `(pos, token_str, kl, ref_top1_str, cand_top1_str)`.
    pub top_token_diffs: Vec<TopTokenDiff>,
    /// Top-K worst margin-erosion positions (even when argmax did not yet flip).
    pub worst_margin_erosions: Vec<MarginErosionEntry>,
    pub top_divergences: Vec<SeqKlPosition>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_token: Vec<SeqKlPosition>,
    pub elapsed_ms: f64,
}

const LM_HEAD_CHUNK: usize = 32;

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
            prompt,
            start_pos,
            end_pos,
            teacher_side,
            top_k,
            top_tokens,
            buckets,
            include_per_token,
        )
    }
}

/// Core `diff_seq_kl` execution over already-resolved, thread-safe (`Sync`) runtime & operand
/// handles — shared by [`Session::diff_seq_kl`] and parallel [`Session::diff_seq_kl_batch`].
#[allow(clippy::too_many_arguments)]
pub(super) fn diff_seq_kl_with_resolved(
    runtime: &V3Runtime,
    tokenizer: &larql_vindex::tokenizers::Tokenizer,
    bos_token: Option<u32>,
    prepared_cache: &super::PreparedCache,
    ref_state: &super::ref_overlay::DiffRefState,
    cand_ops: &PreparedOperands,
    cand_key: Option<&PreparedCacheKey>,
    soft_prompt: Option<&super::SoftPromptState>,
    dirty_layer: Option<usize>,
    prompt: &str,
    start_pos: Option<isize>,
    end_pos: Option<isize>,
    teacher_side: SeqKlTeacher,
    top_k: usize,
    top_tokens: usize,
    buckets: usize,
    include_per_token: bool,
) -> Result<DiffSeqKlReport, LqlError> {
        let plan = runtime.plan();
        if !plan.residual_topology.is_single_stream() {
            return Err(LqlError::Execution(
                "diff_seq_kl requires a single-stream residual topology".into(),
            ));
        }
        if plan.output.is_none() {
            return Err(LqlError::Execution(
                "diff_seq_kl: component carries no output head".into(),
            ));
        }

        let prompt_ids = encode_raw_prompt(tokenizer, prompt, bos_token)?;
        let seq_len = prompt_ids.len();
        if seq_len == 0 {
            return Err(LqlError::Execution(
                "diff_seq_kl: prompt encoded to zero tokens".into(),
            ));
        }
        let s_pos = resolve_bound(start_pos.unwrap_or(0), seq_len, false)?;
        let e_pos = resolve_bound(end_pos.unwrap_or(seq_len as isize), seq_len, true)?;
        if e_pos <= s_pos {
            return Err(LqlError::Execution(format!(
                "diff_seq_kl: empty span [{s_pos}..{e_pos}) for prompt length {seq_len}"
            )));
        }

        let start = std::time::Instant::now();
        let positions_scored = e_pos - s_pos;

        // 2-tier Reference cache:
        // 1. RAM `seq_kl_ref_logits` (zero Ref forward, zero Ref lm_head)
        // 2. Disk `seq_kl_ref_normed` (zero Ref forward, batched shared lm_head)
        // 3. Miss (runs Ref once, warms layer checkpoint + disk normed + RAM logits)
        let cached_ref_logits =
            prepared_cache.get_seq_kl_ref_logits(&ref_state.state_fp, &prompt_ids, s_pos, e_pos);
        let disk_ref_normed = if cached_ref_logits.is_none() {
            prepared_cache
                .get_seq_kl_ref_normed(&ref_state.state_fp, &prompt_ids, s_pos, e_pos)
                .filter(|rows| rows.len() == positions_scored)
        } else {
            None
        };
        let (ref_cached, ref_cache_tier) = if cached_ref_logits.is_some() {
            (true, "ram")
        } else if disk_ref_normed.is_some() {
            (true, "disk")
        } else {
            (false, "miss")
        };

        let plan = runtime.plan();
        let last_layer = plan.layers.len().saturating_sub(1);
        let cached_ckpt = dirty_layer.and_then(|rl| {
            prepared_cache.get_prefix_layer_at_most(plan, Some(&ref_state.key), None, &prompt_ids, rl)
        });
        let (ref_normed_opt, cand_resume_buf) = if ref_cached {
            (
                disk_ref_normed,
                cached_ckpt.map(|(cl, ckpt)| (cl, ckpt.rows.clone())),
            )
        } else {
            let ref_res = cached_ckpt.as_ref().map(|(cl, ckpt)| (*cl, ckpt.rows.as_slice()));
            let cap_target = dirty_layer.or_else(|| (last_layer > 0).then_some(last_layer));
            let want_rl = cap_target
                .filter(|&rl| cached_ckpt.as_ref().is_none_or(|(cl, _)| *cl < rl));
            let want_fp = want_rl.and_then(|rl| {
                super::disk_cache::prefix_state_fingerprint(plan, Some(&ref_state.key), None, rl)
            });
            let warm = want_fp.as_deref().map(|fp| (prepared_cache, fp));
            let ref_prefix = (want_rl.is_none() && ref_res.is_none())
                .then_some((prepared_cache, &ref_state.key, s_pos));
            let (ref_rows, cap_rl, ref_offset) = forward_all_post_layer(
                runtime,
                &ref_state.ops,
                &prompt_ids,
                None,
                ref_res,
                want_rl,
                warm,
                ref_prefix,
            )?;
            let normed: Vec<Vec<f32>> = (s_pos..e_pos)
                .into_par_iter()
                .map(|p| {
                    ref_state
                        .ops
                        .apply_final_norm(runtime.backend(), &ref_rows[p - ref_offset])
                })
                .collect();
            prepared_cache.put_seq_kl_ref_normed(&ref_state.state_fp, &prompt_ids, s_pos, e_pos, &normed);
            let cand_res = match (dirty_layer, cap_rl, cached_ckpt) {
                (Some(rl), Some(r), _) if want_rl == Some(rl) => Some((rl, r)),
                (_, None, Some((cl, ckpt))) => Some((cl, ckpt.rows.clone())),
                _ => None,
            };
            (Some(normed), cand_res)
        };

        let resume_layer = cand_resume_buf.as_ref().map(|(l, _)| *l);
        // When `ref_cached` skipped Reference forward before a `dirty_layer` checkpoint existed,
        // Candidate's `0..dirty_layer` prefix is bit-identical to Reference — persist it for free!
        let cand_want_rl = if ref_cached {
            dirty_layer.filter(|&rl| resume_layer.is_none_or(|cl| cl < rl))
        } else {
            None
        };
        let cand_want_fp = cand_want_rl.and_then(|rl| {
            super::disk_cache::prefix_state_fingerprint(plan, Some(&ref_state.key), None, rl)
        });
        let cand_warm = cand_want_fp.as_deref().map(|fp| (prepared_cache, fp));
        let cand_prefix = if cand_want_rl.is_none() && cand_resume_buf.is_none() {
            cand_key.map(|k| (prepared_cache, k, s_pos))
        } else {
            None
        };
        let (cand_all, _, cand_offset) = forward_all_post_layer(
            runtime,
            cand_ops,
            &prompt_ids,
            soft_prompt.map(|sp| sp.embeds.as_slice()),
            cand_resume_buf.as_ref().map(|(l, r)| (*l, r.as_slice())),
            cand_want_rl,
            cand_warm,
            cand_prefix,
        )?;

        let cand_normed: Vec<Vec<f32>> = (s_pos..e_pos)
            .into_par_iter()
            .map(|p| cand_ops.apply_final_norm(runtime.backend(), &cand_all[p - cand_offset]))
            .collect();

        // Project chunks of `LM_HEAD_CHUNK` positions via weight-stationary batched `output_head_many`
        // (skipping Reference `lm_head` completely when RAM `cached_ref_logits` is present!).
        let shared_head = ref_state.ops.shares_output_head(cand_ops);
        let top_tokens = top_tokens.max(1);
        let mut raw_stats: Vec<RawPosStats> = Vec::with_capacity(positions_scored);
        let mut newly_computed_ref_logits: Option<Vec<Vec<f32>>> =
            cached_ref_logits.is_none().then(|| Vec::with_capacity(positions_scored));

        for chunk_start in (0..positions_scored).step_by(LM_HEAD_CHUNK) {
            let chunk_end = (chunk_start + LM_HEAD_CHUNK).min(positions_scored);
            let c_len = chunk_end - chunk_start;
            let (ref_cow, cand_logits_chunk) = if let Some(ref cached_ref) = cached_ref_logits {
                let c_refs: Vec<&[f32]> = cand_normed[chunk_start..chunk_end]
                    .iter()
                    .map(Vec::as_slice)
                    .collect();
                let c_log = cand_ops
                    .head_over_normed_many(runtime.backend(), &c_refs)
                    .map_err(|e| LqlError::exec("diff_seq_kl cand lm_head failed", e))?
                    .ok_or_else(|| LqlError::Execution("component has no output head".into()))?;
                (std::borrow::Cow::Borrowed(&cached_ref[chunk_start..chunk_end]), c_log)
            } else {
                let ref_normed = ref_normed_opt.as_ref().expect("ref_normed on RAM cache miss");
                let (r_log, c_log) = if shared_head {
                    let mut combined: Vec<&[f32]> = Vec::with_capacity(c_len * 2);
                    for row in &ref_normed[chunk_start..chunk_end] {
                        combined.push(row.as_slice());
                    }
                    for row in &cand_normed[chunk_start..chunk_end] {
                        combined.push(row.as_slice());
                    }
                    let mut all = ref_state
                        .ops
                        .head_over_normed_many(runtime.backend(), &combined)
                        .map_err(|e| LqlError::exec("diff_seq_kl batched lm_head failed", e))?
                        .ok_or_else(|| LqlError::Execution("component has no output head".into()))?;
                    let cand_part = all.split_off(c_len);
                    (all, cand_part)
                } else {
                    let r_refs: Vec<&[f32]> = ref_normed[chunk_start..chunk_end]
                        .iter()
                        .map(Vec::as_slice)
                        .collect();
                    let c_refs: Vec<&[f32]> = cand_normed[chunk_start..chunk_end]
                        .iter()
                        .map(Vec::as_slice)
                        .collect();
                    let r_log = ref_state
                        .ops
                        .head_over_normed_many(runtime.backend(), &r_refs)
                        .map_err(|e| LqlError::exec("diff_seq_kl ref lm_head failed", e))?
                        .ok_or_else(|| LqlError::Execution("component has no output head".into()))?;
                    let c_log = cand_ops
                        .head_over_normed_many(runtime.backend(), &c_refs)
                        .map_err(|e| LqlError::exec("diff_seq_kl cand lm_head failed", e))?
                        .ok_or_else(|| LqlError::Execution("component has no output head".into()))?;
                    (r_log, c_log)
                };
                if let Some(ref mut acc) = newly_computed_ref_logits {
                    acc.extend(r_log.iter().cloned());
                }
                (std::borrow::Cow::Owned(r_log), c_log)
            };
            let ref_logits_chunk: &[Vec<f32>] = ref_cow.as_ref();

            let chunk_stats: Vec<RawPosStats> = (0..c_len)
                .into_par_iter()
                .map(|i| {
                    let pos = s_pos + chunk_start + i;
                    compute_pos_divergence(
                        pos,
                        &ref_logits_chunk[i],
                        &cand_logits_chunk[i],
                        teacher_side,
                        top_tokens,
                    )
                })
                .collect();
            raw_stats.extend(chunk_stats);
        }
        if let Some(ref_logits) = newly_computed_ref_logits {
            prepared_cache.put_seq_kl_ref_logits(
                &ref_state.state_fp,
                &prompt_ids,
                s_pos,
                e_pos,
                ref_logits,
            );
        }

        // Decode tokens and assemble summary metrics, margin erosion, buckets, and top divergences.
        let decode_tok = |id: u32| tokenizer.decode(&[id], false).unwrap_or_default();
        let mut kl_sum = 0.0f64;
        let mut jsd_sum = 0.0f64;
        let mut max_kl = 0.0f64;
        let mut agree = 0usize;
        let mut flip_count = 0usize;
        let mut borderline_flip_count = 0usize;
        let mut max_margin_erosion = f32::NEG_INFINITY;
        let mut min_cand_margin = f32::INFINITY;
        let mut kls: Vec<f64> = Vec::with_capacity(positions_scored);
        let mut erosion_rows: Vec<MarginErosionEntry> = Vec::with_capacity(positions_scored);

        let all_positions: Vec<SeqKlPosition> = raw_stats
            .into_iter()
            .map(|st| {
                kl_sum += st.kl;
                jsd_sum += st.jsd;
                if st.kl > max_kl {
                    max_kl = st.kl;
                }
                let flipped = st.ref_top1_id != st.cand_top1_id;
                if flipped {
                    flip_count += 1;
                    if st.ref_margin < DEFAULT_BORDERLINE_MARGIN {
                        borderline_flip_count += 1;
                    }
                } else {
                    agree += 1;
                }
                if st.margin_erosion > max_margin_erosion {
                    max_margin_erosion = st.margin_erosion;
                }
                if st.cand_margin < min_cand_margin {
                    min_cand_margin = st.cand_margin;
                }
                kls.push(st.kl);
                let next_id = prompt_ids.get(st.pos + 1).copied();
                let tok_str = decode_tok(prompt_ids[st.pos]);
                let next_str = next_id.map(&decode_tok);
                let ref_top1_str = decode_tok(st.ref_top1_id);
                let cand_top1_str = decode_tok(st.cand_top1_id);
                erosion_rows.push(MarginErosionEntry {
                    pos: st.pos,
                    token_str: tok_str.clone(),
                    next_token_str: next_str.clone(),
                    ref_top1_str,
                    cand_top1_str,
                    ref_margin: st.ref_margin,
                    cand_margin: st.cand_margin,
                    margin_erosion: st.margin_erosion,
                    flipped,
                    kl: st.kl,
                });
                let competing = decode_competing(st.competing, &decode_tok);
                SeqKlPosition {
                    pos: st.pos,
                    token_id: prompt_ids[st.pos],
                    token: tok_str,
                    next_token_id: next_id,
                    next_token: next_str,
                    kl: st.kl,
                    reverse_kl: st.reverse_kl,
                    jsd: st.jsd,
                    max_abs_logit_diff: st.max_abs_logit_diff,
                    teacher_top1_id: st.teacher_top1_id,
                    teacher_top1: decode_tok(st.teacher_top1_id),
                    teacher_top1_prob: st.teacher_top1_prob,
                    student_top1_id: st.student_top1_id,
                    student_top1: decode_tok(st.student_top1_id),
                    student_top1_prob: st.student_top1_prob,
                    teacher_prob_of_student_top1: st.teacher_prob_of_student_top1,
                    student_prob_of_teacher_top1: st.student_prob_of_teacher_top1,
                    ref_margin: st.ref_margin,
                    cand_margin: st.cand_margin,
                    margin_erosion: st.margin_erosion,
                    competing,
                }
            })
            .collect();

        kls.sort_by(|a, b| a.total_cmp(b));
        let p90_idx = ((positions_scored.saturating_sub(1)) as f64 * 0.90).round() as usize;
        let p90_kl = kls[p90_idx.min(kls.len() - 1)];
        let mean_kl = kl_sum / positions_scored as f64;
        let mean_jsd = jsd_sum / positions_scored as f64;
        let top1_agreement = agree as f32 / positions_scored as f32;
        if !max_margin_erosion.is_finite() {
            max_margin_erosion = 0.0;
        }
        if !min_cand_margin.is_finite() {
            min_cand_margin = 0.0;
        }

        let bucket_rows = build_buckets(&all_positions, buckets.max(1));

        let top_k = top_k.max(1);
        let mut top_divergences = all_positions.clone();
        top_divergences.sort_by(|a, b| b.kl.total_cmp(&a.kl).then_with(|| a.pos.cmp(&b.pos)));
        top_divergences.truncate(top_k);

        erosion_rows.sort_by(|a, b| {
            b.margin_erosion
                .total_cmp(&a.margin_erosion)
                .then_with(|| a.pos.cmp(&b.pos))
        });
        erosion_rows.truncate(top_k);

        let top_token_diffs: Vec<TopTokenDiff> = top_divergences
            .iter()
            .map(|p| {
                let (ref_str, ref_prob, cand_str, cand_prob) = match teacher_side {
                    SeqKlTeacher::Candidate => (
                        p.student_top1.clone(),
                        p.student_top1_prob,
                        p.teacher_top1.clone(),
                        p.teacher_top1_prob,
                    ),
                    SeqKlTeacher::Reference => (
                        p.teacher_top1.clone(),
                        p.teacher_top1_prob,
                        p.student_top1.clone(),
                        p.student_top1_prob,
                    ),
                };
                let transition = format!(
                    "{:?}({:.2}) -> {:?}({:.2})",
                    ref_str, ref_prob, cand_str, cand_prob
                );
                TopTokenDiff {
                    pos: p.pos,
                    token_str: p.token.clone(),
                    next_token_str: p.next_token.clone(),
                    kl: p.kl,
                    ref_top1_str: ref_str,
                    ref_top1_prob: ref_prob,
                    cand_top1_str: cand_str,
                    cand_top1_prob: cand_prob,
                    ref_margin: p.ref_margin,
                    cand_margin: p.cand_margin,
                    margin_erosion: p.margin_erosion,
                    transition,
                }
            })
            .collect();

        let per_token = if include_per_token {
            all_positions
                .into_iter()
                .map(|mut p| {
                    p.competing.clear();
                    p
                })
                .collect()
        } else {
            Vec::new()
        };

        Ok(DiffSeqKlReport {
            prompt_ids,
            start_pos: s_pos,
            end_pos: e_pos,
            positions_scored,
            teacher_side,
            ref_source: ref_state.ref_source.clone(),
            ref_cached,
            ref_cache_tier,
            resume_layer,
            mean_kl,
            max_kl,
            p90_kl,
            mean_jsd,
            top1_agreement,
            exact_top1_flip_count: flip_count,
            borderline_flip_count,
            max_margin_erosion,
            min_cand_margin,
            buckets: bucket_rows,
            top_token_diffs,
            worst_margin_erosions: erosion_rows,
            top_divergences,
            per_token,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
}

type AllHiddenOut = (Vec<Vec<f32>>, Option<Vec<Vec<f32>>>, usize);

#[allow(clippy::too_many_arguments)]
fn forward_all_post_layer(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prompt_ids: &[u32],
    soft_prompt_embeds: Option<&[Vec<f32>]>,
    resume: Option<(usize, &[Vec<f32>])>,
    capture_layer: Option<usize>,
    warm_cache: Option<(&super::PreparedCache, &str)>,
    prefix_opt: Option<(&super::PreparedCache, &PreparedCacheKey, usize)>,
) -> Result<AllHiddenOut, LqlError> {
    let plan = runtime.plan();
    let last_layer = plan.layers.len().saturating_sub(1);

    // Optional shared-prefix KV/conv reuse when we don't need positions `< max_prefix_len`.
    let (mut kv, prefix_len): (Box<dyn larql_vindex::format::vindex3::opplan::exec::kv::KvState>, usize) =
        if let Some((cache, wkey, max_prefix_len)) = prefix_opt.filter(|(_, _, mp)| {
            *mp >= 4
                && resume.is_none()
                && capture_layer.is_none()
                && soft_prompt_embeds.is_none()
                && prefix_cache::plan_supports_prefix_cache(runtime)
        }) {
            let pkey = cache.prefix_key(wkey.clone());
            let (state, plen) = prefix_cache::acquire_prefix_state(
                runtime,
                ops,
                cache.prefix(),
                &pkey,
                None,
                prompt_ids,
                max_prefix_len,
            )?;
            cache.prefix().record_last_prompt(&pkey, prompt_ids);
            (Box::new(state), plen)
        } else {
            let mut kv = v3_continuation(runtime)?.build();
            if let Some(embeds) = soft_prompt_embeds {
                prefill_prepared_embeds(plan, ops, embeds, runtime.backend(), &mut *kv)
                    .map_err(|e| LqlError::exec("diff_seq_kl soft-prompt prefix prefill failed", e))?;
            }
            (kv, 0)
        };

    let run_ids = &prompt_ids[prefix_len..];
    let mut tap_req = BatchTapRequest::default();
    if let Some(cl) = capture_layer {
        tap_req.layer_inputs.insert(cl);
    }
    let mut tap_out = BatchTapOutput::default();
    let want_warm = warm_cache.is_some() && resume.is_none() && capture_layer.is_some() && prefix_len == 0;
    let cap_l = capture_layer.unwrap_or(0);
    let mut emb_last: Option<Vec<f32>> = None;
    let mut post_attn: Vec<Option<Vec<f32>>> = vec![None; if want_warm { cap_l } else { 0 }];
    let mut post_layer: Vec<Option<Vec<f32>>> = vec![None; if want_warm { cap_l } else { 0 }];
    let mut final_rows: Option<Vec<Vec<f32>>> = None;

    let mut sink = |event: PlaneEvent| {
        match event {
            PlaneEvent::Embedded(Plane::Rows(rows)) => {
                if want_warm {
                    emb_last = rows.last().cloned();
                }
                if plan.layers.is_empty() {
                    final_rows = Some(rows.clone());
                }
            }
            PlaneEvent::Layer { index, trace } => {
                if want_warm && index < cap_l {
                    if let Plane::Rows(rows) = &trace.post_attention {
                        post_attn[index] = rows.last().cloned();
                    }
                    if let Plane::Rows(rows) = &trace.post_layer {
                        post_layer[index] = rows.last().cloned();
                    }
                }
                if index == last_layer {
                    if let Plane::Rows(rows) = &trace.post_layer {
                        final_rows = Some(rows.clone());
                    }
                }
            }
            _ => {}
        }
        Ok(())
    };

    let resume_pt = resume.map(|(l, rows)| ResumePoint {
        next_layer: l,
        hidden: Plane::Rows(rows.to_vec()),
    });
    let taps_opt = capture_layer.map(|_| (&tap_req, &mut tap_out));

    prefill_prepared_hidden_resumed(
        plan,
        ops,
        run_ids,
        runtime.backend(),
        &mut *kv,
        resume_pt,
        &mut sink,
        taps_opt,
    )
    .map_err(|e| LqlError::exec("diff_seq_kl forward pass failed", e))?;

    let captured_rows = capture_layer.and_then(|cl| tap_out.layer_inputs.remove(&cl));
    if let (Some((cache, fp)), Some(cl), Some(rows)) = (warm_cache, capture_layer, &captured_rows) {
        if resume.is_none() && prefix_len == 0 {
            cache.record_state_layer_tap(
                fp,
                prompt_ids,
                cl,
                0,
                rows.clone(),
                emb_last,
                &post_attn,
                &post_layer,
            );
        } else if prefix_len == 0 {
            cache.put_state_layer(
                fp,
                prompt_ids.to_vec(),
                cl,
                super::BaseLayerCheckpoint {
                    rows: rows.clone(),
                    emb_last: None,
                    post_attn_last: Vec::new(),
                    post_layer_last: Vec::new(),
                },
            );
        }
    }

    let rows = final_rows.ok_or_else(|| {
        LqlError::Execution("diff_seq_kl: missing final-layer residual rows".into())
    })?;
    if rows.len() != run_ids.len() {
        return Err(LqlError::Execution(format!(
            "diff_seq_kl: captured {} hidden rows for {} prompt tokens",
            rows.len(),
            run_ids.len()
        )));
    }
    Ok((rows, captured_rows, prefix_len))
}

fn resolve_bound(raw: isize, seq_len: usize, allow_end: bool) -> Result<usize, LqlError> {
    let resolved = if raw < 0 { seq_len as isize + raw } else { raw };
    let max_val = if allow_end {
        seq_len
    } else {
        seq_len.saturating_sub(1)
    };
    if resolved < 0 || (resolved as usize) > max_val {
        return Err(LqlError::Execution(format!(
            "diff_seq_kl: bound {raw} out of range for prompt length {seq_len}"
        )));
    }
    Ok(resolved as usize)
}
