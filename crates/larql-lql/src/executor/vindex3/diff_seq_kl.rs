//! Full-sequence teacher–student divergence profiler (`diff_seq_kl`).
//!
//! Runs ONE forward pass per side (reusing cached frozen-prefix layer checkpoints and
//! `first_dirty_layer` resume when provably identical), projects every position in
//! `[start_pos..end_pos]` through `lm_head` via weight-stationary batched GEMM
//! (`head_over_normed_many`), and computes exact per-token `KL(P_teacher || P_student)`,
//! `reverse_kl`, `JSD`, top-1 agreement, positional buckets, and top-`k` highest-divergence
//! positions with competing tokens to directly guide per-token loss weights `w[t]`.

use larql_inference::vindex3::PlaneEvent;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_embeds, prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest,
    Plane, ResumePoint,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::ref_overlay::{first_dirty_layer_between, resolve_diff_ref};
use super::{encode_raw_prompt, prepared_operands_for_session, v3_continuation, V3Runtime};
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
    /// `KL(P_teacher || P_student)` in nats.
    pub kl: f32,
    /// `KL(P_student || P_teacher)` in nats.
    pub reverse_kl: f32,
    /// Jensen-Shannon divergence `0.5 * (KL(P_t || M) + KL(P_s || M))` in nats (`0..=ln 2`).
    pub jsd: f32,
    pub max_abs_logit_diff: f32,
    pub teacher_top1_id: u32,
    pub teacher_top1: String,
    pub teacher_top1_prob: f32,
    pub student_top1_id: u32,
    pub student_top1: String,
    pub student_top1_prob: f32,
    pub teacher_prob_of_student_top1: f32,
    pub student_prob_of_teacher_top1: f32,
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
    pub mean_kl: f32,
    pub max_kl: f32,
    pub mean_jsd: f32,
}

/// Compact, human-readable top-K token shift entry (`ref_top1_str -> cand_top1_str`).
#[derive(Debug, Clone, Serialize)]
pub struct TopTokenDiff {
    pub pos: usize,
    pub token_str: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_token_str: Option<String>,
    pub kl: f32,
    pub ref_top1_str: String,
    pub ref_top1_prob: f32,
    pub cand_top1_str: String,
    pub cand_top1_prob: f32,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume_layer: Option<usize>,
    pub mean_kl: f32,
    pub max_kl: f32,
    pub p90_kl: f32,
    pub mean_jsd: f32,
    pub top1_agreement: f32,
    pub buckets: Vec<SeqKlBucket>,
    /// Compact human-readable top-K token transitions `(pos, token_str, kl, ref_top1_str, cand_top1_str)`.
    pub top_token_diffs: Vec<TopTokenDiff>,
    pub top_divergences: Vec<SeqKlPosition>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_token: Vec<SeqKlPosition>,
    pub elapsed_ms: f64,
}

const LM_HEAD_CHUNK: usize = 32;

impl Session {
    /// Profile full-sequence per-token teacher–student divergence (`KL(P_teacher || P_student)`,
    /// `reverse_kl`, `JSD`, positional buckets, and top-`k` competing-token breakdowns) in ONE
    /// forward pass per side + weight-stationary batched `lm_head` projections.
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

        let cached_ref_logits =
            prepared_cache.get_seq_kl_ref_logits(&ref_state.state_fp, &prompt_ids, s_pos, e_pos);
        let ref_cached = cached_ref_logits.is_some();

        // Capture final-layer residual rows `[seq_len, hidden]`:
        // - On `ref_cached` hit: skip 100% of Reference forward AND Reference `lm_head`, resuming
        //   Candidate directly from the highest cached `Ref` layer checkpoint `<= dirty_layer`!
        // - On miss: run Reference once (persisting layer checkpoint at `dirty_layer`), then cache
        //   Reference's scored-span logits so every subsequent sweep candidate skips Reference.
        let cached_ckpt = dirty_layer.and_then(|rl| {
            prepared_cache.get_state_layer_at_most(&ref_state.state_fp, &prompt_ids, rl)
        });
        let (ref_all_opt, cand_resume_buf) = if ref_cached {
            (None, cached_ckpt.map(|(cl, ckpt)| (cl, ckpt.rows.clone())))
        } else {
            let ref_res = cached_ckpt.as_ref().map(|(cl, ckpt)| (*cl, ckpt.rows.as_slice()));
            let want_rl = dirty_layer.filter(|&rl| cached_ckpt.as_ref().is_none_or(|(cl, _)| *cl < rl));
            let warm = want_rl.map(|_| (prepared_cache, ref_state.state_fp.as_str()));
            let (ref_rows, cap_rl) = forward_all_post_layer(
                runtime,
                &ref_state.ops,
                &prompt_ids,
                None,
                ref_res,
                want_rl,
                warm,
            )?;
            let cand_res = match (dirty_layer, cap_rl, cached_ckpt) {
                (Some(rl), Some(r), _) => Some((rl, r)),
                (_, None, Some((cl, ckpt))) => Some((cl, ckpt.rows.clone())),
                _ => None,
            };
            (Some(ref_rows), cand_res)
        };
        let resume_layer = cand_resume_buf.as_ref().map(|(l, _)| *l);
        // When `ref_cached` skipped Reference forward before a `dirty_layer` checkpoint existed,
        // Candidate's `0..dirty_layer` prefix is bit-identical to Reference — persist it for free!
        let cand_want_rl = if ref_cached {
            dirty_layer.filter(|&rl| resume_layer.is_none_or(|cl| cl < rl))
        } else {
            None
        };
        let cand_warm = cand_want_rl.map(|_| (prepared_cache, ref_state.state_fp.as_str()));
        let (cand_all, _) = forward_all_post_layer(
            runtime,
            &cand_ops,
            &prompt_ids,
            soft_prompt.as_deref().map(|sp| sp.embeds.as_slice()),
            cand_resume_buf.as_ref().map(|(l, r)| (*l, r.as_slice())),
            cand_want_rl,
            cand_warm,
        )?;

        // Normalize the scored span `[s_pos..e_pos]` in parallel.
        let positions_scored = e_pos - s_pos;
        let ref_normed_opt: Option<Vec<Vec<f32>>> = ref_all_opt.as_ref().map(|ref_all| {
            (s_pos..e_pos)
                .into_par_iter()
                .map(|p| {
                    ref_state
                        .ops
                        .apply_final_norm(runtime.backend(), &ref_all[p])
                })
                .collect()
        });
        let cand_normed: Vec<Vec<f32>> = (s_pos..e_pos)
            .into_par_iter()
            .map(|p| cand_ops.apply_final_norm(runtime.backend(), &cand_all[p]))
            .collect();

        // Project chunks of `LM_HEAD_CHUNK` positions via weight-stationary batched `output_head_many`
        // (skipping Reference `lm_head` completely when `cached_ref_logits` is present!).
        let shared_head = ref_state.ops.shares_output_head(&cand_ops);
        let top_tokens = top_tokens.max(1);
        let mut raw_stats: Vec<RawPosStats> = Vec::with_capacity(positions_scored);
        let mut newly_computed_ref_logits: Option<Vec<Vec<f32>>> =
            (!ref_cached).then(|| Vec::with_capacity(positions_scored));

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
                let ref_normed = ref_normed_opt.as_ref().expect("ref_normed on cache miss");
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
                    let (t_log, s_log) = match teacher_side {
                        SeqKlTeacher::Candidate => (&cand_logits_chunk[i], &ref_logits_chunk[i]),
                        SeqKlTeacher::Reference => (&ref_logits_chunk[i], &cand_logits_chunk[i]),
                    };
                    compute_pos_divergence(pos, t_log, s_log, top_tokens)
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

        // Decode tokens and assemble summary metrics, buckets, and top divergences.
        let decode_tok = |id: u32| tokenizer.decode(&[id], false).unwrap_or_default();
        let mut kl_sum = 0.0f64;
        let mut jsd_sum = 0.0f64;
        let mut max_kl = 0.0f32;
        let mut agree = 0usize;
        let mut kls: Vec<f32> = Vec::with_capacity(positions_scored);

        let all_positions: Vec<SeqKlPosition> = raw_stats
            .into_iter()
            .map(|st| {
                kl_sum += st.kl as f64;
                jsd_sum += st.jsd as f64;
                if st.kl > max_kl {
                    max_kl = st.kl;
                }
                if st.teacher_top1_id == st.student_top1_id {
                    agree += 1;
                }
                kls.push(st.kl);
                let next_id = prompt_ids.get(st.pos + 1).copied();
                let competing = st
                    .competing
                    .into_iter()
                    .map(|(tid, tp, sp, ld)| CompetingToken {
                        token_id: tid,
                        token: decode_tok(tid),
                        teacher_prob: tp,
                        student_prob: sp,
                        logit_diff: ld,
                    })
                    .collect();
                SeqKlPosition {
                    pos: st.pos,
                    token_id: prompt_ids[st.pos],
                    token: decode_tok(prompt_ids[st.pos]),
                    next_token_id: next_id,
                    next_token: next_id.map(decode_tok),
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
                    competing,
                }
            })
            .collect();

        kls.sort_by(|a, b| a.total_cmp(b));
        let p90_idx = ((positions_scored.saturating_sub(1)) as f64 * 0.90).round() as usize;
        let p90_kl = kls[p90_idx.min(kls.len() - 1)];
        let mean_kl = (kl_sum / positions_scored as f64) as f32;
        let mean_jsd = (jsd_sum / positions_scored as f64) as f32;
        let top1_agreement = agree as f32 / positions_scored as f32;

        let bucket_rows = build_buckets(&all_positions, buckets.max(1));

        let mut top_divergences = all_positions.clone();
        top_divergences.sort_by(|a, b| b.kl.total_cmp(&a.kl).then_with(|| a.pos.cmp(&b.pos)));
        top_divergences.truncate(top_k.max(1));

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
            ref_source: ref_state.ref_source,
            ref_cached,
            resume_layer,
            mean_kl,
            max_kl,
            p90_kl,
            mean_jsd,
            top1_agreement,
            buckets: bucket_rows,
            top_token_diffs,
            top_divergences,
            per_token,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

struct RawPosStats {
    pos: usize,
    kl: f32,
    reverse_kl: f32,
    jsd: f32,
    max_abs_logit_diff: f32,
    teacher_top1_id: u32,
    teacher_top1_prob: f32,
    student_top1_id: u32,
    student_top1_prob: f32,
    teacher_prob_of_student_top1: f32,
    student_prob_of_teacher_top1: f32,
    competing: Vec<(u32, f32, f32, f32)>,
}

fn compute_pos_divergence(
    pos: usize,
    t_logits: &[f32],
    s_logits: &[f32],
    top_tokens: usize,
) -> RawPosStats {
    let vocab = t_logits.len().min(s_logits.len());
    let (mut t_max, mut s_max) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    let (mut t_top_id, mut s_top_id) = (0usize, 0usize);
    let mut max_abs_diff = 0.0f32;
    for i in 0..vocab {
        let tl = t_logits[i] as f64;
        let sl = s_logits[i] as f64;
        if tl > t_max {
            t_max = tl;
            t_top_id = i;
        }
        if sl > s_max {
            s_max = sl;
            s_top_id = i;
        }
        let d = (t_logits[i] - s_logits[i]).abs();
        if d > max_abs_diff {
            max_abs_diff = d;
        }
    }

    let mut t_sum = 0.0f64;
    let mut s_sum = 0.0f64;
    for i in 0..vocab {
        t_sum += (t_logits[i] as f64 - t_max).exp();
        s_sum += (s_logits[i] as f64 - s_max).exp();
    }
    let t_lse = t_max + t_sum.ln();
    let s_lse = s_max + s_sum.ln();

    let mut kl = 0.0f64;
    let mut rev_kl = 0.0f64;
    let mut jsd = 0.0f64;
    // Track top `top_tokens` competing tokens by `max(p_t, p_s) * |log_p_t - log_p_s|`.
    let mut top_comp: Vec<(f64, u32, f32, f32, f32)> = Vec::with_capacity(top_tokens + 1);
    for i in 0..vocab {
        let log_pt = t_logits[i] as f64 - t_lse;
        let log_ps = s_logits[i] as f64 - s_lse;
        let pt = log_pt.exp();
        let ps = log_ps.exp();
        if pt > 1e-30 {
            kl += pt * (log_pt - log_ps);
        }
        if ps > 1e-30 {
            rev_kl += ps * (log_ps - log_pt);
        }
        let m = 0.5 * (pt + ps);
        if m > 1e-30 {
            let log_m = m.ln();
            if pt > 1e-30 {
                jsd += 0.5 * pt * (log_pt - log_m);
            }
            if ps > 1e-30 {
                jsd += 0.5 * ps * (log_ps - log_m);
            }
        }
        let contrib = pt.max(ps) * (log_pt - log_ps).abs();
        if top_comp.len() < top_tokens || contrib > top_comp.last().map_or(-1.0, |e| e.0) {
            let idx = top_comp.partition_point(|e| e.0 >= contrib);
            if idx < top_tokens {
                top_comp.insert(
                    idx,
                    (
                        contrib,
                        i as u32,
                        pt as f32,
                        ps as f32,
                        t_logits[i] - s_logits[i],
                    ),
                );
                top_comp.truncate(top_tokens);
            }
        }
    }

    let t_top1_p = (t_logits[t_top_id] as f64 - t_lse).exp() as f32;
    let s_top1_p = (s_logits[s_top_id] as f64 - s_lse).exp() as f32;
    let t_p_of_s1 = (t_logits[s_top_id] as f64 - t_lse).exp() as f32;
    let s_p_of_t1 = (s_logits[t_top_id] as f64 - s_lse).exp() as f32;

    RawPosStats {
        pos,
        kl: kl.max(0.0) as f32,
        reverse_kl: rev_kl.max(0.0) as f32,
        jsd: jsd.max(0.0) as f32,
        max_abs_logit_diff: max_abs_diff,
        teacher_top1_id: t_top_id as u32,
        teacher_top1_prob: t_top1_p,
        student_top1_id: s_top_id as u32,
        student_top1_prob: s_top1_p,
        teacher_prob_of_student_top1: t_p_of_s1,
        student_prob_of_teacher_top1: s_p_of_t1,
        competing: top_comp
            .into_iter()
            .map(|(_, id, tp, sp, ld)| (id, tp, sp, ld))
            .collect(),
    }
}

fn build_buckets(positions: &[SeqKlPosition], num_buckets: usize) -> Vec<SeqKlBucket> {
    let n = positions.len();
    let nb = num_buckets.min(n).max(1);
    let mut out = Vec::with_capacity(nb);
    for b in 0..nb {
        let lo = (b * n) / nb;
        let hi = ((b + 1) * n) / nb;
        if hi <= lo {
            continue;
        }
        let slice = &positions[lo..hi];
        let mut kl_sum = 0.0f64;
        let mut jsd_sum = 0.0f64;
        let mut max_kl = 0.0f32;
        for p in slice {
            kl_sum += p.kl as f64;
            jsd_sum += p.jsd as f64;
            if p.kl > max_kl {
                max_kl = p.kl;
            }
        }
        out.push(SeqKlBucket {
            bucket: b,
            start_pos: slice[0].pos,
            end_pos: slice[slice.len() - 1].pos + 1,
            count: slice.len(),
            mean_kl: (kl_sum / slice.len() as f64) as f32,
            max_kl,
            mean_jsd: (jsd_sum / slice.len() as f64) as f32,
        });
    }
    out
}

type AllHiddenOut = (Vec<Vec<f32>>, Option<Vec<Vec<f32>>>);

fn forward_all_post_layer(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prompt_ids: &[u32],
    soft_prompt_embeds: Option<&[Vec<f32>]>,
    resume: Option<(usize, &[Vec<f32>])>,
    capture_layer: Option<usize>,
    warm_cache: Option<(&super::PreparedCache, &str)>,
) -> Result<AllHiddenOut, LqlError> {
    let plan = runtime.plan();
    let last_layer = plan.layers.len().saturating_sub(1);
    let mut kv = v3_continuation(runtime)?.build();
    if let Some(embeds) = soft_prompt_embeds {
        prefill_prepared_embeds(plan, ops, embeds, runtime.backend(), &mut *kv)
            .map_err(|e| LqlError::exec("diff_seq_kl soft-prompt prefix prefill failed", e))?;
    }

    let mut tap_req = BatchTapRequest::default();
    if let Some(cl) = capture_layer {
        tap_req.layer_inputs.insert(cl);
    }
    let mut tap_out = BatchTapOutput::default();
    let want_warm = warm_cache.is_some() && resume.is_none() && capture_layer.is_some();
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
        prompt_ids,
        runtime.backend(),
        &mut *kv,
        resume_pt,
        &mut sink,
        taps_opt,
    )
    .map_err(|e| LqlError::exec("diff_seq_kl forward pass failed", e))?;

    let captured_rows = capture_layer.and_then(|cl| tap_out.layer_inputs.remove(&cl));
    if let (Some((cache, fp)), Some(cl), Some(rows)) = (warm_cache, capture_layer, &captured_rows) {
        if resume.is_none() {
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
        } else {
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
    if rows.len() != prompt_ids.len() {
        return Err(LqlError::Execution(format!(
            "diff_seq_kl: captured {} hidden rows for {} prompt tokens",
            rows.len(),
            prompt_ids.len()
        )));
    }
    Ok((rows, captured_rows))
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
