//! Certified behavioral orthogonality & greedy margin-flip verifier (`superposition_audit`).
//!
//! Compares two overlays `A` and `B` relative to the active reference baseline `W` (mounted
//! `set_ref_overlay` or untouched Base) in ONE hot CPU session, reusing `first_dirty_layer`
//! resume and `--base-cache` to certify:
//! 1. Weight-space cosine `cos_W(Δ_a, Δ_b)` (global + per-layer).
//! 2. Activation-metric collision `cos_C(Δ_a h, Δ_b h)` & relative protected perturbation `||Δh|| / ||h_ref||`.
//! 3. Exact nonlinear superposition error `ε_add = |L(W + Δ_a + Δ_b) - (L(W + Δ_a) + L(W + Δ_b) - L(W))|` per probe.
//! 4. Protected greedy margin-flip certificate (`top1_flips` + `near_flips` with `margin < threshold`)
//!    across every token of `traces[]` via weight-stationary batched `output_head_many`.

use std::path::Path;
use std::sync::Arc;

use larql_inference::vindex3::PlaneEvent;
use larql_vindex::format::vindex3::knowledge::{
    blend_external_overlays, compute_relative_weight_cosine, load_safetensors_overlay,
    ExternalWeightOverlay, RelativeWeightCosine,
};
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest, Plane, ResumePoint,
};
use rayon::prelude::*;
use serde::Serialize;

use super::logit_diff::{evaluate_contrastive_pair, plan_contrastive_targets};
use super::ref_overlay::{first_dirty_layer_between, resolve_diff_ref};
use super::{
    encode_raw_prompt, prepared_operands_for_base, v3_continuation, PreparedCache,
    PreparedCacheKey, V3Runtime,
};
use crate::ast::DlaTarget;
use crate::error::LqlError;
use crate::executor::{Backend, Session};

const LM_HEAD_CHUNK: usize = 32;

/// One contrastive logit-diff probe audited for exact nonlinear superposition error `ε_add`.
#[derive(Debug, Clone)]
pub struct AuditProbeSpec {
    pub id: String,
    pub prompt: String,
    pub target_a: DlaTarget,
    pub target_b: DlaTarget,
}

/// One full protected sequence trace audited for activation perturbation and greedy margin flips.
#[derive(Debug, Clone)]
pub struct AuditTraceSpec {
    pub id: String,
    pub prompt: String,
    pub start_pos: Option<isize>,
    pub end_pos: Option<isize>,
}

/// Exact nonlinear superposition error on one contrastive probe.
#[derive(Debug, Clone, Serialize)]
pub struct SuperpositionProbeRow {
    pub id: String,
    pub target_a: String,
    pub target_b: String,
    pub ref_logit_diff: f32,
    pub a_logit_diff: f32,
    pub b_logit_diff: f32,
    pub sum_logit_diff: f32,
    pub predicted_sum: f32,
    /// `|L(W + Δ_a + Δ_b) - (L(W + Δ_a) + L(W + Δ_b) - L(W))|`
    pub additivity_error: f32,
    pub relative_error: f32,
}

/// One greedy top-1 flip or near-flip (`margin_after < threshold`) detected on a protected trace.
#[derive(Debug, Clone, Serialize)]
pub struct MarginFlipEvent {
    pub trace_id: String,
    pub pos: usize,
    pub tok_str: String,
    pub kind: &'static str,
    pub ref_top1_str: String,
    pub cand_top1_str: String,
    pub transition: String,
    pub margin_before: f32,
    pub margin_after: f32,
}

/// Per-trace activation perturbation and greedy margin-flip certificate summary.
#[derive(Debug, Clone, Serialize)]
pub struct AuditTraceSummary {
    pub id: String,
    pub positions_checked: usize,
    pub activation_cosine: f64,
    pub rel_perturbation_a: f64,
    pub rel_perturbation_b: f64,
    pub rel_perturbation_sum: f64,
    pub top1_flips: usize,
    pub near_flips: usize,
    pub min_margin_before: f32,
    pub min_margin_after: f32,
    pub certified_flip_free: bool,
}

/// Structured output of [`Session::superposition_audit`].
#[derive(Debug, Clone, Serialize)]
pub struct SuperpositionAuditReport {
    pub overlay_a: String,
    pub overlay_b: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_source: Option<String>,
    pub resume_layer: Option<usize>,
    pub near_flip_threshold: f32,
    pub weight_cosine: RelativeWeightCosine,
    /// Aggregate empirical activation-metric cosine `cos_C(Δ_a h, Δ_b h)` across all audited positions.
    pub activation_cosine: f64,
    pub rel_perturbation_a: f64,
    pub rel_perturbation_b: f64,
    pub rel_perturbation_sum: f64,
    pub max_additivity_error: f32,
    pub mean_additivity_error: f32,
    pub probes: Vec<SuperpositionProbeRow>,
    pub total_positions_checked: usize,
    pub total_top1_flips: usize,
    pub total_near_flips: usize,
    pub certified_flip_free: bool,
    pub traces: Vec<AuditTraceSummary>,
    pub flip_events: Vec<MarginFlipEvent>,
    pub elapsed_ms: f64,
}

fn load_banked(
    container: &Path,
    plan: &larql_vindex::format::vindex3::opplan::ComponentOpPlan,
    cache: &PreparedCache,
    raw: &str,
) -> Result<Arc<ExternalWeightOverlay>, LqlError> {
    let p = Path::new(raw);
    let key = std::fs::canonicalize(p)
        .unwrap_or_else(|_| p.to_path_buf())
        .display()
        .to_string();
    if let Some(hit) = cache.get_banked_overlay(&key) {
        return Ok(hit);
    }
    let ov = load_safetensors_overlay(container, plan, p)
        .map_err(|e| LqlError::exec(format!("superposition_audit load `{raw}` failed"), e))?;
    let arc = Arc::new(ov);
    cache.put_banked_overlay(key, Arc::clone(&arc));
    Ok(arc)
}

fn prepare_overlay_ops(
    runtime: &V3Runtime,
    base_ops: &PreparedOperands,
    ov: &ExternalWeightOverlay,
) -> Result<
    (
        PreparedOperands,
        larql_inference::vindex3::OperandOverrides,
        PreparedCacheKey,
    ),
    LqlError,
> {
    let overrides = ov
        .clone_overrides()
        .map_err(|e| LqlError::exec("superposition_audit clone overrides failed", e))?;
    let source = OperandSource::overlaid(runtime.store(), &overrides);
    let ops = PreparedOperands::load_reusing(
        runtime.plan(),
        source,
        runtime.backend(),
        ExecutionSlice::Full,
        base_ops,
    )
    .map_err(|e| LqlError::exec("superposition_audit prepare operands failed", e))?;
    let patched: Vec<(String, String)> = ov
        .tensors()
        .iter()
        .map(|t| (t.tensor.clone(), t.sha256.clone()))
        .collect();
    Ok((ops, overrides, PreparedCacheKey::from_patched(patched)))
}

impl Session {
    /// Run a certified superposition, activation-collision, and protected greedy margin-flip audit
    /// for `overlay_a` and `overlay_b` relative to the active reference (`set_ref_overlay` or Base).
    pub fn superposition_audit(
        &mut self,
        overlay_a_path: &str,
        overlay_b_path: &str,
        probes: &[AuditProbeSpec],
        traces: &[AuditTraceSpec],
        near_flip_threshold: f32,
        top_k_flips: usize,
    ) -> Result<SuperpositionAuditReport, LqlError> {
        let start = std::time::Instant::now();
        let Backend::Vindex3 {
            path,
            runtime,
            tokenizer,
            bos_token,
            prepared_cache,
            ..
        } = &self.backend
        else {
            return Err(LqlError::Execution(
                "superposition_audit requires a bound VINDEX3 container".into(),
            ));
        };
        let tokenizer = tokenizer.as_ref().ok_or_else(|| {
            LqlError::Execution("superposition_audit requires a tokenizer in VINDEX3".into())
        })?;
        let plan = runtime.plan();
        if !plan.residual_topology.is_single_stream() {
            return Err(LqlError::Execution(
                "superposition_audit requires a single-stream residual topology".into(),
            ));
        }
        let output_op = plan
            .output
            .as_ref()
            .ok_or_else(|| LqlError::Execution("component carries no output head".into()))?;
        let vocab_size = output_op.projection.shape[0];

        // 1. Load Reference, A, B, and in-memory Superposition `W_sum = W_ref + Δ_a + Δ_b`.
        let ref_state = resolve_diff_ref(runtime, prepared_cache)?;
        let ref_ov_opt = prepared_cache.ref_overlay().map(|s| Arc::clone(&s.overlay));
        let ov_a = load_banked(path, plan, prepared_cache, overlay_a_path)?;
        let ov_b = load_banked(path, plan, prepared_cache, overlay_b_path)?;

        let sum_ov = if let Some(ref rov) = ref_ov_opt {
            blend_external_overlays(path, plan, &[(&ov_a, 1.0), (&ov_b, 1.0), (rov, -1.0)])
        } else {
            blend_external_overlays(path, plan, &[(&ov_a, 1.0), (&ov_b, 1.0)])
        }
        .map_err(|e| LqlError::exec("superposition_audit blend W_sum failed", e))?;

        // 2. Weight-space cosine `cos_W(Δ_a, Δ_b)` relative to Ref (global + per-layer).
        let weight_cosine =
            compute_relative_weight_cosine(path, plan, ref_ov_opt.as_deref(), &ov_a, &ov_b)
                .map_err(|e| LqlError::exec("superposition_audit weight cosine failed", e))?;

        let (base_ops, _) = prepared_operands_for_base(runtime, prepared_cache)?;
        let (ops_a, ovr_a, key_a) = prepare_overlay_ops(runtime, &base_ops, &ov_a)?;
        let (ops_b, ovr_b, key_b) = prepare_overlay_ops(runtime, &base_ops, &ov_b)?;
        let (ops_sum, ovr_sum, key_sum) = prepare_overlay_ops(runtime, &base_ops, &sum_ov)?;

        let dirty_a =
            first_dirty_layer_between(runtime, &ops_a, Some(&ovr_a), Some(&key_a), &ref_state);
        let dirty_b =
            first_dirty_layer_between(runtime, &ops_b, Some(&ovr_b), Some(&key_b), &ref_state);
        let dirty_sum = first_dirty_layer_between(
            runtime,
            &ops_sum,
            Some(&ovr_sum),
            Some(&key_sum),
            &ref_state,
        );
        let min_resume = [dirty_a, dirty_b, dirty_sum]
            .into_iter()
            .flatten()
            .min()
            .filter(|&l| l > 0 && dirty_a.is_some() && dirty_b.is_some() && dirty_sum.is_some());

        let ref_src = match &ref_state.overrides {
            Some(ov) => OperandSource::overlaid(runtime.store(), ov),
            None => runtime.operands(),
        };
        let src_a = OperandSource::overlaid(runtime.store(), &ovr_a);
        let src_b = OperandSource::overlaid(runtime.store(), &ovr_b);
        let src_sum = OperandSource::overlaid(runtime.store(), &ovr_sum);

        // Accumulators for global activation-metric collision `cos_C(Δ_a h, Δ_b h)`.
        let (mut g_dot_ab, mut g_sq_a, mut g_sq_b, mut g_sq_sum, mut g_sq_ref) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);

        // 3. Evaluate exact nonlinear superposition error `ε_add` on every probe.
        let mut probe_rows = Vec::with_capacity(probes.len());
        let mut max_add_err = 0.0f32;
        let mut sum_add_err = 0.0f64;
        for spec in probes {
            let prompt_ids = encode_raw_prompt(tokenizer, &spec.prompt, *bos_token)?;
            if prompt_ids.is_empty() {
                return Err(LqlError::Execution(format!(
                    "superposition_audit probe `{}` encoded to zero tokens",
                    spec.id
                )));
            }
            let cplan =
                plan_contrastive_targets(tokenizer, &spec.target_a, &spec.target_b, vocab_size)?;
            let (h_ref, h_a, h_b, h_sum) = forward_four_last_hidden(
                runtime,
                prepared_cache,
                &ref_state.state_fp,
                &ref_state.ops,
                &ops_a,
                &ops_b,
                &ops_sum,
                &prompt_ids,
                min_resume,
            )?;
            accum_act_metrics(
                &h_ref,
                &h_a,
                &h_b,
                &h_sum,
                &mut g_dot_ab,
                &mut g_sq_a,
                &mut g_sq_b,
                &mut g_sq_sum,
                &mut g_sq_ref,
            );
            let ev_ref = evaluate_contrastive_pair(
                runtime,
                tokenizer,
                &ref_state.ops,
                &ref_src,
                &h_ref,
                &cplan,
            )?;
            let ev_a = evaluate_contrastive_pair(runtime, tokenizer, &ops_a, &src_a, &h_a, &cplan)?;
            let ev_b = evaluate_contrastive_pair(runtime, tokenizer, &ops_b, &src_b, &h_b, &cplan)?;
            let ev_sum =
                evaluate_contrastive_pair(runtime, tokenizer, &ops_sum, &src_sum, &h_sum, &cplan)?;

            let l_ref = ev_ref.logit_a - ev_ref.logit_b;
            let l_a = ev_a.logit_a - ev_a.logit_b;
            let l_b = ev_b.logit_a - ev_b.logit_b;
            let l_sum = ev_sum.logit_a - ev_sum.logit_b;
            let predicted = l_a + l_b - l_ref;
            let eps = (l_sum - predicted).abs();
            let rel = eps / ((l_a - l_ref).abs() + (l_b - l_ref).abs() + 1e-6);
            max_add_err = max_add_err.max(eps);
            sum_add_err += eps as f64;
            probe_rows.push(SuperpositionProbeRow {
                id: spec.id.clone(),
                target_a: ev_ref.label_a,
                target_b: ev_ref.label_b,
                ref_logit_diff: l_ref,
                a_logit_diff: l_a,
                b_logit_diff: l_b,
                sum_logit_diff: l_sum,
                predicted_sum: predicted,
                additivity_error: eps,
                relative_error: rel,
            });
        }
        let mean_add_err = if probes.is_empty() {
            0.0
        } else {
            (sum_add_err / probes.len() as f64) as f32
        };

        // 4. Protected greedy margin-flip certificate & activation collision on `traces[]`.
        let decode_tok = |id: u32| tokenizer.decode(&[id], false).unwrap_or_default();
        let mut trace_summaries = Vec::with_capacity(traces.len());
        let mut all_flips: Vec<MarginFlipEvent> = Vec::new();
        let (mut total_pos, mut total_flips, mut total_near) = (0usize, 0usize, 0usize);
        let shared_head = ref_state.ops.shares_output_head(&ops_sum);

        for tr in traces {
            let prompt_ids = encode_raw_prompt(tokenizer, &tr.prompt, *bos_token)?;
            let seq_len = prompt_ids.len();
            if seq_len == 0 {
                return Err(LqlError::Execution(format!(
                    "superposition_audit trace `{}` encoded to zero tokens",
                    tr.id
                )));
            }
            let s_pos = resolve_trace_bound(tr.start_pos.unwrap_or(0), seq_len, false)?;
            let e_pos = resolve_trace_bound(tr.end_pos.unwrap_or(seq_len as isize), seq_len, true)?;
            if e_pos <= s_pos {
                return Err(LqlError::Execution(format!(
                    "superposition_audit trace `{}` has empty span [{s_pos}..{e_pos})",
                    tr.id
                )));
            }
            let (rows_ref, rows_a, rows_b, rows_sum) = forward_four_all_hidden(
                runtime,
                prepared_cache,
                &ref_state.state_fp,
                &ref_state.ops,
                &ops_a,
                &ops_b,
                &ops_sum,
                &prompt_ids,
                min_resume,
            )?;

            let n_pos = e_pos - s_pos;
            let norm_ref: Vec<Vec<f32>> = (s_pos..e_pos)
                .into_par_iter()
                .map(|p| {
                    ref_state
                        .ops
                        .apply_final_norm(runtime.backend(), &rows_ref[p])
                })
                .collect();
            let norm_a: Vec<Vec<f32>> = (s_pos..e_pos)
                .into_par_iter()
                .map(|p| ops_a.apply_final_norm(runtime.backend(), &rows_a[p]))
                .collect();
            let norm_b: Vec<Vec<f32>> = (s_pos..e_pos)
                .into_par_iter()
                .map(|p| ops_b.apply_final_norm(runtime.backend(), &rows_b[p]))
                .collect();
            let norm_sum: Vec<Vec<f32>> = (s_pos..e_pos)
                .into_par_iter()
                .map(|p| ops_sum.apply_final_norm(runtime.backend(), &rows_sum[p]))
                .collect();

            let (mut t_dot, mut t_sqa, mut t_sqb, mut t_sqs, mut t_sqr) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for i in 0..n_pos {
                accum_act_metrics(
                    &norm_ref[i],
                    &norm_a[i],
                    &norm_b[i],
                    &norm_sum[i],
                    &mut t_dot,
                    &mut t_sqa,
                    &mut t_sqb,
                    &mut t_sqs,
                    &mut t_sqr,
                );
            }
            g_dot_ab += t_dot;
            g_sq_a += t_sqa;
            g_sq_b += t_sqb;
            g_sq_sum += t_sqs;
            g_sq_ref += t_sqr;

            let (mut tr_flips, mut tr_near) = (0usize, 0usize);
            let (mut min_mb, mut min_ma) = (f32::INFINITY, f32::INFINITY);

            for cs in (0..n_pos).step_by(LM_HEAD_CHUNK) {
                let ce = (cs + LM_HEAD_CHUNK).min(n_pos);
                let clen = ce - cs;
                let (ref_l, sum_l) = if shared_head {
                    let mut comb: Vec<&[f32]> = Vec::with_capacity(clen * 2);
                    for row in &norm_ref[cs..ce] {
                        comb.push(row.as_slice());
                    }
                    for row in &norm_sum[cs..ce] {
                        comb.push(row.as_slice());
                    }
                    let mut all = ref_state
                        .ops
                        .head_over_normed_many(runtime.backend(), &comb)
                        .map_err(|e| LqlError::exec("superposition_audit lm_head failed", e))?
                        .ok_or_else(|| LqlError::Execution("missing output head".into()))?;
                    let sum_part = all.split_off(clen);
                    (all, sum_part)
                } else {
                    let rr: Vec<&[f32]> = norm_ref[cs..ce].iter().map(Vec::as_slice).collect();
                    let sr: Vec<&[f32]> = norm_sum[cs..ce].iter().map(Vec::as_slice).collect();
                    let rl = ref_state
                        .ops
                        .head_over_normed_many(runtime.backend(), &rr)
                        .map_err(|e| LqlError::exec("superposition_audit ref lm_head failed", e))?
                        .ok_or_else(|| LqlError::Execution("missing output head".into()))?;
                    let sl = ops_sum
                        .head_over_normed_many(runtime.backend(), &sr)
                        .map_err(|e| LqlError::exec("superposition_audit sum lm_head failed", e))?
                        .ok_or_else(|| LqlError::Execution("missing output head".into()))?;
                    (rl, sl)
                };

                let checked: Vec<(usize, u32, u32, f32, f32, bool, bool)> = (0..clen)
                    .into_par_iter()
                    .map(|i| {
                        let (r1, rm) = top1_and_margin(&ref_l[i]);
                        let (c1, cm) = top1_and_margin(&sum_l[i]);
                        let flipped = r1 != c1;
                        let near = !flipped && cm < near_flip_threshold && cm < rm;
                        (s_pos + cs + i, r1, c1, rm, cm, flipped, near)
                    })
                    .collect();

                for (pos, r1, c1, rm, cm, flipped, near) in checked {
                    min_mb = min_mb.min(rm);
                    min_ma = min_ma.min(cm);
                    if flipped || near {
                        if flipped {
                            tr_flips += 1;
                        } else {
                            tr_near += 1;
                        }
                        let r_str = decode_tok(r1);
                        let c_str = decode_tok(c1);
                        all_flips.push(MarginFlipEvent {
                            trace_id: tr.id.clone(),
                            pos,
                            tok_str: decode_tok(prompt_ids[pos]),
                            kind: if flipped { "top1_flip" } else { "near_flip" },
                            transition: format!("{r_str:?} -> {c_str:?}"),
                            ref_top1_str: r_str,
                            cand_top1_str: c_str,
                            margin_before: rm,
                            margin_after: cm,
                        });
                    }
                }
            }

            total_pos += n_pos;
            total_flips += tr_flips;
            total_near += tr_near;
            let tr_cos = safe_cosine(t_dot, t_sqa, t_sqb);
            let denom = t_sqr.sqrt().max(1e-12);
            trace_summaries.push(AuditTraceSummary {
                id: tr.id.clone(),
                positions_checked: n_pos,
                activation_cosine: tr_cos,
                rel_perturbation_a: t_sqa.sqrt() / denom,
                rel_perturbation_b: t_sqb.sqrt() / denom,
                rel_perturbation_sum: t_sqs.sqrt() / denom,
                top1_flips: tr_flips,
                near_flips: tr_near,
                min_margin_before: if min_mb.is_finite() { min_mb } else { 0.0 },
                min_margin_after: if min_ma.is_finite() { min_ma } else { 0.0 },
                certified_flip_free: tr_flips == 0 && tr_near == 0,
            });
        }

        all_flips.sort_by(|a, b| {
            let rank = |k: &str| if k == "top1_flip" { 0u8 } else { 1u8 };
            rank(a.kind)
                .cmp(&rank(b.kind))
                .then_with(|| a.margin_after.total_cmp(&b.margin_after))
        });
        if top_k_flips > 0 {
            all_flips.truncate(top_k_flips);
        }

        let g_denom = g_sq_ref.sqrt().max(1e-12);
        Ok(SuperpositionAuditReport {
            overlay_a: overlay_a_path.to_string(),
            overlay_b: overlay_b_path.to_string(),
            ref_source: ref_state.ref_source,
            resume_layer: min_resume,
            near_flip_threshold,
            weight_cosine,
            activation_cosine: safe_cosine(g_dot_ab, g_sq_a, g_sq_b),
            rel_perturbation_a: g_sq_a.sqrt() / g_denom,
            rel_perturbation_b: g_sq_b.sqrt() / g_denom,
            rel_perturbation_sum: g_sq_sum.sqrt() / g_denom,
            max_additivity_error: max_add_err,
            mean_additivity_error: mean_add_err,
            probes: probe_rows,
            total_positions_checked: total_pos,
            total_top1_flips: total_flips,
            total_near_flips: total_near,
            certified_flip_free: total_flips == 0 && total_near == 0,
            traces: trace_summaries,
            flip_events: all_flips,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn accum_act_metrics(
    h_ref: &[f32],
    h_a: &[f32],
    h_b: &[f32],
    h_sum: &[f32],
    dot_ab: &mut f64,
    sq_a: &mut f64,
    sq_b: &mut f64,
    sq_sum: &mut f64,
    sq_ref: &mut f64,
) {
    for i in 0..h_ref.len() {
        let r = h_ref[i] as f64;
        let da = h_a[i] as f64 - r;
        let db = h_b[i] as f64 - r;
        let ds = h_sum[i] as f64 - r;
        *dot_ab += da * db;
        *sq_a += da * da;
        *sq_b += db * db;
        *sq_sum += ds * ds;
        *sq_ref += r * r;
    }
}

fn safe_cosine(dot: f64, sq_a: f64, sq_b: f64) -> f64 {
    let denom = (sq_a * sq_b).sqrt();
    if denom > 1e-12 {
        (dot / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn top1_and_margin(logits: &[f32]) -> (u32, f32) {
    let (mut best_i, mut best_v, mut second_v) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            second_v = best_v;
            best_v = v;
            best_i = i;
        } else if v > second_v {
            second_v = v;
        }
    }
    let margin = if second_v.is_finite() {
        best_v - second_v
    } else {
        0.0
    };
    (best_i as u32, margin)
}

type FourLastHidden = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);
type FourAllHidden = (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>);

#[allow(clippy::too_many_arguments)]
fn forward_four_last_hidden(
    runtime: &V3Runtime,
    cache: &PreparedCache,
    ref_fp: &str,
    ref_ops: &PreparedOperands,
    ops_a: &PreparedOperands,
    ops_b: &PreparedOperands,
    ops_sum: &PreparedOperands,
    prompt_ids: &[u32],
    min_resume: Option<usize>,
) -> Result<FourLastHidden, LqlError> {
    let (r_all, a_all, b_all, s_all) = forward_four_all_hidden(
        runtime, cache, ref_fp, ref_ops, ops_a, ops_b, ops_sum, prompt_ids, min_resume,
    )?;
    let last = prompt_ids.len() - 1;
    let be = runtime.backend();
    Ok((
        ref_ops.apply_final_norm(be, &r_all[last]),
        ops_a.apply_final_norm(be, &a_all[last]),
        ops_b.apply_final_norm(be, &b_all[last]),
        ops_sum.apply_final_norm(be, &s_all[last]),
    ))
}

#[allow(clippy::too_many_arguments)]
fn forward_four_all_hidden(
    runtime: &V3Runtime,
    cache: &PreparedCache,
    ref_fp: &str,
    ref_ops: &PreparedOperands,
    ops_a: &PreparedOperands,
    ops_b: &PreparedOperands,
    ops_sum: &PreparedOperands,
    prompt_ids: &[u32],
    min_resume: Option<usize>,
) -> Result<FourAllHidden, LqlError> {
    let (r_rows, resume_data) = if let Some(rl) = min_resume {
        if let Some((cl, ckpt)) = cache.get_state_layer_at_most(ref_fp, prompt_ids, rl) {
            let want_rl = (cl < rl).then_some(rl);
            let (rows, cap) = run_all_post_layer(
                runtime,
                ref_ops,
                prompt_ids,
                Some((cl, ckpt.rows.as_slice())),
                want_rl,
            )?;
            let res = match cap {
                Some(r) => Some((rl, r)),
                None => Some((cl, ckpt.rows.clone())),
            };
            (rows, res)
        } else {
            let (rows, cap) = run_all_post_layer(runtime, ref_ops, prompt_ids, None, Some(rl))?;
            (rows, cap.map(|r| (rl, r)))
        }
    } else {
        let (rows, _) = run_all_post_layer(runtime, ref_ops, prompt_ids, None, None)?;
        (rows, None)
    };
    let res_ref = resume_data.as_ref().map(|(l, r)| (*l, r.as_slice()));
    let (a_rows, _) = run_all_post_layer(runtime, ops_a, prompt_ids, res_ref, None)?;
    let (b_rows, _) = run_all_post_layer(runtime, ops_b, prompt_ids, res_ref, None)?;
    let (s_rows, _) = run_all_post_layer(runtime, ops_sum, prompt_ids, res_ref, None)?;
    Ok((r_rows, a_rows, b_rows, s_rows))
}

type PostLayerOut = (Vec<Vec<f32>>, Option<Vec<Vec<f32>>>);

fn run_all_post_layer(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prompt_ids: &[u32],
    resume: Option<(usize, &[Vec<f32>])>,
    capture_layer: Option<usize>,
) -> Result<PostLayerOut, LqlError> {
    let plan = runtime.plan();
    let last_layer = plan.layers.len().saturating_sub(1);
    let mut kv = v3_continuation(runtime)?.build();
    let mut tap_req = BatchTapRequest::default();
    if let Some(cl) = capture_layer {
        tap_req.layer_inputs.insert(cl);
    }
    let mut tap_out = BatchTapOutput::default();
    let mut final_rows: Option<Vec<Vec<f32>>> = None;

    let mut sink = |event: PlaneEvent| {
        if let PlaneEvent::Layer { index, trace } = event {
            if index == last_layer {
                if let Plane::Rows(rows) = &trace.post_layer {
                    final_rows = Some(rows.clone());
                }
            }
        }
        Ok(())
    };
    let rp = resume.map(|(l, rows)| ResumePoint {
        next_layer: l,
        hidden: Plane::Rows(rows.to_vec()),
    });
    let taps = capture_layer.map(|_| (&tap_req, &mut tap_out));
    prefill_prepared_hidden_resumed(
        plan,
        ops,
        prompt_ids,
        runtime.backend(),
        &mut *kv,
        rp,
        &mut sink,
        taps,
    )
    .map_err(|e| LqlError::exec("superposition_audit forward failed", e))?;

    let cap = capture_layer.and_then(|cl| tap_out.layer_inputs.remove(&cl));
    let rows = final_rows.ok_or_else(|| {
        LqlError::Execution("superposition_audit: missing final-layer residual rows".into())
    })?;
    Ok((rows, cap))
}

fn resolve_trace_bound(raw: isize, seq_len: usize, allow_end: bool) -> Result<usize, LqlError> {
    let resolved = if raw < 0 { seq_len as isize + raw } else { raw };
    let max_v = if allow_end {
        seq_len
    } else {
        seq_len.saturating_sub(1)
    };
    if resolved < 0 || (resolved as usize) > max_v {
        return Err(LqlError::Execution(format!(
            "superposition_audit: trace bound {raw} out of range for prompt length {seq_len}"
        )));
    }
    Ok(resolved as usize)
}
