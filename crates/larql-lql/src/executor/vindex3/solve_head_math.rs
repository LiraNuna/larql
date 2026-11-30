//! Helper traversal, exact RMSNorm/LayerNorm VJP, ballast masking, and linear-system
//! routines for [`super::solve_head_delta`].

use std::collections::{BTreeMap, BTreeSet};

use larql_inference::vindex3::PlaneEvent;
use larql_models::config::NormType;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    execute_prepared_prefill_position_exits_resumed,
    execute_prepared_prefill_position_exits_with_taps, BatchTapRequest, Plane, ResumePoint,
};
use larql_vindex::format::vindex3::opplan::{ComponentOpPlan, NormOp, OperandRef};

use super::dla_math::{load_two_rows, resolve_dla_target};
use super::solve_head_delta::{SolveProtectedConstraint, SolveTargetConstraint};
use super::{encode_raw_prompt, v3_continuation, V3Runtime};
use crate::error::LqlError;

const BALLAST_NORM_EPS: f32 = 1e-3;

pub(super) struct CompiledProbe {
    pub id: String,
    pub is_target: bool,
    pub prompt_ids: Vec<u32>,
    pub token_id_a: u32,
    pub label_a: String,
    pub token_id_b: u32,
    pub label_b: String,
    pub target_margin: Option<f32>,
    pub max_margin: Option<f32>,
    pub target_delta: Option<f32>,
    pub u_diff: Vec<f32>,
}

pub(super) struct ProbeState {
    pub logit_diff: f32,
    pub u_by_layer: BTreeMap<usize, Vec<f64>>,
    pub act_by_head: BTreeMap<(usize, usize), Vec<f64>>,
    pub u_ffn_by_layer: BTreeMap<usize, Vec<f64>>,
    pub act_ffn_by_layer: BTreeMap<usize, Vec<f64>>,
    pub resume_rows: Option<Vec<Vec<f32>>>,
}

pub(super) fn build_ballast_masks(
    plan: &ComponentOpPlan,
    source: &OperandSource<'_>,
    edit_layers: &BTreeSet<usize>,
    hidden: usize,
    zero_ballast: bool,
    is_ffn: bool,
) -> (BTreeMap<usize, Vec<bool>>, usize) {
    let mut masks = BTreeMap::new();
    let mut zeroed_total = 0usize;
    let final_norm_w = if zero_ballast {
        plan.final_norm
            .as_ref()
            .and_then(|n| source.load(&n.weight).ok())
    } else {
        None
    };
    for &l in edit_layers {
        let mut mask = vec![true; hidden];
        if zero_ballast {
            if let Some(ref fnw) = final_norm_w {
                for (r, &w) in fnw.iter().enumerate().take(hidden) {
                    if w.abs() < BALLAST_NORM_EPS {
                        mask[r] = false;
                    }
                }
            }
            let post_norm = if is_ffn {
                plan.layers[l].post_ffn_norm.as_ref()
            } else {
                plan.layers[l].post_attention_norm.as_ref()
            };
            if let Some(pn) = post_norm {
                if let Ok(pw) = source.load(&pn.weight) {
                    for (r, &w) in pw.iter().enumerate().take(hidden) {
                        if w.abs() < BALLAST_NORM_EPS {
                            mask[r] = false;
                        }
                    }
                }
            }
        }
        zeroed_total += mask.iter().filter(|&&ok| !ok).count();
        masks.insert(l, mask);
    }
    (masks, zeroed_total)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_u_diff(
    ops: &PreparedOperands,
    source: &OperandSource<'_>,
    proj: &OperandRef,
    id_a: u32,
    id_b: u32,
    vocab: usize,
    hidden: usize,
    mult: f32,
) -> Result<Vec<f32>, LqlError> {
    let (row_a, row_b) = if id_a == id_b {
        let r = ops
            .select_output_head(&[id_a])
            .and_then(|h| h.row_f32(0))
            .or_else(|_| {
                load_two_rows(source, proj, id_a as usize, id_a as usize, vocab, hidden)
                    .map(|(a, _)| a)
            })
            .map_err(|e| LqlError::exec("solve_head_delta output row read failed", e))?;
        (r.clone(), r)
    } else {
        ops.select_output_head(&[id_a, id_b])
            .and_then(|h| Ok((h.row_f32(0)?, h.row_f32(1)?)))
            .or_else(|_| load_two_rows(source, proj, id_a as usize, id_b as usize, vocab, hidden))
            .map_err(|e| LqlError::exec("solve_head_delta output rows read failed", e))?
    };
    Ok(row_a
        .iter()
        .zip(&row_b)
        .map(|(&a, &b)| (a - b) * mult)
        .collect())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_solver_probes(
    tokenizer: &larql_inference::tokenizers::Tokenizer,
    bos_token: Option<u32>,
    orig_ops: &PreparedOperands,
    orig_source: &OperandSource<'_>,
    proj: &OperandRef,
    vocab_size: usize,
    hidden: usize,
    mult: f32,
    targets: &[SolveTargetConstraint],
    protected: &[SolveProtectedConstraint],
) -> Result<Vec<CompiledProbe>, LqlError> {
    let mut compiled = Vec::with_capacity(targets.len() + protected.len());
    for t in targets {
        if t.target_margin.is_none() && t.max_margin.is_none() && t.target_delta.is_none() {
            return Err(LqlError::Execution(format!(
                "solve_head_delta target `{}` must specify `target_margin`, `max_margin`, or `target_delta`",
                t.id
            )));
        }
        if t.target_delta.is_some() && (t.target_margin.is_some() || t.max_margin.is_some()) {
            return Err(LqlError::Execution(format!(
                "solve_head_delta target `{}` cannot combine `target_delta` with `target_margin`/`max_margin`",
                t.id
            )));
        }
        if let (Some(min_m), Some(max_m)) = (t.target_margin, t.max_margin) {
            if min_m > max_m {
                return Err(LqlError::Execution(format!(
                    "solve_head_delta target `{}` has target_margin ({min_m}) > max_margin ({max_m})",
                    t.id
                )));
            }
        }
        let prompt_ids = encode_raw_prompt(tokenizer, &t.prompt, bos_token)?;
        if prompt_ids.is_empty() {
            return Err(LqlError::Execution(format!(
                "solve_head_delta target `{}` encoded to zero tokens",
                t.id
            )));
        }
        let (id_a, label_a) = resolve_dla_target(tokenizer, &t.target_a, "FOR", vocab_size)?;
        let (id_b, label_b) = resolve_dla_target(tokenizer, &t.target_b, "VS", vocab_size)?;
        let u_diff = load_u_diff(
            orig_ops, orig_source, proj, id_a, id_b, vocab_size, hidden, mult,
        )?;
        compiled.push(CompiledProbe {
            id: t.id.clone(),
            is_target: true,
            prompt_ids,
            token_id_a: id_a,
            label_a,
            token_id_b: id_b,
            label_b,
            target_margin: t.target_margin,
            max_margin: t.max_margin,
            target_delta: t.target_delta,
            u_diff,
        });
    }
    for p in protected {
        let prompt_ids = encode_raw_prompt(tokenizer, &p.prompt, bos_token)?;
        if prompt_ids.is_empty() {
            return Err(LqlError::Execution(format!(
                "solve_head_delta protected `{}` encoded to zero tokens",
                p.id
            )));
        }
        let (id_a, label_a) = resolve_dla_target(tokenizer, &p.target_a, "FOR", vocab_size)?;
        let (id_b, label_b) = resolve_dla_target(tokenizer, &p.target_b, "VS", vocab_size)?;
        let u_diff = load_u_diff(
            orig_ops, orig_source, proj, id_a, id_b, vocab_size, hidden, mult,
        )?;
        compiled.push(CompiledProbe {
            id: p.id.clone(),
            is_target: false,
            prompt_ids,
            token_id_a: id_a,
            label_a,
            token_id_b: id_b,
            label_b,
            target_margin: None,
            max_margin: None,
            target_delta: Some(0.0),
            u_diff,
        });
    }
    Ok(compiled)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn observe_probe(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    source: &OperandSource<'_>,
    cp: &CompiledProbe,
    heads: &[(usize, usize)],
    attn_edit_layers: &BTreeSet<usize>,
    attn_ballast_masks: &BTreeMap<usize, Vec<bool>>,
    ffn_cols_by_layer: &BTreeMap<usize, Vec<usize>>,
    ffn_ballast_masks: &BTreeMap<usize, Vec<bool>>,
    capture_resume_layer: Option<usize>,
    resume: Option<(usize, &[Vec<f32>])>,
) -> Result<ProbeState, LqlError> {
    let plan = runtime.plan();
    let last_pos = cp.prompt_ids.len() - 1;
    let last_layer = plan.layers.len().saturating_sub(1);
    let mut taps = BatchTapRequest::default();
    for &l in attn_edit_layers {
        taps.attn_head_out.insert(l);
    }
    for &l in ffn_cols_by_layer.keys() {
        taps.ffn_down_input.insert(l);
        if plan.layers[l].post_ffn_norm.is_some() {
            taps.ffn_down_output.insert(l);
        }
    }
    if let Some(cl) = capture_resume_layer {
        taps.layer_inputs.insert(cl);
    }

    let mut pre_final: Option<Vec<f32>> = None;
    let mut sink = |event: PlaneEvent| {
        if let PlaneEvent::Layer { index, trace } = event {
            if index == last_layer {
                if let Plane::Rows(rows) = &trace.post_layer {
                    pre_final = rows.last().cloned();
                }
            }
        }
        Ok(())
    };

    let mut kv = v3_continuation(runtime)?.build();
    let (observed, mut tap_out) = if let Some((rl, rows)) = resume {
        let rp = ResumePoint {
            next_layer: rl,
            hidden: Plane::Rows(rows.to_vec()),
        };
        execute_prepared_prefill_position_exits_resumed(
            plan,
            ops,
            &cp.prompt_ids,
            runtime.backend(),
            &mut *kv,
            Some(rp),
            &[last_pos],
            &taps,
            &mut sink,
        )
        .map_err(|e| LqlError::exec("solve_head_delta resumed forward failed", e))?
    } else {
        execute_prepared_prefill_position_exits_with_taps(
            plan,
            ops,
            &cp.prompt_ids,
            runtime.backend(),
            &mut *kv,
            &[last_pos],
            &taps,
            &mut sink,
        )
        .map_err(|e| LqlError::exec("solve_head_delta forward failed", e))?
    };

    let exit = observed
        .exits
        .first()
        .ok_or_else(|| LqlError::Execution("solve_head_delta: missing exit logits".into()))?;
    let logit_diff = exit.logits[cp.token_id_a as usize] - exit.logits[cp.token_id_b as usize];
    let pre_final_row = pre_final.ok_or_else(|| {
        LqlError::Execution("solve_head_delta: missing final-layer residual".into())
    })?;

    // Pull `u_diff` back through the exact Fréchet derivative (VJP) of `final_norm` at `pre_final_row`.
    let u_eff = match &plan.final_norm {
        Some(norm) => norm_vjp(source, norm, &pre_final_row, &cp.u_diff)
            .map_err(|e| LqlError::exec("solve_head_delta final_norm VJP failed", e))?,
        None => cp.u_diff.clone(),
    };

    let mut u_by_layer: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut act_by_head: BTreeMap<(usize, usize), Vec<f64>> = BTreeMap::new();
    for &l in attn_edit_layers {
        let lp = &plan.layers[l];
        let attn = lp.attention.softmax().expect("validated softmax layer");
        let head_out = tap_out
            .attn_head_out
            .get(&l)
            .and_then(|v| v.last())
            .ok_or_else(|| {
                LqlError::Execution(format!("solve_head_delta: missing attn_head_out at L{l}"))
            })?;
        let mut u_l = u_eff.clone();
        if let Some(scale) = lp.residual_scale {
            for x in &mut u_l {
                *x *= scale;
            }
        }
        if let Some(ref ls) = lp.layer_scale {
            if let Ok(vals) = source.load(ls) {
                if let Some(&s) = vals.first() {
                    for x in &mut u_l {
                        *x *= s;
                    }
                }
            }
        }
        if let Some(ref post_norm) = lp.post_attention_norm {
            let q_rows = attn.num_q_heads * attn.head_dim;
            let hidden = u_l.len();
            let w_o = ops
                .attention_o_proj_f32(plan, l)
                .or_else(|_| source.load(&attn.o))
                .map_err(|e| LqlError::exec("solve_head_delta load o_proj failed", e))?;
            let mut attn_out = vec![0.0f32; hidden];
            for (r, out_val) in attn_out.iter_mut().enumerate() {
                let row = &w_o[r * q_rows..(r + 1) * q_rows];
                let mut s = 0.0f64;
                for (&w, &a) in row.iter().zip(head_out) {
                    s += (w as f64) * (a as f64);
                }
                *out_val = s as f32;
            }
            if let Some(ref ob) = attn.o_bias {
                if let Ok(bias) = source.load(ob) {
                    for (dst, &b) in attn_out.iter_mut().zip(&bias) {
                        *dst += b;
                    }
                }
            }
            u_l = norm_vjp(source, post_norm, &attn_out, &u_l)
                .map_err(|e| LqlError::exec("solve_head_delta post_attn_norm VJP failed", e))?;
        }

        let mask = &attn_ballast_masks[&l];
        let u_masked: Vec<f64> = u_l
            .into_iter()
            .zip(mask)
            .map(|(v, &ok)| if ok { v as f64 } else { 0.0 })
            .collect();
        u_by_layer.insert(l, u_masked);

        let hd = attn.head_dim;
        for &(hl, h) in heads {
            if hl == l {
                let slice: Vec<f64> = head_out[h * hd..(h + 1) * hd]
                    .iter()
                    .map(|&v| v as f64)
                    .collect();
                act_by_head.insert((l, h), slice);
            }
        }
    }

    let mut u_ffn_by_layer: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut act_ffn_by_layer: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for (&l, cols) in ffn_cols_by_layer {
        let lp = &plan.layers[l];
        let down_in = tap_out
            .ffn_down_input
            .get(&l)
            .and_then(|v| v.last())
            .ok_or_else(|| {
                LqlError::Execution(format!("solve_head_delta: missing ffn_down_input at L{l}"))
            })?;
        let mut u_l = u_eff.clone();
        if let Some(scale) = lp.residual_scale {
            for x in &mut u_l {
                *x *= scale;
            }
        }
        if let Some(ref ls) = lp.layer_scale {
            if let Ok(vals) = source.load(ls) {
                if let Some(&s) = vals.first() {
                    for x in &mut u_l {
                        *x *= s;
                    }
                }
            }
        }
        if let Some(ref post_norm) = lp.post_ffn_norm {
            let down_out = tap_out
                .ffn_down_output
                .get(&l)
                .and_then(|v| v.last())
                .ok_or_else(|| {
                    LqlError::Execution(format!(
                        "solve_head_delta: missing ffn_down_output at L{l}"
                    ))
                })?;
            u_l = norm_vjp(source, post_norm, down_out, &u_l)
                .map_err(|e| LqlError::exec("solve_head_delta post_ffn_norm VJP failed", e))?;
        }
        let mask = &ffn_ballast_masks[&l];
        let u_masked: Vec<f64> = u_l
            .into_iter()
            .zip(mask)
            .map(|(v, &ok)| if ok { v as f64 } else { 0.0 })
            .collect();
        u_ffn_by_layer.insert(l, u_masked);
        let acts: Vec<f64> = cols.iter().map(|&c| down_in[c] as f64).collect();
        act_ffn_by_layer.insert(l, acts);
    }

    let resume_rows = capture_resume_layer.and_then(|cl| tap_out.layer_inputs.remove(&cl));
    Ok(ProbeState {
        logit_diff,
        u_by_layer,
        act_by_head,
        u_ffn_by_layer,
        act_ffn_by_layer,
        resume_rows,
    })
}

pub(super) fn dot_slice_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Exact vector-Jacobian product `J_norm(x)^T u` for RMSNorm / LayerNorm so `Δh` stays strictly
/// tangent to the normalization sphere (eliminating radial norm-waste during closed-form edits).
fn norm_vjp(
    source: &OperandSource<'_>,
    norm: &NormOp,
    x: &[f32],
    u: &[f32],
) -> Result<Vec<f32>, larql_vindex::VindexError> {
    let n = x.len();
    let weights = source.load(&norm.weight)?;
    let offset = norm.weight_offset as f64;
    let eps = norm.eps;

    match norm.kind {
        NormType::RmsNorm => {
            let mut mean_sq = 0.0f64;
            for &xi in x {
                mean_sq += (xi as f64) * (xi as f64);
            }
            mean_sq /= n.max(1) as f64;
            let inv_rms = 1.0 / (mean_sq + eps).sqrt();
            let mut wu_dot_x = 0.0f64;
            let mut wu = Vec::with_capacity(n);
            for i in 0..n {
                let g = (weights[i] as f64 + offset) * (u[i] as f64);
                wu.push(g);
                wu_dot_x += g * (x[i] as f64);
            }
            let radial = wu_dot_x / ((mean_sq + eps) * n.max(1) as f64);
            Ok((0..n)
                .map(|i| (inv_rms * (wu[i] - radial * (x[i] as f64))) as f32)
                .collect())
        }
        NormType::LayerNorm => {
            let mean: f64 = x.iter().map(|&v| v as f64).sum::<f64>() / n.max(1) as f64;
            let mut var = 0.0f64;
            for &xi in x {
                let d = xi as f64 - mean;
                var += d * d;
            }
            var /= n.max(1) as f64;
            let inv_std = 1.0 / (var + eps).sqrt();
            let mut wu = Vec::with_capacity(n);
            let mut sum_wu = 0.0f64;
            let mut sum_wu_dx = 0.0f64;
            for i in 0..n {
                let g = (weights[i] as f64 + offset) * (u[i] as f64);
                wu.push(g);
                sum_wu += g;
                sum_wu_dx += g * (x[i] as f64 - mean);
            }
            let mean_wu = sum_wu / n.max(1) as f64;
            let radial = sum_wu_dx / ((var + eps) * n.max(1) as f64);
            Ok((0..n)
                .map(|i| (inv_std * (wu[i] - mean_wu - radial * (x[i] as f64 - mean))) as f32)
                .collect())
        }
    }
}

/// Constraint type for one row of the closed-form dual QP in [`solve_dual_qp`].
#[derive(Debug, Clone, Copy)]
pub(super) enum ConstraintKind {
    /// One-sided lower bound `Δy_k >= lo` (`α_k >= 0`).
    LowerBound(f64),
    /// One-sided upper bound `Δy_k <= hi` (`α_k <= 0`).
    UpperBound(f64),
    /// Two-sided box `lo <= Δy_k <= hi` (`α_k > 0` at lower, `< 0` at upper, `0` strictly inside).
    Box(f64, f64),
    /// Hard equality `Δy_k == eq` (`α_k` unconstrained).
    Equality(f64),
}

/// Exact non-negative constraint violation `>= 0.0` for stopping and reporting.
pub(super) fn constraint_violation(cp: &CompiledProbe, before: f32, cur: f32) -> f32 {
    if !cp.is_target {
        (before - cur).abs()
    } else {
        match (cp.target_margin, cp.max_margin) {
            (Some(lo), Some(hi)) => (lo - cur).max(0.0).max((cur - hi).max(0.0)),
            (Some(lo), None) => (lo - cur).max(0.0),
            (None, Some(hi)) => (cur - hi).max(0.0),
            (None, None) => (before + cp.target_delta.unwrap_or(0.0) - cur).abs(),
        }
    }
}

/// Solve the strictly convex dual QP over SPD Gram matrix `G`:
/// - `LowerBound(lo)`: `(G α)_k >= lo`, `α_k >= 0`, `α_k ((G α)_k - lo) == 0`
/// - `UpperBound(hi)`: `(G α)_k <= hi`, `α_k <= 0`, `α_k ((G α)_k - hi) == 0`
/// - `Box(lo, hi)`:    `lo <= (G α)_k <= hi`
/// - `Equality(eq)`:   `(G α)_k == eq`, `α_k` free
///
/// Uses incremental Projected Gauss-Seidel followed by exact active-set linear polish so
/// overshooting inequalities cost zero norm budget while active constraints hit machine precision.
pub(super) fn solve_dual_qp(
    gram: &[Vec<f64>],
    constraints: &[ConstraintKind],
) -> Result<Vec<f64>, LqlError> {
    let m = constraints.len();
    if m == 0 {
        return Ok(Vec::new());
    }
    if constraints
        .iter()
        .all(|c| matches!(c, ConstraintKind::Equality(_)))
    {
        let rhs: Vec<f64> = constraints
            .iter()
            .map(|c| match *c {
                ConstraintKind::Equality(v) => v,
                _ => unreachable!(),
            })
            .collect();
        return solve_linear_system(gram.to_vec(), rhs);
    }

    for (k, row) in gram.iter().enumerate() {
        if !row[k].is_finite() || row[k] <= 1e-18 {
            return Err(LqlError::Execution(format!(
                "solve_head_delta: non-positive Gram diagonal G[{k}][{k}]={} (increase `ridge`)",
                row[k]
            )));
        }
    }

    let mut alpha = vec![0.0f64; m];
    let mut g_alpha = vec![0.0f64; m];
    let run_pgs = |alpha: &mut [f64], g_alpha: &mut [f64], max_iters: usize| {
        for _ in 0..max_iters {
            let mut max_da = 0.0f64;
            for (k, &c) in constraints.iter().enumerate() {
                let diag = gram[k][k];
                let old_a = alpha[k];
                let s_k = g_alpha[k] - diag * old_a;
                let new_a = match c {
                    ConstraintKind::LowerBound(lo) => ((lo - s_k) / diag).max(0.0),
                    ConstraintKind::UpperBound(hi) => ((hi - s_k) / diag).min(0.0),
                    ConstraintKind::Box(lo, hi) => {
                        if s_k < lo {
                            (lo - s_k) / diag
                        } else if s_k > hi {
                            (hi - s_k) / diag
                        } else {
                            0.0
                        }
                    }
                    ConstraintKind::Equality(eq) => (eq - s_k) / diag,
                };
                let da = new_a - old_a;
                if da != 0.0 {
                    alpha[k] = new_a;
                    let col_k = &gram[k]; // `gram` is symmetric, so row k == col k
                    for (ga, &g_jk) in g_alpha.iter_mut().zip(col_k) {
                        *ga += g_jk * da;
                    }
                    max_da = max_da.max(da.abs());
                }
            }
            if max_da < 1e-11 {
                break;
            }
        }
    };

    run_pgs(&mut alpha, &mut g_alpha, 6000);

    // Active-set exact linear polish on `{k : Equality || alpha[k] != 0}` for `1e-14` accuracy.
    let mut active: Vec<(usize, f64)> = Vec::new();
    for (k, &c) in constraints.iter().enumerate() {
        match c {
            ConstraintKind::Equality(eq) => active.push((k, eq)),
            ConstraintKind::LowerBound(lo) if alpha[k] > 1e-12 => active.push((k, lo)),
            ConstraintKind::UpperBound(hi) if alpha[k] < -1e-12 => active.push((k, hi)),
            ConstraintKind::Box(lo, _) if alpha[k] > 1e-12 => active.push((k, lo)),
            ConstraintKind::Box(_, hi) if alpha[k] < -1e-12 => active.push((k, hi)),
            _ => {}
        }
    }
    if !active.is_empty() {
        let na = active.len();
        let mut sub_g = vec![vec![0.0f64; na]; na];
        let mut sub_b = Vec::with_capacity(na);
        for (i, &(ki, rhs)) in active.iter().enumerate() {
            sub_b.push(rhs);
            for (j, &(kj, _)) in active.iter().enumerate() {
                sub_g[i][j] = gram[ki][kj];
            }
        }
        if let Ok(sol_a) = solve_linear_system(sub_g, sub_b) {
            let mut cand = vec![0.0f64; m];
            for (&(k, _), &v) in active.iter().zip(&sol_a) {
                cand[k] = v;
            }
            let signs_ok = constraints.iter().enumerate().all(|(k, &c)| match c {
                ConstraintKind::LowerBound(_) => cand[k] >= -1e-9,
                ConstraintKind::UpperBound(_) => cand[k] <= 1e-9,
                ConstraintKind::Box(_, _) | ConstraintKind::Equality(_) => true,
            });
            if signs_ok {
                let mut cand_ga = vec![0.0f64; m];
                for (i, row) in gram.iter().enumerate() {
                    cand_ga[i] = row.iter().zip(&cand).map(|(a, b)| a * b).sum();
                }
                let primal_ok = constraints.iter().enumerate().all(|(k, &c)| match c {
                    ConstraintKind::LowerBound(lo) => cand_ga[k] >= lo - 1e-7,
                    ConstraintKind::UpperBound(hi) => cand_ga[k] <= hi + 1e-7,
                    ConstraintKind::Box(lo, hi) => cand_ga[k] >= lo - 1e-7 && cand_ga[k] <= hi + 1e-7,
                    ConstraintKind::Equality(eq) => (cand_ga[k] - eq).abs() <= 1e-7,
                });
                if primal_ok {
                    for (k, &c) in constraints.iter().enumerate() {
                        match c {
                            ConstraintKind::LowerBound(_) if cand[k] < 0.0 => cand[k] = 0.0,
                            ConstraintKind::UpperBound(_) if cand[k] > 0.0 => cand[k] = 0.0,
                            _ => {}
                        }
                    }
                    return Ok(cand);
                }
            }
        }
    }

    Ok(alpha)
}

/// Solve `A x = b` via Gaussian elimination with partial pivoting in `f64`.
pub(super) fn solve_linear_system(
    mut a: Vec<Vec<f64>>,
    mut b: Vec<f64>,
) -> Result<Vec<f64>, LqlError> {
    let n = b.len();
    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_val = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > pivot_val {
                pivot_val = v;
                pivot_row = r;
            }
        }
        if pivot_val < 1e-18 {
            return Err(LqlError::Execution(
                "solve_head_delta: singular Gram matrix (increase `ridge` or add more heads)"
                    .into(),
            ));
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        let (head_rows, tail_rows) = a.split_at_mut(col + 1);
        let pivot_slice = &head_rows[col][col..n];
        for (offset, row) in tail_rows.iter_mut().enumerate() {
            let r = col + 1 + offset;
            let factor = row[col] / diag;
            if factor == 0.0 {
                continue;
            }
            for (dst, &pv) in row[col..n].iter_mut().zip(pivot_slice) {
                *dst -= factor * pv;
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
    }
    Ok(x)
}

/// Assemble dense `o_proj` and FFN `w2` tensor delta maps ready for `apply_dense_deltas_to_overlay`.
#[allow(clippy::too_many_arguments)]
pub(super) fn assemble_solver_tensor_deltas(
    hidden: usize,
    heads_by_layer: &BTreeMap<usize, Vec<usize>>,
    head_dim_by_layer: &BTreeMap<usize, usize>,
    q_rows_by_layer: &BTreeMap<usize, usize>,
    o_key_by_layer: &BTreeMap<usize, (String, String)>,
    head_deltas: &BTreeMap<(usize, usize), Vec<f64>>,
    ffn_cols_by_layer: &BTreeMap<usize, Vec<usize>>,
    inter_by_layer: &BTreeMap<usize, usize>,
    w2_key_by_layer: &BTreeMap<usize, (String, String)>,
    ffn_deltas: &BTreeMap<(usize, usize), Vec<f64>>,
) -> BTreeMap<(String, String), Vec<f64>> {
    let mut tensor_deltas: BTreeMap<(String, String), Vec<f64>> = BTreeMap::new();
    for (&l, hs) in heads_by_layer {
        let q_rows = q_rows_by_layer[&l];
        let hd = head_dim_by_layer[&l];
        let mut full = vec![0.0f64; hidden * q_rows];
        for &h in hs {
            let hbuf = &head_deltas[&(l, h)];
            let col_off = h * hd;
            for r in 0..hidden {
                let src = &hbuf[r * hd..(r + 1) * hd];
                let dst = &mut full[r * q_rows + col_off..r * q_rows + col_off + hd];
                dst.copy_from_slice(src);
            }
        }
        tensor_deltas.insert(o_key_by_layer[&l].clone(), full);
    }
    for (&l, cols) in ffn_cols_by_layer {
        let inter = inter_by_layer[&l];
        let mut full = vec![0.0f64; hidden * inter];
        for &c in cols {
            let cbuf = &ffn_deltas[&(l, c)];
            for (r, &val) in cbuf.iter().enumerate() {
                full[r * inter + c] = val;
            }
        }
        tensor_deltas.insert(w2_key_by_layer[&l].clone(), full);
    }
    tensor_deltas
}
