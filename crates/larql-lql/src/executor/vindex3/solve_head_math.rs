//! Helper traversal, exact RMSNorm/LayerNorm VJP, ballast masking, and linear-system
//! routines for [`super::solve_head_delta`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use larql_inference::vindex3::PlaneEvent;
use larql_models::config::NormType;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    execute_prepared_prefill_position_exits_resumed,
    execute_prepared_prefill_position_exits_with_taps, prefill_prepared_hidden_resumed,
    BatchTapOutput, BatchTapRequest, Plane, ResumePoint,
};
use larql_vindex::format::vindex3::opplan::{ComponentOpPlan, NormOp, OperandRef};

use super::dla_math::load_two_rows;
use super::nullspace_math::{read_projectors_safetensors, NullspaceProjector};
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
    pub resume_rows: Option<Vec<Vec<f32>>>,
}

pub(super) fn build_ballast_masks(
    plan: &ComponentOpPlan,
    source: &OperandSource<'_>,
    edit_layers: &BTreeSet<usize>,
    hidden: usize,
    zero_ballast: bool,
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
            if let Some(ref pn) = plan.layers[l].post_attention_norm {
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
pub(super) fn observe_probe(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    source: &OperandSource<'_>,
    cp: &CompiledProbe,
    heads: &[(usize, usize)],
    edit_layers: &BTreeSet<usize>,
    ballast_masks: &BTreeMap<usize, Vec<bool>>,
    capture_resume_layer: Option<usize>,
    resume: Option<(usize, &[Vec<f32>])>,
) -> Result<ProbeState, LqlError> {
    let plan = runtime.plan();
    let last_pos = cp.prompt_ids.len() - 1;
    let last_layer = plan.layers.len().saturating_sub(1);
    let mut taps = BatchTapRequest::default();
    for &l in edit_layers {
        taps.attn_head_out.insert(l);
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
    for &l in edit_layers {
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

        let mask = &ballast_masks[&l];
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

    let resume_rows = capture_resume_layer.and_then(|cl| tap_out.layer_inputs.remove(&cl));
    Ok(ProbeState {
        logit_diff,
        u_by_layer,
        act_by_head,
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

/// Optional per-layer AlphaEdit nullspace projectors (`P_⊥^(L)`) and collected trace activations
/// for nullspace-constrained `solve_head_delta`.
pub(super) struct HeadNullspaceBundle {
    pub projectors_by_layer: BTreeMap<usize, NullspaceProjector>,
    pub samples_by_layer: BTreeMap<usize, Vec<Vec<f32>>>,
    pub tokens_collected: usize,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_head_nullspace_projectors(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    tokenizer: &larql_inference::tokenizers::Tokenizer,
    bos_token: Option<u32>,
    heads_by_layer: &BTreeMap<usize, Vec<usize>>,
    head_dim_by_layer: &BTreeMap<usize, usize>,
    nullspace_traces: &[String],
    nullspace_rel_lam: f64,
    projector_path: Option<&str>,
) -> Result<Option<HeadNullspaceBundle>, LqlError> {
    if projector_path.is_none() && nullspace_traces.is_empty() {
        return Ok(None);
    }
    if projector_path.is_some() && !nullspace_traces.is_empty() {
        return Err(LqlError::Execution(
            "solve_head_delta: pass either `nullspace_traces` or `projector_path`, not both".into(),
        ));
    }

    if let Some(p) = projector_path {
        let loaded = read_projectors_safetensors(Path::new(p))?;
        let mut projectors_by_layer = BTreeMap::new();
        for (&l, hs) in heads_by_layer {
            let key = format!("layers.{l}.o_proj.projector");
            let (shape, vals) = loaded.get(&key).ok_or_else(|| {
                LqlError::Execution(format!(
                    "solve_head_delta: projector file `{p}` missing tensor `{key}`"
                ))
            })?;
            if shape.len() != 2 || shape[0] != shape[1] {
                return Err(LqlError::Execution(format!(
                    "solve_head_delta: `{key}` must be square 2D, got shape {shape:?}"
                )));
            }
            let hd = head_dim_by_layer[&l];
            let mut indices = Vec::with_capacity(hs.len() * hd);
            for &h in hs {
                for k in 0..hd {
                    indices.push(h * hd + k);
                }
            }
            let proj = NullspaceProjector::from_dense_submatrix(vals, shape[0], &indices)?;
            projectors_by_layer.insert(l, proj);
        }
        return Ok(Some(HeadNullspaceBundle {
            projectors_by_layer,
            samples_by_layer: BTreeMap::new(),
            tokens_collected: 0,
        }));
    }

    if !nullspace_rel_lam.is_finite() || nullspace_rel_lam <= 0.0 {
        return Err(LqlError::Execution(format!(
            "solve_head_delta nullspace_rel_lam must be finite and > 0, got {nullspace_rel_lam}"
        )));
    }
    let plan = runtime.plan();
    let mut tap_req = BatchTapRequest::default();
    for &l in heads_by_layer.keys() {
        tap_req.attn_head_out.insert(l);
    }

    let mut samples_by_layer: BTreeMap<usize, Vec<Vec<f32>>> = BTreeMap::new();
    let mut tokens_collected = 0usize;
    for (ti, text) in nullspace_traces.iter().enumerate() {
        let prompt_ids = encode_raw_prompt(tokenizer, text, bos_token)?;
        if prompt_ids.is_empty() {
            return Err(LqlError::Execution(format!(
                "solve_head_delta: nullspace trace {ti} encoded to zero tokens"
            )));
        }
        tokens_collected += prompt_ids.len();
        let mut kv = v3_continuation(runtime)?.build();
        let mut tap_out = BatchTapOutput::default();
        prefill_prepared_hidden_resumed(
            plan,
            ops,
            &prompt_ids,
            runtime.backend(),
            &mut *kv,
            None,
            &mut |_| Ok(()),
            Some((&tap_req, &mut tap_out)),
        )
        .map_err(|e| LqlError::exec("solve_head_delta nullspace trace forward failed", e))?;

        for (&l, hs) in heads_by_layer {
            let hd = head_dim_by_layer[&l];
            let rows = tap_out.attn_head_out.remove(&l).ok_or_else(|| {
                LqlError::Execution(format!(
                    "solve_head_delta: missing attn_head_out tap at L{l}"
                ))
            })?;
            let entry = samples_by_layer.entry(l).or_default();
            for row in rows {
                let mut packed = Vec::with_capacity(hs.len() * hd);
                for &h in hs {
                    packed.extend_from_slice(&row[h * hd..(h + 1) * hd]);
                }
                entry.push(packed);
            }
        }
    }

    let mut projectors_by_layer = BTreeMap::new();
    for (&l, samples) in &samples_by_layer {
        let proj = NullspaceProjector::from_activations(samples, nullspace_rel_lam)?;
        projectors_by_layer.insert(l, proj);
    }
    Ok(Some(HeadNullspaceBundle {
        projectors_by_layer,
        samples_by_layer,
        tokens_collected,
    }))
}
