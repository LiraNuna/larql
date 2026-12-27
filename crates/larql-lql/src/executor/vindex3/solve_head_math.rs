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
use larql_vindex::format::vindex3::opplan::{ComponentOpPlan, LayerFfn, NormOp, OperandRef};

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
}

/// Unique prompt group deduplicating multi-rival constraints that share the exact same `prompt_ids`.
pub(super) struct PromptGroup {
    pub prompt_ids: Vec<u32>,
    pub probe_indices: Vec<usize>,
}

pub(super) fn group_unique_prompts(compiled: &[CompiledProbe]) -> Vec<PromptGroup> {
    let mut index_by_ids: BTreeMap<&[u32], usize> = BTreeMap::new();
    let mut groups: Vec<PromptGroup> = Vec::new();
    for (k, cp) in compiled.iter().enumerate() {
        if let Some(&g) = index_by_ids.get(cp.prompt_ids.as_slice()) {
            groups[g].probe_indices.push(k);
        } else {
            let g = groups.len();
            index_by_ids.insert(cp.prompt_ids.as_slice(), g);
            groups.push(PromptGroup {
                prompt_ids: cp.prompt_ids.clone(),
                probe_indices: vec![k],
            });
        }
    }
    groups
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
            orig_ops,
            orig_source,
            proj,
            id_a,
            id_b,
            vocab_size,
            hidden,
            mult,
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
            orig_ops,
            orig_source,
            proj,
            id_a,
            id_b,
            vocab_size,
            hidden,
            mult,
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

pub(super) type ResumeRows = Option<Vec<Vec<f32>>>;

/// Observe all probes deduplicated by unique `prompt_ids` — running ONE forward pass (and ONE
/// `W_o * head_out` projection per post-attn-norm layer) per unique prompt rather than per rival.
#[allow(clippy::too_many_arguments)]
pub(super) fn observe_probes_dedup(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    source: &OperandSource<'_>,
    compiled: &[CompiledProbe],
    groups: &[PromptGroup],
    heads: &[(usize, usize)],
    attn_edit_layers: &BTreeSet<usize>,
    attn_ballast_masks: &BTreeMap<usize, Vec<bool>>,
    ffn_cols_by_layer: &BTreeMap<usize, Vec<usize>>,
    ffn_ballast_masks: &BTreeMap<usize, Vec<bool>>,
    capture_resume_layer: Option<usize>,
    resume_cache: Option<(usize, &[ResumeRows])>,
) -> Result<(Vec<ProbeState>, Vec<ResumeRows>), LqlError> {
    let plan = runtime.plan();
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

    // Preload `o_proj` weights once for any layer requiring `post_attention_norm` VJP.
    let mut w_o_by_layer: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    for &l in attn_edit_layers {
        let lp = &plan.layers[l];
        if lp.post_attention_norm.is_some() {
            let attn = lp.attention.softmax().expect("validated softmax layer");
            let w_o = ops
                .attention_o_proj_f32(plan, l)
                .or_else(|_| source.load(&attn.o))
                .map_err(|e| LqlError::exec("solve_head_delta load o_proj failed", e))?;
            w_o_by_layer.insert(l, w_o);
        }
    }

    let m = compiled.len();
    let mut states_opt: Vec<Option<ProbeState>> = (0..m).map(|_| None).collect();
    let mut captured_resumes: Vec<Option<Vec<Vec<f32>>>> = Vec::with_capacity(groups.len());

    for (gi, grp) in groups.iter().enumerate() {
        let last_pos = grp.prompt_ids.len() - 1;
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
        let res_pt =
            resume_cache.and_then(|(rl, cache)| cache[gi].as_deref().map(|rows| (rl, rows)));
        let (observed, mut tap_out) = if let Some((rl, rows)) = res_pt {
            let rp = ResumePoint {
                next_layer: rl,
                hidden: Plane::Rows(rows.to_vec()),
            };
            execute_prepared_prefill_position_exits_resumed(
                plan,
                ops,
                &grp.prompt_ids,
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
                &grp.prompt_ids,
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
        let pre_final_row = pre_final.ok_or_else(|| {
            LqlError::Execution("solve_head_delta: missing final-layer residual".into())
        })?;
        let hidden = pre_final_row.len();

        // Compute shared per-prompt activations and pre-post_attn_norm vectors ONCE.
        let mut act_by_head_shared: BTreeMap<(usize, usize), Vec<f64>> = BTreeMap::new();
        let mut attn_out_by_layer: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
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
            let hd = attn.head_dim;
            for &(hl, h) in heads {
                if hl == l {
                    act_by_head_shared.insert(
                        (l, h),
                        head_out[h * hd..(h + 1) * hd]
                            .iter()
                            .map(|&v| v as f64)
                            .collect(),
                    );
                }
            }
            if lp.post_attention_norm.is_some() {
                let q_rows = attn.num_q_heads * hd;
                let w_o = &w_o_by_layer[&l];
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
                attn_out_by_layer.insert(l, attn_out);
            }
        }

        let mut act_ffn_shared: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        let mut down_out_by_layer: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        for (&l, cols) in ffn_cols_by_layer {
            let down_in = tap_out
                .ffn_down_input
                .get(&l)
                .and_then(|v| v.last())
                .ok_or_else(|| {
                    LqlError::Execution(format!("solve_head_delta: missing ffn_down_input at L{l}"))
                })?;
            act_ffn_shared.insert(l, cols.iter().map(|&c| down_in[c] as f64).collect());
            if plan.layers[l].post_ffn_norm.is_some() {
                let down_out = tap_out
                    .ffn_down_output
                    .get(&l)
                    .and_then(|v| v.last())
                    .ok_or_else(|| {
                        LqlError::Execution(format!(
                            "solve_head_delta: missing ffn_down_output at L{l}"
                        ))
                    })?;
                down_out_by_layer.insert(l, down_out.clone());
            }
        }

        for &k in &grp.probe_indices {
            let cp = &compiled[k];
            let logit_diff =
                exit.logits[cp.token_id_a as usize] - exit.logits[cp.token_id_b as usize];
            let u_eff = match &plan.final_norm {
                Some(norm) => norm_vjp(source, norm, &pre_final_row, &cp.u_diff)
                    .map_err(|e| LqlError::exec("solve_head_delta final_norm VJP failed", e))?,
                None => cp.u_diff.clone(),
            };

            let mut u_by_layer: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
            for &l in attn_edit_layers {
                let lp = &plan.layers[l];
                let mut u_l = scale_layer_u(&u_eff, lp, source);
                if let Some(ref post_norm) = lp.post_attention_norm {
                    u_l =
                        norm_vjp(source, post_norm, &attn_out_by_layer[&l], &u_l).map_err(|e| {
                            LqlError::exec("solve_head_delta post_attn_norm VJP failed", e)
                        })?;
                }
                let mask = &attn_ballast_masks[&l];
                u_by_layer.insert(
                    l,
                    u_l.into_iter()
                        .zip(mask)
                        .map(|(v, &ok)| if ok { v as f64 } else { 0.0 })
                        .collect(),
                );
            }

            let mut u_ffn_by_layer: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
            for &l in ffn_cols_by_layer.keys() {
                let lp = &plan.layers[l];
                let mut u_l = scale_layer_u(&u_eff, lp, source);
                if let Some(ref post_norm) = lp.post_ffn_norm {
                    u_l =
                        norm_vjp(source, post_norm, &down_out_by_layer[&l], &u_l).map_err(|e| {
                            LqlError::exec("solve_head_delta post_ffn_norm VJP failed", e)
                        })?;
                }
                let mask = &ffn_ballast_masks[&l];
                u_ffn_by_layer.insert(
                    l,
                    u_l.into_iter()
                        .zip(mask)
                        .map(|(v, &ok)| if ok { v as f64 } else { 0.0 })
                        .collect(),
                );
            }

            states_opt[k] = Some(ProbeState {
                logit_diff,
                u_by_layer,
                act_by_head: act_by_head_shared.clone(),
                u_ffn_by_layer,
                act_ffn_by_layer: act_ffn_shared.clone(),
            });
        }

        captured_resumes.push(capture_resume_layer.and_then(|cl| tap_out.layer_inputs.remove(&cl)));
    }

    let states = states_opt
        .into_iter()
        .map(|s| s.expect("every probe belongs to a prompt group"))
        .collect();
    Ok((states, captured_resumes))
}

pub(super) fn scale_layer_u(
    u_eff: &[f32],
    lp: &larql_vindex::format::vindex3::opplan::LayerPlan,
    source: &OperandSource<'_>,
) -> Vec<f32> {
    let mut u_l = u_eff.to_vec();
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
    u_l
}

pub(super) fn dot_slice_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Exact vector-Jacobian product `J_norm(x)^T u` for RMSNorm / LayerNorm so `Δh` stays strictly
/// tangent to the normalization sphere (eliminating radial norm-waste during closed-form edits).
pub(super) fn norm_vjp(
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

pub(super) struct ValidatedSolverTargets {
    pub heads: Vec<(usize, usize)>,
    pub attn_edit_layers: BTreeSet<usize>,
    pub heads_by_layer: BTreeMap<usize, Vec<usize>>,
    pub head_dim_by_layer: BTreeMap<usize, usize>,
    pub q_rows_by_layer: BTreeMap<usize, usize>,
    pub o_key_by_layer: BTreeMap<usize, (String, String)>,
    pub ffn_columns: Vec<(usize, usize)>,
    pub ffn_edit_layers: BTreeSet<usize>,
    pub ffn_cols_by_layer: BTreeMap<usize, Vec<usize>>,
    pub inter_by_layer: BTreeMap<usize, usize>,
    pub w2_key_by_layer: BTreeMap<usize, (String, String)>,
    pub min_edit_layer: usize,
}

pub(super) fn validate_solver_targets(
    plan: &ComponentOpPlan,
    req_heads: &[(usize, usize)],
    req_ffn: &[(usize, usize)],
) -> Result<ValidatedSolverTargets, LqlError> {
    let mut heads: Vec<(usize, usize)> = Vec::new();
    let mut attn_edit_layers: BTreeSet<usize> = BTreeSet::new();
    let mut head_dim_by_layer: BTreeMap<usize, usize> = BTreeMap::new();
    let mut q_rows_by_layer: BTreeMap<usize, usize> = BTreeMap::new();
    let mut o_key_by_layer: BTreeMap<usize, (String, String)> = BTreeMap::new();
    for &(l, h) in req_heads {
        if l >= plan.layers.len() {
            return Err(LqlError::Execution(format!(
                "solve_head_delta: layer {l} out of range (model has {} layers)",
                plan.layers.len()
            )));
        }
        let attn = plan.layers[l].attention.softmax().ok_or_else(|| {
            LqlError::Execution(format!(
                "solve_head_delta: layer {l} is not a softmax attention layer"
            ))
        })?;
        if h >= attn.num_q_heads {
            return Err(LqlError::Execution(format!(
                "solve_head_delta: head {h} out of range for layer {l} (has {} query heads)",
                attn.num_q_heads
            )));
        }
        if !heads.contains(&(l, h)) {
            heads.push((l, h));
        }
        attn_edit_layers.insert(l);
        head_dim_by_layer.insert(l, attn.head_dim);
        q_rows_by_layer.insert(l, attn.num_q_heads * attn.head_dim);
        o_key_by_layer.insert(l, (attn.o.object.clone(), attn.o.tensor.clone()));
    }
    let mut ffn_columns: Vec<(usize, usize)> = Vec::new();
    let mut ffn_edit_layers: BTreeSet<usize> = BTreeSet::new();
    let mut inter_by_layer: BTreeMap<usize, usize> = BTreeMap::new();
    let mut w2_key_by_layer: BTreeMap<usize, (String, String)> = BTreeMap::new();
    for &(l, c) in req_ffn {
        if l >= plan.layers.len() {
            return Err(LqlError::Execution(format!(
                "solve_head_delta: FFN layer {l} out of range (model has {} layers)",
                plan.layers.len()
            )));
        }
        let dense = plan.layers[l]
            .ffn
            .as_ref()
            .and_then(LayerFfn::dense)
            .ok_or_else(|| {
                LqlError::Execution(format!(
                    "solve_head_delta: layer {l} does not have a dense FFN"
                ))
            })?;
        let inter = dense.down.shape[1];
        if c >= inter {
            return Err(LqlError::Execution(format!(
                "solve_head_delta: FFN column {c} out of range for layer {l} (width {inter})"
            )));
        }
        if !ffn_columns.contains(&(l, c)) {
            ffn_columns.push((l, c));
        }
        ffn_edit_layers.insert(l);
        inter_by_layer.insert(l, inter);
        w2_key_by_layer.insert(l, (dense.down.object.clone(), dense.down.tensor.clone()));
    }
    let min_edit_layer = attn_edit_layers
        .iter()
        .chain(ffn_edit_layers.iter())
        .copied()
        .min()
        .expect("non-empty edit targets");
    let mut heads_by_layer: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &(l, h) in &heads {
        heads_by_layer.entry(l).or_default().push(h);
    }
    let mut ffn_cols_by_layer: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &(l, c) in &ffn_columns {
        ffn_cols_by_layer.entry(l).or_default().push(c);
    }
    Ok(ValidatedSolverTargets {
        heads,
        attn_edit_layers,
        heads_by_layer,
        head_dim_by_layer,
        q_rows_by_layer,
        o_key_by_layer,
        ffn_columns,
        ffn_edit_layers,
        ffn_cols_by_layer,
        inter_by_layer,
        w2_key_by_layer,
        min_edit_layer,
    })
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
