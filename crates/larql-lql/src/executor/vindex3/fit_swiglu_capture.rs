//! Forward-pass activation capture, resumed verification, and vocab-mean `lm_head` centering
//! helpers for [`super::fit_swiglu`].

use larql_inference::vindex3::PlaneEvent;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_embeds, prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest,
    Plane, ResumePoint,
};
use larql_vindex::format::vindex3::opplan::{ComponentOpPlan, LayerPlan};
use larql_vindex::tokenizers::Tokenizer;
use rayon::prelude::*;

use super::dla_math::load_two_rows;
use super::fit_swiglu_opt::{round_f64_to_bf16, solve_small_linear};
use super::solve_head_math::{norm_vjp, scale_layer_u};
use super::v3_continuation;
use crate::error::LqlError;

pub(super) struct PosCapture {
    pub prompt_ids: Vec<u32>,
    pub ffn_in_last: Vec<f32>,
    pub down_out_last: Option<Vec<f32>>,
    pub final_pre_last: Option<Vec<f32>>,
    pub resume_rows: Option<Vec<Vec<f32>>>,
    pub before_logits: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn capture_prompt_for_swiglu(
    runtime: &super::V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &super::PreparedCache,
    state_fp: Option<&str>,
    soft_prompt_embeds: Option<&[Vec<f32>]>,
    prompt_ids: &[u32],
    layer: usize,
    last_layer: usize,
    need_jac: bool,
    target_ids: Option<&[u32]>,
) -> Result<(PosCapture, bool), LqlError> {
    let plan = runtime.plan();
    let cached_ckpt = if soft_prompt_embeds.is_none() {
        state_fp.and_then(|fp| prepared_cache.get_state_layer_at_most(fp, prompt_ids, layer))
    } else {
        None
    };
    let resumed = cached_ckpt.is_some();
    let want_cap = (layer > 0
        && soft_prompt_embeds.is_none()
        && (need_jac || state_fp.is_some())
        && cached_ckpt.as_ref().is_none_or(|(cl, _)| *cl < layer))
    .then_some(layer);

    let mut tap_req = BatchTapRequest::default();
    if need_jac && plan.layers[layer].post_ffn_norm.is_some() {
        tap_req.ffn_down_output.insert(layer);
    }
    if let Some(cl) = want_cap {
        tap_req.layer_inputs.insert(cl);
    }
    let mut tap_out = BatchTapOutput::default();
    let mut ffn_in_last: Option<Vec<f32>> = None;
    let mut final_pre_last: Option<Vec<f32>> = None;

    let mut kv = v3_continuation(runtime)?.build();
    if let Some(embeds) = soft_prompt_embeds {
        prefill_prepared_embeds(plan, ops, embeds, runtime.backend(), &mut *kv)
            .map_err(|e| LqlError::exec("fit_swiglu_neuron soft-prompt prefill failed", e))?;
    }
    let resume_pt = cached_ckpt.as_ref().map(|(cl, ck)| ResumePoint {
        next_layer: *cl,
        hidden: Plane::Rows(ck.rows.clone()),
    });
    let mut sink = |event: PlaneEvent| {
        if let PlaneEvent::Layer { index, trace } = event {
            if index == layer {
                ffn_in_last = trace.ffn_input.last().cloned();
            }
            if need_jac && index == last_layer {
                if let Plane::Rows(rows) = &trace.post_layer {
                    final_pre_last = rows.last().cloned();
                }
            }
        }
        Ok(())
    };
    let taps_opt = (!tap_req.layer_inputs.is_empty() || !tap_req.ffn_down_output.is_empty())
        .then_some((&tap_req, &mut tap_out));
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
    .map_err(|e| LqlError::exec("fit_swiglu_neuron prompt forward failed", e))?;

    let cap_rows = want_cap.and_then(|cl| tap_out.layer_inputs.remove(&cl));
    if let (Some(fp), Some(cl), Some(rows)) = (state_fp, want_cap, &cap_rows) {
        prepared_cache.put_state_layer(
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
    let resume_rows = if let Some(r) = cap_rows {
        Some(r)
    } else {
        cached_ckpt
            .filter(|(cl, _)| *cl == layer)
            .map(|(_, ck)| ck.rows.clone())
    };
    let ffn_in = ffn_in_last.ok_or_else(|| {
        LqlError::Execution(format!("fit_swiglu_neuron: missing ffn_input at L{layer}"))
    })?;
    let down_out_last = tap_out
        .ffn_down_output
        .remove(&layer)
        .and_then(|mut v| v.pop());
    let before_logits = match (target_ids, final_pre_last.as_deref()) {
        (Some(tids), Some(pre_fin)) => {
            let normed = ops.apply_final_norm(runtime.backend(), pre_fin);
            ops.head_over_normed_for_tokens(runtime.backend(), &normed, tids)
                .map_err(|e| LqlError::exec("fit_swiglu_neuron baseline logits failed", e))?
                .ok_or_else(|| LqlError::Execution("no output head".into()))?
        }
        _ => Vec::new(),
    };
    Ok((
        PosCapture {
            prompt_ids: prompt_ids.to_vec(),
            ffn_in_last: ffn_in,
            down_out_last,
            final_pre_last,
            resume_rows,
            before_logits,
        },
        resumed,
    ))
}

pub(super) fn capture_trace_ffn_inputs(
    runtime: &super::V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &super::PreparedCache,
    state_fp: Option<&str>,
    soft_prompt_embeds: Option<&[Vec<f32>]>,
    prompt_ids: &[u32],
    layer: usize,
) -> Result<(Vec<Vec<f32>>, bool), LqlError> {
    let plan = runtime.plan();
    let cached_ckpt = if soft_prompt_embeds.is_none() {
        state_fp.and_then(|fp| prepared_cache.get_state_layer_at_most(fp, prompt_ids, layer))
    } else {
        None
    };
    let resumed = cached_ckpt.is_some();
    let want_cap = (layer > 0
        && soft_prompt_embeds.is_none()
        && state_fp.is_some()
        && cached_ckpt.as_ref().is_none_or(|(cl, _)| *cl < layer))
    .then_some(layer);

    let mut tap_req = BatchTapRequest::default();
    if let Some(cl) = want_cap {
        tap_req.layer_inputs.insert(cl);
    }
    let mut tap_out = BatchTapOutput::default();
    let mut ffn_rows: Option<Vec<Vec<f32>>> = None;

    let mut kv = v3_continuation(runtime)?.build();
    if let Some(embeds) = soft_prompt_embeds {
        prefill_prepared_embeds(plan, ops, embeds, runtime.backend(), &mut *kv)
            .map_err(|e| LqlError::exec("fit_swiglu_neuron trace soft-prompt prefill failed", e))?;
    }
    let resume_pt = cached_ckpt.as_ref().map(|(cl, ck)| ResumePoint {
        next_layer: *cl,
        hidden: Plane::Rows(ck.rows.clone()),
    });
    let mut sink = |event: PlaneEvent| {
        if let PlaneEvent::Layer { index, trace } = event {
            if index == layer {
                ffn_rows = Some(trace.ffn_input.clone());
            }
        }
        Ok(())
    };
    let taps_opt = want_cap.map(|_| (&tap_req, &mut tap_out));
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
    .map_err(|e| LqlError::exec("fit_swiglu_neuron neg trace forward failed", e))?;

    if let (Some(fp), Some(cl)) = (state_fp, want_cap) {
        if let Some(rows) = tap_out.layer_inputs.remove(&cl) {
            prepared_cache.put_state_layer(
                fp,
                prompt_ids.to_vec(),
                cl,
                super::BaseLayerCheckpoint {
                    rows,
                    emb_last: None,
                    post_attn_last: Vec::new(),
                    post_layer_last: Vec::new(),
                },
            );
        }
    }
    let rows = ffn_rows.ok_or_else(|| {
        LqlError::Execution(format!(
            "fit_swiglu_neuron: missing trace ffn_input at L{layer}"
        ))
    })?;
    Ok((rows, resumed))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_target_logits_resumed(
    runtime: &super::V3Runtime,
    ops: &PreparedOperands,
    soft_prompt_embeds: Option<&[Vec<f32>]>,
    prompt_ids: &[u32],
    layer: usize,
    last_layer: usize,
    resume_rows: Option<&[Vec<f32>]>,
    target_ids: &[u32],
) -> Result<Vec<f32>, LqlError> {
    let plan = runtime.plan();
    let mut kv = v3_continuation(runtime)?.build();
    if let Some(embeds) = soft_prompt_embeds {
        prefill_prepared_embeds(plan, ops, embeds, runtime.backend(), &mut *kv)
            .map_err(|e| LqlError::exec("fit_swiglu_neuron verify soft-prompt failed", e))?;
    }
    let mut final_pre: Option<Vec<f32>> = None;
    let mut sink = |event: PlaneEvent| {
        if let PlaneEvent::Layer { index, trace } = event {
            if index == last_layer {
                if let Plane::Rows(rows) = &trace.post_layer {
                    final_pre = rows.last().cloned();
                }
            }
        }
        Ok(())
    };
    let resume_pt = resume_rows.filter(|_| layer > 0).map(|rows| ResumePoint {
        next_layer: layer,
        hidden: Plane::Rows(rows.to_vec()),
    });
    prefill_prepared_hidden_resumed(
        plan,
        ops,
        prompt_ids,
        runtime.backend(),
        &mut *kv,
        resume_pt,
        &mut sink,
        None,
    )
    .map_err(|e| LqlError::exec("fit_swiglu_neuron verify forward failed", e))?;
    let pre = final_pre.ok_or_else(|| {
        LqlError::Execution("fit_swiglu_neuron: missing post_layer during verify".into())
    })?;
    let normed = ops.apply_final_norm(runtime.backend(), &pre);
    ops.head_over_normed_for_tokens(runtime.backend(), &normed, target_ids)
        .map_err(|e| LqlError::exec("fit_swiglu_neuron verify logits failed", e))?
        .ok_or_else(|| LqlError::Execution("no output head".into()))
}

pub(super) fn compute_lm_head_mean_row(
    source: &OperandSource<'_>,
    proj: &larql_vindex::format::vindex3::opplan::OperandRef,
    vocab: usize,
    hidden: usize,
) -> Result<Vec<f32>, LqlError> {
    let w = source
        .load(proj)
        .map_err(|e| LqlError::exec("fit_swiglu_neuron load lm_head for centering failed", e))?;
    if w.len() < vocab * hidden {
        return Err(LqlError::Execution(format!(
            "fit_swiglu_neuron: lm_head len {} < {}*{}",
            w.len(),
            vocab,
            hidden
        )));
    }
    let inv_v = 1.0 / vocab.max(1) as f64;
    let mean: Vec<f32> = (0..hidden)
        .into_par_iter()
        .map(|col| {
            let mut s = 0.0f64;
            for r in 0..vocab {
                s += w[r * hidden + col] as f64;
            }
            (s * inv_v) as f32
        })
        .collect();
    Ok(mean)
}

/// Decode a single token and its surrounding `[pos-6..=pos+2]` context window for leak diagnostics.
pub(super) fn decode_token_window(
    tokenizer: &Tokenizer,
    ids: &[u32],
    pos: usize,
) -> (String, String) {
    if ids.is_empty() || pos >= ids.len() {
        return (String::new(), String::new());
    }
    let tok = tokenizer
        .decode(&[ids[pos]], false)
        .unwrap_or_else(|_| format!("<id:{}>", ids[pos]));
    let lo = pos.saturating_sub(6);
    let hi = (pos + 3).min(ids.len());
    let ctx = tokenizer
        .decode(&ids[lo..hi], false)
        .unwrap_or_else(|_| format!("[{lo}..{hi}]"));
    (tok, ctx)
}

/// Solve minimum-norm ballast-zeroed `w2` column for one neuron through the exact
/// `post_ffn_norm → final_norm → lm_head` Jacobian, optionally capping norm and snapping to `bf16`.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_ballast_w2_column(
    neuron_id: &str,
    plan: &ComponentOpPlan,
    lp: &LayerPlan,
    orig_ops: &PreparedOperands,
    orig_source: &OperandSource<'_>,
    resolved_targets: &[(u32, String, f32)],
    pos_caps: &[PosCapture],
    jac_n: usize,
    mean_head_row: Option<&[f32]>,
    vocab_size: usize,
    hidden: usize,
    logit_mult: f32,
    bmask: &[bool],
    act_pos_mean: f64,
    ridge: f64,
    max_w2_norm: Option<f64>,
    round_weights_bf16: bool,
) -> Result<(Vec<f64>, f64), LqlError> {
    let output_op = plan.output.as_ref().ok_or_else(|| {
        LqlError::Execution("fit_swiglu_neurons: component carries no output head".into())
    })?;
    let k_toks = resolved_targets.len();
    let mut u_rows = Vec::with_capacity(k_toks);
    for &(tid, _, _) in resolved_targets {
        let mut row = orig_ops
            .select_output_head(&[tid])
            .and_then(|h| h.row_f32(0))
            .or_else(|_| {
                load_two_rows(
                    orig_source,
                    &output_op.projection,
                    tid as usize,
                    tid as usize,
                    vocab_size,
                    hidden,
                )
                .map(|(r, _)| r)
            })
            .map_err(|e| LqlError::exec("fit_swiglu_neurons load lm_head row failed", e))?;
        if let Some(mean_r) = mean_head_row {
            for (dst, &m) in row.iter_mut().zip(mean_r) {
                *dst -= m;
            }
        }
        if logit_mult != 1.0 {
            for dst in &mut row {
                *dst *= logit_mult;
            }
        }
        u_rows.push(row);
    }

    let mut g_rows = vec![vec![0.0f64; hidden]; k_toks];
    let inv_jac = 1.0 / jac_n.max(1) as f64;
    for cap in pos_caps.iter().take(jac_n) {
        let pre_final = cap.final_pre_last.as_ref().expect("captured final_pre_last");
        let down_out = cap.down_out_last.as_ref();
        for (ki, u_tok) in u_rows.iter().enumerate() {
            let u_eff = match &plan.final_norm {
                Some(norm) => norm_vjp(orig_source, norm, pre_final, u_tok)
                    .map_err(|e| LqlError::exec("fit_swiglu_neurons final_norm VJP", e))?,
                None => u_tok.clone(),
            };
            let mut u_l = scale_layer_u(&u_eff, lp, orig_source);
            if let (Some(post_norm), Some(dout)) = (&lp.post_ffn_norm, down_out) {
                u_l = norm_vjp(orig_source, post_norm, dout, &u_l)
                    .map_err(|e| LqlError::exec("fit_swiglu_neurons post_ffn_norm VJP", e))?;
            }
            for r in 0..hidden {
                if bmask[r] {
                    g_rows[ki][r] += (u_l[r] as f64) * inv_jac;
                }
            }
        }
    }

    let mut ggt = vec![vec![0.0f64; k_toks]; k_toks];
    for i in 0..k_toks {
        for j in i..k_toks {
            let mut s: f64 = g_rows[i].iter().zip(&g_rows[j]).map(|(a, b)| a * b).sum();
            if i == j {
                s += ridge.max(1e-12);
            }
            ggt[i][j] = s;
            ggt[j][i] = s;
        }
    }
    let act_denom = act_pos_mean.abs().max(1e-4);
    let sign = if act_pos_mean < 0.0 { -1.0 } else { 1.0 };
    let rhs: Vec<f64> = resolved_targets
        .iter()
        .map(|&(_, _, d)| sign * (d as f64) / act_denom)
        .collect();
    let coeff = solve_small_linear(ggt, rhs)
        .map_err(|e| LqlError::Execution(format!("fit_swiglu_neurons `{neuron_id}`: {e}")))?;

    let mut w2_col = vec![0.0f64; hidden];
    for (ki, &c) in coeff.iter().enumerate() {
        for r in 0..hidden {
            if bmask[r] {
                w2_col[r] += c * g_rows[ki][r];
            }
        }
    }
    let mut w2_norm = w2_col.iter().map(|x| x * x).sum::<f64>().sqrt();
    if let Some(cap_norm) = max_w2_norm {
        if cap_norm > 0.0 && w2_norm > cap_norm {
            let sc = cap_norm / w2_norm;
            for v in &mut w2_col {
                *v *= sc;
            }
        }
    }
    if round_weights_bf16 {
        for v in &mut w2_col {
            *v = round_f64_to_bf16(*v);
        }
    }
    w2_norm = w2_col.iter().map(|x| x * x).sum::<f64>().sqrt();
    Ok((w2_col, w2_norm))
}
