//! Per-head attention-weight diff (`diff_attn`) between Reference (untouched Base or active
//! `Ref` overlay) and the active Candidate (weight overlay, LoRA, blend, or soft prompt).
//!
//! Pinpoints the exact key token positions where a head's attention distribution shifted
//! (e.g. explaining why a head's `act_term` changed in `diff_dla`), reusing cached frozen-prefix
//! layer checkpoints (`get_state_layer_at_most`) and `first_dirty_layer` resume whenever provably
//! identical between Reference and Candidate.

use larql_inference::vindex3::PlaneEvent;
use larql_vindex::format::vindex3::opplan::exec::controls::with_sim_bf16_residual;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_embeds, prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest,
    Plane, ResumePoint,
};
use serde::{Deserialize, Serialize};

use super::ref_overlay::{first_dirty_layer_between, resolve_diff_ref};
use super::{encode_raw_prompt, prepared_operands_for_session, v3_continuation, V3Runtime};
use crate::error::LqlError;
use crate::executor::Session;

/// Attention-weight change at one prompt key position.
#[derive(Debug, Clone, Serialize)]
pub struct AttnPositionDiff {
    pub key_pos: usize,
    pub token_id: u32,
    pub token: String,
    pub ref_weight: f32,
    pub candidate_weight: f32,
    pub delta: f32,
}

/// Named half-open key-position span `[start, end)` whose summed attention mass is reported
/// in [`DiffAttnHeadReport::span_masses`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttnKeySpan {
    pub name: String,
    pub start: usize,
    pub end: usize,
}

/// Summed Reference vs Candidate attention mass over one [`AttnKeySpan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AttnSpanMass {
    pub name: String,
    pub start: usize,
    pub end: usize,
    pub ref_mass: f32,
    pub candidate_mass: f32,
    pub delta_mass: f32,
}

/// Per-head attention-weight comparison at a single `(layer, query_pos)`.
#[derive(Debug, Clone, Serialize)]
pub struct DiffAttnHeadReport {
    pub layer: usize,
    pub head: usize,
    pub query_pos: usize,
    /// Total L1 distance `sum |p_cand - p_ref|` across all key positions (including soft-prompt mass).
    pub l1_shift: f32,
    /// Total variation distance `0.5 * l1_shift` (total probability mass relocated).
    pub tv_distance: f32,
    /// Total attention mass allocated to virtual soft-prompt prefix tokens (`0.0` without soft prompt).
    pub soft_prompt_mass: f32,
    /// Summed Ref vs Candidate attention mass over each requested [`AttnKeySpan`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub span_masses: Vec<AttnSpanMass>,
    /// Top `top_k` prompt positions ranked by `|candidate_weight - ref_weight|` descending.
    pub top_shifts: Vec<AttnPositionDiff>,
    /// Top `top_k` prompt positions ranked by `ref_weight` descending.
    pub top_ref: Vec<AttnPositionDiff>,
    /// Top `top_k` prompt positions ranked by `candidate_weight` descending.
    pub top_candidate: Vec<AttnPositionDiff>,
}

/// Structured output of [`Session::diff_attn`].
#[derive(Debug, Clone, Serialize)]
pub struct DiffAttnReport {
    pub prompt_ids: Vec<u32>,
    pub layer: usize,
    pub query_pos: usize,
    pub query_token_id: u32,
    pub query_token: String,
    pub ref_source: Option<String>,
    pub resume_layer: Option<usize>,
    pub heads: Vec<DiffAttnHeadReport>,
    pub elapsed_ms: f64,
}

impl Session {
    /// Diff per-head softmax attention weights at `(layer, query_pos)` between Reference (Base or
    /// mounted `Ref` overlay) and the active Candidate (weight overlay / LoRA / blend / soft prompt).
    pub fn diff_attn(
        &self,
        prompt: &str,
        layer: usize,
        heads: Option<&[usize]>,
        query_pos: Option<isize>,
        top_k: usize,
    ) -> Result<DiffAttnReport, LqlError> {
        self.diff_attn_with_spans(prompt, layer, heads, query_pos, top_k, &[])
    }

    /// Diff per-head softmax attention weights at `(layer, query_pos)`, additionally summing
    /// exact Reference vs Candidate attention mass across each named key-position [`AttnKeySpan`].
    pub fn diff_attn_with_spans(
        &self,
        prompt: &str,
        layer: usize,
        heads: Option<&[usize]>,
        query_pos: Option<isize>,
        top_k: usize,
        spans: &[AttnKeySpan],
    ) -> Result<DiffAttnReport, LqlError> {
        let (runtime, tokenizer, overlay, bos_token, prepared_cache) =
            self.v3_text_program("DIFF ATTN")?;
        let plan = runtime.plan();
        if layer >= plan.layers.len() {
            return Err(LqlError::Execution(format!(
                "diff_attn: layer {layer} out of range (model has {} layers)",
                plan.layers.len()
            )));
        }
        let attn_op = plan.layers[layer].attention.softmax().ok_or_else(|| {
            LqlError::Execution(format!(
                "diff_attn: layer {layer} is not a softmax attention layer"
            ))
        })?;
        if !runtime.backend().serves_attn_weights() {
            return Err(LqlError::Execution(
                "diff_attn: active execution backend does not serve attention weight taps".into(),
            ));
        }

        let prompt_ids = encode_raw_prompt(tokenizer, prompt, bos_token)?;
        let seq_len = prompt_ids.len();
        if seq_len == 0 {
            return Err(LqlError::Execution(
                "diff_attn: prompt encoded to zero tokens".into(),
            ));
        }
        let resolved_qpos = resolve_query_pos(query_pos.unwrap_or(-1), seq_len)?;
        let active_keys = resolved_qpos + 1;
        for sp in spans {
            if sp.start > sp.end || sp.end > active_keys {
                return Err(LqlError::Execution(format!(
                    "diff_attn: span `{}` [{}..{}] out of active key bounds 0..={active_keys}",
                    sp.name, sp.start, sp.end
                )));
            }
        }
        let num_q_heads = attn_op.num_q_heads;
        let selected_heads = resolve_heads(heads, num_q_heads)?;
        let top_k = top_k.max(1);

        let start = std::time::Instant::now();
        with_sim_bf16_residual(self.sim_bf16, || {
            let ref_state = resolve_diff_ref(runtime, prepared_cache)?;
            let (cand_ops, cand_overrides, cand_key) =
                prepared_operands_for_session(runtime, overlay, prepared_cache)?;
            let soft_prompt = prepared_cache.soft_prompt();
            let sp_len = soft_prompt.as_ref().map_or(0, |sp| sp.embeds.len());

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

            let plan = runtime.plan();
            let cand_fp =
                super::disk_cache::state_fingerprint(cand_key.as_ref(), soft_prompt.as_deref());
            let same_as_ref =
                soft_prompt.is_none() && cand_fp.as_deref() == Some(ref_state.state_fp.as_str());
            // Determine whether Reference and Candidate share a provably identical prefix up to `rl <= layer`.
            let (ref_row, cand_row, resume_layer) = if same_as_ref
                || (soft_prompt.is_none() && dirty_layer.is_some_and(|l| l > layer))
            {
                // Layers `0..=layer` are provably bit-identical between Ref and Cand; one Ref pass suffices.
                let cached = prepared_cache.get_prefix_layer_at_most(
                    plan,
                    Some(&ref_state.key),
                    None,
                    &prompt_ids,
                    layer,
                );
                let (resume_opt, used_l) = match &cached {
                    Some((cl, ckpt)) => (Some((*cl, ckpt.rows.as_slice())), Some(*cl)),
                    None => (None, None),
                };
                let (row, _) = forward_attn_weights(
                    runtime,
                    &ref_state.ops,
                    &prompt_ids,
                    layer,
                    resolved_qpos,
                    None,
                    resume_opt,
                    None,
                    None,
                )?;
                (row.clone(), row, used_l)
            } else if let Some(rl) = dirty_layer.filter(|&l| l <= layer && soft_prompt.is_none()) {
                let rl_pfp = super::disk_cache::prefix_state_fingerprint(
                    plan,
                    Some(&ref_state.key),
                    None,
                    rl,
                )
                .unwrap_or_else(|| ref_state.state_fp.clone());
                // Reuse a cached Ref layer checkpoint `<= rl` when available so BOTH Ref and Cand skip `0..cl`.
                if let Some((cl, ckpt)) = prepared_cache.get_prefix_layer_at_most(
                    plan,
                    Some(&ref_state.key),
                    None,
                    &prompt_ids,
                    rl,
                ) {
                    let want_rl = (cl < rl).then_some(rl);
                    let (ref_w, captured_rl) = forward_attn_weights(
                        runtime,
                        &ref_state.ops,
                        &prompt_ids,
                        layer,
                        resolved_qpos,
                        None,
                        Some((cl, ckpt.rows.as_slice())),
                        want_rl,
                        want_rl.map(|_| (prepared_cache, rl_pfp.as_str())),
                    )?;
                    let (cand_resume_l, cand_rows) = match captured_rl {
                        Some(rows) => (rl, rows),
                        None => (cl, ckpt.rows.clone()),
                    };
                    let (cand_w, _) = forward_attn_weights(
                        runtime,
                        &cand_ops,
                        &prompt_ids,
                        layer,
                        resolved_qpos,
                        None,
                        Some((cand_resume_l, cand_rows.as_slice())),
                        None,
                        None,
                    )?;
                    (ref_w, cand_w, Some(cand_resume_l))
                } else {
                    // Full Ref pass capturing `h[rl]` (also warming the Ref layer cache) -> Cand resumes at `rl`.
                    let (ref_w, captured_rl) = forward_attn_weights(
                        runtime,
                        &ref_state.ops,
                        &prompt_ids,
                        layer,
                        resolved_qpos,
                        None,
                        None,
                        Some(rl),
                        Some((prepared_cache, rl_pfp.as_str())),
                    )?;
                    let cand_resume = captured_rl.as_deref().map(|rows| (rl, rows));
                    let used_rl = cand_resume.map(|(l, _)| l);
                    let (cand_w, _) = forward_attn_weights(
                        runtime,
                        &cand_ops,
                        &prompt_ids,
                        layer,
                        resolved_qpos,
                        None,
                        cand_resume,
                        None,
                        None,
                    )?;
                    (ref_w, cand_w, used_rl)
                }
            } else {
                // Either layer 0 is dirty or a soft prompt is active: run Ref and Cand independently.
                let (ref_w, _) = forward_attn_weights(
                    runtime,
                    &ref_state.ops,
                    &prompt_ids,
                    layer,
                    resolved_qpos,
                    None,
                    None,
                    None,
                    None,
                )?;
                let (cand_w, _) = forward_attn_weights(
                    runtime,
                    &cand_ops,
                    &prompt_ids,
                    layer,
                    resolved_qpos,
                    soft_prompt.as_deref().map(|sp| sp.embeds.as_slice()),
                    None,
                    None,
                    None,
                )?;
                (ref_w, cand_w, None)
            };

            let ref_stride = seq_len;
            let cand_stride = sp_len + seq_len;
            if ref_row.len() < num_q_heads * ref_stride {
                return Err(LqlError::Execution(format!(
                    "diff_attn: unexpected Ref attention weight length {} (expected >= {})",
                    ref_row.len(),
                    num_q_heads * ref_stride
                )));
            }
            if cand_row.len() < num_q_heads * cand_stride {
                return Err(LqlError::Execution(format!(
                    "diff_attn: unexpected Candidate attention weight length {} (expected >= {})",
                    cand_row.len(),
                    num_q_heads * cand_stride
                )));
            }

            // Decode each active key token (`0..=resolved_qpos`) once across all requested heads.
            let decoded_tokens: Vec<String> = (0..active_keys)
                .map(|k| {
                    tokenizer
                        .decode(&[prompt_ids[k]], false)
                        .unwrap_or_default()
                })
                .collect();

            let mut head_reports = Vec::with_capacity(selected_heads.len());
            for &h in &selected_heads {
                let r_slice = &ref_row[h * ref_stride..(h + 1) * ref_stride];
                let c_full = &cand_row[h * cand_stride..(h + 1) * cand_stride];
                let soft_prompt_mass: f32 = c_full[..sp_len].iter().sum();
                let c_prompt = &c_full[sp_len..];

                let mut l1_shift = soft_prompt_mass.abs();
                let mut entries: Vec<AttnPositionDiff> = Vec::with_capacity(active_keys);
                for k in 0..active_keys {
                    let rw = r_slice[k];
                    let cw = c_prompt[k];
                    let delta = cw - rw;
                    l1_shift += delta.abs();
                    entries.push(AttnPositionDiff {
                        key_pos: k,
                        token_id: prompt_ids[k],
                        token: decoded_tokens[k].clone(),
                        ref_weight: rw,
                        candidate_weight: cw,
                        delta,
                    });
                }

                let mut top_shifts = entries.clone();
                top_shifts.sort_by(|a, b| {
                    b.delta
                        .abs()
                        .total_cmp(&a.delta.abs())
                        .then_with(|| a.key_pos.cmp(&b.key_pos))
                });
                top_shifts.truncate(top_k);

                let mut top_ref = entries.clone();
                top_ref.sort_by(|a, b| {
                    b.ref_weight
                        .total_cmp(&a.ref_weight)
                        .then_with(|| a.key_pos.cmp(&b.key_pos))
                });
                top_ref.truncate(top_k);

                let mut top_candidate = entries;
                top_candidate.sort_by(|a, b| {
                    b.candidate_weight
                        .total_cmp(&a.candidate_weight)
                        .then_with(|| a.key_pos.cmp(&b.key_pos))
                });
                top_candidate.truncate(top_k);

                let span_masses: Vec<AttnSpanMass> = spans
                    .iter()
                    .map(|sp| {
                        let rm: f64 = r_slice[sp.start..sp.end].iter().map(|&w| w as f64).sum();
                        let cm: f64 = c_prompt[sp.start..sp.end].iter().map(|&w| w as f64).sum();
                        AttnSpanMass {
                            name: sp.name.clone(),
                            start: sp.start,
                            end: sp.end,
                            ref_mass: rm as f32,
                            candidate_mass: cm as f32,
                            delta_mass: (cm - rm) as f32,
                        }
                    })
                    .collect();

                head_reports.push(DiffAttnHeadReport {
                    layer,
                    head: h,
                    query_pos: resolved_qpos,
                    l1_shift,
                    tv_distance: 0.5 * l1_shift,
                    soft_prompt_mass,
                    span_masses,
                    top_shifts,
                    top_ref,
                    top_candidate,
                });
            }

            let query_token_id = prompt_ids[resolved_qpos];
            let query_token = decoded_tokens[resolved_qpos].clone();

            Ok(DiffAttnReport {
                prompt_ids,
                layer,
                query_pos: resolved_qpos,
                query_token_id,
                query_token,
                ref_source: ref_state.ref_source,
                resume_layer,
                heads: head_reports,
                elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            })
        })
    }
}

type AttnForwardOut = (Vec<f32>, Option<Vec<Vec<f32>>>);

#[allow(clippy::too_many_arguments)]
fn forward_attn_weights(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prompt_ids: &[u32],
    target_layer: usize,
    query_pos: usize,
    soft_prompt_embeds: Option<&[Vec<f32>]>,
    resume: Option<(usize, &[Vec<f32>])>,
    capture_layer: Option<usize>,
    warm_cache: Option<(&super::PreparedCache, &str)>,
) -> Result<AttnForwardOut, LqlError> {
    let plan = runtime.plan();
    let mut kv = v3_continuation(runtime)?.build();
    if let Some(embeds) = soft_prompt_embeds {
        prefill_prepared_embeds(plan, ops, embeds, runtime.backend(), &mut *kv)
            .map_err(|e| LqlError::exec("diff_attn soft-prompt prefix prefill failed", e))?;
    }

    let mut tap_req = BatchTapRequest::default();
    tap_req.attn_weights.insert(target_layer);
    if let Some(cl) = capture_layer {
        tap_req.layer_inputs.insert(cl);
    }
    let mut tap_out = BatchTapOutput::default();

    let want_warm = warm_cache.is_some() && resume.is_none() && capture_layer.is_some();
    let cap_l = capture_layer.unwrap_or(0);
    let mut emb_last: Option<Vec<f32>> = None;
    let mut post_attn: Vec<Option<Vec<f32>>> = vec![None; if want_warm { cap_l } else { 0 }];
    let mut post_layer: Vec<Option<Vec<f32>>> = vec![None; if want_warm { cap_l } else { 0 }];

    let mut sink = |event: PlaneEvent| {
        if want_warm {
            match event {
                PlaneEvent::Embedded(Plane::Rows(rows)) => {
                    emb_last = rows.last().cloned();
                }
                PlaneEvent::Layer { index, trace } if index < cap_l => {
                    if let Plane::Rows(rows) = &trace.post_attention {
                        post_attn[index] = rows.last().cloned();
                    }
                    if let Plane::Rows(rows) = &trace.post_layer {
                        post_layer[index] = rows.last().cloned();
                    }
                }
                _ => {}
            }
        }
        Ok(())
    };

    let resume_pt = resume.map(|(l, rows)| ResumePoint {
        next_layer: l,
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
        Some((&tap_req, &mut tap_out)),
    )
    .map_err(|e| LqlError::exec("diff_attn forward pass failed", e))?;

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
        }
    }

    let layer_weights = tap_out.attn_weights.remove(&target_layer).ok_or_else(|| {
        LqlError::Execution(format!(
            "diff_attn: attention weights tap missing for layer {target_layer}"
        ))
    })?;
    let row = layer_weights.get(query_pos).cloned().ok_or_else(|| {
        LqlError::Execution(format!(
            "diff_attn: query_pos {query_pos} missing from layer {target_layer} weights (len {})",
            layer_weights.len()
        ))
    })?;
    Ok((row, captured_rows))
}

fn resolve_query_pos(raw: isize, seq_len: usize) -> Result<usize, LqlError> {
    let resolved = if raw < 0 { seq_len as isize + raw } else { raw };
    if resolved < 0 || (resolved as usize) >= seq_len {
        return Err(LqlError::Execution(format!(
            "diff_attn: query_pos {raw} out of range for prompt length {seq_len}"
        )));
    }
    Ok(resolved as usize)
}

fn resolve_heads(heads: Option<&[usize]>, num_q_heads: usize) -> Result<Vec<usize>, LqlError> {
    match heads {
        None => Ok((0..num_q_heads).collect()),
        Some(hs) => {
            if hs.is_empty() {
                return Err(LqlError::Execution(
                    "diff_attn: `heads` list must not be empty".into(),
                ));
            }
            let mut out = Vec::with_capacity(hs.len());
            for &h in hs {
                if h >= num_q_heads {
                    return Err(LqlError::Execution(format!(
                        "diff_attn: head {h} out of range (layer has {num_q_heads} query heads)"
                    )));
                }
                if !out.contains(&h) {
                    out.push(h);
                }
            }
            Ok(out)
        }
    }
}
