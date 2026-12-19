//! Types, input validation, and structured report construction for `diff_attn` and fused
//! `logit_diff` / `diff_logit_diff` attention-span capture.

use larql_vindex::tokenizers::Tokenizer;
use serde::{Deserialize, Serialize};

use super::V3Runtime;
use crate::error::LqlError;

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

/// Fused attention-span side-output spec attachable directly to `logit_diff` / `diff_logit_diff`
/// so attention weights at the prompt's final query position are captured during the fast
/// Stage-1 forward pass (reusing prefix-trie KV snapshots at ~0 extra FLOPs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttnSpanProbeSpec {
    pub layer: usize,
    #[serde(default)]
    pub heads: Option<Vec<usize>>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub spans: Vec<AttnKeySpan>,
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

/// Structured output of [`crate::executor::Session::diff_attn`].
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

pub(super) struct ValidatedAttnSpec {
    pub layer: usize,
    pub num_q_heads: usize,
    pub selected_heads: Vec<usize>,
    pub query_pos: usize,
    pub top_k: usize,
}

pub(super) fn validate_attn_spec(
    runtime: &V3Runtime,
    seq_len: usize,
    layer: usize,
    heads: Option<&[usize]>,
    query_pos: Option<isize>,
    top_k: usize,
    spans: &[AttnKeySpan],
) -> Result<ValidatedAttnSpec, LqlError> {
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
    Ok(ValidatedAttnSpec {
        layer,
        num_q_heads,
        selected_heads,
        query_pos: resolved_qpos,
        top_k: top_k.max(1),
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_diff_attn_report(
    tokenizer: &Tokenizer,
    prompt_ids: Vec<u32>,
    spec: &ValidatedAttnSpec,
    spans: &[AttnKeySpan],
    sp_len: usize,
    ref_row: &[f32],
    cand_row: &[f32],
    ref_source: Option<String>,
    resume_layer: Option<usize>,
    elapsed_ms: f64,
) -> Result<DiffAttnReport, LqlError> {
    let seq_len = prompt_ids.len();
    let active_keys = spec.query_pos + 1;
    let ref_stride = seq_len;
    let cand_stride = sp_len + seq_len;
    if ref_row.len() < spec.num_q_heads * ref_stride {
        return Err(LqlError::Execution(format!(
            "diff_attn: unexpected Ref attention weight length {} (expected >= {})",
            ref_row.len(),
            spec.num_q_heads * ref_stride
        )));
    }
    if cand_row.len() < spec.num_q_heads * cand_stride {
        return Err(LqlError::Execution(format!(
            "diff_attn: unexpected Candidate attention weight length {} (expected >= {})",
            cand_row.len(),
            spec.num_q_heads * cand_stride
        )));
    }

    let decoded_tokens: Vec<String> = (0..active_keys)
        .map(|k| {
            tokenizer
                .decode(&[prompt_ids[k]], false)
                .unwrap_or_default()
        })
        .collect();

    let mut head_reports = Vec::with_capacity(spec.selected_heads.len());
    for &h in &spec.selected_heads {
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
        top_shifts.truncate(spec.top_k);

        let mut top_ref = entries.clone();
        top_ref.sort_by(|a, b| {
            b.ref_weight
                .total_cmp(&a.ref_weight)
                .then_with(|| a.key_pos.cmp(&b.key_pos))
        });
        top_ref.truncate(spec.top_k);

        let mut top_candidate = entries;
        top_candidate.sort_by(|a, b| {
            b.candidate_weight
                .total_cmp(&a.candidate_weight)
                .then_with(|| a.key_pos.cmp(&b.key_pos))
        });
        top_candidate.truncate(spec.top_k);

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
            layer: spec.layer,
            head: h,
            query_pos: spec.query_pos,
            l1_shift,
            tv_distance: 0.5 * l1_shift,
            soft_prompt_mass,
            span_masses,
            top_shifts,
            top_ref,
            top_candidate,
        });
    }

    let query_token_id = prompt_ids[spec.query_pos];
    let query_token = decoded_tokens[spec.query_pos].clone();

    Ok(DiffAttnReport {
        prompt_ids,
        layer: spec.layer,
        query_pos: spec.query_pos,
        query_token_id,
        query_token,
        ref_source,
        resume_layer,
        heads: head_reports,
        elapsed_ms,
    })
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
