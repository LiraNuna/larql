//! Exact linear-algebra and token-resolution helpers for Direct Logit Attribution (`DLA`).

use std::collections::BTreeSet;
use std::sync::Arc;

use larql_inference::vindex3::PlaneEvent;
use larql_models::config::NormType;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    execute_prepared_position_exits_with_taps, execute_prepared_prefill_position_exits_resumed,
    execute_prepared_prefill_position_exits_with_taps, prefill_prepared_embeds,
    requires_continuation, BatchTapOutput, BatchTapRequest, ObservedPrefill, Plane, ResumePoint,
};
use larql_vindex::format::vindex3::opplan::{LayerAttention, LayerFfn, NormOp, OperandRef};
use larql_vindex::VindexError;

use super::{
    prefix_cache, v3_continuation, BaseLayerCheckpoint, PrefixCacheKey, PreparedCache,
    PreparedCacheKey, SoftPromptState, V3Runtime,
};
use crate::ast::{CaptureLayers, ConditionalDlaSpec, DlaTarget};
use crate::error::LqlError;

/// Optional frozen-prefix residual checkpointing instructions for [`super::dla::compute_dla_on`].
#[derive(Default)]
pub(super) struct DlaCheckpointOpts {
    /// When running the reference pass (Base or Ref overlay), tap and cache `h[layer]`.
    pub capture_layer: Option<usize>,
    /// State fingerprint namespace (`""` for Base, or `ref_state.state_fp` for Ref overlay).
    pub capture_state_fp: String,
    /// When running a sparse Candidate whose layers `0..layer` match Ref, resume at `layer`.
    pub resume_from: Option<(usize, Arc<BaseLayerCheckpoint>)>,
}

/// Captured residual vectors and tap planes from a single DLA traversal.
pub(super) struct DlaTraversalResult {
    pub observed: ObservedPrefill,
    pub tap_out: BatchTapOutput,
    pub h_emb: Option<Vec<f32>>,
    pub post_attn: Vec<Option<Vec<f32>>>,
    pub post_layer: Vec<Option<Vec<f32>>>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_dla_traversal(
    runtime: &V3Runtime,
    prepared_cache: &PreparedCache,
    ops: &PreparedOperands,
    cache_key: Option<PreparedCacheKey>,
    soft_prompt: Option<&SoftPromptState>,
    prompt_ids: &[u32],
    taps: &mut BatchTapRequest,
    ckpt_opts: &DlaCheckpointOpts,
) -> Result<DlaTraversalResult, LqlError> {
    let plan = runtime.plan();
    let last = prompt_ids.len() - 1;
    let capture_layer = ckpt_opts.capture_layer.filter(|&l| {
        l > 0
            && l <= plan.layers.len()
            && soft_prompt.is_none()
            && ckpt_opts.resume_from.is_none()
            && prepared_cache
                .get_state_layer_exact(&ckpt_opts.capture_state_fp, prompt_ids, l)
                .is_none()
    });
    if let Some(l) = capture_layer {
        taps.layer_inputs.insert(l);
    }

    let mut h_emb: Option<Vec<f32>> = None;
    let mut post_attn: Vec<Option<Vec<f32>>> = vec![None; plan.layers.len()];
    let mut post_layer: Vec<Option<Vec<f32>>> = vec![None; plan.layers.len()];

    if let Some((rl, ref ckpt)) = ckpt_opts.resume_from {
        h_emb = ckpt.emb_last.clone();
        if ckpt.post_attn_last.len() == rl && ckpt.post_layer_last.len() == rl {
            for idx in 0..rl {
                post_attn[idx] = Some(ckpt.post_attn_last[idx].clone());
                post_layer[idx] = Some(ckpt.post_layer_last[idx].clone());
            }
        }
        let mut sink = |event: PlaneEvent| {
            if let PlaneEvent::Layer { index, trace } = event {
                post_attn[index] = plane_rows(&trace.post_attention, "post_attention")?
                    .last()
                    .cloned();
                post_layer[index] = plane_rows(&trace.post_layer, "post_layer")?.last().cloned();
            }
            Ok(())
        };
        if let Some(ref wkey) = cache_key.filter(|_| {
            soft_prompt.is_none()
                && prefix_cache::plan_supports_prefix_cache(runtime)
                && ckpt.rows.len() == prompt_ids.len()
        }) {
            let pkey = PrefixCacheKey {
                weights: wkey.clone(),
                soft_prompt_sha256: None,
            };
            let (mut kv, prefix_len, _) = prefix_cache::acquire_resumed_prefix_state(
                runtime,
                ops,
                prepared_cache.prefix(),
                &pkey,
                rl,
                prompt_ids,
                &ckpt.rows,
                last,
                None,
            )?;
            let local_last = last - prefix_len;
            let resume = ResumePoint {
                next_layer: rl,
                hidden: Plane::Rows(ckpt.rows[prefix_len..].to_vec()),
            };
            let (observed, tap_out) = execute_prepared_prefill_position_exits_resumed(
                plan,
                ops,
                &prompt_ids[prefix_len..],
                runtime.backend(),
                &mut kv,
                Some(resume),
                &[local_last],
                taps,
                &mut sink,
            )
            .map_err(|e| LqlError::exec("DLA resumed forward pass failed", e))?;
            return Ok(DlaTraversalResult {
                observed,
                tap_out,
                h_emb,
                post_attn,
                post_layer,
            });
        }
        let mut kv = v3_continuation(runtime)?.build();
        let resume = ResumePoint {
            next_layer: rl,
            hidden: Plane::Rows(ckpt.rows.clone()),
        };
        let (observed, tap_out) = execute_prepared_prefill_position_exits_resumed(
            plan,
            ops,
            prompt_ids,
            runtime.backend(),
            &mut *kv,
            Some(resume),
            &[last],
            taps,
            &mut sink,
        )
        .map_err(|e| LqlError::exec("DLA resumed forward pass failed", e))?;
        return Ok(DlaTraversalResult {
            observed,
            tap_out,
            h_emb,
            post_attn,
            post_layer,
        });
    }

    let mut sink = |event: PlaneEvent| {
        match event {
            PlaneEvent::Embedded(plane) => {
                h_emb = plane_rows(plane, "embedding")?.last().cloned();
            }
            PlaneEvent::Layer { index, trace } => {
                post_attn[index] = plane_rows(&trace.post_attention, "post_attention")?
                    .last()
                    .cloned();
                post_layer[index] = plane_rows(&trace.post_layer, "post_layer")?.last().cloned();
            }
            _ => {}
        }
        Ok(())
    };

    let can_prefix_cache = prefix_cache::plan_supports_prefix_cache(runtime);
    let (observed, mut tap_out, prefix_len, prefix_rows) =
        if let Some(ref wkey) = cache_key.filter(|_| can_prefix_cache) {
            let pkey = PrefixCacheKey {
                weights: wkey.clone(),
                soft_prompt_sha256: soft_prompt.map(|sp| sp.sha256.clone()),
            };
            let (mut kv, prefix_len, prefix_rows) = prefix_cache::acquire_prefix_state_capturing(
                runtime,
                ops,
                prepared_cache.prefix(),
                &pkey,
                soft_prompt,
                prompt_ids,
                last,
                capture_layer.map(|l| (prepared_cache, l, ckpt_opts.capture_state_fp.as_str())),
            )?;
            let local_last = last - prefix_len;
            let (obs, to) = execute_prepared_prefill_position_exits_with_taps(
                plan,
                ops,
                &prompt_ids[prefix_len..],
                runtime.backend(),
                &mut kv,
                &[local_last],
                taps,
                &mut sink,
            )
            .map_err(|e| LqlError::exec("DLA forward pass failed", e))?;
            prepared_cache.prefix().record_snapshot(
                &pkey,
                prompt_ids.to_vec(),
                kv,
                obs.output.logits.clone(),
            );
            (obs, to, prefix_len, prefix_rows)
        } else if let Some(sp) = soft_prompt {
            let mut kv = v3_continuation(runtime)?.build();
            prefill_prepared_embeds(plan, ops, &sp.embeds, runtime.backend(), &mut *kv)
                .map_err(|e| LqlError::exec("soft-prompt prefix prefill failed", e))?;
            let (obs, to) = execute_prepared_prefill_position_exits_with_taps(
                plan,
                ops,
                prompt_ids,
                runtime.backend(),
                &mut *kv,
                &[last],
                taps,
                &mut sink,
            )
            .map_err(|e| LqlError::exec("DLA forward pass failed", e))?;
            (obs, to, 0, None)
        } else {
            let continuation = v3_continuation(runtime)?;
            let state = requires_continuation(plan).then(|| continuation.build());
            let (obs, to) = execute_prepared_position_exits_with_taps(
                plan,
                ops,
                prompt_ids,
                runtime.backend(),
                state,
                &[last],
                taps,
                &mut sink,
            )
            .map_err(|e| LqlError::exec("DLA forward pass failed", e))?;
            (obs, to, 0, None)
        };

    if let Some(l) = capture_layer {
        if let Some(new_rows) = tap_out.layer_inputs.remove(&l) {
            prepared_cache.record_state_layer_tap_with_prefix(
                &ckpt_opts.capture_state_fp,
                prompt_ids,
                l,
                prefix_len,
                prefix_rows,
                new_rows,
                h_emb.clone(),
                &post_attn,
                &post_layer,
            );
        }
    }

    Ok(DlaTraversalResult {
        observed,
        tap_out,
        h_emb,
        post_attn,
        post_layer,
    })
}

pub(super) fn resolve_dla_layers(
    spec: Option<&CaptureLayers>,
    num_layers: usize,
) -> Result<Vec<usize>, LqlError> {
    let raw: Vec<usize> = match spec {
        None => (0..num_layers).collect(),
        Some(CaptureLayers::One(l)) => vec![*l],
        Some(CaptureLayers::Many(ls)) => ls.clone(),
    };
    let mut seen = BTreeSet::new();
    for &l in &raw {
        if l >= num_layers {
            return Err(LqlError::Execution(format!(
                "DLA: layer {l} is outside the program's 0..{num_layers} layers"
            )));
        }
        if !seen.insert(l) {
            return Err(LqlError::Execution(format!(
                "DLA: layer {l} is listed more than once"
            )));
        }
    }
    Ok(raw)
}

pub(super) fn resolve_dla_target(
    tokenizer: &larql_vindex::tokenizers::Tokenizer,
    target: &DlaTarget,
    clause: &str,
    vocab_size: usize,
) -> Result<(u32, String), LqlError> {
    match target {
        DlaTarget::MaxOther { .. } => Err(LqlError::Execution(format!(
            "{clause} MAX_OTHER is only supported in LOGIT DIFF / DIFF LOGIT DIFF \
             (use a concrete \"<token>\" or ID <n> for DLA / PROJECT OUT)"
        ))),
        DlaTarget::Id(id) => {
            if (*id as usize) >= vocab_size {
                return Err(LqlError::Execution(format!(
                    "DLA {clause} ID {id} is outside vocabulary size {vocab_size}"
                )));
            }
            let label = tokenizer
                .decode(&[*id], false)
                .unwrap_or_else(|_| format!("<id:{id}>"));
            Ok((*id, label))
        }
        DlaTarget::Text(text) => {
            let encoding = tokenizer
                .encode(text.as_str(), false)
                .map_err(|e| LqlError::exec("DLA tokenize target", e))?;
            let ids = encoding.get_ids();
            if ids.len() != 1 {
                let pieces: Vec<String> = ids
                    .iter()
                    .map(|&id| {
                        format!(
                            "{:?} [id {id}]",
                            tokenizer.decode(&[id], false).unwrap_or_default()
                        )
                    })
                    .collect();
                let hint = ids
                    .first()
                    .map(|first| format!("; use `{clause} ID {first}` to target its first token"))
                    .unwrap_or_default();
                return Err(LqlError::Execution(format!(
                    "DLA {clause} {text:?} must encode to exactly 1 token, got {} ({}){hint}",
                    ids.len(),
                    pieces.join(", ")
                )));
            }
            let id = ids[0];
            if (id as usize) >= vocab_size {
                return Err(LqlError::Execution(format!(
                    "DLA {clause} {text:?} resolved to token id {id}, outside vocabulary size {vocab_size}"
                )));
            }
            Ok((id, text.clone()))
        }
    }
}

pub(super) fn plane_rows<'a>(plane: &'a Plane, label: &str) -> Result<&'a [Vec<f32>], VindexError> {
    plane.try_rows().map_err(|e| {
        VindexError::Parse(format!(
            "DLA: {label} has no single [hidden] row per position: {e}"
        ))
    })
}

pub(super) fn mixer_label(attn: &LayerAttention) -> &'static str {
    match attn {
        LayerAttention::Softmax(op) if op.window.is_some() => "sliding",
        LayerAttention::Softmax(_) => "full",
        LayerAttention::ShortConv(_) => "short-conv",
        LayerAttention::GatedDelta(_) => "gated-delta",
        LayerAttention::Kda(_) => "kda",
        LayerAttention::Mamba2(_) => "mamba2",
        LayerAttention::Mla(_) => "mla",
        LayerAttention::ConvQkv(_) => "conv-qkv",
    }
}

impl<'de> serde::Deserialize<'de> for super::dla::DlaLayerRow {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct Raw {
            layer: usize,
            mixer: String,
            operator_dla: f32,
            ffn_dla: f32,
            layer_dla: f32,
            cumulative_dla: f32,
        }
        let raw = Raw::deserialize(deserializer)?;
        let mixer: &'static str = match raw.mixer.as_str() {
            "sliding" => "sliding",
            "full" => "full",
            "short-conv" => "short-conv",
            "gated-delta" => "gated-delta",
            "kda" => "kda",
            "mamba2" => "mamba2",
            "mla" => "mla",
            "conv-qkv" => "conv-qkv",
            other => {
                return Err(serde::de::Error::custom(format!(
                    "unknown DLA mixer label `{other}`"
                )))
            }
        };
        Ok(super::dla::DlaLayerRow {
            layer: raw.layer,
            mixer,
            operator_dla: raw.operator_dla,
            ffn_dla: raw.ffn_dla,
            layer_dla: raw.layer_dla,
            cumulative_dla: raw.cumulative_dla,
        })
    }
}

pub(super) fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum()
}

pub(super) fn dot_diff_f64(u: &[f32], after: &[f32], before: &[f32]) -> f64 {
    u.iter()
        .zip(after.iter().zip(before.iter()))
        .map(|(&ui, (&a, &b))| (ui as f64) * ((a as f64) - (b as f64)))
        .sum()
}

/// Pull a linear direction `u` back through `norm` at operating point `x`, so that
/// `dot(u_eff, x) == dot(u, norm(x))` holds exactly for any additive decomposition of `x`.
pub(super) fn linearize_norm(
    source: &OperandSource<'_>,
    norm: &NormOp,
    x: &[f32],
    u: &[f32],
) -> Result<Vec<f32>, VindexError> {
    let w = source.load(&norm.weight)?;
    let n = x.len();
    if w.len() != n || u.len() != n {
        return Err(VindexError::Parse(format!(
            "norm `{}` width mismatch: x={}, w={}, u={}",
            norm.weight.tensor,
            n,
            w.len(),
            u.len()
        )));
    }
    let inv_n = 1.0f64 / (n as f64);
    match norm.kind {
        NormType::RmsNorm => {
            let mean_sq: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() * inv_n;
            let inv_rms = 1.0f64 / (mean_sq + norm.eps).sqrt();
            let offset = norm.weight_offset as f64;
            Ok(u.iter()
                .zip(w.iter())
                .map(|(&ui, &wi)| ((ui as f64) * ((wi as f64) + offset) * inv_rms) as f32)
                .collect())
        }
        NormType::LayerNorm => {
            let mean: f64 = x.iter().map(|&v| v as f64).sum::<f64>() * inv_n;
            let var: f64 = x
                .iter()
                .map(|&v| {
                    let d = (v as f64) - mean;
                    d * d
                })
                .sum::<f64>()
                * inv_n;
            let inv_std = 1.0f64 / (var + norm.eps).sqrt();
            let offset = norm.weight_offset as f64;
            let uw: Vec<f64> = u
                .iter()
                .zip(w.iter())
                .map(|(&ui, &wi)| (ui as f64) * ((wi as f64) + offset) * inv_std)
                .collect();
            let mean_uw: f64 = uw.iter().sum::<f64>() * inv_n;
            Ok(uw.into_iter().map(|v| (v - mean_uw) as f32).collect())
        }
    }
}

/// Read exactly two rows (`row_a`, `row_b`) of a `[vocab, hidden]` matrix. Uses `load_raw_range`
/// on unpatched float tensors (4 KB instead of 250+ MB) and falls back to `source.load` when
/// patched, overridden, or stored in a packed quantised codec.
pub(super) fn load_two_rows(
    source: &OperandSource<'_>,
    operand: &OperandRef,
    row_a: usize,
    row_b: usize,
    vocab: usize,
    hidden: usize,
) -> Result<(Vec<f32>, Vec<f32>), VindexError> {
    if !source.is_overridden(operand) && !source.is_patched(operand) {
        if let Some(dtype) = source.stored_dtype(operand) {
            let elem_bytes: Option<usize> = match dtype {
                "BF16" | "F16" => Some(2),
                "F32" => Some(4),
                _ => None,
            };
            if let Some(eb) = elem_bytes {
                let row_bytes = (hidden * eb) as u64;
                let total_bytes = (vocab as u64) * row_bytes;
                let store = source.store();
                let raw_a = store.load_raw_range(
                    operand,
                    total_bytes,
                    (row_a as u64) * row_bytes,
                    row_bytes,
                )?;
                let raw_b = store.load_raw_range(
                    operand,
                    total_bytes,
                    (row_b as u64) * row_bytes,
                    row_bytes,
                )?;
                return Ok((
                    widen_float_row(&raw_a.dtype, &raw_a.bytes)?,
                    widen_float_row(&raw_b.dtype, &raw_b.bytes)?,
                ));
            }
        }
    }
    let full = source.load(operand)?;
    let start_a = row_a * hidden;
    let start_b = row_b * hidden;
    Ok((
        full[start_a..start_a + hidden].to_vec(),
        full[start_b..start_b + hidden].to_vec(),
    ))
}

fn widen_float_row(dtype: &str, bytes: &[u8]) -> Result<Vec<f32>, VindexError> {
    match dtype {
        "F32" => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        "BF16" => Ok(bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect()),
        "F16" => Ok(larql_models::quant::half::decode_f16(bytes)),
        other => Err(VindexError::Parse(format!(
            "unsupported float row dtype `{other}`"
        ))),
    }
}

/// Format a [`super::dla::DlaReport`] as human-readable aligned tables.
pub(super) fn format_dla_report(report: &super::dla::DlaReport) -> Vec<String> {
    let mode = if report.executes_patched {
        "patched"
    } else {
        "stored"
    };
    let mut out = vec![
        format!(
            "Direct Logit Attribution ({} prompt tokens, executes: {mode}):",
            report.prompt_ids.len()
        ),
        format!(
            "  Target A: {:?} [id {}]  logit = {:+.4}",
            report.target_a, report.token_id_a, report.logit_a
        ),
        format!(
            "  Target B: {:?} [id {}]  logit = {:+.4}",
            report.target_b, report.token_id_b, report.logit_b
        ),
        format!(
            "  Logit diff (A - B): {:+.4}   (DLA sum: {:+.4}, residual: {:.2e})",
            report.exact_logit_diff,
            report.total_dla,
            (report.total_dla - report.pre_softcap_diff).abs()
        ),
    ];
    if let Some(cap) = report.softcapping {
        out.push(format!(
            "  Note: output softcapping = {cap}; DLA decomposes pre-softcap diff ({:+.4}).",
            report.pre_softcap_diff
        ));
    }
    out.push(String::new());
    out.push(format!(
        "  {:<6} {:<12} {:>10} {:>10} {:>10} {:>10}",
        "Layer", "Mixer", "Op DLA", "FFN DLA", "Layer DLA", "Cum DLA"
    ));
    out.push(format!("  {}", "-".repeat(62)));
    out.push(format!(
        "  {:<6} {:<12} {:>+10.4} {:>10} {:>+10.4} {:>+10.4}",
        "emb", "-", report.embedding_dla, "-", report.embedding_dla, report.embedding_dla
    ));
    for row in &report.layers {
        out.push(format!(
            "  L{:<5} {:<12} {:>+10.4} {:>+10.4} {:>+10.4} {:>+10.4}",
            row.layer, row.mixer, row.operator_dla, row.ffn_dla, row.layer_dla, row.cumulative_dla
        ));
    }

    if !report.top_columns.is_empty() {
        out.push(String::new());
        out.push(format!(
            "Top {} FFN columns/neurons (across {} dense FFN layer(s)):",
            report.top_columns.len(),
            report.dense_ffn_layers_attributed
        ));
        out.push(format!(
            "  {:>4}  {:<6} {:>6} {:>10} {:>12} {:>10}",
            "Rank", "Layer", "Col", "Act", "Proj (u·w)", "Col DLA"
        ));
        out.push(format!("  {}", "-".repeat(54)));
        for (i, col) in report.top_columns.iter().enumerate() {
            out.push(format!(
                "  {:>4}  L{:<5} {:>6} {:>+10.4} {:>+12.4} {:>+10.4}",
                i + 1,
                col.layer,
                col.column,
                col.activation,
                col.projection,
                col.contribution
            ));
        }
    }

    if !report.top_heads.is_empty() {
        out.push(String::new());
        out.push(format!(
            "Top {} attention heads (across {} softmax layer(s)):",
            report.top_heads.len(),
            report.softmax_layers_attributed
        ));
        out.push(format!(
            "  {:>4}  {:<6} {:<6} {:>10} {:>10}",
            "Rank", "Layer", "Head", "||h_out||", "Head DLA"
        ));
        out.push(format!("  {}", "-".repeat(42)));
        for (i, h) in report.top_heads.iter().enumerate() {
            out.push(format!(
                "  {:>4}  L{:<5} H{:02}    {:>10.4} {:>+10.4}",
                i + 1,
                h.layer,
                h.head,
                h.head_norm,
                h.contribution
            ));
        }
    }

    if !report.top_channels.is_empty() {
        out.push(String::new());
        out.push(format!(
            "Top {} ShortConv channels (across {} ShortConv layer(s)):",
            report.top_channels.len(),
            report.short_conv_layers_attributed
        ));
        out.push(format!(
            "  {:>4}  {:<6} {:>6} {:>10} {:>12} {:>10}",
            "Rank", "Layer", "Chan", "GatedY", "Proj (u·w)", "Chan DLA"
        ));
        out.push(format!("  {}", "-".repeat(54)));
        for (i, ch) in report.top_channels.iter().enumerate() {
            out.push(format!(
                "  {:>4}  L{:<5} {:>6} {:>+10.4} {:>+12.4} {:>+10.4}",
                i + 1,
                ch.layer,
                ch.channel,
                ch.activation,
                ch.projection,
                ch.contribution
            ));
        }
    }

    out.push(format!("  {:.0}ms", report.elapsed_ms));
    out
}

/// Resolve frozen-prefix `layer_L` resume or capture options for plain `Session::dla`.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_plain_dla_checkpoint_opts(
    plan: &larql_vindex::format::vindex3::opplan::ComponentOpPlan,
    tokenizer: &larql_vindex::tokenizers::Tokenizer,
    bos_token: Option<u32>,
    prepared_cache: &PreparedCache,
    cache_key: Option<&PreparedCacheKey>,
    prompt: &str,
    layers: Option<&CaptureLayers>,
    top_columns: Option<u32>,
    top_heads: Option<u32>,
    top_channels: Option<u32>,
) -> Result<DlaCheckpointOpts, LqlError> {
    let mut ckpt_opts = DlaCheckpointOpts::default();
    let Some(dl) = super::ref_overlay::best_plain_dirty_layer(plan, prepared_cache, cache_key)
    else {
        return Ok(ckpt_opts);
    };
    let req_layers = resolve_dla_layers(layers, plan.layers.len())?;
    let want_cols = top_columns.unwrap_or(0) > 0;
    let want_heads = top_heads.unwrap_or(0) > 0;
    let want_chans = top_channels.unwrap_or(0) > 0;
    let min_tap_layer = req_layers
        .iter()
        .copied()
        .filter(|&l| {
            (want_cols
                && plan.layers[l]
                    .ffn
                    .as_ref()
                    .and_then(LayerFfn::dense)
                    .is_some())
                || (want_heads && plan.layers[l].attention.softmax().is_some())
                || (want_chans && matches!(plan.layers[l].attention, LayerAttention::ShortConv(_)))
        })
        .min()
        .unwrap_or(plan.layers.len());
    let Some(max_l) = Some(dl.min(min_tap_layer)).filter(|&l| l > 0) else {
        return Ok(ckpt_opts);
    };
    let prompt_ids = super::encode_raw_prompt(tokenizer, prompt, bos_token)?;
    let resume_from = prepared_cache
        .get_prefix_layer_at_most(plan, cache_key, None, &prompt_ids, max_l)
        .filter(|(rl, ckpt)| {
            req_layers.iter().all(|&l| l >= *rl)
                || (ckpt.post_attn_last.len() == *rl && ckpt.post_layer_last.len() == *rl)
        });
    if resume_from.is_some() {
        ckpt_opts.resume_from = resume_from;
    } else if let Some(pfp) =
        super::disk_cache::prefix_state_fingerprint(plan, cache_key, None, max_l)
    {
        ckpt_opts.capture_layer = Some(max_l);
        ckpt_opts.capture_state_fp = pfp;
    }
    Ok(ckpt_opts)
}

/// Validate a [`ConditionalDlaSpec`] upfront and compute the deepest layer `0 < l < num_layers`
/// whose input residual can be tapped during Stage-1 `LOGIT DIFF` so a triggered DLA pass runs
/// only layers `l..num_layers` (bit-exact with full DLA).
pub(super) fn min_dla_tap_layer(
    plan: &larql_vindex::format::vindex3::opplan::ComponentOpPlan,
    spec: &ConditionalDlaSpec,
) -> Result<Option<usize>, LqlError> {
    if spec.top_columns == Some(0) {
        return Err(LqlError::Execution(
            "WITH DLA IF: TOP column/neuron count must be at least 1".into(),
        ));
    }
    if spec.top_heads == Some(0) {
        return Err(LqlError::Execution(
            "WITH DLA IF: TOP head count must be at least 1".into(),
        ));
    }
    if spec.top_channels == Some(0) {
        return Err(LqlError::Execution(
            "WITH DLA IF: TOP channel count must be at least 1".into(),
        ));
    }
    let req_layers = resolve_dla_layers(spec.layers.as_ref(), plan.layers.len())?;
    let want_cols = spec.top_columns.unwrap_or(0) > 0;
    let want_heads = spec.top_heads.unwrap_or(0) > 0;
    let want_chans = spec.top_channels.unwrap_or(0) > 0;
    let tap = if want_cols || want_heads || want_chans {
        req_layers
            .iter()
            .copied()
            .filter(|&l| {
                (want_cols
                    && plan.layers[l]
                        .ffn
                        .as_ref()
                        .and_then(LayerFfn::dense)
                        .is_some())
                    || (want_heads && plan.layers[l].attention.softmax().is_some())
                    || (want_chans
                        && matches!(plan.layers[l].attention, LayerAttention::ShortConv(_)))
            })
            .min()
            .unwrap_or_else(|| plan.layers.len().saturating_sub(1))
    } else {
        plan.layers.len().saturating_sub(1)
    };
    Ok((tap > 0 && tap < plan.layers.len()).then_some(tap))
}
