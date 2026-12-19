//! In-memory counterfactual overlay mutations (`restore_from_base`, `scale_delta`, `reset_patches`).
//!
//! Resolves structured target specs (`layer`/`layers`, `head`/`heads`, `column`/`columns`,
//! `channel`/`channels`, `matrix`, or explicit `tensor`) against the bound [`ComponentOpPlan`]
//! and mutates the active external overlay directly in RAM with zero disk writes.

use std::path::Path;
use std::sync::Arc;

use larql_vindex::format::vindex3::knowledge::{
    blend_external_overlays, load_safetensors_overlay, ExternalOverlaySummary, LiveTensor,
    OverlayMutationResult, SliceAxis, TensorSliceEdit,
};
use larql_vindex::format::vindex3::opplan::{
    ComponentOpPlan, LayerAttention, LayerFfn, OperandRef,
};
use serde::Deserialize;

use crate::error::LqlError;
use crate::executor::{Backend, Session};

/// One weighted overlay component for in-memory [`Session::blend_overlays`].
#[derive(Debug, Clone, Deserialize)]
pub struct BlendComponent {
    pub path: String,
    pub weight: f64,
}

/// Structured target specification for `restore_from_base` and `scale_delta`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct OverlayTargetSpec {
    #[serde(default)]
    pub layer: Option<usize>,
    #[serde(default)]
    pub layers: Option<Vec<usize>>,
    #[serde(default, alias = "neuron")]
    pub column: Option<usize>,
    #[serde(default, alias = "neurons")]
    pub columns: Option<Vec<usize>>,
    #[serde(default)]
    pub head: Option<usize>,
    #[serde(default)]
    pub heads: Option<Vec<usize>>,
    /// Optional matrix selector (`"o_proj"`, `"q_proj"`, `"k_proj"`, `"v_proj"`, `"gate_proj"`,
    /// `"w2"`, `"w1"`, `"w3"`, `"in_proj"`, `"out_proj"`, or `"all"`).
    #[serde(default)]
    pub matrix: Option<String>,
    #[serde(default)]
    pub channel: Option<usize>,
    #[serde(default)]
    pub channels: Option<Vec<usize>>,
    #[serde(default)]
    pub tensor: Option<String>,
}

impl OverlayTargetSpec {
    pub fn is_empty(&self) -> bool {
        self.layer.is_none()
            && self.layers.is_none()
            && self.column.is_none()
            && self.columns.is_none()
            && self.head.is_none()
            && self.heads.is_none()
            && self.channel.is_none()
            && self.channels.is_none()
            && self.tensor.is_none()
    }
}

impl Session {
    /// Restore targeted slices of the active external weight overlay back to canonical Base bytes
    /// in RAM (`scale == 0.0`). Fully restored tensors are removed from the active overlay view,
    /// advancing `first_dirty_layer` automatically.
    pub fn restore_from_base(
        &mut self,
        targets: &[OverlayTargetSpec],
    ) -> Result<OverlayMutationResult, LqlError> {
        self.scale_delta(targets, 0.0)
    }

    /// Scale the overlay delta (`W_base + scale * (W_orig_overlay - W_base)`) on targeted slices
    /// directly in RAM, preserving `cache.base` and Base hidden/DLA/layer caches.
    pub fn scale_delta(
        &mut self,
        targets: &[OverlayTargetSpec],
        scale: f64,
    ) -> Result<OverlayMutationResult, LqlError> {
        if targets.is_empty() {
            return Err(LqlError::Execution(
                "restore_from_base / scale_delta requires at least one target".into(),
            ));
        }
        let Backend::Vindex3 {
            path,
            runtime,
            overlay,
            prepared_cache,
            ..
        } = &mut self.backend
        else {
            return Err(LqlError::Execution(
                "restore_from_base / scale_delta requires a bound VINDEX3 container".into(),
            ));
        };
        let plan = runtime.plan();
        let store = runtime.store();
        let ext = overlay.external_overlay_mut().ok_or_else(|| {
            LqlError::Execution(
                "restore_from_base / scale_delta requires an active OVERLAY SAFETENSORS or OVERLAY LORA mount"
                    .into(),
            )
        })?;
        let mut edits = Vec::new();
        for target in targets {
            resolve_target_edits(plan, ext.original_tensors(), target, &mut edits)?;
        }
        let result = ext
            .apply_delta_scale(store, &edits, scale)
            .map_err(|e| LqlError::exec("in-memory overlay mutation failed", e))?;
        ext.recompute_integrity(path, plan)
            .map_err(|e| LqlError::exec("overlay integrity refresh failed", e))?;
        prepared_cache.clear_patched();
        Ok(result)
    }

    /// Reset all in-memory overlay mutations (`restore_from_base` / `scale_delta`) and any staged
    /// live weight edits back to the mounted external overlay's original snapshot in `<1ms`,
    /// keeping `cache.base` and all Base hidden/DLA/layer caches hot.
    pub fn reset_patches(&mut self) -> Result<bool, LqlError> {
        let Backend::Vindex3 {
            path,
            runtime,
            overlay,
            prepared_cache,
            ..
        } = &mut self.backend
        else {
            return Err(LqlError::Execution(
                "reset_patches requires a bound VINDEX3 container".into(),
            ));
        };
        let mut changed = false;
        if let Some(ext) = overlay.external_overlay_mut() {
            let ext_changed = ext
                .reset_to_original()
                .map_err(|e| LqlError::exec("reset_patches failed", e))?;
            if ext_changed {
                ext.recompute_integrity(path, runtime.plan())
                    .map_err(|e| LqlError::exec("overlay integrity refresh failed", e))?;
                changed = true;
            }
        }
        if overlay.discard_session_weight_ops() > 0 {
            changed = true;
        }
        prepared_cache.clear_patched();
        Ok(changed)
    }

    /// Blend one or more safetensors checkpoints directly in RAM (`W_base + sum w_i (W_i - W_base)`)
    /// and mount the result as the active external overlay with zero disk writes.
    /// Source overlays are cached in RAM by canonical path so multi-alpha sweeps (`0.0..1.0`)
    /// perform zero disk I/O after the first load.
    pub fn blend_overlays(
        &mut self,
        components: &[BlendComponent],
    ) -> Result<ExternalOverlaySummary, LqlError> {
        if components.is_empty() {
            return Err(LqlError::Execution(
                "blend_overlays requires at least one source component".into(),
            ));
        }
        let Backend::Vindex3 {
            path,
            runtime,
            overlay,
            prepared_cache,
            ..
        } = &mut self.backend
        else {
            return Err(LqlError::Execution(
                "blend_overlays requires a bound VINDEX3 container".into(),
            ));
        };
        let mut loaded = Vec::with_capacity(components.len());
        for comp in components {
            let src_path = Path::new(&comp.path);
            let canon_key = std::fs::canonicalize(src_path)
                .unwrap_or_else(|_| src_path.to_path_buf())
                .display()
                .to_string();
            let arc_ov = if let Some(hit) = prepared_cache.get_banked_overlay(&canon_key) {
                hit
            } else {
                let ov = load_safetensors_overlay(path, runtime.plan(), src_path)
                    .map_err(|e| LqlError::exec("blend_overlays load source failed", e))?;
                let arc = Arc::new(ov);
                prepared_cache.put_banked_overlay(canon_key, Arc::clone(&arc));
                arc
            };
            loaded.push((arc_ov, comp.weight));
        }
        let refs: Vec<(
            &larql_vindex::format::vindex3::knowledge::ExternalWeightOverlay,
            f64,
        )> = loaded.iter().map(|(ov, w)| (ov.as_ref(), *w)).collect();
        let blended = blend_external_overlays(path, runtime.plan(), &refs)
            .map_err(|e| LqlError::exec("blend_overlays failed", e))?;
        let summary = blended.summary();
        overlay.set_external_overlay(blended);
        prepared_cache.clear_patched();
        Ok(summary)
    }
}

pub(super) fn resolve_target_edits(
    plan: &ComponentOpPlan,
    orig_tensors: &[LiveTensor],
    spec: &OverlayTargetSpec,
    out: &mut Vec<TensorSliceEdit>,
) -> Result<(), LqlError> {
    if let Some(ref name) = spec.tensor {
        let matched = find_original_tensor(orig_tensors, name).ok_or_else(|| {
            LqlError::Execution(format!(
                "overlay target tensor `{name}` is not present in the mounted overlay"
            ))
        })?;
        let cols = collect_indices(spec.column, spec.columns.as_deref());
        let slice = if !cols.is_empty() {
            SliceAxis::Columns(cols)
        } else {
            SliceAxis::All
        };
        out.push(TensorSliceEdit {
            object: matched.object.clone(),
            tensor: matched.tensor.clone(),
            slice,
        });
        return Ok(());
    }

    let layers = collect_indices(spec.layer, spec.layers.as_deref());
    if layers.is_empty() {
        return Err(LqlError::Execution(
            "overlay target must specify `layer`/`layers` or `tensor`".into(),
        ));
    }
    for &l in &layers {
        if l >= plan.layers.len() {
            return Err(LqlError::Execution(format!(
                "overlay target layer {l} is outside 0..{}",
                plan.layers.len()
            )));
        }
    }

    let heads = collect_indices(spec.head, spec.heads.as_deref());
    let cols = collect_indices(spec.column, spec.columns.as_deref());
    let channels = collect_indices(spec.channel, spec.channels.as_deref());
    let matrix = spec.matrix.as_deref().map(str::to_ascii_lowercase);

    for l in layers {
        let lp = &plan.layers[l];
        if !heads.is_empty() {
            let attn = lp.attention.softmax().ok_or_else(|| {
                LqlError::Execution(format!(
                    "layer {l} is not a softmax attention layer (cannot target heads)"
                ))
            })?;
            push_head_edits(l, attn, &heads, matrix.as_deref(), out)?;
        }
        if !cols.is_empty() {
            let ffn = lp.ffn.as_ref().and_then(LayerFfn::dense).ok_or_else(|| {
                LqlError::Execution(format!(
                    "layer {l} has no dense FFN (cannot target columns/neurons)"
                ))
            })?;
            match matrix.as_deref().unwrap_or("w2") {
                "w2" | "down" | "down_proj" => {
                    push_op(&ffn.down, SliceAxis::Columns(cols.clone()), out);
                }
                "w1" | "gate" | "gate_proj" => {
                    let g = ffn.gate.as_ref().ok_or_else(|| {
                        LqlError::Execution(format!("layer {l} dense FFN has no gate matrix"))
                    })?;
                    push_op(g, SliceAxis::Rows(cols.clone()), out);
                }
                "w3" | "up" | "up_proj" => {
                    push_op(&ffn.up, SliceAxis::Rows(cols.clone()), out);
                }
                "all" => {
                    push_op(&ffn.down, SliceAxis::Columns(cols.clone()), out);
                    push_op(&ffn.up, SliceAxis::Rows(cols.clone()), out);
                    if let Some(g) = &ffn.gate {
                        push_op(g, SliceAxis::Rows(cols.clone()), out);
                    }
                }
                other => {
                    return Err(LqlError::Execution(format!(
                        "unsupported FFN matrix selector `{other}` (expected w2/down, w1/gate, w3/up, or all)"
                    )));
                }
            }
        }
        if !channels.is_empty() {
            let LayerAttention::ShortConv(sc) = &lp.attention else {
                return Err(LqlError::Execution(format!(
                    "layer {l} is not a ShortConv layer (cannot target channels)"
                )));
            };
            push_op(&sc.out_proj, SliceAxis::Columns(channels.clone()), out);
        }
        if heads.is_empty() && cols.is_empty() && channels.is_empty() {
            push_whole_layer_edits(plan, l, matrix.as_deref(), out)?;
        }
    }
    Ok(())
}

fn push_head_edits(
    layer: usize,
    attn: &larql_vindex::format::vindex3::opplan::AttentionOp,
    heads: &[usize],
    matrix: Option<&str>,
    out: &mut Vec<TensorSliceEdit>,
) -> Result<(), LqlError> {
    let hd = attn.head_dim;
    let expand = |hs: &[usize], max_h: usize, kind: &str| -> Result<Vec<usize>, LqlError> {
        let mut idx = Vec::with_capacity(hs.len() * hd);
        for &h in hs {
            if h >= max_h {
                return Err(LqlError::Execution(format!(
                    "layer {layer} {kind} head {h} out of range (0..{max_h})"
                )));
            }
            idx.extend(h * hd..(h + 1) * hd);
        }
        Ok(idx)
    };
    match matrix.unwrap_or("o_proj") {
        "o_proj" | "o" => {
            let idx = expand(heads, attn.num_q_heads, "query")?;
            push_op(&attn.o, SliceAxis::Columns(idx), out);
        }
        "q_proj" | "q" => {
            let idx = expand(heads, attn.num_q_heads, "query")?;
            push_op(&attn.q, SliceAxis::Rows(idx), out);
        }
        "k_proj" | "k" => {
            let idx = expand(heads, attn.num_kv_heads, "kv")?;
            push_op(&attn.k, SliceAxis::Rows(idx), out);
        }
        "v_proj" | "v" => {
            let idx = expand(heads, attn.num_kv_heads, "kv")?;
            push_op(&attn.v, SliceAxis::Rows(idx), out);
        }
        "gate_proj" | "gate" => {
            let gate = attn.output_gate.as_ref().ok_or_else(|| {
                LqlError::Execution(format!("layer {layer} softmax attention has no gate_proj"))
            })?;
            let rows = gate_head_rows(layer, attn, &gate.projection, heads)?;
            push_op(&gate.projection, SliceAxis::Rows(rows), out);
        }
        "all" => {
            let q_idx = expand(heads, attn.num_q_heads, "query")?;
            push_op(&attn.o, SliceAxis::Columns(q_idx.clone()), out);
            push_op(&attn.q, SliceAxis::Rows(q_idx), out);
            if let Some(gate) = &attn.output_gate {
                let rows = gate_head_rows(layer, attn, &gate.projection, heads)?;
                push_op(&gate.projection, SliceAxis::Rows(rows), out);
            }
            let kv_heads: Vec<usize> = heads
                .iter()
                .copied()
                .filter(|&h| h < attn.num_kv_heads)
                .collect();
            if !kv_heads.is_empty() {
                let kv_idx = expand(&kv_heads, attn.num_kv_heads, "kv")?;
                push_op(&attn.k, SliceAxis::Rows(kv_idx.clone()), out);
                if !attn.v_from_k {
                    push_op(&attn.v, SliceAxis::Rows(kv_idx), out);
                }
            }
        }
        other => {
            return Err(LqlError::Execution(format!(
                "unsupported attention matrix selector `{other}` (expected o_proj, q_proj, k_proj, v_proj, gate_proj, or all)"
            )));
        }
    }
    Ok(())
}

fn gate_head_rows(
    layer: usize,
    attn: &larql_vindex::format::vindex3::opplan::AttentionOp,
    gate_op: &OperandRef,
    heads: &[usize],
) -> Result<Vec<usize>, LqlError> {
    let out_rows = gate_op.shape.first().copied().unwrap_or(0);
    if out_rows == attn.num_q_heads {
        for &h in heads {
            if h >= attn.num_q_heads {
                return Err(LqlError::Execution(format!(
                    "layer {layer} gate head {h} out of range (0..{})",
                    attn.num_q_heads
                )));
            }
        }
        return Ok(heads.to_vec());
    }
    let hd = attn.head_dim;
    if out_rows == attn.num_q_heads * hd {
        let mut idx = Vec::with_capacity(heads.len() * hd);
        for &h in heads {
            if h >= attn.num_q_heads {
                return Err(LqlError::Execution(format!(
                    "layer {layer} gate head {h} out of range (0..{})",
                    attn.num_q_heads
                )));
            }
            idx.extend(h * hd..(h + 1) * hd);
        }
        return Ok(idx);
    }
    Err(LqlError::Execution(format!(
        "layer {layer} gate_proj has unexpected shape {:?}",
        gate_op.shape
    )))
}

fn push_whole_layer_edits(
    plan: &ComponentOpPlan,
    layer: usize,
    matrix: Option<&str>,
    out: &mut Vec<TensorSliceEdit>,
) -> Result<(), LqlError> {
    let lp = &plan.layers[layer];
    if let Some(m) = matrix.filter(|m| *m != "all") {
        match m {
            "o_proj" | "o" => {
                let a = lp.attention.softmax().ok_or_else(|| {
                    LqlError::Execution(format!("layer {layer} is not softmax attention"))
                })?;
                push_op(&a.o, SliceAxis::All, out);
            }
            "q_proj" | "q" => {
                let a = lp.attention.softmax().ok_or_else(|| {
                    LqlError::Execution(format!("layer {layer} is not softmax attention"))
                })?;
                push_op(&a.q, SliceAxis::All, out);
            }
            "k_proj" | "k" => {
                let a = lp.attention.softmax().ok_or_else(|| {
                    LqlError::Execution(format!("layer {layer} is not softmax attention"))
                })?;
                push_op(&a.k, SliceAxis::All, out);
            }
            "v_proj" | "v" => {
                let a = lp.attention.softmax().ok_or_else(|| {
                    LqlError::Execution(format!("layer {layer} is not softmax attention"))
                })?;
                push_op(&a.v, SliceAxis::All, out);
            }
            "gate_proj" | "gate" => {
                let a = lp.attention.softmax().ok_or_else(|| {
                    LqlError::Execution(format!("layer {layer} is not softmax attention"))
                })?;
                let g = a.output_gate.as_ref().ok_or_else(|| {
                    LqlError::Execution(format!("layer {layer} has no gate_proj"))
                })?;
                push_op(&g.projection, SliceAxis::All, out);
            }
            "w2" | "down" | "down_proj" => {
                let f = lp.ffn.as_ref().and_then(LayerFfn::dense).ok_or_else(|| {
                    LqlError::Execution(format!("layer {layer} has no dense FFN"))
                })?;
                push_op(&f.down, SliceAxis::All, out);
            }
            "w1" => {
                let f = lp.ffn.as_ref().and_then(LayerFfn::dense).ok_or_else(|| {
                    LqlError::Execution(format!("layer {layer} has no dense FFN"))
                })?;
                let g = f.gate.as_ref().ok_or_else(|| {
                    LqlError::Execution(format!("layer {layer} dense FFN has no gate"))
                })?;
                push_op(g, SliceAxis::All, out);
            }
            "w3" | "up" | "up_proj" => {
                let f = lp.ffn.as_ref().and_then(LayerFfn::dense).ok_or_else(|| {
                    LqlError::Execution(format!("layer {layer} has no dense FFN"))
                })?;
                push_op(&f.up, SliceAxis::All, out);
            }
            "in_proj" => {
                let LayerAttention::ShortConv(sc) = &lp.attention else {
                    return Err(LqlError::Execution(format!(
                        "layer {layer} is not ShortConv"
                    )));
                };
                push_op(&sc.in_proj, SliceAxis::All, out);
            }
            "out_proj" => {
                let LayerAttention::ShortConv(sc) = &lp.attention else {
                    return Err(LqlError::Execution(format!(
                        "layer {layer} is not ShortConv"
                    )));
                };
                push_op(&sc.out_proj, SliceAxis::All, out);
            }
            other => {
                return Err(LqlError::Execution(format!(
                    "unsupported matrix selector `{other}`"
                )));
            }
        }
        return Ok(());
    }

    // Whole-layer restoration/scaling: include every planned matrix operand + non-matrix layer ops.
    for planned in plan.planned_operands() {
        if planned.layer == Some(layer) {
            push_op(&planned.operand, SliceAxis::All, out);
        }
    }
    for norm in [
        &lp.pre_attention_norm,
        &lp.post_attention_norm,
        &lp.pre_ffn_norm,
        &lp.post_ffn_norm,
    ]
    .into_iter()
    .flatten()
    {
        push_op(&norm.weight, SliceAxis::All, out);
    }
    if let Some(s) = &lp.layer_scale {
        push_op(s, SliceAxis::All, out);
    }
    match &lp.attention {
        LayerAttention::Softmax(a) => {
            if let Some(qk) = &a.qk_norm {
                push_op(&qk.q, SliceAxis::All, out);
                push_op(&qk.k, SliceAxis::All, out);
            }
            for b in [&a.q_bias, &a.k_bias, &a.v_bias, &a.o_bias]
                .into_iter()
                .flatten()
            {
                push_op(b, SliceAxis::All, out);
            }
        }
        LayerAttention::ShortConv(sc) => {
            push_op(&sc.conv_weight, SliceAxis::All, out);
            for b in [&sc.in_proj_bias, &sc.conv_bias, &sc.out_proj_bias]
                .into_iter()
                .flatten()
            {
                push_op(b, SliceAxis::All, out);
            }
        }
        _ => {}
    }
    Ok(())
}

fn push_op(op: &OperandRef, slice: SliceAxis, out: &mut Vec<TensorSliceEdit>) {
    out.push(TensorSliceEdit {
        object: op.object.clone(),
        tensor: op.tensor.clone(),
        slice,
    });
}

fn collect_indices(single: Option<usize>, many: Option<&[usize]>) -> Vec<usize> {
    let mut out = Vec::new();
    if let Some(v) = single {
        out.push(v);
    }
    if let Some(vs) = many {
        out.extend_from_slice(vs);
    }
    out
}

fn find_original_tensor<'a>(orig: &'a [LiveTensor], name: &str) -> Option<&'a LiveTensor> {
    orig.iter().find(|t| t.tensor == name).or_else(|| {
        orig.iter().find(|t| {
            name.ends_with(&format!(".{}", t.tensor)) || t.tensor.ends_with(&format!(".{name}"))
        })
    })
}
