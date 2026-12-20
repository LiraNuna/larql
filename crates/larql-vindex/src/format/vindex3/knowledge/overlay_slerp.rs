//! In-RAM tiered SLERP / LERP / delta-scaling / layer-grafting with automatic sandwich
//! post-norm ballast-row pinning and attention head/KV-group slice freezing.
//!
//! 100% model-agnostic: classifies every tensor's layer, mixer kind (full vs sliding softmax
//! attention vs ShortConv), dense FFN role (`gate` / `up` / `down`), head/KV slice bounds, and
//! post-norm ballast rows directly from [`ComponentOpPlan`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::external_overlay::ExternalWeightOverlay;
use super::external_overlay_io::{build_catalog, hex_digest};
use super::live_weights::{LiveTensor, LiveWeightView};
use super::overlay_interference::{bf16_to_f64, load_base_f32, map_segments, TensorKey};
use super::overlay_ops::{SliceAxis, TensorSliceEdit};
use super::overlay_stats::compute_overlay_integrity_stats;
use super::overlay_stats_math::find_ballast_rows_with;
use crate::error::VindexError;
use crate::format::vindex3::opplan::exec::operands::OperandOverrides;
use crate::format::vindex3::opplan::{ComponentOpPlan, LayerAttention, LayerFfn, OperandRef};

/// Interpolation / combination mode for a tensor under [`slerp_external_overlays`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlerpMode {
    /// Unit-sphere SLERP direction scaled by `(1 - t)*||d_a|| + t*||d_b||` (norm-bounded).
    #[serde(alias = "unit")]
    SlerpUnit,
    /// Guarded raw-vector SLERP `(sin((1-t)*om)*d_a + sin(t*om)*d_b)/sin(om)`; refuses `cos < -0.05`.
    #[serde(alias = "raw")]
    SlerpRaw,
    /// Exact convex linear interpolation `(1 - t)*d_a + t*d_b`.
    Lerp,
    /// Scale primary delta `t * d_a` (refuses non-zero donor delta unless `ignore_other = true`).
    #[serde(alias = "scale_w13", alias = "scale_a")]
    ScalePrimary,
    /// Scale donor delta `t * d_b` (refuses non-zero primary delta unless `ignore_other = true`).
    #[serde(alias = "scale_b")]
    ScaleDonor,
    /// Reset tensor to exact canonical Base bytes (`delta = 0`).
    #[serde(alias = "raw_base", alias = "zero")]
    Base,
    /// Keep exact primary checkpoint bytes (`t = 0`).
    #[serde(alias = "a")]
    Primary,
    /// Take exact donor checkpoint bytes (`t = 1`).
    #[serde(alias = "b")]
    Donor,
}

/// Architecture-agnostic component filter matching tensors derived from [`ComponentOpPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlerpComponentFilter {
    All,
    Attn,
    AttnFull,
    AttnSliding,
    ShortConv,
    Ffn,
    #[serde(alias = "w2", alias = "down", alias = "down_proj")]
    FfnDown,
    #[serde(alias = "w13", alias = "gate_up")]
    FfnGateUp,
    #[serde(alias = "w1", alias = "gate", alias = "gate_proj")]
    FfnGate,
    #[serde(alias = "w3", alias = "up", alias = "up_proj")]
    FfnUp,
    Other,
}

/// One declarative per-layer / per-component override rule for [`SlerpSpec`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlerpRule {
    #[serde(default)]
    pub layers: Option<Vec<usize>>,
    #[serde(default)]
    pub layer_min: Option<usize>,
    #[serde(default)]
    pub layer_max: Option<usize>,
    #[serde(default)]
    pub components: Vec<SlerpComponentFilter>,
    pub mode: SlerpMode,
    #[serde(default)]
    pub t: f64,
    #[serde(default)]
    pub ignore_other: bool,
    #[serde(default)]
    pub allow_obtuse: bool,
}

fn default_slerp_mode() -> SlerpMode {
    SlerpMode::SlerpUnit
}

fn default_ballast_rel() -> Option<f64> {
    Some(0.10)
}

fn default_ballast_abs() -> f64 {
    1e-3
}

/// Full specification for [`slerp_external_overlays`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlerpSpec {
    #[serde(default = "default_slerp_mode")]
    pub default_mode: SlerpMode,
    #[serde(default)]
    pub default_t: f64,
    #[serde(default)]
    pub rules: Vec<SlerpRule>,
    /// Relative sandwich post-norm ballast pinning fraction (`Some(0.10)` = Atlas §2.3).
    /// Pass `None` to disable relative pinning (absolute threshold still applies if > 0).
    #[serde(default = "default_ballast_rel")]
    pub ballast_rel: Option<f64>,
    /// Absolute sandwich post-norm ballast threshold (`0.0` disables absolute pinning).
    #[serde(default = "default_ballast_abs")]
    pub ballast_abs: f64,
    /// Freeze specific `(layer, q_head)` attention slices to canonical Base.
    #[serde(default)]
    pub freeze_heads: Vec<(usize, usize)>,
    /// Freeze specific `(layer, kv_group)` attention slices to canonical Base.
    #[serde(default)]
    pub freeze_kv_groups: Vec<(usize, usize)>,
    /// Shorthand freeze slice tokens like `"L22.H00"`, `"L22.H12"`, `"L22.KV3"`.
    #[serde(default)]
    pub freeze_slices: Vec<String>,
    /// Additional explicit slice edits pinned to canonical Base after interpolation.
    #[serde(skip)]
    pub extra_freeze_edits: Vec<TensorSliceEdit>,
}

impl Default for SlerpSpec {
    fn default() -> Self {
        Self {
            default_mode: default_slerp_mode(),
            default_t: 0.5,
            rules: Vec::new(),
            ballast_rel: default_ballast_rel(),
            ballast_abs: default_ballast_abs(),
            freeze_heads: Vec::new(),
            freeze_kv_groups: Vec::new(),
            freeze_slices: Vec::new(),
            extra_freeze_edits: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TensorRole {
    AttnFull,
    AttnSliding,
    ShortConv,
    FfnDown,
    FfnGate,
    FfnUp,
    FfnOther,
    Other,
}

impl TensorRole {
    fn matches(self, f: SlerpComponentFilter) -> bool {
        match f {
            SlerpComponentFilter::All => true,
            SlerpComponentFilter::Attn => {
                matches!(self, Self::AttnFull | Self::AttnSliding | Self::ShortConv)
            }
            SlerpComponentFilter::AttnFull => matches!(self, Self::AttnFull),
            SlerpComponentFilter::AttnSliding => matches!(self, Self::AttnSliding),
            SlerpComponentFilter::ShortConv => matches!(self, Self::ShortConv),
            SlerpComponentFilter::Ffn => matches!(
                self,
                Self::FfnDown | Self::FfnGate | Self::FfnUp | Self::FfnOther
            ),
            SlerpComponentFilter::FfnDown => matches!(self, Self::FfnDown),
            SlerpComponentFilter::FfnGateUp => matches!(self, Self::FfnGate | Self::FfnUp),
            SlerpComponentFilter::FfnGate => matches!(self, Self::FfnGate),
            SlerpComponentFilter::FfnUp => matches!(self, Self::FfnUp),
            SlerpComponentFilter::Other => matches!(self, Self::Other),
        }
    }
}

#[derive(Clone, Copy)]
struct ResolvedRule {
    mode: SlerpMode,
    t: f64,
    ignore_other: bool,
    allow_obtuse: bool,
}

type SlerpOut = Option<(TensorKey, Vec<OperandRef>, LiveTensor)>;

/// Perform tiered SLERP / LERP / delta-scaling / layer-grafting directly in RAM over
/// `primary_ov` and optional `donor_ov`, pinning sandwich post-norm ballast rows and
/// `freeze_slices`/`freeze_heads`/`freeze_kv_groups` bit-for-bit to canonical Base.
pub fn slerp_external_overlays(
    container: &Path,
    plan: &ComponentOpPlan,
    primary_ov: &ExternalWeightOverlay,
    donor_ov: Option<&ExternalWeightOverlay>,
    spec: &SlerpSpec,
) -> Result<ExternalWeightOverlay, VindexError> {
    let start = std::time::Instant::now();
    validate_spec(plan, spec)?;

    let catalog = build_catalog(container, plan)?;
    let seg_mmaps = map_segments(&catalog.locations)?;
    let role_map = build_tensor_roles(plan);

    // Build sandwich post-norm ballast row map (identical to overlay_stats / merge_v28_slerp.py).
    let mut ballast_by_key: BTreeMap<TensorKey, Vec<usize>> = BTreeMap::new();
    let want_ballast = spec.ballast_rel.is_some() || spec.ballast_abs > 0.0;
    if want_ballast {
        let abs_t = spec.ballast_abs as f32;
        let rel_f = spec.ballast_rel.unwrap_or(0.0) as f32;
        for lp in &plan.layers {
            if let Some(post_attn) = &lp.post_attention_norm {
                let (abs_r, rel_r) =
                    find_ballast_rows_with(post_attn, &catalog, &seg_mmaps, abs_t, rel_f);
                let rows = if spec.ballast_rel.is_some() {
                    rel_r
                } else {
                    abs_r
                };
                if !rows.is_empty() {
                    let tk = match &lp.attention {
                        LayerAttention::Softmax(a) => {
                            Some((a.o.object.clone(), a.o.tensor.clone()))
                        }
                        LayerAttention::ShortConv(sc) => {
                            Some((sc.out_proj.object.clone(), sc.out_proj.tensor.clone()))
                        }
                        _ => None,
                    };
                    if let Some(k) = tk {
                        ballast_by_key.insert(k, rows);
                    }
                }
            }
            if let Some(post_ffn) = &lp.post_ffn_norm {
                let down = match &lp.ffn {
                    Some(LayerFfn::Dense(f)) => Some(&f.down),
                    Some(LayerFfn::Hybrid(h)) => Some(&h.dense.down),
                    _ => None,
                };
                if let Some(d) = down {
                    let (abs_r, rel_r) =
                        find_ballast_rows_with(post_ffn, &catalog, &seg_mmaps, abs_t, rel_f);
                    let rows = if spec.ballast_rel.is_some() {
                        rel_r
                    } else {
                        abs_r
                    };
                    if !rows.is_empty() {
                        ballast_by_key.insert((d.object.clone(), d.tensor.clone()), rows);
                    }
                }
            }
        }
    }

    // Resolve all frozen head / KV-group / extra slices into per-tensor `SliceAxis` edits.
    let mut freeze_by_key: BTreeMap<TensorKey, Vec<SliceAxis>> = BTreeMap::new();
    let (all_heads, all_kvs) = collect_freeze_heads_and_kvs(plan, spec)?;
    for (l, h) in all_heads {
        push_head_freeze_slices(plan, l, h, &mut freeze_by_key)?;
    }
    for (l, kv) in all_kvs {
        push_kv_freeze_slices(plan, l, kv, &mut freeze_by_key)?;
    }
    for ed in &spec.extra_freeze_edits {
        freeze_by_key
            .entry((ed.object.clone(), ed.tensor.clone()))
            .or_default()
            .push(ed.slice.clone());
    }

    let map_a: BTreeMap<TensorKey, (&LiveTensor, &[OperandRef])> = primary_ov
        .original_tensors()
        .iter()
        .filter_map(|t| {
            let k = (t.object.clone(), t.tensor.clone());
            primary_ov
                .operand_refs
                .get(&k)
                .map(|r| (k, (t, r.as_slice())))
        })
        .collect();
    let map_b: BTreeMap<TensorKey, (&LiveTensor, &[OperandRef])> = donor_ov
        .map(|ov| {
            ov.original_tensors()
                .iter()
                .filter_map(|t| {
                    let k = (t.object.clone(), t.tensor.clone());
                    ov.operand_refs.get(&k).map(|r| (k, (t, r.as_slice())))
                })
                .collect()
        })
        .unwrap_or_default();

    let keys: Vec<TensorKey> = map_a
        .keys()
        .chain(map_b.keys())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let built: Vec<Result<SlerpOut, VindexError>> = keys
        .into_par_iter()
        .map(|key| {
            let loc = catalog.locations.get(&key).ok_or_else(|| {
                VindexError::Parse(format!("slerp missing base tensor `{}/{}`", key.0, key.1))
            })?;
            let ta = map_a.get(&key).copied();
            let tb = map_b.get(&key).copied();
            let (shape, refs) = match (ta, tb) {
                (Some((t, r)), _) | (None, Some((t, r))) => (t.shape.clone(), r.to_vec()),
                (None, None) => return Ok(None),
            };
            let (layer_opt, role) = role_map
                .get(&key)
                .copied()
                .unwrap_or((None, TensorRole::Other));
            let rule = resolve_rule(spec, layer_opt, role);

            if matches!(rule.mode, SlerpMode::Base) {
                return Ok(None);
            }

            let base_f32 = load_base_f32(loc, &seg_mmaps, &key.1)?;
            let base_bf16: Vec<u8> = if loc.dtype == "BF16" {
                let s = loc.payload_offset as usize;
                let e = s.checked_add(loc.len as usize).ok_or_else(|| {
                    VindexError::Parse(format!("offset overflow for `{}`", key.1))
                })?;
                seg_mmaps
                    .get(&loc.segment_path)
                    .and_then(|mm| mm.get(s..e))
                    .ok_or_else(|| VindexError::Parse(format!("base slice OOB for `{}`", key.1)))?
                    .to_vec()
            } else {
                encode_bf16_rne(&base_f32)
            };

            let mut out_bytes: Vec<u8> = compute_merged_bf16(
                &key.1,
                &base_f32,
                &base_bf16,
                ta.map(|(t, _)| t.bytes.as_ref()),
                tb.map(|(t, _)| t.bytes.as_ref()),
                rule,
            )?;

            // Pin any frozen attention head / KV-group / custom slices back to canonical Base.
            if let Some(slices) = freeze_by_key.get(&key) {
                pin_slices_to_base(&key.1, &shape, &mut out_bytes, &base_bf16, slices)?;
            }

            // Pin sandwich post-norm ballast rows back to canonical Base.
            if let Some(brows) = ballast_by_key.get(&key) {
                if shape.len() == 2 {
                    let (rows, cols) = (shape[0], shape[1]);
                    let row_bytes = cols * 2;
                    for &r in brows {
                        if r < rows {
                            let off = r * row_bytes;
                            out_bytes[off..off + row_bytes]
                                .copy_from_slice(&base_bf16[off..off + row_bytes]);
                        }
                    }
                }
            }

            if out_bytes == base_bf16 {
                return Ok(None);
            }
            let sha256 = hex_digest(&out_bytes);
            let live = LiveTensor {
                object: key.0.clone(),
                tensor: key.1.clone(),
                shape,
                sha256,
                bytes: Arc::from(out_bytes),
            };
            Ok(Some((key, refs, live)))
        })
        .collect();

    let mut tensors = Vec::new();
    let mut operand_refs = BTreeMap::new();
    let mut overrides = OperandOverrides::new();
    let mut unchanged_skipped = 0usize;
    for res in built {
        match res? {
            None => unchanged_skipped += 1,
            Some((key, refs, live)) => {
                for operand in &refs {
                    overrides.replace_bf16_overlay(operand, Arc::clone(&live.bytes))?;
                }
                operand_refs.insert(key, refs);
                tensors.push(live);
            }
        }
    }

    let total_scanned = primary_ov
        .total_scanned
        .max(donor_ov.map_or(0, |d| d.total_scanned));
    let integrity = compute_overlay_integrity_stats(plan, &catalog, &seg_mmaps, &tensors);
    let original_tensors = tensors.clone();
    let label = match donor_ov {
        Some(d) => format!("slerp({} <-> {})", primary_ov.source, d.source),
        None => format!("slerp({})", primary_ov.source),
    };

    Ok(ExternalWeightOverlay {
        kind: "slerp",
        source: label,
        total_scanned,
        unchanged_skipped,
        lora_scale: None,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        integrity,
        view: LiveWeightView::from_parts(tensors, overrides),
        original_tensors,
        operand_refs,
    })
}

fn validate_spec(plan: &ComponentOpPlan, spec: &SlerpSpec) -> Result<(), VindexError> {
    let check_t = |mode: SlerpMode, t: f64, ctx: &str| -> Result<(), VindexError> {
        if !t.is_finite() {
            return Err(VindexError::Parse(format!(
                "slerp_overlays {ctx}: t must be finite, got {t}"
            )));
        }
        if matches!(
            mode,
            SlerpMode::SlerpUnit | SlerpMode::SlerpRaw | SlerpMode::Lerp
        ) && !(0.0..=1.0).contains(&t)
        {
            return Err(VindexError::Parse(format!(
                "slerp_overlays {ctx}: interpolation weight t must be in [0, 1], got {t}"
            )));
        }
        Ok(())
    };
    check_t(spec.default_mode, spec.default_t, "default")?;
    if !spec.ballast_abs.is_finite() || spec.ballast_abs < 0.0 {
        return Err(VindexError::Parse(format!(
            "slerp_overlays: ballast_abs must be finite and >= 0, got {}",
            spec.ballast_abs
        )));
    }
    if let Some(rel) = spec.ballast_rel {
        if !rel.is_finite() || rel < 0.0 {
            return Err(VindexError::Parse(format!(
                "slerp_overlays: ballast_rel must be finite and >= 0, got {rel}"
            )));
        }
    }
    let n_layers = plan.layers.len();
    for (i, r) in spec.rules.iter().enumerate() {
        check_t(r.mode, r.t, &format!("rules[{i}]"))?;
        if let Some(ref ls) = r.layers {
            for &l in ls {
                if l >= n_layers {
                    return Err(VindexError::Parse(format!(
                        "slerp_overlays rules[{i}]: layer {l} outside 0..{n_layers}"
                    )));
                }
            }
        }
        if let (Some(lo), Some(hi)) = (r.layer_min, r.layer_max) {
            if lo > hi {
                return Err(VindexError::Parse(format!(
                    "slerp_overlays rules[{i}]: layer_min {lo} > layer_max {hi}"
                )));
            }
        }
    }
    Ok(())
}

fn collect_freeze_heads_and_kvs(
    plan: &ComponentOpPlan,
    spec: &SlerpSpec,
) -> Result<(Vec<(usize, usize)>, Vec<(usize, usize)>), VindexError> {
    let mut heads = spec.freeze_heads.clone();
    let mut kvs = spec.freeze_kv_groups.clone();
    for raw in &spec.freeze_slices {
        let s = raw.trim();
        let Some((lpart, rest)) = s.split_once('.') else {
            return Err(VindexError::Parse(format!(
                "slerp_overlays freeze_slices `{raw}` must have form `L<layer>.H<head>` or `L<layer>.KV<group>`"
            )));
        };
        let layer: usize = lpart
            .strip_prefix('L')
            .or_else(|| lpart.strip_prefix('l'))
            .ok_or_else(|| VindexError::Parse(format!("invalid layer prefix in `{raw}`")))?
            .parse()
            .map_err(|_| VindexError::Parse(format!("invalid layer index in `{raw}`")))?;
        let ru = rest.to_ascii_uppercase();
        if let Some(kv_str) = ru.strip_prefix("KV") {
            let kv: usize = kv_str
                .parse()
                .map_err(|_| VindexError::Parse(format!("invalid KV index in `{raw}`")))?;
            kvs.push((layer, kv));
        } else if let Some(h_str) = ru.strip_prefix('H') {
            let h: usize = h_str
                .parse()
                .map_err(|_| VindexError::Parse(format!("invalid head index in `{raw}`")))?;
            heads.push((layer, h));
        } else {
            return Err(VindexError::Parse(format!(
                "slerp_overlays freeze_slices `{raw}` must end in `.H<n>` or `.KV<n>`"
            )));
        }
    }
    let n_layers = plan.layers.len();
    for &(l, h) in &heads {
        if l >= n_layers {
            return Err(VindexError::Parse(format!(
                "slerp_overlays freeze L{l:02}.H{h:02}: layer out of range 0..{n_layers}"
            )));
        }
        let attn = plan.layers[l].attention.softmax().ok_or_else(|| {
            VindexError::Parse(format!(
                "slerp_overlays freeze L{l:02}.H{h:02}: layer {l} is not softmax attention"
            ))
        })?;
        if h >= attn.num_q_heads {
            return Err(VindexError::Parse(format!(
                "slerp_overlays freeze L{l:02}.H{h:02}: head out of range 0..{}",
                attn.num_q_heads
            )));
        }
    }
    for &(l, kv) in &kvs {
        if l >= n_layers {
            return Err(VindexError::Parse(format!(
                "slerp_overlays freeze L{l:02}.KV{kv}: layer out of range 0..{n_layers}"
            )));
        }
        let attn = plan.layers[l].attention.softmax().ok_or_else(|| {
            VindexError::Parse(format!(
                "slerp_overlays freeze L{l:02}.KV{kv}: layer {l} is not softmax attention"
            ))
        })?;
        if kv >= attn.num_kv_heads {
            return Err(VindexError::Parse(format!(
                "slerp_overlays freeze L{l:02}.KV{kv}: KV group out of range 0..{}",
                attn.num_kv_heads
            )));
        }
    }
    Ok((heads, kvs))
}

fn push_head_freeze_slices(
    plan: &ComponentOpPlan,
    layer: usize,
    head: usize,
    out: &mut BTreeMap<TensorKey, Vec<SliceAxis>>,
) -> Result<(), VindexError> {
    let attn = plan.layers[layer]
        .attention
        .softmax()
        .ok_or_else(|| VindexError::Parse(format!("layer {layer} is not softmax attention")))?;
    let hd = attn.head_dim;
    let range: Vec<usize> = (head * hd..(head + 1) * hd).collect();
    out.entry((attn.q.object.clone(), attn.q.tensor.clone()))
        .or_default()
        .push(SliceAxis::Rows(range.clone()));
    out.entry((attn.o.object.clone(), attn.o.tensor.clone()))
        .or_default()
        .push(SliceAxis::Columns(range.clone()));
    if let Some(ref gate) = attn.output_gate {
        let gp = &gate.projection;
        let rows = if gp.shape.first().copied() == Some(attn.num_q_heads) {
            vec![head]
        } else {
            range
        };
        out.entry((gp.object.clone(), gp.tensor.clone()))
            .or_default()
            .push(SliceAxis::Rows(rows));
    }
    Ok(())
}

fn push_kv_freeze_slices(
    plan: &ComponentOpPlan,
    layer: usize,
    kv: usize,
    out: &mut BTreeMap<TensorKey, Vec<SliceAxis>>,
) -> Result<(), VindexError> {
    let attn = plan.layers[layer]
        .attention
        .softmax()
        .ok_or_else(|| VindexError::Parse(format!("layer {layer} is not softmax attention")))?;
    let hd = attn.head_dim;
    let range: Vec<usize> = (kv * hd..(kv + 1) * hd).collect();
    out.entry((attn.k.object.clone(), attn.k.tensor.clone()))
        .or_default()
        .push(SliceAxis::Rows(range.clone()));
    if !attn.v_from_k {
        out.entry((attn.v.object.clone(), attn.v.tensor.clone()))
            .or_default()
            .push(SliceAxis::Rows(range));
    }
    Ok(())
}

fn build_tensor_roles(plan: &ComponentOpPlan) -> BTreeMap<TensorKey, (Option<usize>, TensorRole)> {
    let mut map = BTreeMap::new();
    for (l, lp) in plan.layers.iter().enumerate() {
        let mut insert = |op: &OperandRef, role: TensorRole| {
            map.insert((op.object.clone(), op.tensor.clone()), (Some(l), role));
        };
        match &lp.attention {
            LayerAttention::Softmax(a) => {
                let role = if a.window.is_some() {
                    TensorRole::AttnSliding
                } else {
                    TensorRole::AttnFull
                };
                for op in [&a.q, &a.k, &a.v, &a.o] {
                    insert(op, role);
                }
                if let Some(ref g) = a.output_gate {
                    insert(&g.projection, role);
                }
                if let Some(ref qk) = a.qk_norm {
                    insert(&qk.q, TensorRole::Other);
                    insert(&qk.k, TensorRole::Other);
                }
                for op in [&a.q_bias, &a.k_bias, &a.v_bias, &a.o_bias]
                    .into_iter()
                    .flatten()
                {
                    insert(op, role);
                }
            }
            LayerAttention::ShortConv(sc) => {
                for op in [&sc.in_proj, &sc.conv_weight, &sc.out_proj] {
                    insert(op, TensorRole::ShortConv);
                }
                for op in [&sc.in_proj_bias, &sc.conv_bias, &sc.out_proj_bias]
                    .into_iter()
                    .flatten()
                {
                    insert(op, TensorRole::ShortConv);
                }
            }
            _ => {}
        }
        if let Some(ref ffn) = lp.ffn {
            let mut reg_dense = |d: &crate::format::vindex3::opplan::FfnOp| {
                insert(&d.down, TensorRole::FfnDown);
                insert(&d.up, TensorRole::FfnUp);
                if let Some(ref g) = d.gate {
                    insert(g, TensorRole::FfnGate);
                }
            };
            match ffn {
                LayerFfn::Dense(d) => reg_dense(d),
                LayerFfn::Hybrid(h) => reg_dense(&h.dense),
                LayerFfn::Routed(_) => {}
            }
        }
    }
    for planned in plan.planned_operands() {
        let k = (planned.operand.object, planned.operand.tensor);
        let fallback_role = match planned.operation {
            crate::format::vindex3::opplan::planned::Operation::Project(
                crate::format::vindex3::opplan::exec::backend::MatrixClass::FfnProjection,
            )
            | crate::format::vindex3::opplan::planned::Operation::ExpertBankSlice
            | crate::format::vindex3::opplan::planned::Operation::ExpertProject { .. } => {
                TensorRole::FfnOther
            }
            _ => TensorRole::Other,
        };
        map.entry(k).or_insert((planned.layer, fallback_role));
    }
    map
}

fn resolve_rule(spec: &SlerpSpec, layer: Option<usize>, role: TensorRole) -> ResolvedRule {
    let mut resolved = ResolvedRule {
        mode: spec.default_mode,
        t: spec.default_t,
        ignore_other: false,
        allow_obtuse: false,
    };
    for r in &spec.rules {
        let layer_ok = match layer {
            Some(l) => {
                let list_ok = r.layers.as_ref().is_none_or(|ls| ls.contains(&l));
                let min_ok = r.layer_min.is_none_or(|lo| l >= lo);
                let max_ok = r.layer_max.is_none_or(|hi| l <= hi);
                list_ok && min_ok && max_ok
            }
            None => r.layers.is_none() && r.layer_min.is_none() && r.layer_max.is_none(),
        };
        if !layer_ok {
            continue;
        }
        let comp_ok = r.components.is_empty() || r.components.iter().any(|&c| role.matches(c));
        if comp_ok {
            resolved = ResolvedRule {
                mode: r.mode,
                t: r.t,
                ignore_other: r.ignore_other,
                allow_obtuse: r.allow_obtuse,
            };
        }
    }
    resolved
}

fn compute_merged_bf16(
    tensor_name: &str,
    base_f32: &[f32],
    base_bf16: &[u8],
    bytes_a: Option<&[u8]>,
    bytes_b: Option<&[u8]>,
    rule: ResolvedRule,
) -> Result<Vec<u8>, VindexError> {
    let n = base_f32.len();
    match rule.mode {
        SlerpMode::Base => return Ok(base_bf16.to_vec()),
        SlerpMode::Primary => return Ok(bytes_a.unwrap_or(base_bf16).to_vec()),
        SlerpMode::Donor => return Ok(bytes_b.unwrap_or(base_bf16).to_vec()),
        SlerpMode::ScalePrimary => {
            if !rule.ignore_other && bytes_b.is_some_and(|b| b != base_bf16) {
                return Err(VindexError::Parse(format!(
                    "slerp_overlays scale_primary on `{tensor_name}` refused non-zero donor delta (set ignore_other=true to override)"
                )));
            }
            if rule.t == 0.0 || bytes_a.is_none() {
                return Ok(base_bf16.to_vec());
            }
            if rule.t == 1.0 {
                return Ok(bytes_a.unwrap().to_vec());
            }
            return Ok(scale_delta_bf16(base_f32, bytes_a.unwrap(), rule.t));
        }
        SlerpMode::ScaleDonor => {
            if !rule.ignore_other && bytes_a.is_some_and(|a| a != base_bf16) {
                return Err(VindexError::Parse(format!(
                    "slerp_overlays scale_donor on `{tensor_name}` refused non-zero primary delta (set ignore_other=true to override)"
                )));
            }
            if rule.t == 0.0 || bytes_b.is_none() {
                return Ok(base_bf16.to_vec());
            }
            if rule.t == 1.0 {
                return Ok(bytes_b.unwrap().to_vec());
            }
            return Ok(scale_delta_bf16(base_f32, bytes_b.unwrap(), rule.t));
        }
        SlerpMode::SlerpUnit | SlerpMode::SlerpRaw | SlerpMode::Lerp => {}
    }

    if rule.t == 0.0 {
        return Ok(bytes_a.unwrap_or(base_bf16).to_vec());
    }
    if rule.t == 1.0 {
        return Ok(bytes_b.unwrap_or(base_bf16).to_vec());
    }

    let mut da = vec![0.0f64; n];
    let mut db = vec![0.0f64; n];
    if let Some(a) = bytes_a {
        for (i, ch) in a.chunks_exact(2).enumerate() {
            da[i] = bf16_to_f64(ch[0], ch[1]) - base_f32[i] as f64;
        }
    }
    if let Some(b) = bytes_b {
        for (i, ch) in b.chunks_exact(2).enumerate() {
            db[i] = bf16_to_f64(ch[0], ch[1]) - base_f32[i] as f64;
        }
    }

    let t = rule.t;
    let (wa, wb) = if matches!(rule.mode, SlerpMode::Lerp) {
        (1.0 - t, t)
    } else {
        let na = l2_norm_f64(&da);
        let nb = l2_norm_f64(&db);
        if na < 1e-8 || nb < 1e-8 {
            (1.0 - t, t)
        } else {
            let dot: f64 = da.iter().zip(&db).map(|(&x, &y)| (x / na) * (y / nb)).sum();
            let cos_om = dot.clamp(-1.0, 1.0);
            let om = cos_om.acos();
            if om < 1e-4 {
                (1.0 - t, t)
            } else if matches!(rule.mode, SlerpMode::SlerpRaw) {
                if !rule.allow_obtuse && cos_om < -0.05 {
                    return Err(VindexError::Parse(format!(
                        "slerp_overlays slerp_raw on `{tensor_name}` refused obtuse vectors (cos={cos_om:.4}, omega={:.2} deg)",
                        om.to_degrees()
                    )));
                }
                let so = om.sin();
                (((1.0 - t) * om).sin() / so, (t * om).sin() / so)
            } else if om > std::f64::consts::PI - 1e-4 {
                (1.0 - t, t)
            } else {
                // `slerp_unit`: unit-sphere SLERP direction scaled by `(1-t)*na + t*nb`.
                let so = om.sin();
                let c_a = ((1.0 - t) * om).sin() / so;
                let c_b = (t * om).sin() / so;
                let dir_norm = (c_a * c_a + c_b * c_b + 2.0 * c_a * c_b * cos_om)
                    .max(0.0)
                    .sqrt();
                let mag = (1.0 - t) * na + t * nb;
                if dir_norm > 0.0 {
                    ((mag / dir_norm) * (c_a / na), (mag / dir_norm) * (c_b / nb))
                } else {
                    (1.0 - t, t)
                }
            }
        }
    };

    let mut out = vec![0u8; n * 2];
    for i in 0..n {
        let val = (base_f32[i] as f64 + wa * da[i] + wb * db[i]) as f32;
        let bits = f32_to_bf16_rne(val).to_le_bytes();
        out[i * 2] = bits[0];
        out[i * 2 + 1] = bits[1];
    }
    Ok(out)
}

fn scale_delta_bf16(base_f32: &[f32], src_bf16: &[u8], scale: f64) -> Vec<u8> {
    let mut out = vec![0u8; base_f32.len() * 2];
    for (i, ch) in src_bf16.chunks_exact(2).enumerate() {
        let b = base_f32[i] as f64;
        let c = bf16_to_f64(ch[0], ch[1]);
        let val = (b + scale * (c - b)) as f32;
        let bits = f32_to_bf16_rne(val).to_le_bytes();
        out[i * 2] = bits[0];
        out[i * 2 + 1] = bits[1];
    }
    out
}

fn pin_slices_to_base(
    tensor_name: &str,
    shape: &[usize],
    out_bytes: &mut [u8],
    base_bf16: &[u8],
    slices: &[SliceAxis],
) -> Result<(), VindexError> {
    for slice in slices {
        match slice {
            SliceAxis::All => out_bytes.copy_from_slice(base_bf16),
            SliceAxis::Rows(rows_idx) => {
                if shape.len() != 2 {
                    return Err(VindexError::Parse(format!(
                        "slerp_overlays row freeze requires 2-D tensor, got `{tensor_name}` {shape:?}"
                    )));
                }
                let (rows, cols) = (shape[0], shape[1]);
                let row_bytes = cols * 2;
                for &r in rows_idx {
                    if r >= rows {
                        return Err(VindexError::Parse(format!(
                            "slerp_overlays row {r} out of range for `{tensor_name}` {shape:?}"
                        )));
                    }
                    let off = r * row_bytes;
                    out_bytes[off..off + row_bytes]
                        .copy_from_slice(&base_bf16[off..off + row_bytes]);
                }
            }
            SliceAxis::Columns(cols_idx) => {
                if shape.len() != 2 {
                    return Err(VindexError::Parse(format!(
                        "slerp_overlays col freeze requires 2-D tensor, got `{tensor_name}` {shape:?}"
                    )));
                }
                let (rows, cols) = (shape[0], shape[1]);
                for &c in cols_idx {
                    if c >= cols {
                        return Err(VindexError::Parse(format!(
                            "slerp_overlays col {c} out of range for `{tensor_name}` {shape:?}"
                        )));
                    }
                    for r in 0..rows {
                        let off = (r * cols + c) * 2;
                        out_bytes[off] = base_bf16[off];
                        out_bytes[off + 1] = base_bf16[off + 1];
                    }
                }
            }
        }
    }
    Ok(())
}

fn l2_norm_f64(v: &[f64]) -> f64 {
    let max_abs = v.iter().fold(0.0f64, |acc, &x| acc.max(x.abs()));
    if max_abs == 0.0 {
        return 0.0;
    }
    let sum_sq: f64 = v
        .iter()
        .map(|&x| {
            let s = x / max_abs;
            s * s
        })
        .sum();
    max_abs * sum_sq.sqrt()
}

fn encode_bf16_rne(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    out
}

#[inline]
pub(super) fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}
