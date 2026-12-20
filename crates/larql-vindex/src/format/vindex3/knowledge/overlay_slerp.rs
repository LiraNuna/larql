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
use super::overlay_interference::{load_base_f32, map_segments, TensorKey};
use super::overlay_ops::{SliceAxis, TensorSliceEdit};
pub(super) use super::overlay_slerp_math::f32_to_bf16_rne;
use super::overlay_slerp_math::{
    collect_freeze_heads_and_kvs, compute_merged_bf16, encode_bf16_rne, pin_slices_to_base,
    push_head_freeze_slices, push_kv_freeze_slices, ResolvedRule,
};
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
    let freeze_targets = collect_freeze_heads_and_kvs(plan, spec)?;
    for (l, h) in freeze_targets.heads {
        push_head_freeze_slices(plan, l, h, &mut freeze_by_key)?;
    }
    for (l, kv) in freeze_targets.kvs {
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
    for res in built {
        if let Some((key, refs, live)) = res? {
            for operand in &refs {
                overrides.replace_bf16_overlay(operand, Arc::clone(&live.bytes))?;
            }
            operand_refs.insert(key, refs);
            tensors.push(live);
        }
    }

    let total_scanned = primary_ov
        .total_scanned
        .max(donor_ov.map_or(0, |d| d.total_scanned))
        .max(catalog.locations.len());
    let unchanged_skipped = total_scanned.saturating_sub(tensors.len());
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

fn build_tensor_roles(plan: &ComponentOpPlan) -> BTreeMap<TensorKey, (Option<usize>, TensorRole)> {
    let mut map = BTreeMap::new();
    for (l, lp) in plan.layers.iter().enumerate() {
        let mut insert = |op: &OperandRef, role: TensorRole| {
            map.insert((op.object.clone(), op.tensor.clone()), (Some(l), role));
        };
        for norm in [
            &lp.pre_attention_norm,
            &lp.post_attention_norm,
            &lp.pre_ffn_norm,
            &lp.post_ffn_norm,
        ]
        .into_iter()
        .flatten()
        {
            insert(&norm.weight, TensorRole::Other);
        }
        if let Some(ref ls) = lp.layer_scale {
            insert(ls, TensorRole::Other);
        }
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
