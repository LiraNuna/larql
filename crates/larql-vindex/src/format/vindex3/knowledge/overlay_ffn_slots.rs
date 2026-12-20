//! Zero-disk-I/O in-RAM sparse dense-FFN slot mounting (`mount_ffn_slots_on_overlay`),
//! sparse `.safetensors` slot-bundle loader (`load_ffn_slot_patches_from_safetensors`),
//! and modified-slot detector (`detect_modified_ffn_slots`) for instant neuron composition
//! sweeps and `zero(RAW)` vs `add(neuron)` causal decomposition.
//!
//! 100% model-agnostic: derives FFN tensor identities (`gate`/`up`/`down`), dimensions, and
//! `post_ffn_norm` relative ballast rows strictly from [`ComponentOpPlan`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::external_overlay::ExternalWeightOverlay;
use super::external_overlay_io::{build_catalog, hex_digest, raw_to_f32_vec};
use super::live_weights::{LiveTensor, LiveWeightView};
use super::overlay_interference::{bf16_to_f64, load_base_f32, map_segments, TensorKey};
use super::overlay_slerp::f32_to_bf16_rne;
use super::overlay_stats::compute_overlay_integrity_stats;
use super::overlay_stats_math::find_ballast_rows_with;
use crate::error::VindexError;
use crate::format::vindex3::opplan::exec::operands::OperandOverrides;
use crate::format::vindex3::opplan::{ComponentOpPlan, FfnOp, LayerFfn, OperandRef};

fn default_one() -> f64 {
    1.0
}

/// One sparse dense-FFN neuron slot replacement (or zeroing mask) applied in RAM.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FfnSlotPatch {
    pub slot: usize,
    #[serde(default)]
    pub w1_row: Option<Vec<f32>>,
    #[serde(default)]
    pub w3_row: Option<Vec<f32>>,
    #[serde(default)]
    pub w2_col: Option<Vec<f32>>,
    /// Optional lossless raw BF16 bit patterns (`u16` per element, matching PyTorch
    /// `tensor.view(torch.uint16).tolist()`), preferred over `f32` when available.
    #[serde(default)]
    pub w1_bf16_u16: Option<Vec<u16>>,
    #[serde(default)]
    pub w3_bf16_u16: Option<Vec<u16>>,
    #[serde(default)]
    pub w2_bf16_u16: Option<Vec<u16>>,
    /// Scalar multiplier applied to `w2_col` (default `1.0`).
    #[serde(default = "default_one")]
    pub scale: f64,
    /// Optional scalar multiplier applied to `w1_row` (default `1.0`).
    #[serde(default = "default_one")]
    pub w1_scale: f64,
    /// Optional scalar multiplier applied to `w3_row` (default `1.0`).
    #[serde(default = "default_one")]
    pub w3_scale: f64,
    /// If `true`, zero `w1[slot, :]`, `w3[slot, :]`, and non-ballast rows of `w2[:, slot]`.
    #[serde(default)]
    pub zero: bool,
}

impl FfnSlotPatch {
    /// Construct a pure zero-mask edit for `slot` (used by `zero(RAW)` vs `add(neuron)`).
    pub fn zero_slot(slot: usize) -> Self {
        Self {
            slot,
            w1_row: None,
            w3_row: None,
            w2_col: None,
            w1_bf16_u16: None,
            w3_bf16_u16: None,
            w2_bf16_u16: None,
            scale: 1.0,
            w1_scale: 1.0,
            w3_scale: 1.0,
            zero: true,
        }
    }
}

fn dense_ffn_for_layer(plan: &ComponentOpPlan, layer: usize) -> Result<&FfnOp, VindexError> {
    if layer >= plan.layers.len() {
        return Err(VindexError::Parse(format!(
            "mount_ffn_slots: layer {layer} outside 0..{}",
            plan.layers.len()
        )));
    }
    match plan.layers[layer].ffn.as_ref() {
        Some(LayerFfn::Dense(f)) => Ok(f),
        Some(LayerFfn::Hybrid(h)) => Ok(&h.dense),
        _ => Err(VindexError::Parse(format!(
            "mount_ffn_slots: layer {layer} has no dense FFN"
        ))),
    }
}

/// Detect every dense-FFN neuron slot in `layer` whose `gate`/`up`/`down` weights differ
/// between `cand_ov` and `anchor_ov` (or canonical Base when `anchor_ov` is `None`).
pub fn detect_modified_ffn_slots(
    container: &Path,
    plan: &ComponentOpPlan,
    anchor_ov: Option<&ExternalWeightOverlay>,
    cand_ov: &ExternalWeightOverlay,
    layer: usize,
) -> Result<Vec<usize>, VindexError> {
    let ffn = dense_ffn_for_layer(plan, layer)?;
    let catalog = build_catalog(container, plan)?;
    let seg_mmaps = map_segments(&catalog.locations)?;

    let down_key = (ffn.down.object.clone(), ffn.down.tensor.clone());
    let up_key = (ffn.up.object.clone(), ffn.up.tensor.clone());
    let gate_key = ffn
        .gate
        .as_ref()
        .map(|g| (g.object.clone(), g.tensor.clone()));

    let anchor_map: BTreeMap<TensorKey, &LiveTensor> = anchor_ov
        .map(|ov| {
            ov.tensors()
                .iter()
                .map(|t| ((t.object.clone(), t.tensor.clone()), t))
                .collect()
        })
        .unwrap_or_default();
    let cand_map: BTreeMap<TensorKey, &LiveTensor> = cand_ov
        .tensors()
        .iter()
        .map(|t| ((t.object.clone(), t.tensor.clone()), t))
        .collect();

    let load_bf16 = |key: &TensorKey,
                     ov_map: &BTreeMap<TensorKey, &LiveTensor>|
     -> Result<Vec<u8>, VindexError> {
        if let Some(t) = ov_map.get(key) {
            return Ok(t.bytes.to_vec());
        }
        let loc = catalog.locations.get(key).ok_or_else(|| {
            VindexError::Parse(format!("missing base tensor `{}/{}`", key.0, key.1))
        })?;
        if loc.dtype == "BF16" {
            let s = loc.payload_offset as usize;
            let e = s
                .checked_add(loc.len as usize)
                .ok_or_else(|| VindexError::Parse(format!("offset overflow for `{}`", key.1)))?;
            return seg_mmaps
                .get(&loc.segment_path)
                .and_then(|mm| mm.get(s..e))
                .map(|b| b.to_vec())
                .ok_or_else(|| VindexError::Parse(format!("base slice OOB for `{}`", key.1)));
        }
        let vals = load_base_f32(loc, &seg_mmaps, &key.1)?;
        let mut out = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
        }
        Ok(out)
    };

    let mut modified = BTreeSet::new();
    let hidden = ffn.down.shape.first().copied().unwrap_or(0);
    let inter = ffn.down.shape.get(1).copied().unwrap_or(0);

    // Check row-major [inter, hidden] matrices (gate/w1 and up/w3).
    for row_key in gate_key.iter().chain(std::iter::once(&up_key)) {
        let a = load_bf16(row_key, &anchor_map)?;
        let c = load_bf16(row_key, &cand_map)?;
        if a == c {
            continue;
        }
        let row_bytes = hidden * 2;
        for s in 0..inter {
            let off = s * row_bytes;
            if a.get(off..off + row_bytes) != c.get(off..off + row_bytes) {
                modified.insert(s);
            }
        }
    }

    // Check column-major slots in [hidden, inter] matrix (down/w2).
    {
        let a = load_bf16(&down_key, &anchor_map)?;
        let c = load_bf16(&down_key, &cand_map)?;
        if a != c {
            for r in 0..hidden {
                let row_off = r * inter * 2;
                for s in 0..inter {
                    let off = row_off + s * 2;
                    if a.get(off..off + 2) != c.get(off..off + 2) {
                        modified.insert(s);
                    }
                }
            }
        }
    }

    Ok(modified.into_iter().collect())
}

/// Load sparse FFN slot patches from a lightweight `.safetensors` file containing keys of the
/// form `slot_<id>.w1`, `slot_<id>.w3`, `slot_<id>.w2` (BF16/F16/F32 1-D vectors of length `hidden`).
pub fn load_ffn_slot_patches_from_safetensors(
    path: &Path,
    scale_override: Option<f64>,
) -> Result<Vec<FfnSlotPatch>, VindexError> {
    let bytes = std::fs::read(path)?;
    let st = safetensors::SafeTensors::deserialize(&bytes).map_err(|e| {
        VindexError::Parse(format!(
            "read sparse slot safetensors `{}`: {e}",
            path.display()
        ))
    })?;

    let mut by_slot: BTreeMap<usize, FfnSlotPatch> = BTreeMap::new();
    for (name, view) in st.tensors() {
        let Some((head, tail)) = name.split_once('.') else {
            return Err(VindexError::Parse(format!(
                "sparse slot tensor `{name}` must have form `slot_<id>.(w1|w3|w2)`"
            )));
        };
        let slot: usize = head
            .strip_prefix("slot_")
            .ok_or_else(|| {
                VindexError::Parse(format!(
                    "sparse slot tensor `{name}` must start with `slot_<id>.`"
                ))
            })?
            .parse()
            .map_err(|_| VindexError::Parse(format!("invalid slot index in `{name}`")))?;
        if view.shape().len() != 1 {
            return Err(VindexError::Parse(format!(
                "sparse slot tensor `{name}` must be 1-D, got {:?}",
                view.shape()
            )));
        }
        let dtype_str = format!("{:?}", view.dtype());
        let entry = by_slot.entry(slot).or_insert_with(|| FfnSlotPatch {
            slot,
            w1_row: None,
            w3_row: None,
            w2_col: None,
            w1_bf16_u16: None,
            w3_bf16_u16: None,
            w2_bf16_u16: None,
            scale: scale_override.unwrap_or(1.0),
            w1_scale: 1.0,
            w3_scale: 1.0,
            zero: false,
        });
        let as_bf16_u16 = if dtype_str == "BF16" {
            Some(
                view.data()
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect::<Vec<u16>>(),
            )
        } else {
            None
        };
        let as_f32 = if as_bf16_u16.is_none() {
            Some(raw_to_f32_vec(&dtype_str, view.data(), &name)?)
        } else {
            None
        };
        match tail {
            "w1" | "gate" => {
                entry.w1_bf16_u16 = as_bf16_u16;
                entry.w1_row = as_f32;
            }
            "w3" | "up" => {
                entry.w3_bf16_u16 = as_bf16_u16;
                entry.w3_row = as_f32;
            }
            "w2" | "down" => {
                entry.w2_bf16_u16 = as_bf16_u16;
                entry.w2_col = as_f32;
            }
            other => {
                return Err(VindexError::Parse(format!(
                    "unsupported sparse slot suffix `.{other}` in `{name}` (expected w1/gate, w3/up, w2/down)"
                )));
            }
        }
    }
    if by_slot.is_empty() {
        return Err(VindexError::Parse(format!(
            "sparse slot file `{}` contained zero slot tensors",
            path.display()
        )));
    }
    Ok(by_slot.into_values().collect())
}

/// Mount sparse dense-FFN slot patches on `layer` directly in RAM on top of `anchor_ov`
/// (or canonical Base when `anchor_ov` is `None`). Clones `Arc<[u8]>` pointers for all other
/// tensors in O(1), touches ONLY the target layer's FFN tensors, and pins `post_ffn_norm`
/// relative ballast rows to exact canonical Base when `pin_ballast == true`.
#[allow(clippy::too_many_arguments)]
pub fn mount_ffn_slots_on_overlay(
    container: &Path,
    plan: &ComponentOpPlan,
    anchor_ov: Option<&ExternalWeightOverlay>,
    layer: usize,
    slots: &[FfnSlotPatch],
    pin_ballast: bool,
    ballast_abs: f64,
    ballast_rel: Option<f64>,
) -> Result<ExternalWeightOverlay, VindexError> {
    let start = std::time::Instant::now();
    if slots.is_empty() {
        return Err(VindexError::Parse(
            "mount_ffn_slots requires at least one slot patch".into(),
        ));
    }
    let ffn = dense_ffn_for_layer(plan, layer)?;
    let hidden = ffn.down.shape.first().copied().ok_or_else(|| {
        VindexError::Parse(format!(
            "layer {layer} FFN down has invalid shape {:?}",
            ffn.down.shape
        ))
    })?;
    let inter = ffn.down.shape.get(1).copied().ok_or_else(|| {
        VindexError::Parse(format!(
            "layer {layer} FFN down has invalid shape {:?}",
            ffn.down.shape
        ))
    })?;
    if ffn.up.shape != [inter, hidden] {
        return Err(VindexError::Parse(format!(
            "mount_ffn_slots: layer {layer} FFN up shape {:?} != [{inter}, {hidden}]",
            ffn.up.shape
        )));
    }
    if let Some(ref g) = ffn.gate {
        if g.shape != [inter, hidden] {
            return Err(VindexError::Parse(format!(
                "mount_ffn_slots: layer {layer} FFN gate shape {:?} != [{inter}, {hidden}]",
                g.shape
            )));
        }
    }
    if !ballast_abs.is_finite() || ballast_abs < 0.0 {
        return Err(VindexError::Parse(format!(
            "mount_ffn_slots: ballast_abs must be finite and >= 0, got {ballast_abs}"
        )));
    }
    if let Some(rel) = ballast_rel {
        if !rel.is_finite() || rel < 0.0 {
            return Err(VindexError::Parse(format!(
                "mount_ffn_slots: ballast_rel must be finite and >= 0, got {rel}"
            )));
        }
    }

    let mut seen = BTreeSet::new();
    for p in slots {
        if p.slot >= inter {
            return Err(VindexError::Parse(format!(
                "mount_ffn_slots: slot {} out of range 0..{inter} on layer {layer}",
                p.slot
            )));
        }
        if !seen.insert(p.slot) {
            return Err(VindexError::Parse(format!(
                "mount_ffn_slots: duplicate slot {} in single patch on layer {layer}",
                p.slot
            )));
        }
        if !p.scale.is_finite() || !p.w1_scale.is_finite() || !p.w3_scale.is_finite() {
            return Err(VindexError::Parse(format!(
                "mount_ffn_slots: non-finite scale on slot {}",
                p.slot
            )));
        }
    }

    let catalog = build_catalog(container, plan)?;
    let seg_mmaps = map_segments(&catalog.locations)?;

    let mut plan_meta: BTreeMap<TensorKey, (Vec<usize>, Vec<OperandRef>)> = BTreeMap::new();
    for (obj, ten, shape, refs) in catalog.by_name.values() {
        plan_meta
            .entry((obj.clone(), ten.clone()))
            .or_insert_with(|| (shape.clone(), refs.clone()));
    }

    let mut active: BTreeMap<TensorKey, (LiveTensor, Vec<OperandRef>)> = anchor_ov
        .map(|ov| {
            ov.tensors()
                .iter()
                .filter_map(|t| {
                    let k = (t.object.clone(), t.tensor.clone());
                    ov.operand_refs.get(&k).map(|r| (k, (t.clone(), r.clone())))
                })
                .collect()
        })
        .unwrap_or_default();

    let load_base_bf16 = |key: &TensorKey| -> Result<Vec<u8>, VindexError> {
        let loc = catalog.locations.get(key).ok_or_else(|| {
            VindexError::Parse(format!("missing base tensor `{}/{}`", key.0, key.1))
        })?;
        if loc.dtype == "BF16" {
            let s = loc.payload_offset as usize;
            let e = s
                .checked_add(loc.len as usize)
                .ok_or_else(|| VindexError::Parse(format!("offset overflow for `{}`", key.1)))?;
            return seg_mmaps
                .get(&loc.segment_path)
                .and_then(|mm| mm.get(s..e))
                .map(|b| b.to_vec())
                .ok_or_else(|| VindexError::Parse(format!("base slice OOB for `{}`", key.1)));
        }
        let vals = load_base_f32(loc, &seg_mmaps, &key.1)?;
        let mut out = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
        }
        Ok(out)
    };

    let init_buf = |key: &TensorKey, base_bf16: &[u8]| -> Vec<u8> {
        active
            .get(key)
            .map(|(t, _)| t.bytes.to_vec())
            .unwrap_or_else(|| base_bf16.to_vec())
    };

    // Determine ballast rows for `down` (`w2`) from `post_ffn_norm`.
    let want_ballast = pin_ballast && (ballast_rel.is_some() || ballast_abs > 0.0);
    let ballast_rows: BTreeSet<usize> = if want_ballast {
        if let Some(ref post_ffn) = plan.layers[layer].post_ffn_norm {
            let abs_t = ballast_abs as f32;
            let rel_f = ballast_rel.unwrap_or(0.0) as f32;
            let (abs_r, rel_r) =
                find_ballast_rows_with(post_ffn, &catalog, &seg_mmaps, abs_t, rel_f);
            if ballast_rel.is_some() {
                rel_r.into_iter().collect()
            } else {
                abs_r.into_iter().collect()
            }
        } else {
            BTreeSet::new()
        }
    } else {
        BTreeSet::new()
    };

    // Prepare mutable buffers for gate (w1), up (w3), and down (w2).
    let gate_key = ffn
        .gate
        .as_ref()
        .map(|g| (g.object.clone(), g.tensor.clone()));
    let up_key = (ffn.up.object.clone(), ffn.up.tensor.clone());
    let down_key = (ffn.down.object.clone(), ffn.down.tensor.clone());

    let gate_base = match gate_key.as_ref() {
        Some(k) => Some(load_base_bf16(k)?),
        None => None,
    };
    let up_base = load_base_bf16(&up_key)?;
    let down_base = load_base_bf16(&down_key)?;

    let mut gate_buf = gate_key
        .as_ref()
        .zip(gate_base.as_deref())
        .map(|(k, b)| init_buf(k, b));
    let mut up_buf = init_buf(&up_key, &up_base);
    let mut down_buf = init_buf(&down_key, &down_base);
    let expected_bytes = inter
        .checked_mul(hidden)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| VindexError::Parse("mount_ffn_slots: tensor byte size overflow".into()))?;
    if up_buf.len() != expected_bytes
        || down_buf.len() != expected_bytes
        || down_base.len() != expected_bytes
        || gate_buf.as_ref().is_some_and(|b| b.len() != expected_bytes)
    {
        return Err(VindexError::Parse(format!(
            "mount_ffn_slots: layer {layer} FFN buffer byte length mismatch (expected {expected_bytes})"
        )));
    }

    for p in slots {
        let s = p.slot;
        if p.zero {
            if let Some(ref mut gb) = gate_buf {
                let off = s * hidden * 2;
                gb[off..off + hidden * 2].fill(0);
            }
            let off = s * hidden * 2;
            up_buf[off..off + hidden * 2].fill(0);
            for r in 0..hidden {
                let idx_off = (r * inter + s) * 2;
                if ballast_rows.contains(&r) {
                    down_buf[idx_off] = down_base[idx_off];
                    down_buf[idx_off + 1] = down_base[idx_off + 1];
                } else {
                    down_buf[idx_off] = 0;
                    down_buf[idx_off + 1] = 0;
                }
            }
            continue;
        }

        if let Some(ref mut gb) = gate_buf {
            if let Some(bytes) = resolve_slot_vec_bf16(
                "w1",
                s,
                hidden,
                p.w1_bf16_u16.as_deref(),
                p.w1_row.as_deref(),
                p.w1_scale,
            )? {
                let off = s * hidden * 2;
                gb[off..off + hidden * 2].copy_from_slice(&bytes);
            }
        } else if p.w1_bf16_u16.is_some() || p.w1_row.is_some() {
            return Err(VindexError::Parse(format!(
                "mount_ffn_slots: layer {layer} dense FFN has no gate/w1 matrix"
            )));
        }

        if let Some(bytes) = resolve_slot_vec_bf16(
            "w3",
            s,
            hidden,
            p.w3_bf16_u16.as_deref(),
            p.w3_row.as_deref(),
            p.w3_scale,
        )? {
            let off = s * hidden * 2;
            up_buf[off..off + hidden * 2].copy_from_slice(&bytes);
        }

        if let Some(bytes) = resolve_slot_vec_bf16(
            "w2",
            s,
            hidden,
            p.w2_bf16_u16.as_deref(),
            p.w2_col.as_deref(),
            p.scale,
        )? {
            for r in 0..hidden {
                let idx_off = (r * inter + s) * 2;
                if ballast_rows.contains(&r) {
                    down_buf[idx_off] = down_base[idx_off];
                    down_buf[idx_off + 1] = down_base[idx_off + 1];
                } else {
                    down_buf[idx_off] = bytes[r * 2];
                    down_buf[idx_off + 1] = bytes[r * 2 + 1];
                }
            }
        }
    }

    let mut commit_tensor =
        |key: TensorKey, base: &[u8], buf: Vec<u8>| -> Result<(), VindexError> {
            if buf == base {
                active.remove(&key);
                return Ok(());
            }
            let (shape, refs) = if let Some((prev, r)) = active.get(&key) {
                (prev.shape.clone(), r.clone())
            } else if let Some((s, r)) = plan_meta.get(&key) {
                (s.clone(), r.clone())
            } else {
                return Err(VindexError::Parse(format!(
                    "mount_ffn_slots: tensor `{}/{}` not bound in plan",
                    key.0, key.1
                )));
            };
            let sha256 = hex_digest(&buf);
            let live = LiveTensor {
                object: key.0.clone(),
                tensor: key.1.clone(),
                shape,
                sha256,
                bytes: Arc::from(buf),
            };
            active.insert(key, (live, refs));
            Ok(())
        };

    if let (Some(gk), Some(gb_base), Some(gb)) = (gate_key, gate_base.as_deref(), gate_buf) {
        commit_tensor(gk, gb_base, gb)?;
    }
    commit_tensor(up_key, &up_base, up_buf)?;
    commit_tensor(down_key, &down_base, down_buf)?;

    let mut tensors = Vec::with_capacity(active.len());
    let mut operand_refs = BTreeMap::new();
    let mut overrides = OperandOverrides::new();
    for (key, (live, refs)) in active {
        for op in &refs {
            overrides.replace_bf16_overlay(op, Arc::clone(&live.bytes))?;
        }
        operand_refs.insert(key, refs);
        tensors.push(live);
    }

    let total_scanned = anchor_ov
        .map(|ov| ov.total_scanned)
        .unwrap_or_else(|| catalog.locations.len());
    let unchanged_skipped = total_scanned.saturating_sub(tensors.len());
    let integrity = compute_overlay_integrity_stats(plan, &catalog, &seg_mmaps, &tensors);
    let original_tensors = tensors.clone();
    let slot_ids: Vec<String> = slots.iter().map(|p| p.slot.to_string()).collect();
    let label = format!("ffn_slots(L{layer}:[{}])", slot_ids.join(","));

    Ok(ExternalWeightOverlay {
        kind: "ffn_slots",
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

fn resolve_slot_vec_bf16(
    field: &str,
    slot: usize,
    hidden: usize,
    bf16_u16: Option<&[u16]>,
    f32_vals: Option<&[f32]>,
    scale: f64,
) -> Result<Option<Vec<u8>>, VindexError> {
    if let Some(u16s) = bf16_u16 {
        if u16s.len() != hidden {
            return Err(VindexError::Parse(format!(
                "mount_ffn_slots: slot {slot} `{field}_bf16_u16` len {} != hidden {hidden}",
                u16s.len()
            )));
        }
        let mut out = Vec::with_capacity(hidden * 2);
        for &bits in u16s {
            let le = bits.to_le_bytes();
            let raw = bf16_to_f64(le[0], le[1]);
            if !raw.is_finite() {
                return Err(VindexError::Parse(format!(
                    "mount_ffn_slots: non-finite bf16_u16 value in slot {slot} `{field}`"
                )));
            }
            if (scale - 1.0).abs() == 0.0 {
                out.extend_from_slice(&le);
            } else {
                let v = (raw * scale) as f32;
                if !v.is_finite() {
                    return Err(VindexError::Parse(format!(
                        "mount_ffn_slots: scaled value overflow in slot {slot} `{field}`"
                    )));
                }
                out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
        }
        return Ok(Some(out));
    }
    if let Some(vals) = f32_vals {
        if vals.len() != hidden {
            return Err(VindexError::Parse(format!(
                "mount_ffn_slots: slot {slot} `{field}` len {} != hidden {hidden}",
                vals.len()
            )));
        }
        let mut out = Vec::with_capacity(hidden * 2);
        for &v in vals {
            if !v.is_finite() {
                return Err(VindexError::Parse(format!(
                    "mount_ffn_slots: non-finite value in slot {slot} `{field}`"
                )));
            }
            let scaled = (v as f64 * scale) as f32;
            if !scaled.is_finite() {
                return Err(VindexError::Parse(format!(
                    "mount_ffn_slots: scaled value overflow in slot {slot} `{field}`"
                )));
            }
            out.extend_from_slice(&f32_to_bf16_rne(scaled).to_le_bytes());
        }
        return Ok(Some(out));
    }
    Ok(None)
}
