//! Orthogonal delta projection/merging (`project_orthogonal_overlays`) and selective
//! head/slice grafting (`graft_external_overlays`) in RAM.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::external_overlay::ExternalWeightOverlay;
use super::external_overlay_io::{build_catalog, hex_digest, PlanTensorCatalog};
use super::live_weights::{LiveTensor, LiveWeightView};
use super::overlay_interference::{
    bf16_to_f64, build_tensor_meta, delta_f64_vec, load_base_f32, map_segments, HeadLayout,
    TensorKey,
};
use super::overlay_ops::{SliceAxis, TensorSliceEdit};
use super::overlay_stats::compute_overlay_integrity_stats;
use crate::error::VindexError;
use crate::format::vindex3::opplan::exec::operands::OperandOverrides;
use crate::format::vindex3::opplan::{ComponentOpPlan, OperandRef};

/// Granularity for [`project_orthogonal_overlays`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrthogonalGranularity {
    Tensor,
    Head,
    Row,
}

type MergeOut = Option<(TensorKey, Vec<OperandRef>, LiveTensor)>;

/// Project `cand_ov`'s delta orthogonal to `prot_ov`'s delta at `Tensor`, `Head`, or `Row`
/// granularity in RAM, optionally adding `prot_ov`'s delta (`add_protected = true`) for an
/// interference-free orthogonal merge (`W_base + Δ_prot + weight * Δ_cand_⊥`).
#[allow(clippy::too_many_arguments)]
pub fn project_orthogonal_overlays(
    container: &Path,
    plan: &ComponentOpPlan,
    cand_ov: &ExternalWeightOverlay,
    prot_ov: &ExternalWeightOverlay,
    weight: f64,
    granularity: OrthogonalGranularity,
    only_destructive: bool,
    add_protected: bool,
) -> Result<ExternalWeightOverlay, VindexError> {
    let start = std::time::Instant::now();
    if !weight.is_finite() {
        return Err(VindexError::Parse(format!(
            "project_orthogonal weight must be finite, got {weight}"
        )));
    }
    let catalog = build_catalog(container, plan)?;
    let seg_mmaps = map_segments(&catalog.locations)?;
    let (_, head_layouts) = build_tensor_meta(plan);

    let map_c: BTreeMap<TensorKey, (&LiveTensor, &[OperandRef])> = cand_ov
        .tensors()
        .iter()
        .filter_map(|t| {
            let k = (t.object.clone(), t.tensor.clone());
            cand_ov.operand_refs.get(&k).map(|r| (k, (t, r.as_slice())))
        })
        .collect();
    let map_p: BTreeMap<TensorKey, (&LiveTensor, &[OperandRef])> = prot_ov
        .tensors()
        .iter()
        .filter_map(|t| {
            let k = (t.object.clone(), t.tensor.clone());
            prot_ov.operand_refs.get(&k).map(|r| (k, (t, r.as_slice())))
        })
        .collect();
    let mut key_set: BTreeSet<TensorKey> = map_c.keys().cloned().collect();
    if add_protected {
        key_set.extend(map_p.keys().cloned());
    }
    let keys: Vec<TensorKey> = key_set.into_iter().collect();

    let built: Vec<Result<MergeOut, VindexError>> = keys
        .into_par_iter()
        .map(|key| {
            let loc = catalog.locations.get(&key).ok_or_else(|| {
                VindexError::Parse(format!("missing base tensor `{}/{}`", key.0, key.1))
            })?;
            let base = load_base_f32(loc, &seg_mmaps, &key.1)?;
            let tc = map_c.get(&key).copied();
            let tp = map_p.get(&key).copied();
            let (shape, refs) = match (tc, tp) {
                (Some((t, r)), _) | (None, Some((t, r))) => (t.shape.clone(), r.to_vec()),
                (None, None) => return Ok(None),
            };
            let mut dc = delta_f64_vec(&base, tc.map(|(t, _)| t.bytes.as_ref()));
            let dp = delta_f64_vec(&base, tp.map(|(t, _)| t.bytes.as_ref()));

            if tc.is_some() && tp.is_some() {
                match granularity {
                    OrthogonalGranularity::Tensor => {
                        orthogonalize_slice(&mut dc, &dp, only_destructive);
                    }
                    OrthogonalGranularity::Row if shape.len() == 2 => {
                        let cols = shape[1];
                        for (rc, rp) in dc.chunks_exact_mut(cols).zip(dp.chunks_exact(cols)) {
                            orthogonalize_slice(rc, rp, only_destructive);
                        }
                    }
                    OrthogonalGranularity::Head => {
                        if let Some(layout) = head_layouts.get(&key) {
                            if shape.len() == 2 {
                                orthogonalize_by_head(
                                    &mut dc,
                                    &dp,
                                    &shape,
                                    layout,
                                    only_destructive,
                                );
                            } else {
                                orthogonalize_slice(&mut dc, &dp, only_destructive);
                            }
                        } else {
                            orthogonalize_slice(&mut dc, &dp, only_destructive);
                        }
                    }
                    _ => orthogonalize_slice(&mut dc, &dp, only_destructive),
                }
            }

            let mut out_bytes = vec![0u8; base.len() * 2];
            for i in 0..base.len() {
                let mut val = base[i] as f64 + weight * dc[i];
                if add_protected {
                    val += dp[i];
                }
                let bits = larql_models::quant::half::f32_to_bf16(val as f32).to_le_bytes();
                out_bytes[i * 2] = bits[0];
                out_bytes[i * 2 + 1] = bits[1];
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

    assemble_overlay(
        "project_orthogonal",
        format!("orth({} ⊥ {})", cand_ov.source, prot_ov.source),
        cand_ov.total_scanned.max(prot_ov.total_scanned),
        start,
        plan,
        &catalog,
        &seg_mmaps,
        built,
    )
}

/// Graft targeted slices from `donor_ov` (scaled by `scale`) onto `base_ov` directly in RAM,
/// keeping all non-targeted tensors and slices of `base_ov` bit-for-bit untouched.
pub fn graft_external_overlays(
    container: &Path,
    plan: &ComponentOpPlan,
    base_ov: &ExternalWeightOverlay,
    donor_ov: &ExternalWeightOverlay,
    edits: &[TensorSliceEdit],
    scale: f64,
) -> Result<ExternalWeightOverlay, VindexError> {
    let start = std::time::Instant::now();
    if !scale.is_finite() {
        return Err(VindexError::Parse(format!(
            "graft_overlay scale must be finite, got {scale}"
        )));
    }
    let catalog = build_catalog(container, plan)?;
    let seg_mmaps = map_segments(&catalog.locations)?;

    let map_base: BTreeMap<TensorKey, (&LiveTensor, &[OperandRef])> = base_ov
        .tensors()
        .iter()
        .filter_map(|t| {
            let k = (t.object.clone(), t.tensor.clone());
            base_ov.operand_refs.get(&k).map(|r| (k, (t, r.as_slice())))
        })
        .collect();
    let map_donor: BTreeMap<TensorKey, (&LiveTensor, &[OperandRef])> = donor_ov
        .tensors()
        .iter()
        .filter_map(|t| {
            let k = (t.object.clone(), t.tensor.clone());
            donor_ov
                .operand_refs
                .get(&k)
                .map(|r| (k, (t, r.as_slice())))
        })
        .collect();

    let mut edits_by_key: BTreeMap<TensorKey, Vec<&TensorSliceEdit>> = BTreeMap::new();
    for ed in edits {
        edits_by_key
            .entry((ed.object.clone(), ed.tensor.clone()))
            .or_default()
            .push(ed);
    }

    let keys: Vec<TensorKey> = map_base
        .keys()
        .chain(edits_by_key.keys())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let built: Vec<Result<MergeOut, VindexError>> = keys
        .into_par_iter()
        .map(|key| {
            let tb = map_base.get(&key).copied();
            let td = map_donor.get(&key).copied();
            let Some(tensor_edits) = edits_by_key.get(&key) else {
                let Some((t, refs)) = tb else { return Ok(None) };
                return Ok(Some((key, refs.to_vec(), t.clone())));
            };
            let Some((donor_t, donor_refs)) = td else {
                return Ok(tb.map(|(t, refs)| (key, refs.to_vec(), t.clone())));
            };
            let loc = catalog.locations.get(&key).ok_or_else(|| {
                VindexError::Parse(format!("missing base tensor `{}/{}`", key.0, key.1))
            })?;
            let canon_f32 = load_base_f32(loc, &seg_mmaps, &key.1)?;
            let mut out_bytes: Vec<u8> = match tb {
                Some((bt, _)) => bt.bytes.to_vec(),
                None => larql_models::quant::half::encode_bf16(&canon_f32),
            };
            let donor_raw = donor_t.bytes.as_ref();
            let shape = &donor_t.shape;
            let rows = shape.first().copied().unwrap_or(1);
            let cols = shape.get(1).copied().unwrap_or(canon_f32.len());

            let write_idx = |dst: &mut [u8], idx: usize| {
                let off = idx * 2;
                if scale == 1.0 {
                    dst[off] = donor_raw[off];
                    dst[off + 1] = donor_raw[off + 1];
                } else {
                    let b = canon_f32[idx] as f64;
                    let d = bf16_to_f64(donor_raw[off], donor_raw[off + 1]);
                    let v = b + scale * (d - b);
                    let bits = larql_models::quant::half::f32_to_bf16(v as f32).to_le_bytes();
                    dst[off] = bits[0];
                    dst[off + 1] = bits[1];
                }
            };

            for ed in tensor_edits {
                match &ed.slice {
                    SliceAxis::All => {
                        for idx in 0..canon_f32.len() {
                            write_idx(&mut out_bytes, idx);
                        }
                    }
                    SliceAxis::Rows(row_ids) => {
                        for &r in row_ids {
                            if r < rows {
                                for c in 0..cols {
                                    write_idx(&mut out_bytes, r * cols + c);
                                }
                            }
                        }
                    }
                    SliceAxis::Columns(col_ids) => {
                        for r in 0..rows {
                            for &c in col_ids {
                                if c < cols {
                                    write_idx(&mut out_bytes, r * cols + c);
                                }
                            }
                        }
                    }
                }
            }

            let sha256 = hex_digest(&out_bytes);
            let live = LiveTensor {
                object: key.0.clone(),
                tensor: key.1.clone(),
                shape: donor_t.shape.clone(),
                sha256,
                bytes: Arc::from(out_bytes),
            };
            let refs = tb.map(|(_, r)| r).unwrap_or(donor_refs).to_vec();
            Ok(Some((key, refs, live)))
        })
        .collect();

    assemble_overlay(
        "graft",
        format!("graft({} <- {})", base_ov.source, donor_ov.source),
        base_ov.total_scanned.max(donor_ov.total_scanned),
        start,
        plan,
        &catalog,
        &seg_mmaps,
        built,
    )
}

/// Apply dense `f64` additive deltas (`W_new = W_cur + delta`, row-major) onto specific tensors
/// `(object, tensor)` on top of an optional existing [`ExternalWeightOverlay`] (or canonical Base
/// when `base_ov` is `None`), rounding cleanly via `f32_to_bf16`, preserving all other tensors
/// from `base_ov`, and recomputing full [`OverlayIntegrityStats`].
pub fn apply_dense_deltas_to_overlay(
    container: &Path,
    plan: &ComponentOpPlan,
    base_ov: Option<&ExternalWeightOverlay>,
    deltas: &BTreeMap<TensorKey, Vec<f64>>,
    label: String,
) -> Result<ExternalWeightOverlay, VindexError> {
    let start = std::time::Instant::now();
    let catalog = build_catalog(container, plan)?;
    let seg_mmaps = map_segments(&catalog.locations)?;

    // Build `(object, tensor) -> (shape, Vec<OperandRef>)` from the executable plan catalog.
    let mut plan_meta: BTreeMap<TensorKey, (Vec<usize>, Vec<OperandRef>)> = BTreeMap::new();
    for (obj, ten, shape, refs) in catalog.by_name.values() {
        plan_meta
            .entry((obj.clone(), ten.clone()))
            .or_insert_with(|| (shape.clone(), refs.clone()));
    }

    let map_base: BTreeMap<TensorKey, (&LiveTensor, &[OperandRef])> = base_ov
        .map(|ov| {
            ov.tensors()
                .iter()
                .filter_map(|t| {
                    let k = (t.object.clone(), t.tensor.clone());
                    ov.operand_refs.get(&k).map(|r| (k, (t, r.as_slice())))
                })
                .collect()
        })
        .unwrap_or_default();

    let keys: Vec<TensorKey> = map_base
        .keys()
        .chain(deltas.keys())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let built: Vec<Result<MergeOut, VindexError>> = keys
        .into_par_iter()
        .map(|key| {
            let tb = map_base.get(&key).copied();
            let Some(delta) = deltas.get(&key) else {
                let Some((t, refs)) = tb else { return Ok(None) };
                return Ok(Some((key, refs.to_vec(), t.clone())));
            };
            let loc = catalog.locations.get(&key).ok_or_else(|| {
                VindexError::Parse(format!("missing base tensor `{}/{}`", key.0, key.1))
            })?;
            let (shape, refs) = if let Some((t, r)) = tb {
                (t.shape.clone(), r.to_vec())
            } else if let Some((s, r)) = plan_meta.get(&key) {
                (s.clone(), r.clone())
            } else {
                return Err(VindexError::Parse(format!(
                    "tensor `{}/{}` not bound in executable plan",
                    key.0, key.1
                )));
            };
            let cur_f32: Vec<f32> = if let Some((t, _)) = tb {
                t.bytes
                    .chunks_exact(2)
                    .map(|ch| bf16_to_f64(ch[0], ch[1]) as f32)
                    .collect()
            } else {
                load_base_f32(loc, &seg_mmaps, &key.1)?
            };
            if cur_f32.len() != delta.len() {
                return Err(VindexError::Parse(format!(
                    "dense delta length {} != tensor `{}` element count {}",
                    delta.len(),
                    key.1,
                    cur_f32.len()
                )));
            }
            let mut out_bytes = vec![0u8; cur_f32.len() * 2];
            for (i, (&c, &d)) in cur_f32.iter().zip(delta).enumerate() {
                let bits =
                    larql_models::quant::half::f32_to_bf16((c as f64 + d) as f32).to_le_bytes();
                out_bytes[i * 2] = bits[0];
                out_bytes[i * 2 + 1] = bits[1];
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

    let total_scanned = base_ov
        .map(|ov| ov.total_scanned)
        .unwrap_or_else(|| catalog.locations.len());
    assemble_overlay(
        "solve_head_delta",
        label,
        total_scanned,
        start,
        plan,
        &catalog,
        &seg_mmaps,
        built,
    )
}

fn orthogonalize_slice(dc: &mut [f64], dp: &[f64], only_destructive: bool) {
    let (mut dot, mut sq_p) = (0.0f64, 0.0f64);
    for (&c, &p) in dc.iter().zip(dp) {
        dot += c * p;
        sq_p += p * p;
    }
    if sq_p < 1e-18 || (only_destructive && dot >= 0.0) {
        return;
    }
    let coeff = dot / sq_p;
    for (c, &p) in dc.iter_mut().zip(dp) {
        *c -= coeff * p;
    }
}

fn orthogonalize_by_head(
    dc: &mut [f64],
    dp: &[f64],
    shape: &[usize],
    layout: &HeadLayout,
    only_destructive: bool,
) {
    let (rows, cols, hd) = (shape[0], shape[1], layout.head_dim);
    for h in 0..layout.num_heads {
        let start = h * hd;
        if layout.row_sliced {
            let s = start * cols;
            let e = (start + hd) * cols;
            orthogonalize_slice(&mut dc[s..e], &dp[s..e], only_destructive);
        } else {
            let (mut dot, mut sq_p) = (0.0f64, 0.0f64);
            for r in 0..rows {
                let off = r * cols + start;
                for k in 0..hd {
                    dot += dc[off + k] * dp[off + k];
                    sq_p += dp[off + k] * dp[off + k];
                }
            }
            if sq_p < 1e-18 || (only_destructive && dot >= 0.0) {
                continue;
            }
            let coeff = dot / sq_p;
            for r in 0..rows {
                let off = r * cols + start;
                for k in 0..hd {
                    dc[off + k] -= coeff * dp[off + k];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_overlay(
    kind: &'static str,
    source: String,
    total_scanned: usize,
    start: std::time::Instant,
    plan: &ComponentOpPlan,
    catalog: &PlanTensorCatalog,
    seg_mmaps: &BTreeMap<PathBuf, memmap2::Mmap>,
    built: Vec<Result<MergeOut, VindexError>>,
) -> Result<ExternalWeightOverlay, VindexError> {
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
    let integrity = compute_overlay_integrity_stats(plan, catalog, seg_mmaps, &tensors);
    let original_tensors = tensors.clone();
    Ok(ExternalWeightOverlay {
        kind,
        source,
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
