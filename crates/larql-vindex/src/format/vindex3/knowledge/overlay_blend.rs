//! In-memory linear blending of multiple sparse external overlays over a bound Base container
//! (`W_blend = W_base + sum_i weight_i * (W_i - W_base)`), operating strictly on the union of
//! modified tensors in parallel with zero disk writes.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rayon::prelude::*;

use super::external_overlay::ExternalWeightOverlay;
use super::external_overlay_io::{build_catalog, hex_digest, raw_to_f32_vec};
use super::live_weights::{LiveTensor, LiveWeightView};
use super::overlay_stats::compute_overlay_integrity_stats;
use crate::error::VindexError;
use crate::format::vindex3::opplan::exec::operands::OperandOverrides;
use crate::format::vindex3::opplan::{ComponentOpPlan, OperandRef};

type TensorKey = (String, String);
type BlendBucket = (Vec<usize>, Vec<OperandRef>, Vec<(Arc<[u8]>, f64)>);
type BlendOutcome = Option<(TensorKey, Vec<OperandRef>, LiveTensor)>;

/// Blend one or more pre-loaded [`ExternalWeightOverlay`] snapshots in RAM using linear delta
/// combination `W_blend = W_base + sum_i weight_i * (W_i - W_base)`.
///
/// For convex weights (`sum_i weight_i == 1.0`), this equals `sum_i weight_i * W_i` on every
/// tensor (including tensors modified by only one component, since unchanged tensors equal
/// `W_base`), while scanning and allocating strictly the sparse union of modified tensors.
pub fn blend_external_overlays(
    container: &Path,
    plan: &ComponentOpPlan,
    components: &[(&ExternalWeightOverlay, f64)],
) -> Result<ExternalWeightOverlay, VindexError> {
    let start = std::time::Instant::now();
    if components.is_empty() {
        return Err(VindexError::Parse(
            "blend_overlays requires at least one source overlay".into(),
        ));
    }
    for (ov, w) in components {
        if !w.is_finite() {
            return Err(VindexError::Parse(format!(
                "blend_overlays weight for `{}` must be finite, got {w}",
                ov.source
            )));
        }
    }

    let catalog = build_catalog(container, plan)?;
    let mut seg_mmaps: BTreeMap<PathBuf, memmap2::Mmap> = BTreeMap::new();
    for loc in catalog.locations.values() {
        if !seg_mmaps.contains_key(&loc.segment_path) {
            let f = File::open(&loc.segment_path)?;
            let mm = unsafe { memmap2::Mmap::map(&f)? };
            seg_mmaps.insert(loc.segment_path.clone(), mm);
        }
    }

    // Collect the sparse union of modified tensors across all non-zero-weight components.
    // Key -> (shape, operand_refs, Vec<(component_bytes, weight)>)
    let mut union: BTreeMap<TensorKey, BlendBucket> = BTreeMap::new();
    let mut total_scanned = 0usize;
    for &(ov, weight) in components {
        total_scanned = total_scanned.max(ov.total_scanned);
        if weight == 0.0 {
            continue;
        }
        for t in ov.original_tensors() {
            let key = (t.object.clone(), t.tensor.clone());
            let Some(refs) = ov.operand_refs.get(&key) else {
                continue;
            };
            let entry = union
                .entry(key)
                .or_insert_with(|| (t.shape.clone(), refs.clone(), Vec::new()));
            entry.2.push((Arc::clone(&t.bytes), weight));
        }
    }

    let work: Vec<_> = union.into_iter().collect();
    let results: Vec<Result<BlendOutcome, VindexError>> = work
        .into_par_iter()
        .map(|(key, (shape, op_refs, terms))| {
            let loc = catalog.locations.get(&key).ok_or_else(|| {
                VindexError::Parse(format!(
                    "blend tensor `{}/{}` has no canonical base bytes",
                    key.0, key.1
                ))
            })?;
            let seg_mm = seg_mmaps.get(&loc.segment_path).ok_or_else(|| {
                VindexError::Parse(format!(
                    "segment `{}` not mapped for `{}`",
                    loc.segment_path.display(),
                    key.1
                ))
            })?;
            let s = loc.payload_offset as usize;
            let e = s
                .checked_add(loc.len as usize)
                .ok_or_else(|| VindexError::Parse(format!("offset overflow for `{}`", key.1)))?;
            let base_raw = seg_mm.get(s..e).ok_or_else(|| {
                VindexError::Parse(format!("base slice out of bounds for `{}`", key.1))
            })?;

            // Fast path: single term with exact weight 1.0 copies the component slice directly!
            let bf16_bytes: Vec<u8> = if terms.len() == 1 && terms[0].1 == 1.0 {
                terms[0].0.to_vec()
            } else if loc.dtype == "BF16" {
                let n_elems = base_raw.len() / 2;
                let mut out = vec![0u8; base_raw.len()];
                for idx in 0..n_elems {
                    let off = idx * 2;
                    let b = bf16_to_f64(base_raw[off], base_raw[off + 1]);
                    let mut acc = b;
                    for (tbytes, w) in &terms {
                        let c = bf16_to_f64(tbytes[off], tbytes[off + 1]);
                        acc += w * (c - b);
                    }
                    let bits = larql_models::quant::half::f32_to_bf16(acc as f32).to_le_bytes();
                    out[off] = bits[0];
                    out[off + 1] = bits[1];
                }
                out
            } else {
                let base_f32 = raw_to_f32_vec(&loc.dtype, base_raw, &key.1)?;
                let mut acc = vec![0.0f64; base_f32.len()];
                for (dst, &b) in acc.iter_mut().zip(&base_f32) {
                    *dst = b as f64;
                }
                for (tbytes, w) in &terms {
                    for (idx, chunk) in tbytes.chunks_exact(2).enumerate() {
                        let c = bf16_to_f64(chunk[0], chunk[1]);
                        let b = base_f32[idx] as f64;
                        acc[idx] += w * (c - b);
                    }
                }
                let f32_out: Vec<f32> = acc.into_iter().map(|v| v as f32).collect();
                larql_models::quant::half::encode_bf16(&f32_out)
            };

            if loc.dtype == "BF16" && base_raw == bf16_bytes.as_slice() {
                return Ok(None);
            }

            let sha256 = hex_digest(&bf16_bytes);
            let arc_bytes: Arc<[u8]> = Arc::from(bf16_bytes);
            let live = LiveTensor {
                object: key.0.clone(),
                tensor: key.1.clone(),
                shape,
                sha256,
                bytes: arc_bytes,
            };
            Ok(Some((key, op_refs, live)))
        })
        .collect();

    let mut tensors = Vec::new();
    let mut operand_refs = BTreeMap::new();
    let mut overrides = OperandOverrides::new();
    let mut unchanged_skipped = 0usize;
    for res in results {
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

    let integrity = compute_overlay_integrity_stats(plan, &catalog, &seg_mmaps, &tensors);
    let label = components
        .iter()
        .map(|(ov, w)| format!("{w:.4}*{}", ov.source))
        .collect::<Vec<_>>()
        .join(" + ");
    let original_tensors = tensors.clone();

    Ok(ExternalWeightOverlay {
        kind: "blend",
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

#[inline]
fn bf16_to_f64(lo: u8, hi: u8) -> f64 {
    f32::from_bits(u32::from(u16::from_le_bytes([lo, hi])) << 16) as f64
}
