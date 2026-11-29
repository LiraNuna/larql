//! Built-in integrity audit statistics computed on mounted external weight overlays:
//! total Frobenius norm `||ΔW||_F`, per-layer Frobenius norms, and maximum ballast-row drift
//! (rows feeding a near-zero `|post_*_norm.weight| < 1e-3` dimension).

use std::collections::BTreeMap;
use std::path::PathBuf;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::external_overlay_io::{raw_to_f32_vec, PlanTensorCatalog};
use super::live_weights::LiveTensor;
use crate::format::vindex3::opplan::{ComponentOpPlan, LayerAttention, LayerFfn, NormOp};

const BALLAST_NORM_EPS: f32 = 1e-3;

/// Structural integrity statistics computed over an overlay's modified tensors vs Base.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OverlayIntegrityStats {
    /// Total Frobenius norm `sqrt(sum((W_cand - W_base)^2))` across all modified tensors.
    pub delta_frobenius_norm: f64,
    /// Per-layer Frobenius norm across modified tensors belonging to each layer index.
    pub per_layer_norms: BTreeMap<usize, f64>,
    /// Maximum elementwise `|W_cand - W_base|` on any output row whose downstream
    /// `post_attention_norm` / `post_ffn_norm` weight satisfies `|w[r]| < 1e-3`.
    pub max_ballast_drift: f64,
    /// Number of `(tensor, row)` ballast rows audited across modified tensors.
    pub ballast_rows_checked: usize,
}

pub(super) fn compute_overlay_integrity_stats(
    plan: &ComponentOpPlan,
    catalog: &PlanTensorCatalog,
    seg_mmaps: &BTreeMap<PathBuf, memmap2::Mmap>,
    tensors: &[LiveTensor],
) -> OverlayIntegrityStats {
    if tensors.is_empty() {
        return OverlayIntegrityStats::default();
    }

    // 1. Map every `(object, tensor)` to its layer index (when inside a layer).
    let mut tensor_layer: BTreeMap<(String, String), usize> = BTreeMap::new();
    for planned in plan.planned_operands() {
        if let Some(l) = planned.layer {
            tensor_layer.insert((planned.operand.object, planned.operand.tensor), l);
        }
    }
    // 2. Identify post-operator / post-FFN ballast rows (`|norm.weight[r]| < 1e-3`) directly
    //    from the plan's declared sandwich norms and bind them to the matrices writing into them.
    let mut ballast_by_tensor: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    for (l, lp) in plan.layers.iter().enumerate() {
        for norm in [
            &lp.pre_attention_norm,
            &lp.post_attention_norm,
            &lp.pre_ffn_norm,
            &lp.post_ffn_norm,
        ]
        .into_iter()
        .flatten()
        {
            tensor_layer.insert((norm.weight.object.clone(), norm.weight.tensor.clone()), l);
        }
        if let Some(post_attn) = &lp.post_attention_norm {
            let rows = find_ballast_rows(post_attn, catalog, seg_mmaps);
            if !rows.is_empty() {
                match &lp.attention {
                    LayerAttention::Softmax(a) => {
                        ballast_by_tensor.insert((a.o.object.clone(), a.o.tensor.clone()), rows);
                    }
                    LayerAttention::ShortConv(sc) => {
                        ballast_by_tensor.insert(
                            (sc.out_proj.object.clone(), sc.out_proj.tensor.clone()),
                            rows,
                        );
                    }
                    _ => {}
                }
            }
        }
        if let Some(post_ffn) = &lp.post_ffn_norm {
            if let Some(LayerFfn::Dense(ffn)) = &lp.ffn {
                let rows = find_ballast_rows(post_ffn, catalog, seg_mmaps);
                if !rows.is_empty() {
                    ballast_by_tensor
                        .insert((ffn.down.object.clone(), ffn.down.tensor.clone()), rows);
                }
            }
        }
    }

    // 3. Compute exact Frobenius norm and ballast drift in parallel over the modified tensors only.
    let per_tensor: Vec<(Option<usize>, f64, f64, usize)> = tensors
        .par_iter()
        .map(|t| {
            let key = (t.object.clone(), t.tensor.clone());
            let layer = tensor_layer.get(&key).copied();
            let Some(loc) = catalog.locations.get(&key) else {
                return (layer, 0.0, 0.0, 0);
            };
            let Some(seg_mm) = seg_mmaps.get(&loc.segment_path) else {
                return (layer, 0.0, 0.0, 0);
            };
            let s = loc.payload_offset as usize;
            let Some(e) = s.checked_add(loc.len as usize) else {
                return (layer, 0.0, 0.0, 0);
            };
            let Some(base_raw) = seg_mm.get(s..e) else {
                return (layer, 0.0, 0.0, 0);
            };

            let ballast_rows = ballast_by_tensor.get(&key);
            let cols_2d = (t.shape.len() == 2).then_some((t.shape[0], t.shape[1]));

            if loc.dtype == "BF16" && base_raw.len() == t.bytes.len() {
                let mut sum_sq = 0.0f64;
                for (bc, cc) in base_raw.chunks_exact(2).zip(t.bytes.chunks_exact(2)) {
                    if bc == cc {
                        continue;
                    }
                    let b = bf16_to_f64(bc[0], bc[1]);
                    let c = bf16_to_f64(cc[0], cc[1]);
                    let d = c - b;
                    sum_sq += d * d;
                }
                let mut max_drift = 0.0f64;
                let mut checked = 0usize;
                if let (Some(brows), Some((n_rows, n_cols))) = (ballast_rows, cols_2d) {
                    for &r in brows {
                        if r >= n_rows {
                            continue;
                        }
                        checked += 1;
                        let off = r * n_cols * 2;
                        let end = off + n_cols * 2;
                        for (bc, cc) in base_raw[off..end]
                            .chunks_exact(2)
                            .zip(t.bytes[off..end].chunks_exact(2))
                        {
                            if bc == cc {
                                continue;
                            }
                            let diff =
                                (bf16_to_f64(cc[0], cc[1]) - bf16_to_f64(bc[0], bc[1])).abs();
                            if diff > max_drift {
                                max_drift = diff;
                            }
                        }
                    }
                }
                return (layer, sum_sq, max_drift, checked);
            }

            let Ok(base_f32) = raw_to_f32_vec(&loc.dtype, base_raw, &t.tensor) else {
                return (layer, 0.0, 0.0, 0);
            };
            let cand_f32: Vec<f32> = t
                .bytes
                .chunks_exact(2)
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
                .collect();
            if base_f32.len() != cand_f32.len() {
                return (layer, 0.0, 0.0, 0);
            }
            let sum_sq: f64 = base_f32
                .iter()
                .zip(&cand_f32)
                .map(|(&b, &c)| {
                    let d = (c as f64) - (b as f64);
                    d * d
                })
                .sum();
            let mut max_drift = 0.0f64;
            let mut checked = 0usize;
            if let (Some(brows), Some((n_rows, n_cols))) = (ballast_rows, cols_2d) {
                for &r in brows {
                    if r >= n_rows {
                        continue;
                    }
                    checked += 1;
                    let off = r * n_cols;
                    for c in 0..n_cols {
                        let diff = ((cand_f32[off + c] as f64) - (base_f32[off + c] as f64)).abs();
                        if diff > max_drift {
                            max_drift = diff;
                        }
                    }
                }
            }
            (layer, sum_sq, max_drift, checked)
        })
        .collect();

    let mut total_sq = 0.0f64;
    let mut layer_sq: BTreeMap<usize, f64> = BTreeMap::new();
    let mut max_ballast_drift = 0.0f64;
    let mut ballast_rows_checked = 0usize;
    for (layer, sq, drift, checked) in per_tensor {
        total_sq += sq;
        if let Some(l) = layer {
            *layer_sq.entry(l).or_insert(0.0) += sq;
        }
        if drift > max_ballast_drift {
            max_ballast_drift = drift;
        }
        ballast_rows_checked += checked;
    }

    OverlayIntegrityStats {
        delta_frobenius_norm: total_sq.sqrt(),
        per_layer_norms: layer_sq.into_iter().map(|(l, sq)| (l, sq.sqrt())).collect(),
        max_ballast_drift,
        ballast_rows_checked,
    }
}

fn find_ballast_rows(
    norm: &NormOp,
    catalog: &PlanTensorCatalog,
    seg_mmaps: &BTreeMap<PathBuf, memmap2::Mmap>,
) -> Vec<usize> {
    let key = (norm.weight.object.clone(), norm.weight.tensor.clone());
    let Some(loc) = catalog.locations.get(&key) else {
        return Vec::new();
    };
    let Some(seg_mm) = seg_mmaps.get(&loc.segment_path) else {
        return Vec::new();
    };
    let s = loc.payload_offset as usize;
    let Some(e) = s.checked_add(loc.len as usize) else {
        return Vec::new();
    };
    let Some(raw) = seg_mm.get(s..e) else {
        return Vec::new();
    };
    let Ok(weights) = raw_to_f32_vec(&loc.dtype, raw, &norm.weight.tensor) else {
        return Vec::new();
    };
    let offset = norm.weight_offset;
    weights
        .iter()
        .enumerate()
        .filter_map(|(i, &w)| ((w + offset).abs() < BALLAST_NORM_EPS).then_some(i))
        .collect()
}

#[inline]
fn bf16_to_f64(lo: u8, hi: u8) -> f64 {
    f32::from_bits(u32::from(u16::from_le_bytes([lo, hi])) << 16) as f64
}
