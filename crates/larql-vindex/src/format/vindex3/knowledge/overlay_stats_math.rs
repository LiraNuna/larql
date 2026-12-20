//! Pure BF16/F32 norm, ballast-row drift, and per-head/KV slice math helpers for
//! [`super::overlay_stats`].

use std::collections::BTreeMap;
use std::path::PathBuf;

use super::external_overlay_io::{raw_to_f32_vec, PlanTensorCatalog};
use crate::format::vindex3::opplan::NormOp;

pub(super) const BALLAST_NORM_EPS: f32 = 1e-3;
pub(super) const REL_BALLAST_MEDIAN_FRAC: f32 = 0.10;

#[derive(Clone, Copy)]
pub(super) enum AttnSliceRole {
    Q(usize, usize, usize),
    K(usize, usize, usize),
    V(usize, usize, usize),
    O(usize, usize, usize),
    Gate(usize, usize, usize),
}

pub(super) enum SliceSqResult {
    Q(usize, Vec<f64>),
    K(usize, Vec<f64>),
    V(usize, Vec<f64>),
    O(usize, Vec<f64>),
    Gate(usize, Vec<f64>),
}

pub(super) fn accumulate_sq(dst: &mut [f64], src: &[f64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

pub(super) fn check_bf16_ballast_rows(
    base_raw: &[u8],
    cand_raw: &[u8],
    rows: Option<&Vec<usize>>,
    cols_2d: Option<(usize, usize)>,
) -> (f64, usize) {
    let (Some(brows), Some((n_rows, n_cols))) = (rows, cols_2d) else {
        return (0.0, 0);
    };
    let mut max_drift = 0.0f64;
    let mut checked = 0usize;
    let row_bytes = match n_cols.checked_mul(2) {
        Some(v) => v,
        None => return (0.0, 0),
    };
    for &r in brows {
        if r >= n_rows {
            continue;
        }
        let Some(off) = r.checked_mul(row_bytes) else {
            continue;
        };
        let Some(end) = off.checked_add(row_bytes) else {
            continue;
        };
        let (Some(bs), Some(cs)) = (base_raw.get(off..end), cand_raw.get(off..end)) else {
            continue;
        };
        checked += 1;
        for (bc, cc) in bs.chunks_exact(2).zip(cs.chunks_exact(2)) {
            if bc == cc {
                continue;
            }
            let diff = (bf16_to_f64(cc[0], cc[1]) - bf16_to_f64(bc[0], bc[1])).abs();
            if !diff.is_finite() {
                max_drift = f64::INFINITY;
            } else if diff > max_drift {
                max_drift = diff;
            }
        }
    }
    (max_drift, checked)
}

pub(super) fn check_f32_ballast_rows(
    base_f32: &[f32],
    cand_f32: &[f32],
    rows: Option<&Vec<usize>>,
    cols_2d: Option<(usize, usize)>,
) -> (f64, usize) {
    let (Some(brows), Some((n_rows, n_cols))) = (rows, cols_2d) else {
        return (0.0, 0);
    };
    let mut max_drift = 0.0f64;
    let mut checked = 0usize;
    for &r in brows {
        if r >= n_rows {
            continue;
        }
        let Some(off) = r.checked_mul(n_cols) else {
            continue;
        };
        let Some(end) = off.checked_add(n_cols) else {
            continue;
        };
        let (Some(bs), Some(cs)) = (base_f32.get(off..end), cand_f32.get(off..end)) else {
            continue;
        };
        checked += 1;
        for (&b, &c) in bs.iter().zip(cs.iter()) {
            let diff = ((c as f64) - (b as f64)).abs();
            if !diff.is_finite() {
                max_drift = f64::INFINITY;
            } else if diff > max_drift {
                max_drift = diff;
            }
        }
    }
    (max_drift, checked)
}

fn bf16_row_groups_sq(
    base_raw: &[u8],
    cand_raw: &[u8],
    n_groups: usize,
    rows_per_group: usize,
    n_cols: usize,
) -> Option<Vec<f64>> {
    let group_bytes = rows_per_group.checked_mul(n_cols)?.checked_mul(2)?;
    let total_bytes = n_groups.checked_mul(group_bytes)?;
    if base_raw.len() < total_bytes || cand_raw.len() < total_bytes {
        return None;
    }
    let mut out = vec![0.0f64; n_groups];
    for (g, dst) in out.iter_mut().enumerate() {
        let off = g * group_bytes;
        let mut sq = 0.0f64;
        for (bc, cc) in base_raw[off..off + group_bytes]
            .chunks_exact(2)
            .zip(cand_raw[off..off + group_bytes].chunks_exact(2))
        {
            if bc == cc {
                continue;
            }
            let d = bf16_to_f64(cc[0], cc[1]) - bf16_to_f64(bc[0], bc[1]);
            sq += d * d;
        }
        *dst = sq;
    }
    Some(out)
}

fn bf16_col_groups_sq(
    base_raw: &[u8],
    cand_raw: &[u8],
    n_rows: usize,
    n_groups: usize,
    cols_per_group: usize,
) -> Option<Vec<f64>> {
    let n_cols = n_groups.checked_mul(cols_per_group)?;
    let row_bytes = n_cols.checked_mul(2)?;
    let total_bytes = n_rows.checked_mul(row_bytes)?;
    let group_bytes = cols_per_group.checked_mul(2)?;
    if base_raw.len() < total_bytes || cand_raw.len() < total_bytes {
        return None;
    }
    let mut out = vec![0.0f64; n_groups];
    for r in 0..n_rows {
        let row_off = r * row_bytes;
        for (g, dst) in out.iter_mut().enumerate() {
            let off = row_off + g * group_bytes;
            let mut sq = 0.0f64;
            for (bc, cc) in base_raw[off..off + group_bytes]
                .chunks_exact(2)
                .zip(cand_raw[off..off + group_bytes].chunks_exact(2))
            {
                if bc == cc {
                    continue;
                }
                let d = bf16_to_f64(cc[0], cc[1]) - bf16_to_f64(bc[0], bc[1]);
                sq += d * d;
            }
            *dst += sq;
        }
    }
    Some(out)
}

pub(super) fn compute_bf16_attn_slices(
    base_raw: &[u8],
    cand_raw: &[u8],
    role: AttnSliceRole,
    (n_rows, n_cols): (usize, usize),
) -> Option<SliceSqResult> {
    match role {
        AttnSliceRole::Q(l, nq, hd) if n_rows == nq.checked_mul(hd)? => {
            bf16_row_groups_sq(base_raw, cand_raw, nq, hd, n_cols).map(|v| SliceSqResult::Q(l, v))
        }
        AttnSliceRole::K(l, nkv, hd) if n_rows == nkv.checked_mul(hd)? => {
            bf16_row_groups_sq(base_raw, cand_raw, nkv, hd, n_cols).map(|v| SliceSqResult::K(l, v))
        }
        AttnSliceRole::V(l, nkv, hd) if n_rows == nkv.checked_mul(hd)? => {
            bf16_row_groups_sq(base_raw, cand_raw, nkv, hd, n_cols).map(|v| SliceSqResult::V(l, v))
        }
        AttnSliceRole::O(l, nq, hd) if n_cols == nq.checked_mul(hd)? => {
            bf16_col_groups_sq(base_raw, cand_raw, n_rows, nq, hd).map(|v| SliceSqResult::O(l, v))
        }
        AttnSliceRole::Gate(l, nq, hd) => {
            let rph = if n_rows == nq {
                1
            } else if n_rows == nq.checked_mul(hd)? {
                hd
            } else {
                return None;
            };
            bf16_row_groups_sq(base_raw, cand_raw, nq, rph, n_cols)
                .map(|v| SliceSqResult::Gate(l, v))
        }
        _ => None,
    }
}

pub(super) fn compute_f32_attn_slices(
    base_f32: &[f32],
    cand_f32: &[f32],
    role: AttnSliceRole,
    (n_rows, n_cols): (usize, usize),
) -> Option<SliceSqResult> {
    let row_groups = |n_groups: usize, rows_per_group: usize| -> Option<Vec<f64>> {
        let gsize = rows_per_group.checked_mul(n_cols)?;
        let total = n_groups.checked_mul(gsize)?;
        if base_f32.len() < total || cand_f32.len() < total {
            return None;
        }
        Some(
            (0..n_groups)
                .map(|g| {
                    let off = g * gsize;
                    base_f32[off..off + gsize]
                        .iter()
                        .zip(&cand_f32[off..off + gsize])
                        .map(|(&b, &c)| {
                            let d = (c as f64) - (b as f64);
                            d * d
                        })
                        .sum()
                })
                .collect(),
        )
    };
    match role {
        AttnSliceRole::Q(l, nq, hd) if n_rows == nq.checked_mul(hd)? => {
            row_groups(nq, hd).map(|v| SliceSqResult::Q(l, v))
        }
        AttnSliceRole::K(l, nkv, hd) if n_rows == nkv.checked_mul(hd)? => {
            row_groups(nkv, hd).map(|v| SliceSqResult::K(l, v))
        }
        AttnSliceRole::V(l, nkv, hd) if n_rows == nkv.checked_mul(hd)? => {
            row_groups(nkv, hd).map(|v| SliceSqResult::V(l, v))
        }
        AttnSliceRole::O(l, nq, hd) if n_cols == nq.checked_mul(hd)? => {
            let total = n_rows.checked_mul(n_cols)?;
            if base_f32.len() < total || cand_f32.len() < total {
                return None;
            }
            let mut out = vec![0.0f64; nq];
            for r in 0..n_rows {
                let roff = r * n_cols;
                for (h, dst) in out.iter_mut().enumerate() {
                    let off = roff + h * hd;
                    let sq: f64 = base_f32[off..off + hd]
                        .iter()
                        .zip(&cand_f32[off..off + hd])
                        .map(|(&b, &c)| {
                            let d = (c as f64) - (b as f64);
                            d * d
                        })
                        .sum();
                    *dst += sq;
                }
            }
            Some(SliceSqResult::O(l, out))
        }
        AttnSliceRole::Gate(l, nq, hd) => {
            let rph = if n_rows == nq {
                1
            } else if n_rows == nq.checked_mul(hd)? {
                hd
            } else {
                return None;
            };
            row_groups(nq, rph).map(|v| SliceSqResult::Gate(l, v))
        }
        _ => None,
    }
}

/// Returns `(abs_ballast_rows, rel_ballast_rows)` for a sandwich post-norm vector using default
/// Atlas thresholds (`abs < 1e-3`, `rel < max(1e-3, 0.10 * median(|w|))`).
pub(super) fn find_ballast_rows(
    norm: &NormOp,
    catalog: &PlanTensorCatalog,
    seg_mmaps: &BTreeMap<PathBuf, memmap2::Mmap>,
) -> (Vec<usize>, Vec<usize>) {
    find_ballast_rows_with(
        norm,
        catalog,
        seg_mmaps,
        BALLAST_NORM_EPS,
        REL_BALLAST_MEDIAN_FRAC,
    )
}

/// Parameterized variant of [`find_ballast_rows`] for configurable `(abs_thresh, rel_median_frac)`.
pub(super) fn find_ballast_rows_with(
    norm: &NormOp,
    catalog: &PlanTensorCatalog,
    seg_mmaps: &BTreeMap<PathBuf, memmap2::Mmap>,
    abs_thresh: f32,
    rel_median_frac: f32,
) -> (Vec<usize>, Vec<usize>) {
    let key = (norm.weight.object.clone(), norm.weight.tensor.clone());
    let Some(loc) = catalog.locations.get(&key) else {
        return (Vec::new(), Vec::new());
    };
    let Some(seg_mm) = seg_mmaps.get(&loc.segment_path) else {
        return (Vec::new(), Vec::new());
    };
    let s = loc.payload_offset as usize;
    let Some(e) = s.checked_add(loc.len as usize) else {
        return (Vec::new(), Vec::new());
    };
    let Some(raw) = seg_mm.get(s..e) else {
        return (Vec::new(), Vec::new());
    };
    let Ok(weights) = raw_to_f32_vec(&loc.dtype, raw, &norm.weight.tensor) else {
        return (Vec::new(), Vec::new());
    };
    if weights.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let offset = norm.weight_offset;
    let abs_vals: Vec<f32> = weights.iter().map(|&w| (w + offset).abs()).collect();
    let mut sorted = abs_vals.clone();
    sorted.sort_by(f32::total_cmp);
    // Lower median matching PyTorch's `tensor.median()`.
    let median = sorted[(sorted.len() - 1) / 2];
    let rel_thresh = (rel_median_frac * median).max(abs_thresh);

    let mut abs_rows = Vec::new();
    let mut rel_rows = Vec::new();
    for (i, &a) in abs_vals.iter().enumerate() {
        if a < abs_thresh {
            abs_rows.push(i);
        }
        if a < rel_thresh {
            rel_rows.push(i);
        }
    }
    (abs_rows, rel_rows)
}

#[inline]
pub(super) fn bf16_to_f64(lo: u8, hi: u8) -> f64 {
    f32::from_bits(u32::from(u16::from_le_bytes([lo, hi])) << 16) as f64
}
