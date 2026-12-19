//! Built-in integrity audit statistics computed on mounted external weight overlays:
//! total Frobenius norm `||ΔW||_F`, per-layer and per-tensor Frobenius norms, per-head and
//! per-KV-group attention projection delta norms (derived strictly from `ComponentOpPlan`),
//! absolute (`|gamma| < 1e-3`) and relative (`|gamma| < max(1e-3, 0.10 * median(|gamma|))`)
//! sandwich post-norm ballast-row drift.

use std::collections::BTreeMap;
use std::path::PathBuf;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::external_overlay_io::{raw_to_f32_vec, PlanTensorCatalog};
use super::live_weights::LiveTensor;
use crate::format::vindex3::opplan::{ComponentOpPlan, LayerAttention, LayerFfn, NormOp};

const BALLAST_NORM_EPS: f32 = 1e-3;
const REL_BALLAST_MEDIAN_FRAC: f32 = 0.10;

/// Per-head and per-KV-group Frobenius delta norms (`||ΔW||_F`) for one modified softmax
/// attention layer, derived directly from the layer's `AttentionOp` geometry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AttentionLayerDeltaNorms {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub q_proj: Vec<f64>,
    pub o_proj: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gate_proj: Vec<f64>,
    pub head_total: Vec<f64>,
    pub k_proj: Vec<f64>,
    pub v_proj: Vec<f64>,
    pub kv_total: Vec<f64>,
}

/// Structural integrity statistics computed over an overlay's modified tensors vs Base.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OverlayIntegrityStats {
    /// Total Frobenius norm `sqrt(sum((W_cand - W_base)^2))` across all modified tensors.
    pub delta_frobenius_norm: f64,
    /// Per-layer Frobenius norm across modified tensors belonging to each layer index.
    pub per_layer_norms: BTreeMap<usize, f64>,
    /// Per-tensor Frobenius norm (`segment_tensor_name -> ||ΔW||_F`) for modified tensors.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_tensor_norms: BTreeMap<String, f64>,
    /// Per-head and per-KV-group Frobenius norms for every modified softmax attention layer.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_layer_attn_norms: BTreeMap<usize, AttentionLayerDeltaNorms>,
    /// Maximum elementwise `|W_cand - W_base|` on any output row whose downstream
    /// `post_attention_norm` / `post_ffn_norm` weight satisfies `|w[r]| < 1e-3`.
    pub max_ballast_drift: f64,
    /// Number of `(tensor, row)` absolute-ballast rows audited across modified tensors.
    pub ballast_rows_checked: usize,
    /// Maximum elementwise `|W_cand - W_base|` on any output row whose downstream sandwich
    /// post-norm weight satisfies `|w[r]| < max(1e-3, 0.10 * median(|w|))`.
    #[serde(default)]
    pub max_rel_ballast_drift: f64,
    /// Number of `(tensor, row)` relative-ballast rows audited across modified tensors.
    #[serde(default)]
    pub rel_ballast_rows_checked: usize,
    /// Total relative-ballast rows across all sandwich post-norms in the container.
    #[serde(default)]
    pub total_rel_ballast_rows: usize,
}

#[derive(Clone, Copy)]
enum AttnSliceRole {
    Q(usize, usize, usize),
    K(usize, usize, usize),
    V(usize, usize, usize),
    O(usize, usize, usize),
    Gate(usize, usize, usize),
}

enum SliceSqResult {
    Q(usize, Vec<f64>),
    K(usize, Vec<f64>),
    V(usize, Vec<f64>),
    O(usize, Vec<f64>),
    Gate(usize, Vec<f64>),
}

struct TensorAuditOutcome {
    tensor_name: String,
    layer: Option<usize>,
    sum_sq: f64,
    max_abs_drift: f64,
    abs_checked: usize,
    max_rel_drift: f64,
    rel_checked: usize,
    attn_slice: Option<SliceSqResult>,
}

pub(super) fn compute_overlay_integrity_stats(
    plan: &ComponentOpPlan,
    catalog: &PlanTensorCatalog,
    seg_mmaps: &BTreeMap<PathBuf, memmap2::Mmap>,
    tensors: &[LiveTensor],
) -> OverlayIntegrityStats {
    // Always compute total relative-ballast row count across the model plan so even an
    // empty overlay reports the container's baseline ballast geometry.
    let mut tensor_layer: BTreeMap<(String, String), usize> = BTreeMap::new();
    for planned in plan.planned_operands() {
        if let Some(l) = planned.layer {
            tensor_layer.insert((planned.operand.object, planned.operand.tensor), l);
        }
    }

    let mut abs_ballast_by_tensor: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    let mut rel_ballast_by_tensor: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    let mut attn_role_by_tensor: BTreeMap<(String, String), AttnSliceRole> = BTreeMap::new();
    let mut attn_geom: BTreeMap<usize, (usize, usize, usize, bool)> = BTreeMap::new();
    let mut total_rel_ballast_rows = 0usize;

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
        if let Some(s) = &lp.layer_scale {
            tensor_layer.insert((s.object.clone(), s.tensor.clone()), l);
        }
        match &lp.attention {
            LayerAttention::Softmax(attn) => {
                if let Some(qk) = &attn.qk_norm {
                    tensor_layer.insert((qk.q.object.clone(), qk.q.tensor.clone()), l);
                    tensor_layer.insert((qk.k.object.clone(), qk.k.tensor.clone()), l);
                }
                for op in [&attn.q_bias, &attn.k_bias, &attn.v_bias, &attn.o_bias]
                    .into_iter()
                    .flatten()
                {
                    tensor_layer.insert((op.object.clone(), op.tensor.clone()), l);
                }
                if let Some(s) = &attn.sinks {
                    tensor_layer.insert((s.logits.object.clone(), s.logits.tensor.clone()), l);
                }
            }
            LayerAttention::ShortConv(sc) => {
                tensor_layer.insert(
                    (sc.conv_weight.object.clone(), sc.conv_weight.tensor.clone()),
                    l,
                );
                for op in [&sc.in_proj_bias, &sc.conv_bias, &sc.out_proj_bias]
                    .into_iter()
                    .flatten()
                {
                    tensor_layer.insert((op.object.clone(), op.tensor.clone()), l);
                }
            }
            _ => {}
        }
        if let Some(ffn) = &lp.ffn {
            match ffn {
                LayerFfn::Hybrid(h) => {
                    tensor_layer.insert(
                        (
                            h.routed.router.object.clone(),
                            h.routed.router.tensor.clone(),
                        ),
                        l,
                    );
                }
                LayerFfn::Routed(r) => {
                    tensor_layer.insert((r.router.object.clone(), r.router.tensor.clone()), l);
                }
                LayerFfn::Dense(_) => {}
            }
        }
        if let Some(attn) = lp.attention.softmax() {
            attn_geom.insert(
                l,
                (
                    attn.num_q_heads,
                    attn.num_kv_heads,
                    attn.head_dim,
                    attn.output_gate.is_some(),
                ),
            );
            attn_role_by_tensor.insert(
                (attn.q.object.clone(), attn.q.tensor.clone()),
                AttnSliceRole::Q(l, attn.num_q_heads, attn.head_dim),
            );
            attn_role_by_tensor.insert(
                (attn.k.object.clone(), attn.k.tensor.clone()),
                AttnSliceRole::K(l, attn.num_kv_heads, attn.head_dim),
            );
            if !attn.v_from_k {
                attn_role_by_tensor.insert(
                    (attn.v.object.clone(), attn.v.tensor.clone()),
                    AttnSliceRole::V(l, attn.num_kv_heads, attn.head_dim),
                );
            }
            attn_role_by_tensor.insert(
                (attn.o.object.clone(), attn.o.tensor.clone()),
                AttnSliceRole::O(l, attn.num_q_heads, attn.head_dim),
            );
            if let Some(gate) = &attn.output_gate {
                attn_role_by_tensor.insert(
                    (
                        gate.projection.object.clone(),
                        gate.projection.tensor.clone(),
                    ),
                    AttnSliceRole::Gate(l, attn.num_q_heads, attn.head_dim),
                );
            }
        }
        if let Some(post_attn) = &lp.post_attention_norm {
            let (abs_rows, rel_rows) = find_ballast_rows(post_attn, catalog, seg_mmaps);
            total_rel_ballast_rows += rel_rows.len();
            let target_key = match &lp.attention {
                LayerAttention::Softmax(a) => Some((a.o.object.clone(), a.o.tensor.clone())),
                LayerAttention::ShortConv(sc) => {
                    Some((sc.out_proj.object.clone(), sc.out_proj.tensor.clone()))
                }
                _ => None,
            };
            if let Some(tk) = target_key {
                if !abs_rows.is_empty() {
                    abs_ballast_by_tensor.insert(tk.clone(), abs_rows);
                }
                if !rel_rows.is_empty() {
                    rel_ballast_by_tensor.insert(tk, rel_rows);
                }
            }
        }
        if let Some(post_ffn) = &lp.post_ffn_norm {
            let dense_down = match &lp.ffn {
                Some(LayerFfn::Dense(ffn)) => Some(&ffn.down),
                Some(LayerFfn::Hybrid(h)) => Some(&h.dense.down),
                _ => None,
            };
            if let Some(down) = dense_down {
                let (abs_rows, rel_rows) = find_ballast_rows(post_ffn, catalog, seg_mmaps);
                total_rel_ballast_rows += rel_rows.len();
                let tk = (down.object.clone(), down.tensor.clone());
                if !abs_rows.is_empty() {
                    abs_ballast_by_tensor.insert(tk.clone(), abs_rows);
                }
                if !rel_rows.is_empty() {
                    rel_ballast_by_tensor.insert(tk, rel_rows);
                }
            }
        }
    }

    if tensors.is_empty() {
        return OverlayIntegrityStats {
            total_rel_ballast_rows,
            ..OverlayIntegrityStats::default()
        };
    }

    let outcomes: Vec<TensorAuditOutcome> = tensors
        .par_iter()
        .map(|t| {
            let key = (t.object.clone(), t.tensor.clone());
            let layer = tensor_layer.get(&key).copied();
            let empty = || TensorAuditOutcome {
                tensor_name: t.tensor.clone(),
                layer,
                sum_sq: 0.0,
                max_abs_drift: 0.0,
                abs_checked: 0,
                max_rel_drift: 0.0,
                rel_checked: 0,
                attn_slice: None,
            };
            let Some(loc) = catalog.locations.get(&key) else {
                return empty();
            };
            let Some(seg_mm) = seg_mmaps.get(&loc.segment_path) else {
                return empty();
            };
            let s = loc.payload_offset as usize;
            let Some(e) = s.checked_add(loc.len as usize) else {
                return empty();
            };
            let Some(base_raw) = seg_mm.get(s..e) else {
                return empty();
            };

            let abs_rows = abs_ballast_by_tensor.get(&key);
            let rel_rows = rel_ballast_by_tensor.get(&key);
            let attn_role = attn_role_by_tensor.get(&key).copied();
            let cols_2d = (t.shape.len() == 2).then_some((t.shape[0], t.shape[1]));

            if loc.dtype == "BF16" && base_raw.len() == t.bytes.len() {
                let mut sum_sq = 0.0f64;
                for (bc, cc) in base_raw.chunks_exact(2).zip(t.bytes.chunks_exact(2)) {
                    if bc == cc {
                        continue;
                    }
                    let d = bf16_to_f64(cc[0], cc[1]) - bf16_to_f64(bc[0], bc[1]);
                    sum_sq += d * d;
                }
                let (max_abs_drift, abs_checked) =
                    check_bf16_ballast_rows(base_raw, &t.bytes, abs_rows, cols_2d);
                let (max_rel_drift, rel_checked) =
                    check_bf16_ballast_rows(base_raw, &t.bytes, rel_rows, cols_2d);
                let attn_slice = attn_role.zip(cols_2d).and_then(|(role, shape)| {
                    compute_bf16_attn_slices(base_raw, &t.bytes, role, shape)
                });
                return TensorAuditOutcome {
                    tensor_name: t.tensor.clone(),
                    layer,
                    sum_sq,
                    max_abs_drift,
                    abs_checked,
                    max_rel_drift,
                    rel_checked,
                    attn_slice,
                };
            }

            let Ok(base_f32) = raw_to_f32_vec(&loc.dtype, base_raw, &t.tensor) else {
                return TensorAuditOutcome {
                    sum_sq: f64::INFINITY,
                    ..empty()
                };
            };
            let cand_f32: Vec<f32> = t
                .bytes
                .chunks_exact(2)
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
                .collect();
            if base_f32.len() != cand_f32.len() {
                return empty();
            }
            let sum_sq: f64 = base_f32
                .iter()
                .zip(&cand_f32)
                .map(|(&b, &c)| {
                    let d = (c as f64) - (b as f64);
                    d * d
                })
                .sum();
            let (max_abs_drift, abs_checked) =
                check_f32_ballast_rows(&base_f32, &cand_f32, abs_rows, cols_2d);
            let (max_rel_drift, rel_checked) =
                check_f32_ballast_rows(&base_f32, &cand_f32, rel_rows, cols_2d);
            let attn_slice = attn_role.zip(cols_2d).and_then(|(role, shape)| {
                compute_f32_attn_slices(&base_f32, &cand_f32, role, shape)
            });
            TensorAuditOutcome {
                tensor_name: t.tensor.clone(),
                layer,
                sum_sq,
                max_abs_drift,
                abs_checked,
                max_rel_drift,
                rel_checked,
                attn_slice,
            }
        })
        .collect();

    let mut total_sq = 0.0f64;
    let mut layer_sq: BTreeMap<usize, f64> = BTreeMap::new();
    let mut per_tensor_norms: BTreeMap<String, f64> = BTreeMap::new();
    let mut max_ballast_drift = 0.0f64;
    let mut ballast_rows_checked = 0usize;
    let mut max_rel_ballast_drift = 0.0f64;
    let mut rel_ballast_rows_checked = 0usize;

    struct LayerAttnAcc {
        q_sq: Vec<f64>,
        o_sq: Vec<f64>,
        gate_sq: Vec<f64>,
        k_sq: Vec<f64>,
        v_sq: Vec<f64>,
    }
    let mut attn_acc: BTreeMap<usize, LayerAttnAcc> = BTreeMap::new();

    for out in outcomes {
        total_sq += out.sum_sq;
        per_tensor_norms.insert(out.tensor_name, out.sum_sq.sqrt());
        if let Some(l) = out.layer {
            *layer_sq.entry(l).or_insert(0.0) += out.sum_sq;
        }
        if !out.max_abs_drift.is_finite() || out.max_abs_drift > max_ballast_drift {
            max_ballast_drift = if out.max_abs_drift.is_finite() {
                out.max_abs_drift
            } else {
                f64::INFINITY
            };
        }
        ballast_rows_checked += out.abs_checked;
        if !out.max_rel_drift.is_finite() || out.max_rel_drift > max_rel_ballast_drift {
            max_rel_ballast_drift = if out.max_rel_drift.is_finite() {
                out.max_rel_drift
            } else {
                f64::INFINITY
            };
        }
        rel_ballast_rows_checked += out.rel_checked;
        if let Some(slice) = out.attn_slice {
            let l = match &slice {
                SliceSqResult::Q(l, _)
                | SliceSqResult::K(l, _)
                | SliceSqResult::V(l, _)
                | SliceSqResult::O(l, _)
                | SliceSqResult::Gate(l, _) => *l,
            };
            if let Some(&(nq, nkv, _, has_gate)) = attn_geom.get(&l) {
                let entry = attn_acc.entry(l).or_insert_with(|| LayerAttnAcc {
                    q_sq: vec![0.0; nq],
                    o_sq: vec![0.0; nq],
                    gate_sq: if has_gate { vec![0.0; nq] } else { Vec::new() },
                    k_sq: vec![0.0; nkv],
                    v_sq: vec![0.0; nkv],
                });
                match slice {
                    SliceSqResult::Q(_, v) => accumulate_sq(&mut entry.q_sq, &v),
                    SliceSqResult::O(_, v) => accumulate_sq(&mut entry.o_sq, &v),
                    SliceSqResult::Gate(_, v) => accumulate_sq(&mut entry.gate_sq, &v),
                    SliceSqResult::K(_, v) => accumulate_sq(&mut entry.k_sq, &v),
                    SliceSqResult::V(_, v) => accumulate_sq(&mut entry.v_sq, &v),
                }
            }
        }
    }

    let mut per_layer_attn_norms = BTreeMap::new();
    for (l, acc) in attn_acc {
        let Some(&(nq, nkv, hd, has_gate)) = attn_geom.get(&l) else {
            continue;
        };
        let head_total: Vec<f64> = (0..nq)
            .map(|h| {
                let g = acc.gate_sq.get(h).copied().unwrap_or(0.0);
                (acc.q_sq[h] + acc.o_sq[h] + g).sqrt()
            })
            .collect();
        let kv_total: Vec<f64> = (0..nkv)
            .map(|k| (acc.k_sq[k] + acc.v_sq[k]).sqrt())
            .collect();
        per_layer_attn_norms.insert(
            l,
            AttentionLayerDeltaNorms {
                num_q_heads: nq,
                num_kv_heads: nkv,
                head_dim: hd,
                q_proj: acc.q_sq.into_iter().map(f64::sqrt).collect(),
                o_proj: acc.o_sq.into_iter().map(f64::sqrt).collect(),
                gate_proj: if has_gate {
                    acc.gate_sq.into_iter().map(f64::sqrt).collect()
                } else {
                    Vec::new()
                },
                head_total,
                k_proj: acc.k_sq.into_iter().map(f64::sqrt).collect(),
                v_proj: acc.v_sq.into_iter().map(f64::sqrt).collect(),
                kv_total,
            },
        );
    }

    OverlayIntegrityStats {
        delta_frobenius_norm: total_sq.sqrt(),
        per_layer_norms: layer_sq.into_iter().map(|(l, sq)| (l, sq.sqrt())).collect(),
        per_tensor_norms,
        per_layer_attn_norms,
        max_ballast_drift,
        ballast_rows_checked,
        max_rel_ballast_drift,
        rel_ballast_rows_checked,
        total_rel_ballast_rows,
    }
}

fn accumulate_sq(dst: &mut [f64], src: &[f64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

fn check_bf16_ballast_rows(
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

fn check_f32_ballast_rows(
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

fn compute_bf16_attn_slices(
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

fn compute_f32_attn_slices(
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

/// Returns `(abs_ballast_rows, rel_ballast_rows)` for a sandwich post-norm vector.
fn find_ballast_rows(
    norm: &NormOp,
    catalog: &PlanTensorCatalog,
    seg_mmaps: &BTreeMap<PathBuf, memmap2::Mmap>,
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
    let rel_thresh = (REL_BALLAST_MEDIAN_FRAC * median).max(BALLAST_NORM_EPS);

    let mut abs_rows = Vec::new();
    let mut rel_rows = Vec::new();
    for (i, &a) in abs_vals.iter().enumerate() {
        if a < BALLAST_NORM_EPS {
            abs_rows.push(i);
        }
        if a < rel_thresh {
            rel_rows.push(i);
        }
    }
    (abs_rows, rel_rows)
}

#[inline]
fn bf16_to_f64(lo: u8, hi: u8) -> f64 {
    f32::from_bits(u32::from(u16::from_le_bytes([lo, hi])) << 16) as f64
}
