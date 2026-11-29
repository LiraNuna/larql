//! Per-tensor and per-(layer, head) interference analysis (`overlay_interference`) between two
//! sparse external overlays over the bound Base VINDEX3 container.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::Serialize;

use super::external_overlay::ExternalWeightOverlay;
use super::external_overlay_io::{build_catalog, raw_to_f32_vec, BaseTensorLocation};
use super::live_weights::LiveTensor;
use crate::error::VindexError;
use crate::format::vindex3::opplan::{ComponentOpPlan, LayerAttention, LayerFfn};

pub(super) type TensorKey = (String, String);

/// Per-tensor interference summary between two overlays `A` and `B`.
#[derive(Debug, Clone, Serialize)]
pub struct TensorInterference {
    pub tensor: String,
    pub layer: Option<usize>,
    pub role: String,
    pub norm_a: f64,
    pub norm_b: f64,
    pub cosine: f64,
    pub impact: f64,
    pub classification: &'static str,
}

/// Per-(layer, head, matrix) interference summary between two overlays `A` and `B`.
#[derive(Debug, Clone, Serialize)]
pub struct HeadInterference {
    pub layer: usize,
    pub head: usize,
    pub matrix: String,
    pub norm_a: f64,
    pub norm_b: f64,
    pub cosine: f64,
    /// Top singular-vector directional alignment `|<u1_a, u1_b>|` on the hidden axis (`0..=1`).
    pub subspace_overlap: f64,
    pub impact: f64,
    pub classification: &'static str,
}

/// Structured output of [`analyze_overlay_interference`].
#[derive(Debug, Clone, Serialize)]
pub struct OverlayInterferenceReport {
    pub overlay_a: String,
    pub overlay_b: String,
    pub global_norm_a: f64,
    pub global_norm_b: f64,
    pub global_cosine: f64,
    pub shared_tensors: usize,
    pub destructive_heads: usize,
    pub orthogonal_heads: usize,
    pub constructive_heads: usize,
    pub tensor_interference: Vec<TensorInterference>,
    pub head_interference: Vec<HeadInterference>,
    /// Heads modified in `B` whose aggregate cosine with `A` is non-destructive (`>= -0.15`).
    pub non_colliding_b_heads: BTreeMap<usize, Vec<usize>>,
    pub elapsed_ms: f64,
}

#[derive(Clone)]
pub(super) struct HeadLayout {
    pub(super) layer: usize,
    pub(super) matrix: &'static str,
    pub(super) num_heads: usize,
    pub(super) head_dim: usize,
    /// `true` when head slices are contiguous rows (`q_proj`, `k_proj`, `v_proj`);
    /// `false` when head slices are contiguous columns (`o_proj`).
    pub(super) row_sliced: bool,
}

pub(super) type TensorMetaMaps = (
    BTreeMap<TensorKey, (Option<usize>, String)>,
    BTreeMap<TensorKey, HeadLayout>,
);

pub(super) fn build_tensor_meta(plan: &ComponentOpPlan) -> TensorMetaMaps {
    let mut roles: BTreeMap<TensorKey, (Option<usize>, String)> = BTreeMap::new();
    let mut head_layouts: BTreeMap<TensorKey, HeadLayout> = BTreeMap::new();
    for (l, lp) in plan.layers.iter().enumerate() {
        match &lp.attention {
            LayerAttention::Softmax(a) => {
                for (op, name, n_heads, row_sliced) in [
                    (&a.q, "q_proj", a.num_q_heads, true),
                    (&a.k, "k_proj", a.num_kv_heads, true),
                    (&a.v, "v_proj", a.num_kv_heads, true),
                    (&a.o, "o_proj", a.num_q_heads, false),
                ] {
                    let key = (op.object.clone(), op.tensor.clone());
                    roles.insert(key.clone(), (Some(l), name.to_string()));
                    head_layouts.insert(
                        key,
                        HeadLayout {
                            layer: l,
                            matrix: name,
                            num_heads: n_heads,
                            head_dim: a.head_dim,
                            row_sliced,
                        },
                    );
                }
            }
            LayerAttention::ShortConv(sc) => {
                roles.insert(
                    (sc.in_proj.object.clone(), sc.in_proj.tensor.clone()),
                    (Some(l), "in_proj".into()),
                );
                roles.insert(
                    (sc.out_proj.object.clone(), sc.out_proj.tensor.clone()),
                    (Some(l), "out_proj".into()),
                );
            }
            _ => {}
        }
        if let Some(LayerFfn::Dense(ffn)) = &lp.ffn {
            roles.insert(
                (ffn.up.object.clone(), ffn.up.tensor.clone()),
                (Some(l), "ffn_up".into()),
            );
            if let Some(g) = &ffn.gate {
                roles.insert(
                    (g.object.clone(), g.tensor.clone()),
                    (Some(l), "ffn_gate".into()),
                );
            }
            roles.insert(
                (ffn.down.object.clone(), ffn.down.tensor.clone()),
                (Some(l), "ffn_down".into()),
            );
        }
    }
    (roles, head_layouts)
}

pub(super) fn map_segments(
    locations: &BTreeMap<TensorKey, BaseTensorLocation>,
) -> Result<BTreeMap<PathBuf, memmap2::Mmap>, VindexError> {
    let mut seg_mmaps = BTreeMap::new();
    for loc in locations.values() {
        if !seg_mmaps.contains_key(&loc.segment_path) {
            let f = File::open(&loc.segment_path)?;
            let mm = unsafe { memmap2::Mmap::map(&f)? };
            seg_mmaps.insert(loc.segment_path.clone(), mm);
        }
    }
    Ok(seg_mmaps)
}

pub(super) fn load_base_f32(
    loc: &BaseTensorLocation,
    seg_mmaps: &BTreeMap<PathBuf, memmap2::Mmap>,
    name: &str,
) -> Result<Vec<f32>, VindexError> {
    let mm = seg_mmaps.get(&loc.segment_path).ok_or_else(|| {
        VindexError::Parse(format!(
            "segment `{}` not mapped for `{name}`",
            loc.segment_path.display()
        ))
    })?;
    let s = loc.payload_offset as usize;
    let e = s
        .checked_add(loc.len as usize)
        .ok_or_else(|| VindexError::Parse(format!("offset overflow for `{name}`")))?;
    let raw = mm
        .get(s..e)
        .ok_or_else(|| VindexError::Parse(format!("base slice out of bounds for `{name}`")))?;
    raw_to_f32_vec(&loc.dtype, raw, name)
}

pub(super) fn delta_f64_vec(base: &[f32], ov_bytes: Option<&[u8]>) -> Vec<f64> {
    match ov_bytes {
        None => vec![0.0f64; base.len()],
        Some(raw) => base
            .iter()
            .zip(raw.chunks_exact(2))
            .map(|(&b, ch)| bf16_to_f64(ch[0], ch[1]) - b as f64)
            .collect(),
    }
}

#[inline]
pub(super) fn bf16_to_f64(lo: u8, hi: u8) -> f64 {
    f32::from_bits(u32::from(u16::from_le_bytes([lo, hi])) << 16) as f64
}

fn classify_cosine(cos: f64, norm_a: f64, norm_b: f64) -> &'static str {
    if norm_a < 1e-9 || norm_b < 1e-9 {
        return "orthogonal";
    }
    if cos < -0.2 {
        "destructive"
    } else if cos > 0.2 {
        "constructive"
    } else {
        "orthogonal"
    }
}

fn top_hidden_singular_vec(
    mat: &[f64],
    rows: usize,
    cols: usize,
    row_sliced: bool,
) -> Option<Vec<f64>> {
    if rows == 0 || cols == 0 {
        return None;
    }
    let h_dim = if row_sliced { cols } else { rows };
    let k_dim = if row_sliced { rows } else { cols };
    let mut v = vec![0.0f64; h_dim];
    for (i, slot) in v.iter_mut().enumerate() {
        let mut s = 0.0f64;
        for j in 0..k_dim {
            s += if row_sliced {
                mat[j * cols + i]
            } else {
                mat[i * cols + j]
            };
        }
        *slot = if s.abs() > 1e-12 {
            s
        } else {
            1.0 / (h_dim as f64)
        };
    }
    let norm0: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm0 < 1e-12 {
        return None;
    }
    for x in &mut v {
        *x /= norm0;
    }
    let mut u = vec![0.0f64; k_dim];
    for _ in 0..8 {
        for (j, us) in u.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for (i, &vi) in v.iter().enumerate() {
                let val = if row_sliced {
                    mat[j * cols + i]
                } else {
                    mat[i * cols + j]
                };
                acc += val * vi;
            }
            *us = acc;
        }
        for (i, vs) in v.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for (j, &uj) in u.iter().enumerate() {
                let val = if row_sliced {
                    mat[j * cols + i]
                } else {
                    mat[i * cols + j]
                };
                acc += val * uj;
            }
            *vs = acc;
        }
        let n: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n < 1e-12 {
            return None;
        }
        for x in &mut v {
            *x /= n;
        }
    }
    Some(v)
}

fn extract_head_slice(
    delta: &[f64],
    shape: &[usize],
    layout: &HeadLayout,
    head: usize,
) -> Vec<f64> {
    let rows = shape[0];
    let cols = shape[1];
    let hd = layout.head_dim;
    let start = head * hd;
    if layout.row_sliced {
        delta[start * cols..(start + hd) * cols].to_vec()
    } else {
        let mut out = Vec::with_capacity(rows * hd);
        for r in 0..rows {
            let row_off = r * cols;
            out.extend_from_slice(&delta[row_off + start..row_off + start + hd]);
        }
        out
    }
}

/// Analyze per-tensor and per-(layer, head) interference between two external overlays `A` and `B`.
pub fn analyze_overlay_interference(
    container: &Path,
    plan: &ComponentOpPlan,
    ov_a: &ExternalWeightOverlay,
    ov_b: &ExternalWeightOverlay,
    top_k: usize,
) -> Result<OverlayInterferenceReport, VindexError> {
    let start = std::time::Instant::now();
    let catalog = build_catalog(container, plan)?;
    let seg_mmaps = map_segments(&catalog.locations)?;
    let (roles, head_layouts) = build_tensor_meta(plan);

    let map_a: BTreeMap<TensorKey, &LiveTensor> = ov_a
        .tensors()
        .iter()
        .map(|t| ((t.object.clone(), t.tensor.clone()), t))
        .collect();
    let map_b: BTreeMap<TensorKey, &LiveTensor> = ov_b
        .tensors()
        .iter()
        .map(|t| ((t.object.clone(), t.tensor.clone()), t))
        .collect();
    let all_keys: Vec<TensorKey> = map_a
        .keys()
        .chain(map_b.keys())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    struct TensorStats {
        dot: f64,
        sq_a: f64,
        sq_b: f64,
        shared: bool,
        tensor_row: TensorInterference,
        head_rows: Vec<HeadInterference>,
    }

    let per_tensor: Vec<Result<TensorStats, VindexError>> = all_keys
        .into_par_iter()
        .map(|key| {
            let loc = catalog.locations.get(&key).ok_or_else(|| {
                VindexError::Parse(format!("missing base tensor `{}/{}`", key.0, key.1))
            })?;
            let base = load_base_f32(loc, &seg_mmaps, &key.1)?;
            let ta = map_a.get(&key).copied();
            let tb = map_b.get(&key).copied();
            let da = delta_f64_vec(&base, ta.map(|t| t.bytes.as_ref()));
            let db = delta_f64_vec(&base, tb.map(|t| t.bytes.as_ref()));
            let (mut dot, mut sq_a, mut sq_b) = (0.0f64, 0.0f64, 0.0f64);
            for (&a, &b) in da.iter().zip(&db) {
                dot += a * b;
                sq_a += a * a;
                sq_b += b * b;
            }
            let norm_a = sq_a.sqrt();
            let norm_b = sq_b.sqrt();
            let cosine = if norm_a > 1e-12 && norm_b > 1e-12 {
                (dot / (norm_a * norm_b)).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let (layer, role) = roles
                .get(&key)
                .cloned()
                .unwrap_or((None, "other".to_string()));
            let tensor_row = TensorInterference {
                tensor: key.1.clone(),
                layer,
                role,
                norm_a,
                norm_b,
                cosine,
                impact: cosine.abs() * norm_a.min(norm_b),
                classification: classify_cosine(cosine, norm_a, norm_b),
            };

            let mut head_rows = Vec::new();
            let shape = ta.or(tb).map(|t| t.shape.as_slice()).unwrap_or(&[]);
            if let Some(layout) = head_layouts.get(&key) {
                if shape.len() == 2 {
                    for h in 0..layout.num_heads {
                        let ha = extract_head_slice(&da, shape, layout, h);
                        let hb = extract_head_slice(&db, shape, layout, h);
                        let (mut hd_dot, mut hd_sqa, mut hd_sqb) = (0.0f64, 0.0f64, 0.0f64);
                        for (&a, &b) in ha.iter().zip(&hb) {
                            hd_dot += a * b;
                            hd_sqa += a * a;
                            hd_sqb += b * b;
                        }
                        let (hna, hnb) = (hd_sqa.sqrt(), hd_sqb.sqrt());
                        if hna < 1e-9 && hnb < 1e-9 {
                            continue;
                        }
                        let hcos = if hna > 1e-12 && hnb > 1e-12 {
                            (hd_dot / (hna * hnb)).clamp(-1.0, 1.0)
                        } else {
                            0.0
                        };
                        let (sr, sc) = if layout.row_sliced {
                            (layout.head_dim, shape[1])
                        } else {
                            (shape[0], layout.head_dim)
                        };
                        let subspace_overlap = if hna > 1e-12 && hnb > 1e-12 {
                            match (
                                top_hidden_singular_vec(&ha, sr, sc, layout.row_sliced),
                                top_hidden_singular_vec(&hb, sr, sc, layout.row_sliced),
                            ) {
                                (Some(va), Some(vb)) => va
                                    .iter()
                                    .zip(&vb)
                                    .map(|(x, y)| x * y)
                                    .sum::<f64>()
                                    .abs()
                                    .clamp(0.0, 1.0),
                                _ => 0.0,
                            }
                        } else {
                            0.0
                        };
                        head_rows.push(HeadInterference {
                            layer: layout.layer,
                            head: h,
                            matrix: layout.matrix.to_string(),
                            norm_a: hna,
                            norm_b: hnb,
                            cosine: hcos,
                            subspace_overlap,
                            impact: hcos.abs() * hna.min(hnb),
                            classification: classify_cosine(hcos, hna, hnb),
                        });
                    }
                }
            }
            Ok(TensorStats {
                dot,
                sq_a,
                sq_b,
                shared: ta.is_some() && tb.is_some(),
                tensor_row,
                head_rows,
            })
        })
        .collect();

    let (mut total_dot, mut total_sq_a, mut total_sq_b, mut shared_tensors) = (0.0, 0.0, 0.0, 0);
    let mut tensor_interference = Vec::new();
    let mut head_interference = Vec::new();
    for res in per_tensor {
        let st = res?;
        total_dot += st.dot;
        total_sq_a += st.sq_a;
        total_sq_b += st.sq_b;
        if st.shared {
            shared_tensors += 1;
        }
        tensor_interference.push(st.tensor_row);
        head_interference.extend(st.head_rows);
    }

    let (global_norm_a, global_norm_b) = (total_sq_a.sqrt(), total_sq_b.sqrt());
    let global_cosine = if global_norm_a > 1e-12 && global_norm_b > 1e-12 {
        (total_dot / (global_norm_a * global_norm_b)).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    let (mut destructive_heads, mut orthogonal_heads, mut constructive_heads) = (0, 0, 0);
    let mut head_worst_cos: BTreeMap<(usize, usize), (f64, f64)> = BTreeMap::new();
    for h in &head_interference {
        match h.classification {
            "destructive" => destructive_heads += 1,
            "constructive" => constructive_heads += 1,
            _ => orthogonal_heads += 1,
        }
        if h.matrix == "q_proj" || h.matrix == "o_proj" {
            head_worst_cos
                .entry((h.layer, h.head))
                .and_modify(|(min_c, max_nb)| {
                    *min_c = min_c.min(h.cosine);
                    *max_nb = max_nb.max(h.norm_b);
                })
                .or_insert((h.cosine, h.norm_b));
        }
    }
    let mut non_colliding_b_heads: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for ((layer, head), (min_c, max_nb)) in head_worst_cos {
        if max_nb > 1e-4 && min_c >= -0.15 {
            non_colliding_b_heads.entry(layer).or_default().push(head);
        }
    }

    tensor_interference.sort_by(|a, b| b.impact.total_cmp(&a.impact));
    head_interference.sort_by(|a, b| b.impact.total_cmp(&a.impact));
    if top_k > 0 {
        head_interference.truncate(top_k);
    }

    Ok(OverlayInterferenceReport {
        overlay_a: ov_a.source.clone(),
        overlay_b: ov_b.source.clone(),
        global_norm_a,
        global_norm_b,
        global_cosine,
        shared_tensors,
        destructive_heads,
        orthogonal_heads,
        constructive_heads,
        tensor_interference,
        head_interference,
        non_colliding_b_heads,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Per-layer weight cosine between `Δ_a = W_a - W_ref` and `Δ_b = W_b - W_ref`.
#[derive(Debug, Clone, Serialize)]
pub struct LayerWeightCosine {
    pub layer: usize,
    pub norm_a: f64,
    pub norm_b: f64,
    pub cosine: f64,
}

/// Global + per-layer weight-space cosine between `Δ_a = W_a - W_ref` and `Δ_b = W_b - W_ref`
/// (where `W_ref` is either a mounted Ref overlay or canonical Base when `ref_ov == None`).
#[derive(Debug, Clone, Serialize)]
pub struct RelativeWeightCosine {
    pub norm_a: f64,
    pub norm_b: f64,
    pub cosine: f64,
    pub per_layer: BTreeMap<usize, LayerWeightCosine>,
}

/// Compute global and per-layer `cos_W(W_a - W_ref, W_b - W_ref)` over the sparse union of
/// modified tensors in `ref_ov`, `ov_a`, and `ov_b`.
pub fn compute_relative_weight_cosine(
    container: &Path,
    plan: &ComponentOpPlan,
    ref_ov: Option<&ExternalWeightOverlay>,
    ov_a: &ExternalWeightOverlay,
    ov_b: &ExternalWeightOverlay,
) -> Result<RelativeWeightCosine, VindexError> {
    let catalog = build_catalog(container, plan)?;
    let seg_mmaps = map_segments(&catalog.locations)?;
    let (roles, _) = build_tensor_meta(plan);

    let map_ref: BTreeMap<TensorKey, &LiveTensor> = ref_ov
        .map(|ov| {
            ov.tensors()
                .iter()
                .map(|t| ((t.object.clone(), t.tensor.clone()), t))
                .collect()
        })
        .unwrap_or_default();
    let map_a: BTreeMap<TensorKey, &LiveTensor> = ov_a
        .tensors()
        .iter()
        .map(|t| ((t.object.clone(), t.tensor.clone()), t))
        .collect();
    let map_b: BTreeMap<TensorKey, &LiveTensor> = ov_b
        .tensors()
        .iter()
        .map(|t| ((t.object.clone(), t.tensor.clone()), t))
        .collect();
    let all_keys: Vec<TensorKey> = map_ref
        .keys()
        .chain(map_a.keys())
        .chain(map_b.keys())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    type LayerDotTriplet = (Option<usize>, f64, f64, f64);
    let per_tensor: Vec<Result<LayerDotTriplet, VindexError>> = all_keys
        .into_par_iter()
        .map(|key| {
            let loc = catalog.locations.get(&key).ok_or_else(|| {
                VindexError::Parse(format!("missing base tensor `{}/{}`", key.0, key.1))
            })?;
            let base = load_base_f32(loc, &seg_mmaps, &key.1)?;
            let dr = delta_f64_vec(&base, map_ref.get(&key).map(|t| t.bytes.as_ref()));
            let da_raw = delta_f64_vec(&base, map_a.get(&key).map(|t| t.bytes.as_ref()));
            let db_raw = delta_f64_vec(&base, map_b.get(&key).map(|t| t.bytes.as_ref()));
            let (mut dot, mut sq_a, mut sq_b) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..base.len() {
                let a = da_raw[i] - dr[i];
                let b = db_raw[i] - dr[i];
                dot += a * b;
                sq_a += a * a;
                sq_b += b * b;
            }
            let layer = roles.get(&key).and_then(|(l, _)| *l);
            Ok((layer, dot, sq_a, sq_b))
        })
        .collect();

    let (mut g_dot, mut g_sqa, mut g_sqb) = (0.0f64, 0.0f64, 0.0f64);
    let mut layer_acc: BTreeMap<usize, (f64, f64, f64)> = BTreeMap::new();
    for res in per_tensor {
        let (layer, dot, sq_a, sq_b) = res?;
        g_dot += dot;
        g_sqa += sq_a;
        g_sqb += sq_b;
        if let Some(l) = layer {
            let e = layer_acc.entry(l).or_insert((0.0, 0.0, 0.0));
            e.0 += dot;
            e.1 += sq_a;
            e.2 += sq_b;
        }
    }
    let norm_a = g_sqa.sqrt();
    let norm_b = g_sqb.sqrt();
    let cosine = if norm_a > 1e-12 && norm_b > 1e-12 {
        (g_dot / (norm_a * norm_b)).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let mut per_layer = BTreeMap::new();
    for (l, (d, sa, sb)) in layer_acc {
        let na = sa.sqrt();
        let nb = sb.sqrt();
        if na < 1e-9 && nb < 1e-9 {
            continue;
        }
        let cos = if na > 1e-12 && nb > 1e-12 {
            (d / (na * nb)).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        per_layer.insert(
            l,
            LayerWeightCosine {
                layer: l,
                norm_a: na,
                norm_b: nb,
                cosine: cos,
            },
        );
    }
    Ok(RelativeWeightCosine {
        norm_a,
        norm_b,
        cosine,
        per_layer,
    })
}
