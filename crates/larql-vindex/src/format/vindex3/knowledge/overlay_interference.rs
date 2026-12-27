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

/// Per-tensor interference summary between two overlays `A` and `B` (relative to `base_overlay`
/// when provided, or canonical Base otherwise).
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
    /// Approximate operator spectral norm `||ΔW_a||_2` via 6-iter power iteration (`0` if empty).
    pub spectral_norm_a: f64,
    /// Approximate operator spectral norm `||ΔW_b||_2` via 6-iter power iteration (`0` if empty).
    pub spectral_norm_b: f64,
    /// Spectral concentration `||ΔW_a||_2 / ||ΔW_a||_F` (`1.0` = rank-1 spike).
    pub spectral_ratio_a: f64,
    /// Spectral concentration `||ΔW_b||_2 / ||ΔW_b||_F` (`1.0` = rank-1 spike).
    pub spectral_ratio_b: f64,
    /// Stable / effective rank `(||ΔW_a||_F / ||ΔW_a||_2)^2`.
    pub effective_rank_a: f64,
    /// Stable / effective rank `(||ΔW_b||_F / ||ΔW_b||_2)^2`.
    pub effective_rank_b: f64,
}

/// Per-layer interference, FFN/Attn Frobenius norm, spectral concentration, and SLERP angle summary.
#[derive(Debug, Clone, Serialize)]
pub struct LayerInterferenceSummary {
    pub layer: usize,
    pub norm_a: f64,
    pub norm_b: f64,
    pub cosine: f64,
    pub attn_norm_a: f64,
    pub attn_norm_b: f64,
    pub ffn_norm_a: f64,
    pub ffn_norm_b: f64,
    pub max_spectral_norm_a: f64,
    pub max_spectral_norm_b: f64,
    pub max_spectral_ratio_a: f64,
    pub max_spectral_ratio_b: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slerp_omega_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slerp_inv_sin_omega: Option<f64>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_overlay: Option<String>,
    pub overlay_a: String,
    pub overlay_b: String,
    pub global_norm_a: f64,
    pub global_norm_b: f64,
    pub global_cosine: f64,
    pub shared_tensors: usize,
    pub destructive_heads: usize,
    pub orthogonal_heads: usize,
    pub constructive_heads: usize,
    pub per_layer_summary: BTreeMap<usize, LayerInterferenceSummary>,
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
                if let Some(gate) = &a.output_gate {
                    if gate.spec.source != larql_models::config::GateSource::FusedQueryProjection {
                        let key = (
                            gate.projection.object.clone(),
                            gate.projection.tensor.clone(),
                        );
                        roles.insert(key.clone(), (Some(l), "gate_proj".to_string()));
                        let out_rows = gate.projection.shape.first().copied().unwrap_or(0);
                        let rph = if out_rows == a.num_q_heads {
                            1
                        } else if out_rows == a.num_q_heads.saturating_mul(a.head_dim) {
                            a.head_dim
                        } else {
                            0
                        };
                        if rph > 0 {
                            head_layouts.insert(
                                key,
                                HeadLayout {
                                    layer: l,
                                    matrix: "gate_proj",
                                    num_heads: a.num_q_heads,
                                    head_dim: rph,
                                    row_sliced: true,
                                },
                            );
                        }
                    }
                }
                if let Some(qk) = &a.qk_norm {
                    roles.insert(
                        (qk.q.object.clone(), qk.q.tensor.clone()),
                        (Some(l), "q_norm".into()),
                    );
                    roles.insert(
                        (qk.k.object.clone(), qk.k.tensor.clone()),
                        (Some(l), "k_norm".into()),
                    );
                }
                for (op, rname) in [
                    (&a.q_bias, "q_bias"),
                    (&a.k_bias, "k_bias"),
                    (&a.v_bias, "v_bias"),
                    (&a.o_bias, "o_bias"),
                ] {
                    if let Some(op) = op {
                        roles.insert(
                            (op.object.clone(), op.tensor.clone()),
                            (Some(l), rname.into()),
                        );
                    }
                }
                if let Some(sinks) = &a.sinks {
                    roles.insert(
                        (sinks.logits.object.clone(), sinks.logits.tensor.clone()),
                        (Some(l), "attn_sinks".into()),
                    );
                }
            }
            LayerAttention::ShortConv(sc) => {
                roles.insert(
                    (sc.in_proj.object.clone(), sc.in_proj.tensor.clone()),
                    (Some(l), "in_proj".into()),
                );
                roles.insert(
                    (sc.conv_weight.object.clone(), sc.conv_weight.tensor.clone()),
                    (Some(l), "conv_weight".into()),
                );
                roles.insert(
                    (sc.out_proj.object.clone(), sc.out_proj.tensor.clone()),
                    (Some(l), "out_proj".into()),
                );
                for (op, rname) in [
                    (&sc.in_proj_bias, "in_proj_bias"),
                    (&sc.conv_bias, "conv_bias"),
                    (&sc.out_proj_bias, "out_proj_bias"),
                ] {
                    if let Some(op) = op {
                        roles.insert(
                            (op.object.clone(), op.tensor.clone()),
                            (Some(l), rname.into()),
                        );
                    }
                }
            }
            _ => {}
        }
        for (norm, rname) in [
            (&lp.pre_attention_norm, "pre_attn_norm"),
            (&lp.post_attention_norm, "post_attn_norm"),
            (&lp.pre_ffn_norm, "pre_ffn_norm"),
            (&lp.post_ffn_norm, "post_ffn_norm"),
        ] {
            if let Some(n) = norm {
                roles.insert(
                    (n.weight.object.clone(), n.weight.tensor.clone()),
                    (Some(l), rname.into()),
                );
            }
        }
        if let Some(s) = &lp.layer_scale {
            roles.insert(
                (s.object.clone(), s.tensor.clone()),
                (Some(l), "layer_scale".into()),
            );
        }
        if let Some(ffn) = &lp.ffn {
            if let Some(d) = ffn.dense() {
                roles.insert(
                    (d.up.object.clone(), d.up.tensor.clone()),
                    (Some(l), "ffn_up".into()),
                );
                if let Some(g) = &d.gate {
                    roles.insert(
                        (g.object.clone(), g.tensor.clone()),
                        (Some(l), "ffn_gate".into()),
                    );
                }
                roles.insert(
                    (d.down.object.clone(), d.down.tensor.clone()),
                    (Some(l), "ffn_down".into()),
                );
            }
            let routed_opt = match ffn {
                LayerFfn::Routed(r) => Some(r.as_ref()),
                LayerFfn::Hybrid(h) => Some(&h.routed),
                LayerFfn::Dense(_) => None,
            };
            if let Some(r) = routed_opt {
                let mut reg_r = |op: &crate::format::vindex3::opplan::OperandRef| {
                    roles.insert(
                        (op.object.clone(), op.tensor.clone()),
                        (Some(l), "ffn_router".into()),
                    );
                };
                reg_r(&r.router);
                for op in [&r.router_bias, &r.router_scale, &r.router_per_expert_scale]
                    .into_iter()
                    .flatten()
                {
                    reg_r(op);
                }
                if let Some(sh) = &r.shared {
                    for op in [&sh.gate, &sh.up, &sh.down] {
                        reg_r(op);
                    }
                }
            }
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

/// Fast deterministic `iters`-step power iteration for the top singular value `||M||_2`
/// of a row-major `rows x cols` matrix (falls back to exact L2 norm for 1D vectors/rows).
pub(super) fn spectral_norm_2d(mat: &[f64], shape: &[usize], frob_norm: f64, iters: usize) -> f64 {
    if !frob_norm.is_finite() || frob_norm < 1e-12 || mat.is_empty() {
        return 0.0;
    }
    if shape.len() != 2 {
        return frob_norm;
    }
    let (rows, cols) = (shape[0], shape[1]);
    if rows == 0 || cols == 0 || rows.saturating_mul(cols) != mat.len() {
        return frob_norm;
    }
    if rows == 1 || cols == 1 {
        return frob_norm;
    }
    let iters = iters.max(1);
    let mut sigma = 0.0f64;
    if rows <= cols {
        let mut u: Vec<f64> = (0..rows)
            .map(|i| 1.0 + 0.5 * (((i + 1) as f64) * 1.618_033_988_75).sin())
            .collect();
        let n0 = u.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut u {
            *x /= n0;
        }
        let mut v = vec![0.0f64; cols];
        for _ in 0..iters {
            v.fill(0.0);
            for r in 0..rows {
                let ur = u[r];
                if ur == 0.0 {
                    continue;
                }
                let row = &mat[r * cols..(r + 1) * cols];
                for (vs, &mv) in v.iter_mut().zip(row) {
                    *vs += ur * mv;
                }
            }
            let vn = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if vn < 1e-12 {
                return 0.0;
            }
            for x in &mut v {
                *x /= vn;
            }
            for r in 0..rows {
                let row = &mat[r * cols..(r + 1) * cols];
                let mut acc = 0.0f64;
                for (&mv, &vv) in row.iter().zip(&v) {
                    acc += mv * vv;
                }
                u[r] = acc;
            }
            let un = u.iter().map(|x| x * x).sum::<f64>().sqrt();
            if un < 1e-12 {
                return 0.0;
            }
            sigma = un;
            for x in &mut u {
                *x /= un;
            }
        }
    } else {
        let mut v: Vec<f64> = (0..cols)
            .map(|i| 1.0 + 0.5 * (((i + 1) as f64) * 1.618_033_988_75).sin())
            .collect();
        let n0 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut v {
            *x /= n0;
        }
        let mut u = vec![0.0f64; rows];
        for _ in 0..iters {
            for r in 0..rows {
                let row = &mat[r * cols..(r + 1) * cols];
                let mut acc = 0.0f64;
                for (&mv, &vv) in row.iter().zip(&v) {
                    acc += mv * vv;
                }
                u[r] = acc;
            }
            let un = u.iter().map(|x| x * x).sum::<f64>().sqrt();
            if un < 1e-12 {
                return 0.0;
            }
            for x in &mut u {
                *x /= un;
            }
            v.fill(0.0);
            for r in 0..rows {
                let ur = u[r];
                if ur == 0.0 {
                    continue;
                }
                let row = &mat[r * cols..(r + 1) * cols];
                for (vs, &mv) in v.iter_mut().zip(row) {
                    *vs += ur * mv;
                }
            }
            let vn = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if vn < 1e-12 {
                return 0.0;
            }
            sigma = vn;
            for x in &mut v {
                *x /= vn;
            }
        }
    }
    sigma.min(frob_norm)
}

/// Analyze per-tensor and per-(layer, head) interference between two external overlays `A` and `B`
/// relative to untouched canonical Base.
pub fn analyze_overlay_interference(
    container: &Path,
    plan: &ComponentOpPlan,
    ov_a: &ExternalWeightOverlay,
    ov_b: &ExternalWeightOverlay,
    top_k: usize,
) -> Result<OverlayInterferenceReport, VindexError> {
    analyze_overlay_interference_relative(container, plan, None, ov_a, ov_b, top_k)
}

/// Analyze per-tensor, per-layer, and per-(layer, head) interference (including `gate_proj` and
/// 6-iter power-iteration spectral norm / effective rank) between `Δ_a = W_a - W_parent` and
/// `Δ_b = W_b - W_parent`, where `W_parent` is `base_ov` when `Some` or canonical Base when `None`.
pub fn analyze_overlay_interference_relative(
    container: &Path,
    plan: &ComponentOpPlan,
    base_ov: Option<&ExternalWeightOverlay>,
    ov_a: &ExternalWeightOverlay,
    ov_b: &ExternalWeightOverlay,
    top_k: usize,
) -> Result<OverlayInterferenceReport, VindexError> {
    let start = std::time::Instant::now();
    let catalog = build_catalog(container, plan)?;
    let seg_mmaps = map_segments(&catalog.locations)?;
    let (roles, head_layouts) = build_tensor_meta(plan);

    let map_parent: BTreeMap<TensorKey, &LiveTensor> = base_ov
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
    let all_keys: Vec<TensorKey> = map_parent
        .keys()
        .chain(map_a.keys())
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

    let per_tensor: Vec<Result<Option<TensorStats>, VindexError>> = all_keys
        .into_par_iter()
        .map(|key| {
            let tp = map_parent.get(&key).copied();
            let ta = map_a.get(&key).copied();
            let tb = map_b.get(&key).copied();
            let same_a = match (ta, tp) {
                (Some(a), Some(p)) => a.sha256 == p.sha256,
                (None, None) => true,
                _ => false,
            };
            let same_b = match (tb, tp) {
                (Some(b), Some(p)) => b.sha256 == p.sha256,
                (None, None) => true,
                _ => false,
            };
            if same_a && same_b {
                return Ok(None);
            }
            let loc = catalog.locations.get(&key).ok_or_else(|| {
                VindexError::Parse(format!("missing base tensor `{}/{}`", key.0, key.1))
            })?;
            let base = load_base_f32(loc, &seg_mmaps, &key.1)?;
            let dp = if tp.is_some() {
                Some(delta_f64_vec(&base, tp.map(|t| t.bytes.as_ref())))
            } else {
                None
            };
            let mut da = delta_f64_vec(&base, ta.map(|t| t.bytes.as_ref()));
            let mut db = delta_f64_vec(&base, tb.map(|t| t.bytes.as_ref()));
            if let Some(ref pvec) = dp {
                for i in 0..base.len() {
                    da[i] -= pvec[i];
                    db[i] -= pvec[i];
                }
            }
            let (mut dot, mut sq_a, mut sq_b) = (0.0f64, 0.0f64, 0.0f64);
            for (&a, &b) in da.iter().zip(&db) {
                dot += a * b;
                sq_a += a * a;
                sq_b += b * b;
            }
            let norm_a = sq_a.sqrt();
            let norm_b = sq_b.sqrt();
            if norm_a < 1e-12 && norm_b < 1e-12 {
                return Ok(None);
            }
            let cosine = if norm_a > 1e-12 && norm_b > 1e-12 {
                (dot / (norm_a * norm_b)).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let (layer, role) = roles
                .get(&key)
                .cloned()
                .unwrap_or((None, "other".to_string()));
            let shape = ta.or(tb).or(tp).map(|t| t.shape.as_slice()).unwrap_or(&[]);
            let spec_a = spectral_norm_2d(&da, shape, norm_a, 6);
            let spec_b = spectral_norm_2d(&db, shape, norm_b, 6);
            let spectral_ratio_a = if norm_a > 1e-12 {
                (spec_a / norm_a).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let spectral_ratio_b = if norm_b > 1e-12 {
                (spec_b / norm_b).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let effective_rank_a = if spec_a > 1e-12 {
                let r = norm_a / spec_a;
                r * r
            } else {
                0.0
            };
            let effective_rank_b = if spec_b > 1e-12 {
                let r = norm_b / spec_b;
                r * r
            } else {
                0.0
            };
            let tensor_row = TensorInterference {
                tensor: key.1.clone(),
                layer,
                role,
                norm_a,
                norm_b,
                cosine,
                impact: cosine.abs() * norm_a.min(norm_b),
                classification: classify_cosine(cosine, norm_a, norm_b),
                spectral_norm_a: spec_a,
                spectral_norm_b: spec_b,
                spectral_ratio_a,
                spectral_ratio_b,
                effective_rank_a,
                effective_rank_b,
            };

            let mut head_rows = Vec::new();
            if let Some(layout) = head_layouts.get(&key) {
                let expected = layout.num_heads.saturating_mul(layout.head_dim);
                let shape_ok = shape.len() == 2
                    && shape[0].saturating_mul(shape[1]) == da.len()
                    && shape[0].saturating_mul(shape[1]) == db.len()
                    && ((layout.row_sliced && shape[0] >= expected)
                        || (!layout.row_sliced && shape[1] >= expected));
                if shape_ok {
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
            Ok(Some(TensorStats {
                dot,
                sq_a,
                sq_b,
                shared: norm_a > 1e-12 && norm_b > 1e-12,
                tensor_row,
                head_rows,
            }))
        })
        .collect();

    let (mut total_dot, mut total_sq_a, mut total_sq_b, mut shared_tensors) = (0.0, 0.0, 0.0, 0);
    let mut tensor_interference = Vec::new();
    let mut head_interference = Vec::new();
    #[derive(Default)]
    struct LayerInterAcc {
        dot: f64,
        sq_a: f64,
        sq_b: f64,
        attn_sq_a: f64,
        attn_sq_b: f64,
        ffn_sq_a: f64,
        ffn_sq_b: f64,
        max_spec_a: f64,
        max_spec_b: f64,
        max_ratio_a: f64,
        max_ratio_b: f64,
    }
    let mut layer_acc: BTreeMap<usize, LayerInterAcc> = BTreeMap::new();
    for res in per_tensor {
        let Some(st) = res? else {
            continue;
        };
        total_dot += st.dot;
        total_sq_a += st.sq_a;
        total_sq_b += st.sq_b;
        if st.shared {
            shared_tensors += 1;
        }
        if let Some(l) = st.tensor_row.layer {
            let e = layer_acc.entry(l).or_default();
            e.dot += st.dot;
            e.sq_a += st.sq_a;
            e.sq_b += st.sq_b;
            match st.tensor_row.role.as_str() {
                "q_proj" | "k_proj" | "v_proj" | "o_proj" | "gate_proj" | "in_proj"
                | "conv_weight" | "out_proj" | "q_norm" | "k_norm" | "q_bias" | "k_bias"
                | "v_bias" | "o_bias" | "attn_sinks" | "in_proj_bias" | "conv_bias"
                | "out_proj_bias" => {
                    e.attn_sq_a += st.sq_a;
                    e.attn_sq_b += st.sq_b;
                }
                "ffn_up" | "ffn_gate" | "ffn_down" | "ffn_router" => {
                    e.ffn_sq_a += st.sq_a;
                    e.ffn_sq_b += st.sq_b;
                }
                _ => {}
            }
            e.max_spec_a = e.max_spec_a.max(st.tensor_row.spectral_norm_a);
            e.max_spec_b = e.max_spec_b.max(st.tensor_row.spectral_norm_b);
            e.max_ratio_a = e.max_ratio_a.max(st.tensor_row.spectral_ratio_a);
            e.max_ratio_b = e.max_ratio_b.max(st.tensor_row.spectral_ratio_b);
        }
        tensor_interference.push(st.tensor_row);
        head_interference.extend(st.head_rows);
    }

    let mut per_layer_summary = BTreeMap::new();
    for (l, acc) in layer_acc {
        let na = acc.sq_a.sqrt();
        let nb = acc.sq_b.sqrt();
        let lcos = if na > 1e-12 && nb > 1e-12 {
            (acc.dot / (na * nb)).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let (slerp_omega_deg, slerp_inv_sin_omega) = if na > 1e-9 && nb > 1e-9 {
            let omega = lcos.acos();
            let s = omega.sin();
            (
                Some(omega.to_degrees()),
                (s > 1e-4).then(|| (1.0 / s).min(1e6)),
            )
        } else {
            (None, None)
        };
        per_layer_summary.insert(
            l,
            LayerInterferenceSummary {
                layer: l,
                norm_a: na,
                norm_b: nb,
                cosine: lcos,
                attn_norm_a: acc.attn_sq_a.sqrt(),
                attn_norm_b: acc.attn_sq_b.sqrt(),
                ffn_norm_a: acc.ffn_sq_a.sqrt(),
                ffn_norm_b: acc.ffn_sq_b.sqrt(),
                max_spectral_norm_a: acc.max_spec_a,
                max_spectral_norm_b: acc.max_spec_b,
                max_spectral_ratio_a: acc.max_ratio_a,
                max_spectral_ratio_b: acc.max_ratio_b,
                slerp_omega_deg,
                slerp_inv_sin_omega,
            },
        );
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
        if h.matrix == "q_proj" || h.matrix == "o_proj" || h.matrix == "gate_proj" {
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
        base_overlay: base_ov.map(|o| o.source.clone()),
        overlay_a: ov_a.source.clone(),
        overlay_b: ov_b.source.clone(),
        global_norm_a,
        global_norm_b,
        global_cosine,
        shared_tensors,
        destructive_heads,
        orthogonal_heads,
        constructive_heads,
        per_layer_summary,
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
