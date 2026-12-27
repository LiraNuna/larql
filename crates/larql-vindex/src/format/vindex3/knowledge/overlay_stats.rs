//! Built-in integrity audit statistics computed on mounted external weight overlays:
//! total Frobenius norm `||ΔW||_F`, per-layer total / attention / FFN Frobenius norms,
//! per-tensor Frobenius norms, per-head and per-KV-group attention projection delta norms
//! (derived strictly from `ComponentOpPlan`), absolute (`|gamma| < 1e-3`) and relative
//! (`|gamma| < max(1e-3, 0.10 * median(|gamma|))`) sandwich post-norm ballast-row drift.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::external_overlay::ExternalWeightOverlay;
use super::external_overlay_io::{build_catalog, raw_to_f32_vec, PlanTensorCatalog};
use super::live_weights::LiveTensor;
use super::overlay_stats_math::{
    accumulate_sq, bf16_to_f64, check_bf16_ballast_rows, check_f32_ballast_rows,
    compute_bf16_attn_slices, compute_f32_attn_slices, find_ballast_rows, AttnSliceRole,
    SliceSqResult,
};
use crate::error::VindexError;
use crate::format::vindex3::opplan::exec::backend::MatrixClass;
use crate::format::vindex3::opplan::planned::Operation;
use crate::format::vindex3::opplan::{ComponentOpPlan, LayerAttention, LayerFfn};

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
    /// Per-layer attention/mixer Frobenius norm (`||ΔAttn||_F`, covering softmax or ShortConv).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_layer_attn_frob: BTreeMap<usize, f64>,
    /// Per-layer FFN Frobenius norm (`||ΔFFN||_F`, covering dense/hybrid/routed FFN weights).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_layer_ffn_frob: BTreeMap<usize, f64>,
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
enum LayerSubmodule {
    Attn(usize),
    Ffn(usize),
}

struct TensorAuditOutcome {
    tensor_name: String,
    layer: Option<usize>,
    submodule: Option<LayerSubmodule>,
    sum_sq: f64,
    max_abs_drift: f64,
    abs_checked: usize,
    max_rel_drift: f64,
    rel_checked: usize,
    attn_slice: Option<SliceSqResult>,
}

struct PlanAuditMeta {
    tensor_layer: BTreeMap<(String, String), usize>,
    tensor_submodule: BTreeMap<(String, String), LayerSubmodule>,
    abs_ballast_by_tensor: BTreeMap<(String, String), Vec<usize>>,
    rel_ballast_by_tensor: BTreeMap<(String, String), Vec<usize>>,
    attn_role_by_tensor: BTreeMap<(String, String), AttnSliceRole>,
    attn_geom: BTreeMap<usize, (usize, usize, usize, bool)>,
    total_rel_ballast_rows: usize,
}

impl PlanAuditMeta {
    fn build(
        plan: &ComponentOpPlan,
        catalog: &PlanTensorCatalog,
        seg_mmaps: &BTreeMap<PathBuf, memmap2::Mmap>,
    ) -> Self {
        let mut tensor_layer: BTreeMap<(String, String), usize> = BTreeMap::new();
        let mut tensor_submodule: BTreeMap<(String, String), LayerSubmodule> = BTreeMap::new();
        for planned in plan.planned_operands() {
            let Some(l) = planned.layer else { continue };
            let key = (planned.operand.object, planned.operand.tensor);
            tensor_layer.insert(key.clone(), l);
            match planned.operation {
                Operation::Project(MatrixClass::AttentionProjection) => {
                    tensor_submodule.insert(key, LayerSubmodule::Attn(l));
                }
                Operation::Project(MatrixClass::FfnProjection)
                | Operation::ExpertBankSlice
                | Operation::ExpertProject { .. } => {
                    tensor_submodule.insert(key, LayerSubmodule::Ffn(l));
                }
                _ => {}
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
                    for op in [&attn.q, &attn.k, &attn.v, &attn.o] {
                        let k = (op.object.clone(), op.tensor.clone());
                        tensor_layer.insert(k.clone(), l);
                        tensor_submodule.insert(k, LayerSubmodule::Attn(l));
                    }
                    if let Some(gate) = &attn.output_gate {
                        let k = (
                            gate.projection.object.clone(),
                            gate.projection.tensor.clone(),
                        );
                        tensor_layer.insert(k.clone(), l);
                        tensor_submodule.insert(k, LayerSubmodule::Attn(l));
                    }
                    if let Some(qk) = &attn.qk_norm {
                        for op in [&qk.q, &qk.k] {
                            let k = (op.object.clone(), op.tensor.clone());
                            tensor_layer.insert(k.clone(), l);
                            tensor_submodule.insert(k, LayerSubmodule::Attn(l));
                        }
                    }
                    for op in [&attn.q_bias, &attn.k_bias, &attn.v_bias, &attn.o_bias]
                        .into_iter()
                        .flatten()
                    {
                        let k = (op.object.clone(), op.tensor.clone());
                        tensor_layer.insert(k.clone(), l);
                        tensor_submodule.insert(k, LayerSubmodule::Attn(l));
                    }
                    if let Some(s) = &attn.sinks {
                        let k = (s.logits.object.clone(), s.logits.tensor.clone());
                        tensor_layer.insert(k.clone(), l);
                        tensor_submodule.insert(k, LayerSubmodule::Attn(l));
                    }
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
                LayerAttention::ShortConv(sc) => {
                    for op in [&sc.in_proj, &sc.conv_weight, &sc.out_proj] {
                        let k = (op.object.clone(), op.tensor.clone());
                        tensor_layer.insert(k.clone(), l);
                        tensor_submodule.insert(k, LayerSubmodule::Attn(l));
                    }
                    for op in [&sc.in_proj_bias, &sc.conv_bias, &sc.out_proj_bias]
                        .into_iter()
                        .flatten()
                    {
                        let k = (op.object.clone(), op.tensor.clone());
                        tensor_layer.insert(k.clone(), l);
                        tensor_submodule.insert(k, LayerSubmodule::Attn(l));
                    }
                }
                _ => {}
            }
            if let Some(ffn) = &lp.ffn {
                let mut register_routed_glue = |r: &crate::format::vindex3::opplan::RoutedFfnOp| {
                    let mut reg = |op: &crate::format::vindex3::opplan::OperandRef| {
                        let k = (op.object.clone(), op.tensor.clone());
                        tensor_layer.insert(k.clone(), l);
                        tensor_submodule.insert(k, LayerSubmodule::Ffn(l));
                    };
                    reg(&r.router);
                    for op in [&r.router_bias, &r.router_scale, &r.router_per_expert_scale]
                        .into_iter()
                        .flatten()
                    {
                        reg(op);
                    }
                    if let crate::format::vindex3::opplan::ExpertBank::Packed { gate_up, down } =
                        &r.bank
                    {
                        for p in [gate_up.as_ref(), down.as_ref()] {
                            reg(&p.weights);
                            if let Some(s) = &p.scales {
                                reg(s);
                            }
                            if let Some(b) = &p.bias {
                                reg(b);
                            }
                        }
                    }
                    if let Some(sh) = &r.shared {
                        for op in [&sh.gate, &sh.up, &sh.down] {
                            reg(op);
                        }
                        if let Some(bg) = &sh.branch_gate {
                            reg(&bg.weight);
                        }
                    }
                    if let Some(lat) = &r.latent {
                        reg(&lat.down);
                        reg(&lat.up);
                        if let Some(n) = &lat.norm {
                            reg(&n.weight);
                        }
                    }
                };
                match ffn {
                    LayerFfn::Dense(_) => {}
                    LayerFfn::Hybrid(h) => register_routed_glue(&h.routed),
                    LayerFfn::Routed(r) => register_routed_glue(r),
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

        Self {
            tensor_layer,
            tensor_submodule,
            abs_ballast_by_tensor,
            rel_ballast_by_tensor,
            attn_role_by_tensor,
            attn_geom,
            total_rel_ballast_rows,
        }
    }

    fn audit_bf16_pair(
        &self,
        key: &(String, String),
        shape: &[usize],
        ref_raw: &[u8],
        cand_raw: &[u8],
    ) -> TensorAuditOutcome {
        let layer = self.tensor_layer.get(key).copied();
        let submodule = self.tensor_submodule.get(key).copied();
        let abs_rows = self.abs_ballast_by_tensor.get(key);
        let rel_rows = self.rel_ballast_by_tensor.get(key);
        let attn_role = self.attn_role_by_tensor.get(key).copied();
        let cols_2d = (shape.len() == 2).then_some((shape[0], shape[1]));

        let mut sum_sq = 0.0f64;
        for (bc, cc) in ref_raw.chunks_exact(2).zip(cand_raw.chunks_exact(2)) {
            if bc == cc {
                continue;
            }
            let d = bf16_to_f64(cc[0], cc[1]) - bf16_to_f64(bc[0], bc[1]);
            sum_sq += d * d;
        }
        let (max_abs_drift, abs_checked) =
            check_bf16_ballast_rows(ref_raw, cand_raw, abs_rows, cols_2d);
        let (max_rel_drift, rel_checked) =
            check_bf16_ballast_rows(ref_raw, cand_raw, rel_rows, cols_2d);
        let attn_slice = attn_role
            .zip(cols_2d)
            .and_then(|(role, sh)| compute_bf16_attn_slices(ref_raw, cand_raw, role, sh));
        TensorAuditOutcome {
            tensor_name: key.1.clone(),
            layer,
            submodule,
            sum_sq,
            max_abs_drift,
            abs_checked,
            max_rel_drift,
            rel_checked,
            attn_slice,
        }
    }

    fn audit_f32_pair(
        &self,
        key: &(String, String),
        shape: &[usize],
        ref_f32: &[f32],
        cand_f32: &[f32],
    ) -> TensorAuditOutcome {
        let layer = self.tensor_layer.get(key).copied();
        let submodule = self.tensor_submodule.get(key).copied();
        let abs_rows = self.abs_ballast_by_tensor.get(key);
        let rel_rows = self.rel_ballast_by_tensor.get(key);
        let attn_role = self.attn_role_by_tensor.get(key).copied();
        let cols_2d = (shape.len() == 2).then_some((shape[0], shape[1]));

        let sum_sq: f64 = ref_f32
            .iter()
            .zip(cand_f32)
            .map(|(&b, &c)| {
                let d = (c as f64) - (b as f64);
                d * d
            })
            .sum();
        let (max_abs_drift, abs_checked) =
            check_f32_ballast_rows(ref_f32, cand_f32, abs_rows, cols_2d);
        let (max_rel_drift, rel_checked) =
            check_f32_ballast_rows(ref_f32, cand_f32, rel_rows, cols_2d);
        let attn_slice = attn_role
            .zip(cols_2d)
            .and_then(|(role, sh)| compute_f32_attn_slices(ref_f32, cand_f32, role, sh));
        TensorAuditOutcome {
            tensor_name: key.1.clone(),
            layer,
            submodule,
            sum_sq,
            max_abs_drift,
            abs_checked,
            max_rel_drift,
            rel_checked,
            attn_slice,
        }
    }

    fn audit_against_base(
        &self,
        key: &(String, String),
        t: &LiveTensor,
        catalog: &PlanTensorCatalog,
        seg_mmaps: &BTreeMap<PathBuf, memmap2::Mmap>,
    ) -> TensorAuditOutcome {
        let layer = self.tensor_layer.get(key).copied();
        let submodule = self.tensor_submodule.get(key).copied();
        let empty = || TensorAuditOutcome {
            tensor_name: t.tensor.clone(),
            layer,
            submodule,
            sum_sq: 0.0,
            max_abs_drift: 0.0,
            abs_checked: 0,
            max_rel_drift: 0.0,
            rel_checked: 0,
            attn_slice: None,
        };
        let Some(loc) = catalog.locations.get(key) else {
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
        if loc.dtype == "BF16" && base_raw.len() == t.bytes.len() {
            return self.audit_bf16_pair(key, &t.shape, base_raw, &t.bytes);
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
        self.audit_f32_pair(key, &t.shape, &base_f32, &cand_f32)
    }

    fn aggregate(&self, outcomes: Vec<TensorAuditOutcome>) -> OverlayIntegrityStats {
        let mut total_sq = 0.0f64;
        let mut layer_sq: BTreeMap<usize, f64> = BTreeMap::new();
        let mut attn_frob_sq: BTreeMap<usize, f64> = BTreeMap::new();
        let mut ffn_frob_sq: BTreeMap<usize, f64> = BTreeMap::new();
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
            match out.submodule {
                Some(LayerSubmodule::Attn(l)) => {
                    *attn_frob_sq.entry(l).or_insert(0.0) += out.sum_sq;
                }
                Some(LayerSubmodule::Ffn(l)) => {
                    *ffn_frob_sq.entry(l).or_insert(0.0) += out.sum_sq;
                }
                None => {}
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
                if let Some(&(nq, nkv, _, has_gate)) = self.attn_geom.get(&l) {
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
            let Some(&(nq, nkv, hd, has_gate)) = self.attn_geom.get(&l) else {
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
            per_layer_norms: layer_sq
                .into_iter()
                .filter(|(_, sq)| *sq > 0.0)
                .map(|(l, sq)| (l, sq.sqrt()))
                .collect(),
            per_layer_attn_frob: attn_frob_sq
                .into_iter()
                .filter(|(_, sq)| *sq > 0.0)
                .map(|(l, sq)| (l, sq.sqrt()))
                .collect(),
            per_layer_ffn_frob: ffn_frob_sq
                .into_iter()
                .filter(|(_, sq)| *sq > 0.0)
                .map(|(l, sq)| (l, sq.sqrt()))
                .collect(),
            per_tensor_norms,
            per_layer_attn_norms,
            max_ballast_drift,
            ballast_rows_checked,
            max_rel_ballast_drift,
            rel_ballast_rows_checked,
            total_rel_ballast_rows: self.total_rel_ballast_rows,
        }
    }
}

pub(super) fn compute_overlay_integrity_stats(
    plan: &ComponentOpPlan,
    catalog: &PlanTensorCatalog,
    seg_mmaps: &BTreeMap<PathBuf, memmap2::Mmap>,
    tensors: &[LiveTensor],
) -> OverlayIntegrityStats {
    let meta = PlanAuditMeta::build(plan, catalog, seg_mmaps);
    if tensors.is_empty() {
        return OverlayIntegrityStats {
            total_rel_ballast_rows: meta.total_rel_ballast_rows,
            ..OverlayIntegrityStats::default()
        };
    }
    let outcomes: Vec<TensorAuditOutcome> = tensors
        .par_iter()
        .map(|t| {
            let key = (t.object.clone(), t.tensor.clone());
            meta.audit_against_base(&key, t, catalog, seg_mmaps)
        })
        .collect();
    meta.aggregate(outcomes)
}

/// Compute [`OverlayIntegrityStats`] measuring incremental deltas `W_cand - W_baseline`
/// (per-layer total/attn/FFN Frobenius norms, per-head/KV attention norms, per-tensor norms,
/// and sandwich post-norm ballast drift relative to `baseline`, or canonical Base when `None`).
/// Also returns the `(object, tensor)` keys of every tensor that actually differs from `baseline`.
pub fn compute_relative_overlay_integrity_stats(
    container: &Path,
    plan: &ComponentOpPlan,
    cand: Option<&ExternalWeightOverlay>,
    baseline: Option<&ExternalWeightOverlay>,
) -> Result<(OverlayIntegrityStats, Vec<(String, String)>), VindexError> {
    if baseline.is_none() {
        return match cand {
            Some(c) => {
                let keys: Vec<(String, String)> = c
                    .tensors()
                    .iter()
                    .map(|t| (t.object.clone(), t.tensor.clone()))
                    .collect();
                Ok((c.integrity.clone(), keys))
            }
            None => Ok((OverlayIntegrityStats::default(), Vec::new())),
        };
    }
    let base_ov = baseline.expect("checked is_some");
    let catalog = build_catalog(container, plan)?;
    let mut seg_mmaps: BTreeMap<PathBuf, memmap2::Mmap> = BTreeMap::new();
    for loc in catalog.locations.values() {
        if !seg_mmaps.contains_key(&loc.segment_path) {
            let f = File::open(&loc.segment_path)?;
            let mm = unsafe { memmap2::Mmap::map(&f)? };
            seg_mmaps.insert(loc.segment_path.clone(), mm);
        }
    }
    let meta = PlanAuditMeta::build(plan, &catalog, &seg_mmaps);

    let cand_map: BTreeMap<(String, String), &LiveTensor> = cand
        .map(|c| {
            c.tensors()
                .iter()
                .map(|t| ((t.object.clone(), t.tensor.clone()), t))
                .collect()
        })
        .unwrap_or_default();
    let base_map: BTreeMap<(String, String), &LiveTensor> = base_ov
        .tensors()
        .iter()
        .map(|t| ((t.object.clone(), t.tensor.clone()), t))
        .collect();
    let all_keys: Vec<(String, String)> = cand_map
        .keys()
        .chain(base_map.keys())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    if all_keys.is_empty() {
        return Ok((
            OverlayIntegrityStats {
                total_rel_ballast_rows: meta.total_rel_ballast_rows,
                ..OverlayIntegrityStats::default()
            },
            Vec::new(),
        ));
    }

    let pairs: Vec<Option<((String, String), TensorAuditOutcome)>> = all_keys
        .into_par_iter()
        .map(
            |key| match (cand_map.get(&key).copied(), base_map.get(&key).copied()) {
                (Some(ct), Some(bt)) => {
                    if ct.sha256 == bt.sha256 && ct.bytes.len() == bt.bytes.len() {
                        return None;
                    }
                    let out = meta.audit_bf16_pair(&key, &ct.shape, &bt.bytes, &ct.bytes);
                    Some((key, out))
                }
                (Some(ct), None) => {
                    let out = meta.audit_against_base(&key, ct, &catalog, &seg_mmaps);
                    Some((key, out))
                }
                (None, Some(bt)) => {
                    // Candidate reverted to canonical Base; `|W_base - W_ref| == |W_ref - W_base|`.
                    let out = meta.audit_against_base(&key, bt, &catalog, &seg_mmaps);
                    Some((key, out))
                }
                (None, None) => None,
            },
        )
        .collect();

    let mut diff_keys = Vec::new();
    let mut outcomes = Vec::new();
    for item in pairs.into_iter().flatten() {
        diff_keys.push(item.0);
        outcomes.push(item.1);
    }
    Ok((meta.aggregate(outcomes), diff_keys))
}
