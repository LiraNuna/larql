//! Model-agnostic `ASSERT FROZEN` invariant verifier over mounted external overlays.
//!
//! Derives every structural role (layers, embeddings, norms, ShortConv mixers, attention
//! sublayers, FFN sublayers, query heads, KV groups, and sandwich post-norm relative ballast)
//! directly from [`ComponentOpPlan`] and [`OverlayIntegrityStats`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::external_overlay::ExternalWeightOverlay;
use super::overlay_stats::{compute_relative_overlay_integrity_stats, OverlayIntegrityStats};
use crate::error::VindexError;
use crate::format::vindex3::opplan::{ComponentOpPlan, LayerAttention, LayerFfn};

/// Baseline against which `ASSERT FROZEN` checks parameter immutability.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrozenCompareAgainst {
    /// Untouched canonical Base container (default).
    #[default]
    Base,
    /// Mounted lightweight `set_resume_overlay` parent checkpoint (catches incremental drift
    /// on Gen-4 / L06..L11-unlocked parents without false-triggering on pre-existing deltas).
    #[serde(alias = "resume")]
    ResumeRef,
    /// Mounted `set_ref_overlay` reference checkpoint.
    Ref,
}

/// Declarative freeze specification verified against the active external weight overlay.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FrozenSpec {
    /// Whole layer indices whose parameters (norms, attention/mixer, FFN) must remain unchanged.
    #[serde(default)]
    pub layers: Vec<usize>,
    /// Assert embedding table (and output head projection) remain unchanged.
    #[serde(default)]
    pub embeddings: bool,
    /// Assert all normalization weights (final, pre/post attention, pre/post FFN, QK norms, scales) remain unchanged.
    #[serde(default)]
    pub norms: bool,
    /// Assert all `ShortConv` mixer tensors (`in_proj`, `conv_weight`, `out_proj`, biases) remain unchanged.
    #[serde(default)]
    pub short_conv: bool,
    /// Specific layer indices whose attention/mixer sublayer must remain unchanged.
    #[serde(default)]
    pub attn_layers: Vec<usize>,
    /// Specific layer indices whose FFN sublayer must remain unchanged.
    #[serde(default)]
    pub ffn_layers: Vec<usize>,
    /// Specific `(layer, q_head)` attention heads whose `q_proj`/`o_proj`/`gate_proj` slices must remain unchanged.
    #[serde(default)]
    pub heads: Vec<(usize, usize)>,
    /// Specific `(layer, kv_group)` attention KV groups whose `k_proj`/`v_proj` slices must remain unchanged.
    #[serde(default)]
    pub kv_groups: Vec<(usize, usize)>,
    /// Specific tensor names (exact or suffix match) that must remain unchanged.
    #[serde(default)]
    pub tensors: Vec<String>,
    /// Assert zero relative-ballast drift across sandwich post-norms (`|gamma| < max(1e-3, 0.10*median)`).
    #[serde(default)]
    pub ballast: bool,
    /// Maximum allowed delta norm / elementwise ballast drift (default `0.0`: exact bit-identity).
    #[serde(default)]
    pub tol: f64,
    /// Baseline to compare against (`"base"` default, `"resume_ref"`, or `"ref"`).
    #[serde(default)]
    pub against: FrozenCompareAgainst,
}

/// One detected violation of a [`FrozenSpec`] rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrozenViolation {
    pub category: String,
    pub target: String,
    pub delta_norm: f64,
    pub tol: f64,
}

/// Structured report returned by [`check_frozen_invariants`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssertFrozenReport {
    pub ok: bool,
    pub tol: f64,
    #[serde(default)]
    pub against: FrozenCompareAgainst,
    pub violations: Vec<FrozenViolation>,
    pub checked_tensors: usize,
    pub max_rel_ballast_drift: f64,
    pub rel_ballast_rows_checked: usize,
}

/// Verify `spec` against `overlay` relative to canonical Base (when `None`, Base has zero
/// modifications so every valid spec passes after validating layer/head/KV bounds against `plan`).
pub fn check_frozen_invariants(
    plan: &ComponentOpPlan,
    overlay: Option<&ExternalWeightOverlay>,
    spec: &FrozenSpec,
) -> Result<AssertFrozenReport, VindexError> {
    let Some(ov) = overlay else {
        validate_frozen_spec(plan, spec)?;
        return Ok(AssertFrozenReport {
            ok: true,
            tol: spec.tol,
            against: spec.against,
            violations: Vec::new(),
            checked_tensors: 0,
            max_rel_ballast_drift: 0.0,
            rel_ballast_rows_checked: 0,
        });
    };
    let keys: Vec<(String, String)> = ov
        .tensors()
        .iter()
        .map(|t| (t.object.clone(), t.tensor.clone()))
        .collect();
    check_frozen_invariants_from_stats(plan, &ov.integrity, &keys, spec)
}

/// Verify `spec` on `cand` relative to an explicit `baseline` overlay (or canonical Base when
/// `baseline == None`), returning both the [`AssertFrozenReport`] and the computed relative
/// [`OverlayIntegrityStats`] so mount telemetry can reuse the incremental norms with zero extra I/O.
pub fn check_frozen_invariants_against(
    container: &Path,
    plan: &ComponentOpPlan,
    cand: Option<&ExternalWeightOverlay>,
    baseline: Option<&ExternalWeightOverlay>,
    spec: &FrozenSpec,
) -> Result<(AssertFrozenReport, OverlayIntegrityStats), VindexError> {
    validate_frozen_spec(plan, spec)?;
    let (stats, diff_keys) =
        compute_relative_overlay_integrity_stats(container, plan, cand, baseline)?;
    let report = check_frozen_invariants_from_stats(plan, &stats, &diff_keys, spec)?;
    Ok((report, stats))
}

fn validate_frozen_spec(plan: &ComponentOpPlan, spec: &FrozenSpec) -> Result<(), VindexError> {
    if !spec.tol.is_finite() || spec.tol < 0.0 {
        return Err(VindexError::Parse(format!(
            "ASSERT FROZEN: tol must be a finite non-negative number, got {}",
            spec.tol
        )));
    }
    let num_layers = plan.layers.len();
    for &l in spec
        .layers
        .iter()
        .chain(&spec.attn_layers)
        .chain(&spec.ffn_layers)
    {
        if l >= num_layers {
            return Err(VindexError::Parse(format!(
                "ASSERT FROZEN: layer {l} out of range (model has 0..{num_layers})"
            )));
        }
    }
    for &(l, h) in &spec.heads {
        if l >= num_layers {
            return Err(VindexError::Parse(format!(
                "ASSERT FROZEN: head L{l:02}.H{h:02} layer out of range (0..{num_layers})"
            )));
        }
        let Some(attn) = plan.layers[l].attention.softmax() else {
            return Err(VindexError::Parse(format!(
                "ASSERT FROZEN: head L{l:02}.H{h:02} targets non-softmax layer {l}"
            )));
        };
        if h >= attn.num_q_heads {
            return Err(VindexError::Parse(format!(
                "ASSERT FROZEN: head L{l:02}.H{h:02} out of range (layer {l} has {} Q heads)",
                attn.num_q_heads
            )));
        }
    }
    for &(l, kv) in &spec.kv_groups {
        if l >= num_layers {
            return Err(VindexError::Parse(format!(
                "ASSERT FROZEN: KV group L{l:02}.KV{kv} layer out of range (0..{num_layers})"
            )));
        }
        let Some(attn) = plan.layers[l].attention.softmax() else {
            return Err(VindexError::Parse(format!(
                "ASSERT FROZEN: KV group L{l:02}.KV{kv} targets non-softmax layer {l}"
            )));
        };
        if kv >= attn.num_kv_heads {
            return Err(VindexError::Parse(format!(
                "ASSERT FROZEN: KV group L{l:02}.KV{kv} out of range (layer {l} has {} KV heads)",
                attn.num_kv_heads
            )));
        }
    }
    Ok(())
}

/// Verify `spec` against precomputed [`OverlayIntegrityStats`] and modified `(object, tensor)` keys.
pub fn check_frozen_invariants_from_stats(
    plan: &ComponentOpPlan,
    stats: &OverlayIntegrityStats,
    modified_keys: &[(String, String)],
    spec: &FrozenSpec,
) -> Result<AssertFrozenReport, VindexError> {
    validate_frozen_spec(plan, spec)?;
    if modified_keys.is_empty() {
        return Ok(AssertFrozenReport {
            ok: true,
            tol: spec.tol,
            against: spec.against,
            violations: Vec::new(),
            checked_tensors: 0,
            max_rel_ballast_drift: stats.max_rel_ballast_drift,
            rel_ballast_rows_checked: stats.rel_ballast_rows_checked,
        });
    }

    // Build structural role tables strictly from `ComponentOpPlan`.
    let mut embedding_keys: BTreeSet<(String, String)> = BTreeSet::new();
    let mut norm_keys: BTreeSet<(String, String)> = BTreeSet::new();
    let mut short_conv_keys: BTreeSet<(String, String)> = BTreeSet::new();
    let mut attn_keys: BTreeMap<usize, BTreeSet<(String, String)>> = BTreeMap::new();
    let mut ffn_keys: BTreeMap<usize, BTreeSet<(String, String)>> = BTreeMap::new();
    let mut tensor_layer: BTreeMap<(String, String), usize> = BTreeMap::new();

    if let Some(emb) = &plan.embedding {
        embedding_keys.insert((emb.table.object.clone(), emb.table.tensor.clone()));
    }
    if let Some(out) = &plan.output {
        embedding_keys.insert((out.projection.object.clone(), out.projection.tensor.clone()));
    }
    if let Some(norm) = &plan.final_norm {
        norm_keys.insert((norm.weight.object.clone(), norm.weight.tensor.clone()));
    }
    for planned in plan.planned_operands() {
        if let Some(l) = planned.layer {
            tensor_layer.insert((planned.operand.object, planned.operand.tensor), l);
        }
    }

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
            let k = (norm.weight.object.clone(), norm.weight.tensor.clone());
            norm_keys.insert(k.clone());
            tensor_layer.insert(k, l);
        }
        if let Some(s) = &lp.layer_scale {
            let k = (s.object.clone(), s.tensor.clone());
            norm_keys.insert(k.clone());
            tensor_layer.insert(k, l);
        }

        let aset = attn_keys.entry(l).or_default();
        match &lp.attention {
            LayerAttention::Softmax(a) => {
                for op in [&a.q, &a.k, &a.v, &a.o] {
                    let k = (op.object.clone(), op.tensor.clone());
                    tensor_layer.insert(k.clone(), l);
                    aset.insert(k);
                }
                if let Some(g) = &a.output_gate {
                    let k = (g.projection.object.clone(), g.projection.tensor.clone());
                    tensor_layer.insert(k.clone(), l);
                    aset.insert(k);
                }
                if let Some(qk) = &a.qk_norm {
                    for op in [&qk.q, &qk.k] {
                        let k = (op.object.clone(), op.tensor.clone());
                        tensor_layer.insert(k.clone(), l);
                        norm_keys.insert(k.clone());
                        aset.insert(k);
                    }
                }
                for op in [&a.q_bias, &a.k_bias, &a.v_bias, &a.o_bias]
                    .into_iter()
                    .flatten()
                {
                    let k = (op.object.clone(), op.tensor.clone());
                    tensor_layer.insert(k.clone(), l);
                    aset.insert(k);
                }
                if let Some(s) = &a.sinks {
                    let k = (s.logits.object.clone(), s.logits.tensor.clone());
                    tensor_layer.insert(k.clone(), l);
                    aset.insert(k);
                }
            }
            LayerAttention::ShortConv(sc) => {
                for op in [&sc.in_proj, &sc.conv_weight, &sc.out_proj] {
                    let k = (op.object.clone(), op.tensor.clone());
                    tensor_layer.insert(k.clone(), l);
                    short_conv_keys.insert(k.clone());
                    aset.insert(k);
                }
                for op in [&sc.in_proj_bias, &sc.conv_bias, &sc.out_proj_bias]
                    .into_iter()
                    .flatten()
                {
                    let k = (op.object.clone(), op.tensor.clone());
                    tensor_layer.insert(k.clone(), l);
                    short_conv_keys.insert(k.clone());
                    aset.insert(k);
                }
            }
            _ => {}
        }

        let fset = ffn_keys.entry(l).or_default();
        if let Some(ffn) = &lp.ffn {
            let mut add_dense = |dense: &crate::format::vindex3::opplan::FfnOp| {
                for op in [&dense.up, &dense.down] {
                    let k = (op.object.clone(), op.tensor.clone());
                    tensor_layer.insert(k.clone(), l);
                    fset.insert(k);
                }
                if let Some(g) = &dense.gate {
                    let k = (g.object.clone(), g.tensor.clone());
                    tensor_layer.insert(k.clone(), l);
                    fset.insert(k);
                }
            };
            match ffn {
                LayerFfn::Dense(dense) => add_dense(dense),
                LayerFfn::Hybrid(h) => {
                    add_dense(&h.dense);
                    let k = (
                        h.routed.router.object.clone(),
                        h.routed.router.tensor.clone(),
                    );
                    tensor_layer.insert(k.clone(), l);
                    fset.insert(k);
                }
                LayerFfn::Routed(r) => {
                    let k = (r.router.object.clone(), r.router.tensor.clone());
                    tensor_layer.insert(k.clone(), l);
                    fset.insert(k);
                }
            }
        }
    }

    let frozen_layers: BTreeSet<usize> = spec.layers.iter().copied().collect();
    let frozen_attn: BTreeSet<usize> = spec.attn_layers.iter().copied().collect();
    let frozen_ffn: BTreeSet<usize> = spec.ffn_layers.iter().copied().collect();
    let tol = spec.tol;

    let mut violations: Vec<FrozenViolation> = Vec::new();
    let mut seen: BTreeSet<(String, String)> = BTreeSet::new();
    let mut push_violation = |cat: &str, target: String, delta_norm: f64| {
        if seen.insert((cat.to_string(), target.clone())) {
            violations.push(FrozenViolation {
                category: cat.to_string(),
                target,
                delta_norm,
                tol,
            });
        }
    };

    for (obj, tensor) in modified_keys {
        let key = (obj.clone(), tensor.clone());
        let norm = stats
            .per_tensor_norms
            .get(tensor)
            .copied()
            .unwrap_or(f64::INFINITY);
        if norm.is_finite() && norm <= tol {
            continue;
        }
        if let Some(&l) = tensor_layer.get(&key) {
            if frozen_layers.contains(&l) {
                push_violation("layer", format!("L{l:02}:{tensor}"), norm);
            }
            if frozen_attn.contains(&l) && attn_keys.get(&l).is_some_and(|s| s.contains(&key)) {
                push_violation("attn", format!("L{l:02}:{tensor}"), norm);
            }
            if frozen_ffn.contains(&l) && ffn_keys.get(&l).is_some_and(|s| s.contains(&key)) {
                push_violation("ffn", format!("L{l:02}:{tensor}"), norm);
            }
        }
        if spec.embeddings && embedding_keys.contains(&key) {
            push_violation("embedding", tensor.clone(), norm);
        }
        if spec.norms && norm_keys.contains(&key) {
            push_violation("norm", tensor.clone(), norm);
        }
        if spec.short_conv && short_conv_keys.contains(&key) {
            push_violation("short_conv", tensor.clone(), norm);
        }
        for pat in &spec.tensors {
            if tensor == pat || tensor.ends_with(pat.as_str()) {
                push_violation("tensor", tensor.clone(), norm);
            }
        }
    }

    for &(l, h) in &spec.heads {
        if let Some(an) = stats.per_layer_attn_norms.get(&l) {
            let d = an.head_total.get(h).copied().unwrap_or(f64::INFINITY);
            if !(d.is_finite() && d <= tol) {
                push_violation("head", format!("L{l:02}.H{h:02}"), d);
            }
        }
    }
    for &(l, kv) in &spec.kv_groups {
        if let Some(an) = stats.per_layer_attn_norms.get(&l) {
            let d = an.kv_total.get(kv).copied().unwrap_or(f64::INFINITY);
            if !(d.is_finite() && d <= tol) {
                push_violation("kv_group", format!("L{l:02}.KV{kv}"), d);
            }
        }
    }
    let ballast_drift = stats.max_rel_ballast_drift;
    if spec.ballast && !(ballast_drift.is_finite() && ballast_drift <= tol) {
        push_violation(
            "ballast",
            format!("rel_ballast({}r)", stats.rel_ballast_rows_checked),
            ballast_drift,
        );
    }

    Ok(AssertFrozenReport {
        ok: violations.is_empty(),
        tol,
        against: spec.against,
        violations,
        checked_tensors: modified_keys.len(),
        max_rel_ballast_drift: stats.max_rel_ballast_drift,
        rel_ballast_rows_checked: stats.rel_ballast_rows_checked,
    })
}
