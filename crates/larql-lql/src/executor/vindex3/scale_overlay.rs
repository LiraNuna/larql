//! In-RAM scalar & per-layer overlay scaling (`scale_overlay`) relative to `Ref` or `Base`.
//!
//! Enables instant `α ∈ {0.30, 0.45, 0.60, 0.75, 1.0}` sweeps in ONE hot session against a
//! RAM-cached Reference (`W_out = W_anchor + α_L * (W_cand - W_anchor)`) with zero disk I/O
//! and strict ballast preservation.

use std::collections::{BTreeMap, BTreeSet};

use larql_vindex::format::vindex3::knowledge::{
    apply_dense_deltas_to_overlay, ExternalWeightOverlay,
};
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::{ComponentOpPlan, OperandRef};
use serde::Serialize;

use crate::error::LqlError;
use crate::executor::{Backend, Session};

/// Options controlling [`Session::scale_overlay`].
#[derive(Debug, Clone)]
pub struct ScaleOverlayOptions {
    /// Global scalar multiplier `α` applied to tensors in `layers` (or all tensors if `layers` is
    /// `None` and `layer_scales` is empty).
    pub scale: f64,
    /// Optional subset of layers to scale (tensors outside `layers` keep `α = 1.0`).
    pub layers: Option<Vec<usize>>,
    /// Optional explicit per-layer multiplier map (`layer -> α_L`), overriding `scale` per layer.
    pub layer_scales: BTreeMap<usize, f64>,
    /// When `true` (default) and a `Ref` overlay is mounted via `set_ref_overlay`, scales
    /// `W_ref + α * (W_cand - W_ref)`; otherwise scales `W_base + α * (W_cand - W_base)`.
    pub relative_to_ref: bool,
    /// Optional named RAM snapshot (from `snapshot_overlay`) used as the unscaled `W_cand` source
    /// so repeated `α` sweeps don't need separate `restore_overlay` calls.
    pub source_snapshot: Option<String>,
}

impl Default for ScaleOverlayOptions {
    fn default() -> Self {
        Self {
            scale: 1.0,
            layers: None,
            layer_scales: BTreeMap::new(),
            relative_to_ref: true,
            source_snapshot: None,
        }
    }
}

/// Structured output of [`Session::scale_overlay`].
#[derive(Debug, Clone, Serialize)]
pub struct ScaleOverlayReport {
    pub scale: f64,
    pub relative_to_ref: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_snapshot: Option<String>,
    pub tensors_scaled: usize,
    pub tensors_unchanged: usize,
    pub live_tensors: usize,
    pub delta_frobenius_norm: f64,
    pub max_ballast_drift: f64,
    pub elapsed_ms: f64,
}

impl Session {
    /// Scale the active overlay (or a named `source_snapshot`) relative to the mounted `Ref`
    /// overlay (or `Base`) directly in RAM with scalar or per-layer multipliers.
    pub fn scale_overlay(
        &mut self,
        opts: &ScaleOverlayOptions,
    ) -> Result<ScaleOverlayReport, LqlError> {
        if !opts.scale.is_finite() {
            return Err(LqlError::Execution(format!(
                "scale_overlay: scale must be finite, got {}",
                opts.scale
            )));
        }
        for (&l, &s) in &opts.layer_scales {
            if !s.is_finite() {
                return Err(LqlError::Execution(format!(
                    "scale_overlay: layer_scales[{l}] must be finite, got {s}"
                )));
            }
        }
        let start = std::time::Instant::now();
        let Backend::Vindex3 {
            path,
            runtime,
            overlay,
            prepared_cache,
            ..
        } = &mut self.backend
        else {
            return Err(LqlError::Execution(
                "scale_overlay requires a bound VINDEX3 container".into(),
            ));
        };
        let plan = runtime.plan();

        // 1. Resolve source Candidate overlay (`source_snapshot` or currently active overlay).
        let cand_ov: ExternalWeightOverlay = if let Some(ref snap_name) = opts.source_snapshot {
            match prepared_cache.get_overlay_snapshot(snap_name) {
                Some(Some(arc)) => (*arc).clone(),
                Some(None) => {
                    return Err(LqlError::Execution(format!(
                        "scale_overlay: snapshot `{snap_name}` holds untouched Base (no overlay)"
                    )));
                }
                None => {
                    return Err(LqlError::Execution(format!(
                        "scale_overlay: unknown overlay snapshot `{snap_name}`"
                    )));
                }
            }
        } else {
            overlay
                .external_overlay()
                .cloned()
                .ok_or_else(|| {
                    LqlError::Execution(
                        "scale_overlay requires an active external overlay or `source_snapshot`"
                            .into(),
                    )
                })?
        };

        // 2. Resolve Anchor (`Ref` overlay if requested and mounted, else untouched Base).
        let ref_slot = opts
            .relative_to_ref
            .then(|| prepared_cache.ref_overlay())
            .flatten();
        let using_ref = ref_slot.is_some();
        let anchor_ov: Option<&ExternalWeightOverlay> =
            ref_slot.as_ref().map(|slot| slot.overlay.as_ref());

        // 3. Build `(object, tensor) -> (Option<layer>, OperandRef)` lookup from the executable plan.
        let mut op_by_key: BTreeMap<(String, String), (Option<usize>, OperandRef)> =
            BTreeMap::new();
        for planned in plan.planned_operands() {
            let key = (
                planned.operand.object.clone(),
                planned.operand.tensor.clone(),
            );
            op_by_key
                .entry(key)
                .or_insert((planned.layer, planned.operand));
        }
        insert_non_planned_layer_ops(plan, &mut op_by_key);

        let cand_overrides = cand_ov
            .clone_overrides()
            .map_err(|e| LqlError::exec("scale_overlay cand overrides failed", e))?;
        let cand_source = OperandSource::overlaid(runtime.store(), &cand_overrides);
        let anchor_overrides = anchor_ov
            .map(|ov| ov.clone_overrides())
            .transpose()
            .map_err(|e| LqlError::exec("scale_overlay anchor overrides failed", e))?;
        let anchor_source = match &anchor_overrides {
            Some(ov) => OperandSource::overlaid(runtime.store(), ov),
            None => runtime.operands(),
        };

        let mut union_keys: BTreeSet<(String, String)> = BTreeSet::new();
        for t in cand_ov.tensors() {
            union_keys.insert((t.object.clone(), t.tensor.clone()));
        }
        if let Some(aov) = anchor_ov {
            for t in aov.tensors() {
                union_keys.insert((t.object.clone(), t.tensor.clone()));
            }
        }

        let layer_filter: Option<BTreeSet<usize>> = opts
            .layers
            .as_ref()
            .filter(|ls| !ls.is_empty())
            .map(|ls| ls.iter().copied().collect());
        let has_explicit_map = !opts.layer_scales.is_empty();

        let mut deltas: BTreeMap<(String, String), Vec<f64>> = BTreeMap::new();
        let mut tensors_scaled = 0usize;
        let mut tensors_unchanged = 0usize;

        for key in union_keys {
            let Some((layer_opt, op_ref)) = op_by_key.get(&key) else {
                continue;
            };
            let alpha = effective_scale(
                *layer_opt,
                opts.scale,
                layer_filter.as_ref(),
                &opts.layer_scales,
                has_explicit_map,
            );
            let w_cand = cand_source
                .load(op_ref)
                .map_err(|e| LqlError::exec("scale_overlay load cand tensor failed", e))?;
            let w_anchor = anchor_source
                .load(op_ref)
                .map_err(|e| LqlError::exec("scale_overlay load anchor tensor failed", e))?;
            if w_cand.len() != w_anchor.len() {
                return Err(LqlError::Execution(format!(
                    "scale_overlay: shape mismatch for `{}` ({} vs {})",
                    key.1,
                    w_cand.len(),
                    w_anchor.len()
                )));
            }
            let diff: Vec<f64> = w_cand
                .iter()
                .zip(&w_anchor)
                .map(|(&c, &a)| alpha * ((c as f64) - (a as f64)))
                .collect();
            let any_nonzero = diff.iter().any(|&d| d != 0.0);
            if (alpha - 1.0).abs() > 1e-12 {
                tensors_scaled += 1;
            } else {
                tensors_unchanged += 1;
            }
            if any_nonzero {
                deltas.insert(key, diff);
            }
        }

        let label = format!(
            "scale_overlay(scale={:.4}, ref={})",
            opts.scale, using_ref
        );
        let scaled_ov = apply_dense_deltas_to_overlay(path, plan, anchor_ov, &deltas, label)
            .map_err(|e| LqlError::exec("scale_overlay build overlay failed", e))?;
        let live_tensors = scaled_ov.tensors().len();
        let delta_frobenius_norm = scaled_ov.integrity.delta_frobenius_norm;
        let max_ballast_drift = scaled_ov.integrity.max_ballast_drift;

        overlay.set_external_overlay(scaled_ov);
        prepared_cache.clear_patched();

        Ok(ScaleOverlayReport {
            scale: opts.scale,
            relative_to_ref: using_ref,
            source_snapshot: opts.source_snapshot.clone(),
            tensors_scaled,
            tensors_unchanged,
            live_tensors,
            delta_frobenius_norm,
            max_ballast_drift,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

fn effective_scale(
    layer_opt: Option<usize>,
    global_scale: f64,
    layer_filter: Option<&BTreeSet<usize>>,
    layer_scales: &BTreeMap<usize, f64>,
    has_explicit_map: bool,
) -> f64 {
    if let Some(l) = layer_opt {
        if let Some(&s) = layer_scales.get(&l) {
            return s;
        }
        if let Some(filter) = layer_filter {
            return if filter.contains(&l) {
                global_scale
            } else {
                1.0
            };
        }
        if has_explicit_map {
            return 1.0;
        }
        return global_scale;
    }
    if layer_filter.is_some() || has_explicit_map {
        1.0
    } else {
        global_scale
    }
}

fn insert_non_planned_layer_ops(
    plan: &ComponentOpPlan,
    map: &mut BTreeMap<(String, String), (Option<usize>, OperandRef)>,
) {
    if let Some(emb) = &plan.embedding {
        map.entry((emb.table.object.clone(), emb.table.tensor.clone()))
            .or_insert((None, emb.table.clone()));
    }
    if let Some(fn_op) = &plan.final_norm {
        map.entry((fn_op.weight.object.clone(), fn_op.weight.tensor.clone()))
            .or_insert((None, fn_op.weight.clone()));
    }
    if let Some(out) = &plan.output {
        map.entry((out.projection.object.clone(), out.projection.tensor.clone()))
            .or_insert((None, out.projection.clone()));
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
            map.entry((norm.weight.object.clone(), norm.weight.tensor.clone()))
                .or_insert((Some(l), norm.weight.clone()));
        }
        if let Some(ls) = &lp.layer_scale {
            map.entry((ls.object.clone(), ls.tensor.clone()))
                .or_insert((Some(l), ls.clone()));
        }
    }
}
