//! Automated causal localization (`causal_sweep`) with candidate-layer residual checkpointing.
//!
//! Captures the active Candidate's own input residuals `cand_h[L]` entering every dirty layer in
//! ONE forward pass, then ablates each unit (`layer`, `matrix`, `kv_group`, or `head`) by scaling
//! its overlay delta (default `scale = 0.0`, i.e., restore to Base), incrementally re-lowering
//! ONLY layer `L` via `PreparedOperands::load_reusing(..., &cand_ops)`, and resuming directly at
//! layer `L` (e.g., running only 4 layers for `L20` heads or 2 layers for `L22` heads).

use std::collections::{BTreeMap, BTreeSet};

use larql_vindex::format::vindex3::knowledge::LiveTensor;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest, FinalState, Plane,
    ResumePoint,
};
use larql_vindex::format::vindex3::opplan::{ComponentOpPlan, LayerAttention};
use serde::{Deserialize, Serialize};

use super::logit_diff::{
    evaluate_contrastive_pair, forward_final_hidden_capturing, forward_final_hidden_resumed,
    plan_contrastive_targets,
};
use super::overlay_ops::{resolve_target_edits, OverlayTargetSpec};
use super::ref_overlay::{first_dirty_layer_between, resolve_diff_ref};
use super::{encode_raw_prompt, prepared_operands_for_session, v3_continuation};
use crate::ast::DlaTarget;
use crate::error::LqlError;
use crate::executor::{Backend, Session};

/// Causal ablation granularity for [`Session::causal_sweep`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalGranularity {
    Layer,
    Matrix,
    KvGroup,
    Head,
}

/// Ranked result for one ablated causal unit.
#[derive(Debug, Clone, Serialize)]
pub struct CausalSweepUnit {
    pub label: String,
    pub layer: usize,
    pub ablated_logit_diff: f32,
    /// `ablated_logit_diff - candidate_logit_diff`: direct causal shift when restoring/scaling this unit.
    pub effect: f32,
    /// Fraction of `(candidate_logit_diff - base_logit_diff)` reverted by restoring this unit
    /// (`-effect / total_delta`, or `0.0` when `|total_delta| < 1e-6`).
    pub fraction_of_delta: f32,
    pub resume_layer: usize,
    pub elapsed_ms: f64,
}

/// Structured output of [`Session::causal_sweep`].
#[derive(Debug, Clone, Serialize)]
pub struct CausalSweepReport {
    pub prompt_ids: Vec<u32>,
    pub granularity: CausalGranularity,
    pub scale: f64,
    pub target_a: String,
    pub token_id_a: u32,
    pub target_b: String,
    pub token_id_b: u32,
    pub base_logit_diff: f32,
    pub candidate_logit_diff: f32,
    pub total_delta: f32,
    pub units_tested: usize,
    pub results: Vec<CausalSweepUnit>,
    pub elapsed_ms: f64,
}

struct SweepSpec {
    label: String,
    layer: usize,
    targets: Vec<OverlayTargetSpec>,
}

impl Session {
    /// Run an automated causal localization sweep over the active external overlay using
    /// candidate-layer residual checkpointing (`cand_h[L]`), leaving the active overlay restored
    /// to its exact pre-sweep state upon return.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_sweep(
        &mut self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        granularity: CausalGranularity,
        layers: Option<&[usize]>,
        matrix: Option<&str>,
        scale: f64,
    ) -> Result<CausalSweepReport, LqlError> {
        let target_a = target_a.into();
        let target_b = target_b.into();
        if !scale.is_finite() {
            return Err(LqlError::Execution(format!(
                "causal_sweep requires finite scale, got {scale}"
            )));
        }

        let start = std::time::Instant::now();

        // Phase 1: immutable preparation & baseline/candidate checkpoint capture.
        let (
            prompt_ids,
            cand_ops,
            cand_eval_a,
            cand_eval_b,
            base_logit_diff,
            cand_logit_diff,
            cand_layer_inputs,
            sweep_specs,
        ) = {
            let (runtime, tokenizer, overlay, bos_token, prepared_cache) =
                self.v3_text_program("CAUSAL SWEEP")?;
            let plan = runtime.plan();
            if !plan.residual_topology.is_single_stream() {
                return Err(LqlError::Execution(
                    "causal_sweep requires a single-stream residual topology".into(),
                ));
            }
            if prepared_cache.soft_prompt().is_some() {
                return Err(LqlError::Execution(
                    "causal_sweep operates on weight overlays (clear active soft prompt first)"
                        .into(),
                ));
            }
            let ext = overlay.external_overlay().ok_or_else(|| {
                LqlError::Execution(
                    "causal_sweep requires an active OVERLAY SAFETENSORS / OVERLAY LORA / blend_overlays mount".into(),
                )
            })?;
            let output_op = plan.output.as_ref().ok_or_else(|| {
                LqlError::Execution("the component carries no output head".into())
            })?;
            let vocab_size = output_op.projection.shape[0];
            let prompt_ids = encode_raw_prompt(tokenizer, prompt, bos_token)?;
            if prompt_ids.is_empty() {
                return Err(LqlError::Execution(
                    "causal_sweep: prompt encoded to zero tokens".into(),
                ));
            }
            let contrastive =
                plan_contrastive_targets(tokenizer, &target_a, &target_b, vocab_size)?;

            let ref_state = resolve_diff_ref(runtime, prepared_cache)?;
            let (cand_ops, cand_overrides, cand_key) =
                prepared_operands_for_session(runtime, overlay, prepared_cache)?;
            let dirty_layer = first_dirty_layer_between(
                runtime,
                &cand_ops,
                cand_overrides.as_ref(),
                cand_key.as_ref(),
                &ref_state,
            );

            // Evaluate Reference (Base or Ref overlay) from cache or single forward pass.
            let ref_hidden = if let Some(hit) =
                prepared_cache.get_state_hidden(&ref_state.state_fp, &prompt_ids)
            {
                hit
            } else {
                let h = forward_final_hidden_capturing(
                    runtime,
                    &ref_state.ops,
                    prepared_cache,
                    Some(&ref_state.key),
                    None,
                    &prompt_ids,
                    dirty_layer.map(|l| (l, ref_state.state_fp.as_str())),
                )?;
                prepared_cache.put_state_hidden(&ref_state.state_fp, prompt_ids.clone(), h.clone());
                h
            };
            let ref_source_op = match &ref_state.overrides {
                Some(ov) => OperandSource::overlaid(runtime.store(), ov),
                None => runtime.operands(),
            };
            let ref_eval = evaluate_contrastive_pair(
                runtime,
                tokenizer,
                &ref_state.ops,
                &ref_source_op,
                &ref_hidden,
                &contrastive,
            )?;
            let base_logit_diff = ref_eval.logit_a - ref_eval.logit_b;

            // Enumerate sweepable units belonging to dirty layers in the mounted overlay.
            let specs =
                build_sweep_specs(plan, ext.original_tensors(), granularity, layers, matrix)?;
            if specs.is_empty() {
                return Err(LqlError::Execution(
                    "causal_sweep found zero modified overlay units matching the requested granularity/layers".into(),
                ));
            }

            // Capture Candidate's `cand_h[L]` for every unique unit layer in ONE forward pass!
            let unit_layers: BTreeSet<usize> = specs.iter().map(|s| s.layer).collect();
            let min_unit_layer = *unit_layers.iter().next().unwrap_or(&0);
            let resume_from = dirty_layer
                .map(|d| d.min(min_unit_layer))
                .filter(|&l| l > 0)
                .and_then(|max_l| {
                    prepared_cache.get_state_layer_at_most(&ref_state.state_fp, &prompt_ids, max_l)
                });
            let mut tap_req = BatchTapRequest::default();
            for &l in &unit_layers {
                if resume_from.as_ref().is_none_or(|(rl, _)| l > *rl) {
                    tap_req.layer_inputs.insert(l);
                }
            }
            let mut tap_out = BatchTapOutput::default();
            let mut kv = v3_continuation(runtime)?.build();
            let resume_pt = resume_from.as_ref().map(|(rl, ckpt)| ResumePoint {
                next_layer: *rl,
                hidden: Plane::Rows(ckpt.rows.clone()),
            });
            let out = prefill_prepared_hidden_resumed(
                plan,
                &cand_ops,
                &prompt_ids,
                runtime.backend(),
                &mut *kv,
                resume_pt,
                &mut |_| Ok(()),
                (!tap_req.is_empty()).then_some((&tap_req, &mut tap_out)),
            )
            .map_err(|e| LqlError::exec("causal_sweep candidate checkpoint pass failed", e))?;

            let cand_hidden = match out.exit {
                FinalState::Hidden(h) => h,
                other => {
                    return Err(LqlError::Execution(format!(
                        "causal_sweep requires single-stream hidden exit, got {other:?}"
                    )));
                }
            };
            if let Some(fp) = super::disk_cache::state_fingerprint(cand_key.as_ref(), None) {
                prepared_cache.put_state_hidden(&fp, prompt_ids.clone(), cand_hidden.clone());
            }
            let mut cand_layer_inputs = tap_out.layer_inputs;
            if let Some((rl, ckpt)) = resume_from {
                if unit_layers.contains(&rl) {
                    cand_layer_inputs.insert(rl, ckpt.rows.clone());
                }
            }

            let cand_source = match &cand_overrides {
                Some(ov) => OperandSource::overlaid(runtime.store(), ov),
                None => runtime.operands(),
            };
            let cand_eval = evaluate_contrastive_pair(
                runtime,
                tokenizer,
                &cand_ops,
                &cand_source,
                &cand_hidden,
                &contrastive,
            )?;
            let cand_logit_diff = cand_eval.logit_a - cand_eval.logit_b;

            (
                prompt_ids,
                cand_ops,
                (cand_eval.label_a, cand_eval.id_a),
                (cand_eval.label_b, cand_eval.id_b),
                base_logit_diff,
                cand_logit_diff,
                cand_layer_inputs,
                specs,
            )
        };

        let total_delta = cand_logit_diff - base_logit_diff;

        // Phase 2: ablate each unit in RAM, incrementally reuse all 23 untouched layers from
        // `cand_ops`, resume directly at `unit.layer` using `cand_h[unit.layer]`, and restore!
        let Backend::Vindex3 {
            runtime,
            tokenizer,
            overlay,
            prepared_cache,
            ..
        } = &mut self.backend
        else {
            unreachable!("validated in phase 1");
        };
        let tokenizer = tokenizer
            .as_ref()
            .ok_or_else(|| LqlError::Execution("causal_sweep requires a tokenizer".into()))?;
        let plan = runtime.plan();
        let store = runtime.store();
        let output_op = plan
            .output
            .as_ref()
            .ok_or_else(|| LqlError::Execution("the component carries no output head".into()))?;
        let contrastive = plan_contrastive_targets(
            tokenizer,
            &target_a,
            &target_b,
            output_op.projection.shape[0],
        )?;

        let mut results = Vec::with_capacity(sweep_specs.len());
        let sweep_res: Result<(), LqlError> = (|| {
            for spec in &sweep_specs {
                let t0 = std::time::Instant::now();
                let ext = overlay.external_overlay_mut().ok_or_else(|| {
                    LqlError::Execution("external overlay unexpectedly absent".into())
                })?;
                let mut edits = Vec::new();
                for target in &spec.targets {
                    resolve_target_edits(plan, ext.original_tensors(), target, &mut edits)?;
                }
                let mut_res = ext
                    .apply_delta_scale(store, &edits, scale)
                    .map_err(|e| LqlError::exec("causal_sweep mutation failed", e))?;
                if mut_res.tensors_modified == 0 {
                    continue;
                }
                let ablated_ov = ext
                    .clone_overrides()
                    .map_err(|e| LqlError::exec("causal_sweep overrides failed", e))?;
                let ablated_source = OperandSource::overlaid(store, &ablated_ov);
                let ablated_ops = PreparedOperands::load_replacing_layer(
                    plan,
                    ablated_source,
                    runtime.backend(),
                    &cand_ops,
                    spec.layer,
                )
                .map_err(|e| LqlError::exec("causal_sweep prepare layer failed", e))?;

                let h_rows = cand_layer_inputs.get(&spec.layer).ok_or_else(|| {
                    LqlError::Execution(format!(
                        "causal_sweep missing candidate checkpoint at layer {}",
                        spec.layer
                    ))
                })?;
                let ablated_hidden = if spec.layer == 0 {
                    let mut kv = v3_continuation(runtime)?.build();
                    let out = prefill_prepared_hidden_resumed(
                        plan,
                        &ablated_ops,
                        &prompt_ids,
                        runtime.backend(),
                        &mut *kv,
                        None,
                        &mut |_| Ok(()),
                        None,
                    )
                    .map_err(|e| LqlError::exec("causal_sweep forward pass failed", e))?;
                    match out.exit {
                        FinalState::Hidden(h) => h,
                        other => {
                            return Err(LqlError::Execution(format!(
                                "causal_sweep unexpected exit {other:?}"
                            )));
                        }
                    }
                } else {
                    forward_final_hidden_resumed(
                        runtime,
                        &ablated_ops,
                        &prompt_ids,
                        spec.layer,
                        h_rows,
                    )?
                };
                let ev = evaluate_contrastive_pair(
                    runtime,
                    tokenizer,
                    &ablated_ops,
                    &ablated_source,
                    &ablated_hidden,
                    &contrastive,
                )?;
                let ablated_ld = ev.logit_a - ev.logit_b;
                let effect = ablated_ld - cand_logit_diff;
                let fraction_of_delta = if total_delta.abs() > 1e-6 {
                    -effect / total_delta
                } else {
                    0.0
                };
                results.push(CausalSweepUnit {
                    label: spec.label.clone(),
                    layer: spec.layer,
                    ablated_logit_diff: ablated_ld,
                    effect,
                    fraction_of_delta,
                    resume_layer: spec.layer,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                });

                ext.reset_to_original()
                    .map_err(|e| LqlError::exec("causal_sweep reset failed", e))?;
            }
            Ok(())
        })();

        // Always restore the mounted overlay even if an iteration errored.
        if let Some(ext) = overlay.external_overlay_mut() {
            let _ = ext.reset_to_original();
        }
        prepared_cache.clear_patched();
        sweep_res?;

        results.sort_by(|a, b| {
            b.effect
                .abs()
                .total_cmp(&a.effect.abs())
                .then_with(|| a.layer.cmp(&b.layer))
                .then_with(|| a.label.cmp(&b.label))
        });
        let units_tested = results.len();

        Ok(CausalSweepReport {
            prompt_ids,
            granularity,
            scale,
            target_a: cand_eval_a.0,
            token_id_a: cand_eval_a.1,
            target_b: cand_eval_b.0,
            token_id_b: cand_eval_b.1,
            base_logit_diff,
            candidate_logit_diff: cand_logit_diff,
            total_delta,
            units_tested,
            results,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

fn build_sweep_specs(
    plan: &ComponentOpPlan,
    orig_tensors: &[LiveTensor],
    granularity: CausalGranularity,
    layers_filter: Option<&[usize]>,
    matrix: Option<&str>,
) -> Result<Vec<SweepSpec>, LqlError> {
    let mut tensor_layer: BTreeMap<String, usize> = BTreeMap::new();
    for planned in plan.planned_operands() {
        if let Some(l) = planned.layer {
            tensor_layer.insert(planned.operand.tensor, l);
        }
    }
    let mut dirty_by_layer: BTreeMap<usize, Vec<&LiveTensor>> = BTreeMap::new();
    for t in orig_tensors {
        if let Some(&l) = tensor_layer.get(&t.tensor) {
            if layers_filter.is_none_or(|ls| ls.contains(&l)) {
                dirty_by_layer.entry(l).or_default().push(t);
            }
        }
    }

    let mut specs = Vec::new();
    match granularity {
        CausalGranularity::Layer => {
            for &l in dirty_by_layer.keys() {
                specs.push(SweepSpec {
                    label: format!("L{l:02}"),
                    layer: l,
                    targets: vec![OverlayTargetSpec {
                        layer: Some(l),
                        matrix: matrix.map(str::to_string),
                        ..Default::default()
                    }],
                });
            }
        }
        CausalGranularity::Matrix => {
            for (l, ts) in dirty_by_layer {
                for t in ts {
                    if let Some(m) = matrix {
                        if !t.tensor.contains(m) {
                            continue;
                        }
                    }
                    specs.push(SweepSpec {
                        label: t.tensor.clone(),
                        layer: l,
                        targets: vec![OverlayTargetSpec {
                            tensor: Some(t.tensor.clone()),
                            ..Default::default()
                        }],
                    });
                }
            }
        }
        CausalGranularity::KvGroup => {
            for (l, ts) in dirty_by_layer {
                let LayerAttention::Softmax(attn) = &plan.layers[l].attention else {
                    continue;
                };
                let dirty_names: BTreeSet<&str> = ts.iter().map(|t| t.tensor.as_str()).collect();
                let touches_attn = dirty_names.contains(attn.q.tensor.as_str())
                    || dirty_names.contains(attn.k.tensor.as_str())
                    || dirty_names.contains(attn.v.tensor.as_str())
                    || dirty_names.contains(attn.o.tensor.as_str())
                    || attn
                        .output_gate
                        .as_ref()
                        .is_some_and(|g| dirty_names.contains(g.projection.tensor.as_str()));
                if !touches_attn {
                    continue;
                }
                let q_per_kv = (attn.num_q_heads / attn.num_kv_heads.max(1)).max(1);
                for kv_h in 0..attn.num_kv_heads {
                    let q_heads: Vec<usize> = (kv_h * q_per_kv..(kv_h + 1) * q_per_kv).collect();
                    let mut targets = vec![
                        OverlayTargetSpec {
                            layer: Some(l),
                            head: Some(kv_h),
                            matrix: Some("k_proj".into()),
                            ..Default::default()
                        },
                        OverlayTargetSpec {
                            layer: Some(l),
                            head: Some(kv_h),
                            matrix: Some("v_proj".into()),
                            ..Default::default()
                        },
                        OverlayTargetSpec {
                            layer: Some(l),
                            heads: Some(q_heads.clone()),
                            matrix: Some("q_proj".into()),
                            ..Default::default()
                        },
                        OverlayTargetSpec {
                            layer: Some(l),
                            heads: Some(q_heads.clone()),
                            matrix: Some("o_proj".into()),
                            ..Default::default()
                        },
                    ];
                    if attn.output_gate.is_some() {
                        targets.push(OverlayTargetSpec {
                            layer: Some(l),
                            heads: Some(q_heads),
                            matrix: Some("gate_proj".into()),
                            ..Default::default()
                        });
                    }
                    specs.push(SweepSpec {
                        label: format!("L{l:02}.KV{kv_h:02}"),
                        layer: l,
                        targets,
                    });
                }
            }
        }
        CausalGranularity::Head => {
            for (l, ts) in dirty_by_layer {
                let LayerAttention::Softmax(attn) = &plan.layers[l].attention else {
                    continue;
                };
                let dirty_names: BTreeSet<&str> = ts.iter().map(|t| t.tensor.as_str()).collect();
                let mat = matrix.unwrap_or("o_proj");
                let touches = match mat {
                    "o_proj" | "o" => dirty_names.contains(attn.o.tensor.as_str()),
                    "q_proj" | "q" => dirty_names.contains(attn.q.tensor.as_str()),
                    "k_proj" | "k" => dirty_names.contains(attn.k.tensor.as_str()),
                    "v_proj" | "v" => dirty_names.contains(attn.v.tensor.as_str()),
                    "gate_proj" | "gate" => attn
                        .output_gate
                        .as_ref()
                        .is_some_and(|g| dirty_names.contains(g.projection.tensor.as_str())),
                    _ => true,
                };
                if !touches {
                    continue;
                }
                let n_heads = match mat {
                    "k_proj" | "k" | "v_proj" | "v" => attn.num_kv_heads,
                    _ => attn.num_q_heads,
                };
                for h in 0..n_heads {
                    specs.push(SweepSpec {
                        label: format!("L{l:02}.H{h:02}"),
                        layer: l,
                        targets: vec![OverlayTargetSpec {
                            layer: Some(l),
                            head: Some(h),
                            matrix: Some(mat.to_string()),
                            ..Default::default()
                        }],
                    });
                }
            }
        }
    }
    Ok(specs)
}
