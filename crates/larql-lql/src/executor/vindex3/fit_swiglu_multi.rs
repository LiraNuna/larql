//! Single-capture multi-neuron SwiGLU gate synthesis (`fit_swiglu_neurons`) in RAM (`0 MB GPU`).
//!
//! Features:
//! - Optional `slot: None` (`"auto"`) selection via fast Jacobian-factored `scan_ffn_slots`
//!   (preferring distinct `0`-flip, lowest-`ablation_mean_kl` slots).
//! - Single shared `neg_traces` capture reusing unified prefix `--ref-cache` `layer_L` checkpoints.
//! - Parallel L-BFGS SiLU gate optimization with optional 2-pass focal hard-negative upweighting.
//! - Exact IEEE-754 `bf16` weight round-trip + refit (`round_weights_bf16: true`): snaps `(w1, w3)`
//!   to `bf16`, recomputes `act_pos_mean`, refits ballast-zeroed `w2`, and snaps `w2` to `bf16`
//!   before mounting and running inline verification.
//! - Per-neuron `top_neg_leaks` report exposing dirty negative-bank outliers with decoded context.

use std::collections::{BTreeMap, BTreeSet};

use larql_vindex::format::vindex3::knowledge::apply_dense_deltas_to_overlay;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use larql_vindex::format::vindex3::opplan::LayerFfn;
use rayon::prelude::*;
use serde::Serialize;

use super::diff_rollout::{DiffRolloutOptions, DiffRolloutReport};
use super::diff_seq_kl_batch::{DiffSeqKlBatchOptions, DiffSeqKlBatchReport, SeqKlBatchItem};
use super::disk_cache::prefix_state_fingerprint;
use super::dla_math::resolve_dla_target;
use super::fit_swiglu::{FitSwigluTokenDelta, SwigluTokenDeltaOutcome};
use super::fit_swiglu_capture::{
    capture_prompt_for_swiglu, capture_trace_ffn_inputs, compute_lm_head_mean_row,
    eval_target_logits_resumed, solve_ballast_w2_column, PosCapture,
};
use super::fit_swiglu_cv::{
    decode_top_neg_leaks, eval_quant_safety, excluded_neg_trace_set, filter_neg_traces,
    resolve_neuron_slots, run_kfold_cv_and_select_l2, tensor_max_abs, ResolvedSlotMeta,
    SwigluCvReport, SwigluQuantSafety,
};
use super::fit_swiglu_opt::{fit_silu_gate_lbfgs, GateFitParams};
use super::nullspace_math::NullspaceTraceSpec;
use super::solve_head_math::build_ballast_masks;
use super::{encode_raw_prompt, prepared_operands_for_session};
use crate::error::LqlError;
use crate::executor::{Backend, Session};

/// Specification for one neuron inside [`FitSwigluNeuronsOptions`].
#[derive(Debug, Clone, Default)]
pub struct SwigluNeuronSpec {
    pub id: String,
    /// Explicit slot index (`Some(c)`), or `None` (`"auto"`) to select a `0`-flip quiet slot.
    pub slot: Option<usize>,
    pub pos_prompts: Vec<String>,
    pub neg_prompts: Vec<String>,
    pub token_deltas: Vec<FitSwigluTokenDelta>,
    pub pos_tgt: Option<f64>,
    pub neg_tgt: Option<f64>,
    pub l2: Option<f64>,
    pub neg_weight: Option<f64>,
    pub hard_neg_weight: Option<f64>,
    pub max_iter: Option<usize>,
    pub w2_ridge: Option<f64>,
    pub max_w2_norm: Option<f64>,
    pub jacobian_samples: Option<usize>,
    pub focal_pass: Option<bool>,
    pub ridge_v: Option<bool>,
    pub exclude_neg_tags: Vec<String>,
    pub exclude_neg_trace_indices: Vec<usize>,
}

/// Options controlling [`Session::fit_swiglu_neurons`].
#[derive(Debug, Clone)]
pub struct FitSwigluNeuronsOptions {
    pub layer: Option<usize>,
    pub neurons: Vec<SwigluNeuronSpec>,
    /// Shared protected negative traces captured ONCE at `layer` across all `K` neurons.
    pub neg_traces: Vec<NullspaceTraceSpec>,
    /// Optional per-trace tag lists aligned with `neg_traces` (used by `exclude_neg_tags`).
    pub neg_trace_tags: Vec<Vec<String>>,
    pub pos_tgt: f64,
    pub neg_tgt: f64,
    pub l2: f64,
    pub neg_weight: f64,
    pub hard_neg_weight: f64,
    pub max_iter: usize,
    pub w2_ridge: f64,
    pub max_w2_norm: Option<f64>,
    pub jacobian_samples: usize,
    pub center_vocab: bool,
    pub zero_ballast: bool,
    pub round_weights_bf16: bool,
    pub focal_pass: bool,
    pub focal_top_k: usize,
    pub focal_boost: f64,
    /// K-fold cross-validation folds on `x_pos` (`0` = disabled; default `5`).
    pub cv_folds: usize,
    /// Optional `l2` grid evaluated by K-fold CV to auto-select best out-of-sample `l2`.
    pub auto_l2_grid: Vec<f64>,
    /// Enable 1-step Woodbury-dual ridge solver for `v` (`w3` row).
    pub ridge_v: bool,
    pub ridge_v_alpha: f64,
    pub ridge_v_lambda: f64,
    /// Run inline `<5ms` `Q8_0`/`Q4_0` block-quantization & dynamic-range safety check (default `true`).
    pub check_quant_safety: bool,
    pub top_neg_leaks_k: usize,
    pub auto_slot_ablation_top_n: usize,
    pub auto_slot_max_ablation_tokens: usize,
    pub exclude_slots: Vec<usize>,
    pub protect_modified_slots: bool,
    pub dry_run: bool,
    pub verify_kl_traces: Vec<SeqKlBatchItem>,
    pub verify_rollout: Option<DiffRolloutOptions>,
}

impl Default for FitSwigluNeuronsOptions {
    fn default() -> Self {
        Self {
            layer: None,
            neurons: Vec::new(),
            neg_traces: Vec::new(),
            neg_trace_tags: Vec::new(),
            pos_tgt: 7.5,
            neg_tgt: -8.0,
            l2: 0.012,
            neg_weight: 4.0,
            hard_neg_weight: 15.0,
            max_iter: 100,
            w2_ridge: 1e-4,
            max_w2_norm: None,
            jacobian_samples: 6,
            center_vocab: true,
            zero_ballast: true,
            round_weights_bf16: true,
            focal_pass: false,
            focal_top_k: 64,
            focal_boost: 10.0,
            cv_folds: 5,
            auto_l2_grid: Vec::new(),
            ridge_v: false,
            ridge_v_alpha: 0.1,
            ridge_v_lambda: 1e-2,
            check_quant_safety: true,
            top_neg_leaks_k: 10,
            auto_slot_ablation_top_n: 64,
            auto_slot_max_ablation_tokens: 512,
            exclude_slots: Vec::new(),
            protect_modified_slots: true,
            dry_run: false,
            verify_kl_traces: Vec::new(),
            verify_rollout: None,
        }
    }
}

/// Decoded outlier report for a protected negative token with high gate activation `|a_c|`.
#[derive(Debug, Clone, Serialize)]
pub struct SwigluNegLeak {
    pub source: &'static str,
    pub trace_index: usize,
    pub token_pos: usize,
    pub activation: f64,
    pub gate_pre: f64,
    pub token: String,
    pub context: String,
}

/// Per-neuron synthesis telemetry inside [`FitSwigluNeuronsReport`].
#[derive(Debug, Clone, Serialize)]
pub struct SwigluNeuronFitOutcome {
    pub id: String,
    pub slot: usize,
    pub auto_selected: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto_slot_ablation_kl: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auto_slot_ablation_flips: Option<usize>,
    pub focal_pass_applied: bool,
    pub pos_samples: usize,
    pub neg_trace_samples_used: usize,
    pub neg_prompt_samples: usize,
    pub lbfgs_iterations: usize,
    pub final_loss: f64,
    pub act_pos_mean: f64,
    pub act_pos_min: f64,
    pub act_neg_trace_max: f64,
    pub act_neg_prompt_max: f64,
    pub snr: f64,
    pub u_norm: f64,
    pub v_norm: f64,
    pub w2_col_norm: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cv: Option<SwigluCvReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quant_safety: Option<SwigluQuantSafety>,
    pub token_outcomes: Vec<SwigluTokenDeltaOutcome>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_neg_leaks: Vec<SwigluNegLeak>,
}

/// Structured output of [`Session::fit_swiglu_neurons`].
#[derive(Debug, Clone, Serialize)]
pub struct FitSwigluNeuronsReport {
    pub layer: usize,
    pub neurons_fitted: usize,
    pub auto_slots_selected: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub protected_modified_slots: Vec<usize>,
    pub round_weights_bf16: bool,
    pub shared_neg_trace_tokens: usize,
    pub resumed_passes: usize,
    pub ballast_dims_zeroed: usize,
    pub max_ballast_drift: f64,
    pub total_overlay_frobenius_norm: f64,
    pub applied: bool,
    pub neurons: Vec<SwigluNeuronFitOutcome>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify_kl: Option<DiffSeqKlBatchReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify_rollout: Option<DiffRolloutReport>,
    pub elapsed_ms: f64,
}

struct PreparedNeuronData {
    spec_idx: usize,
    resolved_targets: Vec<(u32, String, f32)>,
    target_ids: Vec<u32>,
    jac_n: usize,
    pos_caps: Vec<PosCapture>,
    x_pos: Vec<Vec<f32>>,
    x_neg_prompts: Vec<(Vec<f32>, f64)>,
    neg_prompt_ids: Vec<Vec<u32>>,
}

struct MultiCoreResult {
    layer: usize,
    shared_neg_trace_tokens: usize,
    resumed_passes: usize,
    ballast_dims_zeroed: usize,
    max_ballast_drift: f64,
    total_overlay_frobenius_norm: f64,
    applied: bool,
    outcomes: Vec<SwigluNeuronFitOutcome>,
}

impl Session {
    /// Synthesize `K` SwiGLU gates at `layer` in one single-capture transaction (optional `slot: "auto"`
    /// selection, parallel L-BFGS + optional focal pass, `bf16` weight round-trip + refit,
    /// `top_neg_leaks` diagnostics, atomic multi-slot mount, and optional joint verification).
    pub fn fit_swiglu_neurons(
        &mut self,
        opts: &FitSwigluNeuronsOptions,
    ) -> Result<FitSwigluNeuronsReport, LqlError> {
        if opts.neurons.is_empty() {
            return Err(LqlError::Execution(
                "fit_swiglu_neurons requires at least one neuron in `neurons`".into(),
            ));
        }
        let start = std::time::Instant::now();

        // 0. Resolve any `slot: None` ("auto") specs via fast Jacobian `scan_ffn_slots` (which also
        // warms the shared prefix `layer_L` cache on `opts.neg_traces`!).
        let (resolved_slots, auto_slots_selected, protected_modified_slots) =
            resolve_neuron_slots(self, opts)?;

        let core = self.fit_swiglu_neurons_core(opts, &resolved_slots)?;

        let verify_kl = if core.applied && !opts.verify_kl_traces.is_empty() {
            Some(self.diff_seq_kl_batch(&DiffSeqKlBatchOptions {
                items: opts.verify_kl_traces.clone(),
                workers: 2,
                ..DiffSeqKlBatchOptions::default()
            })?)
        } else {
            None
        };
        let verify_rollout = if core.applied {
            match &opts.verify_rollout {
                Some(ro_opts) => Some(self.diff_rollout(ro_opts)?),
                None => None,
            }
        } else {
            None
        };

        Ok(FitSwigluNeuronsReport {
            layer: core.layer,
            neurons_fitted: core.outcomes.len(),
            auto_slots_selected,
            protected_modified_slots,
            round_weights_bf16: opts.round_weights_bf16,
            shared_neg_trace_tokens: core.shared_neg_trace_tokens,
            resumed_passes: core.resumed_passes,
            ballast_dims_zeroed: core.ballast_dims_zeroed,
            max_ballast_drift: core.max_ballast_drift,
            total_overlay_frobenius_norm: core.total_overlay_frobenius_norm,
            applied: core.applied,
            neurons: core.outcomes,
            verify_kl,
            verify_rollout,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    fn fit_swiglu_neurons_core(
        &mut self,
        opts: &FitSwigluNeuronsOptions,
        resolved_slots: &[ResolvedSlotMeta],
    ) -> Result<MultiCoreResult, LqlError> {
        let Backend::Vindex3 {
            path,
            runtime,
            tokenizer,
            overlay,
            bos_token,
            prepared_cache,
            ..
        } = &mut self.backend
        else {
            return Err(LqlError::Execution(
                "fit_swiglu_neurons requires a bound VINDEX3 container".into(),
            ));
        };
        let tokenizer = tokenizer.as_ref().ok_or_else(|| {
            LqlError::Execution("fit_swiglu_neurons requires a tokenizer in VINDEX3".into())
        })?;
        let plan = runtime.plan();
        if !plan.residual_topology.is_single_stream() {
            return Err(LqlError::Execution(
                "fit_swiglu_neurons requires a single-stream residual topology".into(),
            ));
        }
        let num_layers = plan.layers.len();
        if num_layers == 0 {
            return Err(LqlError::Execution(
                "fit_swiglu_neurons: model has zero layers".into(),
            ));
        }
        let layer = opts.layer.unwrap_or(num_layers - 1);
        if layer >= num_layers {
            return Err(LqlError::Execution(format!(
                "fit_swiglu_neurons: layer {layer} out of range (model has {num_layers} layers)"
            )));
        }
        let lp = &plan.layers[layer];
        let dense = lp.ffn.as_ref().and_then(LayerFfn::dense).ok_or_else(|| {
            LqlError::Execution(format!("fit_swiglu_neurons: layer {layer} has no dense FFN"))
        })?;
        let gate_ref = dense.gate.as_ref().ok_or_else(|| {
            LqlError::Execution(format!(
                "fit_swiglu_neurons: layer {layer} FFN is not gated (missing gate/w1)"
            ))
        })?;
        let hidden = dense.down.shape[0];
        let d_ff = dense.down.shape[1];
        let output_op = plan.output.as_ref().ok_or_else(|| {
            LqlError::Execution("fit_swiglu_neurons: component carries no output head".into())
        })?;
        let vocab_size = output_op.projection.shape[0];
        let logit_mult = output_op.multiplier.unwrap_or(1.0) as f32;

        // Validate unique slots & non-empty prompts/deltas.
        let mut seen_slots = BTreeSet::new();
        for (i, (n, sm)) in opts.neurons.iter().zip(resolved_slots).enumerate() {
            if sm.slot >= d_ff {
                return Err(LqlError::Execution(format!(
                    "fit_swiglu_neurons: neurons[{i}] slot {} out of range for L{layer} width {d_ff}",
                    sm.slot
                )));
            }
            if !seen_slots.insert(sm.slot) {
                return Err(LqlError::Execution(format!(
                    "fit_swiglu_neurons: duplicate slot {} in `neurons`",
                    sm.slot
                )));
            }
            if n.pos_prompts.is_empty() || n.token_deltas.is_empty() {
                return Err(LqlError::Execution(format!(
                    "fit_swiglu_neurons: neurons[{i}] (`{}`) requires non-empty `pos_prompts` and `token_deltas`",
                    n.id
                )));
            }
            if opts.neg_traces.is_empty() && n.neg_prompts.is_empty() {
                return Err(LqlError::Execution(format!(
                    "fit_swiglu_neurons: neurons[{i}] (`{}`) requires shared `neg_traces` or `neg_prompts`",
                    n.id
                )));
            }
        }

        let (orig_ops, orig_overrides, orig_key) =
            prepared_operands_for_session(runtime, overlay, prepared_cache)?;
        let soft_prompt = prepared_cache.soft_prompt();
        let state_fp = prefix_state_fingerprint(plan, orig_key.as_ref(), soft_prompt.as_deref(), layer);
        let orig_source = match &orig_overrides {
            Some(ov) => OperandSource::overlaid(runtime.store(), ov),
            None => runtime.operands(),
        };
        let last_layer = num_layers - 1;
        let mut resumed_passes = 0usize;

        // 1. Capture shared `neg_traces` ONCE (retaining lightweight `(trace_idx, pos)` index for leak decode).
        let mut x_neg_traces: Vec<(Vec<f32>, f64)> = Vec::new();
        let mut neg_trace_ids: Vec<Vec<u32>> = Vec::with_capacity(opts.neg_traces.len());
        let mut neg_trace_meta: Vec<(usize, usize)> = Vec::new();
        for (ti, tr) in opts.neg_traces.iter().enumerate() {
            let prompt_ids = encode_raw_prompt(tokenizer, &tr.text, *bos_token)?;
            if prompt_ids.is_empty() {
                neg_trace_ids.push(Vec::new());
                continue;
            }
            let (rows, resumed) = capture_trace_ffn_inputs(
                runtime,
                &orig_ops,
                prepared_cache,
                state_fp.as_deref(),
                soft_prompt.as_deref().map(|sp| sp.embeds.as_slice()),
                &prompt_ids,
                layer,
            )?;
            if resumed {
                resumed_passes += 1;
            }
            let w = tr.weight.max(1e-6);
            for (pos, row) in rows.into_iter().enumerate() {
                x_neg_traces.push((row, w));
                neg_trace_meta.push((ti, pos));
            }
            neg_trace_ids.push(prompt_ids);
        }

        // 2. Capture per-neuron `pos_prompts` & `neg_prompts`.
        let mut prepared_neurons: Vec<PreparedNeuronData> = Vec::with_capacity(opts.neurons.len());
        for (si, nspec) in opts.neurons.iter().enumerate() {
            let mut resolved_targets = Vec::with_capacity(nspec.token_deltas.len());
            for td in &nspec.token_deltas {
                let (tid, label) =
                    resolve_dla_target(tokenizer, &td.target, "token_deltas", vocab_size)?;
                resolved_targets.push((tid, label, td.delta));
            }
            let target_ids: Vec<u32> = resolved_targets.iter().map(|(id, _, _)| *id).collect();
            let jac_n = nspec
                .jacobian_samples
                .unwrap_or(opts.jacobian_samples)
                .max(1)
                .min(nspec.pos_prompts.len());

            let mut pos_caps = Vec::with_capacity(nspec.pos_prompts.len());
            for (pi, pr) in nspec.pos_prompts.iter().enumerate() {
                let prompt_ids = encode_raw_prompt(tokenizer, pr, *bos_token)?;
                if prompt_ids.is_empty() {
                    return Err(LqlError::Execution(format!(
                        "fit_swiglu_neurons: `{}` pos_prompts[{pi}] encoded to zero tokens",
                        nspec.id
                    )));
                }
                let (cap, resumed) = capture_prompt_for_swiglu(
                    runtime,
                    &orig_ops,
                    prepared_cache,
                    state_fp.as_deref(),
                    soft_prompt.as_deref().map(|sp| sp.embeds.as_slice()),
                    &prompt_ids,
                    layer,
                    last_layer,
                    pi < jac_n,
                    (pi < jac_n).then_some(target_ids.as_slice()),
                )?;
                if resumed {
                    resumed_passes += 1;
                }
                pos_caps.push(cap);
            }
            let x_pos: Vec<Vec<f32>> = pos_caps.iter().map(|c| c.ffn_in_last.clone()).collect();

            let hnw = nspec.hard_neg_weight.unwrap_or(opts.hard_neg_weight).max(1e-6);
            let mut x_neg_prompts = Vec::with_capacity(nspec.neg_prompts.len());
            let mut neg_prompt_ids = Vec::with_capacity(nspec.neg_prompts.len());
            for pr in &nspec.neg_prompts {
                let prompt_ids = encode_raw_prompt(tokenizer, pr, *bos_token)?;
                if prompt_ids.is_empty() {
                    continue;
                }
                let (cap, resumed) = capture_prompt_for_swiglu(
                    runtime,
                    &orig_ops,
                    prepared_cache,
                    state_fp.as_deref(),
                    soft_prompt.as_deref().map(|sp| sp.embeds.as_slice()),
                    &prompt_ids,
                    layer,
                    last_layer,
                    false,
                    None,
                )?;
                if resumed {
                    resumed_passes += 1;
                }
                x_neg_prompts.push((cap.ffn_in_last, hnw));
                neg_prompt_ids.push(prompt_ids);
            }
            prepared_neurons.push(PreparedNeuronData {
                spec_idx: si,
                resolved_targets,
                target_ids,
                jac_n,
                pos_caps,
                x_pos,
                x_neg_prompts,
                neg_prompt_ids,
            });
        }

        // 3. Fit all K L-BFGS SiLU gates in parallel (per-neuron tag-filtered negatives, K-fold CV
        // + optional auto-l2, optional ridge-v & focal pass, and exact bf16 weight snap!).
        let n_neg_traces = opts.neg_traces.len();
        let fit_results: Vec<_> = prepared_neurons
            .par_iter()
            .map(|pn| {
                let nspec = &opts.neurons[pn.spec_idx];
                let skip = excluded_neg_trace_set(
                    n_neg_traces,
                    &opts.neg_trace_tags,
                    &nspec.exclude_neg_trace_indices,
                    &nspec.exclude_neg_tags,
                );
                let (neg_rows, _) = filter_neg_traces(&x_neg_traces, &neg_trace_meta, &skip);
                let use_focal = nspec.focal_pass.unwrap_or(opts.focal_pass);
                let use_ridge_v = nspec.ridge_v.unwrap_or(opts.ridge_v);
                let mut params = GateFitParams {
                    pos_tgt: nspec.pos_tgt.unwrap_or(opts.pos_tgt),
                    neg_tgt: nspec.neg_tgt.unwrap_or(opts.neg_tgt),
                    l2: nspec.l2.unwrap_or(opts.l2),
                    neg_weight: nspec.neg_weight.unwrap_or(opts.neg_weight),
                    max_iter: nspec.max_iter.unwrap_or(opts.max_iter),
                    focal_top_k: if use_focal { opts.focal_top_k } else { 0 },
                    focal_boost: opts.focal_boost,
                    round_weights_bf16: opts.round_weights_bf16,
                    ridge_v: use_ridge_v,
                    ridge_v_alpha: opts.ridge_v_alpha,
                    ridge_v_lambda: opts.ridge_v_lambda,
                };
                let cv = if opts.cv_folds >= 2 && pn.x_pos.len() >= 2 {
                    let grid = if nspec.l2.is_some() {
                        &[][..]
                    } else {
                        opts.auto_l2_grid.as_slice()
                    };
                    let rep = run_kfold_cv_and_select_l2(
                        &pn.x_pos,
                        &neg_rows,
                        &pn.x_neg_prompts,
                        &params,
                        opts.cv_folds,
                        grid,
                    );
                    if let Some(ref c) = rep {
                        if !grid.is_empty() {
                            params.l2 = c.selected_l2;
                        }
                    }
                    rep
                } else {
                    None
                };
                let gf = fit_silu_gate_lbfgs(&pn.x_pos, &neg_rows, &pn.x_neg_prompts, &params);
                (gf, cv, skip, neg_rows.len())
            })
            .collect();

        // 4. Shared ballast mask & vocab-mean lm_head row ONCE, then refit all K w2 cols on bf16-snapped `act_pos_mean`.
        let layer_set: BTreeSet<usize> = [layer].into_iter().collect();
        let (masks, ballast_dims_zeroed) =
            build_ballast_masks(plan, &orig_source, &layer_set, hidden, opts.zero_ballast, true);
        let bmask = &masks[&layer];
        let mean_head_row: Option<Vec<f32>> = if opts.center_vocab {
            Some(compute_lm_head_mean_row(
                &orig_source,
                &output_op.projection,
                vocab_size,
                hidden,
            )?)
        } else {
            None
        };

        let cur_w1 = orig_source
            .load(gate_ref)
            .map_err(|e| LqlError::exec("fit_swiglu_neurons load w1 failed", e))?;
        let cur_w3 = orig_source
            .load(&dense.up)
            .map_err(|e| LqlError::exec("fit_swiglu_neurons load w3 failed", e))?;
        let cur_w2 = orig_source
            .load(&dense.down)
            .map_err(|e| LqlError::exec("fit_swiglu_neurons load w2 failed", e))?;
        let (w1_t_max, w3_t_max, w2_t_max) = if opts.check_quant_safety {
            (tensor_max_abs(&cur_w1), tensor_max_abs(&cur_w3), tensor_max_abs(&cur_w2))
        } else {
            (1.0, 1.0, 1.0)
        };

        let mut dw1 = vec![0.0f64; d_ff * hidden];
        let mut dw3 = vec![0.0f64; d_ff * hidden];
        let mut dw2 = vec![0.0f64; hidden * d_ff];
        let mut w2_cols: Vec<(Vec<f64>, f64)> = Vec::with_capacity(prepared_neurons.len());

        for (pn, (gf, _, _, _)) in prepared_neurons.iter().zip(&fit_results) {
            let nspec = &opts.neurons[pn.spec_idx];
            let slot = resolved_slots[pn.spec_idx].slot;
            let (w2_col, w2_norm) = solve_ballast_w2_column(
                &nspec.id,
                plan,
                lp,
                &orig_ops,
                &orig_source,
                &pn.resolved_targets,
                &pn.pos_caps,
                pn.jac_n,
                mean_head_row.as_deref(),
                vocab_size,
                hidden,
                logit_mult,
                bmask,
                gf.act_pos_mean,
                nspec.w2_ridge.unwrap_or(opts.w2_ridge),
                nspec.max_w2_norm.or(opts.max_w2_norm),
                opts.round_weights_bf16,
            )?;
            for j in 0..hidden {
                let idx = slot * hidden + j;
                dw1[idx] = (gf.u[j] as f64) - (cur_w1[idx] as f64);
                dw3[idx] = (gf.v[j] as f64) - (cur_w3[idx] as f64);
            }
            for r in 0..hidden {
                if bmask[r] {
                    let idx = r * d_ff + slot;
                    dw2[idx] = w2_col[r] - (cur_w2[idx] as f64);
                }
            }
            w2_cols.push((w2_col, w2_norm));
        }

        // 5. Build ONE atomic multi-neuron overlay and verify all K neurons + decode top_neg_leaks.
        let mut tensor_deltas: BTreeMap<(String, String), Vec<f64>> = BTreeMap::new();
        tensor_deltas.insert((gate_ref.object.clone(), gate_ref.tensor.clone()), dw1);
        tensor_deltas.insert((dense.up.object.clone(), dense.up.tensor.clone()), dw3);
        tensor_deltas.insert((dense.down.object.clone(), dense.down.tensor.clone()), dw2);

        let label = format!("fit_swiglu_neurons(L{layer}, k={})", opts.neurons.len());
        let cand_ov = apply_dense_deltas_to_overlay(
            path,
            plan,
            overlay.external_overlay(),
            &tensor_deltas,
            label,
        )
        .map_err(|e| LqlError::exec("fit_swiglu_neurons build overlay failed", e))?;
        let total_overlay_frobenius_norm = cand_ov.integrity.delta_frobenius_norm;
        let max_ballast_drift = cand_ov.integrity.max_ballast_drift;

        let cand_overrides = cand_ov
            .clone_overrides()
            .map_err(|e| LqlError::exec("fit_swiglu_neurons clone overrides failed", e))?;
        let cand_source = OperandSource::overlaid(runtime.store(), &cand_overrides);
        let cand_ops = PreparedOperands::load_reusing(
            plan,
            cand_source,
            runtime.backend(),
            ExecutionSlice::Full,
            &orig_ops,
        )
        .map_err(|e| LqlError::exec("fit_swiglu_neurons prepare cand operands failed", e))?;

        let mut outcomes = Vec::with_capacity(prepared_neurons.len());
        for ((pn, (gf, cv, skip, neg_used)), (w2_col, w2_col_norm)) in
            prepared_neurons.iter().zip(fit_results).zip(w2_cols)
        {
            let nspec = &opts.neurons[pn.spec_idx];
            let sm = &resolved_slots[pn.spec_idx];
            let k_toks = pn.resolved_targets.len();
            let inv_jac = 1.0 / pn.jac_n as f64;
            let mut before_means = vec![0.0f64; k_toks];
            let mut after_means = vec![0.0f64; k_toks];
            for cap in pn.pos_caps.iter().take(pn.jac_n) {
                for (ki, &bl) in cap.before_logits.iter().enumerate() {
                    before_means[ki] += (bl as f64) * inv_jac;
                }
                let after_logits = eval_target_logits_resumed(
                    runtime,
                    &cand_ops,
                    soft_prompt.as_deref().map(|sp| sp.embeds.as_slice()),
                    &cap.prompt_ids,
                    layer,
                    last_layer,
                    cap.resume_rows.as_deref(),
                    &pn.target_ids,
                )?;
                for (ki, &al) in after_logits.iter().enumerate() {
                    after_means[ki] += (al as f64) * inv_jac;
                }
            }
            let token_outcomes: Vec<SwigluTokenDeltaOutcome> = pn
                .resolved_targets
                .iter()
                .enumerate()
                .map(|(ki, (tid, label, tgt))| {
                    let bm = before_means[ki] as f32;
                    let am = after_means[ki] as f32;
                    let actual = am - bm;
                    SwigluTokenDeltaOutcome {
                        token: label.clone(),
                        token_id: *tid,
                        target_delta: *tgt,
                        before_mean_logit: bm,
                        after_mean_logit: am,
                        actual_mean_delta: actual,
                        residual: actual - *tgt,
                    }
                })
                .collect();

            let (neg_rows, neg_meta) = filter_neg_traces(&x_neg_traces, &neg_trace_meta, &skip);
            let quant_safety = opts.check_quant_safety.then(|| {
                eval_quant_safety(
                    &gf.u,
                    &gf.v,
                    &w2_col,
                    gf.snr,
                    w1_t_max,
                    w3_t_max,
                    w2_t_max,
                    &pn.x_pos,
                    &neg_rows,
                    &pn.x_neg_prompts,
                )
            });
            let top_neg_leaks = decode_top_neg_leaks(
                tokenizer,
                &gf.u,
                &gf.v,
                &neg_rows,
                &neg_meta,
                &neg_trace_ids,
                &pn.x_neg_prompts,
                &pn.neg_prompt_ids,
                opts.top_neg_leaks_k,
            );

            let u_norm = gf.u.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let v_norm = gf.v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            outcomes.push(SwigluNeuronFitOutcome {
                id: nspec.id.clone(),
                slot: sm.slot,
                auto_selected: sm.auto_selected,
                auto_slot_ablation_kl: sm.ablation_kl,
                auto_slot_ablation_flips: sm.ablation_flips,
                focal_pass_applied: gf.focal_pass_applied,
                pos_samples: pn.x_pos.len(),
                neg_trace_samples_used: neg_used,
                neg_prompt_samples: pn.x_neg_prompts.len(),
                lbfgs_iterations: gf.iterations,
                final_loss: gf.final_loss,
                act_pos_mean: gf.act_pos_mean,
                act_pos_min: gf.act_pos_min,
                act_neg_trace_max: gf.act_neg_trace_max,
                act_neg_prompt_max: gf.act_neg_prompt_max,
                snr: gf.snr,
                u_norm,
                v_norm,
                w2_col_norm,
                cv,
                quant_safety,
                token_outcomes,
                top_neg_leaks,
            });
        }

        let applied = if !opts.dry_run {
            overlay.set_external_overlay(cand_ov);
            prepared_cache.clear_patched();
            true
        } else {
            false
        };

        Ok(MultiCoreResult {
            layer,
            shared_neg_trace_tokens: x_neg_traces.len(),
            resumed_passes,
            ballast_dims_zeroed,
            max_ballast_drift,
            total_overlay_frobenius_norm,
            applied,
            outcomes,
        })
    }
}
