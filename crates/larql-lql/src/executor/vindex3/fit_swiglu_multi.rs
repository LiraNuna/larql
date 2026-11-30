//! Single-capture multi-neuron SwiGLU gate synthesis (`fit_swiglu_neurons`) in RAM (`0 MB GPU`).
//!
//! Captures shared `neg_traces` `ffn_input[L]` ONCE (reusing `--ref-cache` `resume=L`), fits all
//! `K` sharp L-BFGS SiLU gates in parallel over the shared negative bank, solves all `K`
//! ballast-zeroed `post_ffn_norm → final_norm → lm_head` Jacobian `w2` columns, mounts one atomic
//! `ExternalWeightOverlay`, verifies all `K` neurons' logit shifts, and optionally runs inline
//! joint `diff_seq_kl_batch` + `diff_rollout` verification in the same transaction.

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
use super::dla_math::{load_two_rows, resolve_dla_target};
use super::fit_swiglu::{FitSwigluTokenDelta, SwigluTokenDeltaOutcome};
use super::fit_swiglu_capture::{
    capture_prompt_for_swiglu, capture_trace_ffn_inputs, compute_lm_head_mean_row,
    eval_target_logits_resumed, PosCapture,
};
use super::fit_swiglu_opt::{fit_silu_gate_lbfgs, solve_small_linear, GateFitParams};
use super::nullspace_math::NullspaceTraceSpec;
use super::solve_head_math::{build_ballast_masks, norm_vjp, scale_layer_u};
use super::{encode_raw_prompt, prepared_operands_for_session};
use crate::error::LqlError;
use crate::executor::{Backend, Session};

/// Specification for one neuron inside [`FitSwigluNeuronsOptions`].
#[derive(Debug, Clone)]
pub struct SwigluNeuronSpec {
    pub id: String,
    pub slot: usize,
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
}

/// Options controlling [`Session::fit_swiglu_neurons`].
#[derive(Debug, Clone)]
pub struct FitSwigluNeuronsOptions {
    pub layer: Option<usize>,
    pub neurons: Vec<SwigluNeuronSpec>,
    /// Shared protected negative traces captured ONCE at `layer` across all `K` neurons.
    pub neg_traces: Vec<NullspaceTraceSpec>,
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
    pub dry_run: bool,
    /// Optional inline `diff_seq_kl_batch` traces evaluated right after mounting all `K` neurons.
    pub verify_kl_traces: Vec<SeqKlBatchItem>,
    /// Optional inline `diff_rollout` check evaluated right after mounting all `K` neurons.
    pub verify_rollout: Option<DiffRolloutOptions>,
}

impl Default for FitSwigluNeuronsOptions {
    fn default() -> Self {
        Self {
            layer: None,
            neurons: Vec::new(),
            neg_traces: Vec::new(),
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
            dry_run: false,
            verify_kl_traces: Vec::new(),
            verify_rollout: None,
        }
    }
}

/// Per-neuron synthesis telemetry inside [`FitSwigluNeuronsReport`].
#[derive(Debug, Clone, Serialize)]
pub struct SwigluNeuronFitOutcome {
    pub id: String,
    pub slot: usize,
    pub pos_samples: usize,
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
    pub token_outcomes: Vec<SwigluTokenDeltaOutcome>,
}

/// Structured output of [`Session::fit_swiglu_neurons`].
#[derive(Debug, Clone, Serialize)]
pub struct FitSwigluNeuronsReport {
    pub layer: usize,
    pub neurons_fitted: usize,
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
}

impl Session {
    /// Synthesize `K` SwiGLU gates at `layer` in one single-capture transaction (parallel L-BFGS
    /// over shared `neg_traces`, atomic multi-slot overlay mount, and optional joint inline
    /// `diff_seq_kl_batch` + `diff_rollout` verification).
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

        let (layer, shared_neg_trace_tokens, resumed_passes, ballast_dims_zeroed, max_ballast_drift, total_overlay_frobenius_norm, applied, neuron_outcomes) =
            self.fit_swiglu_neurons_core(opts)?;

        // Optional joint post-install verification (runs directly against the newly mounted RAM overlay!).
        let verify_kl = if applied && !opts.verify_kl_traces.is_empty() {
            Some(self.diff_seq_kl_batch(&DiffSeqKlBatchOptions {
                items: opts.verify_kl_traces.clone(),
                workers: 2,
                ..DiffSeqKlBatchOptions::default()
            })?)
        } else {
            None
        };
        let verify_rollout = if applied {
            match &opts.verify_rollout {
                Some(ro_opts) => Some(self.diff_rollout(ro_opts)?),
                None => None,
            }
        } else {
            None
        };

        Ok(FitSwigluNeuronsReport {
            layer,
            neurons_fitted: neuron_outcomes.len(),
            shared_neg_trace_tokens,
            resumed_passes,
            ballast_dims_zeroed,
            max_ballast_drift,
            total_overlay_frobenius_norm,
            applied,
            neurons: neuron_outcomes,
            verify_kl,
            verify_rollout,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    #[allow(clippy::type_complexity)]
    fn fit_swiglu_neurons_core(
        &mut self,
        opts: &FitSwigluNeuronsOptions,
    ) -> Result<
        (
            usize,
            usize,
            usize,
            usize,
            f64,
            f64,
            bool,
            Vec<SwigluNeuronFitOutcome>,
        ),
        LqlError,
    > {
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
        for (i, n) in opts.neurons.iter().enumerate() {
            if n.slot >= d_ff {
                return Err(LqlError::Execution(format!(
                    "fit_swiglu_neurons: neurons[{i}] slot {} out of range for L{layer} width {d_ff}",
                    n.slot
                )));
            }
            if !seen_slots.insert(n.slot) {
                return Err(LqlError::Execution(format!(
                    "fit_swiglu_neurons: duplicate slot {} in `neurons`",
                    n.slot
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
        let state_fp = prefix_state_fingerprint(orig_key.as_ref(), soft_prompt.as_deref(), layer);
        let orig_source = match &orig_overrides {
            Some(ov) => OperandSource::overlaid(runtime.store(), ov),
            None => runtime.operands(),
        };
        let last_layer = num_layers - 1;
        let mut resumed_passes = 0usize;

        // 1. Capture shared `neg_traces` ONCE!
        let mut x_neg_traces: Vec<(Vec<f32>, f64)> = Vec::new();
        for tr in &opts.neg_traces {
            let prompt_ids = encode_raw_prompt(tokenizer, &tr.text, *bos_token)?;
            if prompt_ids.is_empty() {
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
            for row in rows {
                x_neg_traces.push((row, w));
            }
        }

        // 2. Capture per-neuron `pos_prompts` & `neg_prompts` (reusing cached `resume=L`).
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
                let need_jac = pi < jac_n;
                let (cap, resumed) = capture_prompt_for_swiglu(
                    runtime,
                    &orig_ops,
                    prepared_cache,
                    state_fp.as_deref(),
                    soft_prompt.as_deref().map(|sp| sp.embeds.as_slice()),
                    &prompt_ids,
                    layer,
                    last_layer,
                    need_jac,
                    need_jac.then_some(target_ids.as_slice()),
                )?;
                if resumed {
                    resumed_passes += 1;
                }
                pos_caps.push(cap);
            }
            let x_pos: Vec<Vec<f32>> = pos_caps.iter().map(|c| c.ffn_in_last.clone()).collect();
            let hnw = nspec.hard_neg_weight.unwrap_or(opts.hard_neg_weight).max(1e-6);
            let mut x_neg_prompts = Vec::with_capacity(nspec.neg_prompts.len());
            for (ni, pr) in nspec.neg_prompts.iter().enumerate() {
                let prompt_ids = encode_raw_prompt(tokenizer, pr, *bos_token)?;
                if prompt_ids.is_empty() {
                    return Err(LqlError::Execution(format!(
                        "fit_swiglu_neurons: `{}` neg_prompts[{ni}] encoded to zero tokens",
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
                    false,
                    None,
                )?;
                if resumed {
                    resumed_passes += 1;
                }
                x_neg_prompts.push((cap.ffn_in_last, hnw));
            }
            prepared_neurons.push(PreparedNeuronData {
                spec_idx: si,
                resolved_targets,
                target_ids,
                jac_n,
                pos_caps,
                x_pos,
                x_neg_prompts,
            });
        }

        // 3. Fit all K L-BFGS SiLU gates in parallel over the single shared `x_neg_traces`!
        let gate_fits: Vec<_> = prepared_neurons
            .par_iter()
            .map(|pn| {
                let nspec = &opts.neurons[pn.spec_idx];
                fit_silu_gate_lbfgs(
                    &pn.x_pos,
                    &x_neg_traces,
                    &pn.x_neg_prompts,
                    &GateFitParams {
                        pos_tgt: nspec.pos_tgt.unwrap_or(opts.pos_tgt),
                        neg_tgt: nspec.neg_tgt.unwrap_or(opts.neg_tgt),
                        l2: nspec.l2.unwrap_or(opts.l2),
                        neg_weight: nspec.neg_weight.unwrap_or(opts.neg_weight),
                        max_iter: nspec.max_iter.unwrap_or(opts.max_iter),
                    },
                )
            })
            .collect();

        // 4. Compute shared ballast mask & vocab-mean lm_head row ONCE, then solve all K w2 cols.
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

        let mut dw1 = vec![0.0f64; d_ff * hidden];
        let mut dw3 = vec![0.0f64; d_ff * hidden];
        let mut dw2 = vec![0.0f64; hidden * d_ff];
        let mut w2_norms = Vec::with_capacity(prepared_neurons.len());

        for (pn, gf) in prepared_neurons.iter().zip(&gate_fits) {
            let nspec = &opts.neurons[pn.spec_idx];
            let k_toks = pn.resolved_targets.len();
            let mut u_rows = Vec::with_capacity(k_toks);
            for &(tid, _, _) in &pn.resolved_targets {
                let mut row = orig_ops
                    .select_output_head(&[tid])
                    .and_then(|h| h.row_f32(0))
                    .or_else(|_| {
                        load_two_rows(
                            &orig_source,
                            &output_op.projection,
                            tid as usize,
                            tid as usize,
                            vocab_size,
                            hidden,
                        )
                        .map(|(r, _)| r)
                    })
                    .map_err(|e| LqlError::exec("fit_swiglu_neurons load lm_head row failed", e))?;
                if let Some(ref mean_r) = mean_head_row {
                    for (dst, &m) in row.iter_mut().zip(mean_r) {
                        *dst -= m;
                    }
                }
                if logit_mult != 1.0 {
                    for dst in &mut row {
                        *dst *= logit_mult;
                    }
                }
                u_rows.push(row);
            }

            let mut g_rows = vec![vec![0.0f64; hidden]; k_toks];
            let inv_jac = 1.0 / pn.jac_n as f64;
            for cap in pn.pos_caps.iter().take(pn.jac_n) {
                let pre_final = cap.final_pre_last.as_ref().expect("captured final_pre_last");
                let down_out = cap.down_out_last.as_ref();
                for (ki, u_tok) in u_rows.iter().enumerate() {
                    let u_eff = match &plan.final_norm {
                        Some(norm) => norm_vjp(&orig_source, norm, pre_final, u_tok)
                            .map_err(|e| LqlError::exec("fit_swiglu_neurons final_norm VJP", e))?,
                        None => u_tok.clone(),
                    };
                    let mut u_l = scale_layer_u(&u_eff, lp, &orig_source);
                    if let (Some(post_norm), Some(dout)) = (&lp.post_ffn_norm, down_out) {
                        u_l = norm_vjp(&orig_source, post_norm, dout, &u_l)
                            .map_err(|e| LqlError::exec("fit_swiglu_neurons post_ffn_norm VJP", e))?;
                    }
                    for r in 0..hidden {
                        if bmask[r] {
                            g_rows[ki][r] += (u_l[r] as f64) * inv_jac;
                        }
                    }
                }
            }

            let ridge = nspec.w2_ridge.unwrap_or(opts.w2_ridge).max(1e-12);
            let mut ggt = vec![vec![0.0f64; k_toks]; k_toks];
            for i in 0..k_toks {
                for j in i..k_toks {
                    let mut s: f64 = g_rows[i].iter().zip(&g_rows[j]).map(|(a, b)| a * b).sum();
                    if i == j {
                        s += ridge;
                    }
                    ggt[i][j] = s;
                    ggt[j][i] = s;
                }
            }
            let act_denom = gf.act_pos_mean.abs().max(1e-4);
            let sign = if gf.act_pos_mean < 0.0 { -1.0 } else { 1.0 };
            let rhs: Vec<f64> = pn
                .resolved_targets
                .iter()
                .map(|&(_, _, d)| sign * (d as f64) / act_denom)
                .collect();
            let coeff = solve_small_linear(ggt, rhs)
                .map_err(|e| LqlError::Execution(format!("fit_swiglu_neurons `{}`: {e}", nspec.id)))?;

            let mut w2_col = vec![0.0f64; hidden];
            for (ki, &c) in coeff.iter().enumerate() {
                for r in 0..hidden {
                    if bmask[r] {
                        w2_col[r] += c * g_rows[ki][r];
                    }
                }
            }
            let mut w2_norm = w2_col.iter().map(|x| x * x).sum::<f64>().sqrt();
            if let Some(cap_norm) = nspec.max_w2_norm.or(opts.max_w2_norm) {
                if cap_norm > 0.0 && w2_norm > cap_norm {
                    let sc = cap_norm / w2_norm;
                    for v in &mut w2_col {
                        *v *= sc;
                    }
                    w2_norm = cap_norm;
                }
            }
            w2_norms.push(w2_norm);

            let slot = nspec.slot;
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
        }

        // 5. Build ONE atomic multi-neuron overlay and verify all K neurons in RAM!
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
        for ((pn, gf), w2_col_norm) in prepared_neurons.iter().zip(&gate_fits).zip(w2_norms) {
            let nspec = &opts.neurons[pn.spec_idx];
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
            let u_norm = gf.u.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let v_norm = gf.v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            outcomes.push(SwigluNeuronFitOutcome {
                id: nspec.id.clone(),
                slot: nspec.slot,
                pos_samples: pn.x_pos.len(),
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
                token_outcomes,
            });
        }

        let applied = if !opts.dry_run {
            overlay.set_external_overlay(cand_ov);
            prepared_cache.clear_patched();
            true
        } else {
            false
        };

        Ok((
            layer,
            x_neg_traces.len(),
            resumed_passes,
            ballast_dims_zeroed,
            max_ballast_drift,
            total_overlay_frobenius_norm,
            applied,
            outcomes,
        ))
    }
}
