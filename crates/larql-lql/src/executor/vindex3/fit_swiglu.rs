//! Native nonlinear SwiGLU gate synthesis (`fit_swiglu_neuron`) in Rust RAM (`0 MB GPU`).
//!
//! Captures `ffn_input[L]` (`pre_ffn_norm(h)`) from cached `resume=L` states, fits a sharp
//! max-margin SwiGLU gate `(u, v)` (`w1[slot]`, `w3[slot]`) via L-BFGS, computes the exact
//! ballast-zeroed `post_ffn_norm → final_norm → lm_head` minimum-norm Jacobian `w2[:, slot]`
//! column, installs `(w1, w3, w2)` directly into the active in-RAM `ExternalWeightOverlay`,
//! and verifies exact post-edit logit deltas before `diff_seq_kl` / `export_overlay_safetensors`.

use std::collections::{BTreeMap, BTreeSet};

use larql_vindex::format::vindex3::knowledge::apply_dense_deltas_to_overlay;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use larql_vindex::format::vindex3::opplan::LayerFfn;
use serde::Serialize;

use super::disk_cache::prefix_state_fingerprint;
use super::dla_math::{load_two_rows, resolve_dla_target};
use super::fit_swiglu_capture::{
    capture_prompt_for_swiglu, capture_trace_ffn_inputs, compute_lm_head_mean_row,
    eval_target_logits_resumed, PosCapture,
};
use super::fit_swiglu_opt::{
    fit_silu_gate_lbfgs, round_f64_to_bf16, solve_small_linear, GateFitParams,
};
use super::nullspace_math::NullspaceTraceSpec;
use super::solve_head_math::{build_ballast_masks, norm_vjp, scale_layer_u};
use super::{encode_raw_prompt, prepared_operands_for_session};
use crate::ast::DlaTarget;
use crate::error::LqlError;
use crate::executor::{Backend, Session};

/// One target token logit shift `(token -> desired Δlogit)` for `fit_swiglu_neuron`.
#[derive(Debug, Clone)]
pub struct FitSwigluTokenDelta {
    pub target: DlaTarget,
    pub delta: f32,
}

/// Options controlling [`Session::fit_swiglu_neuron`].
#[derive(Debug, Clone)]
pub struct FitSwigluNeuronOptions {
    /// Target FFN layer (defaults to final layer `num_layers - 1`).
    pub layer: Option<usize>,
    /// Existing FFN neuron slot index (`0..intermediate_size`) to overwrite.
    pub slot: usize,
    /// Positive prompts whose final position activates the synthesized gate.
    pub pos_prompts: Vec<String>,
    /// Negative traces (all positions suppressed by the gate).
    pub neg_traces: Vec<NullspaceTraceSpec>,
    /// Optional high-priority hard-negative prompts (final position suppressed with `hard_neg_weight`).
    pub neg_prompts: Vec<String>,
    /// Desired logit shifts when the neuron fires at `act_pos_mean`.
    pub token_deltas: Vec<FitSwigluTokenDelta>,
    pub pos_tgt: f64,
    pub neg_tgt: f64,
    pub l2: f64,
    pub neg_weight: f64,
    pub hard_neg_weight: f64,
    pub max_iter: usize,
    pub w2_ridge: f64,
    pub max_w2_norm: Option<f64>,
    pub jacobian_samples: usize,
    /// Subtract vocab-mean `lm_head` row so deltas match `logits[tid] - logits.mean()`.
    pub center_vocab: bool,
    /// Zero ballast rows (`|post_ffn_norm| < 1e-3` or `|final_norm| < 1e-3`) in `Δw2`.
    pub zero_ballast: bool,
    /// Snap `(w1, w3)` to IEEE-754 `bf16`, refit `w2` on `bf16` activations, and snap `w2` to `bf16`.
    pub round_weights_bf16: bool,
    /// Run a 2nd L-BFGS pass upweighting the top-`focal_top_k` hardest negatives by `focal_boost`.
    pub focal_pass: bool,
    pub focal_top_k: usize,
    pub focal_boost: f64,
    pub dry_run: bool,
}

impl Default for FitSwigluNeuronOptions {
    fn default() -> Self {
        Self {
            layer: None,
            slot: 0,
            pos_prompts: Vec::new(),
            neg_traces: Vec::new(),
            neg_prompts: Vec::new(),
            token_deltas: Vec::new(),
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
            dry_run: false,
        }
    }
}

/// Verification outcome for one target token averaged over the Jacobian sample prompts.
#[derive(Debug, Clone, Serialize)]
pub struct SwigluTokenDeltaOutcome {
    pub token: String,
    pub token_id: u32,
    pub target_delta: f32,
    pub before_mean_logit: f32,
    pub after_mean_logit: f32,
    pub actual_mean_delta: f32,
    pub residual: f32,
}

/// Structured output of [`Session::fit_swiglu_neuron`].
#[derive(Debug, Clone, Serialize)]
pub struct FitSwigluNeuronReport {
    pub layer: usize,
    pub slot: usize,
    pub pos_samples: usize,
    pub neg_trace_tokens: usize,
    pub neg_prompt_samples: usize,
    pub resumed_passes: usize,
    pub lbfgs_iterations: usize,
    pub final_loss: f64,
    pub grad_norm: f64,
    pub act_pos_mean: f64,
    pub act_pos_min: f64,
    pub act_neg_trace_max: f64,
    pub act_neg_prompt_max: f64,
    pub snr: f64,
    pub u_norm: f64,
    pub v_norm: f64,
    pub w2_col_norm: f64,
    pub ballast_dims_zeroed: usize,
    pub max_ballast_drift: f64,
    pub total_overlay_frobenius_norm: f64,
    pub applied: bool,
    pub token_outcomes: Vec<SwigluTokenDeltaOutcome>,
    pub elapsed_ms: f64,
}

impl Session {
    /// Synthesize a sharp nonlinear SwiGLU gate `(w1[slot], w3[slot])` + exact ballast-zeroed
    /// `post_ffn_norm → final_norm → lm_head` Jacobian `w2[:, slot]` directly in RAM (`0 MB GPU`).
    pub fn fit_swiglu_neuron(
        &mut self,
        opts: &FitSwigluNeuronOptions,
    ) -> Result<FitSwigluNeuronReport, LqlError> {
        if opts.pos_prompts.is_empty() {
            return Err(LqlError::Execution(
                "fit_swiglu_neuron requires at least one `pos_prompts` entry".into(),
            ));
        }
        if opts.neg_traces.is_empty() && opts.neg_prompts.is_empty() {
            return Err(LqlError::Execution(
                "fit_swiglu_neuron requires `neg_traces` or `neg_prompts`".into(),
            ));
        }
        if opts.token_deltas.is_empty() {
            return Err(LqlError::Execution(
                "fit_swiglu_neuron requires at least one `token_deltas` entry".into(),
            ));
        }
        let start = std::time::Instant::now();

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
                "fit_swiglu_neuron requires a bound VINDEX3 container".into(),
            ));
        };
        let tokenizer = tokenizer.as_ref().ok_or_else(|| {
            LqlError::Execution("fit_swiglu_neuron requires a tokenizer in VINDEX3".into())
        })?;
        let plan = runtime.plan();
        if !plan.residual_topology.is_single_stream() {
            return Err(LqlError::Execution(
                "fit_swiglu_neuron requires a single-stream residual topology".into(),
            ));
        }
        let num_layers = plan.layers.len();
        if num_layers == 0 {
            return Err(LqlError::Execution(
                "fit_swiglu_neuron: model has zero layers".into(),
            ));
        }
        let layer = opts.layer.unwrap_or(num_layers - 1);
        if layer >= num_layers {
            return Err(LqlError::Execution(format!(
                "fit_swiglu_neuron: layer {layer} out of range (model has {num_layers} layers)"
            )));
        }
        let lp = &plan.layers[layer];
        let dense = lp.ffn.as_ref().and_then(LayerFfn::dense).ok_or_else(|| {
            LqlError::Execution(format!("fit_swiglu_neuron: layer {layer} has no dense FFN"))
        })?;
        let gate_ref = dense.gate.as_ref().ok_or_else(|| {
            LqlError::Execution(format!(
                "fit_swiglu_neuron: layer {layer} FFN is not gated (missing gate/w1 projection)"
            ))
        })?;
        let hidden = dense.down.shape[0];
        let d_ff = dense.down.shape[1];
        if opts.slot >= d_ff {
            return Err(LqlError::Execution(format!(
                "fit_swiglu_neuron: slot {} out of range for L{layer} width {d_ff}",
                opts.slot
            )));
        }
        let output_op = plan.output.as_ref().ok_or_else(|| {
            LqlError::Execution("fit_swiglu_neuron: component carries no output head".into())
        })?;
        let vocab_size = output_op.projection.shape[0];
        let logit_mult = output_op.multiplier.unwrap_or(1.0) as f32;

        // Resolve target tokens & desired deltas.
        let mut resolved_targets: Vec<(u32, String, f32)> =
            Vec::with_capacity(opts.token_deltas.len());
        for td in &opts.token_deltas {
            let (tid, label) =
                resolve_dla_target(tokenizer, &td.target, "token_deltas", vocab_size)?;
            resolved_targets.push((tid, label, td.delta));
        }
        let target_ids: Vec<u32> = resolved_targets.iter().map(|(id, _, _)| *id).collect();

        let (orig_ops, orig_overrides, orig_key) =
            prepared_operands_for_session(runtime, overlay, prepared_cache)?;
        let soft_prompt = prepared_cache.soft_prompt();
        let state_fp =
            prefix_state_fingerprint(plan, orig_key.as_ref(), soft_prompt.as_deref(), layer);
        let orig_source = match &orig_overrides {
            Some(ov) => OperandSource::overlaid(runtime.store(), ov),
            None => runtime.operands(),
        };

        let last_layer = num_layers - 1;
        let jac_n = opts.jacobian_samples.max(1).min(opts.pos_prompts.len());
        let mut resumed_passes = 0usize;

        // 1. Capture `ffn_input[layer]` on `pos_prompts` (plus Jacobian taps on first `jac_n`).
        let mut pos_caps: Vec<PosCapture> = Vec::with_capacity(opts.pos_prompts.len());
        for (pi, pr) in opts.pos_prompts.iter().enumerate() {
            let prompt_ids = encode_raw_prompt(tokenizer, pr, *bos_token)?;
            if prompt_ids.is_empty() {
                return Err(LqlError::Execution(format!(
                    "fit_swiglu_neuron: pos_prompts[{pi}] encoded to zero tokens"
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

        // 2. Capture `ffn_input[layer]` on `neg_traces` (all positions) and `neg_prompts` (last pos).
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

        let mut x_neg_prompts: Vec<(Vec<f32>, f64)> = Vec::with_capacity(opts.neg_prompts.len());
        let hnw = opts.hard_neg_weight.max(1e-6);
        for (ni, pr) in opts.neg_prompts.iter().enumerate() {
            let prompt_ids = encode_raw_prompt(tokenizer, pr, *bos_token)?;
            if prompt_ids.is_empty() {
                return Err(LqlError::Execution(format!(
                    "fit_swiglu_neuron: neg_prompts[{ni}] encoded to zero tokens"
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

        let x_pos: Vec<Vec<f32>> = pos_caps.iter().map(|c| c.ffn_in_last.clone()).collect();

        // 3. Fit sharp nonlinear SiLU gate `(u, v)` via convex L-BFGS.
        let gate_fit = fit_silu_gate_lbfgs(
            &x_pos,
            &x_neg_traces,
            &x_neg_prompts,
            &GateFitParams {
                pos_tgt: opts.pos_tgt,
                neg_tgt: opts.neg_tgt,
                l2: opts.l2,
                neg_weight: opts.neg_weight,
                max_iter: opts.max_iter,
                focal_top_k: if opts.focal_pass { opts.focal_top_k } else { 0 },
                focal_boost: opts.focal_boost,
                round_weights_bf16: opts.round_weights_bf16,
                ridge_v: false,
                ridge_v_alpha: 0.1,
                ridge_v_lambda: 1e-2,
            },
        );
        let u_norm = gate_fit
            .u
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        let v_norm = gate_fit
            .v
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();

        // 4. Compute exact ballast-zeroed `post_ffn_norm -> final_norm -> lm_head` Jacobian for `w2`.
        let layer_set: BTreeSet<usize> = [layer].into_iter().collect();
        let (masks, ballast_dims_zeroed) = build_ballast_masks(
            plan,
            &orig_source,
            &layer_set,
            hidden,
            opts.zero_ballast,
            true,
        );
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

        let k_toks = resolved_targets.len();
        let mut u_rows: Vec<Vec<f32>> = Vec::with_capacity(k_toks);
        for &(tid, _, _) in &resolved_targets {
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
                .map_err(|e| LqlError::exec("fit_swiglu_neuron load lm_head row failed", e))?;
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

        let mut g_rows: Vec<Vec<f64>> = vec![vec![0.0f64; hidden]; k_toks];
        let inv_jac = 1.0 / jac_n as f64;
        for cap in pos_caps.iter().take(jac_n) {
            let pre_final = cap
                .final_pre_last
                .as_ref()
                .expect("captured final_pre_last");
            let down_out = cap.down_out_last.as_ref();
            for (ki, u_tok) in u_rows.iter().enumerate() {
                let u_eff = match &plan.final_norm {
                    Some(norm) => norm_vjp(&orig_source, norm, pre_final, u_tok).map_err(|e| {
                        LqlError::exec("fit_swiglu_neuron final_norm VJP failed", e)
                    })?,
                    None => u_tok.clone(),
                };
                let mut u_l = scale_layer_u(&u_eff, lp, &orig_source);
                if let (Some(post_norm), Some(dout)) = (&lp.post_ffn_norm, down_out) {
                    u_l = norm_vjp(&orig_source, post_norm, dout, &u_l).map_err(|e| {
                        LqlError::exec("fit_swiglu_neuron post_ffn_norm VJP failed", e)
                    })?;
                }
                for r in 0..hidden {
                    if bmask[r] {
                        g_rows[ki][r] += (u_l[r] as f64) * inv_jac;
                    }
                }
            }
        }

        // Minimum-norm pseudoinverse: `(G G^T + w2_ridge * I) coeff = delta_vec / max(act_pos, 1e-4)`.
        let mut ggt = vec![vec![0.0f64; k_toks]; k_toks];
        for i in 0..k_toks {
            for j in i..k_toks {
                let mut s: f64 = g_rows[i].iter().zip(&g_rows[j]).map(|(a, b)| a * b).sum();
                if i == j {
                    s += opts.w2_ridge.max(1e-12);
                }
                ggt[i][j] = s;
                ggt[j][i] = s;
            }
        }
        let act_denom = gate_fit.act_pos_mean.abs().max(1e-4);
        let sign = if gate_fit.act_pos_mean < 0.0 {
            -1.0
        } else {
            1.0
        };
        let rhs: Vec<f64> = resolved_targets
            .iter()
            .map(|&(_, _, d)| sign * (d as f64) / act_denom)
            .collect();
        let coeff = solve_small_linear(ggt, rhs)
            .map_err(|e| LqlError::Execution(format!("fit_swiglu_neuron: {e}")))?;

        let mut w2_col = vec![0.0f64; hidden];
        for (ki, &c) in coeff.iter().enumerate() {
            for r in 0..hidden {
                if bmask[r] {
                    w2_col[r] += c * g_rows[ki][r];
                }
            }
        }
        let mut w2_col_norm = w2_col.iter().map(|x| x * x).sum::<f64>().sqrt();
        if let Some(cap_norm) = opts.max_w2_norm {
            if cap_norm > 0.0 && w2_col_norm > cap_norm {
                let sc = cap_norm / w2_col_norm;
                for v in &mut w2_col {
                    *v *= sc;
                }
            }
        }
        if opts.round_weights_bf16 {
            for v in &mut w2_col {
                *v = round_f64_to_bf16(*v);
            }
        }
        w2_col_norm = w2_col.iter().map(|x| x * x).sum::<f64>().sqrt();

        // 5. Build sparse tensor deltas relative to current weights (zeroing ballast rows of `Δw2`).
        let cur_w1 = orig_source
            .load(gate_ref)
            .map_err(|e| LqlError::exec("fit_swiglu_neuron load w1 failed", e))?;
        let cur_w3 = orig_source
            .load(&dense.up)
            .map_err(|e| LqlError::exec("fit_swiglu_neuron load w3 failed", e))?;
        let cur_w2 = orig_source
            .load(&dense.down)
            .map_err(|e| LqlError::exec("fit_swiglu_neuron load w2 failed", e))?;

        let slot = opts.slot;
        let mut dw1 = vec![0.0f64; d_ff * hidden];
        let mut dw3 = vec![0.0f64; d_ff * hidden];
        for j in 0..hidden {
            let idx = slot * hidden + j;
            dw1[idx] = (gate_fit.u[j] as f64) - (cur_w1[idx] as f64);
            dw3[idx] = (gate_fit.v[j] as f64) - (cur_w3[idx] as f64);
        }
        let mut dw2 = vec![0.0f64; hidden * d_ff];
        for r in 0..hidden {
            if bmask[r] {
                let idx = r * d_ff + slot;
                dw2[idx] = w2_col[r] - (cur_w2[idx] as f64);
            }
        }

        let mut tensor_deltas: BTreeMap<(String, String), Vec<f64>> = BTreeMap::new();
        tensor_deltas.insert((gate_ref.object.clone(), gate_ref.tensor.clone()), dw1);
        tensor_deltas.insert((dense.up.object.clone(), dense.up.tensor.clone()), dw3);
        tensor_deltas.insert((dense.down.object.clone(), dense.down.tensor.clone()), dw2);

        let label = format!("fit_swiglu_neuron(L{layer}:{slot})");
        let cand_ov = apply_dense_deltas_to_overlay(
            path,
            plan,
            overlay.external_overlay(),
            &tensor_deltas,
            label,
        )
        .map_err(|e| LqlError::exec("fit_swiglu_neuron build overlay failed", e))?;
        let total_overlay_frobenius_norm = cand_ov.integrity.delta_frobenius_norm;
        let max_ballast_drift = cand_ov.integrity.max_ballast_drift;

        // 6. Verify exact post-edit target logits in RAM (resuming directly at `layer`!).
        let cand_overrides = cand_ov
            .clone_overrides()
            .map_err(|e| LqlError::exec("fit_swiglu_neuron clone overrides failed", e))?;
        let cand_source = OperandSource::overlaid(runtime.store(), &cand_overrides);
        let cand_ops = PreparedOperands::load_reusing(
            plan,
            cand_source,
            runtime.backend(),
            ExecutionSlice::Full,
            &orig_ops,
        )
        .map_err(|e| LqlError::exec("fit_swiglu_neuron prepare cand operands failed", e))?;

        let mut before_means = vec![0.0f64; k_toks];
        let mut after_means = vec![0.0f64; k_toks];
        for cap in pos_caps.iter().take(jac_n) {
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
                &target_ids,
            )?;
            for (ki, &al) in after_logits.iter().enumerate() {
                after_means[ki] += (al as f64) * inv_jac;
            }
        }

        let token_outcomes: Vec<SwigluTokenDeltaOutcome> = resolved_targets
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

        let applied = if !opts.dry_run {
            overlay.set_external_overlay(cand_ov);
            prepared_cache.clear_patched();
            true
        } else {
            false
        };

        Ok(FitSwigluNeuronReport {
            layer,
            slot,
            pos_samples: x_pos.len(),
            neg_trace_tokens: x_neg_traces.len(),
            neg_prompt_samples: x_neg_prompts.len(),
            resumed_passes,
            lbfgs_iterations: gate_fit.iterations,
            final_loss: gate_fit.final_loss,
            grad_norm: gate_fit.grad_norm,
            act_pos_mean: gate_fit.act_pos_mean,
            act_pos_min: gate_fit.act_pos_min,
            act_neg_trace_max: gate_fit.act_neg_trace_max,
            act_neg_prompt_max: gate_fit.act_neg_prompt_max,
            snr: gate_fit.snr,
            u_norm,
            v_norm,
            w2_col_norm,
            ballast_dims_zeroed,
            max_ballast_drift,
            total_overlay_frobenius_norm,
            applied,
            token_outcomes,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}
