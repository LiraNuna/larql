//! Closed-form protected attention-head surgical editor (`solve_head_delta`).
//!
//! Solves the minimum-Frobenius-norm constrained least-squares update across selected attention
//! heads' `o_proj` slices `S = {(l, h)}`:
//!
//! ```text
//!   min  sum_{(l,h) in S} ||ΔW_{l,h}||_F^2
//!   s.t. Δlogit_diff(target_i)    >= desired_delta_i   (target constraints)
//!        Δlogit_diff(protected_j) == 0                 (hard zero-drift constraints)
//!        ΔW_{l,h}[r, :]           == 0                 for all ballast rows r
//! ```
//!
//! Uses the exact Kronecker-factored Gram matrix `G_{k,q} = sum_{(l,h)} (ũ_{k,l}·ũ_{q,l})(a_{k,l,h}·a_{q,l,h})`
//! (solving an `m × m` linear system in microseconds!) plus `1..=5` Newton refinement steps
//! resuming directly from `min_edit_layer`, then mounts the solved BF16 overlay live in RAM
//! ready for `diff_seq_kl` or `export_overlay_safetensors`.

use std::collections::{BTreeMap, BTreeSet};

use larql_vindex::format::vindex3::knowledge::apply_dense_deltas_to_overlay;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use larql_vindex::format::vindex3::opplan::LayerFfn;
use serde::Serialize;

use super::nullspace_math::{NullspaceTokenWeightRule, NullspaceTraceSpec};
use super::solve_head_math::{
    assemble_solver_tensor_deltas, build_ballast_masks, compile_solver_probes, dot_slice_f64,
    group_unique_prompts, observe_probes_dedup,
};
use super::solve_head_nullspace::build_solver_nullspace_projectors;
use super::solve_head_qp::{constraint_violation, solve_dual_qp, ConstraintKind};
use super::prepared_operands_for_session;
use crate::ast::DlaTarget;
use crate::error::LqlError;
use crate::executor::{Backend, Session};

/// One target logit-margin constraint for [`Session::solve_head_delta`].
#[derive(Debug, Clone)]
pub struct SolveTargetConstraint {
    pub id: String,
    pub prompt: String,
    pub target_a: DlaTarget,
    pub target_b: DlaTarget,
    /// Desired minimum margin `logit(A) - logit(B) >= target_margin`.
    pub target_margin: Option<f32>,
    /// Desired maximum margin `logit(A) - logit(B) <= max_margin`.
    pub max_margin: Option<f32>,
    /// Explicit desired shift `Δ(logit(A) - logit(B)) == target_delta` (if neither margin is set).
    pub target_delta: Option<f32>,
}

/// One protected zero-drift constraint (`Δ(logit(A) - logit(B)) == 0.0`).
#[derive(Debug, Clone)]
pub struct SolveProtectedConstraint {
    pub id: String,
    pub prompt: String,
    pub target_a: DlaTarget,
    pub target_b: DlaTarget,
}

/// Solver hyperparameters and safety guards for [`Session::solve_head_delta`].
#[derive(Debug, Clone)]
pub struct SolveHeadDeltaOptions {
    pub heads: Vec<(usize, usize)>,
    /// Existing dense FFN `w2` down-projection columns `(layer, col)` to edit jointly or alone.
    pub ffn_columns: Vec<(usize, usize)>,
    pub ridge: f64,
    pub protected_ridge: f64,
    pub max_delta_norm: Option<f64>,
    pub steps: usize,
    pub tol: f32,
    pub zero_ballast: bool,
    pub dry_run: bool,
    /// Optional protected text traces used to build per-layer AlphaEdit nullspace projectors
    /// `P_⊥^(L) = λ (C_prot^(L) + λ I)^(-1)` directly inside the solver (`ΔW = ΔZ · P_⊥`).
    pub nullspace_traces: Vec<NullspaceTraceSpec>,
    /// Optional token-level covariance upweighting rules (e.g. `contains_any: [".", "\n", ":"]`).
    pub nullspace_token_weights: Vec<NullspaceTokenWeightRule>,
    /// Relative ridge damping `λ = nullspace_rel_lam * (tr(C) / d)` (default `0.02`).
    pub nullspace_rel_lam: f64,
    /// Build/apply independent per-head `d_h × d_h` block-diagonal projectors (`~256×` faster!).
    pub nullspace_block_diagonal: bool,
    /// Optional precomputed `.safetensors` projector file (from `nullspace_project_overlay` or `save_projector_path`).
    pub projector_path: Option<String>,
    /// Optional output `.safetensors` path saving projectors built from `nullspace_traces` for reuse.
    pub save_projector_path: Option<String>,
}

/// Verified before/after outcome on one target or protected probe.
#[derive(Debug, Clone, Serialize)]
pub struct SolvedProbeOutcome {
    pub id: String,
    pub kind: &'static str,
    pub target_a: String,
    pub target_b: String,
    pub before_logit_diff: f32,
    pub desired_logit_diff: f32,
    pub after_logit_diff: f32,
    pub actual_delta: f32,
    pub residual: f32,
}

/// Per-head Frobenius norm of the solved `ΔW_o` edit.
#[derive(Debug, Clone, Serialize)]
pub struct SolvedHeadDeltaStat {
    pub layer: usize,
    pub head: usize,
    pub delta_frobenius_norm: f64,
}

/// Per-column L2 norm of the solved dense FFN `Δw2[:, col]` edit.
#[derive(Debug, Clone, Serialize)]
pub struct SolvedColumnDeltaStat {
    pub layer: usize,
    pub column: usize,
    pub delta_l2_norm: f64,
}

/// Concise top-level summary for one target probe (`targets[]`).
#[derive(Debug, Clone, Serialize)]
pub struct SolvedTargetSummary {
    pub id: String,
    pub before: f32,
    pub after: f32,
    pub target: f32,
    pub delta: f32,
    pub residual: f32,
    pub satisfied: bool,
}

/// Concise top-level summary for one protected probe (`protected[]`).
#[derive(Debug, Clone, Serialize)]
pub struct SolvedProtectedSummary {
    pub id: String,
    pub before: f32,
    pub after: f32,
    pub delta: f32,
}

/// Structured output of [`Session::solve_head_delta`].
#[derive(Debug, Clone, Serialize)]
pub struct SolveHeadDeltaReport {
    pub heads_edited: Vec<(usize, usize)>,
    pub ffn_columns_edited: Vec<(usize, usize)>,
    pub steps_run: usize,
    pub unique_prompts_observed: usize,
    pub applied: bool,
    pub applied_delta_norm: f64,
    pub edit_frobenius_norm: f64,
    pub total_overlay_frobenius_norm: f64,
    pub max_ballast_drift: f64,
    pub ballast_rows_zeroed: usize,
    pub max_target_residual: f32,
    pub max_protected_drift: f32,
    pub nullspace_active: bool,
    pub nullspace_tokens_collected: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nullspace_protected_rms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved_projector_path: Option<String>,
    pub per_head_norms: Vec<SolvedHeadDeltaStat>,
    pub per_column_norms: Vec<SolvedColumnDeltaStat>,
    pub targets: Vec<SolvedTargetSummary>,
    pub protected: Vec<SolvedProtectedSummary>,
    pub probes: Vec<SolvedProbeOutcome>,
    pub elapsed_ms: f64,
}

impl Session {
    /// Solve a closed-form protected minimum-Frobenius-norm `o_proj` update across selected
    /// `(layer, head)` pairs, verifying exact nonlinear margins and protected zero-drift in RAM
    /// (with ballast rows mathematically zeroed) and mounting the edited BF16 overlay live.
    pub fn solve_head_delta(
        &mut self,
        targets: &[SolveTargetConstraint],
        protected: &[SolveProtectedConstraint],
        opts: &SolveHeadDeltaOptions,
    ) -> Result<SolveHeadDeltaReport, LqlError> {
        if targets.is_empty() {
            return Err(LqlError::Execution(
                "solve_head_delta requires at least one target constraint".into(),
            ));
        }
        if opts.heads.is_empty() && opts.ffn_columns.is_empty() {
            return Err(LqlError::Execution(
                "solve_head_delta requires at least one (layer, head) or (layer, ffn_column) target"
                    .into(),
            ));
        }
        if !opts.ridge.is_finite() || opts.ridge < 0.0 {
            return Err(LqlError::Execution(format!(
                "solve_head_delta ridge must be finite and >= 0, got {}",
                opts.ridge
            )));
        }
        if !opts.protected_ridge.is_finite() || opts.protected_ridge < 0.0 {
            return Err(LqlError::Execution(format!(
                "solve_head_delta protected_ridge must be finite and >= 0, got {}",
                opts.protected_ridge
            )));
        }
        let max_steps = opts.steps.clamp(1, 5);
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
                "solve_head_delta requires a bound VINDEX3 container".into(),
            ));
        };
        let tokenizer = tokenizer.as_ref().ok_or_else(|| {
            LqlError::Execution(
                "solve_head_delta requires a tokenizer in the VINDEX3 container".into(),
            )
        })?;
        let plan = runtime.plan();
        if !plan.residual_topology.is_single_stream() {
            return Err(LqlError::Execution(
                "solve_head_delta requires a single-stream residual topology".into(),
            ));
        }
        if prepared_cache.soft_prompt().is_some() {
            return Err(LqlError::Execution(
                "solve_head_delta operates on weight overlays (clear active soft prompt first)"
                    .into(),
            ));
        }
        let output_op = plan
            .output
            .as_ref()
            .ok_or_else(|| LqlError::Execution("component carries no output head".into()))?;
        let vocab_size = output_op.projection.shape[0];
        let hidden = output_op.projection.shape[1];

        // 1. Validate & deduplicate selected `(layer, head)` pairs and `(layer, ffn_column)` pairs.
        let mut heads: Vec<(usize, usize)> = Vec::new();
        let mut attn_edit_layers: BTreeSet<usize> = BTreeSet::new();
        let mut head_dim_by_layer: BTreeMap<usize, usize> = BTreeMap::new();
        let mut q_rows_by_layer: BTreeMap<usize, usize> = BTreeMap::new();
        let mut o_key_by_layer: BTreeMap<usize, (String, String)> = BTreeMap::new();
        for &(l, h) in &opts.heads {
            if l >= plan.layers.len() {
                return Err(LqlError::Execution(format!(
                    "solve_head_delta: layer {l} out of range (model has {} layers)",
                    plan.layers.len()
                )));
            }
            let attn = plan.layers[l].attention.softmax().ok_or_else(|| {
                LqlError::Execution(format!(
                    "solve_head_delta: layer {l} is not a softmax attention layer"
                ))
            })?;
            if h >= attn.num_q_heads {
                return Err(LqlError::Execution(format!(
                    "solve_head_delta: head {h} out of range for layer {l} (has {} query heads)",
                    attn.num_q_heads
                )));
            }
            if !heads.contains(&(l, h)) {
                heads.push((l, h));
            }
            attn_edit_layers.insert(l);
            head_dim_by_layer.insert(l, attn.head_dim);
            q_rows_by_layer.insert(l, attn.num_q_heads * attn.head_dim);
            o_key_by_layer.insert(l, (attn.o.object.clone(), attn.o.tensor.clone()));
        }
        let mut ffn_columns: Vec<(usize, usize)> = Vec::new();
        let mut ffn_edit_layers: BTreeSet<usize> = BTreeSet::new();
        let mut inter_by_layer: BTreeMap<usize, usize> = BTreeMap::new();
        let mut w2_key_by_layer: BTreeMap<usize, (String, String)> = BTreeMap::new();
        for &(l, c) in &opts.ffn_columns {
            if l >= plan.layers.len() {
                return Err(LqlError::Execution(format!(
                    "solve_head_delta: FFN layer {l} out of range (model has {} layers)",
                    plan.layers.len()
                )));
            }
            let dense = plan.layers[l]
                .ffn
                .as_ref()
                .and_then(LayerFfn::dense)
                .ok_or_else(|| {
                    LqlError::Execution(format!(
                        "solve_head_delta: layer {l} does not have a dense FFN"
                    ))
                })?;
            let inter = dense.down.shape[1];
            if c >= inter {
                return Err(LqlError::Execution(format!(
                    "solve_head_delta: FFN column {c} out of range for layer {l} (width {inter})"
                )));
            }
            if !ffn_columns.contains(&(l, c)) {
                ffn_columns.push((l, c));
            }
            ffn_edit_layers.insert(l);
            inter_by_layer.insert(l, inter);
            w2_key_by_layer.insert(l, (dense.down.object.clone(), dense.down.tensor.clone()));
        }
        let min_edit_layer = attn_edit_layers
            .iter()
            .chain(ffn_edit_layers.iter())
            .copied()
            .min()
            .expect("non-empty edit targets");
        let mut heads_by_layer: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &(l, h) in &heads {
            heads_by_layer.entry(l).or_default().push(h);
        }
        let mut ffn_cols_by_layer: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &(l, c) in &ffn_columns {
            ffn_cols_by_layer.entry(l).or_default().push(c);
        }

        // 2. Prepare active baseline operands, ballast row masks, & optional nullspace projectors.
        let (orig_ops, orig_overrides, _) =
            prepared_operands_for_session(runtime, overlay, prepared_cache)?;
        let orig_source = match &orig_overrides {
            Some(ov) => OperandSource::overlaid(runtime.store(), ov),
            None => runtime.operands(),
        };
        let (attn_ballast_masks, attn_zeroed) = build_ballast_masks(
            plan,
            &orig_source,
            &attn_edit_layers,
            hidden,
            opts.zero_ballast,
            false,
        );
        let (ffn_ballast_masks, ffn_zeroed) = build_ballast_masks(
            plan,
            &orig_source,
            &ffn_edit_layers,
            hidden,
            opts.zero_ballast,
            true,
        );
        let ballast_rows_zeroed = attn_zeroed + ffn_zeroed;
        let ns_bundle = build_solver_nullspace_projectors(
            runtime,
            &orig_ops,
            tokenizer,
            *bos_token,
            &heads_by_layer,
            &head_dim_by_layer,
            &ffn_cols_by_layer,
            &opts.nullspace_traces,
            &opts.nullspace_token_weights,
            opts.nullspace_rel_lam,
            opts.nullspace_block_diagonal,
            opts.projector_path.as_deref(),
            opts.save_projector_path.as_deref(),
        )?;

        // 3. Compile all target and protected probes + their unembedding directions `u_diff`.
        let mult = output_op.multiplier.unwrap_or(1.0) as f32;
        let compiled = compile_solver_probes(
            tokenizer,
            *bos_token,
            &orig_ops,
            &orig_source,
            &output_op.projection,
            vocab_size,
            hidden,
            mult,
            targets,
            protected,
        )?;

        // 4. Initial observation pass deduplicated by unique `prompt_ids` (`~2–3×` fewer forwards!).
        let m = compiled.len();
        let prompt_groups = group_unique_prompts(&compiled);
        let unique_prompts_observed = prompt_groups.len();
        let (mut states, resume_cache) = observe_probes_dedup(
            runtime,
            &orig_ops,
            &orig_source,
            &compiled,
            &prompt_groups,
            &heads,
            &attn_edit_layers,
            &attn_ballast_masks,
            &ffn_cols_by_layer,
            &ffn_ballast_masks,
            Some(min_edit_layer).filter(|&l| l > 0),
            None,
        )?;
        let before_lds: Vec<f32> = states.iter().map(|s| s.logit_diff).collect();

        let desired_lds: Vec<f32> = compiled
            .iter()
            .zip(&before_lds)
            .map(|(cp, &before)| {
                if !cp.is_target {
                    before
                } else {
                    match (cp.target_margin, cp.max_margin) {
                        (Some(min_m), Some(max_m)) => before.clamp(min_m, max_m),
                        (Some(min_m), None) => before.max(min_m),
                        (None, Some(max_m)) => before.min(max_m),
                        (None, None) => before + cp.target_delta.unwrap_or(0.0),
                    }
                }
            })
            .collect();

        // 5. Closed-form Newton refinement loop over `ΔW_{l,h}` & `Δw2_{l,c}` (`m × m` Gram!).
        let mut head_deltas: BTreeMap<(usize, usize), Vec<f64>> = heads
            .iter()
            .map(|&(l, h)| ((l, h), vec![0.0f64; hidden * head_dim_by_layer[&l]]))
            .collect();
        let mut ffn_deltas: BTreeMap<(usize, usize), Vec<f64>> = ffn_columns
            .iter()
            .map(|&(l, c)| ((l, c), vec![0.0f64; hidden]))
            .collect();
        let mut solved_ov = None;
        let mut steps_run = 0usize;

        for _step in 0..max_steps {
            let max_res = compiled
                .iter()
                .enumerate()
                .map(|(k, cp)| constraint_violation(cp, before_lds[k], states[k].logit_diff))
                .fold(0.0f32, f32::max);
            if max_res <= opts.tol {
                break;
            }
            steps_run += 1;

            let constraints: Vec<ConstraintKind> = compiled
                .iter()
                .enumerate()
                .map(|(k, cp)| {
                    let cur = states[k].logit_diff as f64;
                    if !cp.is_target {
                        ConstraintKind::Equality(before_lds[k] as f64 - cur)
                    } else {
                        match (cp.target_margin, cp.max_margin) {
                            (Some(lo), Some(hi)) => {
                                ConstraintKind::Box(lo as f64 - cur, hi as f64 - cur)
                            }
                            (Some(lo), None) => ConstraintKind::LowerBound(lo as f64 - cur),
                            (None, Some(hi)) => ConstraintKind::UpperBound(hi as f64 - cur),
                            (None, None) => {
                                ConstraintKind::Equality(desired_lds[k] as f64 - cur)
                            }
                        }
                    }
                })
                .collect();

            // Project active head & FFN-column activations `â = P_⊥ a`, `ẑ = P_⊥ z` (`ΔW = ΔZ · P_⊥`).
            let mut a_hat: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();
            for (&l, hs) in &heads_by_layer {
                let hd = head_dim_by_layer[&l];
                let proj = ns_bundle.as_ref().and_then(|b| b.attn_projectors.get(&l));
                let mut rows_k = Vec::with_capacity(m);
                for st in &states {
                    let mut packed = Vec::with_capacity(hs.len() * hd);
                    for &h in hs {
                        packed.extend_from_slice(&st.act_by_head[&(l, h)]);
                    }
                    rows_k.push(match proj {
                        Some(p) => p.apply_vec(&packed),
                        None => packed,
                    });
                }
                a_hat.insert(l, rows_k);
            }
            let mut z_hat: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();
            for &l in ffn_cols_by_layer.keys() {
                let proj = ns_bundle.as_ref().and_then(|b| b.ffn_projectors.get(&l));
                let rows_k = states
                    .iter()
                    .map(|st| match proj {
                        Some(p) => p.apply_vec(&st.act_ffn_by_layer[&l]),
                        None => st.act_ffn_by_layer[&l].clone(),
                    })
                    .collect();
                z_hat.insert(l, rows_k);
            }

            let mut gram = vec![vec![0.0f64; m]; m];
            for k in 0..m {
                for q in k..m {
                    let mut acc = 0.0f64;
                    for &l in heads_by_layer.keys() {
                        acc += dot_slice_f64(&states[k].u_by_layer[&l], &states[q].u_by_layer[&l])
                            * dot_slice_f64(&a_hat[&l][k], &a_hat[&l][q]);
                    }
                    for &l in ffn_cols_by_layer.keys() {
                        acc += dot_slice_f64(
                            &states[k].u_ffn_by_layer[&l],
                            &states[q].u_ffn_by_layer[&l],
                        ) * dot_slice_f64(&z_hat[&l][k], &z_hat[&l][q]);
                    }
                    gram[k][q] = acc;
                    gram[q][k] = acc;
                }
                gram[k][k] += if compiled[k].is_target {
                    opts.ridge
                } else {
                    opts.protected_ridge
                };
            }

            let alpha = solve_dual_qp(&gram, &constraints)?;

            // Accumulate `ΔW_o += sum_k α_k ũ_k (P_⊥ â_k)^T` & `Δw2[:, c] += sum_k α_k ũ_k (P_⊥ ẑ_k)[c]`.
            for (&l, hs) in &heads_by_layer {
                let hd = head_dim_by_layer[&l];
                let mask = &attn_ballast_masks[&l];
                let proj = ns_bundle.as_ref().and_then(|b| b.attn_projectors.get(&l));
                for (k, &ak_coeff) in alpha.iter().enumerate() {
                    if ak_coeff == 0.0 {
                        continue;
                    }
                    let uk = &states[k].u_by_layer[&l];
                    let right_vec: Vec<f64> = match proj {
                        Some(p) => p.apply_vec(&a_hat[&l][k]),
                        None => a_hat[&l][k].clone(),
                    };
                    for (hi, &h) in hs.iter().enumerate() {
                        let act = &right_vec[hi * hd..(hi + 1) * hd];
                        let buf = head_deltas.get_mut(&(l, h)).expect("head delta buffer");
                        for r in 0..hidden {
                            if !mask[r] || uk[r] == 0.0 {
                                continue;
                            }
                            let scale = ak_coeff * uk[r];
                            let row = &mut buf[r * hd..(r + 1) * hd];
                            for (dst, &a_val) in row.iter_mut().zip(act) {
                                *dst += scale * a_val;
                            }
                        }
                    }
                }
            }
            for (&l, cols) in &ffn_cols_by_layer {
                let mask = &ffn_ballast_masks[&l];
                let proj = ns_bundle.as_ref().and_then(|b| b.ffn_projectors.get(&l));
                for (k, &ak_coeff) in alpha.iter().enumerate() {
                    if ak_coeff == 0.0 {
                        continue;
                    }
                    let uk = &states[k].u_ffn_by_layer[&l];
                    let right_vec: Vec<f64> = match proj {
                        Some(p) => p.apply_vec(&z_hat[&l][k]),
                        None => z_hat[&l][k].clone(),
                    };
                    for (ci, &c) in cols.iter().enumerate() {
                        let z_val = right_vec[ci];
                        if z_val == 0.0 {
                            continue;
                        }
                        let coeff = ak_coeff * z_val;
                        let buf = ffn_deltas.get_mut(&(l, c)).expect("ffn delta buffer");
                        for r in 0..hidden {
                            if mask[r] && uk[r] != 0.0 {
                                buf[r] += coeff * uk[r];
                            }
                        }
                    }
                }
            }

            if let Some(cap) = opts.max_delta_norm {
                if cap > 0.0 {
                    let norm = head_deltas
                        .values()
                        .chain(ffn_deltas.values())
                        .flat_map(|v| v.iter())
                        .map(|x| x * x)
                        .sum::<f64>()
                        .sqrt();
                    if norm > cap {
                        let factor = cap / norm;
                        for v in head_deltas.values_mut().chain(ffn_deltas.values_mut()) {
                            for x in v {
                                *x *= factor;
                            }
                        }
                    }
                }
            }

            let tensor_deltas = assemble_solver_tensor_deltas(
                hidden,
                &heads_by_layer,
                &head_dim_by_layer,
                &q_rows_by_layer,
                &o_key_by_layer,
                &head_deltas,
                &ffn_cols_by_layer,
                &inter_by_layer,
                &w2_key_by_layer,
                &ffn_deltas,
            );

            let label = format!(
                "solve_head_delta({} heads, {} ffn_cols, step {steps_run})",
                heads.len(),
                ffn_columns.len()
            );
            let cand_ov = apply_dense_deltas_to_overlay(
                path,
                plan,
                overlay.external_overlay(),
                &tensor_deltas,
                label,
            )
            .map_err(|e| LqlError::exec("solve_head_delta build overlay failed", e))?;
            let cand_overrides = cand_ov
                .clone_overrides()
                .map_err(|e| LqlError::exec("solve_head_delta clone overrides failed", e))?;
            let cand_source = OperandSource::overlaid(runtime.store(), &cand_overrides);
            let cand_ops = PreparedOperands::load_reusing(
                plan,
                cand_source,
                runtime.backend(),
                ExecutionSlice::Full,
                &orig_ops,
            )
            .map_err(|e| LqlError::exec("solve_head_delta prepare operands failed", e))?;
            let cand_src2 = OperandSource::overlaid(runtime.store(), &cand_overrides);

            let resume_arg = (min_edit_layer > 0).then_some((min_edit_layer, resume_cache.as_slice()));
            let (next_states, _) = observe_probes_dedup(
                runtime,
                &cand_ops,
                &cand_src2,
                &compiled,
                &prompt_groups,
                &heads,
                &attn_edit_layers,
                &attn_ballast_masks,
                &ffn_cols_by_layer,
                &ffn_ballast_masks,
                None,
                resume_arg,
            )?;
            states = next_states;
            solved_ov = Some(cand_ov);
        }

        // 6. Compute final norms, probe residuals, and optionally mount the solved overlay live.
        let mut edit_sq = 0.0f64;
        let mut per_head_norms = Vec::with_capacity(heads.len());
        for &(l, h) in &heads {
            let sq: f64 = head_deltas[&(l, h)].iter().map(|x| x * x).sum();
            edit_sq += sq;
            per_head_norms.push(SolvedHeadDeltaStat {
                layer: l,
                head: h,
                delta_frobenius_norm: sq.sqrt(),
            });
        }
        let mut per_column_norms = Vec::with_capacity(ffn_columns.len());
        for &(l, c) in &ffn_columns {
            let sq: f64 = ffn_deltas[&(l, c)].iter().map(|x| x * x).sum();
            edit_sq += sq;
            per_column_norms.push(SolvedColumnDeltaStat {
                layer: l,
                column: c,
                delta_l2_norm: sq.sqrt(),
            });
        }
        let edit_frobenius_norm = edit_sq.sqrt();

        let (total_overlay_frobenius_norm, max_ballast_drift, applied) = match solved_ov {
            Some(ov) => {
                let tot = ov.integrity.delta_frobenius_norm;
                let bd = ov.integrity.max_ballast_drift;
                if !opts.dry_run {
                    overlay.set_external_overlay(ov);
                    prepared_cache.clear_patched();
                    (tot, bd, true)
                } else {
                    (tot, bd, false)
                }
            }
            None => {
                let (tot, bd) = overlay
                    .external_overlay()
                    .map(|o| {
                        (
                            o.integrity.delta_frobenius_norm,
                            o.integrity.max_ballast_drift,
                        )
                    })
                    .unwrap_or((0.0, 0.0));
                (tot, bd, false)
            }
        };

        let mut max_target_residual = 0.0f32;
        let mut max_protected_drift = 0.0f32;
        let mut probes = Vec::with_capacity(m);
        let mut target_summaries = Vec::with_capacity(targets.len());
        let mut protected_summaries = Vec::with_capacity(protected.len());
        for k in 0..m {
            let before = before_lds[k];
            let desired = desired_lds[k];
            let after = states[k].logit_diff;
            let actual_delta = after - before;
            let residual = desired - after;
            let violation = constraint_violation(&compiled[k], before, after);
            if compiled[k].is_target {
                max_target_residual = max_target_residual.max(violation);
                let satisfied = violation <= opts.tol;
                target_summaries.push(SolvedTargetSummary {
                    id: compiled[k].id.clone(),
                    before,
                    after,
                    target: desired,
                    delta: actual_delta,
                    residual: violation,
                    satisfied,
                });
            } else {
                max_protected_drift = max_protected_drift.max(actual_delta.abs());
                protected_summaries.push(SolvedProtectedSummary {
                    id: compiled[k].id.clone(),
                    before,
                    after,
                    delta: actual_delta,
                });
            }
            probes.push(SolvedProbeOutcome {
                id: compiled[k].id.clone(),
                kind: if compiled[k].is_target {
                    "target"
                } else {
                    "protected"
                },
                target_a: compiled[k].label_a.clone(),
                target_b: compiled[k].label_b.clone(),
                before_logit_diff: before,
                desired_logit_diff: desired,
                after_logit_diff: after,
                actual_delta,
                residual,
            });
        }

        let nullspace_active = ns_bundle.is_some();
        let nullspace_tokens_collected = ns_bundle.as_ref().map_or(0, |b| b.tokens_collected);
        let nullspace_protected_rms = ns_bundle.as_ref().and_then(|b| {
            b.protected_rms(
                hidden,
                &heads_by_layer,
                &head_dim_by_layer,
                &head_deltas,
                &ffn_cols_by_layer,
                &ffn_deltas,
            )
        });

        let saved_projector_path = ns_bundle
            .as_ref()
            .and_then(|b| b.saved_projector_path.clone());
        let applied_delta_norm = if applied { edit_frobenius_norm } else { 0.0 };
        Ok(SolveHeadDeltaReport {
            heads_edited: heads,
            ffn_columns_edited: ffn_columns,
            steps_run,
            unique_prompts_observed,
            applied,
            applied_delta_norm,
            edit_frobenius_norm,
            total_overlay_frobenius_norm,
            max_ballast_drift,
            ballast_rows_zeroed,
            max_target_residual,
            max_protected_drift,
            nullspace_active,
            nullspace_tokens_collected,
            nullspace_protected_rms,
            saved_projector_path,
            per_head_norms,
            per_column_norms,
            targets: target_summaries,
            protected: protected_summaries,
            probes,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}
