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
use serde::Serialize;

use super::dla_math::resolve_dla_target;
use super::nullspace_math::protected_output_rms;
use super::solve_head_math::{
    build_ballast_masks, build_head_nullspace_projectors, dot_slice_f64, load_u_diff,
    observe_probe, solve_linear_system, CompiledProbe, ProbeState,
};
use super::{encode_raw_prompt, prepared_operands_for_session};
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
    pub ridge: f64,
    pub protected_ridge: f64,
    pub max_delta_norm: Option<f64>,
    pub steps: usize,
    pub tol: f32,
    pub zero_ballast: bool,
    pub dry_run: bool,
    /// Optional protected text traces used to build per-layer AlphaEdit nullspace projectors
    /// `P_⊥^(L) = λ (C_prot^(L) + λ I)^(-1)` directly inside the solver (`ΔW = ΔZ · P_⊥`).
    pub nullspace_traces: Vec<String>,
    /// Relative ridge damping `λ = nullspace_rel_lam * (tr(C) / d)` (default `0.02`).
    pub nullspace_rel_lam: f64,
    /// Optional precomputed `.safetensors` projector file (from `nullspace_project_overlay`).
    pub projector_path: Option<String>,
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
    pub steps_run: usize,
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
    pub per_head_norms: Vec<SolvedHeadDeltaStat>,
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
        if opts.heads.is_empty() {
            return Err(LqlError::Execution(
                "solve_head_delta requires at least one (layer, head) pair".into(),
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

        // 1. Validate & deduplicate selected `(layer, head)` pairs.
        let mut heads: Vec<(usize, usize)> = Vec::new();
        let mut edit_layers: BTreeSet<usize> = BTreeSet::new();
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
            edit_layers.insert(l);
            head_dim_by_layer.insert(l, attn.head_dim);
            q_rows_by_layer.insert(l, attn.num_q_heads * attn.head_dim);
            o_key_by_layer.insert(l, (attn.o.object.clone(), attn.o.tensor.clone()));
        }
        let min_edit_layer = *edit_layers.iter().next().expect("non-empty edit_layers");
        let mut heads_by_layer: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &(l, h) in &heads {
            heads_by_layer.entry(l).or_default().push(h);
        }

        // 2. Prepare active baseline operands, ballast row masks, & optional nullspace projectors.
        let (orig_ops, orig_overrides, _) =
            prepared_operands_for_session(runtime, overlay, prepared_cache)?;
        let orig_source = match &orig_overrides {
            Some(ov) => OperandSource::overlaid(runtime.store(), ov),
            None => runtime.operands(),
        };
        let (ballast_masks, ballast_rows_zeroed) =
            build_ballast_masks(plan, &orig_source, &edit_layers, hidden, opts.zero_ballast);
        let ns_bundle = build_head_nullspace_projectors(
            runtime,
            &orig_ops,
            tokenizer,
            *bos_token,
            &heads_by_layer,
            &head_dim_by_layer,
            &opts.nullspace_traces,
            opts.nullspace_rel_lam,
            opts.projector_path.as_deref(),
        )?;

        // 3. Compile all target and protected probes + their unembedding directions `u_diff`.
        let mut compiled: Vec<CompiledProbe> = Vec::with_capacity(targets.len() + protected.len());
        let mult = output_op.multiplier.unwrap_or(1.0) as f32;
        for t in targets {
            if t.target_margin.is_none() && t.max_margin.is_none() && t.target_delta.is_none() {
                return Err(LqlError::Execution(format!(
                    "solve_head_delta target `{}` must specify `target_margin`, `max_margin`, or `target_delta`",
                    t.id
                )));
            }
            if t.target_delta.is_some() && (t.target_margin.is_some() || t.max_margin.is_some()) {
                return Err(LqlError::Execution(format!(
                    "solve_head_delta target `{}` cannot combine `target_delta` with `target_margin`/`max_margin`",
                    t.id
                )));
            }
            if let (Some(min_m), Some(max_m)) = (t.target_margin, t.max_margin) {
                if min_m > max_m {
                    return Err(LqlError::Execution(format!(
                        "solve_head_delta target `{}` has target_margin ({min_m}) > max_margin ({max_m})",
                        t.id
                    )));
                }
            }
            let prompt_ids = encode_raw_prompt(tokenizer, &t.prompt, *bos_token)?;
            if prompt_ids.is_empty() {
                return Err(LqlError::Execution(format!(
                    "solve_head_delta target `{}` encoded to zero tokens",
                    t.id
                )));
            }
            let (id_a, label_a) = resolve_dla_target(tokenizer, &t.target_a, "FOR", vocab_size)?;
            let (id_b, label_b) = resolve_dla_target(tokenizer, &t.target_b, "VS", vocab_size)?;
            let u_diff = load_u_diff(
                &orig_ops,
                &orig_source,
                &output_op.projection,
                id_a,
                id_b,
                vocab_size,
                hidden,
                mult,
            )?;
            compiled.push(CompiledProbe {
                id: t.id.clone(),
                is_target: true,
                prompt_ids,
                token_id_a: id_a,
                label_a,
                token_id_b: id_b,
                label_b,
                target_margin: t.target_margin,
                max_margin: t.max_margin,
                target_delta: t.target_delta,
                u_diff,
            });
        }
        for p in protected {
            let prompt_ids = encode_raw_prompt(tokenizer, &p.prompt, *bos_token)?;
            if prompt_ids.is_empty() {
                return Err(LqlError::Execution(format!(
                    "solve_head_delta protected `{}` encoded to zero tokens",
                    p.id
                )));
            }
            let (id_a, label_a) = resolve_dla_target(tokenizer, &p.target_a, "FOR", vocab_size)?;
            let (id_b, label_b) = resolve_dla_target(tokenizer, &p.target_b, "VS", vocab_size)?;
            let u_diff = load_u_diff(
                &orig_ops,
                &orig_source,
                &output_op.projection,
                id_a,
                id_b,
                vocab_size,
                hidden,
                mult,
            )?;
            compiled.push(CompiledProbe {
                id: p.id.clone(),
                is_target: false,
                prompt_ids,
                token_id_a: id_a,
                label_a,
                token_id_b: id_b,
                label_b,
                target_margin: None,
                max_margin: None,
                target_delta: Some(0.0),
                u_diff,
            });
        }

        // 4. Initial observation pass capturing `h[min_edit_layer]`, `u_tilde`, `a_{l,h}`, and `before_ld`.
        let m = compiled.len();
        let mut states: Vec<ProbeState> = Vec::with_capacity(m);
        for cp in &compiled {
            let st = observe_probe(
                runtime,
                &orig_ops,
                &orig_source,
                cp,
                &heads,
                &edit_layers,
                &ballast_masks,
                Some(min_edit_layer).filter(|&l| l > 0),
                None,
            )?;
            states.push(st);
        }
        let before_lds: Vec<f32> = states.iter().map(|s| s.logit_diff).collect();
        let resume_cache: Vec<Option<Vec<Vec<f32>>>> =
            states.iter_mut().map(|s| s.resume_rows.take()).collect();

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

        // 5. Closed-form Newton refinement loop over `ΔW_{l,h}` (each step solves `m × m` Gram!).
        let mut head_deltas: BTreeMap<(usize, usize), Vec<f64>> = heads
            .iter()
            .map(|&(l, h)| ((l, h), vec![0.0f64; hidden * head_dim_by_layer[&l]]))
            .collect();
        let mut solved_ov = None;
        let mut steps_run = 0usize;

        for _step in 0..max_steps {
            let residuals: Vec<f64> = desired_lds
                .iter()
                .zip(&states)
                .map(|(&des, st)| (des - st.logit_diff) as f64)
                .collect();
            let max_res = residuals.iter().map(|r| r.abs()).fold(0.0f64, f64::max) as f32;
            if max_res <= opts.tol {
                break;
            }
            steps_run += 1;

            // Pack per-layer active head activations `a_{k,l}` and project `â_{k,l} = P_⊥^(l) a_{k,l}`
            // when nullspace constraints are active (`ΔW = ΔZ · P_⊥`).
            let mut a_hat: BTreeMap<usize, Vec<Vec<f64>>> = BTreeMap::new();
            for (&l, hs) in &heads_by_layer {
                let hd = head_dim_by_layer[&l];
                let proj = ns_bundle
                    .as_ref()
                    .and_then(|b| b.projectors_by_layer.get(&l));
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

            let mut gram = vec![vec![0.0f64; m]; m];
            for k in 0..m {
                for q in k..m {
                    let mut acc = 0.0f64;
                    for &l in heads_by_layer.keys() {
                        let uk = &states[k].u_by_layer[&l];
                        let uq = &states[q].u_by_layer[&l];
                        let ak = &a_hat[&l][k];
                        let aq = &a_hat[&l][q];
                        acc += dot_slice_f64(uk, uq) * dot_slice_f64(ak, aq);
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

            let alpha = solve_linear_system(gram, residuals)?;

            // Accumulate `ΔW_{l,S} += sum_k α_k ũ_{k,l} (P_⊥^(l) â_{k,l})^T` (exact rank-m identity
            // for `ΔZ · P_⊥` because `P_⊥` is symmetric — zero ballast rows untouched!).
            for (&l, hs) in &heads_by_layer {
                let hd = head_dim_by_layer[&l];
                let mask = &ballast_masks[&l];
                let proj = ns_bundle
                    .as_ref()
                    .and_then(|b| b.projectors_by_layer.get(&l));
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

            if let Some(cap) = opts.max_delta_norm {
                if cap > 0.0 {
                    let norm: f64 = head_deltas
                        .values()
                        .flat_map(|v| v.iter())
                        .map(|x| x * x)
                        .sum::<f64>()
                        .sqrt();
                    if norm > cap {
                        let factor = cap / norm;
                        for v in head_deltas.values_mut() {
                            for x in v {
                                *x *= factor;
                            }
                        }
                    }
                }
            }

            let mut tensor_deltas: BTreeMap<(String, String), Vec<f64>> = BTreeMap::new();
            for &l in &edit_layers {
                let q_rows = q_rows_by_layer[&l];
                let hd = head_dim_by_layer[&l];
                let mut full = vec![0.0f64; hidden * q_rows];
                for &(hl, h) in &heads {
                    if hl != l {
                        continue;
                    }
                    let hbuf = &head_deltas[&(l, h)];
                    let col_off = h * hd;
                    for r in 0..hidden {
                        let src = &hbuf[r * hd..(r + 1) * hd];
                        let dst = &mut full[r * q_rows + col_off..r * q_rows + col_off + hd];
                        dst.copy_from_slice(src);
                    }
                }
                tensor_deltas.insert(o_key_by_layer[&l].clone(), full);
            }

            let label = format!("solve_head_delta({} heads, step {steps_run})", heads.len());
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

            let mut next_states = Vec::with_capacity(m);
            for (k, cp) in compiled.iter().enumerate() {
                let res_pt = resume_cache[k]
                    .as_deref()
                    .filter(|_| min_edit_layer > 0)
                    .map(|rows| (min_edit_layer, rows));
                let st = observe_probe(
                    runtime,
                    &cand_ops,
                    &cand_src2,
                    cp,
                    &heads,
                    &edit_layers,
                    &ballast_masks,
                    None,
                    res_pt,
                )?;
                next_states.push(st);
            }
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
            if compiled[k].is_target {
                max_target_residual = max_target_residual.max(residual.abs());
                let satisfied = match (compiled[k].target_margin, compiled[k].max_margin) {
                    (Some(min_m), Some(max_m)) => {
                        after >= min_m - opts.tol && after <= max_m + opts.tol
                    }
                    (Some(min_m), None) => after >= min_m - opts.tol,
                    (None, Some(max_m)) => after <= max_m + opts.tol,
                    (None, None) => residual.abs() <= opts.tol,
                };
                target_summaries.push(SolvedTargetSummary {
                    id: compiled[k].id.clone(),
                    before,
                    after,
                    target: desired,
                    delta: actual_delta,
                    residual,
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
            if b.samples_by_layer.is_empty() {
                return None;
            }
            let mut sum_sq = 0.0f64;
            for (&l, samples) in &b.samples_by_layer {
                let hs = &heads_by_layer[&l];
                let hd = head_dim_by_layer[&l];
                let cols = hs.len() * hd;
                let mut packed_delta = vec![0.0f64; hidden * cols];
                for (hi, &h) in hs.iter().enumerate() {
                    let hbuf = &head_deltas[&(l, h)];
                    for r in 0..hidden {
                        packed_delta[r * cols + hi * hd..r * cols + (hi + 1) * hd]
                            .copy_from_slice(&hbuf[r * hd..(r + 1) * hd]);
                    }
                }
                let rms = protected_output_rms(&packed_delta, hidden, cols, samples);
                sum_sq += rms * rms;
            }
            Some(sum_sq.sqrt())
        });

        let applied_delta_norm = if applied { edit_frobenius_norm } else { 0.0 };
        Ok(SolveHeadDeltaReport {
            heads_edited: heads,
            steps_run,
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
            per_head_norms,
            targets: target_summaries,
            protected: protected_summaries,
            probes,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}
