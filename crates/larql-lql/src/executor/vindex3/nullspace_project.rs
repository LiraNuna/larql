//! AlphaEdit-style CPU covariance nullspace projector (`nullspace_project_overlay`).
//!
//! Accumulates protected input activation covariance `C_prot^(L) = (1/N) sum_t h_in^(L)(t) h_in^(L)(t)^T`
//! across `protected_traces[]` in ONE forward pass per trace on the Reference baseline (mounted
//! `set_ref_overlay` or untouched Base), forms the exact ridge projector
//! `P_⊥^(L) = λ (C_prot^(L) + λ I)^(-1)`, optionally exports `P_⊥^(L)` as `.safetensors` for
//! PyTorch LoRA hooks (`--projector-out`), and projects the active candidate overlay delta
//! `ΔW ← ΔW · P_⊥` (with ballast rows zeroed!) so `||ΔW h_prot|| ≈ 0` before any nonlinear layer runs.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use larql_vindex::format::vindex3::knowledge::apply_dense_deltas_to_overlay;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest,
};
use larql_vindex::format::vindex3::opplan::{ComponentOpPlan, LayerFfn, OperandRef};
use serde::Serialize;

use super::nullspace_math::{
    compute_trace_token_weights, protected_output_rms_weighted, write_projectors_safetensors,
    NullspaceProjector, NullspaceTokenWeightRule, NullspaceTraceSpec,
};
use super::ref_overlay::resolve_diff_ref;
use super::{encode_raw_prompt, v3_continuation};
use crate::error::LqlError;
use crate::executor::{Backend, Session};

const BALLAST_NORM_EPS: f32 = 1e-3;

/// Options controlling [`Session::nullspace_project_overlay`].
#[derive(Debug, Clone)]
pub struct NullspaceProjectOptions {
    pub protected_traces: Vec<NullspaceTraceSpec>,
    pub token_weights: Vec<NullspaceTokenWeightRule>,
    pub layers: Option<Vec<usize>>,
    /// Module names to project (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `w2`).
    pub modules: Vec<String>,
    /// Relative ridge damping `λ = rel_lam * (tr(C) / d)` (default `0.05`).
    pub rel_lam: f64,
    /// Zero ballast output rows (`|post_*_norm.weight[r]| < 1e-3`) during projection (default `true`).
    pub zero_ballast: bool,
    /// Project and mount the active candidate overlay delta in RAM (default `true`).
    pub apply_to_overlay: bool,
    /// Optional `.safetensors` path exporting every `[d, d]` projector `P_⊥^(L)` for PyTorch LoRA hooks.
    pub projector_out: Option<String>,
}

/// Summary statistics for one covariance input space `(layer, input_space)`.
#[derive(Debug, Clone, Serialize)]
pub struct NullspaceSpaceStat {
    pub layer: usize,
    pub space: String,
    pub tensor_key: String,
    pub dim: usize,
    pub tokens: usize,
    pub trace_c: f64,
    pub lambda: f64,
    pub solver: &'static str,
}

/// Before/after projection and protected-output suppression stats for one matrix `(layer, module)`.
#[derive(Debug, Clone, Serialize)]
pub struct NullspaceModuleStat {
    pub layer: usize,
    pub module: String,
    pub tensor: String,
    pub delta_norm_before: f64,
    pub delta_norm_after: f64,
    pub protected_output_rms_before: f64,
    pub protected_output_rms_after: f64,
    /// `protected_output_rms_after / protected_output_rms_before` (lower is cleaner protection!).
    pub suppression_ratio: f64,
}

/// Structured output of [`Session::nullspace_project_overlay`].
#[derive(Debug, Clone, Serialize)]
pub struct NullspaceProjectReport {
    pub traces_count: usize,
    pub tokens_collected: usize,
    pub rel_lam: f64,
    pub applied: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projector_out: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projector_bytes: Option<u64>,
    pub total_norm_before: f64,
    pub total_norm_after: f64,
    pub norm_retention_ratio: f64,
    pub max_ballast_drift: f64,
    pub ballast_rows_zeroed: usize,
    pub spaces: Vec<NullspaceSpaceStat>,
    pub modules: Vec<NullspaceModuleStat>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum InputSpace {
    Attn,
    OProj,
    W2,
}

impl InputSpace {
    fn label(self) -> &'static str {
        match self {
            Self::Attn => "attn_in",
            Self::OProj => "o_proj",
            Self::W2 => "w2",
        }
    }
}

struct ModuleBinding {
    layer: usize,
    module: &'static str,
    space: InputSpace,
    operand: OperandRef,
    rows: usize,
    cols: usize,
    ballast_is_attn: bool,
}

impl Session {
    /// Accumulate protected input activation covariance `C_prot^(L)` across `protected_traces`,
    /// form AlphaEdit ridge nullspace projectors `P_⊥^(L) = λ (C_prot^(L) + λ I)^(-1)`, optionally
    /// export `P_⊥^(L)` to `.safetensors` for PyTorch LoRA hooks, and project the active overlay
    /// delta `ΔW ← ΔW · P_⊥` (with ballast-row zeroing) directly in RAM.
    pub fn nullspace_project_overlay(
        &mut self,
        opts: &NullspaceProjectOptions,
    ) -> Result<NullspaceProjectReport, LqlError> {
        if opts.protected_traces.is_empty() {
            return Err(LqlError::Execution(
                "nullspace_project_overlay requires at least one protected trace".into(),
            ));
        }
        if !opts.rel_lam.is_finite() || opts.rel_lam <= 0.0 {
            return Err(LqlError::Execution(format!(
                "nullspace_project_overlay rel_lam must be finite and > 0, got {}",
                opts.rel_lam
            )));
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
                "nullspace_project_overlay requires a bound VINDEX3 container".into(),
            ));
        };
        let tokenizer = tokenizer.as_ref().ok_or_else(|| {
            LqlError::Execution("nullspace_project_overlay requires a tokenizer in VINDEX3".into())
        })?;
        let plan = runtime.plan();
        if !plan.residual_topology.is_single_stream() {
            return Err(LqlError::Execution(
                "nullspace_project_overlay requires a single-stream residual topology".into(),
            ));
        }
        if opts.apply_to_overlay && overlay.external_overlay().is_none() {
            return Err(LqlError::Execution(
                "nullspace_project_overlay with apply_to_overlay=true requires an active overlay"
                    .into(),
            ));
        }

        // 1. Parse requested modules & layers.
        let mod_set = parse_module_names(&opts.modules)?;
        let target_layers =
            resolve_target_layers(plan, overlay.external_overlay(), opts.layers.as_deref())?;
        let bindings = collect_module_bindings(plan, &target_layers, &mod_set);
        if bindings.is_empty() {
            return Err(LqlError::Execution(
                "nullspace_project_overlay: no matching modules found in requested layers".into(),
            ));
        }

        // 2. Collect input activations on the Reference baseline (mounted Ref overlay or Base)
        //    in ONE batched prefill pass per protected trace.
        let ref_state = resolve_diff_ref(runtime, prepared_cache)?;
        let mut tap_req = BatchTapRequest::default();
        let mut spaces_needed: BTreeSet<(usize, InputSpace)> = BTreeSet::new();
        for b in &bindings {
            spaces_needed.insert((b.layer, b.space));
            match b.space {
                InputSpace::Attn => {
                    tap_req.attn_input.insert(b.layer);
                }
                InputSpace::OProj => {
                    tap_req.attn_head_out.insert(b.layer);
                }
                InputSpace::W2 => {
                    tap_req.ffn_down_input.insert(b.layer);
                }
            }
        }

        let mut samples_by_space: BTreeMap<(usize, InputSpace), Vec<Vec<f32>>> = BTreeMap::new();
        let mut sample_weights: Vec<f64> = Vec::new();
        let mut tok_w_cache: HashMap<u32, f64> = HashMap::new();
        let mut tokens_collected = 0usize;
        for (ti, spec) in opts.protected_traces.iter().enumerate() {
            let prompt_ids = encode_raw_prompt(tokenizer, &spec.text, *bos_token)?;
            if prompt_ids.is_empty() {
                return Err(LqlError::Execution(format!(
                    "nullspace_project_overlay: protected trace {ti} encoded to zero tokens"
                )));
            }
            let tw = compute_trace_token_weights(
                tokenizer,
                &prompt_ids,
                spec.weight,
                &opts.token_weights,
                &mut tok_w_cache,
            )?;
            sample_weights.extend(tw);
            tokens_collected += prompt_ids.len();
            let mut kv = v3_continuation(runtime)?.build();
            let mut tap_out = BatchTapOutput::default();
            prefill_prepared_hidden_resumed(
                plan,
                &ref_state.ops,
                &prompt_ids,
                runtime.backend(),
                &mut *kv,
                None,
                &mut |_| Ok(()),
                Some((&tap_req, &mut tap_out)),
            )
            .map_err(|e| LqlError::exec("nullspace_project_overlay forward pass failed", e))?;

            for &(l, sp) in &spaces_needed {
                let rows = match sp {
                    InputSpace::Attn => tap_out.attn_input.remove(&l),
                    InputSpace::OProj => tap_out.attn_head_out.remove(&l),
                    InputSpace::W2 => tap_out.ffn_down_input.remove(&l),
                }
                .ok_or_else(|| {
                    LqlError::Execution(format!(
                        "nullspace_project_overlay: missing `{}` tap at L{l}",
                        sp.label()
                    ))
                })?;
                samples_by_space.entry((l, sp)).or_default().extend(rows);
            }
        }

        // 3. Build exact ridge nullspace projectors `P_⊥^(L, space)` (Woodbury if N < d, else Direct).
        let mut projectors: BTreeMap<(usize, InputSpace), NullspaceProjector> = BTreeMap::new();
        let mut space_stats = Vec::with_capacity(spaces_needed.len());
        let mut export_tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        for &(l, sp) in &spaces_needed {
            let samps = &samples_by_space[&(l, sp)];
            let proj = NullspaceProjector::from_weighted_activations(
                samps,
                &sample_weights,
                opts.rel_lam,
            )?;
            let tensor_key = format!("layers.{l}.{}.projector", sp.label());
            space_stats.push(NullspaceSpaceStat {
                layer: l,
                space: sp.label().to_string(),
                tensor_key: tensor_key.clone(),
                dim: proj.dim(),
                tokens: samps.len(),
                trace_c: proj.trace_c(),
                lambda: proj.lam(),
                solver: proj.solver_kind(),
            });
            if opts.projector_out.is_some() {
                let d = proj.dim();
                export_tensors.push((tensor_key, vec![d, d], proj.materialize_f32()));
            }
            projectors.insert((l, sp), proj);
        }

        // 4. Optional `.safetensors` projector export (`--projector-out`).
        let mut projector_bytes = None;
        if let Some(ref out_file) = opts.projector_out {
            let mut meta = BTreeMap::new();
            meta.insert("schema".into(), "larql-nullspace-projector/v1".into());
            meta.insert("rel_lam".into(), format!("{}", opts.rel_lam));
            meta.insert("tokens_collected".into(), tokens_collected.to_string());
            let written = write_projectors_safetensors(Path::new(out_file), &export_tensors, meta)?;
            projector_bytes = Some(written);
        }

        // 5. Optional in-RAM overlay delta projection `ΔW ← ΔW · P_⊥` with ballast-row zeroing!
        let mut module_stats = Vec::new();
        let (mut total_sq_before, mut total_sq_after) = (0.0f64, 0.0f64);
        let mut ballast_rows_zeroed = 0usize;
        let mut max_ballast_drift = 0.0f64;
        let mut applied = false;

        if opts.apply_to_overlay {
            let cand_ov = overlay
                .external_overlay()
                .expect("validated active external overlay");
            let ref_ov_opt = prepared_cache.ref_overlay().map(|s| s.overlay.clone());
            let ref_src = match &ref_state.overrides {
                Some(ov) => OperandSource::overlaid(runtime.store(), ov),
                None => runtime.operands(),
            };
            let cand_map: BTreeMap<(String, String), &[u8]> = cand_ov
                .tensors()
                .iter()
                .map(|t| ((t.object.clone(), t.tensor.clone()), t.bytes.as_ref()))
                .collect();
            let ref_map: BTreeMap<(String, String), &[u8]> = ref_ov_opt
                .as_ref()
                .map(|rov| {
                    rov.tensors()
                        .iter()
                        .map(|t| ((t.object.clone(), t.tensor.clone()), t.bytes.as_ref()))
                        .collect()
                })
                .unwrap_or_default();

            let mut patch_diffs: BTreeMap<(String, String), Vec<f64>> = BTreeMap::new();
            for b in &bindings {
                let key = (b.operand.object.clone(), b.operand.tensor.clone());
                let Some(&cand_raw) = cand_map.get(&key) else {
                    continue;
                };
                let cand_f64: Vec<f64> = cand_raw
                    .chunks_exact(2)
                    .map(|ch| {
                        f32::from_bits(u32::from(u16::from_le_bytes([ch[0], ch[1]])) << 16) as f64
                    })
                    .collect();
                let ref_f64: Vec<f64> = if let Some(&rraw) = ref_map.get(&key) {
                    rraw.chunks_exact(2)
                        .map(|ch| {
                            f32::from_bits(u32::from(u16::from_le_bytes([ch[0], ch[1]])) << 16)
                                as f64
                        })
                        .collect()
                } else {
                    runtime
                        .operands()
                        .load(&b.operand)
                        .map_err(|e| LqlError::exec("nullspace load base tensor failed", e))?
                        .into_iter()
                        .map(|v| v as f64)
                        .collect()
                };
                let delta: Vec<f64> = cand_f64.iter().zip(&ref_f64).map(|(c, r)| c - r).collect();
                let sq_before: f64 = delta.iter().map(|v| v * v).sum();
                if sq_before < 1e-18 {
                    continue;
                }

                // Ballast mask for output-writing matrices (`o_proj` and `w2`).
                let row_mask =
                    if opts.zero_ballast && matches!(b.space, InputSpace::OProj | InputSpace::W2) {
                        let mask = build_output_ballast_mask(
                            plan,
                            &ref_src,
                            b.layer,
                            b.rows,
                            b.ballast_is_attn,
                        );
                        ballast_rows_zeroed += mask.iter().filter(|&&ok| !ok).count();
                        Some(mask)
                    } else {
                        None
                    };

                let proj = &projectors[&(b.layer, b.space)];
                let samps = &samples_by_space[&(b.layer, b.space)];
                let rms_before = protected_output_rms_weighted(
                    &delta,
                    b.rows,
                    b.cols,
                    samps,
                    &sample_weights,
                );
                let delta_proj =
                    proj.project_matrix_right(&delta, b.rows, b.cols, row_mask.as_deref());
                let rms_after = protected_output_rms_weighted(
                    &delta_proj,
                    b.rows,
                    b.cols,
                    samps,
                    &sample_weights,
                );
                let sq_after: f64 = delta_proj.iter().map(|v| v * v).sum();

                total_sq_before += sq_before;
                total_sq_after += sq_after;

                // Additive correction onto `cand_ov`: `W_new - W_cand = delta_proj - delta`.
                let corr: Vec<f64> = delta_proj.iter().zip(&delta).map(|(p, d)| p - d).collect();
                patch_diffs.insert(key, corr);

                module_stats.push(NullspaceModuleStat {
                    layer: b.layer,
                    module: b.module.to_string(),
                    tensor: b.operand.tensor.clone(),
                    delta_norm_before: sq_before.sqrt(),
                    delta_norm_after: sq_after.sqrt(),
                    protected_output_rms_before: rms_before,
                    protected_output_rms_after: rms_after,
                    suppression_ratio: if rms_before > 1e-12 {
                        rms_after / rms_before
                    } else {
                        0.0
                    },
                });
            }

            if !patch_diffs.is_empty() {
                let label = format!(
                    "nullspace_project(rel_lam={}, {} mats)",
                    opts.rel_lam,
                    patch_diffs.len()
                );
                let projected_ov =
                    apply_dense_deltas_to_overlay(path, plan, Some(cand_ov), &patch_diffs, label)
                        .map_err(|e| LqlError::exec("nullspace_project_overlay apply failed", e))?;
                max_ballast_drift = projected_ov.integrity.max_ballast_drift;
                overlay.set_external_overlay(projected_ov);
                prepared_cache.clear_patched();
                applied = true;
            }
        }

        let total_norm_before = total_sq_before.sqrt();
        let total_norm_after = total_sq_after.sqrt();
        let norm_retention_ratio = if total_norm_before > 1e-12 {
            total_norm_after / total_norm_before
        } else {
            1.0
        };

        Ok(NullspaceProjectReport {
            traces_count: opts.protected_traces.len(),
            tokens_collected,
            rel_lam: opts.rel_lam,
            applied,
            ref_source: ref_state.ref_source,
            projector_out: opts.projector_out.clone(),
            projector_bytes,
            total_norm_before,
            total_norm_after,
            norm_retention_ratio,
            max_ballast_drift,
            ballast_rows_zeroed,
            spaces: space_stats,
            modules: module_stats,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

fn parse_module_names(modules: &[String]) -> Result<BTreeSet<&'static str>, LqlError> {
    let mut set = BTreeSet::new();
    if modules.is_empty() {
        for m in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            set.insert(m);
        }
        return Ok(set);
    }
    for raw in modules {
        match raw.to_ascii_lowercase().as_str() {
            "q_proj" | "q" => {
                set.insert("q_proj");
            }
            "k_proj" | "k" => {
                set.insert("k_proj");
            }
            "v_proj" | "v" => {
                set.insert("v_proj");
            }
            "o_proj" | "o" => {
                set.insert("o_proj");
            }
            "w2" | "down_proj" | "ffn_down" => {
                set.insert("w2");
            }
            other => {
                return Err(LqlError::Execution(format!(
                    "nullspace_project_overlay: unknown module `{other}` (expected q_proj, k_proj, v_proj, o_proj, w2)"
                )));
            }
        }
    }
    Ok(set)
}

fn resolve_target_layers(
    plan: &ComponentOpPlan,
    ext_ov: Option<&larql_vindex::format::vindex3::knowledge::ExternalWeightOverlay>,
    explicit: Option<&[usize]>,
) -> Result<Vec<usize>, LqlError> {
    if let Some(ls) = explicit {
        for &l in ls {
            if l >= plan.layers.len() {
                return Err(LqlError::Execution(format!(
                    "nullspace_project_overlay: layer {l} out of range (model has {} layers)",
                    plan.layers.len()
                )));
            }
        }
        let uniq: BTreeSet<usize> = ls.iter().copied().collect();
        return Ok(uniq.into_iter().collect());
    }
    if let Some(ov) = ext_ov {
        if !ov.integrity.per_layer_norms.is_empty() {
            return Ok(ov.integrity.per_layer_norms.keys().copied().collect());
        }
    }
    Ok((0..plan.layers.len()).collect())
}

fn collect_module_bindings(
    plan: &ComponentOpPlan,
    layers: &[usize],
    mod_set: &BTreeSet<&'static str>,
) -> Vec<ModuleBinding> {
    let mut out = Vec::new();
    for &l in layers {
        let lp = &plan.layers[l];
        if let Some(attn) = lp.attention.softmax() {
            for (name, op, space) in [
                ("q_proj", &attn.q, InputSpace::Attn),
                ("k_proj", &attn.k, InputSpace::Attn),
                ("v_proj", &attn.v, InputSpace::Attn),
                ("o_proj", &attn.o, InputSpace::OProj),
            ] {
                if mod_set.contains(name) && op.shape.len() == 2 {
                    out.push(ModuleBinding {
                        layer: l,
                        module: name,
                        space,
                        operand: op.clone(),
                        rows: op.shape[0],
                        cols: op.shape[1],
                        ballast_is_attn: true,
                    });
                }
            }
        }
        if mod_set.contains("w2") {
            if let Some(LayerFfn::Dense(ffn)) = &lp.ffn {
                if ffn.down.shape.len() == 2 {
                    out.push(ModuleBinding {
                        layer: l,
                        module: "w2",
                        space: InputSpace::W2,
                        operand: ffn.down.clone(),
                        rows: ffn.down.shape[0],
                        cols: ffn.down.shape[1],
                        ballast_is_attn: false,
                    });
                }
            }
        }
    }
    out
}

fn build_output_ballast_mask(
    plan: &ComponentOpPlan,
    source: &OperandSource<'_>,
    layer: usize,
    rows: usize,
    is_attn: bool,
) -> Vec<bool> {
    let mut mask = vec![true; rows];
    if let Some(ref fnw) = plan
        .final_norm
        .as_ref()
        .and_then(|n| source.load(&n.weight).ok())
    {
        for (r, &w) in fnw.iter().enumerate().take(rows) {
            if w.abs() < BALLAST_NORM_EPS {
                mask[r] = false;
            }
        }
    }
    let post_norm = if is_attn {
        &plan.layers[layer].post_attention_norm
    } else {
        &plan.layers[layer].post_ffn_norm
    };
    if let Some(ref pn) = post_norm {
        if let Ok(pw) = source.load(&pn.weight) {
            for (r, &w) in pw.iter().enumerate().take(rows) {
                if w.abs() < BALLAST_NORM_EPS {
                    mask[r] = false;
                }
            }
        }
    }
    mask
}
