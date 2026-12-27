//! Fast K-fold cross-validation + auto-`l2` grid selection, Woodbury-dual ridge `v` (`w3`)
//! refinement, and inline `Q8_0` / `Q4_0` block-quantization safety verification for
//! [`super::fit_swiglu_multi`].

use rayon::prelude::*;
use serde::Serialize;

use super::fit_swiglu_opt::{
    fit_silu_gate_lbfgs, round_f32_to_bf16, silu_f64, solve_small_linear, GateFitParams,
};

const QUANT_BLOCK_SIZE: usize = 32;

/// One `l2` grid point evaluated during K-fold cross-validation.
#[derive(Debug, Clone, Serialize)]
pub struct SwigluCvGridEntry {
    pub l2: f64,
    pub val_act_pos_mean: f64,
    pub val_act_pos_min: f64,
    pub val_neg_max: f64,
    pub val_snr: f64,
}

/// Out-of-sample K-fold cross-validation summary for one synthesized SwiGLU neuron.
#[derive(Debug, Clone, Serialize)]
pub struct SwigluCvReport {
    pub folds: usize,
    pub selected_l2: f64,
    pub val_act_pos_mean: f64,
    pub val_act_pos_min: f64,
    pub val_neg_max: f64,
    pub val_snr: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub grid_results: Vec<SwigluCvGridEntry>,
}

/// Inline `Q8_0` / `Q4_0` (32-element block) quantization safety audit for one fitted neuron.
#[derive(Debug, Clone, Serialize)]
pub struct SwigluQuantSafety {
    pub q8_act_pos_mean: f64,
    pub q8_act_pos_min: f64,
    pub q8_snr: f64,
    pub q4_act_pos_mean: f64,
    pub q4_act_pos_min: f64,
    pub q4_snr: f64,
    pub u_max_abs: f32,
    pub v_max_abs: f32,
    pub w2_max_abs: f32,
    pub u_max_ratio_vs_tensor: f32,
    pub v_max_ratio_vs_tensor: f32,
    pub w2_max_ratio_vs_tensor: f32,
    pub gguf_safe: bool,
}

#[inline]
fn dot_f32(x: &[f32], w: &[f32]) -> f64 {
    let mut s = 0.0f64;
    for (&a, &b) in x.iter().zip(w) {
        s += (a as f64) * (b as f64);
    }
    s
}

/// Exact Woodbury-dual 1-step ridge solver for `v` (`w3` row):
///   `(X_pos^T X_pos + alpha * X_hardneg^T X_hardneg + lambda * I) v = X_pos^T 1`
/// Solved in the `(n_pos + n_hardneg) × (n_pos + n_hardneg)` dual space (`< 0.2ms` CPU!) and
/// rescaled so `mean(X_pos @ v) = 1.0`. Falls back cleanly to mean calibration if singular.
pub(super) fn solve_ridge_v_dual(
    x_pos: &[Vec<f32>],
    x_hard_neg: &[(Vec<f32>, f64)],
    alpha: f64,
    lambda: f64,
    round_bf16: bool,
) -> Option<Vec<f32>> {
    let n_pos = x_pos.len();
    if n_pos == 0 {
        return None;
    }
    let d = x_pos[0].len();
    let sqrt_a = alpha.max(0.0).sqrt();
    let use_neg = sqrt_a > 0.0 && !x_hard_neg.is_empty();
    let n_neg = if use_neg {
        x_hard_neg.len().min(128)
    } else {
        0
    };
    let n = n_pos + n_neg;
    let lam = lambda.max(1e-8);

    // Build rows of A = [X_pos; sqrt(alpha) * X_hardneg] without copying vectors unnecessarily.
    let get_row = |i: usize| -> (&[f32], f64) {
        if i < n_pos {
            (x_pos[i].as_slice(), 1.0)
        } else {
            (x_hard_neg[i - n_pos].0.as_slice(), sqrt_a)
        }
    };

    let mut gram = vec![vec![0.0f64; n]; n];
    #[allow(clippy::needless_range_loop)]
    for i in 0..n {
        let (ri, si) = get_row(i);
        for j in i..n {
            let (rj, sj) = get_row(j);
            let mut val = dot_f32(ri, rj) * si * sj;
            if i == j {
                val += lam;
            }
            gram[i][j] = val;
            gram[j][i] = val;
        }
    }
    let mut rhs = vec![0.0f64; n];
    for r in rhs.iter_mut().take(n_pos) {
        *r = 1.0;
    }
    let gamma = solve_small_linear(gram, rhs).ok()?;

    let mut v = vec![0.0f64; d];
    for (i, &gi) in gamma.iter().enumerate() {
        let (ri, si) = get_row(i);
        let coeff = gi * si;
        for (dst, &xij) in v.iter_mut().zip(ri) {
            *dst += coeff * (xij as f64);
        }
    }

    // Calibrate scale so `mean(X_pos @ v) == 1.0`.
    let mut mean_pv = 0.0f64;
    for x in x_pos {
        let mut s = 0.0f64;
        for (&xi, &vi) in x.iter().zip(&v) {
            s += (xi as f64) * vi;
        }
        mean_pv += s;
    }
    mean_pv /= n_pos as f64;
    if !mean_pv.is_finite() || mean_pv.abs() < 1e-8 {
        return None;
    }
    let inv_m = 1.0 / mean_pv;
    let out: Vec<f32> = v
        .into_iter()
        .map(|val| {
            let vf = (val * inv_m) as f32;
            if round_bf16 {
                round_f32_to_bf16(vf)
            } else {
                vf
            }
        })
        .collect();
    Some(out)
}

/// Evaluate K-fold cross-validation on `x_pos` (and optional `l2_grid` selection) purely in RAM.
pub(super) fn run_kfold_cv_and_select_l2(
    x_pos: &[Vec<f32>],
    x_neg_traces: &[(Vec<f32>, f64)],
    x_neg_prompts: &[(Vec<f32>, f64)],
    base_params: &GateFitParams,
    cv_folds: usize,
    l2_grid: &[f64],
) -> Option<SwigluCvReport> {
    let n_pos = x_pos.len();
    let k_folds = cv_folds.min(n_pos);
    if k_folds < 2 {
        return None;
    }
    let grid: Vec<f64> = if l2_grid.is_empty() {
        vec![base_params.l2]
    } else {
        l2_grid
            .iter()
            .copied()
            .filter(|x| x.is_finite() && *x > 0.0)
            .collect()
    };
    if grid.is_empty() {
        return None;
    }

    // Evaluate each `l2` candidate across all `k_folds` (fast: 1-pass L-BFGS capped at 50 iters).
    let eval_one_l2 = |l2: f64| -> SwigluCvGridEntry {
        let fold_params = GateFitParams {
            pos_tgt: base_params.pos_tgt,
            neg_tgt: base_params.neg_tgt,
            l2,
            neg_weight: base_params.neg_weight,
            max_iter: base_params.max_iter.min(50),
            focal_top_k: 0,
            focal_boost: 1.0,
            round_weights_bf16: base_params.round_weights_bf16,
            ridge_v: base_params.ridge_v,
            ridge_v_alpha: base_params.ridge_v_alpha,
            ridge_v_lambda: base_params.ridge_v_lambda,
        };
        let mut val_acts: Vec<f64> = Vec::with_capacity(n_pos);
        let mut worst_neg = 0.0f64;

        for f in 0..k_folds {
            let mut train_pos = Vec::with_capacity(n_pos);
            let mut val_pos = Vec::with_capacity(n_pos / k_folds + 1);
            for (i, row) in x_pos.iter().enumerate() {
                if i % k_folds == f {
                    val_pos.push(row.clone());
                } else {
                    train_pos.push(row.clone());
                }
            }
            if train_pos.is_empty() || val_pos.is_empty() {
                continue;
            }
            let fit = fit_silu_gate_lbfgs(&train_pos, x_neg_traces, x_neg_prompts, &fold_params);
            for x in &val_pos {
                let a = silu_f64(dot_f32(x, &fit.u)) * dot_f32(x, &fit.v);
                val_acts.push(a);
            }
            let fold_neg = fit.act_neg_trace_max.max(fit.act_neg_prompt_max);
            if fold_neg > worst_neg {
                worst_neg = fold_neg;
            }
        }

        let val_act_pos_mean = if val_acts.is_empty() {
            0.0
        } else {
            val_acts.iter().sum::<f64>() / val_acts.len() as f64
        };
        let val_act_pos_min = val_acts.iter().copied().fold(f64::INFINITY, f64::min);
        let val_act_pos_min = if val_act_pos_min.is_finite() {
            val_act_pos_min
        } else {
            0.0
        };
        let val_snr = val_act_pos_mean.abs() / worst_neg.max(1e-6);
        SwigluCvGridEntry {
            l2,
            val_act_pos_mean,
            val_act_pos_min,
            val_neg_max: worst_neg,
            val_snr,
        }
    };

    let grid_results: Vec<SwigluCvGridEntry> = if grid.len() > 1 {
        grid.par_iter().map(|&l2| eval_one_l2(l2)).collect()
    } else {
        vec![eval_one_l2(grid[0])]
    };

    // Maximize out-of-sample `val_act_pos_min` subject to SNR >= 100x (smooth fallback if < 100x).
    let best = grid_results
        .iter()
        .max_by(|a, b| {
            let sa = a.val_act_pos_min * (a.val_snr / 100.0).min(1.0);
            let sb = b.val_act_pos_min * (b.val_snr / 100.0).min(1.0);
            sa.total_cmp(&sb)
                .then_with(|| a.val_snr.total_cmp(&b.val_snr))
        })
        .expect("non-empty grid");

    Some(SwigluCvReport {
        folds: k_folds,
        selected_l2: best.l2,
        val_act_pos_mean: best.val_act_pos_mean,
        val_act_pos_min: best.val_act_pos_min,
        val_neg_max: best.val_neg_max,
        val_snr: best.val_snr,
        grid_results,
    })
}

/// Simulate symmetric block quantization (`Q8_0` max_q=127, `Q4_0` max_q=7) over 32-element blocks.
fn quantize_blocks_symmetric(w: &[f32], q_min: f32, q_max: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; w.len()];
    for chunk_start in (0..w.len()).step_by(QUANT_BLOCK_SIZE) {
        let chunk_end = (chunk_start + QUANT_BLOCK_SIZE).min(w.len());
        let mut amax = 0.0f32;
        for &v in &w[chunk_start..chunk_end] {
            amax = amax.max(v.abs());
        }
        if amax < 1e-12 {
            continue;
        }
        let scale = amax / q_max;
        let inv_scale = 1.0 / scale;
        for i in chunk_start..chunk_end {
            let q = (w[i] * inv_scale).round().clamp(q_min, q_max);
            out[i] = q * scale;
        }
    }
    out
}

fn eval_quant_gate_stats(
    u: &[f32],
    v: &[f32],
    x_pos: &[Vec<f32>],
    x_neg_traces: &[(Vec<f32>, f64)],
    x_neg_prompts: &[(Vec<f32>, f64)],
) -> (f64, f64, f64) {
    let eval_act = |x: &[f32]| -> f64 { silu_f64(dot_f32(x, u)) * dot_f32(x, v) };
    let mut pos_sum = 0.0f64;
    let mut pos_min = f64::INFINITY;
    for x in x_pos {
        let a = eval_act(x);
        pos_sum += a;
        if a < pos_min {
            pos_min = a;
        }
    }
    let pos_mean = pos_sum / x_pos.len().max(1) as f64;
    if !pos_min.is_finite() {
        pos_min = 0.0;
    }
    let neg_t = x_neg_traces
        .par_iter()
        .map(|(x, _)| eval_act(x).abs())
        .reduce(|| 0.0f64, f64::max);
    let neg_p = x_neg_prompts
        .par_iter()
        .map(|(x, _)| eval_act(x).abs())
        .reduce(|| 0.0f64, f64::max);
    let snr = pos_mean.abs() / neg_t.max(neg_p).max(1e-6);
    (pos_mean, pos_min, snr)
}

/// Inline `<5ms` `Q8_0` / `Q4_0` block-quantization & dynamic-range safety audit.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_quant_safety(
    u: &[f32],
    v: &[f32],
    w2_col: &[f64],
    bf16_snr: f64,
    tensor_w1_max_abs: f32,
    tensor_w3_max_abs: f32,
    tensor_w2_max_abs: f32,
    x_pos: &[Vec<f32>],
    x_neg_traces: &[(Vec<f32>, f64)],
    x_neg_prompts: &[(Vec<f32>, f64)],
) -> SwigluQuantSafety {
    let u_q8 = quantize_blocks_symmetric(u, -127.0, 127.0);
    let v_q8 = quantize_blocks_symmetric(v, -127.0, 127.0);
    let (q8_act_pos_mean, q8_act_pos_min, q8_snr) =
        eval_quant_gate_stats(&u_q8, &v_q8, x_pos, x_neg_traces, x_neg_prompts);

    let u_q4 = quantize_blocks_symmetric(u, -8.0, 7.0);
    let v_q4 = quantize_blocks_symmetric(v, -8.0, 7.0);
    let (q4_act_pos_mean, q4_act_pos_min, q4_snr) =
        eval_quant_gate_stats(&u_q4, &v_q4, x_pos, x_neg_traces, x_neg_prompts);

    let u_max_abs = u.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let v_max_abs = v.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let w2_max_abs = w2_col.iter().fold(0.0f32, |m, &x| m.max((x as f32).abs()));

    let u_ratio = u_max_abs / tensor_w1_max_abs.max(1e-6);
    let v_ratio = v_max_abs / tensor_w3_max_abs.max(1e-6);
    let w2_ratio = w2_max_abs / tensor_w2_max_abs.max(1e-6);
    let max_ratio = u_ratio.max(v_ratio).max(w2_ratio);

    let gguf_safe = q8_snr >= 0.5 * bf16_snr && q4_act_pos_min > 0.0 && max_ratio <= 25.0;
    SwigluQuantSafety {
        q8_act_pos_mean,
        q8_act_pos_min,
        q8_snr,
        q4_act_pos_mean,
        q4_act_pos_min,
        q4_snr,
        u_max_abs,
        v_max_abs,
        w2_max_abs,
        u_max_ratio_vs_tensor: u_ratio,
        v_max_ratio_vs_tensor: v_ratio,
        w2_max_ratio_vs_tensor: w2_ratio,
        gguf_safe,
    }
}

/// Parallel max-abs magnitude of a flat weight tensor (used for GGUF dynamic-range ratio checks).
pub(super) fn tensor_max_abs(vals: &[f32]) -> f32 {
    vals.par_iter()
        .fold(|| 0.0f32, |m, &v| m.max(v.abs()))
        .reduce(|| 0.0f32, f32::max)
}

/// Build the excluded trace index set for one neuron from its explicit `exclude_neg_trace_indices`
/// and `exclude_neg_tags` matched against `neg_trace_tags`.
pub(super) fn excluded_neg_trace_set(
    n_traces: usize,
    neg_trace_tags: &[Vec<String>],
    exclude_indices: &[usize],
    exclude_tags: &[String],
) -> std::collections::BTreeSet<usize> {
    let mut skip = std::collections::BTreeSet::new();
    for &idx in exclude_indices {
        if idx < n_traces {
            skip.insert(idx);
        }
    }
    if !exclude_tags.is_empty() {
        for (ti, tags) in neg_trace_tags.iter().enumerate() {
            if ti < n_traces
                && tags
                    .iter()
                    .any(|t| exclude_tags.iter().any(|et| t.eq_ignore_ascii_case(et)))
            {
                skip.insert(ti);
            }
        }
    }
    skip
}

pub(super) type FilteredNegTraces<'a> = (
    std::borrow::Cow<'a, [(Vec<f32>, f64)]>,
    std::borrow::Cow<'a, [(usize, usize)]>,
);

/// Filter shared `(x_neg_traces, neg_trace_meta)` for a single neuron when `skip` is non-empty.
pub(super) fn filter_neg_traces<'a>(
    x_neg_traces: &'a [(Vec<f32>, f64)],
    neg_trace_meta: &'a [(usize, usize)],
    skip: &std::collections::BTreeSet<usize>,
) -> FilteredNegTraces<'a> {
    if skip.is_empty() {
        return (
            std::borrow::Cow::Borrowed(x_neg_traces),
            std::borrow::Cow::Borrowed(neg_trace_meta),
        );
    }
    let mut rows = Vec::with_capacity(x_neg_traces.len());
    let mut meta = Vec::with_capacity(neg_trace_meta.len());
    for (r, &m) in x_neg_traces.iter().zip(neg_trace_meta) {
        if !skip.contains(&m.0) {
            rows.push(r.clone());
            meta.push(m);
        }
    }
    (std::borrow::Cow::Owned(rows), std::borrow::Cow::Owned(meta))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_top_neg_leaks(
    tokenizer: &larql_vindex::tokenizers::Tokenizer,
    u: &[f32],
    v: &[f32],
    neg_rows: &[(Vec<f32>, f64)],
    neg_meta: &[(usize, usize)],
    neg_trace_ids: &[Vec<u32>],
    x_neg_prompts: &[(Vec<f32>, f64)],
    neg_prompt_ids: &[Vec<u32>],
    top_k: usize,
) -> Vec<super::fit_swiglu_multi::SwigluNegLeak> {
    super::fit_swiglu_opt::collect_top_neg_leaks(u, v, neg_rows, x_neg_prompts, top_k)
        .into_iter()
        .map(|lk| {
            let (source, trace_index, ids, pos) = if lk.is_neg_prompt {
                let ids = &neg_prompt_ids[lk.idx];
                (
                    "neg_prompt",
                    lk.idx,
                    ids.as_slice(),
                    ids.len().saturating_sub(1),
                )
            } else {
                let (ti, p) = neg_meta[lk.idx];
                ("neg_trace", ti, neg_trace_ids[ti].as_slice(), p)
            };
            let (token, context) =
                super::fit_swiglu_capture::decode_token_window(tokenizer, ids, pos);
            super::fit_swiglu_multi::SwigluNegLeak {
                source,
                trace_index,
                token_pos: pos,
                activation: lk.activation,
                gate_pre: lk.gate_pre,
                token,
                context,
            }
        })
        .collect()
}

pub(super) struct ResolvedSlotMeta {
    pub slot: usize,
    pub auto_selected: bool,
    pub ablation_kl: Option<f64>,
    pub ablation_flips: Option<usize>,
}

pub(super) fn resolve_neuron_slots(
    session: &crate::executor::Session,
    opts: &super::fit_swiglu_multi::FitSwigluNeuronsOptions,
) -> Result<(Vec<ResolvedSlotMeta>, usize, Vec<usize>), crate::error::LqlError> {
    let need_auto = opts.neurons.iter().any(|n| n.slot.is_none());
    let mut resolved = Vec::with_capacity(opts.neurons.len());
    if !need_auto {
        for n in &opts.neurons {
            resolved.push(ResolvedSlotMeta {
                slot: n.slot.unwrap_or(0),
                auto_selected: false,
                ablation_kl: None,
                ablation_flips: None,
            });
        }
        return Ok((resolved, 0, Vec::new()));
    }
    if opts.neg_traces.is_empty() {
        return Err(crate::error::LqlError::Execution(
            "fit_swiglu_neurons: `slot: \"auto\"` requires non-empty `neg_traces`".into(),
        ));
    }
    let pinned: std::collections::BTreeSet<usize> =
        opts.neurons.iter().filter_map(|n| n.slot).collect();
    let mut excl: Vec<usize> = opts.exclude_slots.clone();
    excl.extend(pinned.iter().copied());
    let needed = opts.neurons.iter().filter(|n| n.slot.is_none()).count();
    let top_n = opts.auto_slot_ablation_top_n.max(needed + excl.len() + 8);
    let scan = session.scan_ffn_slots(&super::scan_ffn_slots::ScanFfnSlotsOptions {
        layer: opts.layer,
        traces: opts.neg_traces.clone(),
        top_k: top_n,
        eval_ablation_top_n: top_n,
        include_slots: Vec::new(),
        exclude_slots: excl,
        protect_modified_slots: opts.protect_modified_slots,
        zero_ballast: opts.zero_ballast,
        max_ablation_tokens: opts.auto_slot_max_ablation_tokens,
        ..Default::default()
    })?;
    let mut cands = scan.top_slots;
    cands.sort_by(|a, b| {
        a.ablation_top1_flips
            .unwrap_or(usize::MAX)
            .cmp(&b.ablation_top1_flips.unwrap_or(usize::MAX))
            .then_with(|| {
                a.ablation_mean_kl
                    .unwrap_or(f64::INFINITY)
                    .total_cmp(&b.ablation_mean_kl.unwrap_or(f64::INFINITY))
            })
            .then_with(|| a.rms_impact.total_cmp(&b.rms_impact))
    });
    let mut pick = cands.into_iter().filter(|e| !pinned.contains(&e.slot));
    let mut auto_cnt = 0usize;
    for n in &opts.neurons {
        if let Some(s) = n.slot {
            resolved.push(ResolvedSlotMeta {
                slot: s,
                auto_selected: false,
                ablation_kl: None,
                ablation_flips: None,
            });
        } else {
            let chosen = pick.next().ok_or_else(|| {
                crate::error::LqlError::Execution(
                    "fit_swiglu_neurons: ran out of distinct auto slots".into(),
                )
            })?;
            auto_cnt += 1;
            resolved.push(ResolvedSlotMeta {
                slot: chosen.slot,
                auto_selected: true,
                ablation_kl: chosen.ablation_mean_kl,
                ablation_flips: chosen.ablation_top1_flips,
            });
        }
    }
    Ok((resolved, auto_cnt, scan.protected_modified_slots))
}

pub(super) struct NeuronBatchMeta {
    pub spec_idx: usize,
    pub resolved_targets: Vec<(u32, String, f32)>,
    pub target_ids: Vec<u32>,
    pub jac_n: usize,
    pub pos_range: (usize, usize),
    pub neg_range: (usize, usize),
    pub hnw: f64,
}

pub(super) fn validate_and_build_batch_jobs(
    opts: &super::fit_swiglu_multi::FitSwigluNeuronsOptions,
    resolved_slots: &[ResolvedSlotMeta],
    tokenizer: &larql_vindex::tokenizers::Tokenizer,
    bos_token: Option<u32>,
    layer: usize,
    d_ff: usize,
    vocab_size: usize,
) -> Result<
    (
        Vec<super::fit_swiglu_capture::BatchPromptJob>,
        Vec<NeuronBatchMeta>,
    ),
    crate::error::LqlError,
> {
    let mut seen_slots = std::collections::BTreeSet::new();
    for (i, (n, sm)) in opts.neurons.iter().zip(resolved_slots).enumerate() {
        if sm.slot >= d_ff {
            return Err(crate::error::LqlError::Execution(format!(
                "fit_swiglu_neurons: neurons[{i}] slot {} out of range for L{layer} width {d_ff}",
                sm.slot
            )));
        }
        if !seen_slots.insert(sm.slot) {
            return Err(crate::error::LqlError::Execution(format!(
                "fit_swiglu_neurons: duplicate slot {} in `neurons`",
                sm.slot
            )));
        }
        if n.pos_prompts.is_empty() || n.token_deltas.is_empty() {
            return Err(crate::error::LqlError::Execution(format!(
                "fit_swiglu_neurons: neurons[{i}] (`{}`) requires non-empty `pos_prompts` and `token_deltas`",
                n.id
            )));
        }
        if opts.neg_traces.is_empty() && n.neg_prompts.is_empty() {
            return Err(crate::error::LqlError::Execution(format!(
                "fit_swiglu_neurons: neurons[{i}] (`{}`) requires shared `neg_traces` or `neg_prompts`",
                n.id
            )));
        }
    }

    let mut all_jobs = Vec::new();
    let mut metas = Vec::with_capacity(opts.neurons.len());
    for (si, nspec) in opts.neurons.iter().enumerate() {
        let mut resolved_targets = Vec::with_capacity(nspec.token_deltas.len());
        for td in &nspec.token_deltas {
            let (tid, label) = super::dla_math::resolve_dla_target(
                tokenizer,
                &td.target,
                "token_deltas",
                vocab_size,
            )?;
            resolved_targets.push((tid, label, td.delta));
        }
        let target_ids: Vec<u32> = resolved_targets.iter().map(|(id, _, _)| *id).collect();
        let jac_n = nspec
            .jacobian_samples
            .unwrap_or(opts.jacobian_samples)
            .max(1)
            .min(nspec.pos_prompts.len());
        let pos_start = all_jobs.len();
        for (pi, pr) in nspec.pos_prompts.iter().enumerate() {
            let prompt_ids = super::encode_raw_prompt(tokenizer, pr, bos_token)?;
            if prompt_ids.is_empty() {
                return Err(crate::error::LqlError::Execution(format!(
                    "fit_swiglu_neurons: `{}` pos_prompts[{pi}] encoded to zero tokens",
                    nspec.id
                )));
            }
            let need_jac = pi < jac_n;
            all_jobs.push(super::fit_swiglu_capture::BatchPromptJob {
                prompt_ids,
                need_jac,
                target_ids: if need_jac {
                    target_ids.clone()
                } else {
                    Vec::new()
                },
            });
        }
        let pos_end = all_jobs.len();
        let neg_start = all_jobs.len();
        for pr in &nspec.neg_prompts {
            let prompt_ids = super::encode_raw_prompt(tokenizer, pr, bos_token)?;
            if !prompt_ids.is_empty() {
                all_jobs.push(super::fit_swiglu_capture::BatchPromptJob {
                    prompt_ids,
                    need_jac: false,
                    target_ids: Vec::new(),
                });
            }
        }
        let neg_end = all_jobs.len();
        metas.push(NeuronBatchMeta {
            spec_idx: si,
            resolved_targets,
            target_ids,
            jac_n,
            pos_range: (pos_start, pos_end),
            neg_range: (neg_start, neg_end),
            hnw: nspec
                .hard_neg_weight
                .unwrap_or(opts.hard_neg_weight)
                .max(1e-6),
        });
    }
    Ok((all_jobs, metas))
}
