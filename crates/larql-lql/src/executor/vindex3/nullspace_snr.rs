//! `profile_nullspace_snr`: `0 MB GPU` pre-edit circuit selector computing per-head
//! `nullspace_snr` / `mahalanobis_snr` and per-FFN-column `(target_act, protected_rms, protected_max)`
//! sniper vs global-trap diagnostics in one batched CPU pass per prompt/trace.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest,
};
use larql_vindex::format::vindex3::opplan::LayerFfn;
use rayon::prelude::*;
use serde::Serialize;

use super::nullspace_math::{
    compute_trace_token_weights, NullspaceProjector, NullspaceTokenWeightRule, NullspaceTraceSpec,
};
use super::{encode_raw_prompt, prepared_operands_for_session, v3_continuation};
use crate::error::LqlError;
use crate::executor::{Backend, Session};

/// Options controlling [`Session::profile_nullspace_snr`].
#[derive(Debug, Clone)]
pub struct ProfileNullspaceSnrOptions {
    pub target_prompts: Vec<String>,
    pub nullspace_traces: Vec<NullspaceTraceSpec>,
    pub token_weights: Vec<NullspaceTokenWeightRule>,
    pub layers: Option<Vec<usize>>,
    /// Optional explicit `(layer, column)` FFN neurons to always report in `requested_ffn_columns`.
    pub ffn_columns: Vec<(usize, usize)>,
    pub top_k: usize,
    pub rel_lam: f64,
}

/// Per-head signal-to-protected-noise diagnostics for selecting surgical attention heads.
#[derive(Debug, Clone, Serialize)]
pub struct HeadSnrEntry {
    pub layer: usize,
    pub head: usize,
    pub target_rms: f64,
    pub protected_rms: f64,
    pub protected_dir_var: f64,
    pub nullspace_retention: f64,
    pub nullspace_snr: f64,
    pub mahalanobis_snr: f64,
}

/// Per-FFN-column activation sniper vs global-housekeeping-trap diagnostics.
#[derive(Debug, Clone, Serialize)]
pub struct FfnColumnSnrEntry {
    pub layer: usize,
    pub column: usize,
    pub target_act_mean: f64,
    pub target_act_abs_mean: f64,
    pub target_act_max: f64,
    pub protected_rms: f64,
    pub protected_max: f64,
    pub protected_active_frac: f64,
    pub sniper_snr: f64,
    pub classification: &'static str,
}

/// Structured output of [`Session::profile_nullspace_snr`].
#[derive(Debug, Clone, Serialize)]
pub struct ProfileNullspaceSnrReport {
    pub target_prompts_count: usize,
    pub protected_traces_count: usize,
    pub protected_tokens_collected: usize,
    pub layers_profiled: Vec<usize>,
    pub rel_lam: f64,
    pub recommended_heads: BTreeMap<usize, Vec<usize>>,
    pub top_heads: Vec<HeadSnrEntry>,
    pub requested_ffn_columns: Vec<FfnColumnSnrEntry>,
    pub top_ffn_columns: Vec<FfnColumnSnrEntry>,
    pub elapsed_ms: f64,
}

struct FfnRunningStats {
    sum_w_z2: Vec<f64>,
    max_abs_z: Vec<f64>,
    active_w: Vec<f64>,
}

impl FfnRunningStats {
    fn new(width: usize) -> Self {
        Self {
            sum_w_z2: vec![0.0; width],
            max_abs_z: vec![0.0; width],
            active_w: vec![0.0; width],
        }
    }
}

impl Session {
    /// Profile per-head `nullspace_snr` / `mahalanobis_snr` and per-FFN-column
    /// `(target_act, protected_rms, protected_max)` across `target_prompts` vs
    /// token-weighted `nullspace_traces` at `0 MB GPU`.
    pub fn profile_nullspace_snr(
        &mut self,
        opts: &ProfileNullspaceSnrOptions,
    ) -> Result<ProfileNullspaceSnrReport, LqlError> {
        if opts.target_prompts.is_empty() {
            return Err(LqlError::Execution(
                "profile_nullspace_snr requires at least one target prompt".into(),
            ));
        }
        if opts.nullspace_traces.is_empty() {
            return Err(LqlError::Execution(
                "profile_nullspace_snr requires at least one nullspace trace".into(),
            ));
        }
        if !opts.rel_lam.is_finite() || opts.rel_lam <= 0.0 {
            return Err(LqlError::Execution(format!(
                "profile_nullspace_snr rel_lam must be finite and > 0, got {}",
                opts.rel_lam
            )));
        }
        let start = std::time::Instant::now();
        let top_k = opts.top_k.max(1);

        let Backend::Vindex3 {
            runtime,
            tokenizer,
            overlay,
            bos_token,
            prepared_cache,
            ..
        } = &mut self.backend
        else {
            return Err(LqlError::Execution(
                "profile_nullspace_snr requires a bound VINDEX3 container".into(),
            ));
        };
        let tokenizer = tokenizer.as_ref().ok_or_else(|| {
            LqlError::Execution("profile_nullspace_snr requires a tokenizer in VINDEX3".into())
        })?;
        let plan = runtime.plan();
        if !plan.residual_topology.is_single_stream() {
            return Err(LqlError::Execution(
                "profile_nullspace_snr requires a single-stream residual topology".into(),
            ));
        }

        // 1. Resolve profiled layers (union of `opts.layers` and any layer in `opts.ffn_columns`).
        let mut layer_set: BTreeSet<usize> = match &opts.layers {
            Some(ls) if !ls.is_empty() => {
                for &l in ls {
                    if l >= plan.layers.len() {
                        return Err(LqlError::Execution(format!(
                            "profile_nullspace_snr: layer {l} out of range (model has {} layers)",
                            plan.layers.len()
                        )));
                    }
                }
                ls.iter().copied().collect()
            }
            _ => (0..plan.layers.len()).collect(),
        };
        for &(l, c) in &opts.ffn_columns {
            if l >= plan.layers.len() {
                return Err(LqlError::Execution(format!(
                    "profile_nullspace_snr: FFN layer {l} out of range (model has {} layers)",
                    plan.layers.len()
                )));
            }
            let dense = plan.layers[l]
                .ffn
                .as_ref()
                .and_then(LayerFfn::dense)
                .ok_or_else(|| {
                    LqlError::Execution(format!(
                        "profile_nullspace_snr: layer {l} does not have a dense FFN"
                    ))
                })?;
            if c >= dense.down.shape[1] {
                return Err(LqlError::Execution(format!(
                    "profile_nullspace_snr: FFN column {c} out of range at L{l} (width {})",
                    dense.down.shape[1]
                )));
            }
            layer_set.insert(l);
        }

        let mut attn_meta: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        let mut ffn_widths: BTreeMap<usize, usize> = BTreeMap::new();
        let mut tap_req = BatchTapRequest::default();
        for &l in &layer_set {
            if let Some(attn) = plan.layers[l].attention.softmax() {
                attn_meta.insert(l, (attn.num_q_heads, attn.head_dim));
                tap_req.attn_head_out.insert(l);
            }
            if let Some(dense) = plan.layers[l].ffn.as_ref().and_then(LayerFfn::dense) {
                ffn_widths.insert(l, dense.down.shape[1]);
                tap_req.ffn_down_input.insert(l);
            }
        }
        if attn_meta.is_empty() && ffn_widths.is_empty() {
            return Err(LqlError::Execution(
                "profile_nullspace_snr: selected layers have neither softmax attention nor dense FFN"
                    .into(),
            ));
        }

        let (ops, _, _) = prepared_operands_for_session(runtime, overlay, prepared_cache)?;

        // 2. Capture last-position target activations across all `target_prompts`.
        let mut target_heads: BTreeMap<(usize, usize), Vec<Vec<f64>>> = BTreeMap::new();
        let mut target_ffn: BTreeMap<usize, Vec<Vec<f32>>> = BTreeMap::new();
        for (pi, text) in opts.target_prompts.iter().enumerate() {
            let ids = encode_raw_prompt(tokenizer, text, *bos_token)?;
            if ids.is_empty() {
                return Err(LqlError::Execution(format!(
                    "profile_nullspace_snr: target prompt {pi} encoded to zero tokens"
                )));
            }
            let mut kv = v3_continuation(runtime)?.build();
            let mut tap_out = BatchTapOutput::default();
            prefill_prepared_hidden_resumed(
                plan,
                &ops,
                &ids,
                runtime.backend(),
                &mut *kv,
                None,
                &mut |_| Ok(()),
                Some((&tap_req, &mut tap_out)),
            )
            .map_err(|e| LqlError::exec("profile_nullspace_snr target forward failed", e))?;

            for (&l, &(nh, hd)) in &attn_meta {
                let last = tap_out
                    .attn_head_out
                    .get(&l)
                    .and_then(|v| v.last())
                    .ok_or_else(|| {
                        LqlError::Execution(format!("missing attn_head_out tap at L{l}"))
                    })?;
                for h in 0..nh {
                    let v: Vec<f64> = last[h * hd..(h + 1) * hd]
                        .iter()
                        .map(|&x| x as f64)
                        .collect();
                    target_heads.entry((l, h)).or_default().push(v);
                }
            }
            for &l in ffn_widths.keys() {
                let last = tap_out
                    .ffn_down_input
                    .get(&l)
                    .and_then(|v| v.last())
                    .ok_or_else(|| {
                        LqlError::Execution(format!("missing ffn_down_input tap at L{l}"))
                    })?;
                target_ffn.entry(l).or_default().push(last.clone());
            }
        }

        // 3. Stream protected traces: accumulate per-head samples & streaming O(d_ff) FFN stats.
        let mut prot_heads: BTreeMap<(usize, usize), Vec<Vec<f32>>> = BTreeMap::new();
        let mut ffn_stats: BTreeMap<usize, FfnRunningStats> = ffn_widths
            .iter()
            .map(|(&l, &w)| (l, FfnRunningStats::new(w)))
            .collect();
        let mut sample_weights: Vec<f64> = Vec::new();
        let mut tok_w_cache: HashMap<u32, f64> = HashMap::new();
        let mut protected_tokens_collected = 0usize;

        for (ti, spec) in opts.nullspace_traces.iter().enumerate() {
            let ids = encode_raw_prompt(tokenizer, &spec.text, *bos_token)?;
            if ids.is_empty() {
                return Err(LqlError::Execution(format!(
                    "profile_nullspace_snr: nullspace trace {ti} encoded to zero tokens"
                )));
            }
            let tw = compute_trace_token_weights(
                tokenizer,
                &ids,
                spec.weight,
                &opts.token_weights,
                &mut tok_w_cache,
            )?;
            protected_tokens_collected += ids.len();
            let mut kv = v3_continuation(runtime)?.build();
            let mut tap_out = BatchTapOutput::default();
            prefill_prepared_hidden_resumed(
                plan,
                &ops,
                &ids,
                runtime.backend(),
                &mut *kv,
                None,
                &mut |_| Ok(()),
                Some((&tap_req, &mut tap_out)),
            )
            .map_err(|e| LqlError::exec("profile_nullspace_snr trace forward failed", e))?;

            for (&l, &(nh, hd)) in &attn_meta {
                let rows = tap_out.attn_head_out.remove(&l).ok_or_else(|| {
                    LqlError::Execution(format!("missing attn_head_out tap at L{l}"))
                })?;
                for h in 0..nh {
                    let entry = prot_heads.entry((l, h)).or_default();
                    for row in &rows {
                        entry.push(row[h * hd..(h + 1) * hd].to_vec());
                    }
                }
            }
            for &l in ffn_widths.keys() {
                let rows = tap_out.ffn_down_input.remove(&l).ok_or_else(|| {
                    LqlError::Execution(format!("missing ffn_down_input tap at L{l}"))
                })?;
                let st = ffn_stats.get_mut(&l).expect("ffn stats");
                for (row, &w) in rows.iter().zip(&tw) {
                    for (c, &z) in row.iter().enumerate() {
                        let za = (z as f64).abs();
                        st.sum_w_z2[c] += w * za * za;
                        if za > st.max_abs_z[c] {
                            st.max_abs_z[c] = za;
                        }
                        if za > 0.1 {
                            st.active_w[c] += w;
                        }
                    }
                }
            }
            sample_weights.extend(tw);
        }
        let sum_w: f64 = sample_weights.iter().copied().sum();

        // 4. Compute exact per-head `nullspace_snr`, `nullspace_retention`, and `mahalanobis_snr` in parallel.
        let head_keys: Vec<(usize, usize)> = prot_heads.keys().copied().collect();
        let mut all_heads: Vec<HeadSnrEntry> = head_keys
            .par_iter()
            .map(|&(l, h)| {
                let p_samps = &prot_heads[&(l, h)];
                let t_vecs = &target_heads[&(l, h)];
                score_head(l, h, t_vecs, p_samps, &sample_weights, sum_w, opts.rel_lam)
            })
            .collect::<Result<Vec<_>, _>>()?;
        all_heads.sort_by(|a, b| {
            b.nullspace_snr
                .total_cmp(&a.nullspace_snr)
                .then_with(|| a.layer.cmp(&b.layer))
                .then_with(|| a.head.cmp(&b.head))
        });
        let top_heads: Vec<HeadSnrEntry> = all_heads.into_iter().take(top_k).collect();
        let mut recommended_heads: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for h in &top_heads {
            recommended_heads.entry(h.layer).or_default().push(h.head);
        }
        for hs in recommended_heads.values_mut() {
            hs.sort_unstable();
        }

        // 5. Score explicitly requested FFN columns AND discover top-`top_k` sniper FFN columns.
        let mut requested_ffn_columns = Vec::with_capacity(opts.ffn_columns.len());
        let mut seen_req = BTreeSet::new();
        for &(l, c) in &opts.ffn_columns {
            if seen_req.insert((l, c)) {
                requested_ffn_columns.push(score_ffn_column(
                    l,
                    c,
                    &target_ffn[&l],
                    &ffn_stats[&l],
                    sum_w,
                ));
            }
        }
        let mut all_ffn: Vec<FfnColumnSnrEntry> = Vec::new();
        for (&l, &width) in &ffn_widths {
            let t_rows = &target_ffn[&l];
            let st = &ffn_stats[&l];
            let layer_cols: Vec<FfnColumnSnrEntry> = (0..width)
                .into_par_iter()
                .map(|c| score_ffn_column(l, c, t_rows, st, sum_w))
                .collect();
            all_ffn.extend(layer_cols);
        }
        all_ffn.sort_by(|a, b| {
            b.sniper_snr
                .total_cmp(&a.sniper_snr)
                .then_with(|| a.layer.cmp(&b.layer))
                .then_with(|| a.column.cmp(&b.column))
        });
        let top_ffn_columns: Vec<FfnColumnSnrEntry> = all_ffn.into_iter().take(top_k).collect();

        Ok(ProfileNullspaceSnrReport {
            target_prompts_count: opts.target_prompts.len(),
            protected_traces_count: opts.nullspace_traces.len(),
            protected_tokens_collected,
            layers_profiled: layer_set.into_iter().collect(),
            rel_lam: opts.rel_lam,
            recommended_heads,
            top_heads,
            requested_ffn_columns,
            top_ffn_columns,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

fn score_head(
    layer: usize,
    head: usize,
    t_vecs: &[Vec<f64>],
    p_samps: &[Vec<f32>],
    weights: &[f64],
    sum_w: f64,
    rel_lam: f64,
) -> Result<HeadSnrEntry, LqlError> {
    let proj = NullspaceProjector::from_weighted_activations(p_samps, weights, rel_lam)?;
    let lam = proj.lam();
    let protected_rms = proj.trace_c().max(0.0).sqrt();
    let nt = t_vecs.len().max(1) as f64;
    let mut sum_t_sq = 0.0f64;
    let mut sum_dir_var = 0.0f64;
    let mut sum_ret = 0.0f64;
    let mut sum_snr = 0.0f64;
    let mut sum_mah = 0.0f64;

    for a in t_vecs {
        let a_sq: f64 = a.iter().map(|v| v * v).sum();
        sum_t_sq += a_sq;
        if a_sq <= 1e-18 {
            continue;
        }
        // Directional variance `(1/W) Σ w_i (a·x_i)^2 / ||a||^2`.
        let mut dir_num = 0.0f64;
        for (x, &w) in p_samps.iter().zip(weights) {
            let dot: f64 = a.iter().zip(x).map(|(&ai, &xi)| ai * (xi as f64)).sum();
            dir_num += w * dot * dot;
        }
        let dir_var = dir_num / (sum_w * a_sq);
        let p_a = proj.apply_vec(a);
        let p_a_sq: f64 = p_a.iter().map(|v| v * v).sum();
        let a_dot_pa: f64 = a.iter().zip(&p_a).map(|(x, y)| x * y).sum();
        sum_dir_var += dir_var;
        sum_ret += (p_a_sq / a_sq).clamp(0.0, 1.0);
        sum_snr += a_sq / (dir_var + lam);
        sum_mah += (a_dot_pa / lam).max(0.0);
    }

    Ok(HeadSnrEntry {
        layer,
        head,
        target_rms: (sum_t_sq / nt).sqrt(),
        protected_rms,
        protected_dir_var: sum_dir_var / nt,
        nullspace_retention: sum_ret / nt,
        nullspace_snr: sum_snr / nt,
        mahalanobis_snr: sum_mah / nt,
    })
}

fn score_ffn_column(
    layer: usize,
    column: usize,
    t_rows: &[Vec<f32>],
    st: &FfnRunningStats,
    sum_w: f64,
) -> FfnColumnSnrEntry {
    let nt = t_rows.len().max(1) as f64;
    let mut sum_z = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut max_abs = 0.0f64;
    for r in t_rows {
        let v = r[column] as f64;
        sum_z += v;
        let va = v.abs();
        sum_abs += va;
        if va > max_abs {
            max_abs = va;
        }
    }
    let target_act_mean = sum_z / nt;
    let target_act_abs_mean = sum_abs / nt;
    let protected_rms = (st.sum_w_z2[column] / sum_w.max(1e-12)).sqrt();
    let protected_max = st.max_abs_z[column];
    let protected_active_frac = st.active_w[column] / sum_w.max(1e-12);
    let sniper_snr = (target_act_abs_mean * target_act_abs_mean) / (protected_rms * protected_rms + 1e-4);
    let classification = if protected_rms >= 2.0 || protected_max >= 10.0 {
        "global_trap"
    } else if protected_rms < 0.5 && target_act_abs_mean >= 0.5 {
        "sniper"
    } else {
        "mixed"
    };
    FfnColumnSnrEntry {
        layer,
        column,
        target_act_mean,
        target_act_abs_mean,
        target_act_max: max_abs,
        protected_rms,
        protected_max,
        protected_active_frac,
        sniper_snr,
        classification,
    }
}
