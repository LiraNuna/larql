//! `profile_nullspace_snr`: `0 MB GPU` pre-edit circuit selector computing per-head
//! `nullspace_snr` / `mahalanobis_snr` and per-FFN-column `(target_act, target_act_std,
//! protected_rms, protected_max, contrast_ratio)` sniper vs global-trap diagnostics across one or
//! more `target_groups` in a single protected pass, with compact `< 9 MB` `.safetensors` caching.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest,
};
use larql_vindex::format::vindex3::opplan::LayerFfn;
use rayon::prelude::*;
use serde::Serialize;

use super::nullspace_math::{
    NullspaceProjector, NullspaceTokenWeightRule, NullspaceTraceSpec,
};
use super::nullspace_snr_io::{
    collect_protected_stats, load_protected_stats_file, save_protected_stats_file,
    FfnProtectedStats,
};
use super::{encode_raw_prompt, prepared_operands_for_session, v3_continuation};
use crate::error::LqlError;
use crate::executor::{Backend, Session};

/// Options controlling [`Session::profile_nullspace_snr`].
#[derive(Debug, Clone)]
pub struct ProfileNullspaceSnrOptions {
    /// Single-group target prompts (used when `target_groups` is empty).
    pub target_prompts: Vec<String>,
    /// Named multi-group target prompts (`{"wart2": [...], "wart1": [...], "wart3": [...]}`),
    /// sharing ONE protected trace pass across all groups!
    pub target_groups: BTreeMap<String, Vec<String>>,
    /// Optional contrast prompts (e.g. coding `<think>` pos-0) separating domain-specific snipers
    /// from universal `<think>` pos-0 triggers (`contrast_ratio`).
    pub contrast_prompts: Vec<String>,
    pub nullspace_traces: Vec<NullspaceTraceSpec>,
    pub token_weights: Vec<NullspaceTokenWeightRule>,
    pub layers: Option<Vec<usize>>,
    /// Optional explicit `(layer, column)` FFN neurons to always report in `requested_ffn_columns`.
    pub ffn_columns: Vec<(usize, usize)>,
    pub top_k: usize,
    pub rel_lam: f64,
    /// Optional `.safetensors` file saving protected head covariances + FFN stats for instant reuse.
    pub save_protected_stats: Option<String>,
    /// Optional cached `.safetensors` file skipping protected trace forward passes (`~2s` scans!).
    pub protected_stats_path: Option<String>,
}

/// Per-head signal-to-protected-noise diagnostics for selecting surgical attention heads.
#[derive(Debug, Clone, Serialize)]
pub struct HeadSnrEntry {
    pub layer: usize,
    pub head: usize,
    pub target_rms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contrast_rms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contrast_ratio: Option<f64>,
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
    pub target_act_std: f64,
    pub target_act_abs_mean: f64,
    pub target_act_max: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contrast_act_abs_mean: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contrast_ratio: Option<f64>,
    pub protected_rms: f64,
    pub protected_max: f64,
    pub protected_active_frac: f64,
    pub sniper_snr: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contrast_sniper_snr: Option<f64>,
    pub classification: &'static str,
}

/// Per-group sniper & head-SNR summary inside [`ProfileNullspaceSnrReport::groups`].
#[derive(Debug, Clone, Serialize)]
pub struct SnrGroupResult {
    pub target_prompts_count: usize,
    pub recommended_heads: BTreeMap<usize, Vec<usize>>,
    pub top_heads: Vec<HeadSnrEntry>,
    pub requested_ffn_columns: Vec<FfnColumnSnrEntry>,
    pub top_ffn_columns: Vec<FfnColumnSnrEntry>,
}

/// Structured output of [`Session::profile_nullspace_snr`].
#[derive(Debug, Clone, Serialize)]
pub struct ProfileNullspaceSnrReport {
    pub target_prompts_count: usize,
    pub contrast_prompts_count: usize,
    pub protected_traces_count: usize,
    pub protected_tokens_collected: usize,
    pub loaded_from_cache: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved_protected_stats: Option<String>,
    pub layers_profiled: Vec<usize>,
    pub rel_lam: f64,
    pub recommended_heads: BTreeMap<usize, Vec<usize>>,
    pub top_heads: Vec<HeadSnrEntry>,
    pub requested_ffn_columns: Vec<FfnColumnSnrEntry>,
    pub top_ffn_columns: Vec<FfnColumnSnrEntry>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub groups: BTreeMap<String, SnrGroupResult>,
    pub elapsed_ms: f64,
}

struct CapturedPromptActs {
    heads: BTreeMap<(usize, usize), Vec<f64>>,
    ffn: BTreeMap<usize, Vec<f32>>,
}

impl Session {
    /// Profile per-head `nullspace_snr` / `mahalanobis_snr` and per-FFN-column
    /// `(target_act, target_act_std, protected_rms, protected_max, contrast_ratio)` across one or
    /// more `target_groups` vs cached or live token-weighted `nullspace_traces` at `0 MB GPU`.
    pub fn profile_nullspace_snr(
        &mut self,
        opts: &ProfileNullspaceSnrOptions,
    ) -> Result<ProfileNullspaceSnrReport, LqlError> {
        let mut resolved_groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
        if !opts.target_groups.is_empty() {
            for (name, prompts) in &opts.target_groups {
                if prompts.is_empty() {
                    return Err(LqlError::Execution(format!(
                        "profile_nullspace_snr: target_groups.{name} must not be empty"
                    )));
                }
                resolved_groups.insert(name.clone(), prompts.clone());
            }
        } else if !opts.target_prompts.is_empty() {
            resolved_groups.insert("default".to_string(), opts.target_prompts.clone());
        } else {
            return Err(LqlError::Execution(
                "profile_nullspace_snr requires `target_prompts` or non-empty `target_groups`"
                    .into(),
            ));
        }

        if opts.protected_stats_path.is_none() && opts.nullspace_traces.is_empty() {
            return Err(LqlError::Execution(
                "profile_nullspace_snr requires `nullspace_traces` or `protected_stats_path`"
                    .into(),
            ));
        }
        if opts.protected_stats_path.is_some() && !opts.nullspace_traces.is_empty() {
            return Err(LqlError::Execution(
                "profile_nullspace_snr: pass either `nullspace_traces` or `protected_stats_path`, not both"
                    .into(),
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

        // 2. Capture last-position activations ONCE per unique prompt across all groups + contrast!
        let mut unique_prompts: Vec<String> = Vec::new();
        let mut prompt_idx: BTreeMap<String, usize> = BTreeMap::new();
        for prompts in resolved_groups.values() {
            for p in prompts {
                if !prompt_idx.contains_key(p) {
                    prompt_idx.insert(p.clone(), unique_prompts.len());
                    unique_prompts.push(p.clone());
                }
            }
        }
        for p in &opts.contrast_prompts {
            if !prompt_idx.contains_key(p) {
                prompt_idx.insert(p.clone(), unique_prompts.len());
                unique_prompts.push(p.clone());
            }
        }

        let mut captured: Vec<CapturedPromptActs> = Vec::with_capacity(unique_prompts.len());
        for (pi, text) in unique_prompts.iter().enumerate() {
            let ids = encode_raw_prompt(tokenizer, text, *bos_token)?;
            if ids.is_empty() {
                return Err(LqlError::Execution(format!(
                    "profile_nullspace_snr: prompt {pi} encoded to zero tokens"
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
            .map_err(|e| LqlError::exec("profile_nullspace_snr prompt forward failed", e))?;

            let mut heads = BTreeMap::new();
            for (&l, &(nh, hd)) in &attn_meta {
                let last = tap_out
                    .attn_head_out
                    .get(&l)
                    .and_then(|v| v.last())
                    .ok_or_else(|| {
                        LqlError::Execution(format!("missing attn_head_out tap at L{l}"))
                    })?;
                for h in 0..nh {
                    heads.insert(
                        (l, h),
                        last[h * hd..(h + 1) * hd]
                            .iter()
                            .map(|&x| x as f64)
                            .collect(),
                    );
                }
            }
            let mut ffn = BTreeMap::new();
            for &l in ffn_widths.keys() {
                let last = tap_out
                    .ffn_down_input
                    .get(&l)
                    .and_then(|v| v.last())
                    .ok_or_else(|| {
                        LqlError::Execution(format!("missing ffn_down_input tap at L{l}"))
                    })?;
                ffn.insert(l, last.clone());
            }
            captured.push(CapturedPromptActs { heads, ffn });
        }

        // 3. Load cached protected stats (`< 15 ms`!) OR stream `nullspace_traces` ONCE!
        let prot_bundle = if let Some(ref p) = opts.protected_stats_path {
            load_protected_stats_file(Path::new(p), &attn_meta, &ffn_widths)?
        } else {
            collect_protected_stats(
                runtime,
                &ops,
                tokenizer,
                *bos_token,
                &attn_meta,
                &ffn_widths,
                &tap_req,
                &opts.nullspace_traces,
                &opts.token_weights,
            )?
        };
        let saved_protected_stats = if let Some(ref out_p) = opts.save_protected_stats {
            save_protected_stats_file(Path::new(out_p), &prot_bundle)?;
            Some(out_p.clone())
        } else {
            None
        };

        // 4. Pre-build per-head ridge projectors `P_⊥^(l,h)` ONCE in parallel across all `(l, h)`!
        let head_keys: Vec<(usize, usize)> = prot_bundle.head_covs.keys().copied().collect();
        let head_projs_vec: Vec<((usize, usize), NullspaceProjector)> = head_keys
            .par_iter()
            .map(|&(l, h)| {
                let (hd, ref cov) = prot_bundle.head_covs[&(l, h)];
                let p = NullspaceProjector::from_covariance_f32(cov, hd, opts.rel_lam)?;
                Ok(((l, h), p))
            })
            .collect::<Result<Vec<_>, LqlError>>()?;
        let head_projs: BTreeMap<(usize, usize), NullspaceProjector> =
            head_projs_vec.into_iter().collect();

        // Pre-aggregate contrast activations (if provided) so every group reuses them in O(1).
        let contrast_indices: Vec<usize> = opts
            .contrast_prompts
            .iter()
            .map(|p| prompt_idx[p])
            .collect();
        let contrast_head_rms: BTreeMap<(usize, usize), f64> = if contrast_indices.is_empty() {
            BTreeMap::new()
        } else {
            head_keys
                .iter()
                .map(|&k| {
                    let sum_sq: f64 = contrast_indices
                        .iter()
                        .map(|&ci| captured[ci].heads[&k].iter().map(|v| v * v).sum::<f64>())
                        .sum();
                    (k, (sum_sq / (contrast_indices.len() as f64)).sqrt())
                })
                .collect()
        };
        let contrast_ffn_abs: BTreeMap<usize, Vec<f64>> = if contrast_indices.is_empty() {
            BTreeMap::new()
        } else {
            ffn_widths
                .iter()
                .map(|(&l, &w)| {
                    let mut sums = vec![0.0f64; w];
                    for &ci in &contrast_indices {
                        for (dst, &v) in sums.iter_mut().zip(&captured[ci].ffn[&l]) {
                            *dst += (v as f64).abs();
                        }
                    }
                    let inv = 1.0 / (contrast_indices.len() as f64);
                    for s in &mut sums {
                        *s *= inv;
                    }
                    (l, sums)
                })
                .collect()
        };

        // 5. Score every target group cleanly reusing `head_projs` & `prot_bundle`!
        let has_contrast = !contrast_indices.is_empty();
        let mut group_results: BTreeMap<String, SnrGroupResult> = BTreeMap::new();
        let mut total_target_prompts = 0usize;
        for (gname, gprompts) in &resolved_groups {
            total_target_prompts += gprompts.len();
            let g_idxs: Vec<usize> = gprompts.iter().map(|p| prompt_idx[p]).collect();

            let mut all_heads: Vec<HeadSnrEntry> = head_keys
                .par_iter()
                .map(|&(l, h)| {
                    let (hd, ref cov) = prot_bundle.head_covs[&(l, h)];
                    let proj = &head_projs[&(l, h)];
                    let c_rms = contrast_head_rms.get(&(l, h)).copied();
                    score_head_from_cov(l, h, hd, cov, proj, &captured, &g_idxs, c_rms)
                })
                .collect();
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

            let mut requested_ffn_columns = Vec::with_capacity(opts.ffn_columns.len());
            let mut seen_req = BTreeSet::new();
            for &(l, c) in &opts.ffn_columns {
                if seen_req.insert((l, c)) {
                    let c_abs = contrast_ffn_abs.get(&l).map(|v| v[c]);
                    requested_ffn_columns.push(score_ffn_column(
                        l,
                        c,
                        &captured,
                        &g_idxs,
                        &prot_bundle.ffn_stats[&l],
                        c_abs,
                    ));
                }
            }

            let mut all_ffn: Vec<FfnColumnSnrEntry> = Vec::new();
            for (&l, &width) in &ffn_widths {
                let st = &prot_bundle.ffn_stats[&l];
                let c_vec = contrast_ffn_abs.get(&l);
                let layer_cols: Vec<FfnColumnSnrEntry> = (0..width)
                    .into_par_iter()
                    .map(|c| {
                        score_ffn_column(
                            l,
                            c,
                            &captured,
                            &g_idxs,
                            st,
                            c_vec.map(|v| v[c]),
                        )
                    })
                    .collect();
                all_ffn.extend(layer_cols);
            }
            all_ffn.sort_by(|a, b| {
                let ka = if has_contrast {
                    a.contrast_sniper_snr.unwrap_or(a.sniper_snr)
                } else {
                    a.sniper_snr
                };
                let kb = if has_contrast {
                    b.contrast_sniper_snr.unwrap_or(b.sniper_snr)
                } else {
                    b.sniper_snr
                };
                kb.total_cmp(&ka)
                    .then_with(|| a.layer.cmp(&b.layer))
                    .then_with(|| a.column.cmp(&b.column))
            });
            let top_ffn_columns: Vec<FfnColumnSnrEntry> = all_ffn.into_iter().take(top_k).collect();

            group_results.insert(
                gname.clone(),
                SnrGroupResult {
                    target_prompts_count: gprompts.len(),
                    recommended_heads,
                    top_heads,
                    requested_ffn_columns,
                    top_ffn_columns,
                },
            );
        }

        let primary = group_results
            .values()
            .next()
            .expect("at least one target group")
            .clone();
        let groups_out = if opts.target_groups.is_empty() {
            BTreeMap::new()
        } else {
            group_results
        };

        Ok(ProfileNullspaceSnrReport {
            target_prompts_count: total_target_prompts,
            contrast_prompts_count: opts.contrast_prompts.len(),
            protected_traces_count: prot_bundle.traces_count,
            protected_tokens_collected: prot_bundle.tokens_collected,
            loaded_from_cache: prot_bundle.loaded_from_cache,
            saved_protected_stats,
            layers_profiled: layer_set.into_iter().collect(),
            rel_lam: opts.rel_lam,
            recommended_heads: primary.recommended_heads,
            top_heads: primary.top_heads,
            requested_ffn_columns: primary.requested_ffn_columns,
            top_ffn_columns: primary.top_ffn_columns,
            groups: groups_out,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn score_head_from_cov(
    layer: usize,
    head: usize,
    hd: usize,
    cov: &[f32],
    proj: &NullspaceProjector,
    captured: &[CapturedPromptActs],
    g_idxs: &[usize],
    contrast_rms: Option<f64>,
) -> HeadSnrEntry {
    let lam = proj.lam();
    let protected_rms = proj.trace_c().max(0.0).sqrt();
    let nt = g_idxs.len().max(1) as f64;
    let mut sum_t_sq = 0.0f64;
    let mut sum_dir_var = 0.0f64;
    let mut sum_ret = 0.0f64;
    let mut sum_snr = 0.0f64;
    let mut sum_mah = 0.0f64;

    for &gi in g_idxs {
        let a = &captured[gi].heads[&(layer, head)];
        let a_sq: f64 = a.iter().map(|v| v * v).sum();
        sum_t_sq += a_sq;
        if a_sq <= 1e-18 {
            continue;
        }
        // Exact directional variance `a^T C a / ||a||^2` directly from `hd × hd` covariance!
        let mut a_c_a = 0.0f64;
        for (i, &ai) in a.iter().enumerate() {
            if ai == 0.0 {
                continue;
            }
            let row = &cov[i * hd..(i + 1) * hd];
            let dot: f64 = row.iter().zip(a).map(|(&c, &aj)| (c as f64) * aj).sum();
            a_c_a += ai * dot;
        }
        let dir_var = (a_c_a / a_sq).max(0.0);
        let p_a = proj.apply_vec(a);
        let p_a_sq: f64 = p_a.iter().map(|v| v * v).sum();
        let a_dot_pa: f64 = a.iter().zip(&p_a).map(|(x, y)| x * y).sum();
        sum_dir_var += dir_var;
        sum_ret += (p_a_sq / a_sq).clamp(0.0, 1.0);
        sum_snr += a_sq / (dir_var + lam);
        sum_mah += (a_dot_pa / lam).max(0.0);
    }

    let target_rms = (sum_t_sq / nt).sqrt();
    let contrast_ratio = contrast_rms.map(|cr| target_rms / (cr + 1e-3));
    HeadSnrEntry {
        layer,
        head,
        target_rms,
        contrast_rms,
        contrast_ratio,
        protected_rms,
        protected_dir_var: sum_dir_var / nt,
        nullspace_retention: sum_ret / nt,
        nullspace_snr: sum_snr / nt,
        mahalanobis_snr: sum_mah / nt,
    }
}

fn score_ffn_column(
    layer: usize,
    column: usize,
    captured: &[CapturedPromptActs],
    g_idxs: &[usize],
    st: &FfnProtectedStats,
    contrast_act_abs_mean: Option<f64>,
) -> FfnColumnSnrEntry {
    let nt = g_idxs.len().max(1) as f64;
    let mut sum_z = 0.0f64;
    let mut sum_z2 = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut max_abs = 0.0f64;
    for &gi in g_idxs {
        let v = captured[gi].ffn[&layer][column] as f64;
        sum_z += v;
        sum_z2 += v * v;
        let va = v.abs();
        sum_abs += va;
        if va > max_abs {
            max_abs = va;
        }
    }
    let target_act_mean = sum_z / nt;
    let var_z = (sum_z2 / nt - target_act_mean * target_act_mean).max(0.0);
    let target_act_std = var_z.sqrt();
    let target_act_abs_mean = sum_abs / nt;
    let protected_rms = st.rms[column] as f64;
    let protected_max = st.max_abs[column] as f64;
    let protected_active_frac = st.active_frac[column] as f64;
    let sniper_snr =
        (target_act_abs_mean * target_act_abs_mean) / (protected_rms * protected_rms + 1e-4);
    let contrast_ratio = contrast_act_abs_mean.map(|ca| target_act_abs_mean / (ca + 1e-3));
    let contrast_sniper_snr = contrast_act_abs_mean.map(|ca| {
        (target_act_abs_mean * target_act_abs_mean) / (protected_rms * protected_rms + ca * ca + 1e-4)
    });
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
        target_act_std,
        target_act_abs_mean,
        target_act_max: max_abs,
        contrast_act_abs_mean,
        contrast_ratio,
        protected_rms,
        protected_max,
        protected_active_frac,
        sniper_snr,
        contrast_sniper_snr,
        classification,
    }
}
