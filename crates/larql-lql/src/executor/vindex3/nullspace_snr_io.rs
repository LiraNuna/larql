//! Compact `.safetensors` persistence & streaming covariance accumulation for
//! [`super::nullspace_snr`], allowing `~10K`-token protected trace statistics (per-head `d_h×d_h`
//! covariances + per-FFN `[d_ff]` rms/max/active_frac) to be saved once (`< 9 MB`) and reloaded
//! in `< 15 ms` across unlimited target-group sniper scans.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest,
};
use rayon::prelude::*;

use super::nullspace_math::{
    compute_trace_token_weights, read_projectors_safetensors, write_projectors_safetensors,
    NullspaceTokenWeightRule, NullspaceTraceSpec,
};
use super::{encode_raw_prompt, v3_continuation, V3Runtime};
use crate::error::LqlError;

pub(super) const PROTECTED_STATS_SCHEMA: &str = "larql-protected-snr-stats/v1";

/// Sufficient protected-trace statistics for one FFN layer (`[d_ff]` each, only `96 KB` / layer!).
pub(super) struct FfnProtectedStats {
    pub rms: Vec<f32>,
    pub max_abs: Vec<f32>,
    pub active_frac: Vec<f32>,
}

/// Complete reusable protected-trace statistics bundle for `profile_nullspace_snr`.
pub(super) struct ProtectedStatsBundle {
    /// Per-head `(layer, head)` symmetric `[hd * hd]` weighted covariance `C = (1/W) Σ w_t x_t x_t^T`.
    pub head_covs: BTreeMap<(usize, usize), (usize, Vec<f32>)>,
    /// Per-FFN-layer `(rms, max_abs, active_frac)` vectors of width `d_ff`.
    pub ffn_stats: BTreeMap<usize, FfnProtectedStats>,
    pub traces_count: usize,
    pub tokens_collected: usize,
    pub loaded_from_cache: bool,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn collect_protected_stats(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    tokenizer: &larql_inference::tokenizers::Tokenizer,
    bos_token: Option<u32>,
    attn_meta: &BTreeMap<usize, (usize, usize)>,
    ffn_widths: &BTreeMap<usize, usize>,
    tap_req: &BatchTapRequest,
    nullspace_traces: &[NullspaceTraceSpec],
    token_weights: &[NullspaceTokenWeightRule],
) -> Result<ProtectedStatsBundle, LqlError> {
    let plan = runtime.plan();
    let mut head_acc: BTreeMap<(usize, usize), (usize, Vec<f64>)> = BTreeMap::new();
    for (&l, &(nh, hd)) in attn_meta {
        for h in 0..nh {
            head_acc.insert((l, h), (hd, vec![0.0f64; hd * hd]));
        }
    }
    let mut ffn_sum_w_z2: BTreeMap<usize, Vec<f64>> = ffn_widths
        .iter()
        .map(|(&l, &w)| (l, vec![0.0f64; w]))
        .collect();
    let mut ffn_max_abs: BTreeMap<usize, Vec<f64>> = ffn_widths
        .iter()
        .map(|(&l, &w)| (l, vec![0.0f64; w]))
        .collect();
    let mut ffn_active_w: BTreeMap<usize, Vec<f64>> = ffn_widths
        .iter()
        .map(|(&l, &w)| (l, vec![0.0f64; w]))
        .collect();

    let mut tok_w_cache: HashMap<u32, f64> = HashMap::new();
    let mut tokens_collected = 0usize;
    let mut sum_w = 0.0f64;

    for (ti, spec) in nullspace_traces.iter().enumerate() {
        let ids = encode_raw_prompt(tokenizer, &spec.text, bos_token)?;
        if ids.is_empty() {
            return Err(LqlError::Execution(format!(
                "profile_nullspace_snr: nullspace trace {ti} encoded to zero tokens"
            )));
        }
        let tw = compute_trace_token_weights(
            tokenizer,
            &ids,
            spec.weight,
            token_weights,
            &mut tok_w_cache,
        )?;
        sum_w += tw.iter().copied().sum::<f64>();
        tokens_collected += ids.len();

        let mut kv = v3_continuation(runtime)?.build();
        let mut tap_out = BatchTapOutput::default();
        prefill_prepared_hidden_resumed(
            plan,
            ops,
            &ids,
            runtime.backend(),
            &mut *kv,
            None,
            &mut |_| Ok(()),
            Some((tap_req, &mut tap_out)),
        )
        .map_err(|e| LqlError::exec("profile_nullspace_snr trace forward failed", e))?;

        // Stream directly into `d_h × d_h` covariances in parallel per head (O(1) RAM vs seq_len!).
        for (&l, &(nh, hd)) in attn_meta {
            let rows = tap_out
                .attn_head_out
                .remove(&l)
                .ok_or_else(|| LqlError::Execution(format!("missing attn_head_out tap at L{l}")))?;
            let deltas: Vec<(usize, Vec<f64>)> = (0..nh)
                .into_par_iter()
                .map(|h| {
                    let off = h * hd;
                    let mut cov = vec![0.0f64; hd * hd];
                    for (row, &w) in rows.iter().zip(&tw) {
                        let s = &row[off..off + hd];
                        for i in 0..hd {
                            let wi = w * (s[i] as f64);
                            if wi == 0.0 {
                                continue;
                            }
                            let dst_row = &mut cov[i * hd..(i + 1) * hd];
                            for j in 0..=i {
                                dst_row[j] += wi * (s[j] as f64);
                            }
                        }
                    }
                    (h, cov)
                })
                .collect();
            for (h, dcov) in deltas {
                let (_, acc) = head_acc.get_mut(&(l, h)).expect("head cov acc");
                for (a, b) in acc.iter_mut().zip(&dcov) {
                    *a += *b;
                }
            }
        }

        for &l in ffn_widths.keys() {
            let rows = tap_out.ffn_down_input.remove(&l).ok_or_else(|| {
                LqlError::Execution(format!("missing ffn_down_input tap at L{l}"))
            })?;
            let s2 = ffn_sum_w_z2.get_mut(&l).expect("ffn s2");
            let mx = ffn_max_abs.get_mut(&l).expect("ffn mx");
            let aw = ffn_active_w.get_mut(&l).expect("ffn aw");
            for (row, &w) in rows.iter().zip(&tw) {
                for (c, &z) in row.iter().enumerate() {
                    let za = (z as f64).abs();
                    s2[c] += w * za * za;
                    if za > mx[c] {
                        mx[c] = za;
                    }
                    if za > 0.1 {
                        aw[c] += w;
                    }
                }
            }
        }
    }

    let inv_w = 1.0 / sum_w.max(1e-12);
    let mut head_covs = BTreeMap::new();
    for ((l, h), (hd, mut acc)) in head_acc {
        // Symmetrize & normalize `(1/W) Σ w_t x_t x_t^T`.
        let mut cov_f32 = vec![0.0f32; hd * hd];
        for i in 0..hd {
            for j in 0..=i {
                let v = (acc[i * hd + j] * inv_w) as f32;
                cov_f32[i * hd + j] = v;
                cov_f32[j * hd + i] = v;
            }
        }
        acc.clear();
        head_covs.insert((l, h), (hd, cov_f32));
    }

    let mut ffn_stats = BTreeMap::new();
    for (&l, &width) in ffn_widths {
        let s2 = &ffn_sum_w_z2[&l];
        let mx = &ffn_max_abs[&l];
        let aw = &ffn_active_w[&l];
        ffn_stats.insert(
            l,
            FfnProtectedStats {
                rms: (0..width).map(|c| (s2[c] * inv_w).sqrt() as f32).collect(),
                max_abs: (0..width).map(|c| mx[c] as f32).collect(),
                active_frac: (0..width).map(|c| (aw[c] * inv_w) as f32).collect(),
            },
        );
    }

    Ok(ProtectedStatsBundle {
        head_covs,
        ffn_stats,
        traces_count: nullspace_traces.len(),
        tokens_collected,
        loaded_from_cache: false,
    })
}

pub(super) fn save_protected_stats_file(
    out_path: &Path,
    bundle: &ProtectedStatsBundle,
) -> Result<(), LqlError> {
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut meta = BTreeMap::new();
    meta.insert("schema".into(), PROTECTED_STATS_SCHEMA.into());
    meta.insert("traces_count".into(), bundle.traces_count.to_string());
    meta.insert(
        "tokens_collected".into(),
        bundle.tokens_collected.to_string(),
    );
    for (&(l, h), (hd, cov)) in &bundle.head_covs {
        tensors.push((
            format!("layers.{l}.head.{h}.cov"),
            vec![*hd, *hd],
            cov.clone(),
        ));
    }
    for (&l, st) in &bundle.ffn_stats {
        let w = st.rms.len();
        tensors.push((format!("layers.{l}.ffn.rms"), vec![w], st.rms.clone()));
        tensors.push((
            format!("layers.{l}.ffn.max_abs"),
            vec![w],
            st.max_abs.clone(),
        ));
        tensors.push((
            format!("layers.{l}.ffn.active_frac"),
            vec![w],
            st.active_frac.clone(),
        ));
    }
    write_projectors_safetensors(out_path, &tensors, meta)?;
    Ok(())
}

pub(super) fn load_protected_stats_file(
    in_path: &Path,
    attn_meta: &BTreeMap<usize, (usize, usize)>,
    ffn_widths: &BTreeMap<usize, usize>,
) -> Result<ProtectedStatsBundle, LqlError> {
    let (meta, loaded) = read_projectors_safetensors(in_path)?;
    let mut head_covs = BTreeMap::new();
    for (&l, &(nh, hd)) in attn_meta {
        for h in 0..nh {
            let key = format!("layers.{l}.head.{h}.cov");
            let (shape, vals) = loaded.get(&key).ok_or_else(|| {
                LqlError::Execution(format!(
                    "protected_stats_path `{}` missing `{key}`",
                    in_path.display()
                ))
            })?;
            if shape.as_slice() != [hd, hd] {
                return Err(LqlError::Execution(format!(
                    "protected_stats_path `{key}` expected [{hd}, {hd}], got {shape:?}"
                )));
            }
            head_covs.insert((l, h), (hd, vals.clone()));
        }
    }
    let mut ffn_stats = BTreeMap::new();
    for (&l, &width) in ffn_widths {
        let k_rms = format!("layers.{l}.ffn.rms");
        let k_max = format!("layers.{l}.ffn.max_abs");
        let k_act = format!("layers.{l}.ffn.active_frac");
        let (s1, rms) = loaded.get(&k_rms).ok_or_else(|| {
            LqlError::Execution(format!(
                "protected_stats_path `{}` missing `{k_rms}`",
                in_path.display()
            ))
        })?;
        let (s2, max_abs) = loaded.get(&k_max).ok_or_else(|| {
            LqlError::Execution(format!(
                "protected_stats_path `{}` missing `{k_max}`",
                in_path.display()
            ))
        })?;
        let (s3, active_frac) = loaded.get(&k_act).ok_or_else(|| {
            LqlError::Execution(format!(
                "protected_stats_path `{}` missing `{k_act}`",
                in_path.display()
            ))
        })?;
        if s1.as_slice() != [width] || s2.as_slice() != [width] || s3.as_slice() != [width] {
            return Err(LqlError::Execution(format!(
                "protected_stats_path L{l} FFN width mismatch (expected {width})"
            )));
        }
        ffn_stats.insert(
            l,
            FfnProtectedStats {
                rms: rms.clone(),
                max_abs: max_abs.clone(),
                active_frac: active_frac.clone(),
            },
        );
    }
    let traces_count = meta
        .get("traces_count")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let tokens_collected = meta
        .get("tokens_collected")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    Ok(ProtectedStatsBundle {
        head_covs,
        ffn_stats,
        traces_count,
        tokens_collected,
        loaded_from_cache: true,
    })
}
