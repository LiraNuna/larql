//! Rank-1 RMSNorm-Jacobian `lm_head` factored ablation engine for [`super::scan_ffn_slots`].
//!
//! Instead of running `|eval_slots| × T` full `lm_head` projections (`64 × 512 = 32,768`),
//! factors the single-column ablation shift through the `post_ffn_norm` and `final_norm`
//! Jacobians:
//!   `Δz(t, c) = c_w(t, c) · Z_w[c] + c_d(t, c) · Z_d[t] + c_h(t, c) · Z_0[t]`
//! reducing matmuls to `|eval_slots| + 2·T` (or `|eval_slots| + T` without `post_ffn_norm`),
//! with automatic exact nonlinear `lm_head` verification on any token where the linearized check
//! predicts a top-1 flip, `KL > 1e-4`, near-margin perturbation, or `>3%` RMS perturbation.

use std::collections::{BTreeMap, BTreeSet};

use larql_models::config::NormType;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::{LayerPlan, NormOp};
use rayon::prelude::*;

use super::diff_seq_kl_math::DEFAULT_BF16_ULP_THRESHOLD;
use super::layer_chaos::kl_and_top1_match;
use super::V3Runtime;
use crate::error::LqlError;

const ZERO_ACT_EPS: f32 = 1e-8;
const ABLATION_LM_CHUNK: usize = 32;
const JACOBIAN_TOKEN_CHUNK: usize = 64;
const LINEAR_EXACT_KL_THRESHOLD: f64 = 1e-4;
const LINEAR_SKIP_DZ_BOUND: f64 = 1e-7;
const LINEAR_REL_Y_EXACT_THRESHOLD: f64 = 0.03;

pub(super) struct SampledAblationToken {
    pub down_in: Vec<f32>,
    pub down_out: Vec<f32>,
    pub post_attn: Vec<f32>,
    pub final_pre_norm: Vec<f32>,
}

pub(super) struct LoadedNorm<'a> {
    pub op: &'a NormOp,
    pub weight: Vec<f32>,
}

impl<'a> LoadedNorm<'a> {
    pub(super) fn apply(&self, x: &[f32]) -> Vec<f32> {
        let n = x.len();
        let offset = self.op.weight_offset as f64;
        let eps = self.op.eps;
        match self.op.kind {
            NormType::RmsNorm => {
                let mut mean_sq = 0.0f64;
                for &v in x {
                    mean_sq += (v as f64) * (v as f64);
                }
                let inv_rms = 1.0 / (mean_sq / n.max(1) as f64 + eps).sqrt();
                (0..n)
                    .map(|i| ((x[i] as f64) * inv_rms * (self.weight[i] as f64 + offset)) as f32)
                    .collect()
            }
            NormType::LayerNorm => {
                let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n.max(1) as f64;
                let var = x
                    .iter()
                    .map(|&v| {
                        let d = v as f64 - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / n.max(1) as f64;
                let inv_std = 1.0 / (var + eps).sqrt();
                (0..n)
                    .map(|i| {
                        (((x[i] as f64) - mean) * inv_std * (self.weight[i] as f64 + offset)) as f32
                    })
                    .collect()
            }
        }
    }

    fn effective_gamma(&self) -> Vec<f32> {
        let off = self.op.weight_offset;
        self.weight.iter().map(|&w| w + off).collect()
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct SlotAblationStats {
    pub mean_kl: f64,
    pub max_kl: f64,
    pub top1_agree: f32,
    pub top1_flips: usize,
    pub max_abs_dz: f64,
    pub rms_dz: f64,
    pub bf16_ulp_count: usize,
}

pub(super) struct AblationOutcome {
    pub stats: BTreeMap<usize, SlotAblationStats>,
    pub mode: &'static str,
    pub exact_fallbacks: usize,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_slot_ablation(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    source: &OperandSource<'_>,
    lp: &LayerPlan,
    layer: usize,
    last_layer: usize,
    hidden: usize,
    d_ff: usize,
    w2: &[f32],
    bmask: &[bool],
    eval_slots: &BTreeSet<usize>,
    abl_tokens: &[&SampledAblationToken],
) -> Result<AblationOutcome, LqlError> {
    let plan = runtime.plan();
    let post_ffn_norm: Option<LoadedNorm<'_>> = lp
        .post_ffn_norm
        .as_ref()
        .map(|op| {
            let weight = source
                .load(&op.weight)
                .map_err(|e| LqlError::exec("scan_ffn_slots post_ffn_norm failed", e))?;
            Ok::<_, LqlError>(LoadedNorm { op, weight })
        })
        .transpose()?;
    let final_norm: Option<LoadedNorm<'_>> = plan
        .final_norm
        .as_ref()
        .map(|op| {
            let weight = source
                .load(&op.weight)
                .map_err(|e| LqlError::exec("scan_ffn_slots final_norm failed", e))?;
            Ok::<_, LqlError>(LoadedNorm { op, weight })
        })
        .transpose()?;

    let res_scale = lp.residual_scale.unwrap_or(1.0);
    let layer_scale = lp
        .layer_scale
        .as_ref()
        .and_then(|s| source.load(s).ok())
        .and_then(|v| v.first().copied())
        .unwrap_or(1.0);

    let can_use_jacobian = post_ffn_norm
        .as_ref()
        .is_none_or(|n| matches!(n.op.kind, NormType::RmsNorm))
        && final_norm
            .as_ref()
            .is_none_or(|n| matches!(n.op.kind, NormType::RmsNorm));

    if can_use_jacobian {
        run_jacobian_ablation(
            runtime,
            ops,
            layer,
            last_layer,
            hidden,
            d_ff,
            w2,
            bmask,
            eval_slots,
            abl_tokens,
            post_ffn_norm.as_ref(),
            final_norm.as_ref(),
            res_scale,
            layer_scale,
        )
    } else {
        run_exact_nonlinear_ablation(
            runtime,
            ops,
            layer,
            last_layer,
            hidden,
            d_ff,
            w2,
            bmask,
            eval_slots,
            abl_tokens,
            post_ffn_norm.as_ref(),
            res_scale,
            layer_scale,
        )
    }
}

fn batch_project_head(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    vecs: &[Vec<f32>],
) -> Result<Vec<Vec<f32>>, LqlError> {
    let mut out = Vec::with_capacity(vecs.len());
    for cs in (0..vecs.len()).step_by(ABLATION_LM_CHUNK) {
        let ce = (cs + ABLATION_LM_CHUNK).min(vecs.len());
        let refs: Vec<&[f32]> = vecs[cs..ce].iter().map(Vec::as_slice).collect();
        let chunk = ops
            .head_over_normed_many(runtime.backend(), &refs)
            .map_err(|e| LqlError::exec("scan_ffn_slots lm_head projection failed", e))?
            .ok_or_else(|| LqlError::Execution("no output head".into()))?;
        out.extend(chunk);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_jacobian_ablation(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    layer: usize,
    last_layer: usize,
    hidden: usize,
    d_ff: usize,
    w2: &[f32],
    bmask: &[bool],
    eval_slots: &BTreeSet<usize>,
    abl_tokens: &[&SampledAblationToken],
    post_ffn_norm: Option<&LoadedNorm<'_>>,
    final_norm: Option<&LoadedNorm<'_>>,
    res_scale: f32,
    layer_scale: f32,
) -> Result<AblationOutcome, LqlError> {
    let slot_list: Vec<usize> = eval_slots.iter().copied().collect();
    let n_slots = slot_list.len();
    let t_abl = abl_tokens.len();
    let s_total = (res_scale as f64) * (layer_scale as f64);
    let inv_h = 1.0 / (hidden.max(1) as f64);

    let gamma_p: Vec<f32> = match post_ffn_norm {
        Some(n) => n.effective_gamma(),
        None => vec![1.0f32; hidden],
    };
    let gamma_f: Vec<f32> = match final_norm {
        Some(n) => n.effective_gamma(),
        None => vec![1.0f32; hidden],
    };

    // 1. Precompute per-slot `col_w2`, `gp_w`, and `Z_w[c] = W_lm @ (gamma_f ⊙ gamma_p ⊙ col_w2)` ONCE.
    let col_w2s: Vec<Vec<f32>> = slot_list
        .par_iter()
        .map(|&c| {
            (0..hidden)
                .map(|r| if bmask[r] { w2[r * d_ff + c] } else { 0.0 })
                .collect()
        })
        .collect();
    let col_w2_norms: Vec<f64> = col_w2s
        .iter()
        .map(|w| {
            w.iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    let gp_w_vecs: Vec<Vec<f32>> = col_w2s
        .par_iter()
        .map(|w| (0..hidden).map(|r| gamma_p[r] * w[r]).collect())
        .collect();
    let slot_proj_in: Vec<Vec<f32>> = gp_w_vecs
        .par_iter()
        .map(|gpw| (0..hidden).map(|r| gamma_f[r] * gpw[r]).collect())
        .collect();
    let z_w = batch_project_head(runtime, ops, &slot_proj_in)?;
    let z_w_max_abs: Vec<f64> = z_w
        .par_iter()
        .map(|row| row.iter().fold(0.0f64, |m, &v| m.max((v as f64).abs())))
        .collect();

    // Per-slot running accumulators across token chunks.
    let mut kl_sums = vec![0.0f64; n_slots];
    let mut kl_maxs = vec![0.0f64; n_slots];
    let mut flip_counts = vec![0usize; n_slots];
    let mut max_abs_dzs = vec![0.0f64; n_slots];
    let mut sum_sq_dzs = vec![0.0f64; n_slots];
    let mut ulp_counts = vec![0usize; n_slots];
    let mut exact_fallbacks = 0usize;
    let ulp_thr = DEFAULT_BF16_ULP_THRESHOLD as f64;

    let eps_p = post_ffn_norm.map_or(0.0, |n| n.op.eps);
    let eps_f = final_norm.map_or(0.0, |n| n.op.eps);
    let has_post = post_ffn_norm.is_some();
    let has_final = final_norm.is_some();

    // 2. Stream `abl_tokens` in bounded chunks so peak RAM stays small even for T >= 5,000!
    for chunk_start in (0..t_abl).step_by(JACOBIAN_TOKEN_CHUNK) {
        let chunk_end = (chunk_start + JACOBIAN_TOKEN_CHUNK).min(t_abl);
        let chunk_toks = &abl_tokens[chunk_start..chunk_end];
        let c_len = chunk_toks.len();

        let base_normed: Vec<Vec<f32>> = chunk_toks
            .par_iter()
            .map(|tok| ops.apply_final_norm(runtime.backend(), &tok.final_pre_norm))
            .collect();
        let z0_chunk = batch_project_head(runtime, ops, &base_normed)?;

        let z_d_chunk: Vec<Vec<f32>> = if has_post {
            let vd_in: Vec<Vec<f32>> = chunk_toks
                .par_iter()
                .map(|tok| {
                    (0..hidden)
                        .map(|r| gamma_f[r] * gamma_p[r] * tok.down_out[r])
                        .collect()
                })
                .collect();
            batch_project_head(runtime, ops, &vd_in)?
        } else {
            Vec::new()
        };

        // Precompute per-token RMS stats, softmax `p`, top1, margin, and max-|z| ONCE per token.
        struct TokPre {
            r_p: f64,
            y0_norm: f64,
            r_f: f64,
            dot_h0_gp_y0: f64,
            z0_max_abs: f64,
            z_d_max_abs: f64,
            top1_id: usize,
            margin: f64,
            probs: Vec<f32>,
        }
        let tok_pre: Vec<TokPre> = (0..c_len)
            .into_par_iter()
            .map(|ti| {
                let tok = chunk_toks[ti];
                let y0_sq: f64 = tok.down_out.iter().map(|&v| (v as f64) * (v as f64)).sum();
                let y0_norm = y0_sq.sqrt();
                let r_p = if has_post {
                    1.0 / (y0_sq * inv_h + eps_p).sqrt()
                } else {
                    1.0
                };
                let h0_sq: f64 = tok
                    .final_pre_norm
                    .iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum();
                let r_f = if has_final {
                    1.0 / (h0_sq * inv_h + eps_f).sqrt()
                } else {
                    1.0
                };
                let dot_h0_gp_y0 = if has_post {
                    (0..hidden)
                        .map(|r| {
                            (tok.final_pre_norm[r] as f64)
                                * (gamma_p[r] as f64)
                                * (tok.down_out[r] as f64)
                        })
                        .sum()
                } else {
                    0.0
                };
                let z0 = &z0_chunk[ti];
                let mut z0_max_abs = 0.0f64;
                let mut best1 = f32::NEG_INFINITY;
                let mut best2 = f32::NEG_INFINITY;
                let mut top1_id = 0usize;
                for (v, &val) in z0.iter().enumerate() {
                    let av = (val as f64).abs();
                    if av > z0_max_abs {
                        z0_max_abs = av;
                    }
                    if val > best1 {
                        best2 = best1;
                        best1 = val;
                        top1_id = v;
                    } else if val > best2 {
                        best2 = val;
                    }
                }
                let max_l = best1 as f64;
                let mut sum_exp = 0.0f64;
                let mut probs = vec![0.0f32; z0.len()];
                for (v, &val) in z0.iter().enumerate() {
                    let e = ((val as f64) - max_l).exp();
                    probs[v] = e as f32;
                    sum_exp += e;
                }
                let inv_s = 1.0 / sum_exp.max(1e-30);
                for p in &mut probs {
                    *p = ((*p as f64) * inv_s) as f32;
                }
                let z_d_max_abs = if has_post {
                    z_d_chunk[ti]
                        .iter()
                        .fold(0.0f64, |m, &v| m.max((v as f64).abs()))
                } else {
                    0.0
                };
                TokPre {
                    r_p,
                    y0_norm,
                    r_f,
                    dot_h0_gp_y0,
                    z0_max_abs,
                    z_d_max_abs,
                    top1_id,
                    margin: (best1 - best2) as f64,
                    probs,
                }
            })
            .collect();

        // Precompute baseline post_ffn_deltas for `layer < last_layer` exact fallback only if needed.
        let base_ffn_deltas: Vec<Vec<f32>> = if layer < last_layer {
            chunk_toks
                .par_iter()
                .map(|tok| {
                    let mut d = match post_ffn_norm {
                        Some(n) => n.apply(&tok.down_out),
                        None => tok.down_out.clone(),
                    };
                    if res_scale != 1.0 {
                        for v in &mut d {
                            *v *= res_scale;
                        }
                    }
                    d
                })
                .collect()
        } else {
            Vec::new()
        };

        // 3. Evaluate all `n_slots` over this chunk in parallel, collecting rare exact fallbacks.
        type SlotChunkAccum = (f64, f64, f64, f64, usize, Vec<usize>);
        let slot_chunk_res: Vec<SlotChunkAccum> = (0..n_slots)
            .into_par_iter()
            .map(|si| {
                let c = slot_list[si];
                let w = &col_w2s[si];
                let gpw = &gp_w_vecs[si];
                let zw = &z_w[si];
                let zw_max = z_w_max_abs[si];
                let w_norm = col_w2_norms[si];
                let mut sum_kl = 0.0f64;
                let mut max_kl = 0.0f64;
                let mut max_dz = 0.0f64;
                let mut sum_sq_dz = 0.0f64;
                let mut ulp_cnt = 0usize;
                let mut need_exact = Vec::new();

                for (ti, tok) in chunk_toks.iter().enumerate() {
                    let a = tok.down_in[c] as f64;
                    if a.abs() < ZERO_ACT_EPS as f64 {
                        continue;
                    }
                    let tp = &tok_pre[ti];
                    let rel_y = (a.abs() * w_norm) / tp.y0_norm.max(1e-6);

                    let (k1, k2, dot_h0_dh) = if has_post {
                        let dot_y0_w: f64 = (0..hidden)
                            .map(|r| (tok.down_out[r] as f64) * (w[r] as f64))
                            .sum();
                        let alpha_p = tp.r_p * tp.r_p * inv_h * dot_y0_w;
                        let k1 = -a * s_total * tp.r_p;
                        let k2 = a * s_total * tp.r_p * alpha_p;
                        let dot_h0_gpw: f64 = (0..hidden)
                            .map(|r| (tok.final_pre_norm[r] as f64) * (gpw[r] as f64))
                            .sum();
                        (k1, k2, k1 * dot_h0_gpw + k2 * tp.dot_h0_gp_y0)
                    } else {
                        let k1 = -a * s_total;
                        let dot_h0_w: f64 = (0..hidden)
                            .map(|r| (tok.final_pre_norm[r] as f64) * (w[r] as f64))
                            .sum();
                        (k1, 0.0, k1 * dot_h0_w)
                    };

                    let c_w = tp.r_f * k1;
                    let c_d = tp.r_f * k2;
                    let c_h = if has_final {
                        -(tp.r_f * tp.r_f * inv_h) * dot_h0_dh
                    } else {
                        0.0
                    };
                    let dz_bound =
                        c_w.abs() * zw_max + c_d.abs() * tp.z_d_max_abs + c_h.abs() * tp.z0_max_abs;
                    if dz_bound < LINEAR_SKIP_DZ_BOUND && rel_y < LINEAR_REL_Y_EXACT_THRESHOLD {
                        if dz_bound > max_dz {
                            max_dz = dz_bound;
                        }
                        sum_sq_dz += dz_bound * dz_bound;
                        continue;
                    }
                    if rel_y >= LINEAR_REL_Y_EXACT_THRESHOLD {
                        need_exact.push(ti);
                        continue;
                    }

                    let z0 = &z0_chunk[ti];
                    let zd_opt = has_post.then(|| z_d_chunk[ti].as_slice());
                    let (lin_kl, lin_flipped, max_abs_dz) = eval_linearized_kl_and_flip(
                        z0, &tp.probs, tp.top1_id, zw, zd_opt, c_w, c_d, c_h,
                    );
                    if lin_flipped
                        || lin_kl > LINEAR_EXACT_KL_THRESHOLD
                        || 2.0 * max_abs_dz >= tp.margin
                    {
                        need_exact.push(ti);
                    } else {
                        sum_kl += lin_kl;
                        if lin_kl > max_kl {
                            max_kl = lin_kl;
                        }
                        if max_abs_dz > max_dz {
                            max_dz = max_abs_dz;
                        }
                        sum_sq_dz += max_abs_dz * max_abs_dz;
                        if max_abs_dz > ulp_thr {
                            ulp_cnt += 1;
                        }
                    }
                }
                (sum_kl, max_kl, max_dz, sum_sq_dz, ulp_cnt, need_exact)
            })
            .collect();

        // 4. Batch exact nonlinear `lm_head` ONLY for the rare flagged `(si, ti)` pairs!
        let mut exact_pairs: Vec<(usize, usize)> = Vec::new();
        for (si, (skl, mkl, mdz, sqdz, uc, need_ex)) in slot_chunk_res.into_iter().enumerate() {
            kl_sums[si] += skl;
            if mkl > kl_maxs[si] {
                kl_maxs[si] = mkl;
            }
            if mdz > max_abs_dzs[si] {
                max_abs_dzs[si] = mdz;
            }
            sum_sq_dzs[si] += sqdz;
            ulp_counts[si] += uc;
            for ti in need_ex {
                exact_pairs.push((si, ti));
            }
        }
        if !exact_pairs.is_empty() {
            exact_fallbacks += exact_pairs.len();
            let pert_normed: Vec<Vec<f32>> = exact_pairs
                .par_iter()
                .map(|&(si, ti)| {
                    let c = slot_list[si];
                    let tok = chunk_toks[ti];
                    let a = tok.down_in[c];
                    let col_w2 = &col_w2s[si];
                    let y_pert: Vec<f32> = (0..hidden)
                        .map(|r| tok.down_out[r] - a * col_w2[r])
                        .collect();
                    let mut delta = match post_ffn_norm {
                        Some(n) => n.apply(&y_pert),
                        None => y_pert,
                    };
                    if res_scale != 1.0 {
                        for v in &mut delta {
                            *v *= res_scale;
                        }
                    }
                    let h_pert: Vec<f32> = if layer == last_layer {
                        (0..hidden)
                            .map(|r| (tok.post_attn[r] + delta[r]) * layer_scale)
                            .collect()
                    } else {
                        let bd = &base_ffn_deltas[ti];
                        (0..hidden)
                            .map(|r| tok.final_pre_norm[r] + (delta[r] - bd[r]) * layer_scale)
                            .collect()
                    };
                    ops.apply_final_norm(runtime.backend(), &h_pert)
                })
                .collect();
            let pert_logits = batch_project_head(runtime, ops, &pert_normed)?;
            let exact_res: Vec<(f64, bool, f64)> = (0..exact_pairs.len())
                .into_par_iter()
                .map(|i| {
                    let (_, ti) = exact_pairs[i];
                    let (kl, eq) = kl_and_top1_match(&z0_chunk[ti], &pert_logits[i]);
                    let mad = max_abs_logit_diff_f64(&z0_chunk[ti], &pert_logits[i]);
                    (kl, eq, mad)
                })
                .collect();
            for ((si, _), (kl, eq, mad)) in exact_pairs.into_iter().zip(exact_res) {
                kl_sums[si] += kl;
                if kl > kl_maxs[si] {
                    kl_maxs[si] = kl;
                }
                if !eq {
                    flip_counts[si] += 1;
                }
                if mad > max_abs_dzs[si] {
                    max_abs_dzs[si] = mad;
                }
                sum_sq_dzs[si] += mad * mad;
                if mad > ulp_thr {
                    ulp_counts[si] += 1;
                }
            }
        }
    }

    let mut stats = BTreeMap::new();
    for (si, &c) in slot_list.iter().enumerate() {
        let mean_kl = kl_sums[si] / t_abl.max(1) as f64;
        let agree = (t_abl - flip_counts[si]) as f32 / t_abl.max(1) as f32;
        let rms_dz = (sum_sq_dzs[si] / t_abl.max(1) as f64).sqrt();
        stats.insert(
            c,
            SlotAblationStats {
                mean_kl,
                max_kl: kl_maxs[si],
                top1_agree: agree,
                top1_flips: flip_counts[si],
                max_abs_dz: max_abs_dzs[si],
                rms_dz,
                bf16_ulp_count: ulp_counts[si],
            },
        );
    }
    let mode = if layer == last_layer {
        "exact_last_layer_jacobian"
    } else {
        "direct_residual_jacobian"
    };
    Ok(AblationOutcome {
        stats,
        mode,
        exact_fallbacks,
    })
}

/// Exact single-pass `KL(p || softmax(z0 + dz))` and argmax flip check for a 3-basis logit shift.
#[allow(clippy::too_many_arguments)]
fn eval_linearized_kl_and_flip(
    z0: &[f32],
    probs: &[f32],
    base_top1: usize,
    zw: &[f32],
    zd_opt: Option<&[f32]>,
    c_w: f64,
    c_d: f64,
    c_h: f64,
) -> (f64, bool, f64) {
    let cw = c_w as f32;
    let cd = c_d as f32;
    let ch = c_h as f32;
    let n = z0.len();

    let mut max_dz = f64::NEG_INFINITY;
    let mut max_abs_dz = 0.0f64;
    let mut sum_p_dz = 0.0f64;
    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = 0usize;

    if let Some(zd) = zd_opt {
        for v in 0..n {
            let dz = cw * zw[v] + cd * zd[v] + ch * z0[v];
            let cand = z0[v] + dz;
            if cand > best_val {
                best_val = cand;
                best_idx = v;
            }
            let dz64 = dz as f64;
            if dz64 > max_dz {
                max_dz = dz64;
            }
            let adz = dz64.abs();
            if adz > max_abs_dz {
                max_abs_dz = adz;
            }
            sum_p_dz += (probs[v] as f64) * dz64;
        }
        let mut sum_p_exp = 0.0f64;
        for v in 0..n {
            let p = probs[v] as f64;
            if p > 0.0 {
                let dz = (cw * zw[v] + cd * zd[v] + ch * z0[v]) as f64;
                sum_p_exp += p * (dz - max_dz).exp();
            }
        }
        let kl = (max_dz + sum_p_exp.max(1e-30).ln() - sum_p_dz).max(0.0);
        (kl, best_idx != base_top1, max_abs_dz)
    } else {
        for v in 0..n {
            let dz = cw * zw[v] + ch * z0[v];
            let cand = z0[v] + dz;
            if cand > best_val {
                best_val = cand;
                best_idx = v;
            }
            let dz64 = dz as f64;
            if dz64 > max_dz {
                max_dz = dz64;
            }
            let adz = dz64.abs();
            if adz > max_abs_dz {
                max_abs_dz = adz;
            }
            sum_p_dz += (probs[v] as f64) * dz64;
        }
        let mut sum_p_exp = 0.0f64;
        for v in 0..n {
            let p = probs[v] as f64;
            if p > 0.0 {
                let dz = (cw * zw[v] + ch * z0[v]) as f64;
                sum_p_exp += p * (dz - max_dz).exp();
            }
        }
        let kl = (max_dz + sum_p_exp.max(1e-30).ln() - sum_p_dz).max(0.0);
        (kl, best_idx != base_top1, max_abs_dz)
    }
}

fn max_abs_logit_diff_f64(z0: &[f32], z1: &[f32]) -> f64 {
    z0.iter()
        .zip(z1)
        .map(|(&a, &b)| ((b as f64) - (a as f64)).abs())
        .fold(0.0f64, f64::max)
}

#[allow(clippy::too_many_arguments)]
fn run_exact_nonlinear_ablation(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    layer: usize,
    last_layer: usize,
    hidden: usize,
    d_ff: usize,
    w2: &[f32],
    bmask: &[bool],
    eval_slots: &BTreeSet<usize>,
    abl_tokens: &[&SampledAblationToken],
    post_ffn_norm: Option<&LoadedNorm<'_>>,
    res_scale: f32,
    layer_scale: f32,
) -> Result<AblationOutcome, LqlError> {
    let base_normed: Vec<Vec<f32>> = abl_tokens
        .par_iter()
        .map(|tok| ops.apply_final_norm(runtime.backend(), &tok.final_pre_norm))
        .collect();
    let base_logits = batch_project_head(runtime, ops, &base_normed)?;

    let base_ffn_deltas: Vec<Vec<f32>> = if layer < last_layer {
        abl_tokens
            .par_iter()
            .map(|tok| {
                let mut d = match post_ffn_norm {
                    Some(n) => n.apply(&tok.down_out),
                    None => tok.down_out.clone(),
                };
                if res_scale != 1.0 {
                    for v in &mut d {
                        *v *= res_scale;
                    }
                }
                d
            })
            .collect()
    } else {
        Vec::new()
    };

    let t_abl = abl_tokens.len();
    let ulp_thr = DEFAULT_BF16_ULP_THRESHOLD as f64;
    let mut stats: BTreeMap<usize, SlotAblationStats> = BTreeMap::new();
    let mut exact_fallbacks = 0usize;
    for &c in eval_slots {
        let col_w2: Vec<f32> = (0..hidden)
            .map(|r| if bmask[r] { w2[r * d_ff + c] } else { 0.0 })
            .collect();
        let active_pos: Vec<usize> = (0..t_abl)
            .filter(|&t| abl_tokens[t].down_in[c].abs() >= ZERO_ACT_EPS)
            .collect();
        if active_pos.is_empty() {
            stats.insert(
                c,
                SlotAblationStats {
                    mean_kl: 0.0,
                    max_kl: 0.0,
                    top1_agree: 1.0,
                    top1_flips: 0,
                    max_abs_dz: 0.0,
                    rms_dz: 0.0,
                    bf16_ulp_count: 0,
                },
            );
            continue;
        }
        exact_fallbacks += active_pos.len();
        let pert_normed: Vec<Vec<f32>> = active_pos
            .par_iter()
            .map(|&t| {
                let tok = abl_tokens[t];
                let a = tok.down_in[c];
                let y_pert: Vec<f32> = (0..hidden)
                    .map(|r| tok.down_out[r] - a * col_w2[r])
                    .collect();
                let mut delta = match post_ffn_norm {
                    Some(n) => n.apply(&y_pert),
                    None => y_pert,
                };
                if res_scale != 1.0 {
                    for v in &mut delta {
                        *v *= res_scale;
                    }
                }
                let h_pert: Vec<f32> = if layer == last_layer {
                    (0..hidden)
                        .map(|r| (tok.post_attn[r] + delta[r]) * layer_scale)
                        .collect()
                } else {
                    let bd = &base_ffn_deltas[t];
                    (0..hidden)
                        .map(|r| tok.final_pre_norm[r] + (delta[r] - bd[r]) * layer_scale)
                        .collect()
                };
                ops.apply_final_norm(runtime.backend(), &h_pert)
            })
            .collect();
        let pert_logits = batch_project_head(runtime, ops, &pert_normed)?;
        let res: Vec<(f64, bool, f64)> = (0..active_pos.len())
            .into_par_iter()
            .map(|i| {
                let (kl, eq) = kl_and_top1_match(&base_logits[active_pos[i]], &pert_logits[i]);
                let mad = max_abs_logit_diff_f64(&base_logits[active_pos[i]], &pert_logits[i]);
                (kl, eq, mad)
            })
            .collect();
        let mut kl_sum = 0.0f64;
        let mut kl_max = 0.0f64;
        let mut flips = 0usize;
        let mut max_dz = 0.0f64;
        let mut sum_sq_dz = 0.0f64;
        let mut ulp_cnt = 0usize;
        for (kl, eq, mad) in res {
            kl_sum += kl;
            if kl > kl_max {
                kl_max = kl;
            }
            if !eq {
                flips += 1;
            }
            if mad > max_dz {
                max_dz = mad;
            }
            sum_sq_dz += mad * mad;
            if mad > ulp_thr {
                ulp_cnt += 1;
            }
        }
        let mean_kl = kl_sum / t_abl.max(1) as f64;
        let agree = (t_abl - flips) as f32 / t_abl.max(1) as f32;
        let rms_dz = (sum_sq_dz / t_abl.max(1) as f64).sqrt();
        stats.insert(
            c,
            SlotAblationStats {
                mean_kl,
                max_kl: kl_max,
                top1_agree: agree,
                top1_flips: flips,
                max_abs_dz: max_dz,
                rms_dz,
                bf16_ulp_count: ulp_cnt,
            },
        );
    }
    let mode = if layer == last_layer {
        "exact_last_layer"
    } else {
        "direct_residual_approx"
    };
    Ok(AblationOutcome {
        stats,
        mode,
        exact_fallbacks,
    })
}
