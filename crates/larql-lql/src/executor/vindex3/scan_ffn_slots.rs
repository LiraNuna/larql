//! Native empirical FFN slot scanner (`scan_ffn_slots`) with exact single-column ablation KL.
//!
//! Reuses cached `resume=L` layer checkpoints on protected traces, computes exact per-slot
//! empirical `rms(|SiLU(x w1^T) ⊙ (x w3^T)| · ||w2_eff||)`, `max_impact`, `active_frac`, and
//! ballast-masked single-column ablation KL (`ablation_mean_kl`, `ablation_max_kl`,
//! `ablation_top1_agree`, `ablation_top1_flips`) in `~2–5s` on CPU (`0 MB GPU`).

use std::collections::{BTreeMap, BTreeSet};

use larql_inference::vindex3::PlaneEvent;
use larql_models::config::NormType;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_embeds, prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest,
    Plane, ResumePoint,
};
use larql_vindex::format::vindex3::opplan::{LayerFfn, NormOp};
use rayon::prelude::*;
use serde::Serialize;

use super::disk_cache::state_fingerprint;
use super::layer_chaos::kl_and_top1_match;
use super::nullspace_math::NullspaceTraceSpec;
use super::solve_head_math::build_ballast_masks;
use super::{encode_raw_prompt, prepared_operands_for_session, v3_continuation};
use crate::error::LqlError;
use crate::executor::Session;

const DEFAULT_TOP_K: usize = 32;
const DEFAULT_EVAL_ABLATION_TOP_N: usize = 64;
const DEFAULT_MAX_ABLATION_TOKENS: usize = 256;
const ABLATION_LM_CHUNK: usize = 32;
const ACTIVE_ACT_EPS: f32 = 1e-3;
const ZERO_ACT_EPS: f32 = 1e-8;

/// Options controlling [`Session::scan_ffn_slots`].
#[derive(Debug, Clone)]
pub struct ScanFfnSlotsOptions {
    /// Target FFN layer (defaults to final layer `num_layers - 1`).
    pub layer: Option<usize>,
    /// Protected traces used to measure empirical activation & single-column ablation KL.
    pub traces: Vec<NullspaceTraceSpec>,
    /// Number of quietest slots to return in `top_slots`.
    pub top_k: usize,
    /// Number of lowest-`rms_impact` slots to score with exact single-column ablation KL.
    pub eval_ablation_top_n: usize,
    /// Explicit slot indices to always score & return in `requested_slots`.
    pub include_slots: Vec<usize>,
    /// Apply ballast masking (`|post_ffn_norm| >= 1e-3` & `|final_norm| >= 1e-3`) to `w2`.
    pub zero_ballast: bool,
    /// Cap on tokens evaluated during exact single-column ablation KL (`0` = all tokens).
    pub max_ablation_tokens: usize,
}

impl Default for ScanFfnSlotsOptions {
    fn default() -> Self {
        Self {
            layer: None,
            traces: Vec::new(),
            top_k: DEFAULT_TOP_K,
            eval_ablation_top_n: DEFAULT_EVAL_ABLATION_TOP_N,
            include_slots: Vec::new(),
            zero_ballast: true,
            max_ablation_tokens: DEFAULT_MAX_ABLATION_TOKENS,
        }
    }
}

/// Empirical activity & single-column ablation KL record for one FFN neuron slot.
#[derive(Debug, Clone, Serialize)]
pub struct FfnSlotScanEntry {
    pub layer: usize,
    pub slot: usize,
    pub rms_act: f64,
    pub max_abs_act: f64,
    pub active_frac: f64,
    pub w2_eff_norm: f64,
    pub w2_raw_norm: f64,
    /// `rms(|a_c|) * ||w2_eff[:, c]||_2` across 100% of scanned protected tokens.
    pub rms_impact: f64,
    /// `max(|a_c|) * ||w2_eff[:, c]||_2` across 100% of scanned protected tokens.
    pub max_impact: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ablation_mean_kl: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ablation_max_kl: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ablation_top1_agree: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ablation_top1_flips: Option<usize>,
}

/// Structured output of [`Session::scan_ffn_slots`].
#[derive(Debug, Clone, Serialize)]
pub struct ScanFfnSlotsReport {
    pub layer: usize,
    pub total_slots: usize,
    pub traces_scanned: usize,
    pub tokens_scanned: usize,
    pub ablation_tokens_evaluated: usize,
    pub slots_ablation_evaluated: usize,
    pub ablation_mode: &'static str,
    pub zero_ballast: bool,
    pub ballast_dims_zeroed: usize,
    pub resumed_traces: usize,
    pub top_slots: Vec<FfnSlotScanEntry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requested_slots: Vec<FfnSlotScanEntry>,
    pub elapsed_ms: f64,
}

struct LoadedNorm<'a> {
    op: &'a NormOp,
    weight: Vec<f32>,
}

impl<'a> LoadedNorm<'a> {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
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
                        (((x[i] as f64 - mean) * inv_std) * (self.weight[i] as f64 + offset)) as f32
                    })
                    .collect()
            }
        }
    }
}

struct SampledAblationToken {
    down_in: Vec<f32>,
    down_out: Vec<f32>,
    post_attn: Vec<f32>,
    final_pre_norm: Vec<f32>,
}

impl Session {
    /// Scan all FFN neuron slots at `layer` over protected traces, ranking by empirical
    /// `rms(|act| · ||w2_eff||)` and verifying the top candidates with exact ballast-masked
    /// single-column ablation KL (`0 MB GPU`).
    pub fn scan_ffn_slots(
        &self,
        opts: &ScanFfnSlotsOptions,
    ) -> Result<ScanFfnSlotsReport, LqlError> {
        if opts.traces.is_empty() {
            return Err(LqlError::Execution(
                "scan_ffn_slots requires at least one protected trace".into(),
            ));
        }
        let start = std::time::Instant::now();
        let (runtime, tokenizer, overlay, bos_token, prepared_cache) =
            self.v3_text_program("SCAN FFN SLOTS")?;
        let plan = runtime.plan();
        if !plan.residual_topology.is_single_stream() {
            return Err(LqlError::Execution(
                "scan_ffn_slots requires a single-stream residual topology".into(),
            ));
        }
        let num_layers = plan.layers.len();
        if num_layers == 0 {
            return Err(LqlError::Execution(
                "scan_ffn_slots: model has zero layers".into(),
            ));
        }
        let layer = opts.layer.unwrap_or(num_layers - 1);
        if layer >= num_layers {
            return Err(LqlError::Execution(format!(
                "scan_ffn_slots: layer {layer} out of range (model has {num_layers} layers)"
            )));
        }
        let lp = &plan.layers[layer];
        let dense = lp.ffn.as_ref().and_then(LayerFfn::dense).ok_or_else(|| {
            LqlError::Execution(format!("scan_ffn_slots: layer {layer} has no dense FFN"))
        })?;
        let hidden = dense.down.shape[0];
        let d_ff = dense.down.shape[1];
        for &s in &opts.include_slots {
            if s >= d_ff {
                return Err(LqlError::Execution(format!(
                    "scan_ffn_slots: include_slot {s} out of range for L{layer} width {d_ff}"
                )));
            }
        }

        let (ops, overrides, cache_key) =
            prepared_operands_for_session(runtime, overlay, prepared_cache)?;
        let soft_prompt = prepared_cache.soft_prompt();
        let state_fp = state_fingerprint(cache_key.as_ref(), soft_prompt.as_deref());
        let source = match &overrides {
            Some(ov) => OperandSource::overlaid(runtime.store(), ov),
            None => runtime.operands(),
        };

        // Load `w2` (`[hidden, d_ff]`) and compute ballast-masked effective column norms.
        let w2 = source
            .load(&dense.down)
            .map_err(|e| LqlError::exec("scan_ffn_slots load w2 failed", e))?;
        let layer_set: BTreeSet<usize> = [layer].into_iter().collect();
        let (masks, ballast_dims_zeroed) =
            build_ballast_masks(plan, &source, &layer_set, hidden, opts.zero_ballast, true);
        let bmask = &masks[&layer];

        let (w2_eff_norms, w2_raw_norms): (Vec<f64>, Vec<f64>) = (0..d_ff)
            .into_par_iter()
            .map(|c| {
                let mut eff_sq = 0.0f64;
                let mut raw_sq = 0.0f64;
                for r in 0..hidden {
                    let v = w2[r * d_ff + c] as f64;
                    let v2 = v * v;
                    raw_sq += v2;
                    if bmask[r] {
                        eff_sq += v2;
                    }
                }
                (eff_sq.sqrt(), raw_sq.sqrt())
            })
            .unzip();

        // Stream empirical stats across all trace tokens while retaining sampled tokens for exact
        // single-column ablation KL.
        let mut sum_sq = vec![0.0f64; d_ff];
        let mut max_abs = vec![0.0f32; d_ff];
        let mut active_cnt = vec![0usize; d_ff];
        let mut total_tokens = 0usize;
        let mut resumed_traces = 0usize;
        let mut all_abl_tokens: Vec<SampledAblationToken> = Vec::new();
        let last_layer = num_layers - 1;

        for tr in &opts.traces {
            let prompt_ids = encode_raw_prompt(tokenizer, &tr.text, bos_token)?;
            if prompt_ids.is_empty() {
                continue;
            }
            let seq_len = prompt_ids.len();
            let s_pos = 0usize;
            let e_pos = seq_len;

            let cached_ckpt = if soft_prompt.is_none() {
                state_fp.as_deref().and_then(|fp| {
                    prepared_cache.get_state_layer_at_most(fp, &prompt_ids, layer)
                })
            } else {
                None
            };
            if cached_ckpt.is_some() {
                resumed_traces += 1;
            }
            let want_cap = (layer > 0
                && soft_prompt.is_none()
                && state_fp.is_some()
                && cached_ckpt.as_ref().is_none_or(|(cl, _)| *cl < layer))
            .then_some(layer);

            let mut tap_req = BatchTapRequest::default();
            tap_req.ffn_down_input.insert(layer);
            tap_req.ffn_down_output.insert(layer);
            if let Some(cl) = want_cap {
                tap_req.layer_inputs.insert(cl);
            }
            let mut tap_out = BatchTapOutput::default();
            let mut post_attn_rows: Option<Vec<Vec<f32>>> = None;
            let mut final_rows: Option<Vec<Vec<f32>>> = None;

            let mut kv = v3_continuation(runtime)?.build();
            if let Some(ref sp) = soft_prompt {
                prefill_prepared_embeds(plan, &ops, &sp.embeds, runtime.backend(), &mut *kv)
                    .map_err(|e| LqlError::exec("scan_ffn_slots soft-prompt prefill failed", e))?;
            }
            let resume_pt = cached_ckpt.as_ref().map(|(cl, ck)| ResumePoint {
                next_layer: *cl,
                hidden: Plane::Rows(ck.rows.clone()),
            });
            let mut sink = |event: PlaneEvent| {
                if let PlaneEvent::Layer { index, trace } = event {
                    if index == layer {
                        if let Plane::Rows(rows) = &trace.post_attention {
                            post_attn_rows = Some(rows.clone());
                        }
                    }
                    if index == last_layer {
                        if let Plane::Rows(rows) = &trace.post_layer {
                            final_rows = Some(rows.clone());
                        }
                    }
                }
                Ok(())
            };
            prefill_prepared_hidden_resumed(
                plan,
                &ops,
                &prompt_ids,
                runtime.backend(),
                &mut *kv,
                resume_pt,
                &mut sink,
                Some((&tap_req, &mut tap_out)),
            )
            .map_err(|e| LqlError::exec("scan_ffn_slots forward pass failed", e))?;

            if let (Some(fp), Some(cl)) = (state_fp.as_deref(), want_cap) {
                if let Some(rows) = tap_out.layer_inputs.remove(&cl) {
                    prepared_cache.put_state_layer(
                        fp,
                        prompt_ids.clone(),
                        cl,
                        super::BaseLayerCheckpoint {
                            rows,
                            emb_last: None,
                            post_attn_last: Vec::new(),
                            post_layer_last: Vec::new(),
                        },
                    );
                }
            }

            let down_in = tap_out.ffn_down_input.remove(&layer).ok_or_else(|| {
                LqlError::Execution(format!("scan_ffn_slots: missing ffn_down_input at L{layer}"))
            })?;
            let down_out = tap_out.ffn_down_output.remove(&layer).ok_or_else(|| {
                LqlError::Execution(format!("scan_ffn_slots: missing ffn_down_output at L{layer}"))
            })?;
            let pa_rows = post_attn_rows.ok_or_else(|| {
                LqlError::Execution(format!("scan_ffn_slots: missing post_attention at L{layer}"))
            })?;
            let fin_rows = final_rows.ok_or_else(|| {
                LqlError::Execution("scan_ffn_slots: missing final post_layer rows".into())
            })?;

            // Parallel reduction over columns for `[s_pos..e_pos]` of this trace.
            let slice_in = &down_in[s_pos..e_pos];
            sum_sq
                .par_iter_mut()
                .zip(max_abs.par_iter_mut())
                .zip(active_cnt.par_iter_mut())
                .enumerate()
                .for_each(|(c, ((sq, mx), ac))| {
                    let mut loc_sq = 0.0f64;
                    let mut loc_mx = *mx;
                    let mut loc_ac = 0usize;
                    for row in slice_in {
                        let a = row[c];
                        let aa = a.abs();
                        loc_sq += (a as f64) * (a as f64);
                        if aa > loc_mx {
                            loc_mx = aa;
                        }
                        if aa > ACTIVE_ACT_EPS {
                            loc_ac += 1;
                        }
                    }
                    *sq += loc_sq;
                    *mx = loc_mx;
                    *ac += loc_ac;
                });
            total_tokens += e_pos - s_pos;

            for p in s_pos..e_pos {
                all_abl_tokens.push(SampledAblationToken {
                    down_in: down_in[p].clone(),
                    down_out: down_out[p].clone(),
                    post_attn: pa_rows[p].clone(),
                    final_pre_norm: fin_rows[p].clone(),
                });
            }
        }

        if total_tokens == 0 {
            return Err(LqlError::Execution(
                "scan_ffn_slots: zero tokens collected from traces".into(),
            ));
        }

        let inv_n = 1.0 / total_tokens as f64;
        let mut all_entries: Vec<FfnSlotScanEntry> = (0..d_ff)
            .into_par_iter()
            .map(|c| {
                let rms_act = (sum_sq[c] * inv_n).sqrt();
                let max_abs_act = max_abs[c] as f64;
                let active_frac = active_cnt[c] as f64 * inv_n;
                let w2_eff = w2_eff_norms[c];
                let w2_raw = w2_raw_norms[c];
                FfnSlotScanEntry {
                    layer,
                    slot: c,
                    rms_act,
                    max_abs_act,
                    active_frac,
                    w2_eff_norm: w2_eff,
                    w2_raw_norm: w2_raw,
                    rms_impact: rms_act * w2_eff,
                    max_impact: max_abs_act * w2_eff,
                    ablation_mean_kl: None,
                    ablation_max_kl: None,
                    ablation_top1_agree: None,
                    ablation_top1_flips: None,
                }
            })
            .collect();

        // Select quietest `eval_ablation_top_n` slots by `rms_impact` + any explicit `include_slots`.
        let mut order: Vec<usize> = (0..d_ff).collect();
        order.sort_by(|&a, &b| {
            all_entries[a]
                .rms_impact
                .total_cmp(&all_entries[b].rms_impact)
                .then_with(|| a.cmp(&b))
        });
        let mut eval_slots: BTreeSet<usize> = order
            .iter()
            .copied()
            .take(opts.eval_ablation_top_n.min(d_ff))
            .collect();
        for &s in &opts.include_slots {
            eval_slots.insert(s);
        }

        // Evenly subsample tokens for ablation KL if `all_abl_tokens.len() > max_ablation_tokens`.
        let abl_tokens: Vec<&SampledAblationToken> = if opts.max_ablation_tokens > 0
            && all_abl_tokens.len() > opts.max_ablation_tokens
        {
            let n_all = all_abl_tokens.len();
            let k = opts.max_ablation_tokens;
            (0..k)
                .map(|i| &all_abl_tokens[(i * n_all) / k])
                .collect()
        } else {
            all_abl_tokens.iter().collect()
        };

        let ablation_mode = if layer == last_layer {
            "exact_last_layer"
        } else {
            "direct_residual_approx"
        };
        let can_ablate = !eval_slots.is_empty() && !abl_tokens.is_empty() && plan.output.is_some();
        if can_ablate {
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
            let res_scale = lp.residual_scale.unwrap_or(1.0);
            let layer_scale = lp
                .layer_scale
                .as_ref()
                .and_then(|s| source.load(s).ok())
                .and_then(|v| v.first().copied())
                .unwrap_or(1.0);

            // Compute baseline logits ONCE across `abl_tokens`.
            let base_normed: Vec<Vec<f32>> = abl_tokens
                .par_iter()
                .map(|tok| ops.apply_final_norm(runtime.backend(), &tok.final_pre_norm))
                .collect();
            let mut base_logits: Vec<Vec<f32>> = Vec::with_capacity(abl_tokens.len());
            for cs in (0..base_normed.len()).step_by(ABLATION_LM_CHUNK) {
                let ce = (cs + ABLATION_LM_CHUNK).min(base_normed.len());
                let refs: Vec<&[f32]> = base_normed[cs..ce].iter().map(Vec::as_slice).collect();
                let chunk = ops
                    .head_over_normed_many(runtime.backend(), &refs)
                    .map_err(|e| LqlError::exec("scan_ffn_slots base lm_head failed", e))?
                    .ok_or_else(|| LqlError::Execution("no output head".into()))?;
                base_logits.extend(chunk);
            }

            // Precompute baseline post_ffn_delta for `L < last_layer` direct-residual approx.
            let base_ffn_deltas: Vec<Vec<f32>> = if layer < last_layer {
                abl_tokens
                    .par_iter()
                    .map(|tok| {
                        let mut d = match &post_ffn_norm {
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
            let mut abl_stats: BTreeMap<usize, (f64, f64, f32, usize)> = BTreeMap::new();
            for &c in &eval_slots {
                let col_w2: Vec<f32> = (0..hidden)
                    .map(|r| if bmask[r] { w2[r * d_ff + c] } else { 0.0 })
                    .collect();
                // Only project tokens where slot `c` actually fired (`|a_c| >= 1e-8`)!
                let active_pos: Vec<usize> = (0..t_abl)
                    .filter(|&t| abl_tokens[t].down_in[c].abs() >= ZERO_ACT_EPS)
                    .collect();
                if active_pos.is_empty() {
                    abl_stats.insert(c, (0.0, 0.0, 1.0, 0));
                    continue;
                }
                let pert_normed: Vec<Vec<f32>> = active_pos
                    .par_iter()
                    .map(|&t| {
                        let tok = abl_tokens[t];
                        let a = tok.down_in[c];
                        let y_pert: Vec<f32> = (0..hidden)
                            .map(|r| tok.down_out[r] - a * col_w2[r])
                            .collect();
                        let mut delta = match &post_ffn_norm {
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

                let mut kl_sum = 0.0f64;
                let mut kl_max = 0.0f64;
                let mut flips = 0usize;
                for cs in (0..pert_normed.len()).step_by(ABLATION_LM_CHUNK) {
                    let ce = (cs + ABLATION_LM_CHUNK).min(pert_normed.len());
                    let refs: Vec<&[f32]> = pert_normed[cs..ce].iter().map(Vec::as_slice).collect();
                    let pert_logits = ops
                        .head_over_normed_many(runtime.backend(), &refs)
                        .map_err(|e| LqlError::exec("scan_ffn_slots abl lm_head failed", e))?
                        .ok_or_else(|| LqlError::Execution("no output head".into()))?;
                    let chunk_res: Vec<(f64, bool)> = (0..(ce - cs))
                        .into_par_iter()
                        .map(|i| {
                            let t = active_pos[cs + i];
                            kl_and_top1_match(&base_logits[t], &pert_logits[i])
                        })
                        .collect();
                    for (kl, eq) in chunk_res {
                        kl_sum += kl;
                        if kl > kl_max {
                            kl_max = kl;
                        }
                        if !eq {
                            flips += 1;
                        }
                    }
                }
                let mean_kl = kl_sum / t_abl as f64;
                let agree = (t_abl - flips) as f32 / t_abl as f32;
                abl_stats.insert(c, (mean_kl, kl_max, agree, flips));
            }

            for (c, (mkl, mxkl, ag, fl)) in abl_stats {
                let e = &mut all_entries[c];
                e.ablation_mean_kl = Some(mkl);
                e.ablation_max_kl = Some(mxkl);
                e.ablation_top1_agree = Some(ag);
                e.ablation_top1_flips = Some(fl);
            }
        }

        let requested_slots: Vec<FfnSlotScanEntry> = opts
            .include_slots
            .iter()
            .map(|&s| all_entries[s].clone())
            .collect();

        // Rank `top_slots`: slots with exact ablation KL first (lowest `ablation_mean_kl`), then
        // by lowest `rms_impact`.
        let mut ranked = all_entries;
        ranked.sort_by(|a, b| match (a.ablation_mean_kl, b.ablation_mean_kl) {
            (Some(ka), Some(kb)) => ka
                .total_cmp(&kb)
                .then_with(|| a.rms_impact.total_cmp(&b.rms_impact)),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.rms_impact.total_cmp(&b.rms_impact),
        });
        ranked.truncate(opts.top_k.max(1).min(d_ff));

        Ok(ScanFfnSlotsReport {
            layer,
            total_slots: d_ff,
            traces_scanned: opts.traces.len(),
            tokens_scanned: total_tokens,
            ablation_tokens_evaluated: if can_ablate { abl_tokens.len() } else { 0 },
            slots_ablation_evaluated: if can_ablate { eval_slots.len() } else { 0 },
            ablation_mode,
            zero_ballast: opts.zero_ballast,
            ballast_dims_zeroed,
            resumed_traces,
            top_slots: ranked,
            requested_slots,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}
