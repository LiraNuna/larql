//! Native empirical FFN slot scanner (`scan_ffn_slots`) with exact single-column ablation KL.
//!
//! Reuses cached `resume=L` layer checkpoints on protected traces, computes exact per-slot
//! empirical `rms(|SiLU(x w1^T) ⊙ (x w3^T)| · ||w2_eff||)`, `max_impact`, `active_frac`, and
//! ballast-masked single-column ablation KL (`ablation_mean_kl`, `ablation_max_kl`,
//! `ablation_top1_agree`, `ablation_top1_flips`) in `~2–5s` on CPU (`0 MB GPU`).

use std::collections::BTreeSet;

use larql_inference::vindex3::PlaneEvent;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_embeds, prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest,
    Plane, ResumePoint,
};
use larql_vindex::format::vindex3::opplan::LayerFfn;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::disk_cache::prefix_state_fingerprint;
use super::nullspace_math::NullspaceTraceSpec;
use super::scan_ffn_ablation::{run_slot_ablation, SampledAblationToken};
use super::solve_head_math::build_ballast_masks;
use super::{encode_raw_prompt, prepared_operands_for_session, v3_continuation};
use crate::error::LqlError;
use crate::executor::Session;

const DEFAULT_TOP_K: usize = 32;
const DEFAULT_EVAL_ABLATION_TOP_N: usize = 64;
const DEFAULT_MAX_ABLATION_TOKENS: usize = 256;
const ACTIVE_ACT_EPS: f32 = 1e-3;

/// Ranking objective for [`Session::scan_ffn_slots`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScanFfnRankBy {
    /// Legacy default: lowest `ablation_mean_kl` (tie-break `rms_impact`).
    #[default]
    AblationMeanKl,
    /// Gen-4 `quiet6` ranking: jointly minimizes worst-case spike `max|Δz|` and `rms|Δz|`
    /// (zero-flip and zero-bf16-ULP-exceed slots strictly first; pre-selects ablation
    /// candidates from both lowest `max_impact` and lowest `rms_impact`).
    #[serde(alias = "quiet6")]
    MaxAbsThenRms,
    /// Rank purely by lowest peak activation impact `max(|act|) * ||w2_eff||`.
    MaxImpact,
    /// Rank purely by lowest RMS activation impact `rms(|act|) * ||w2_eff||`.
    RmsImpact,
}

/// Options controlling [`Session::scan_ffn_slots`].
#[derive(Debug, Clone)]
pub struct ScanFfnSlotsOptions {
    /// Target FFN layer (defaults to final layer `num_layers - 1`).
    pub layer: Option<usize>,
    /// Protected traces used to measure empirical activation & single-column ablation KL.
    pub traces: Vec<NullspaceTraceSpec>,
    /// Number of quietest slots to return in `top_slots`.
    pub top_k: usize,
    /// Number of candidate slots to score with exact single-column ablation KL.
    pub eval_ablation_top_n: usize,
    /// Explicit slot indices to always score & return in `requested_slots`.
    pub include_slots: Vec<usize>,
    /// Explicit slot indices to exclude from `top_slots` ranking (e.g. previously installed gates).
    pub exclude_slots: Vec<usize>,
    /// Auto-exclude any FFN slot whose `(w1, w3, w2)` differs from untouched base weights (default `true`).
    pub protect_modified_slots: bool,
    /// Apply ballast masking (`|post_ffn_norm| >= 1e-3` & `|final_norm| >= 1e-3`) to `w2`.
    pub zero_ballast: bool,
    /// Cap on tokens evaluated during exact single-column ablation KL (`0` = all tokens).
    pub max_ablation_tokens: usize,
    /// Slot ranking criterion (`ablation_mean_kl` default, or `max_abs_then_rms` / `quiet6`).
    pub rank_by: ScanFfnRankBy,
}

impl Default for ScanFfnSlotsOptions {
    fn default() -> Self {
        Self {
            layer: None,
            traces: Vec::new(),
            top_k: DEFAULT_TOP_K,
            eval_ablation_top_n: DEFAULT_EVAL_ABLATION_TOP_N,
            include_slots: Vec::new(),
            exclude_slots: Vec::new(),
            protect_modified_slots: true,
            zero_ballast: true,
            max_ablation_tokens: DEFAULT_MAX_ABLATION_TOKENS,
            rank_by: ScanFfnRankBy::AblationMeanKl,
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
    /// Worst-case per-token peak logit shift `max_{t,v} |Δz(t,v)|` when ablating this slot.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_abs_dz: Option<f64>,
    /// RMS across evaluated tokens of per-token peak logit shift `rms_t(max_v |Δz(t,v)|)`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rms_dz: Option<f64>,
    /// Count of evaluated tokens where `max_v |Δz(t,v)| > 0.03125` (1 bf16 ULP at `|z|~4`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bf16_ulp_count: Option<usize>,
}

/// Structured output of [`Session::scan_ffn_slots`].
#[derive(Debug, Clone, Serialize)]
pub struct ScanFfnSlotsReport {
    pub layer: usize,
    pub rank_by: ScanFfnRankBy,
    pub total_slots: usize,
    pub traces_scanned: usize,
    pub tokens_scanned: usize,
    pub ablation_tokens_evaluated: usize,
    pub slots_ablation_evaluated: usize,
    pub ablation_mode: &'static str,
    pub ablation_exact_fallbacks: usize,
    pub zero_ballast: bool,
    pub ballast_dims_zeroed: usize,
    pub resumed_traces: usize,
    pub excluded_slots_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub protected_modified_slots: Vec<usize>,
    pub top_slots: Vec<FfnSlotScanEntry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requested_slots: Vec<FfnSlotScanEntry>,
    pub elapsed_ms: f64,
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
        let state_fp =
            prefix_state_fingerprint(plan, cache_key.as_ref(), soft_prompt.as_deref(), layer);
        let source = match &overrides {
            Some(ov) => OperandSource::overlaid(runtime.store(), ov),
            None => runtime.operands(),
        };

        // Load `w2` (`[hidden, d_ff]`) and compute ballast-masked effective column norms.
        let w2 = source
            .load(&dense.down)
            .map_err(|e| LqlError::exec("scan_ffn_slots load w2 failed", e))?;

        // Auto-detect sparsely modified FFN slots vs active Ref overlay (when mounted) or untouched
        // Base so `slot: "auto"` never overwrites previously installed surgical neurons (e.g. Wart-1 /
        // Wart-3 on a stacked Tier-2 anchor whose dense `w2` LoRA diff touches all `d_ff` columns).
        let protected_modified_slots: Vec<usize> =
            if opts.protect_modified_slots && overrides.is_some() {
                let ref_ov_overrides = prepared_cache
                    .ref_overlay()
                    .map(|slot| {
                        slot.overlay.clone_overrides().map_err(|e| {
                            LqlError::exec("scan_ffn_slots clone ref overrides failed", e)
                        })
                    })
                    .transpose()?;
                let baseline_source = match &ref_ov_overrides {
                    Some(rov) => OperandSource::overlaid(runtime.store(), rov),
                    None => runtime.operands(),
                };
                detect_modified_ffn_slots(
                    &baseline_source,
                    &source,
                    &dense.down,
                    &dense.up,
                    dense.gate.as_ref(),
                    &w2,
                    hidden,
                    d_ff,
                )?
            } else {
                Vec::new()
            };
        let mut skip_slots: BTreeSet<usize> = opts
            .exclude_slots
            .iter()
            .copied()
            .filter(|&s| s < d_ff)
            .collect();
        for &s in &protected_modified_slots {
            skip_slots.insert(s);
        }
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
                state_fp
                    .as_deref()
                    .and_then(|fp| prepared_cache.get_state_layer_at_most(fp, &prompt_ids, layer))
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
                LqlError::Execution(format!(
                    "scan_ffn_slots: missing ffn_down_input at L{layer}"
                ))
            })?;
            let down_out = tap_out.ffn_down_output.remove(&layer).ok_or_else(|| {
                LqlError::Execution(format!(
                    "scan_ffn_slots: missing ffn_down_output at L{layer}"
                ))
            })?;
            let pa_rows = post_attn_rows.ok_or_else(|| {
                LqlError::Execution(format!(
                    "scan_ffn_slots: missing post_attention at L{layer}"
                ))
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
                    max_abs_dz: None,
                    rms_dz: None,
                    bf16_ulp_count: None,
                }
            })
            .collect();

        // Pre-select quietest `eval_ablation_top_n` non-excluded slots + explicit `include_slots`.
        // Under `MaxAbsThenRms` (`quiet6`), union lowest-`max_impact` and lowest-`rms_impact`
        // candidates so zero-spike slots are never crowded out before exact ablation scoring.
        let candidates: Vec<usize> = (0..d_ff).filter(|s| !skip_slots.contains(s)).collect();
        let target_n = opts.eval_ablation_top_n.min(candidates.len());
        let mut eval_slots: BTreeSet<usize> = BTreeSet::new();
        match opts.rank_by {
            ScanFfnRankBy::MaxAbsThenRms => {
                let mut by_max = candidates.clone();
                by_max.sort_by(|&a, &b| {
                    all_entries[a]
                        .max_impact
                        .total_cmp(&all_entries[b].max_impact)
                        .then_with(|| {
                            all_entries[a]
                                .rms_impact
                                .total_cmp(&all_entries[b].rms_impact)
                        })
                        .then_with(|| a.cmp(&b))
                });
                let mut by_rms = candidates;
                by_rms.sort_by(|&a, &b| {
                    all_entries[a]
                        .rms_impact
                        .total_cmp(&all_entries[b].rms_impact)
                        .then_with(|| {
                            all_entries[a]
                                .max_impact
                                .total_cmp(&all_entries[b].max_impact)
                        })
                        .then_with(|| a.cmp(&b))
                });
                let n_max = (target_n * 2).div_ceil(3);
                for &s in by_max.iter().take(n_max) {
                    eval_slots.insert(s);
                }
                for &s in &by_rms {
                    if eval_slots.len() >= target_n {
                        break;
                    }
                    eval_slots.insert(s);
                }
            }
            ScanFfnRankBy::MaxImpact => {
                let mut by_max = candidates;
                by_max.sort_by(|&a, &b| {
                    all_entries[a]
                        .max_impact
                        .total_cmp(&all_entries[b].max_impact)
                        .then_with(|| {
                            all_entries[a]
                                .rms_impact
                                .total_cmp(&all_entries[b].rms_impact)
                        })
                        .then_with(|| a.cmp(&b))
                });
                eval_slots.extend(by_max.into_iter().take(target_n));
            }
            ScanFfnRankBy::AblationMeanKl | ScanFfnRankBy::RmsImpact => {
                let mut by_rms = candidates;
                by_rms.sort_by(|&a, &b| {
                    all_entries[a]
                        .rms_impact
                        .total_cmp(&all_entries[b].rms_impact)
                        .then_with(|| a.cmp(&b))
                });
                eval_slots.extend(by_rms.into_iter().take(target_n));
            }
        }
        for &s in &opts.include_slots {
            eval_slots.insert(s);
        }

        // Evenly subsample tokens for ablation KL if `all_abl_tokens.len() > max_ablation_tokens`.
        let abl_tokens: Vec<&SampledAblationToken> =
            if opts.max_ablation_tokens > 0 && all_abl_tokens.len() > opts.max_ablation_tokens {
                let n_all = all_abl_tokens.len();
                let k = opts.max_ablation_tokens;
                (0..k).map(|i| &all_abl_tokens[(i * n_all) / k]).collect()
            } else {
                all_abl_tokens.iter().collect()
            };

        let mut ablation_mode = if layer == last_layer {
            "exact_last_layer"
        } else {
            "direct_residual_approx"
        };
        let mut ablation_exact_fallbacks = 0usize;
        let can_ablate = !eval_slots.is_empty() && !abl_tokens.is_empty() && plan.output.is_some();
        if can_ablate {
            let outcome = run_slot_ablation(
                runtime,
                &ops,
                &source,
                lp,
                layer,
                last_layer,
                hidden,
                d_ff,
                &w2,
                bmask,
                &eval_slots,
                &abl_tokens,
            )?;
            ablation_mode = outcome.mode;
            ablation_exact_fallbacks = outcome.exact_fallbacks;
            for (c, st) in outcome.stats {
                let e = &mut all_entries[c];
                e.ablation_mean_kl = Some(st.mean_kl);
                e.ablation_max_kl = Some(st.max_kl);
                e.ablation_top1_agree = Some(st.top1_agree);
                e.ablation_top1_flips = Some(st.top1_flips);
                e.max_abs_dz = Some(st.max_abs_dz);
                e.rms_dz = Some(st.rms_dz);
                e.bf16_ulp_count = Some(st.bf16_ulp_count);
            }
        }

        let requested_slots: Vec<FfnSlotScanEntry> = opts
            .include_slots
            .iter()
            .map(|&s| all_entries[s].clone())
            .collect();

        // Rank `top_slots` (excluding protected/modified & user-excluded slots) according to `rank_by`.
        let mut ranked: Vec<FfnSlotScanEntry> = all_entries
            .into_iter()
            .filter(|e| !skip_slots.contains(&e.slot))
            .collect();
        ranked.sort_by(|a, b| match opts.rank_by {
            ScanFfnRankBy::MaxAbsThenRms => match (a.max_abs_dz, b.max_abs_dz) {
                (Some(da), Some(db)) => a
                    .ablation_top1_flips
                    .unwrap_or(usize::MAX)
                    .cmp(&b.ablation_top1_flips.unwrap_or(usize::MAX))
                    .then_with(|| {
                        a.bf16_ulp_count
                            .unwrap_or(usize::MAX)
                            .cmp(&b.bf16_ulp_count.unwrap_or(usize::MAX))
                    })
                    .then_with(|| da.total_cmp(&db))
                    .then_with(|| {
                        a.rms_dz
                            .unwrap_or(f64::INFINITY)
                            .total_cmp(&b.rms_dz.unwrap_or(f64::INFINITY))
                    })
                    .then_with(|| a.max_impact.total_cmp(&b.max_impact))
                    .then_with(|| a.rms_impact.total_cmp(&b.rms_impact))
                    .then_with(|| a.slot.cmp(&b.slot)),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a
                    .max_impact
                    .total_cmp(&b.max_impact)
                    .then_with(|| a.rms_impact.total_cmp(&b.rms_impact))
                    .then_with(|| a.slot.cmp(&b.slot)),
            },
            ScanFfnRankBy::MaxImpact => a
                .max_impact
                .total_cmp(&b.max_impact)
                .then_with(|| a.rms_impact.total_cmp(&b.rms_impact))
                .then_with(|| a.slot.cmp(&b.slot)),
            ScanFfnRankBy::RmsImpact => a
                .rms_impact
                .total_cmp(&b.rms_impact)
                .then_with(|| a.max_impact.total_cmp(&b.max_impact))
                .then_with(|| a.slot.cmp(&b.slot)),
            ScanFfnRankBy::AblationMeanKl => match (a.ablation_mean_kl, b.ablation_mean_kl) {
                (Some(ka), Some(kb)) => ka
                    .total_cmp(&kb)
                    .then_with(|| a.rms_impact.total_cmp(&b.rms_impact))
                    .then_with(|| a.slot.cmp(&b.slot)),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a
                    .rms_impact
                    .total_cmp(&b.rms_impact)
                    .then_with(|| a.slot.cmp(&b.slot)),
            },
        });
        ranked.truncate(opts.top_k.max(1).min(d_ff));

        Ok(ScanFfnSlotsReport {
            layer,
            rank_by: opts.rank_by,
            total_slots: d_ff,
            traces_scanned: opts.traces.len(),
            tokens_scanned: total_tokens,
            ablation_tokens_evaluated: if can_ablate { abl_tokens.len() } else { 0 },
            slots_ablation_evaluated: if can_ablate { eval_slots.len() } else { 0 },
            ablation_mode,
            ablation_exact_fallbacks,
            zero_ballast: opts.zero_ballast,
            ballast_dims_zeroed,
            resumed_traces,
            excluded_slots_count: skip_slots.len(),
            protected_modified_slots,
            top_slots: ranked,
            requested_slots,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

/// Detect sparsely modified FFN slots whose `(w1[c,:], w3[c,:])` or `w2[:,c]` differs from
/// `baseline_source`. Any matrix modified densely across `> 50%` of slots (e.g. a Tier-2 LoRA
/// update on `w2`) is excluded from per-slot blacklisting so sparse surgical neurons in `(w1, w3)`
/// are still protected without exhausting all `d_ff` candidate slots.
#[allow(clippy::too_many_arguments)]
fn detect_modified_ffn_slots(
    base_source: &OperandSource<'_>,
    cur_source: &OperandSource<'_>,
    down_ref: &larql_vindex::format::vindex3::opplan::OperandRef,
    up_ref: &larql_vindex::format::vindex3::opplan::OperandRef,
    gate_ref: Option<&larql_vindex::format::vindex3::opplan::OperandRef>,
    cur_w2: &[f32],
    hidden: usize,
    d_ff: usize,
) -> Result<Vec<usize>, LqlError> {
    const DIFF_EPS: f32 = 1e-6;
    let base_w2 = base_source
        .load(down_ref)
        .map_err(|e| LqlError::exec("scan_ffn_slots load base w2 failed", e))?;
    let base_w3 = base_source
        .load(up_ref)
        .map_err(|e| LqlError::exec("scan_ffn_slots load base w3 failed", e))?;
    let cur_w3 = cur_source
        .load(up_ref)
        .map_err(|e| LqlError::exec("scan_ffn_slots load cur w3 failed", e))?;
    let gate_pair = match gate_ref {
        Some(g) => Some((
            base_source
                .load(g)
                .map_err(|e| LqlError::exec("scan_ffn_slots load base w1 failed", e))?,
            cur_source
                .load(g)
                .map_err(|e| LqlError::exec("scan_ffn_slots load cur w1 failed", e))?,
        )),
        None => None,
    };

    let flags: Vec<(bool, bool)> = (0..d_ff)
        .into_par_iter()
        .map(|c| {
            let mut down_changed = false;
            for r in 0..hidden {
                let idx = r * d_ff + c;
                if (cur_w2[idx] - base_w2[idx]).abs() > DIFF_EPS {
                    down_changed = true;
                    break;
                }
            }
            let row_off = c * hidden;
            let mut gate_up_changed = false;
            for j in 0..hidden {
                if (cur_w3[row_off + j] - base_w3[row_off + j]).abs() > DIFF_EPS {
                    gate_up_changed = true;
                    break;
                }
            }
            if !gate_up_changed {
                if let Some((ref bw1, ref cw1)) = gate_pair {
                    for j in 0..hidden {
                        if (cw1[row_off + j] - bw1[row_off + j]).abs() > DIFF_EPS {
                            gate_up_changed = true;
                            break;
                        }
                    }
                }
            }
            (down_changed, gate_up_changed)
        })
        .collect();

    let sparse_cap = d_ff / 2;
    let down_count = flags.iter().filter(|&&(d, _)| d).count();
    let gu_count = flags.iter().filter(|&&(_, g)| g).count();
    let use_down = down_count <= sparse_cap;
    let use_gu = gu_count <= sparse_cap;

    let modified: Vec<usize> = flags
        .into_iter()
        .enumerate()
        .filter_map(|(c, (d, g))| ((use_down && d) || (use_gu && g)).then_some(c))
        .collect();
    Ok(modified)
}
