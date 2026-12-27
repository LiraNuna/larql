//! Autoregressive butterfly-chaos / first-flip canary (`diff_rollout`).
//!
//! Runs free-running greedy rollouts (`32–256` tokens) on Reference vs Candidate in RAM
//! (`0 MB GPU`) with:
//! - Multi-prompt thread parallelism (`workers: N` via `std::thread::scope`),
//! - Multi-anchor shared incremental prefill (`anchors: ["<think>:+0", "</think>:-12", "```:+2"]`),
//! - Optional `ref_self_chaos` baseline (`Ref(f32)` vs `Ref(sim_bf16=true)`, cached in `--ref-cache`)
//!   reporting `excess_flip_rate` and `net_new_flips`,
//! - Per-layer `bf16` residual rounding emulation (`sim_bf16`) and `bf16_fragility_score`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use larql_vindex::tokenizers::Tokenizer;
use serde::{Deserialize, Serialize};

use super::diff_rollout_exec::{
    build_stop_sets, common_closure_steps, compare_rollouts, resolve_prompt_anchors,
    rollout_cache_key, run_shared_multi_anchor_rollouts, ResolvedAnchor,
};
use super::diff_seq_kl_math::DEFAULT_BORDERLINE_MARGIN;
use super::diff_trace_divergence::{aggregate_divergence_culprits, DivergenceCulpritSummary};
use super::disk_cache::prefix_state_fingerprint;
use super::dla_diff::DlaDiffReport;
use super::generate::{GreedyPromptSpec, GreedyStopToken};
use super::ref_overlay::{first_dirty_layer_between, resolve_diff_baseline, CompareBaseline};
use super::{
    prepared_operands_for_session, PreparedCache, PreparedCacheKey, SoftPromptState,
    V3ReadOnlyView, V3Runtime,
};
use crate::ast::{CaptureLayers, DlaTarget};
use crate::error::LqlError;
use crate::executor::Session;

/// Default greedy `top1 - top2` margin below which a step is flagged as `bf16`-fragile (`0.15`).
pub(crate) const DEFAULT_LOW_MARGIN_THRESHOLD: f32 = 0.15;

/// Optional mid-trace / anchor prefix checkpoint specification for `diff_rollout`.
#[derive(Debug, Clone, Default)]
pub struct RolloutStartSpec {
    /// Explicit token cutoff (positive = exact prefix length; negative = tokens before end).
    pub start_at: Option<isize>,
    /// Text anchor inside a full trace (e.g. `"<think>"`, `"</think>"`, `"```"`, `"####"`).
    pub start_anchor: Option<String>,
    /// Token offset relative to `start_anchor` (e.g. `-12` starts 12t before `</think>`).
    pub anchor_offset_tokens: isize,
}

/// Options controlling [`Session::diff_rollout`].
#[derive(Debug, Clone)]
pub struct DiffRolloutOptions {
    pub prompts: Vec<GreedyPromptSpec>,
    /// Optional per-prompt start overrides (aligned by index with `prompts`).
    pub prompt_starts: Vec<Option<RolloutStartSpec>>,
    /// Global default mid-trace / anchor checkpoint applied when a prompt has no override.
    pub default_start: Option<RolloutStartSpec>,
    /// Optional list of multiple anchors evaluated per prompt sharing ONE incremental prefill!
    pub anchors: Vec<RolloutStartSpec>,
    pub max_new_tokens: usize,
    pub stop_tokens: Vec<GreedyStopToken>,
    /// Reference `top1 - top2` margin threshold classifying a flip as butterfly-chaos borderline.
    pub borderline_margin: f32,
    /// Margin threshold for `low_margin_rate` / `bf16_fragility_score` (default `0.15` logits).
    pub low_margin_threshold: f32,
    /// Optional closure token (e.g. `"</think>"`) whose logit drift & emit position are tracked.
    pub closure_token: Option<String>,
    /// Whether to include verbatim `ref_text` and `cand_text` in each item report.
    pub include_text: bool,
    /// Emulate GPU `bf16` residual rounding between layers on Candidate (`None` = session default).
    pub sim_bf16: Option<bool>,
    /// Also apply `bf16` rounding on Reference (default `false` so `sim_bf16` exposes 1-ULP risk).
    pub sim_bf16_ref: bool,
    /// Number of worker threads across prompts (default `1`; `>1` runs prompts concurrently).
    pub workers: usize,
    /// Also run/load cached `Ref(sim_bf16=true)` vs `Ref(f32)` baseline to compute excess flip rate.
    pub ref_self_chaos: bool,
    /// Baseline to compare Candidate against (`Ref` default, `ResumeRef`, or `Base`).
    pub compare_against: CompareBaseline,
    /// Automatically run exact `DIFF DLA (Cand - Ref)` for `cand_tok vs ref_tok` at each item's
    /// first divergence token `t*` and aggregate a corpus-level culprit ranking.
    pub dla_at_first_divergence: bool,
    pub dla_layers: Option<CaptureLayers>,
    pub dla_top_columns: Option<u32>,
    pub dla_top_heads: Option<u32>,
    pub dla_top_channels: Option<u32>,
    pub dla_top_culprits: usize,
}

impl Default for DiffRolloutOptions {
    fn default() -> Self {
        Self {
            prompts: Vec::new(),
            prompt_starts: Vec::new(),
            default_start: None,
            anchors: Vec::new(),
            max_new_tokens: 64,
            stop_tokens: Vec::new(),
            borderline_margin: DEFAULT_BORDERLINE_MARGIN,
            low_margin_threshold: DEFAULT_LOW_MARGIN_THRESHOLD,
            closure_token: Some("</think>".to_string()),
            include_text: true,
            sim_bf16: None,
            sim_bf16_ref: false,
            workers: 1,
            ref_self_chaos: false,
            compare_against: CompareBaseline::Ref,
            dla_at_first_divergence: false,
            dla_layers: None,
            dla_top_columns: Some(16),
            dla_top_heads: Some(16),
            dla_top_channels: Some(8),
            dla_top_culprits: 20,
        }
    }
}

/// Persisted Reference rollout trace cached in RAM and `--ref-cache` disk directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CachedRefRollout {
    pub generated_ids: Vec<u32>,
    pub text: String,
    pub stopped_reason: String,
    #[serde(default)]
    pub stop_token_id: Option<u32>,
    pub margins: Vec<f32>,
    pub closure_logits: Vec<f32>,
    pub close_pos: Option<usize>,
}

/// Per-prompt (or per-prompt-anchor) autoregressive divergence & `bf16` fragility telemetry.
#[derive(Debug, Clone, Serialize)]
pub struct DiffRolloutItem {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anchor_label: Option<String>,
    pub prompt_tokens: usize,
    pub full_prompt_tokens: usize,
    pub anchor_matched: bool,
    pub ref_cached: bool,
    pub prefill_resumed: bool,
    pub ref_tokens: usize,
    pub cand_tokens: usize,
    pub ref_stopped_reason: String,
    pub cand_stopped_reason: String,
    pub exact_match: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_flip_pos: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_flip_ref_token: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_flip_cand_token: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_flip_ref_margin: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_flip_cand_margin: Option<f32>,
    pub was_borderline_flip: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_self_flipped: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_self_first_flip_pos: Option<usize>,
    pub borderline_steps_in_common_prefix: usize,
    pub low_margin_steps: usize,
    pub low_margin_rate: f32,
    pub ref_low_margin_rate: f32,
    pub min_cand_margin: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cumulative_closure_drift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_closure_drift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_abs_closure_drift: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_close_pos: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cand_close_pos: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub close_pos_delta: Option<isize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cand_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_flip_dla: Option<DlaDiffReport>,
    pub elapsed_ms: f64,
}

/// Batch summary of [`Session::diff_rollout`].
#[derive(Debug, Clone, Serialize)]
pub struct DiffRolloutReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_source: Option<String>,
    pub max_new_tokens: usize,
    pub borderline_margin: f32,
    pub low_margin_threshold: f32,
    pub sim_bf16: bool,
    pub sim_bf16_ref: bool,
    pub workers_used: usize,
    pub anchors_per_prompt: usize,
    pub ref_self_chaos: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub closure_token: Option<String>,
    pub prompts_evaluated: usize,
    pub exact_match_count: usize,
    pub exact_match_rate: f32,
    pub flipped_count: usize,
    pub borderline_flip_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_self_flipped_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_self_flip_rate: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub excess_flip_count: Option<isize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub excess_flip_rate: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub net_new_flips: Option<usize>,
    pub low_margin_rate: f32,
    pub ref_low_margin_rate: f32,
    pub min_cand_margin: f32,
    /// Composite `0..=1` GPU `bf16` fragility indicator combining `low_margin_rate` and flip risk.
    pub bf16_fragility_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub earliest_first_flip_pos: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_first_flip_pos: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_closure_drift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cumulative_closure_drift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_abs_closure_drift: Option<f32>,
    pub ref_closed_count: usize,
    pub cand_closed_count: usize,
    pub ref_cached_count: usize,
    pub prefill_resumed_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub culprits: Option<DivergenceCulpritSummary>,
    pub items: Vec<DiffRolloutItem>,
    pub elapsed_ms: f64,
}

struct PromptEvalResult {
    items: Vec<DiffRolloutItem>,
    cand_steps: usize,
    ref_steps: usize,
    ref_low_steps: usize,
    closure_drift_sum: f64,
    closure_drift_steps: usize,
}

impl Session {
    /// Run free-running greedy rollouts on Reference vs Candidate with optional multi-prompt
    /// parallelism, multi-anchor shared incremental prefill, `sim_bf16` rounding, and
    /// `ref_self_chaos` noise-calibrated excess flip rate.
    pub fn diff_rollout(&self, opts: &DiffRolloutOptions) -> Result<DiffRolloutReport, LqlError> {
        if opts.prompts.is_empty() {
            return Err(LqlError::Execution(
                "diff_rollout requires at least one prompt".into(),
            ));
        }
        let max_new = opts.max_new_tokens.max(1);
        let borderline_margin = opts.borderline_margin.max(0.0);
        let low_margin_thr = opts.low_margin_threshold.max(0.0);
        let sim_bf16 = opts.sim_bf16.unwrap_or(self.sim_bf16);
        let sim_bf16_ref = opts.sim_bf16_ref;
        let start = std::time::Instant::now();

        let view = self.v3_read_only_raw("DIFF ROLLOUT")?;
        let (runtime, tokenizer, overlay, bos_token, prepared_cache) = (
            view.runtime,
            view.tokenizer,
            view.overlay,
            view.bos_token,
            view.prepared_cache,
        );
        let ref_state = resolve_diff_baseline(runtime, prepared_cache, opts.compare_against)?;
        let (cand_ops, cand_overrides, cand_key) =
            prepared_operands_for_session(runtime, overlay, prepared_cache)?;
        let soft_prompt = prepared_cache.soft_prompt();
        let dirty_ctx: Option<(String, usize)> = if soft_prompt.is_none() {
            first_dirty_layer_between(
                runtime,
                &cand_ops,
                cand_overrides.as_ref(),
                cand_key.as_ref(),
                &ref_state,
            )
            .filter(|&l| l > 0)
            .and_then(|l| {
                prefix_state_fingerprint(runtime.plan(), Some(&ref_state.key), None, l)
                    .map(|fp| (fp, l))
            })
        } else {
            None
        };

        let (stop_ids, stop_strings) = build_stop_sets(tokenizer, &opts.stop_tokens);
        let closure_token_id = opts
            .closure_token
            .as_deref()
            .filter(|s| !s.is_empty())
            .and_then(|s| {
                tokenizer.token_to_id(s).or_else(|| {
                    tokenizer
                        .encode(s, false)
                        .ok()
                        .and_then(|enc| (enc.get_ids().len() == 1).then(|| enc.get_ids()[0]))
                })
            });
        let resolved_closure_token = closure_token_id.and_then(|_| opts.closure_token.clone());

        let n_prompts = opts.prompts.len();
        let workers_used = opts.workers.max(1).min(n_prompts);
        let anchors_per_prompt = opts.anchors.len().max(1);

        let eval_one = |pi: usize| -> Result<PromptEvalResult, LqlError> {
            eval_prompt_anchors(
                view,
                runtime,
                tokenizer,
                prepared_cache,
                &ref_state,
                &cand_ops,
                cand_key.as_ref(),
                soft_prompt.as_deref(),
                dirty_ctx.as_ref().map(|(fp, l)| (fp.as_str(), *l)),
                bos_token,
                &opts.prompts[pi],
                opts.prompt_starts
                    .get(pi)
                    .and_then(Option::as_ref)
                    .or(opts.default_start.as_ref()),
                &opts.anchors,
                max_new,
                &stop_ids,
                &stop_strings,
                closure_token_id,
                borderline_margin,
                low_margin_thr,
                opts.include_text,
                sim_bf16,
                sim_bf16_ref,
                opts.ref_self_chaos,
                opts.dla_at_first_divergence,
                opts.dla_layers.as_ref(),
                opts.dla_top_columns,
                opts.dla_top_heads,
                opts.dla_top_channels,
            )
        };

        let per_prompt: Vec<PromptEvalResult> = if workers_used == 1 {
            let mut out = Vec::with_capacity(n_prompts);
            for pi in 0..n_prompts {
                out.push(eval_one(pi)?);
            }
            out
        } else {
            let slots: Vec<Mutex<Option<Result<PromptEvalResult, LqlError>>>> =
                (0..n_prompts).map(|_| Mutex::new(None)).collect();
            let next_idx = AtomicUsize::new(0);
            std::thread::scope(|scope| {
                for _ in 0..workers_used {
                    scope.spawn(|| loop {
                        let pi = next_idx.fetch_add(1, Ordering::Relaxed);
                        if pi >= n_prompts {
                            break;
                        }
                        let res = eval_one(pi);
                        *slots[pi].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                    });
                }
            });
            let mut out = Vec::with_capacity(n_prompts);
            for slot in slots {
                out.push(
                    slot.into_inner()
                        .unwrap_or_else(|e| e.into_inner())
                        .expect("worker populated slot")?,
                );
            }
            out
        };

        // Aggregate across all prompts & anchors in deterministic order.
        let mut items = Vec::with_capacity(n_prompts * anchors_per_prompt);
        let mut exact_match_count = 0usize;
        let mut flipped_count = 0usize;
        let mut borderline_flip_count = 0usize;
        let mut ref_self_flipped_count = 0usize;
        let mut net_new_flips = 0usize;
        let mut earliest_flip: Option<usize> = None;
        let mut flip_pos_sum = 0usize;
        let mut ref_closed_count = 0usize;
        let mut cand_closed_count = 0usize;
        let mut ref_cached_count = 0usize;
        let mut prefill_resumed_count = 0usize;
        let mut closure_drift_sum = 0.0f64;
        let mut closure_drift_steps = 0usize;
        let mut max_abs_closure_drift: Option<f32> = None;
        let mut tot_cand_steps = 0usize;
        let mut tot_low_margin_steps = 0usize;
        let mut tot_ref_steps = 0usize;
        let mut tot_ref_low_steps = 0usize;
        let mut global_min_margin = f32::INFINITY;

        for pr in per_prompt {
            tot_cand_steps += pr.cand_steps;
            tot_ref_steps += pr.ref_steps;
            tot_ref_low_steps += pr.ref_low_steps;
            closure_drift_sum += pr.closure_drift_sum;
            closure_drift_steps += pr.closure_drift_steps;
            for item in pr.items {
                if item.ref_cached {
                    ref_cached_count += 1;
                }
                if item.prefill_resumed {
                    prefill_resumed_count += 1;
                }
                tot_low_margin_steps += item.low_margin_steps;
                if item.min_cand_margin < global_min_margin {
                    global_min_margin = item.min_cand_margin;
                }
                if item.exact_match {
                    exact_match_count += 1;
                } else {
                    flipped_count += 1;
                    if let Some(fp) = item.first_flip_pos {
                        earliest_flip = Some(earliest_flip.map_or(fp, |cur| cur.min(fp)));
                        flip_pos_sum += fp;
                    }
                    if item.was_borderline_flip {
                        borderline_flip_count += 1;
                    }
                    if item.ref_self_flipped == Some(false) {
                        net_new_flips += 1;
                    }
                }
                if item.ref_self_flipped == Some(true) {
                    ref_self_flipped_count += 1;
                }
                if item.ref_close_pos.is_some() {
                    ref_closed_count += 1;
                }
                if item.cand_close_pos.is_some() {
                    cand_closed_count += 1;
                }
                if let Some(mx) = item.max_abs_closure_drift {
                    max_abs_closure_drift =
                        Some(max_abs_closure_drift.map_or(mx, |cur| cur.max(mx)));
                }
                items.push(item);
            }
        }

        let n = items.len();
        let low_margin_rate = if tot_cand_steps > 0 {
            tot_low_margin_steps as f32 / tot_cand_steps as f32
        } else {
            0.0
        };
        let ref_low_margin_rate = if tot_ref_steps > 0 {
            tot_ref_low_steps as f32 / tot_ref_steps as f32
        } else {
            0.0
        };
        if !global_min_margin.is_finite() {
            global_min_margin = 0.0;
        }
        let flip_rate = flipped_count as f32 / n.max(1) as f32;
        let bf16_fragility_score = (low_margin_rate + 0.5 * flip_rate).min(1.0);
        let (rs_cnt, rs_rate, ex_cnt, ex_rate, nn_flips) = if opts.ref_self_chaos {
            let rrate = ref_self_flipped_count as f32 / n.max(1) as f32;
            (
                Some(ref_self_flipped_count),
                Some(rrate),
                Some(flipped_count as isize - ref_self_flipped_count as isize),
                Some(flip_rate - rrate),
                Some(net_new_flips),
            )
        } else {
            (None, None, None, None, None)
        };

        let culprits = if opts.dla_at_first_divergence {
            let dlas: Vec<&DlaDiffReport> = items
                .iter()
                .filter_map(|it| it.first_flip_dla.as_ref())
                .collect();
            (!dlas.is_empty()).then(|| aggregate_divergence_culprits(&dlas, opts.dla_top_culprits))
        } else {
            None
        };

        Ok(DiffRolloutReport {
            ref_source: ref_state.ref_source,
            max_new_tokens: max_new,
            borderline_margin,
            low_margin_threshold: low_margin_thr,
            sim_bf16,
            sim_bf16_ref,
            workers_used,
            anchors_per_prompt,
            ref_self_chaos: opts.ref_self_chaos,
            closure_token: resolved_closure_token,
            prompts_evaluated: n,
            exact_match_count,
            exact_match_rate: exact_match_count as f32 / n.max(1) as f32,
            flipped_count,
            borderline_flip_count,
            ref_self_flipped_count: rs_cnt,
            ref_self_flip_rate: rs_rate,
            excess_flip_count: ex_cnt,
            excess_flip_rate: ex_rate,
            net_new_flips: nn_flips,
            low_margin_rate,
            ref_low_margin_rate,
            min_cand_margin: global_min_margin,
            bf16_fragility_score,
            earliest_first_flip_pos: earliest_flip,
            mean_first_flip_pos: (flipped_count > 0)
                .then(|| flip_pos_sum as f64 / flipped_count as f64),
            mean_closure_drift: (closure_drift_steps > 0)
                .then(|| closure_drift_sum / closure_drift_steps as f64),
            cumulative_closure_drift: (closure_drift_steps > 0).then_some(closure_drift_sum),
            max_abs_closure_drift,
            ref_closed_count,
            cand_closed_count,
            ref_cached_count,
            prefill_resumed_count,
            culprits,
            items,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_prompt_anchors(
    view: V3ReadOnlyView<'_>,
    runtime: &V3Runtime,
    tokenizer: &Tokenizer,
    prepared_cache: &PreparedCache,
    ref_state: &super::ref_overlay::DiffRefState,
    cand_ops: &larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands,
    cand_key: Option<&PreparedCacheKey>,
    soft_prompt: Option<&SoftPromptState>,
    dirty_ctx: Option<(&str, usize)>,
    bos_token: Option<u32>,
    spec: &GreedyPromptSpec,
    single_spec: Option<&RolloutStartSpec>,
    multi_anchors: &[RolloutStartSpec],
    max_new: usize,
    stop_ids: &std::collections::HashSet<u32>,
    stop_strings: &[String],
    closure_token_id: Option<u32>,
    borderline_margin: f32,
    low_margin_thr: f32,
    include_text: bool,
    sim_bf16: bool,
    sim_bf16_ref: bool,
    ref_self_chaos: bool,
    dla_at_first_divergence: bool,
    dla_layers: Option<&CaptureLayers>,
    dla_top_columns: Option<u32>,
    dla_top_heads: Option<u32>,
    dla_top_channels: Option<u32>,
) -> Result<PromptEvalResult, LqlError> {
    let t0 = std::time::Instant::now();
    let (full_ids, anchors): (Vec<u32>, Vec<ResolvedAnchor>) = resolve_prompt_anchors(
        tokenizer,
        &spec.prompt,
        bos_token,
        single_spec,
        multi_anchors,
        &spec.id,
    )?;
    let full_len = full_ids.len();
    let k = anchors.len();
    let multi_mode = !multi_anchors.is_empty();

    // 1. Load cached Ref traces; run shared incremental prefill ONLY for uncached anchors!
    let mut ref_traces: Vec<Option<Arc<CachedRefRollout>>> = vec![None; k];
    let mut ref_cached_flags = vec![false; k];
    let mut miss_idx = Vec::new();
    let mut miss_cuts = Vec::new();
    let mut miss_keys = Vec::new();
    for (ai, anch) in anchors.iter().enumerate() {
        let rkey = rollout_cache_key(
            &ref_state.state_fp,
            &full_ids[..anch.cut],
            max_new,
            stop_ids,
            stop_strings,
            closure_token_id,
            sim_bf16_ref,
        );
        if let Some(hit) = prepared_cache.get_rollout_ref(&ref_state.state_fp, &rkey) {
            ref_traces[ai] = Some(hit);
            ref_cached_flags[ai] = true;
        } else {
            miss_idx.push(ai);
            miss_cuts.push(anch.cut);
            miss_keys.push(rkey);
        }
    }
    if !miss_idx.is_empty() {
        let fresh = run_shared_multi_anchor_rollouts(
            runtime,
            &ref_state.ops,
            prepared_cache,
            Some(&ref_state.key),
            None,
            dirty_ctx,
            tokenizer,
            &full_ids,
            &miss_cuts,
            max_new,
            stop_ids,
            stop_strings,
            closure_token_id,
            sim_bf16_ref,
        )?;
        for ((ai, rkey), (trace, _)) in miss_idx.into_iter().zip(miss_keys).zip(fresh) {
            let arc = prepared_cache.put_rollout_ref(&ref_state.state_fp, rkey, trace);
            ref_traces[ai] = Some(arc);
        }
    }

    // 2. Optional cached `Ref(sim_bf16=true)` self-chaos baseline!
    let mut ref_self_traces: Vec<Option<Arc<CachedRefRollout>>> = vec![None; k];
    if ref_self_chaos {
        let mut s_miss_idx = Vec::new();
        let mut s_miss_cuts = Vec::new();
        let mut s_miss_keys = Vec::new();
        for (ai, anch) in anchors.iter().enumerate() {
            let skey = rollout_cache_key(
                &ref_state.state_fp,
                &full_ids[..anch.cut],
                max_new,
                stop_ids,
                stop_strings,
                closure_token_id,
                true,
            );
            if let Some(hit) = prepared_cache.get_rollout_ref(&ref_state.state_fp, &skey) {
                ref_self_traces[ai] = Some(hit);
            } else {
                s_miss_idx.push(ai);
                s_miss_cuts.push(anch.cut);
                s_miss_keys.push(skey);
            }
        }
        if !s_miss_idx.is_empty() {
            let fresh = run_shared_multi_anchor_rollouts(
                runtime,
                &ref_state.ops,
                prepared_cache,
                Some(&ref_state.key),
                None,
                dirty_ctx,
                tokenizer,
                &full_ids,
                &s_miss_cuts,
                max_new,
                stop_ids,
                stop_strings,
                closure_token_id,
                true,
            )?;
            for ((ai, skey), (trace, _)) in s_miss_idx.into_iter().zip(s_miss_keys).zip(fresh) {
                let arc = prepared_cache.put_rollout_ref(&ref_state.state_fp, skey, trace);
                ref_self_traces[ai] = Some(arc);
            }
        }
    }

    // 3. Candidate rollouts across all anchors (sharing `0..dirty_layer` prefill KV when cached!).
    let all_cuts: Vec<usize> = anchors.iter().map(|a| a.cut).collect();
    let cand_traces = run_shared_multi_anchor_rollouts(
        runtime,
        cand_ops,
        prepared_cache,
        cand_key,
        soft_prompt,
        dirty_ctx,
        tokenizer,
        &full_ids,
        &all_cuts,
        max_new,
        stop_ids,
        stop_strings,
        closure_token_id,
        sim_bf16,
    )?;

    let elapsed_each = (t0.elapsed().as_secs_f64() * 1000.0) / k.max(1) as f64;
    let mut items = Vec::with_capacity(k);
    let mut cand_steps = 0usize;
    let mut ref_steps = 0usize;
    let mut ref_low_steps = 0usize;
    let mut closure_drift_sum = 0.0f64;
    let mut closure_drift_steps = 0usize;

    for (ai, anch) in anchors.into_iter().enumerate() {
        let r = ref_traces[ai].as_ref().expect("ref trace");
        let (c, prefill_resumed) = &cand_traces[ai];
        let rs = ref_self_traces[ai].as_deref();
        let item_id = if multi_mode {
            format!("{}@{}", spec.id, anch.label.as_deref().unwrap_or("a"))
        } else {
            spec.id.clone()
        };
        let mut item = compare_rollouts(
            &item_id,
            anch.label,
            anch.cut,
            full_len,
            anch.matched,
            r,
            c,
            rs,
            ref_cached_flags[ai],
            *prefill_resumed,
            borderline_margin,
            low_margin_thr,
            include_text,
            tokenizer,
            elapsed_each,
        );
        if dla_at_first_divergence {
            if let Some(fp) = item.first_flip_pos {
                let rtok_opt = r.generated_ids.get(fp).copied().or_else(|| {
                    (r.generated_ids.len() == fp)
                        .then_some(r.stop_token_id)
                        .flatten()
                });
                let ctok_opt = c.generated_ids.get(fp).copied().or_else(|| {
                    (c.generated_ids.len() == fp)
                        .then_some(c.stop_token_id)
                        .flatten()
                });
                if let (Some(rtok), Some(ctok)) = (rtok_opt, ctok_opt) {
                    let mut prefix_ids = Vec::with_capacity(anch.cut + fp);
                    prefix_ids.extend_from_slice(&full_ids[..anch.cut]);
                    prefix_ids.extend_from_slice(&r.generated_ids[..fp]);
                    let dla = view.diff_dla_against_ref_state_ids_with_sim(
                        ref_state,
                        prefix_ids,
                        DlaTarget::Id(ctok),
                        DlaTarget::Id(rtok),
                        dla_layers,
                        dla_top_columns,
                        dla_top_heads,
                        dla_top_channels,
                        None,
                        sim_bf16_ref,
                        sim_bf16,
                    )?;
                    item.first_flip_dla = Some(dla);
                }
            }
        }
        cand_steps += c.margins.len();
        ref_steps += r.margins.len();
        ref_low_steps += r.margins.iter().filter(|&&m| m < low_margin_thr).count();
        if let Some(cum) = item.cumulative_closure_drift {
            closure_drift_sum += cum;
            closure_drift_steps += common_closure_steps(r, c, item.first_flip_pos);
        }
        items.push(item);
    }

    Ok(PromptEvalResult {
        items,
        cand_steps,
        ref_steps,
        ref_low_steps,
        closure_drift_sum,
        closure_drift_steps,
    })
}
