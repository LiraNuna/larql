//! Autoregressive butterfly-chaos / first-flip canary (`diff_rollout`).
//!
//! Runs short free-running greedy rollouts (`32–256` tokens) on Reference vs Candidate in RAM
//! (`0 MB GPU`) — reusing cached Reference rollouts from RAM/disk (`--ref-cache`) and shared
//! KV/conv prefixes — with mid-trace & post-`</think>` checkpoint slicing (`start_at` /
//! `start_anchor` + `anchor_offset_tokens`), optional per-layer `bf16` residual rounding
//! emulation (`sim_bf16`), and `low_margin_rate` / `bf16_fragility_score` telemetry.

use std::collections::HashSet;

use larql_inference::layer_graph::generate::detok::Detokenizer;
use larql_inference::vindex3::{LogitsSession, Vindex3Session};
use larql_inference::EosConfig;
use larql_vindex::format::vindex3::opplan::exec::controls::with_sim_bf16_residual;
use larql_vindex::format::vindex3::opplan::exec::kv::KvState;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{prefill_prepared, prefill_prepared_embeds};
use larql_vindex::tokenizers::Tokenizer;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::diff_seq_kl_math::DEFAULT_BORDERLINE_MARGIN;
use super::generate::{GreedyPromptSpec, GreedyStopToken};
use super::ref_overlay::resolve_diff_ref;
use super::{
    encode_raw_prompt, prefix_cache, prepared_operands_for_session, v3_continuation, PreparedCache,
    PreparedCacheKey, SoftPromptState, V3Runtime,
};
use crate::error::LqlError;
use crate::executor::Session;

/// Default greedy `top1 - top2` margin below which a step is flagged as `bf16`-fragile (`0.15`).
pub(crate) const DEFAULT_LOW_MARGIN_THRESHOLD: f32 = 0.15;

/// Optional mid-trace / anchor prefix checkpoint specification for `diff_rollout`.
#[derive(Debug, Clone, Default)]
pub struct RolloutStartSpec {
    /// Explicit token cutoff (positive = exact prefix length; negative = tokens before end).
    pub start_at: Option<isize>,
    /// Text anchor inside a full trace (e.g. `"</think>"`, `"```"`, `"####"`).
    pub start_anchor: Option<String>,
    /// Token offset relative to `start_anchor` (e.g. `-16` starts 16t before `</think>`; `+1`
    /// starts right after `</think>` into the code fence / answer).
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
}

impl Default for DiffRolloutOptions {
    fn default() -> Self {
        Self {
            prompts: Vec::new(),
            prompt_starts: Vec::new(),
            default_start: None,
            max_new_tokens: 64,
            stop_tokens: Vec::new(),
            borderline_margin: DEFAULT_BORDERLINE_MARGIN,
            low_margin_threshold: DEFAULT_LOW_MARGIN_THRESHOLD,
            closure_token: Some("</think>".to_string()),
            include_text: true,
            sim_bf16: None,
            sim_bf16_ref: false,
        }
    }
}

/// Persisted Reference rollout trace cached in RAM and `--ref-cache` disk directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CachedRefRollout {
    pub generated_ids: Vec<u32>,
    pub text: String,
    pub stopped_reason: String,
    pub margins: Vec<f32>,
    pub closure_logits: Vec<f32>,
    pub close_pos: Option<usize>,
}

/// Per-prompt autoregressive divergence & `bf16` fragility telemetry.
#[derive(Debug, Clone, Serialize)]
pub struct DiffRolloutItem {
    pub id: String,
    pub prompt_tokens: usize,
    pub full_prompt_tokens: usize,
    pub anchor_matched: bool,
    pub ref_cached: bool,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub closure_token: Option<String>,
    pub prompts_evaluated: usize,
    pub exact_match_count: usize,
    pub exact_match_rate: f32,
    pub flipped_count: usize,
    pub borderline_flip_count: usize,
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
    pub items: Vec<DiffRolloutItem>,
    pub elapsed_ms: f64,
}

impl Session {
    /// Run free-running greedy rollouts on Reference vs Candidate (optionally sliced at a
    /// mid-trace / `</think>` / code-fence checkpoint and/or under `sim_bf16` rounding) to catch
    /// butterfly-chaos flips, low-margin fragility, and cumulative `</think>` closure drift.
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

        let (runtime, tokenizer, overlay, bos_token, prepared_cache) =
            self.v3_text_program("DIFF ROLLOUT")?;
        let ref_state = resolve_diff_ref(runtime, prepared_cache)?;
        let (cand_ops, _, cand_key) =
            prepared_operands_for_session(runtime, overlay, prepared_cache)?;
        let soft_prompt = prepared_cache.soft_prompt();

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

        let mut items = Vec::with_capacity(opts.prompts.len());
        let mut exact_match_count = 0usize;
        let mut flipped_count = 0usize;
        let mut borderline_flip_count = 0usize;
        let mut earliest_flip: Option<usize> = None;
        let mut flip_pos_sum = 0usize;
        let mut ref_closed_count = 0usize;
        let mut cand_closed_count = 0usize;
        let mut ref_cached_count = 0usize;
        let mut closure_drift_sum = 0.0f64;
        let mut closure_drift_steps = 0usize;
        let mut max_abs_closure_drift: Option<f32> = None;
        let mut tot_cand_steps = 0usize;
        let mut tot_low_margin_steps = 0usize;
        let mut tot_ref_steps = 0usize;
        let mut tot_ref_low_steps = 0usize;
        let mut global_min_margin = f32::INFINITY;

        for (pi, spec) in opts.prompts.iter().enumerate() {
            let t0 = std::time::Instant::now();
            let start_spec = opts
                .prompt_starts
                .get(pi)
                .and_then(Option::as_ref)
                .or(opts.default_start.as_ref());
            let (prompt_ids, full_prompt_tokens, anchor_matched) =
                resolve_rollout_prefix(tokenizer, &spec.prompt, bos_token, start_spec, &spec.id)?;

            let rkey = rollout_cache_key(
                &ref_state.state_fp,
                &prompt_ids,
                max_new,
                &stop_ids,
                &stop_strings,
                closure_token_id,
                sim_bf16_ref,
            );
            let (ref_trace, ref_cached) =
                if let Some(hit) = prepared_cache.get_rollout_ref(&ref_state.state_fp, &rkey) {
                    (hit, true)
                } else {
                    let trace = run_tracked_greedy(
                        runtime,
                        &ref_state.ops,
                        prepared_cache,
                        Some(&ref_state.key),
                        None,
                        tokenizer,
                        &prompt_ids,
                        max_new,
                        &stop_ids,
                        &stop_strings,
                        closure_token_id,
                        sim_bf16_ref,
                    )?;
                    let arc = prepared_cache.put_rollout_ref(&ref_state.state_fp, rkey, trace);
                    (arc, false)
                };
            if ref_cached {
                ref_cached_count += 1;
            }

            let cand_trace = run_tracked_greedy(
                runtime,
                &cand_ops,
                prepared_cache,
                cand_key.as_ref(),
                soft_prompt.as_deref(),
                tokenizer,
                &prompt_ids,
                max_new,
                &stop_ids,
                &stop_strings,
                closure_token_id,
                sim_bf16,
            )?;

            let item = compare_rollouts(
                &spec.id,
                prompt_ids.len(),
                full_prompt_tokens,
                anchor_matched,
                &ref_trace,
                &cand_trace,
                ref_cached,
                borderline_margin,
                low_margin_thr,
                opts.include_text,
                tokenizer,
                t0.elapsed().as_secs_f64() * 1000.0,
            );
            tot_cand_steps += cand_trace.margins.len();
            tot_low_margin_steps += item.low_margin_steps;
            tot_ref_steps += ref_trace.margins.len();
            tot_ref_low_steps += ref_trace
                .margins
                .iter()
                .filter(|&&m| m < low_margin_thr)
                .count();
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
            }
            if item.ref_close_pos.is_some() {
                ref_closed_count += 1;
            }
            if item.cand_close_pos.is_some() {
                cand_closed_count += 1;
            }
            if let Some(cum) = item.cumulative_closure_drift {
                let n_common = common_closure_steps(&ref_trace, &cand_trace, item.first_flip_pos);
                closure_drift_sum += cum;
                closure_drift_steps += n_common;
            }
            if let Some(mx) = item.max_abs_closure_drift {
                max_abs_closure_drift =
                    Some(max_abs_closure_drift.map_or(mx, |cur| cur.max(mx)));
            }
            items.push(item);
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
        let flip_rate = flipped_count as f32 / n as f32;
        let bf16_fragility_score = (low_margin_rate + 0.5 * flip_rate).min(1.0);

        Ok(DiffRolloutReport {
            ref_source: ref_state.ref_source,
            max_new_tokens: max_new,
            borderline_margin,
            low_margin_threshold: low_margin_thr,
            sim_bf16,
            sim_bf16_ref,
            closure_token: resolved_closure_token,
            prompts_evaluated: n,
            exact_match_count,
            exact_match_rate: exact_match_count as f32 / n as f32,
            flipped_count,
            borderline_flip_count,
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
            items,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

fn resolve_rollout_prefix(
    tokenizer: &Tokenizer,
    prompt: &str,
    bos_token: Option<u32>,
    spec: Option<&RolloutStartSpec>,
    id: &str,
) -> Result<(Vec<u32>, usize, bool), LqlError> {
    let full_ids = encode_raw_prompt(tokenizer, prompt, bos_token)?;
    if full_ids.is_empty() {
        return Err(LqlError::Execution(format!(
            "diff_rollout: prompt `{id}` encoded to zero tokens"
        )));
    }
    let full_len = full_ids.len();
    let Some(st) = spec else {
        return Ok((full_ids, full_len, false));
    };
    if let Some(anchor) = st.start_anchor.as_deref().filter(|s| !s.is_empty()) {
        // For code fences (` ``` `) after a `</think>` block, match the FIRST fence after `</think>`
        // (the opening code block / function header), not the closing fence at the end of the answer!
        let byte_idx = if anchor.starts_with("```") {
            if let Some(cl_idx) = prompt.rfind("</think>") {
                prompt[cl_idx..].find(anchor).map(|rel| cl_idx + rel)
            } else {
                prompt.find(anchor)
            }
        } else {
            prompt.rfind(anchor)
        };
        if let Some(bi) = byte_idx {
            let prefix_ids = encode_raw_prompt(tokenizer, &prompt[..bi], bos_token)?;
            let base_tok = prefix_ids.len() as isize;
            let cut = (base_tok + st.anchor_offset_tokens).clamp(1, full_len as isize) as usize;
            return Ok((full_ids[..cut].to_vec(), full_len, true));
        }
    }
    if let Some(raw_at) = st.start_at {
        let cut = if raw_at < 0 {
            full_len as isize + raw_at
        } else {
            raw_at
        }
        .clamp(1, full_len as isize) as usize;
        return Ok((full_ids[..cut].to_vec(), full_len, false));
    }
    Ok((full_ids, full_len, false))
}

fn build_stop_sets(
    tokenizer: &Tokenizer,
    stop_tokens: &[GreedyStopToken],
) -> (HashSet<u32>, Vec<String>) {
    let mut stop_ids = HashSet::new();
    let mut stop_strings = Vec::new();
    for builtin in EosConfig::builtin().stop_strings {
        if let Some(id) = tokenizer.token_to_id(&builtin) {
            stop_ids.insert(id);
        }
        stop_strings.push(builtin);
    }
    for st in stop_tokens {
        match st {
            GreedyStopToken::Id(id) => {
                stop_ids.insert(*id);
            }
            GreedyStopToken::Text(s) if !s.is_empty() => {
                if let Some(id) = tokenizer.token_to_id(s) {
                    stop_ids.insert(id);
                }
                stop_strings.push(s.clone());
            }
            GreedyStopToken::Text(_) => {}
        }
    }
    (stop_ids, stop_strings)
}

#[allow(clippy::too_many_arguments)]
fn run_tracked_greedy(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &PreparedCache,
    cache_key: Option<&PreparedCacheKey>,
    soft_prompt: Option<&SoftPromptState>,
    tokenizer: &Tokenizer,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    stop_ids: &HashSet<u32>,
    stop_strings: &[String],
    closure_token_id: Option<u32>,
    sim_bf16: bool,
) -> Result<CachedRefRollout, LqlError> {
    with_sim_bf16_residual(sim_bf16, || {
        // Bypass f32 PrefixStateCache when `sim_bf16 == true` so KV/ShortConv states carry true bf16 rounding.
        let (mut kv, mut logits): (Box<dyn KvState>, Vec<f32>) = if !sim_bf16 {
            if let Some(wkey) = cache_key.filter(|_| prefix_cache::plan_supports_prefix_cache(runtime))
            {
                let pkey = prepared_cache.prefix_key(wkey.clone());
                let (state, l) = prefix_cache::prefill_for_generate_cached(
                    runtime,
                    ops,
                    prepared_cache.prefix(),
                    &pkey,
                    soft_prompt,
                    prompt_ids,
                )?;
                (Box::new(state), l)
            } else {
                prefill_fresh(runtime, ops, soft_prompt, prompt_ids)?
            }
        } else {
            prefill_fresh(runtime, ops, soft_prompt, prompt_ids)?
        };

        let mut v3_sess =
            Vindex3Session::over_prepared(runtime.plan(), ops, runtime.backend(), &mut *kv)
                .map_err(|e| LqlError::exec("diff_rollout session failed", e))?;
        let mut detok = Detokenizer::new(tokenizer);
        detok.seed(prompt_ids);
        let mut generated_ids = Vec::with_capacity(max_new_tokens);
        let mut margins = Vec::with_capacity(max_new_tokens);
        let mut closure_logits = Vec::with_capacity(if closure_token_id.is_some() {
            max_new_tokens
        } else {
            0
        });
        let mut close_pos = None;
        let mut text = String::new();
        let mut stopped_reason = "max_new_tokens".to_string();

        for step in 0..max_new_tokens {
            let (next_id, margin) = top1_and_margin(&logits)?;
            margins.push(margin);
            if let Some(cid) = closure_token_id {
                closure_logits.push(logits.get(cid as usize).copied().unwrap_or(0.0));
            }
            if stop_ids.contains(&next_id) {
                stopped_reason = "stop_token".to_string();
                break;
            }
            if closure_token_id == Some(next_id) && close_pos.is_none() {
                close_pos = Some(step);
            }
            generated_ids.push(next_id);
            text.push_str(&detok.push(next_id));
            if let Some(pos) = stop_strings.iter().filter_map(|s| text.find(s.as_str())).min() {
                text.truncate(pos);
                stopped_reason = "stop_string".to_string();
                break;
            }
            if step + 1 < max_new_tokens {
                logits = v3_sess
                    .step(next_id)
                    .map_err(|e| LqlError::exec("diff_rollout decode step failed", e))?;
            }
        }

        Ok(CachedRefRollout {
            generated_ids,
            text,
            stopped_reason,
            margins,
            closure_logits,
            close_pos,
        })
    })
}

fn prefill_fresh(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    soft_prompt: Option<&SoftPromptState>,
    prompt_ids: &[u32],
) -> Result<(Box<dyn KvState>, Vec<f32>), LqlError> {
    let mut kv = v3_continuation(runtime)?.build();
    if let Some(sp) = soft_prompt {
        prefill_prepared_embeds(runtime.plan(), ops, &sp.embeds, runtime.backend(), &mut *kv)
            .map_err(|e| LqlError::exec("diff_rollout soft-prompt prefill failed", e))?;
    }
    let l = prefill_prepared(runtime.plan(), ops, prompt_ids, runtime.backend(), &mut *kv)
        .map_err(|e| LqlError::exec("diff_rollout prefill failed", e))?
        .logits
        .ok_or_else(|| LqlError::Execution("component carries no output head".into()))?;
    Ok((kv, l))
}

fn top1_and_margin(logits: &[f32]) -> Result<(u32, f32), LqlError> {
    let (mut m1, mut m2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    let mut best = None;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if v > m1 {
            m2 = m1;
            m1 = v;
            best = Some(i as u32);
        } else if v > m2 {
            m2 = v;
        }
    }
    let id = best.ok_or_else(|| LqlError::Execution("diff_rollout: non-finite logits".into()))?;
    let margin = if m2.is_finite() { m1 - m2 } else { 0.0 };
    Ok((id, margin))
}

fn common_closure_steps(
    r: &CachedRefRollout,
    c: &CachedRefRollout,
    first_flip_pos: Option<usize>,
) -> usize {
    let cap = r.closure_logits.len().min(c.closure_logits.len());
    match first_flip_pos {
        Some(fp) => (fp + 1).min(cap),
        None => cap,
    }
}

#[allow(clippy::too_many_arguments)]
fn compare_rollouts(
    id: &str,
    prompt_tokens: usize,
    full_prompt_tokens: usize,
    anchor_matched: bool,
    r: &CachedRefRollout,
    c: &CachedRefRollout,
    ref_cached: bool,
    borderline_margin: f32,
    low_margin_thr: f32,
    include_text: bool,
    tokenizer: &Tokenizer,
    elapsed_ms: f64,
) -> DiffRolloutItem {
    let min_len = r.generated_ids.len().min(c.generated_ids.len());
    let mut first_flip_pos = None;
    for t in 0..min_len {
        if r.generated_ids[t] != c.generated_ids[t] {
            first_flip_pos = Some(t);
            break;
        }
    }
    if first_flip_pos.is_none() && r.generated_ids.len() != c.generated_ids.len() {
        first_flip_pos = Some(min_len);
    }
    let exact_match = first_flip_pos.is_none();

    let decode_one = |tid: u32| tokenizer.decode(&[tid], false).unwrap_or_default();
    let first_flip_ref_token = first_flip_pos.map(|t| {
        r.generated_ids
            .get(t)
            .copied()
            .map(decode_one)
            .unwrap_or_else(|| format!("<{}>", r.stopped_reason))
    });
    let first_flip_cand_token = first_flip_pos.map(|t| {
        c.generated_ids
            .get(t)
            .copied()
            .map(decode_one)
            .unwrap_or_else(|| format!("<{}>", c.stopped_reason))
    });
    let first_flip_ref_margin = first_flip_pos.and_then(|t| r.margins.get(t).copied());
    let first_flip_cand_margin = first_flip_pos.and_then(|t| c.margins.get(t).copied());
    let was_borderline_flip = first_flip_ref_margin.is_some_and(|m| m < borderline_margin);

    let common_prefix_len = first_flip_pos.unwrap_or(min_len);
    let borderline_steps_in_common_prefix = r
        .margins
        .iter()
        .take(common_prefix_len)
        .filter(|&&m| m < borderline_margin)
        .count();

    let low_margin_steps = c.margins.iter().filter(|&&m| m < low_margin_thr).count();
    let low_margin_rate = if c.margins.is_empty() {
        0.0
    } else {
        low_margin_steps as f32 / c.margins.len() as f32
    };
    let ref_low_margin_rate = if r.margins.is_empty() {
        0.0
    } else {
        r.margins.iter().filter(|&&m| m < low_margin_thr).count() as f32 / r.margins.len() as f32
    };
    let min_cand_margin = c
        .margins
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);
    let min_cand_margin = if min_cand_margin.is_finite() {
        min_cand_margin
    } else {
        0.0
    };

    let n_cl = common_closure_steps(r, c, first_flip_pos);
    let (cumulative_closure_drift, mean_closure_drift, max_abs_closure_drift) = if n_cl > 0 {
        let mut sum = 0.0f64;
        let mut mx = 0.0f32;
        for t in 0..n_cl {
            let d = c.closure_logits[t] - r.closure_logits[t];
            sum += d as f64;
            mx = mx.max(d.abs());
        }
        (Some(sum), Some(sum / n_cl as f64), Some(mx))
    } else {
        (None, None, None)
    };

    let close_pos_delta = match (r.close_pos, c.close_pos) {
        (Some(rp), Some(cp)) => Some(cp as isize - rp as isize),
        _ => None,
    };

    DiffRolloutItem {
        id: id.to_string(),
        prompt_tokens,
        full_prompt_tokens,
        anchor_matched,
        ref_cached,
        ref_tokens: r.generated_ids.len(),
        cand_tokens: c.generated_ids.len(),
        ref_stopped_reason: r.stopped_reason.clone(),
        cand_stopped_reason: c.stopped_reason.clone(),
        exact_match,
        first_flip_pos,
        first_flip_ref_token,
        first_flip_cand_token,
        first_flip_ref_margin,
        first_flip_cand_margin,
        was_borderline_flip,
        borderline_steps_in_common_prefix,
        low_margin_steps,
        low_margin_rate,
        ref_low_margin_rate,
        min_cand_margin,
        cumulative_closure_drift,
        mean_closure_drift,
        max_abs_closure_drift,
        ref_close_pos: r.close_pos,
        cand_close_pos: c.close_pos,
        close_pos_delta,
        ref_text: include_text.then(|| r.text.clone()),
        cand_text: include_text.then(|| c.text.clone()),
        elapsed_ms,
    }
}

fn rollout_cache_key(
    state_fp: &str,
    prompt_ids: &[u32],
    max_new: usize,
    stop_ids: &HashSet<u32>,
    stop_strings: &[String],
    closure_token_id: Option<u32>,
    sim_bf16: bool,
) -> String {
    let mut h = Sha256::new();
    h.update(state_fp.as_bytes());
    h.update(b"\0");
    h.update([u8::from(sim_bf16)]);
    h.update((prompt_ids.len() as u64).to_le_bytes());
    for &id in prompt_ids {
        h.update(id.to_le_bytes());
    }
    h.update((max_new as u64).to_le_bytes());
    let mut sids: Vec<u32> = stop_ids.iter().copied().collect();
    sids.sort_unstable();
    h.update((sids.len() as u64).to_le_bytes());
    for id in sids {
        h.update(id.to_le_bytes());
    }
    let mut sstrs: Vec<&str> = stop_strings.iter().map(String::as_str).collect();
    sstrs.sort_unstable();
    h.update((sstrs.len() as u64).to_le_bytes());
    for s in sstrs {
        h.update((s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    }
    match closure_token_id {
        Some(cid) => {
            h.update([1u8]);
            h.update(cid.to_le_bytes());
        }
        None => h.update([0u8]),
    }
    let digest = h.finalize();
    let mut out = String::with_capacity(24);
    for &b in digest.iter().take(12) {
        out.push_str(&format!("{b:02x}"));
    }
    out
}
