//! Fast forward-only `LOGIT DIFF` and `DIFF LOGIT DIFF` on VINDEX3 containers.
//!
//! Runs a single zero-tap forward pass stopping at the final-normed hidden state
//! (`prefill_prepared_hidden`), skipping all per-layer taps, weight dequantization, and the
//! full 128K-row vocabulary projection — evaluating ONLY the 2 requested target rows via
//! `PreparedOperands::head_over_normed_for_tokens` with bit-exact parity against `DLA` and `INFER`.
//!
//! Both plain `LOGIT DIFF` and `DIFF LOGIT DIFF` honor `first_dirty_layer` + `--base-cache`
//! layer-boundary checkpoint resume (`layer_<fp>_<ph>_L<dirty>.bin`), skipping frozen prefix
//! layers whenever layers `0..dirty` match Base (or a mounted Reference overlay).

use larql_vindex::format::vindex3::opplan::exec::controls::with_sim_bf16_residual;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use serde::Serialize;

pub(super) use super::logit_diff_eval::{
    evaluate_contrastive_pair, forward_final_hidden, forward_final_hidden_capturing,
    forward_final_hidden_resumed, forward_final_hidden_resumed_upgrading, plan_contrastive_targets,
    ContrastivePlan, EvaluatedPair,
};
use super::ref_overlay::{best_plain_dirty_layer, first_dirty_layer_between, resolve_diff_ref};
use super::{encode_raw_prompt, prepared_operands_for_session};
use crate::ast::DlaTarget;
use crate::error::LqlError;
use crate::executor::Session;

/// Structured result of `LOGIT DIFF "<prompt>" FOR <A> VS <B>;`.
#[derive(Debug, Clone, Serialize)]
pub struct LogitDiffReport {
    pub prompt_ids: Vec<u32>,
    pub target_a: String,
    pub token_id_a: u32,
    pub logit_a: f32,
    pub target_b: String,
    pub token_id_b: u32,
    pub logit_b: f32,
    pub logit_diff: f32,
    pub executes_patched: bool,
    pub has_soft_prompt: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_layer: Option<usize>,
    pub elapsed_ms: f64,
}

/// Structured result of `DIFF LOGIT DIFF "<prompt>" FOR <A> VS <B>;`.
#[derive(Debug, Clone, Serialize)]
pub struct DiffLogitDiffReport {
    pub prompt_ids: Vec<u32>,
    pub target_a: String,
    pub token_id_a: u32,
    pub target_b: String,
    pub token_id_b: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_target_a: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_token_id_a: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_target_b: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_token_id_b: Option<u32>,
    pub base_logit_a: f32,
    pub base_logit_b: f32,
    pub base_logit_diff: f32,
    pub candidate_logit_a: f32,
    pub candidate_logit_b: f32,
    pub candidate_logit_diff: f32,
    pub delta_logit_diff: f32,
    pub candidate_has_weight_edits: bool,
    pub candidate_has_soft_prompt: bool,
    pub base_cached: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub candidate_cached: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume_layer: Option<usize>,
    pub elapsed_ms: f64,
}

impl Session {
    /// Fast forward-only `logit(target_a) - logit(target_b)` at the prompt's final position.
    pub fn logit_diff(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
    ) -> Result<LogitDiffReport, LqlError> {
        let target_a = target_a.into();
        let target_b = target_b.into();
        let (runtime, tokenizer, overlay, bos_token, prepared_cache) =
            self.v3_text_program("LOGIT DIFF")?;
        let output_op =
            runtime.plan().output.as_ref().ok_or_else(|| {
                LqlError::Execution("the component carries no output head".into())
            })?;
        let vocab_size = output_op.projection.shape[0];
        let prompt_ids = encode_raw_prompt(tokenizer, prompt, bos_token)?;
        if prompt_ids.is_empty() {
            return Err(LqlError::Execution(
                "LOGIT DIFF: prompt encoded to zero tokens".into(),
            ));
        }
        let plan = plan_contrastive_targets(tokenizer, &target_a, &target_b, vocab_size)?;

        let start = std::time::Instant::now();
        with_sim_bf16_residual(self.sim_bf16, || {
            let (ops, overrides, cache_key) =
                prepared_operands_for_session(runtime, overlay, prepared_cache)?;
            let soft_prompt = prepared_cache.soft_prompt();
            let executes_patched = overrides.is_some();
            let has_soft_prompt = soft_prompt.is_some();

            let state_fp =
                super::disk_cache::state_fingerprint(cache_key.as_ref(), soft_prompt.as_deref());
            let mut resume_layer = None;
            let final_hidden = if let Some(cached) = state_fp
                .as_deref()
                .and_then(|fp| prepared_cache.get_state_hidden(fp, &prompt_ids))
            {
                cached
            } else {
                let dirty_layer = (!has_soft_prompt && executes_patched)
                    .then(|| {
                        best_plain_dirty_layer(runtime.plan(), prepared_cache, cache_key.as_ref())
                    })
                    .flatten();
                let dirty_pfp = dirty_layer.and_then(|l| {
                    super::disk_cache::prefix_state_fingerprint(
                        runtime.plan(),
                        cache_key.as_ref(),
                        None,
                        l,
                    )
                });
                let h = if let Some((rl, ckpt)) = dirty_layer.and_then(|max_l| {
                    prepared_cache.get_prefix_layer_at_most(
                        runtime.plan(),
                        cache_key.as_ref(),
                        None,
                        &prompt_ids,
                        max_l,
                    )
                }) {
                    resume_layer = Some(rl);
                    let upgrade = dirty_layer
                        .filter(|&dl| dl > rl)
                        .zip(dirty_pfp.as_deref());
                    forward_final_hidden_resumed_upgrading(
                        runtime,
                        &ops,
                        prepared_cache,
                        &prompt_ids,
                        rl,
                        &ckpt,
                        upgrade,
                    )?
                } else {
                    forward_final_hidden_capturing(
                        runtime,
                        &ops,
                        prepared_cache,
                        cache_key.as_ref(),
                        soft_prompt.as_deref(),
                        &prompt_ids,
                        dirty_layer.zip(dirty_pfp.as_deref()),
                    )?
                };
                if let Some(fp) = state_fp.as_deref() {
                    prepared_cache.put_state_hidden(fp, prompt_ids.clone(), h.clone());
                }
                h
            };
            let source = match &overrides {
                Some(ov) => OperandSource::overlaid(runtime.store(), ov),
                None => runtime.operands(),
            };
            let eval = evaluate_contrastive_pair(
                runtime,
                tokenizer,
                &ops,
                &source,
                &final_hidden,
                &plan,
            )?;

            Ok(LogitDiffReport {
                prompt_ids,
                target_a: eval.label_a,
                token_id_a: eval.id_a,
                logit_a: eval.logit_a,
                target_b: eval.label_b,
                token_id_b: eval.id_b,
                logit_b: eval.logit_b,
                logit_diff: eval.logit_a - eval.logit_b,
                executes_patched,
                has_soft_prompt,
                resume_layer,
                elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            })
        })
    }

    /// Fast forward-only `DIFF LOGIT DIFF` comparing the session's active state against the
    /// untouched Base container (using resident `cache.base` and skipping full-vocab GEMV for
    /// concrete token pairs, or resolving `MAX_OTHER [EXCEPT (...)]` over the cached hidden state).
    pub fn diff_logit_diff(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
    ) -> Result<DiffLogitDiffReport, LqlError> {
        let target_a = target_a.into();
        let target_b = target_b.into();
        let (runtime, tokenizer, overlay, bos_token, prepared_cache) =
            self.v3_text_program("DIFF LOGIT DIFF")?;
        let output_op =
            runtime.plan().output.as_ref().ok_or_else(|| {
                LqlError::Execution("the component carries no output head".into())
            })?;
        let vocab_size = output_op.projection.shape[0];
        let prompt_ids = encode_raw_prompt(tokenizer, prompt, bos_token)?;
        if prompt_ids.is_empty() {
            return Err(LqlError::Execution(
                "DIFF LOGIT DIFF: prompt encoded to zero tokens".into(),
            ));
        }
        let plan = plan_contrastive_targets(tokenizer, &target_a, &target_b, vocab_size)?;

        let start = std::time::Instant::now();
        with_sim_bf16_residual(self.sim_bf16, || {
            let ref_state = resolve_diff_ref(runtime, prepared_cache)?;
            let (cand_ops, cand_overrides, cand_key) =
                prepared_operands_for_session(runtime, overlay, prepared_cache)?;
            let soft_prompt = prepared_cache.soft_prompt();
            let candidate_has_weight_edits = cand_overrides.is_some();
            let candidate_has_soft_prompt = soft_prompt.is_some();

            let dirty_layer = (!candidate_has_soft_prompt)
                .then(|| {
                    first_dirty_layer_between(
                        runtime,
                        &cand_ops,
                        cand_overrides.as_ref(),
                        cand_key.as_ref(),
                        &ref_state,
                    )
                })
                .flatten();

            let dirty_pfp = dirty_layer.and_then(|l| {
                super::disk_cache::prefix_state_fingerprint(
                    runtime.plan(),
                    Some(&ref_state.key),
                    None,
                    l,
                )
            });
            let (base_hidden, base_cached) = if let Some(cached) =
                prepared_cache.get_state_hidden(&ref_state.state_fp, &prompt_ids)
            {
                (cached, true)
            } else {
                let h = forward_final_hidden_capturing(
                    runtime,
                    &ref_state.ops,
                    prepared_cache,
                    Some(&ref_state.key),
                    None,
                    &prompt_ids,
                    dirty_layer.zip(dirty_pfp.as_deref()),
                )?;
                prepared_cache.put_state_hidden(
                    &ref_state.state_fp,
                    prompt_ids.clone(),
                    h.clone(),
                );
                (h, false)
            };
            let ref_source_op = match &ref_state.overrides {
                Some(ov) => OperandSource::overlaid(runtime.store(), ov),
                None => runtime.operands(),
            };
            let base_eval = evaluate_contrastive_pair(
                runtime,
                tokenizer,
                &ref_state.ops,
                &ref_source_op,
                &base_hidden,
                &plan,
            )?;
            let base_logit_diff = base_eval.logit_a - base_eval.logit_b;

            let mut resume_layer = None;
            let mut candidate_cached = false;
            let cand_fp =
                super::disk_cache::state_fingerprint(cand_key.as_ref(), soft_prompt.as_deref());
            let same_as_ref = cand_fp.as_deref() == Some(ref_state.state_fp.as_str());
            let cand_eval = if same_as_ref {
                candidate_cached = base_cached;
                EvaluatedPair {
                    id_a: base_eval.id_a,
                    label_a: base_eval.label_a.clone(),
                    logit_a: base_eval.logit_a,
                    id_b: base_eval.id_b,
                    label_b: base_eval.label_b.clone(),
                    logit_b: base_eval.logit_b,
                }
            } else {
                let cand_hidden = if let Some(cached) = cand_fp
                    .as_deref()
                    .and_then(|fp| prepared_cache.get_state_hidden(fp, &prompt_ids))
                {
                    candidate_cached = true;
                    cached
                } else {
                    let h = if let Some((rl, ckpt)) = dirty_layer.and_then(|max_l| {
                        prepared_cache.get_prefix_layer_at_most(
                            runtime.plan(),
                            Some(&ref_state.key),
                            None,
                            &prompt_ids,
                            max_l,
                        )
                    }) {
                        resume_layer = Some(rl);
                        let upgrade = dirty_layer
                            .filter(|&dl| dl > rl)
                            .zip(dirty_pfp.as_deref());
                        forward_final_hidden_resumed_upgrading(
                            runtime,
                            &cand_ops,
                            prepared_cache,
                            &prompt_ids,
                            rl,
                            &ckpt,
                            upgrade,
                        )?
                    } else {
                        forward_final_hidden_capturing(
                            runtime,
                            &cand_ops,
                            prepared_cache,
                            cand_key.as_ref(),
                            soft_prompt.as_deref(),
                            &prompt_ids,
                            dirty_layer.zip(dirty_pfp.as_deref()),
                        )?
                    };
                    if let Some(fp) = cand_fp.as_deref() {
                        prepared_cache.put_state_hidden(fp, prompt_ids.clone(), h.clone());
                    }
                    h
                };
                let cand_source = match &cand_overrides {
                    Some(ov) => OperandSource::overlaid(runtime.store(), ov),
                    None => runtime.operands(),
                };
                evaluate_contrastive_pair(
                    runtime,
                    tokenizer,
                    &cand_ops,
                    &cand_source,
                    &cand_hidden,
                    &plan,
                )?
            };
            let candidate_logit_diff = cand_eval.logit_a - cand_eval.logit_b;
            let show_base_targets = plan.uses_max_other();

            Ok(DiffLogitDiffReport {
                prompt_ids,
                target_a: cand_eval.label_a,
                token_id_a: cand_eval.id_a,
                target_b: cand_eval.label_b,
                token_id_b: cand_eval.id_b,
                base_target_a: show_base_targets.then_some(base_eval.label_a),
                base_token_id_a: show_base_targets.then_some(base_eval.id_a),
                base_target_b: show_base_targets.then_some(base_eval.label_b),
                base_token_id_b: show_base_targets.then_some(base_eval.id_b),
                base_logit_a: base_eval.logit_a,
                base_logit_b: base_eval.logit_b,
                base_logit_diff,
                candidate_logit_a: cand_eval.logit_a,
                candidate_logit_b: cand_eval.logit_b,
                candidate_logit_diff,
                delta_logit_diff: candidate_logit_diff - base_logit_diff,
                candidate_has_weight_edits,
                candidate_has_soft_prompt,
                base_cached,
                candidate_cached,
                ref_source: ref_state.ref_source,
                resume_layer,
                elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            })
        })
    }

    pub(crate) fn exec_logit_diff(
        &self,
        prompt: &str,
        target_a: &DlaTarget,
        target_b: &DlaTarget,
    ) -> Result<Vec<String>, LqlError> {
        let r = self.logit_diff(prompt, target_a.clone(), target_b.clone())?;
        let mode = if r.executes_patched {
            "patched"
        } else {
            "stored"
        };
        Ok(vec![
            format!(
                "Logit Diff ({} prompt tokens, executes: {mode}, soft_prompt: {}):",
                r.prompt_ids.len(),
                r.has_soft_prompt
            ),
            format!(
                "  Target A: {:?} [id {}]  logit = {:+.4}",
                r.target_a, r.token_id_a, r.logit_a
            ),
            format!(
                "  Target B: {:?} [id {}]  logit = {:+.4}",
                r.target_b, r.token_id_b, r.logit_b
            ),
            format!("  Logit diff (A - B): {:+.4}", r.logit_diff),
            format!("  {:.0}ms", r.elapsed_ms),
        ])
    }

    pub(crate) fn exec_diff_logit_diff(
        &self,
        prompt: &str,
        target_a: &DlaTarget,
        target_b: &DlaTarget,
    ) -> Result<Vec<String>, LqlError> {
        let r = self.diff_logit_diff(prompt, target_a.clone(), target_b.clone())?;
        Ok(vec![
            format!(
                "DIFF LOGIT DIFF ({} prompt tokens; weights_edited={} soft_prompt={} base_cached={}):",
                r.prompt_ids.len(),
                r.candidate_has_weight_edits,
                r.candidate_has_soft_prompt,
                r.base_cached
            ),
            format!(
                "  Target A: {:?} [id {}]  vs  Target B: {:?} [id {}]",
                r.target_a, r.token_id_a, r.target_b, r.token_id_b
            ),
            format!(
                "  Logit diff: base {:+.4} -> cand {:+.4}  (delta {:+.4})",
                r.base_logit_diff, r.candidate_logit_diff, r.delta_logit_diff
            ),
            format!("  {:.0}ms", r.elapsed_ms),
        ])
    }
}
