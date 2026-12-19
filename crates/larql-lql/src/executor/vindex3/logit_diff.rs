//! Fast forward-only `LOGIT DIFF` and `DIFF LOGIT DIFF` on VINDEX3 containers.
//!
//! Runs a single zero-tap forward pass stopping at the final-normed hidden state
//! (`prefill_prepared_hidden`), skipping all per-layer taps, weight dequantization, and the
//! full 128K-row vocabulary projection — evaluating ONLY the 2 target rows via
//! `PreparedOperands::head_over_normed_for_tokens` with bit-exact parity against `DLA` and `INFER`.
//!
//! Both plain `LOGIT DIFF` and `DIFF LOGIT DIFF` honor `first_dirty_layer` + `--base-cache`
//! layer-boundary checkpoint resume (`layer_<fp>_<ph>_L<dirty>.bin`) and support single-pass
//! conditional DLA (`WITH DLA IF <op> <thresh>`) reusing Stage-1 layer residuals or prefix-trie
//! KV snapshots inside the same hot session.

use larql_vindex::format::vindex3::opplan::exec::controls::with_sim_bf16_residual;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use serde::Serialize;

use super::diff_attn::{
    attn_prefix_fp, finalize_fused_attn, validate_attn_spec, AttnSpanProbeSpec,
};
use super::dla::compute_dla_on;
use super::dla_math::{
    min_dla_tap_layer, plan_plain_dla_checkpoint_opts, resolve_dla_layers, DlaCheckpointOpts,
};
pub(super) use super::logit_diff_eval::{
    evaluate_contrastive_pair, forward_final_hidden, forward_final_hidden_capturing,
    forward_final_hidden_capturing_with_tap, forward_final_hidden_resumed,
    forward_final_hidden_resumed_upgrading_with_tap, plan_contrastive_targets, ContrastivePlan,
    EvaluatedPair,
};
use super::ref_overlay::{
    best_cand_resume_dirty_layer, best_plain_dirty_layer, first_dirty_layer_between,
    resolve_diff_ref,
};
use super::{encode_raw_prompt, prepared_operands_for_session};
use crate::ast::{ConditionalDlaSpec, DlaTarget};
use crate::error::LqlError;
use crate::executor::Session;

/// Structured result of `LOGIT DIFF "<prompt>" FOR <A> VS <B> [WITH DLA IF ...];`.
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dla: Option<super::DlaReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attn: Option<super::DiffAttnReport>,
    pub elapsed_ms: f64,
}

/// Structured result of `DIFF LOGIT DIFF "<prompt>" FOR <A> VS <B> [WITH DLA IF ...];`.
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dla: Option<super::DlaDiffReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attn: Option<super::DiffAttnReport>,
    pub elapsed_ms: f64,
}

impl super::V3ReadOnlyView<'_> {
    /// Fast forward-only `LOGIT DIFF` with optional single-pass conditional DLA (`WITH DLA IF`)
    /// and/or fused last-token attention-span capture (`attn_probe`), capturing softmax attention
    /// weights during Stage 1 at ~0 extra FLOPs (reusing prefix-trie KV snapshots and cached Ref
    /// attention rows).
    pub fn logit_diff_with_options(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        conditional_dla: Option<&ConditionalDlaSpec>,
        attn_probe: Option<&AttnSpanProbeSpec>,
    ) -> Result<LogitDiffReport, LqlError> {
        let target_a = target_a.into();
        let target_b = target_b.into();
        let (runtime, tokenizer, overlay, bos_token, prepared_cache) = (
            self.runtime,
            self.tokenizer,
            self.overlay,
            self.bos_token,
            self.prepared_cache,
        );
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
        let ephemeral_tap = match conditional_dla {
            Some(spec) => min_dla_tap_layer(runtime.plan(), spec)?,
            None => None,
        };
        let validated_attn = match attn_probe {
            Some(ap) => Some(validate_attn_spec(
                runtime,
                prompt_ids.len(),
                ap.layer,
                ap.heads.as_deref(),
                Some(-1),
                ap.top_k.unwrap_or(8),
                &ap.spans,
            )?),
            None => None,
        };
        let attn_tap_layer = validated_attn.as_ref().map(|v| v.layer);

        let start = std::time::Instant::now();
        with_sim_bf16_residual(self.sim_bf16, || {
            let (ops, overrides, cache_key) =
                prepared_operands_for_session(runtime, overlay, prepared_cache)?;
            let soft_prompt = prepared_cache.soft_prompt();
            let executes_patched = overrides.is_some();
            let has_soft_prompt = soft_prompt.is_some();
            let sp_len = soft_prompt.as_ref().map_or(0, |sp| sp.embeds.len());

            let state_fp =
                super::disk_cache::state_fingerprint(cache_key.as_ref(), soft_prompt.as_deref());
            let cand_attn_fp = validated_attn.as_ref().and_then(|vs| {
                attn_prefix_fp(
                    runtime.plan(),
                    cache_key.as_ref(),
                    soft_prompt.as_deref(),
                    vs.layer,
                )
            });
            let cached_attn = validated_attn.as_ref().and_then(|vs| {
                cand_attn_fp.as_deref().and_then(|fp| {
                    prepared_cache
                        .get_state_attn_row(fp, &prompt_ids, vs.layer, vs.query_pos)
                        .filter(|w| w.len() == vs.num_q_heads * (sp_len + prompt_ids.len()))
                })
            });
            let mut resume_layer = None;
            let (final_hidden, cand_tap, cand_attn_row, cand_attn_from_cache) =
                if let Some(cached) = state_fp
                    .as_deref()
                    .filter(|_| validated_attn.is_none() || cached_attn.is_some())
                    .and_then(|fp| prepared_cache.get_state_hidden(fp, &prompt_ids))
                {
                    let from_cache = cached_attn.is_some();
                    (cached, None, cached_attn, from_cache)
                } else {
                    let dirty_layer = (!has_soft_prompt && executes_patched)
                        .then(|| {
                            best_plain_dirty_layer(
                                runtime.plan(),
                                prepared_cache,
                                cache_key.as_ref(),
                            )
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
                    let tap_attn = attn_tap_layer.filter(|_| cached_attn.is_none());
                    let (h, tap, attn_row) = if let Some((rl, ckpt)) =
                        dirty_layer.and_then(|max_l| {
                            prepared_cache.get_prefix_layer_at_most(
                                runtime.plan(),
                                cache_key.as_ref(),
                                None,
                                &prompt_ids,
                                max_l,
                            )
                        }) {
                        resume_layer = Some(rl);
                        let upgrade = dirty_layer.filter(|&dl| dl > rl).zip(dirty_pfp.as_deref());
                        forward_final_hidden_resumed_upgrading_with_tap(
                            runtime,
                            &ops,
                            prepared_cache,
                            cache_key.as_ref(),
                            &prompt_ids,
                            rl,
                            &ckpt,
                            upgrade,
                            ephemeral_tap,
                            tap_attn,
                        )?
                    } else {
                        forward_final_hidden_capturing_with_tap(
                            runtime,
                            &ops,
                            prepared_cache,
                            cache_key.as_ref(),
                            soft_prompt.as_deref(),
                            &prompt_ids,
                            dirty_layer.zip(dirty_pfp.as_deref()),
                            ephemeral_tap,
                            tap_attn,
                        )?
                    };
                    if let Some(fp) = state_fp.as_deref() {
                        prepared_cache.put_state_hidden(fp, prompt_ids.clone(), h.clone());
                    }
                    let from_cache = attn_row.is_none() && cached_attn.is_some();
                    (h, tap, attn_row.or(cached_attn), from_cache)
                };
            let source = match &overrides {
                Some(ov) => OperandSource::overlaid(runtime.store(), ov),
                None => runtime.operands(),
            };
            let eval =
                evaluate_contrastive_pair(runtime, tokenizer, &ops, &source, &final_hidden, &plan)?;
            let diff = eval.logit_a - eval.logit_b;

            let attn = if let (Some(ap), Some(vs)) = (attn_probe, validated_attn.as_ref()) {
                let attn_t0 = std::time::Instant::now();
                let ref_state = resolve_diff_ref(runtime, prepared_cache)?;
                Some(finalize_fused_attn(
                    runtime,
                    tokenizer,
                    prepared_cache,
                    &ref_state,
                    &ops,
                    overrides.as_ref(),
                    cache_key.as_ref(),
                    cand_attn_fp.as_deref(),
                    soft_prompt.as_deref(),
                    &prompt_ids,
                    vs,
                    &ap.spans,
                    cand_attn_row,
                    cand_attn_from_cache,
                    resume_layer,
                    attn_t0.elapsed().as_secs_f64() * 1000.0,
                )?)
            } else {
                None
            };

            let dla = match conditional_dla.filter(|spec| spec.matches(f64::from(diff), None)) {
                Some(spec) => {
                    let dla_start = std::time::Instant::now();
                    let req_layers =
                        resolve_dla_layers(spec.layers.as_ref(), runtime.plan().layers.len())?;
                    let valid_tap = cand_tap.filter(|(rl, ckpt)| {
                        req_layers.iter().all(|&l| l >= *rl)
                            || (ckpt.post_attn_last.len() == *rl
                                && ckpt.post_layer_last.len() == *rl)
                    });
                    let ckpt_opts = if let Some(resume_from) = valid_tap {
                        DlaCheckpointOpts {
                            capture_layer: None,
                            capture_state_fp: String::new(),
                            resume_from: Some(resume_from),
                        }
                    } else if soft_prompt.is_none() && overrides.is_some() {
                        plan_plain_dla_checkpoint_opts(
                            runtime.plan(),
                            tokenizer,
                            bos_token,
                            prepared_cache,
                            cache_key.as_ref(),
                            prompt,
                            spec.layers.as_ref(),
                            spec.top_columns,
                            spec.top_heads,
                            spec.top_channels,
                        )?
                    } else {
                        DlaCheckpointOpts::default()
                    };
                    Some(compute_dla_on(
                        runtime,
                        tokenizer,
                        bos_token,
                        prepared_cache,
                        &ops,
                        overrides.as_ref(),
                        cache_key,
                        soft_prompt.as_deref(),
                        prompt,
                        &DlaTarget::Id(eval.id_a),
                        &DlaTarget::Id(eval.id_b),
                        spec.layers.as_ref(),
                        spec.top_columns,
                        spec.top_heads,
                        spec.top_channels,
                        true,
                        &ckpt_opts,
                        dla_start,
                    )?)
                }
                None => None,
            };

            Ok(LogitDiffReport {
                prompt_ids,
                target_a: eval.label_a,
                token_id_a: eval.id_a,
                logit_a: eval.logit_a,
                target_b: eval.label_b,
                token_id_b: eval.id_b,
                logit_b: eval.logit_b,
                logit_diff: diff,
                executes_patched,
                has_soft_prompt,
                resume_layer,
                dla,
                attn,
                elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            })
        })
    }

    /// Fast forward-only `DIFF LOGIT DIFF` with optional single-pass conditional `DIFF DLA`
    /// (`WITH DLA IF`) and/or fused last-token attention-span capture (`attn_probe`).
    pub fn diff_logit_diff_with_options(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        conditional_dla: Option<&ConditionalDlaSpec>,
        attn_probe: Option<&AttnSpanProbeSpec>,
    ) -> Result<DiffLogitDiffReport, LqlError> {
        let target_a = target_a.into();
        let target_b = target_b.into();
        let (runtime, tokenizer, overlay, bos_token, prepared_cache) = (
            self.runtime,
            self.tokenizer,
            self.overlay,
            self.bos_token,
            self.prepared_cache,
        );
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
        let ephemeral_tap = match conditional_dla {
            Some(spec) => min_dla_tap_layer(runtime.plan(), spec)?,
            None => None,
        };
        let validated_attn = match attn_probe {
            Some(ap) => Some(validate_attn_spec(
                runtime,
                prompt_ids.len(),
                ap.layer,
                ap.heads.as_deref(),
                Some(-1),
                ap.top_k.unwrap_or(8),
                &ap.spans,
            )?),
            None => None,
        };
        let attn_tap_layer = validated_attn.as_ref().map(|v| v.layer);

        let start = std::time::Instant::now();
        let mut cand_tap = None;
        let report_core = with_sim_bf16_residual(self.sim_bf16, || {
            let ref_state = resolve_diff_ref(runtime, prepared_cache)?;
            let (cand_ops, cand_overrides, cand_key) =
                prepared_operands_for_session(runtime, overlay, prepared_cache)?;
            let soft_prompt = prepared_cache.soft_prompt();
            let candidate_has_weight_edits = cand_overrides.is_some();
            let candidate_has_soft_prompt = soft_prompt.is_some();
            let sp_len = soft_prompt.as_ref().map_or(0, |sp| sp.embeds.len());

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
            let cand_dirty_layer = (!candidate_has_soft_prompt)
                .then(|| {
                    best_cand_resume_dirty_layer(
                        runtime,
                        prepared_cache,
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
            let cand_dirty_pfp = cand_dirty_layer.and_then(|l| {
                super::disk_cache::prefix_state_fingerprint(
                    runtime.plan(),
                    cand_key.as_ref(),
                    None,
                    l,
                )
            });
            let ref_attn_fp = validated_attn.as_ref().map(|vs| {
                attn_prefix_fp(runtime.plan(), Some(&ref_state.key), None, vs.layer)
                    .unwrap_or_else(|| ref_state.state_fp.clone())
            });
            let cached_ref_attn = validated_attn.as_ref().and_then(|vs| {
                ref_attn_fp.as_deref().and_then(|fp| {
                    prepared_cache
                        .get_state_attn_row(fp, &prompt_ids, vs.layer, vs.query_pos)
                        .filter(|w| w.len() == vs.num_q_heads * prompt_ids.len())
                })
            });
            let (base_hidden, base_cached) = if let Some(cached) = prepared_cache
                .get_state_hidden(&ref_state.state_fp, &prompt_ids)
                .filter(|_| validated_attn.is_none() || cached_ref_attn.is_some())
            {
                (cached, true)
            } else {
                let (h, _, ref_attn) = forward_final_hidden_capturing_with_tap(
                    runtime,
                    &ref_state.ops,
                    prepared_cache,
                    Some(&ref_state.key),
                    None,
                    &prompt_ids,
                    dirty_layer.zip(dirty_pfp.as_deref()),
                    None,
                    attn_tap_layer.filter(|_| cached_ref_attn.is_none()),
                )?;
                prepared_cache.put_state_hidden(&ref_state.state_fp, prompt_ids.clone(), h.clone());
                if let (Some(vs), Some(fp), Some(rw)) =
                    (validated_attn.as_ref(), ref_attn_fp.as_deref(), ref_attn)
                {
                    prepared_cache.put_state_attn_row(
                        fp,
                        prompt_ids.clone(),
                        vs.layer,
                        vs.query_pos,
                        rw,
                    );
                }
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
            let cand_attn_fp = validated_attn.as_ref().and_then(|vs| {
                attn_prefix_fp(
                    runtime.plan(),
                    cand_key.as_ref(),
                    soft_prompt.as_deref(),
                    vs.layer,
                )
            });
            let same_as_ref = cand_fp.as_deref() == Some(ref_state.state_fp.as_str());
            let cached_cand_attn = validated_attn.as_ref().and_then(|vs| {
                cand_attn_fp.as_deref().and_then(|fp| {
                    prepared_cache
                        .get_state_attn_row(fp, &prompt_ids, vs.layer, vs.query_pos)
                        .filter(|w| w.len() == vs.num_q_heads * (sp_len + prompt_ids.len()))
                })
            });
            let mut cand_attn_row: Option<Vec<f32>> = cached_cand_attn.clone();
            let mut cand_attn_from_cache = cached_cand_attn.is_some();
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
                    .filter(|_| validated_attn.is_none() || cached_cand_attn.is_some())
                    .and_then(|fp| prepared_cache.get_state_hidden(fp, &prompt_ids))
                {
                    candidate_cached = true;
                    cached
                } else {
                    let tap_attn = attn_tap_layer.filter(|_| cached_cand_attn.is_none());
                    let (h, tap, attn_row) = if let Some((rl, ckpt)) =
                        cand_dirty_layer.and_then(|max_l| {
                            prepared_cache.get_prefix_layer_at_most(
                                runtime.plan(),
                                cand_key.as_ref(),
                                None,
                                &prompt_ids,
                                max_l,
                            )
                        }) {
                        resume_layer = Some(rl);
                        let upgrade = cand_dirty_layer
                            .filter(|&dl| dl > rl)
                            .zip(cand_dirty_pfp.as_deref());
                        forward_final_hidden_resumed_upgrading_with_tap(
                            runtime,
                            &cand_ops,
                            prepared_cache,
                            cand_key.as_ref(),
                            &prompt_ids,
                            rl,
                            &ckpt,
                            upgrade,
                            ephemeral_tap,
                            tap_attn,
                        )?
                    } else {
                        forward_final_hidden_capturing_with_tap(
                            runtime,
                            &cand_ops,
                            prepared_cache,
                            cand_key.as_ref(),
                            soft_prompt.as_deref(),
                            &prompt_ids,
                            cand_dirty_layer.zip(cand_dirty_pfp.as_deref()),
                            ephemeral_tap,
                            tap_attn,
                        )?
                    };
                    cand_tap = tap;
                    if attn_row.is_some() {
                        cand_attn_row = attn_row;
                        cand_attn_from_cache = false;
                    }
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

            let attn = if let (Some(ap), Some(vs)) = (attn_probe, validated_attn.as_ref()) {
                let attn_t0 = std::time::Instant::now();
                Some(finalize_fused_attn(
                    runtime,
                    tokenizer,
                    prepared_cache,
                    &ref_state,
                    &cand_ops,
                    cand_overrides.as_ref(),
                    cand_key.as_ref(),
                    cand_attn_fp.as_deref(),
                    soft_prompt.as_deref(),
                    &prompt_ids,
                    vs,
                    &ap.spans,
                    cand_attn_row,
                    cand_attn_from_cache,
                    resume_layer,
                    attn_t0.elapsed().as_secs_f64() * 1000.0,
                )?)
            } else {
                None
            };

            Ok::<DiffLogitDiffReport, LqlError>(DiffLogitDiffReport {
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
                dla: None,
                attn,
                elapsed_ms: 0.0,
            })
        })?;

        let mut report = report_core;
        if let Some(spec) = conditional_dla.filter(|spec| {
            spec.matches(
                f64::from(report.candidate_logit_diff),
                Some(f64::from(report.base_logit_diff)),
            )
        }) {
            report.dla = Some(self.diff_dla_with_cand_resume(
                prompt,
                DlaTarget::Id(report.token_id_a),
                DlaTarget::Id(report.token_id_b),
                spec.layers.as_ref(),
                spec.top_columns,
                spec.top_heads,
                spec.top_channels,
                cand_tap,
            )?);
        }
        report.elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok(report)
    }
}

impl Session {
    pub(crate) fn exec_logit_diff(
        &self,
        prompt: &str,
        target_a: &DlaTarget,
        target_b: &DlaTarget,
        conditional_dla: Option<&ConditionalDlaSpec>,
    ) -> Result<Vec<String>, LqlError> {
        let r = self.logit_diff_with_conditional_dla(
            prompt,
            target_a.clone(),
            target_b.clone(),
            conditional_dla,
        )?;
        let mode = if r.executes_patched {
            "patched"
        } else {
            "stored"
        };
        let mut out = vec![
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
        ];
        if let Some(ref dla) = r.dla {
            out.push(format!(
                "  Conditional DLA triggered: {} layers, {} top_columns, {} top_heads, {} top_channels ({:.0}ms)",
                dla.layers.len(),
                dla.top_columns.len(),
                dla.top_heads.len(),
                dla.top_channels.len(),
                dla.elapsed_ms
            ));
        }
        out.push(format!("  {:.0}ms", r.elapsed_ms));
        Ok(out)
    }

    pub(crate) fn exec_diff_logit_diff(
        &self,
        prompt: &str,
        target_a: &DlaTarget,
        target_b: &DlaTarget,
        conditional_dla: Option<&ConditionalDlaSpec>,
    ) -> Result<Vec<String>, LqlError> {
        let r = self.diff_logit_diff_with_conditional_dla(
            prompt,
            target_a.clone(),
            target_b.clone(),
            conditional_dla,
        )?;
        let mut out = vec![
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
        ];
        if let Some(ref dla) = r.dla {
            out.push(format!(
                "  Conditional DIFF DLA triggered: {} layer_deltas, {} head_deltas, {} column_deltas ({:.0}ms)",
                dla.layer_deltas.len(),
                dla.head_deltas.len(),
                dla.column_deltas.len(),
                dla.elapsed_ms
            ));
        }
        out.push(format!("  {:.0}ms", r.elapsed_ms));
        Ok(out)
    }
}
