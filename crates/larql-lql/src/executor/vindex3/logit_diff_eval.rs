//! Contrastive target planning, forward hidden-state execution (with frozen-prefix
//! layer-checkpoint capture/resume), and 2-row output-head projection shared by
//! `logit_diff` and `logit_diff_multi`.

use std::sync::Arc;

use larql_inference::vindex3::PlaneEvent;
use larql_vindex::format::vindex3::opplan::exec::kv::KvState;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_embeds, prefill_prepared_hidden, prefill_prepared_hidden_resumed,
    BatchTapOutput, BatchTapRequest, FinalState, Plane, ResumePoint,
};

use super::dla_math::{dot_f64, load_two_rows, plane_rows, resolve_dla_target};
use super::{
    prefix_cache, v3_continuation, BaseLayerCheckpoint, DlaResumeCheckpoint, PrefixCacheKey,
    PreparedCache, PreparedCacheKey, SoftPromptState, V3Runtime,
};
use crate::ast::DlaTarget;
use crate::error::LqlError;

pub(super) enum ContrastivePlan {
    Fixed {
        id_a: u32,
        label_a: String,
        id_b: u32,
        label_b: String,
    },
    MaxOtherVsFixed {
        excluded: std::collections::HashSet<u32>,
        id_b: u32,
        label_b: String,
    },
    FixedVsMaxOther {
        id_a: u32,
        label_a: String,
        excluded: std::collections::HashSet<u32>,
    },
}

impl ContrastivePlan {
    pub(super) fn uses_max_other(&self) -> bool {
        !matches!(self, Self::Fixed { .. })
    }
}

pub(super) struct EvaluatedPair {
    pub(super) id_a: u32,
    pub(super) label_a: String,
    pub(super) logit_a: f32,
    pub(super) id_b: u32,
    pub(super) label_b: String,
    pub(super) logit_b: f32,
}

pub(super) fn plan_contrastive_targets(
    tokenizer: &larql_vindex::tokenizers::Tokenizer,
    target_a: &DlaTarget,
    target_b: &DlaTarget,
    vocab_size: usize,
) -> Result<ContrastivePlan, LqlError> {
    let build_excluded =
        |fixed_id: u32, except: &[DlaTarget]| -> Result<std::collections::HashSet<u32>, LqlError> {
            let mut set = std::collections::HashSet::with_capacity(except.len() + 1);
            set.insert(fixed_id);
            for item in except {
                let (eid, _) = resolve_dla_target(tokenizer, item, "EXCEPT", vocab_size)?;
                set.insert(eid);
            }
            Ok(set)
        };
    match (target_a, target_b) {
        (DlaTarget::MaxOther { .. }, DlaTarget::MaxOther { .. }) => Err(LqlError::Execution(
            "LOGIT DIFF cannot use MAX_OTHER on both FOR and VS sides".into(),
        )),
        (DlaTarget::MaxOther { except }, fixed_b) => {
            let (id_b, label_b) = resolve_dla_target(tokenizer, fixed_b, "VS", vocab_size)?;
            let excluded = build_excluded(id_b, except)?;
            Ok(ContrastivePlan::MaxOtherVsFixed {
                excluded,
                id_b,
                label_b,
            })
        }
        (fixed_a, DlaTarget::MaxOther { except }) => {
            let (id_a, label_a) = resolve_dla_target(tokenizer, fixed_a, "FOR", vocab_size)?;
            let excluded = build_excluded(id_a, except)?;
            Ok(ContrastivePlan::FixedVsMaxOther {
                id_a,
                label_a,
                excluded,
            })
        }
        (fixed_a, fixed_b) => {
            let (id_a, label_a) = resolve_dla_target(tokenizer, fixed_a, "FOR", vocab_size)?;
            let (id_b, label_b) = resolve_dla_target(tokenizer, fixed_b, "VS", vocab_size)?;
            Ok(ContrastivePlan::Fixed {
                id_a,
                label_a,
                id_b,
                label_b,
            })
        }
    }
}

pub(super) fn evaluate_contrastive_pair(
    runtime: &V3Runtime,
    tokenizer: &larql_vindex::tokenizers::Tokenizer,
    ops: &PreparedOperands,
    source: &OperandSource<'_>,
    final_hidden: &[f32],
    plan: &ContrastivePlan,
) -> Result<EvaluatedPair, LqlError> {
    match plan {
        ContrastivePlan::Fixed {
            id_a,
            label_a,
            id_b,
            label_b,
        } => {
            let (logit_a, logit_b) =
                project_two_logits(runtime, ops, source, final_hidden, *id_a, *id_b)?;
            Ok(EvaluatedPair {
                id_a: *id_a,
                label_a: label_a.clone(),
                logit_a,
                id_b: *id_b,
                label_b: label_b.clone(),
                logit_b,
            })
        }
        ContrastivePlan::MaxOtherVsFixed {
            excluded,
            id_b,
            label_b,
        } => {
            let logits = ops
                .head_over_normed(runtime.backend(), final_hidden)
                .map_err(|e| LqlError::exec("LOGIT DIFF MAX_OTHER output head failed", e))?
                .ok_or_else(|| {
                    LqlError::Execution("the component carries no output head".into())
                })?;
            let (best_id, best_logit) = argmax_excluding(&logits, excluded)?;
            let best_label = tokenizer
                .decode(&[best_id], false)
                .unwrap_or_else(|_| format!("<id:{best_id}>"));
            let logit_b = logits[*id_b as usize];
            Ok(EvaluatedPair {
                id_a: best_id,
                label_a: best_label,
                logit_a: best_logit,
                id_b: *id_b,
                label_b: label_b.clone(),
                logit_b,
            })
        }
        ContrastivePlan::FixedVsMaxOther {
            id_a,
            label_a,
            excluded,
        } => {
            let logits = ops
                .head_over_normed(runtime.backend(), final_hidden)
                .map_err(|e| LqlError::exec("LOGIT DIFF MAX_OTHER output head failed", e))?
                .ok_or_else(|| {
                    LqlError::Execution("the component carries no output head".into())
                })?;
            let (best_id, best_logit) = argmax_excluding(&logits, excluded)?;
            let best_label = tokenizer
                .decode(&[best_id], false)
                .unwrap_or_else(|_| format!("<id:{best_id}>"));
            let logit_a = logits[*id_a as usize];
            Ok(EvaluatedPair {
                id_a: *id_a,
                label_a: label_a.clone(),
                logit_a,
                id_b: best_id,
                label_b: best_label,
                logit_b: best_logit,
            })
        }
    }
}

fn argmax_excluding(
    logits: &[f32],
    excluded: &std::collections::HashSet<u32>,
) -> Result<(u32, f32), LqlError> {
    let mut best: Option<(u32, f32)> = None;
    for (idx, &val) in logits.iter().enumerate() {
        let id = idx as u32;
        if excluded.contains(&id) || !val.is_finite() {
            continue;
        }
        if best.is_none_or(|(_, bval)| val > bval) {
            best = Some((id, val));
        }
    }
    best.ok_or_else(|| {
        LqlError::Execution("MAX_OTHER: no eligible vocabulary token left after exclusions".into())
    })
}

pub(super) fn forward_final_hidden(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &PreparedCache,
    weight_key: Option<&PreparedCacheKey>,
    soft_prompt: Option<&SoftPromptState>,
    prompt_ids: &[u32],
) -> Result<Vec<f32>, LqlError> {
    forward_final_hidden_capturing(
        runtime,
        ops,
        prepared_cache,
        weight_key,
        soft_prompt,
        prompt_ids,
        None,
    )
}

pub(super) fn forward_final_hidden_capturing(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &PreparedCache,
    weight_key: Option<&PreparedCacheKey>,
    soft_prompt: Option<&SoftPromptState>,
    prompt_ids: &[u32],
    capture_layer: Option<(usize, &str)>,
) -> Result<Vec<f32>, LqlError> {
    let (hidden, _, _) = forward_final_hidden_capturing_with_tap(
        runtime,
        ops,
        prepared_cache,
        weight_key,
        soft_prompt,
        prompt_ids,
        capture_layer,
        None,
        None,
    )?;
    Ok(hidden)
}

pub(super) type EphemeralLayerTap = (usize, DlaResumeCheckpoint);
pub(super) type ForwardTapOut = (Vec<f32>, Option<EphemeralLayerTap>, Option<Vec<f32>>);

#[allow(clippy::too_many_arguments)]
pub(super) fn forward_final_hidden_capturing_with_tap(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &PreparedCache,
    weight_key: Option<&PreparedCacheKey>,
    soft_prompt: Option<&SoftPromptState>,
    prompt_ids: &[u32],
    capture_layer: Option<(usize, &str)>,
    ephemeral_tap_layer: Option<usize>,
    attn_tap_layer: Option<usize>,
) -> Result<ForwardTapOut, LqlError> {
    let plan = runtime.plan();
    let want_layer = capture_layer.filter(|&(l, fp)| {
        l > 0
            && l <= plan.layers.len()
            && soft_prompt.is_none()
            && prepared_cache
                .get_state_layer_exact(fp, prompt_ids, l)
                .is_none()
    });
    let want_ephemeral =
        ephemeral_tap_layer.filter(|&l| l > 0 && l < plan.layers.len() && soft_prompt.is_none());

    let run_with_taps = |prefix_len: usize,
                         prefix_rows: Option<Vec<Vec<f32>>>,
                         kv: &mut dyn KvState,
                         kv_before_suffix: Option<larql_kv::PrefixContinuation>,
                         do_ephemeral: Option<usize>|
     -> Result<ForwardTapOut, LqlError> {
        let sink_limit = want_layer
            .map(|(l, _)| l)
            .unwrap_or(0)
            .max(do_ephemeral.unwrap_or(0));
        let mut tap_req = BatchTapRequest::default();
        if let Some((l, _)) = want_layer {
            tap_req.layer_inputs.insert(l);
        }
        if let Some(el) = do_ephemeral {
            tap_req.layer_inputs.insert(el);
        }
        if let Some(al) = attn_tap_layer {
            tap_req.attn_weights.insert(al);
        }
        let mut tap_out = BatchTapOutput::default();
        let mut emb_last: Option<Vec<f32>> = None;
        let mut post_attn: Vec<Option<Vec<f32>>> = vec![None; sink_limit];
        let mut post_layer: Vec<Option<Vec<f32>>> = vec![None; sink_limit];
        let mut sink = |event: PlaneEvent| {
            if sink_limit > 0 {
                match event {
                    PlaneEvent::Embedded(plane) => {
                        emb_last = plane_rows(plane, "embedding")?.last().cloned();
                    }
                    PlaneEvent::Layer { index, trace } if index < sink_limit => {
                        post_attn[index] = plane_rows(&trace.post_attention, "post_attention")?
                            .last()
                            .cloned();
                        post_layer[index] =
                            plane_rows(&trace.post_layer, "post_layer")?.last().cloned();
                    }
                    _ => {}
                }
            }
            Ok(())
        };
        let out = if sink_limit > 0 || attn_tap_layer.is_some() {
            prefill_prepared_hidden_resumed(
                plan,
                ops,
                &prompt_ids[prefix_len..],
                runtime.backend(),
                kv,
                None,
                &mut sink,
                Some((&tap_req, &mut tap_out)),
            )
        } else {
            prefill_prepared_hidden(plan, ops, &prompt_ids[prefix_len..], runtime.backend(), kv)
        }
        .map_err(|e| LqlError::exec("LOGIT DIFF forward pass failed", e))?;
        let hidden = extract_final_hidden(out.exit)?;
        let attn_row = attn_tap_layer.and_then(|al| {
            tap_out
                .attn_weights
                .remove(&al)
                .and_then(|mut rows| rows.pop())
        });
        let eph = do_ephemeral.and_then(|el| {
            let rows = tap_out.layer_inputs.get(&el)?;
            if prefix_len == 0 {
                build_ephemeral_ckpt(
                    rows,
                    prompt_ids.len(),
                    emb_last.as_ref(),
                    &post_attn,
                    &post_layer,
                    el,
                )
                .map(|c| (el, DlaResumeCheckpoint::Full(Arc::new(c))))
            } else {
                build_suffix_ephemeral_ckpt(
                    prefix_len,
                    rows,
                    prompt_ids.len(),
                    kv_before_suffix,
                    emb_last.as_ref(),
                    &post_attn,
                    &post_layer,
                    el,
                )
                .map(|c| (el, c))
            }
        });
        if let Some((l, fp)) = want_layer {
            if let Some(new_rows) = tap_out.layer_inputs.remove(&l) {
                prepared_cache.record_state_layer_tap_with_prefix(
                    fp,
                    prompt_ids,
                    l,
                    prefix_len,
                    prefix_rows,
                    new_rows,
                    emb_last,
                    &post_attn[..l],
                    &post_layer[..l],
                );
            }
        }
        Ok((hidden, eph, attn_row))
    };

    if let Some(wkey) = weight_key.filter(|_| prefix_cache::plan_supports_prefix_cache(runtime)) {
        let pkey = PrefixCacheKey {
            weights: wkey.clone(),
            soft_prompt_sha256: soft_prompt.map(|sp| sp.sha256.clone()),
        };
        if want_layer.is_none() && attn_tap_layer.is_none() {
            if let Some(hit) = prepared_cache.prefix().find_exact_hidden(&pkey, prompt_ids) {
                return Ok((hit, None, None));
            }
        }
        let (mut kv, prefix_len, prefix_rows) = prefix_cache::acquire_prefix_state_capturing(
            runtime,
            ops,
            prepared_cache.prefix(),
            &pkey,
            soft_prompt,
            prompt_ids,
            prompt_ids.len().saturating_sub(1),
            want_layer.map(|(l, fp)| (prepared_cache, l, fp)),
        )?;
        let kv_before_suffix = (prefix_len > 0 && want_ephemeral.is_some()).then(|| kv.clone());
        let (hidden, eph, attn_row) = run_with_taps(
            prefix_len,
            prefix_rows,
            &mut kv,
            kv_before_suffix,
            want_ephemeral,
        )?;
        prepared_cache.prefix().record_snapshot_hidden(
            &pkey,
            prompt_ids.to_vec(),
            kv,
            hidden.clone(),
        );
        return Ok((hidden, eph, attn_row));
    }

    let mut kv = v3_continuation(runtime)?.build();
    if let Some(sp) = soft_prompt {
        prefill_prepared_embeds(plan, ops, &sp.embeds, runtime.backend(), &mut *kv)
            .map_err(|e| LqlError::exec("soft-prompt prefix prefill failed", e))?;
    }
    run_with_taps(0, None, &mut *kv, None, want_ephemeral)
}

pub(super) fn forward_final_hidden_resumed(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prompt_ids: &[u32],
    resume_layer: usize,
    layer_rows: &[Vec<f32>],
) -> Result<Vec<f32>, LqlError> {
    let mut kv = v3_continuation(runtime)?.build();
    let resume = ResumePoint {
        next_layer: resume_layer,
        hidden: Plane::Rows(layer_rows.to_vec()),
    };
    let out = prefill_prepared_hidden_resumed(
        runtime.plan(),
        ops,
        prompt_ids,
        runtime.backend(),
        &mut *kv,
        Some(resume),
        &mut |_| Ok(()),
        None,
    )
    .map_err(|e| LqlError::exec("LOGIT DIFF resumed forward pass failed", e))?;
    extract_final_hidden(out.exit)
}

/// Resume from an earlier cached checkpoint `(resume_layer, ckpt)` — stacking batch prefix-trie
/// KV reuse across `resume_layer..num_layers` when `upgrade_capture` is `None`, or tapping and
/// persisting a deeper frozen-prefix checkpoint `(upgrade_layer, upgrade_fp)` when `upgrade_layer
/// > resume_layer`, plus an optional ephemeral layer-input tap for single-pass conditional DLA.
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_final_hidden_resumed_upgrading_with_tap(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &PreparedCache,
    weight_key: Option<&PreparedCacheKey>,
    prompt_ids: &[u32],
    resume_layer: usize,
    ckpt: &BaseLayerCheckpoint,
    upgrade_capture: Option<(usize, &str)>,
    ephemeral_tap_layer: Option<usize>,
    attn_tap_layer: Option<usize>,
) -> Result<ForwardTapOut, LqlError> {
    let plan = runtime.plan();
    let want_upgrade = upgrade_capture.filter(|&(ul, fp)| {
        ul > resume_layer
            && ul <= plan.layers.len()
            && prepared_cache
                .get_state_layer_exact(fp, prompt_ids, ul)
                .is_none()
    });
    let want_ephemeral =
        ephemeral_tap_layer.filter(|&el| el > resume_layer && el < plan.layers.len());
    let want_attn = attn_tap_layer.filter(|&al| al >= resume_layer && al < plan.layers.len());

    let run_resumed_with_taps = |kv: &mut dyn KvState,
                                 prefix_len: usize,
                                 prefix_rows: Option<Vec<Vec<f32>>>,
                                 kv_before_suffix: Option<larql_kv::PrefixContinuation>,
                                 do_upgrade: Option<(usize, &str)>,
                                 do_ephemeral: Option<usize>|
     -> Result<ForwardTapOut, LqlError> {
        let sink_limit = do_upgrade
            .map(|(ul, _)| ul)
            .unwrap_or(0)
            .max(do_ephemeral.unwrap_or(0));
        let mut tap_req = BatchTapRequest::default();
        if let Some((ul, _)) = do_upgrade {
            tap_req.layer_inputs.insert(ul);
        }
        if let Some(el) = do_ephemeral {
            tap_req.layer_inputs.insert(el);
        }
        if let Some(al) = want_attn {
            tap_req.attn_weights.insert(al);
        }
        let mut tap_out = BatchTapOutput::default();
        let mut post_attn: Vec<Option<Vec<f32>>> = vec![None; sink_limit];
        let mut post_layer: Vec<Option<Vec<f32>>> = vec![None; sink_limit];
        if sink_limit > 0
            && ckpt.post_attn_last.len() == resume_layer
            && ckpt.post_layer_last.len() == resume_layer
        {
            for idx in 0..resume_layer.min(sink_limit) {
                post_attn[idx] = Some(ckpt.post_attn_last[idx].clone());
                post_layer[idx] = Some(ckpt.post_layer_last[idx].clone());
            }
        }
        let mut sink = |event: PlaneEvent| {
            if let PlaneEvent::Layer { index, trace } = event {
                if index < sink_limit {
                    post_attn[index] = plane_rows(&trace.post_attention, "post_attention")?
                        .last()
                        .cloned();
                    post_layer[index] =
                        plane_rows(&trace.post_layer, "post_layer")?.last().cloned();
                }
            }
            Ok(())
        };
        let resume = ResumePoint {
            next_layer: resume_layer,
            hidden: Plane::Rows(ckpt.rows[prefix_len..].to_vec()),
        };
        let need_taps = sink_limit > 0 || want_attn.is_some();
        let out = prefill_prepared_hidden_resumed(
            plan,
            ops,
            &prompt_ids[prefix_len..],
            runtime.backend(),
            kv,
            Some(resume),
            &mut sink,
            need_taps.then_some((&tap_req, &mut tap_out)),
        )
        .map_err(|e| LqlError::exec("LOGIT DIFF resumed forward pass failed", e))?;
        let hidden = extract_final_hidden(out.exit)?;
        let attn_row = want_attn.and_then(|al| {
            tap_out
                .attn_weights
                .remove(&al)
                .and_then(|mut rows| rows.pop())
        });
        let eph = do_ephemeral.and_then(|el| {
            let rows = tap_out.layer_inputs.get(&el)?;
            if prefix_len == 0 {
                build_ephemeral_ckpt(
                    rows,
                    prompt_ids.len(),
                    ckpt.emb_last.as_ref(),
                    &post_attn,
                    &post_layer,
                    el,
                )
                .map(|c| (el, DlaResumeCheckpoint::Full(Arc::new(c))))
            } else {
                build_suffix_ephemeral_ckpt(
                    prefix_len,
                    rows,
                    prompt_ids.len(),
                    kv_before_suffix,
                    ckpt.emb_last.as_ref(),
                    &post_attn,
                    &post_layer,
                    el,
                )
                .map(|c| (el, c))
            }
        });
        if let Some((ul, fp)) = do_upgrade {
            if let Some(new_rows) = tap_out.layer_inputs.remove(&ul) {
                prepared_cache.record_state_layer_tap_with_prefix(
                    fp,
                    prompt_ids,
                    ul,
                    prefix_len,
                    prefix_rows,
                    new_rows,
                    ckpt.emb_last.clone(),
                    &post_attn[..ul],
                    &post_layer[..ul],
                );
            }
        }
        Ok((hidden, eph, attn_row))
    };

    if let Some(wkey) = weight_key.filter(|_| prefix_cache::plan_supports_prefix_cache(runtime)) {
        let pkey = PrefixCacheKey {
            weights: wkey.clone(),
            soft_prompt_sha256: None,
        };
        let (mut kv, prefix_len, prefix_rows) = prefix_cache::acquire_resumed_prefix_state(
            runtime,
            ops,
            prepared_cache.prefix(),
            &pkey,
            resume_layer,
            prompt_ids,
            &ckpt.rows,
            prompt_ids.len().saturating_sub(1),
            want_upgrade.map(|(ul, fp)| (prepared_cache, ul, fp)),
        )?;
        let kv_before_suffix = (prefix_len > 0 && want_ephemeral.is_some()).then(|| kv.clone());
        return run_resumed_with_taps(
            &mut kv,
            prefix_len,
            prefix_rows,
            kv_before_suffix,
            want_upgrade,
            want_ephemeral,
        );
    }
    if want_upgrade.is_none() {
        if want_ephemeral.is_some() || want_attn.is_some() {
            let mut kv = v3_continuation(runtime)?.build();
            return run_resumed_with_taps(&mut *kv, 0, None, None, None, want_ephemeral);
        }
        let h = forward_final_hidden_resumed(runtime, ops, prompt_ids, resume_layer, &ckpt.rows)?;
        return Ok((h, None, None));
    }

    let mut kv = v3_continuation(runtime)?.build();
    run_resumed_with_taps(&mut *kv, 0, None, None, want_upgrade, want_ephemeral)
}

fn build_ephemeral_ckpt(
    rows: &[Vec<f32>],
    prompt_len: usize,
    emb_last: Option<&Vec<f32>>,
    post_attn: &[Option<Vec<f32>>],
    post_layer: &[Option<Vec<f32>>],
    layer: usize,
) -> Option<BaseLayerCheckpoint> {
    if rows.len() != prompt_len {
        return None;
    }
    let pa: Vec<Vec<f32>> = post_attn
        .get(..layer)
        .and_then(|s| s.iter().cloned().collect::<Option<Vec<_>>>())
        .unwrap_or_default();
    let pl: Vec<Vec<f32>> = post_layer
        .get(..layer)
        .and_then(|s| s.iter().cloned().collect::<Option<Vec<_>>>())
        .unwrap_or_default();
    Some(BaseLayerCheckpoint {
        rows: rows.to_vec(),
        emb_last: emb_last.cloned(),
        post_attn_last: pa,
        post_layer_last: pl,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_suffix_ephemeral_ckpt(
    prefix_len: usize,
    suffix_rows: &[Vec<f32>],
    prompt_len: usize,
    kv_at_prefix: Option<larql_kv::PrefixContinuation>,
    emb_last: Option<&Vec<f32>>,
    post_attn: &[Option<Vec<f32>>],
    post_layer: &[Option<Vec<f32>>],
    layer: usize,
) -> Option<DlaResumeCheckpoint> {
    let kv = kv_at_prefix?;
    if prefix_len == 0
        || prefix_len >= prompt_len
        || suffix_rows.len() != prompt_len - prefix_len
        || kv.position() != prefix_len
    {
        return None;
    }
    let pa: Vec<Vec<f32>> = post_attn
        .get(..layer)
        .and_then(|s| s.iter().cloned().collect::<Option<Vec<_>>>())
        .unwrap_or_default();
    let pl: Vec<Vec<f32>> = post_layer
        .get(..layer)
        .and_then(|s| s.iter().cloned().collect::<Option<Vec<_>>>())
        .unwrap_or_default();
    Some(DlaResumeCheckpoint::SuffixWithKv {
        prefix_len,
        suffix_rows: suffix_rows.to_vec(),
        kv_at_prefix: Box::new(kv),
        emb_last: emb_last.cloned(),
        post_attn_last: pa,
        post_layer_last: pl,
    })
}

fn extract_final_hidden(state: FinalState) -> Result<Vec<f32>, LqlError> {
    match state {
        FinalState::Hidden(h) => Ok(h),
        other => Err(LqlError::Execution(format!(
            "LOGIT DIFF requires a single-stream hidden exit, got {other:?}"
        ))),
    }
}

pub(super) fn project_two_logits(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    source: &OperandSource<'_>,
    final_hidden: &[f32],
    id_a: u32,
    id_b: u32,
) -> Result<(f32, f32), LqlError> {
    if let Ok(Some(pair)) =
        ops.head_over_normed_for_tokens(runtime.backend(), final_hidden, &[id_a, id_b])
    {
        if pair.len() == 2 {
            return Ok((pair[0], pair[1]));
        }
    }
    let output_op = runtime
        .plan()
        .output
        .as_ref()
        .ok_or_else(|| LqlError::Execution("the component carries no output head".into()))?;
    let vocab = output_op.projection.shape[0];
    let hidden = output_op.projection.shape[1];
    let (row_a, row_b) = load_two_rows(
        source,
        &output_op.projection,
        id_a as usize,
        id_b as usize,
        vocab,
        hidden,
    )
    .map_err(|e| LqlError::exec("LOGIT DIFF failed to read output head rows", e))?;
    let mult = output_op.multiplier.unwrap_or(1.0);
    let apply = |raw: f64| -> f32 {
        let scaled = (raw * mult) as f32;
        match output_op.softcapping {
            Some(cap) if cap > 0.0 => cap * (scaled / cap).tanh(),
            _ => scaled,
        }
    };
    Ok((
        apply(dot_f64(&row_a, final_hidden)),
        apply(dot_f64(&row_b, final_hidden)),
    ))
}
