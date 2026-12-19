//! Contrastive target planning, forward hidden-state execution (with frozen-prefix
//! layer-checkpoint capture/resume), and 2-row output-head projection shared by
//! `logit_diff` and `logit_diff_multi`.

use larql_inference::vindex3::PlaneEvent;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_embeds, prefill_prepared_hidden, prefill_prepared_hidden_resumed,
    BatchTapOutput, BatchTapRequest, FinalState, Plane, ResumePoint,
};

use super::dla_math::{dot_f64, load_two_rows, plane_rows, resolve_dla_target};
use super::{
    prefix_cache, v3_continuation, BaseLayerCheckpoint, PrefixCacheKey, PreparedCache,
    PreparedCacheKey, SoftPromptState, V3Runtime,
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
    let plan = runtime.plan();
    let want_layer = capture_layer.filter(|&(l, fp)| {
        l > 0
            && l <= plan.layers.len()
            && soft_prompt.is_none()
            && prepared_cache
                .get_state_layer_exact(fp, prompt_ids, l)
                .is_none()
    });
    let mut tap_req = BatchTapRequest::default();
    if let Some((l, _)) = want_layer {
        tap_req.layer_inputs.insert(l);
    }
    let mut tap_out = BatchTapOutput::default();
    let mut emb_last: Option<Vec<f32>> = None;
    let mut post_attn: Vec<Option<Vec<f32>>> = if let Some((l, _)) = want_layer {
        vec![None; l]
    } else {
        Vec::new()
    };
    let mut post_layer: Vec<Option<Vec<f32>>> = if let Some((l, _)) = want_layer {
        vec![None; l]
    } else {
        Vec::new()
    };
    let mut sink = |event: PlaneEvent| {
        if let Some((limit, _)) = want_layer {
            match event {
                PlaneEvent::Embedded(plane) => {
                    emb_last = plane_rows(plane, "embedding")?.last().cloned();
                }
                PlaneEvent::Layer { index, trace } if index < limit => {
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

    let record_checkpoint = |prefix_len: usize,
                             tap_out: &mut BatchTapOutput,
                             emb_last: Option<Vec<f32>>,
                             post_attn: &[Option<Vec<f32>>],
                             post_layer: &[Option<Vec<f32>>]| {
        if let Some((l, fp)) = want_layer {
            if let Some(new_rows) = tap_out.layer_inputs.remove(&l) {
                prepared_cache.record_state_layer_tap(
                    fp, prompt_ids, l, prefix_len, new_rows, emb_last, post_attn, post_layer,
                );
            }
        }
    };

    if let Some(wkey) = weight_key.filter(|_| prefix_cache::plan_supports_prefix_cache(runtime)) {
        let pkey = PrefixCacheKey {
            weights: wkey.clone(),
            soft_prompt_sha256: soft_prompt.map(|sp| sp.sha256.clone()),
        };
        if want_layer.is_none() {
            if let Some(hit) = prepared_cache.prefix().find_exact_hidden(&pkey, prompt_ids) {
                return Ok(hit);
            }
        }
        let (mut kv, prefix_len) = prefix_cache::acquire_prefix_state_capturing(
            runtime,
            ops,
            prepared_cache.prefix(),
            &pkey,
            soft_prompt,
            prompt_ids,
            prompt_ids.len().saturating_sub(1),
            want_layer.map(|(l, fp)| (prepared_cache, l, fp)),
        )?;
        let out = if want_layer.is_some() {
            prefill_prepared_hidden_resumed(
                plan,
                ops,
                &prompt_ids[prefix_len..],
                runtime.backend(),
                &mut kv,
                None,
                &mut sink,
                Some((&tap_req, &mut tap_out)),
            )
        } else {
            prefill_prepared_hidden(
                plan,
                ops,
                &prompt_ids[prefix_len..],
                runtime.backend(),
                &mut kv,
            )
        }
        .map_err(|e| LqlError::exec("LOGIT DIFF forward pass failed", e))?;
        let hidden = extract_final_hidden(out.exit)?;
        record_checkpoint(prefix_len, &mut tap_out, emb_last, &post_attn, &post_layer);
        prepared_cache.prefix().record_snapshot_hidden(
            &pkey,
            prompt_ids.to_vec(),
            kv,
            hidden.clone(),
        );
        return Ok(hidden);
    }

    let mut kv = v3_continuation(runtime)?.build();
    if let Some(sp) = soft_prompt {
        prefill_prepared_embeds(plan, ops, &sp.embeds, runtime.backend(), &mut *kv)
            .map_err(|e| LqlError::exec("soft-prompt prefix prefill failed", e))?;
    }
    let out = if want_layer.is_some() {
        prefill_prepared_hidden_resumed(
            plan,
            ops,
            prompt_ids,
            runtime.backend(),
            &mut *kv,
            None,
            &mut sink,
            Some((&tap_req, &mut tap_out)),
        )
    } else {
        prefill_prepared_hidden(plan, ops, prompt_ids, runtime.backend(), &mut *kv)
    }
    .map_err(|e| LqlError::exec("LOGIT DIFF forward pass failed", e))?;
    record_checkpoint(0, &mut tap_out, emb_last, &post_attn, &post_layer);
    extract_final_hidden(out.exit)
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
/// > resume_layer`.
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_final_hidden_resumed_upgrading(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &PreparedCache,
    weight_key: Option<&PreparedCacheKey>,
    prompt_ids: &[u32],
    resume_layer: usize,
    ckpt: &BaseLayerCheckpoint,
    upgrade_capture: Option<(usize, &str)>,
) -> Result<Vec<f32>, LqlError> {
    let plan = runtime.plan();
    let want_upgrade = upgrade_capture.filter(|&(ul, fp)| {
        ul > resume_layer
            && ul <= plan.layers.len()
            && prepared_cache
                .get_state_layer_exact(fp, prompt_ids, ul)
                .is_none()
    });
    let Some((ul, fp)) = want_upgrade else {
        if let Some(wkey) = weight_key.filter(|_| prefix_cache::plan_supports_prefix_cache(runtime))
        {
            let pkey = PrefixCacheKey {
                weights: wkey.clone(),
                soft_prompt_sha256: None,
            };
            let (mut kv, prefix_len) = prefix_cache::acquire_resumed_prefix_state(
                runtime,
                ops,
                prepared_cache.prefix(),
                &pkey,
                resume_layer,
                prompt_ids,
                &ckpt.rows,
                prompt_ids.len().saturating_sub(1),
            )?;
            let resume = ResumePoint {
                next_layer: resume_layer,
                hidden: Plane::Rows(ckpt.rows[prefix_len..].to_vec()),
            };
            let out = prefill_prepared_hidden_resumed(
                plan,
                ops,
                &prompt_ids[prefix_len..],
                runtime.backend(),
                &mut kv,
                Some(resume),
                &mut |_| Ok(()),
                None,
            )
            .map_err(|e| LqlError::exec("LOGIT DIFF resumed forward pass failed", e))?;
            return extract_final_hidden(out.exit);
        }
        return forward_final_hidden_resumed(runtime, ops, prompt_ids, resume_layer, &ckpt.rows);
    };

    let mut tap_req = BatchTapRequest::default();
    tap_req.layer_inputs.insert(ul);
    let mut tap_out = BatchTapOutput::default();
    let mut post_attn: Vec<Option<Vec<f32>>> = vec![None; ul];
    let mut post_layer: Vec<Option<Vec<f32>>> = vec![None; ul];
    if ckpt.post_attn_last.len() == resume_layer && ckpt.post_layer_last.len() == resume_layer {
        for idx in 0..resume_layer {
            post_attn[idx] = Some(ckpt.post_attn_last[idx].clone());
            post_layer[idx] = Some(ckpt.post_layer_last[idx].clone());
        }
    }
    let mut sink = |event: PlaneEvent| {
        if let PlaneEvent::Layer { index, trace } = event {
            if index < ul {
                post_attn[index] = plane_rows(&trace.post_attention, "post_attention")?
                    .last()
                    .cloned();
                post_layer[index] = plane_rows(&trace.post_layer, "post_layer")?.last().cloned();
            }
        }
        Ok(())
    };
    let mut kv = v3_continuation(runtime)?.build();
    let resume = ResumePoint {
        next_layer: resume_layer,
        hidden: Plane::Rows(ckpt.rows.clone()),
    };
    let out = prefill_prepared_hidden_resumed(
        plan,
        ops,
        prompt_ids,
        runtime.backend(),
        &mut *kv,
        Some(resume),
        &mut sink,
        Some((&tap_req, &mut tap_out)),
    )
    .map_err(|e| LqlError::exec("LOGIT DIFF resumed forward pass failed", e))?;
    if let Some(new_rows) = tap_out.layer_inputs.remove(&ul) {
        prepared_cache.record_state_layer_tap(
            fp,
            prompt_ids,
            ul,
            0,
            new_rows,
            ckpt.emb_last.clone(),
            &post_attn,
            &post_layer,
        );
    }
    extract_final_hidden(out.exit)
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
