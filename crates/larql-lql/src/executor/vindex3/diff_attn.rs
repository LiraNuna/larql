//! Per-head attention-weight diff (`diff_attn`) between Reference (untouched Base or active
//! `Ref` overlay) and the active Candidate (weight overlay, LoRA, blend, or soft prompt).
//!
//! Pinpoints the exact key token positions where a head's attention distribution shifted
//! (e.g. explaining why a head's `act_term` changed in `diff_dla`), reusing persistent
//! `--base-cache` / `--ref-cache` Reference attention rows, cached frozen-prefix layer
//! checkpoints (`get_prefix_layer_at_most`), and batch prefix-trie KV snapshots.

use larql_inference::vindex3::PlaneEvent;
use larql_vindex::format::vindex3::opplan::exec::controls::with_sim_bf16_residual;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_embeds, prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest,
    Plane, ResumePoint,
};
use larql_vindex::tokenizers::Tokenizer;

pub(super) use super::diff_attn_report::{
    build_diff_attn_report, validate_attn_spec, ValidatedAttnSpec,
};
pub use super::diff_attn_report::{
    AttnKeySpan, AttnPositionDiff, AttnSpanMass, AttnSpanProbeSpec, DiffAttnHeadReport,
    DiffAttnReport,
};
use super::ref_overlay::{
    best_cand_resume_dirty_layer, first_dirty_layer_between, resolve_diff_ref, DiffRefState,
};
use super::{
    encode_raw_prompt, prefix_cache, prepared_operands_for_session, v3_continuation,
    PrefixCacheKey, PreparedCache, PreparedCacheKey, V3Runtime,
};
use crate::error::LqlError;
use crate::executor::Session;

type RefAttnOut = (Vec<f32>, Option<Vec<Vec<f32>>>, Option<usize>);

/// Prefix-exact fingerprint for attention weights at `layer` (depends ONLY on layers `0..=layer`).
/// Sharing this key lets `L23`-only surgery sweeps reuse `L22` attention rows at 0ms!
pub(super) fn attn_prefix_fp(
    plan: &larql_vindex::format::vindex3::opplan::ComponentOpPlan,
    key: Option<&PreparedCacheKey>,
    soft_prompt: Option<&super::SoftPromptState>,
    layer: usize,
) -> Option<String> {
    super::disk_cache::prefix_state_fingerprint(plan, key, soft_prompt, layer + 1)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_ref_attn_row(
    runtime: &V3Runtime,
    prepared_cache: &PreparedCache,
    ref_state: &DiffRefState,
    prompt_ids: &[u32],
    spec: &ValidatedAttnSpec,
    capture_layer: Option<(usize, &str)>,
) -> Result<RefAttnOut, LqlError> {
    let plan = runtime.plan();
    let ref_attn_fp = attn_prefix_fp(plan, Some(&ref_state.key), None, spec.layer)
        .unwrap_or_else(|| ref_state.state_fp.clone());
    let expected_len = spec.num_q_heads * prompt_ids.len();
    if capture_layer.is_none() {
        if let Some(hit) = prepared_cache
            .get_state_attn_row(&ref_attn_fp, prompt_ids, spec.layer, spec.query_pos)
            .filter(|w| w.len() == expected_len)
        {
            return Ok((hit, None, None));
        }
    }
    let max_resume = capture_layer.map_or(spec.layer, |(cl, _)| cl.min(spec.layer));
    let cached = prepared_cache.get_prefix_layer_at_most(
        plan,
        Some(&ref_state.key),
        None,
        prompt_ids,
        max_resume,
    );
    let (resume_opt, used_l) = match &cached {
        Some((cl, ckpt)) => (Some((*cl, ckpt.rows.as_slice())), Some(*cl)),
        None => (None, None),
    };
    let fallback_cap = (capture_layer.is_none() && used_l.is_none() && spec.layer > 0).then(|| {
        let pfp = super::disk_cache::prefix_state_fingerprint(
            plan,
            Some(&ref_state.key),
            None,
            spec.layer,
        )
        .unwrap_or_else(|| ref_state.state_fp.clone());
        (spec.layer, pfp)
    });
    let want_cap = capture_layer
        .filter(|&(cl, _)| used_l.is_none_or(|ul| ul < cl))
        .or_else(|| fallback_cap.as_ref().map(|(cl, fp)| (*cl, fp.as_str())));
    let (row, cap_rows) = forward_attn_weights(
        runtime,
        &ref_state.ops,
        prepared_cache,
        Some(&ref_state.key),
        prompt_ids,
        spec.layer,
        spec.query_pos,
        None,
        resume_opt,
        want_cap.map(|(cl, _)| cl),
        want_cap.map(|(_, fp)| (prepared_cache, fp)),
    )?;
    prepared_cache.put_state_attn_row(
        &ref_attn_fp,
        prompt_ids.to_vec(),
        spec.layer,
        spec.query_pos,
        row.clone(),
    );
    Ok((row, capture_layer.and(cap_rows), used_l))
}

/// Finalize a fused [`AttnSpanProbeSpec`] attached to `logit_diff` / `diff_logit_diff`:
/// resolves `Ref` attention weights from `--base-cache` / `--ref-cache` (computing once on miss),
/// pairs them with the Stage-1 tapped Candidate weights (or `Ref` when provably identical through
/// `spec.layer`), and constructs the exact [`DiffAttnReport`].
#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_fused_attn(
    runtime: &V3Runtime,
    tokenizer: &Tokenizer,
    prepared_cache: &PreparedCache,
    ref_state: &DiffRefState,
    cand_ops: &PreparedOperands,
    cand_overrides: Option<&larql_inference::vindex3::OperandOverrides>,
    cand_key: Option<&PreparedCacheKey>,
    cand_attn_fp: Option<&str>,
    soft_prompt: Option<&super::SoftPromptState>,
    prompt_ids: &[u32],
    spec: &ValidatedAttnSpec,
    spans: &[AttnKeySpan],
    cand_attn_row: Option<Vec<f32>>,
    cand_attn_from_cache: bool,
    stage1_resume_layer: Option<usize>,
    elapsed_ms: f64,
) -> Result<DiffAttnReport, LqlError> {
    let plan = runtime.plan();
    let sp_len = soft_prompt.map_or(0, |sp| sp.embeds.len());
    let expected_cand_len = spec.num_q_heads * (sp_len + prompt_ids.len());
    let ref_attn_fp = attn_prefix_fp(plan, Some(&ref_state.key), None, spec.layer)
        .unwrap_or_else(|| ref_state.state_fp.clone());
    let cand_same_up_to_layer = soft_prompt.is_none()
        && (cand_attn_fp == Some(ref_attn_fp.as_str())
            || first_dirty_layer_between(runtime, cand_ops, cand_overrides, cand_key, ref_state)
                .is_some_and(|dl| dl > spec.layer));

    let (ref_row, ref_used_l) = if cand_same_up_to_layer {
        if let Some(cw) = cand_attn_row
            .as_ref()
            .filter(|w| w.len() == expected_cand_len)
        {
            if !cand_attn_from_cache {
                prepared_cache.put_state_attn_row(
                    &ref_attn_fp,
                    prompt_ids.to_vec(),
                    spec.layer,
                    spec.query_pos,
                    cw.clone(),
                );
            }
            (
                cw.clone(),
                (!cand_attn_from_cache)
                    .then_some(stage1_resume_layer)
                    .flatten(),
            )
        } else {
            let (r, _, ul) =
                resolve_ref_attn_row(runtime, prepared_cache, ref_state, prompt_ids, spec, None)?;
            (r, ul)
        }
    } else {
        let (r, _, ul) =
            resolve_ref_attn_row(runtime, prepared_cache, ref_state, prompt_ids, spec, None)?;
        (r, ul)
    };

    let (cand_row, attn_resume_layer) = if let Some(cw) =
        cand_attn_row.filter(|w| w.len() == expected_cand_len)
    {
        if !cand_attn_from_cache {
            if let Some(fp) = cand_attn_fp {
                if !cand_same_up_to_layer || fp != ref_attn_fp.as_str() {
                    prepared_cache.put_state_attn_row(
                        fp,
                        prompt_ids.to_vec(),
                        spec.layer,
                        spec.query_pos,
                        cw.clone(),
                    );
                }
            }
        }
        let used = (!cand_attn_from_cache)
            .then_some(stage1_resume_layer)
            .flatten();
        (cw, used)
    } else if cand_same_up_to_layer {
        (ref_row.clone(), ref_used_l)
    } else {
        let cached_layer = soft_prompt.is_none().then(|| {
            prepared_cache.get_prefix_layer_at_most(plan, cand_key, None, prompt_ids, spec.layer)
        });
        let resume_buf = cached_layer.flatten();
        let used_l = resume_buf.as_ref().map(|(l, _)| *l);
        let (cw, _) = forward_attn_weights(
            runtime,
            cand_ops,
            prepared_cache,
            cand_key,
            prompt_ids,
            spec.layer,
            spec.query_pos,
            soft_prompt.map(|sp| sp.embeds.as_slice()),
            resume_buf.as_ref().map(|(l, ck)| (*l, ck.rows.as_slice())),
            None,
            None,
        )?;
        if let Some(fp) = cand_attn_fp {
            prepared_cache.put_state_attn_row(
                fp,
                prompt_ids.to_vec(),
                spec.layer,
                spec.query_pos,
                cw.clone(),
            );
        }
        (cw, used_l)
    };

    build_diff_attn_report(
        tokenizer,
        prompt_ids.to_vec(),
        spec,
        spans,
        sp_len,
        &ref_row,
        &cand_row,
        ref_state.ref_source.clone(),
        attn_resume_layer,
        elapsed_ms,
    )
}

impl Session {
    /// Diff per-head softmax attention weights at `(layer, query_pos)` between Reference (Base or
    /// mounted `Ref` overlay) and the active Candidate (weight overlay / LoRA / blend / soft prompt).
    pub fn diff_attn(
        &self,
        prompt: &str,
        layer: usize,
        heads: Option<&[usize]>,
        query_pos: Option<isize>,
        top_k: usize,
    ) -> Result<DiffAttnReport, LqlError> {
        self.diff_attn_with_spans(prompt, layer, heads, query_pos, top_k, &[])
    }

    /// Diff per-head softmax attention weights at `(layer, query_pos)`, additionally summing
    /// exact Reference vs Candidate attention mass across each named key-position [`AttnKeySpan`].
    pub fn diff_attn_with_spans(
        &self,
        prompt: &str,
        layer: usize,
        heads: Option<&[usize]>,
        query_pos: Option<isize>,
        top_k: usize,
        spans: &[AttnKeySpan],
    ) -> Result<DiffAttnReport, LqlError> {
        self.v3_read_only_raw("DIFF ATTN")?
            .diff_attn_with_spans(prompt, layer, heads, query_pos, top_k, spans)
    }
}

impl super::V3ReadOnlyView<'_> {
    /// Thread-safe (`Sync`) per-head softmax attention diff over a read-only VINDEX3 view.
    pub fn diff_attn_with_spans(
        &self,
        prompt: &str,
        layer: usize,
        heads: Option<&[usize]>,
        query_pos: Option<isize>,
        top_k: usize,
        spans: &[AttnKeySpan],
    ) -> Result<DiffAttnReport, LqlError> {
        let (runtime, tokenizer, overlay, bos_token, prepared_cache) = (
            self.runtime,
            self.tokenizer,
            self.overlay,
            self.bos_token,
            self.prepared_cache,
        );
        let prompt_ids = encode_raw_prompt(tokenizer, prompt, bos_token)?;
        let spec = validate_attn_spec(
            runtime,
            prompt_ids.len(),
            layer,
            heads,
            query_pos,
            top_k,
            spans,
        )?;
        let seq_len = prompt_ids.len();

        let start = std::time::Instant::now();
        with_sim_bf16_residual(self.sim_bf16, || {
            let ref_state = resolve_diff_ref(runtime, prepared_cache)?;
            let (cand_ops, cand_overrides, cand_key) =
                prepared_operands_for_session(runtime, overlay, prepared_cache)?;
            let soft_prompt = prepared_cache.soft_prompt();
            let sp_len = soft_prompt.as_ref().map_or(0, |sp| sp.embeds.len());

            let dirty_layer = if soft_prompt.is_some() {
                None
            } else {
                first_dirty_layer_between(
                    runtime,
                    &cand_ops,
                    cand_overrides.as_ref(),
                    cand_key.as_ref(),
                    &ref_state,
                )
            };

            let plan = runtime.plan();
            let ref_attn_fp = attn_prefix_fp(plan, Some(&ref_state.key), None, layer)
                .unwrap_or_else(|| ref_state.state_fp.clone());
            let cand_attn_fp =
                attn_prefix_fp(plan, cand_key.as_ref(), soft_prompt.as_deref(), layer);
            let same_as_ref =
                soft_prompt.is_none() && cand_attn_fp.as_deref() == Some(ref_attn_fp.as_str());
            let expected_ref_len = spec.num_q_heads * seq_len;
            let expected_cand_len = spec.num_q_heads * (sp_len + seq_len);
            let cand_dirty_layer = if soft_prompt.is_some() {
                None
            } else {
                best_cand_resume_dirty_layer(
                    runtime,
                    prepared_cache,
                    &cand_ops,
                    cand_overrides.as_ref(),
                    cand_key.as_ref(),
                    &ref_state,
                )
            };

            let (ref_row, cand_row, resume_layer) = if same_as_ref
                || (soft_prompt.is_none() && dirty_layer.is_some_and(|l| l > layer))
            {
                let (row, _, used_l) = resolve_ref_attn_row(
                    runtime,
                    prepared_cache,
                    &ref_state,
                    &prompt_ids,
                    &spec,
                    None,
                )?;
                (row.clone(), row, used_l)
            } else if let Some(rl) = dirty_layer.filter(|&l| l <= layer && soft_prompt.is_none()) {
                let rl_pfp = super::disk_cache::prefix_state_fingerprint(
                    plan,
                    Some(&ref_state.key),
                    None,
                    rl,
                )
                .unwrap_or_else(|| ref_state.state_fp.clone());

                let cached_ref = prepared_cache
                    .get_state_attn_row(&ref_attn_fp, &prompt_ids, layer, spec.query_pos)
                    .filter(|w| w.len() == expected_ref_len);
                let cached_cand = cand_attn_fp
                    .as_deref()
                    .and_then(|fp| {
                        prepared_cache.get_state_attn_row(fp, &prompt_ids, layer, spec.query_pos)
                    })
                    .filter(|w| w.len() == expected_cand_len);

                let (ref_w, captured_rl, ref_used_l) = if let Some(rw) = cached_ref {
                    (rw, None, None)
                } else {
                    resolve_ref_attn_row(
                        runtime,
                        prepared_cache,
                        &ref_state,
                        &prompt_ids,
                        &spec,
                        Some((rl, rl_pfp.as_str())),
                    )?
                };

                let deeper_cand_ckpt = cand_dirty_layer
                    .map(|cd| cd.min(layer))
                    .filter(|&cd| cd > rl)
                    .and_then(|cd| {
                        prepared_cache.get_prefix_layer_at_most(
                            plan,
                            cand_key.as_ref(),
                            None,
                            &prompt_ids,
                            cd,
                        )
                    });

                let (cand_w, used_l) = if let Some(cw) = cached_cand {
                    (cw, ref_used_l)
                } else if let Some((cl, ckpt)) = deeper_cand_ckpt {
                    let (cw, _) = forward_attn_weights(
                        runtime,
                        &cand_ops,
                        prepared_cache,
                        cand_key.as_ref(),
                        &prompt_ids,
                        layer,
                        spec.query_pos,
                        None,
                        Some((cl, ckpt.rows.as_slice())),
                        None,
                        None,
                    )?;
                    if let Some(fp) = cand_attn_fp.as_deref() {
                        prepared_cache.put_state_attn_row(
                            fp,
                            prompt_ids.clone(),
                            layer,
                            spec.query_pos,
                            cw.clone(),
                        );
                    }
                    (cw, Some(cl))
                } else if let Some(rows) = captured_rl {
                    let (cw, _) = forward_attn_weights(
                        runtime,
                        &cand_ops,
                        prepared_cache,
                        cand_key.as_ref(),
                        &prompt_ids,
                        layer,
                        spec.query_pos,
                        None,
                        Some((rl, rows.as_slice())),
                        None,
                        None,
                    )?;
                    if let Some(fp) = cand_attn_fp.as_deref() {
                        prepared_cache.put_state_attn_row(
                            fp,
                            prompt_ids.clone(),
                            layer,
                            spec.query_pos,
                            cw.clone(),
                        );
                    }
                    (cw, Some(rl))
                } else if let Some((cl, ckpt)) = prepared_cache.get_prefix_layer_at_most(
                    plan,
                    Some(&ref_state.key),
                    None,
                    &prompt_ids,
                    rl,
                ) {
                    let (cw, _) = forward_attn_weights(
                        runtime,
                        &cand_ops,
                        prepared_cache,
                        cand_key.as_ref(),
                        &prompt_ids,
                        layer,
                        spec.query_pos,
                        None,
                        Some((cl, ckpt.rows.as_slice())),
                        None,
                        None,
                    )?;
                    if let Some(fp) = cand_attn_fp.as_deref() {
                        prepared_cache.put_state_attn_row(
                            fp,
                            prompt_ids.clone(),
                            layer,
                            spec.query_pos,
                            cw.clone(),
                        );
                    }
                    (cw, Some(cl))
                } else {
                    let (cw, _) = forward_attn_weights(
                        runtime,
                        &cand_ops,
                        prepared_cache,
                        cand_key.as_ref(),
                        &prompt_ids,
                        layer,
                        spec.query_pos,
                        None,
                        None,
                        Some(rl),
                        Some((prepared_cache, rl_pfp.as_str())),
                    )?;
                    if let Some(fp) = cand_attn_fp.as_deref() {
                        prepared_cache.put_state_attn_row(
                            fp,
                            prompt_ids.clone(),
                            layer,
                            spec.query_pos,
                            cw.clone(),
                        );
                    }
                    (cw, None)
                };
                (ref_w, cand_w, used_l)
            } else {
                let (ref_w, _, _) = resolve_ref_attn_row(
                    runtime,
                    prepared_cache,
                    &ref_state,
                    &prompt_ids,
                    &spec,
                    None,
                )?;
                let cached_cand = cand_attn_fp
                    .as_deref()
                    .and_then(|fp| {
                        prepared_cache.get_state_attn_row(fp, &prompt_ids, layer, spec.query_pos)
                    })
                    .filter(|w| w.len() == expected_cand_len);
                let cand_w = if let Some(cw) = cached_cand {
                    cw
                } else {
                    let (cw, _) = forward_attn_weights(
                        runtime,
                        &cand_ops,
                        prepared_cache,
                        cand_key.as_ref(),
                        &prompt_ids,
                        layer,
                        spec.query_pos,
                        soft_prompt.as_deref().map(|sp| sp.embeds.as_slice()),
                        None,
                        None,
                        None,
                    )?;
                    if let Some(fp) = cand_attn_fp.as_deref() {
                        prepared_cache.put_state_attn_row(
                            fp,
                            prompt_ids.clone(),
                            layer,
                            spec.query_pos,
                            cw.clone(),
                        );
                    }
                    cw
                };
                (ref_w, cand_w, None)
            };

            build_diff_attn_report(
                tokenizer,
                prompt_ids,
                &spec,
                spans,
                sp_len,
                &ref_row,
                &cand_row,
                ref_state.ref_source,
                resume_layer,
                start.elapsed().as_secs_f64() * 1000.0,
            )
        })
    }
}

type AttnForwardOut = (Vec<f32>, Option<Vec<Vec<f32>>>);

#[allow(clippy::too_many_arguments)]
fn forward_attn_weights(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &PreparedCache,
    weight_key: Option<&PreparedCacheKey>,
    prompt_ids: &[u32],
    target_layer: usize,
    query_pos: usize,
    soft_prompt_embeds: Option<&[Vec<f32>]>,
    resume: Option<(usize, &[Vec<f32>])>,
    capture_layer: Option<usize>,
    warm_cache: Option<(&PreparedCache, &str)>,
) -> Result<AttnForwardOut, LqlError> {
    let plan = runtime.plan();

    // Fast path: when querying the final token with a layer-resumed checkpoint and no capture
    // tap, ride the session's prefix-trie KV snapshot so sibling prompts skip shared prefixes!
    if query_pos + 1 == prompt_ids.len()
        && soft_prompt_embeds.is_none()
        && capture_layer.is_none()
        && prefix_cache::plan_supports_prefix_cache(runtime)
    {
        if let (Some((rl, rows)), Some(wkey)) = (resume, weight_key) {
            let pkey = PrefixCacheKey {
                weights: wkey.clone(),
                soft_prompt_sha256: None,
            };
            let (mut kv, prefix_len, _) = prefix_cache::acquire_resumed_prefix_state(
                runtime,
                ops,
                prepared_cache.prefix(),
                &pkey,
                rl,
                prompt_ids,
                rows,
                prompt_ids.len().saturating_sub(1),
                None,
            )?;
            let mut tap_req = BatchTapRequest::default();
            tap_req.attn_weights.insert(target_layer);
            let mut tap_out = BatchTapOutput::default();
            let resume_pt = ResumePoint {
                next_layer: rl,
                hidden: Plane::Rows(rows[prefix_len..].to_vec()),
            };
            prefill_prepared_hidden_resumed(
                plan,
                ops,
                &prompt_ids[prefix_len..],
                runtime.backend(),
                &mut kv,
                Some(resume_pt),
                &mut |_| Ok(()),
                Some((&tap_req, &mut tap_out)),
            )
            .map_err(|e| LqlError::exec("diff_attn prefix-resumed forward pass failed", e))?;
            let row = tap_out
                .attn_weights
                .remove(&target_layer)
                .and_then(|mut w| w.pop())
                .ok_or_else(|| {
                    LqlError::Execution(format!(
                        "diff_attn: attention weights tap missing for layer {target_layer}"
                    ))
                })?;
            return Ok((row, None));
        }
    }

    let mut kv = v3_continuation(runtime)?.build();
    if let Some(embeds) = soft_prompt_embeds {
        prefill_prepared_embeds(plan, ops, embeds, runtime.backend(), &mut *kv)
            .map_err(|e| LqlError::exec("diff_attn soft-prompt prefix prefill failed", e))?;
    }

    let mut tap_req = BatchTapRequest::default();
    tap_req.attn_weights.insert(target_layer);
    if let Some(cl) = capture_layer {
        tap_req.layer_inputs.insert(cl);
    }
    let mut tap_out = BatchTapOutput::default();

    let want_warm = warm_cache.is_some() && resume.is_none() && capture_layer.is_some();
    let cap_l = capture_layer.unwrap_or(0);
    let mut emb_last: Option<Vec<f32>> = None;
    let mut post_attn: Vec<Option<Vec<f32>>> = vec![None; if want_warm { cap_l } else { 0 }];
    let mut post_layer: Vec<Option<Vec<f32>>> = vec![None; if want_warm { cap_l } else { 0 }];

    let mut sink = |event: PlaneEvent| {
        if want_warm {
            match event {
                PlaneEvent::Embedded(Plane::Rows(rows)) => {
                    emb_last = rows.last().cloned();
                }
                PlaneEvent::Layer { index, trace } if index < cap_l => {
                    if let Plane::Rows(rows) = &trace.post_attention {
                        post_attn[index] = rows.last().cloned();
                    }
                    if let Plane::Rows(rows) = &trace.post_layer {
                        post_layer[index] = rows.last().cloned();
                    }
                }
                _ => {}
            }
        }
        Ok(())
    };

    let resume_pt = resume.map(|(l, rows)| ResumePoint {
        next_layer: l,
        hidden: Plane::Rows(rows.to_vec()),
    });

    prefill_prepared_hidden_resumed(
        plan,
        ops,
        prompt_ids,
        runtime.backend(),
        &mut *kv,
        resume_pt,
        &mut sink,
        Some((&tap_req, &mut tap_out)),
    )
    .map_err(|e| LqlError::exec("diff_attn forward pass failed", e))?;

    let captured_rows = capture_layer.and_then(|cl| tap_out.layer_inputs.remove(&cl));
    if let (Some((cache, fp)), Some(cl), Some(rows)) = (warm_cache, capture_layer, &captured_rows) {
        if resume.is_none() {
            cache.record_state_layer_tap(
                fp,
                prompt_ids,
                cl,
                0,
                rows.clone(),
                emb_last,
                &post_attn,
                &post_layer,
            );
        }
    }

    let layer_weights = tap_out.attn_weights.remove(&target_layer).ok_or_else(|| {
        LqlError::Execution(format!(
            "diff_attn: attention weights tap missing for layer {target_layer}"
        ))
    })?;
    let row = layer_weights.get(query_pos).cloned().ok_or_else(|| {
        LqlError::Execution(format!(
            "diff_attn: query_pos {query_pos} missing from layer {target_layer} weights (len {})",
            layer_weights.len()
        ))
    })?;
    Ok((row, captured_rows))
}
