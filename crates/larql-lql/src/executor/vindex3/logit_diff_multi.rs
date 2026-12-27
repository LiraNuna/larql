//! Multi-target (`pairs`) and multi-position (`positions`) `LOGIT DIFF` / `DIFF LOGIT DIFF`
//! scoring many `(for, vs)` pairs across many sequence positions in ONE single prefill pass.

use larql_inference::vindex3::PlaneEvent;
use larql_vindex::format::vindex3::opplan::exec::controls::with_sim_bf16_residual;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_embeds, prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest,
    Plane, ResumePoint,
};
use serde::Serialize;

use super::dla_math::plane_rows;
use super::logit_diff::{
    evaluate_contrastive_pair, forward_final_hidden, forward_final_hidden_capturing,
    forward_final_hidden_resumed, plan_contrastive_targets, ContrastivePlan,
};
use super::ref_overlay::{
    best_cand_resume_dirty_layer, best_plain_dirty_layer, first_dirty_layer_between,
    resolve_diff_ref,
};
use super::{
    encode_raw_prompt, prepared_operands_for_session, v3_continuation, PreparedCache,
    PreparedCacheKey, SoftPromptState, V3Runtime,
};
use crate::ast::DlaTarget;
use crate::error::LqlError;
use crate::executor::Session;

/// One `(position, pair)` score entry in [`MultiLogitDiffReport`].
#[derive(Debug, Clone, Serialize)]
pub struct MultiLogitDiffEntry {
    pub position: usize,
    pub pair_index: usize,
    pub target_a: String,
    pub token_id_a: u32,
    pub logit_a: f32,
    pub target_b: String,
    pub token_id_b: u32,
    pub logit_b: f32,
    pub logit_diff: f32,
}

/// Result of multi-target / multi-position `logit_diff_multi` (1 forward pass).
#[derive(Debug, Clone, Serialize)]
pub struct MultiLogitDiffReport {
    pub prompt_ids: Vec<u32>,
    pub positions: Vec<usize>,
    pub entries: Vec<MultiLogitDiffEntry>,
    pub executes_patched: bool,
    pub has_soft_prompt: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_layer: Option<usize>,
    pub elapsed_ms: f64,
}

/// One `(position, pair)` diff entry in [`MultiDiffLogitDiffReport`].
#[derive(Debug, Clone, Serialize)]
pub struct MultiDiffLogitDiffEntry {
    pub position: usize,
    pub pair_index: usize,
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
}

/// Result of multi-target / multi-position `diff_logit_diff_multi` (at most 1 Base + 1 Cand pass).
#[derive(Debug, Clone, Serialize)]
pub struct MultiDiffLogitDiffReport {
    pub prompt_ids: Vec<u32>,
    pub positions: Vec<usize>,
    pub entries: Vec<MultiDiffLogitDiffEntry>,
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
    /// Evaluate multiple `(for, vs)` target pairs across one or more token positions in a single
    /// forward pass. Negative positions index from the end (`-1` = last token).
    pub fn logit_diff_multi(
        &self,
        prompt: &str,
        pairs: &[(DlaTarget, DlaTarget)],
        positions: Option<&[isize]>,
    ) -> Result<MultiLogitDiffReport, LqlError> {
        self.v3_read_only_raw("LOGIT DIFF")?
            .logit_diff_multi(prompt, pairs, positions)
    }

    /// Compare multiple `(for, vs)` pairs across one or more positions between active Candidate
    /// and Reference / Base in at most 1 Ref + 1 Candidate pass (with `first_dirty_layer` resume
    /// and state-keyed hidden cache reuse when scoring the last position).
    pub fn diff_logit_diff_multi(
        &self,
        prompt: &str,
        pairs: &[(DlaTarget, DlaTarget)],
        positions: Option<&[isize]>,
    ) -> Result<MultiDiffLogitDiffReport, LqlError> {
        self.v3_read_only_raw("DIFF LOGIT DIFF")?
            .diff_logit_diff_multi(prompt, pairs, positions)
    }
}

impl super::V3ReadOnlyView<'_> {
    /// Thread-safe (`Sync`) multi-pair / multi-position `LOGIT DIFF`.
    pub fn logit_diff_multi(
        &self,
        prompt: &str,
        pairs: &[(DlaTarget, DlaTarget)],
        positions: Option<&[isize]>,
    ) -> Result<MultiLogitDiffReport, LqlError> {
        if pairs.is_empty() {
            return Err(LqlError::Execution(
                "logit_diff_multi requires at least one (for, vs) pair".into(),
            ));
        }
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
        let resolved_pos = resolve_positions(prompt_ids.len(), positions)?;
        let plans: Vec<ContrastivePlan> = pairs
            .iter()
            .map(|(a, b)| plan_contrastive_targets(tokenizer, a, b, vocab_size))
            .collect::<Result<_, _>>()?;

        let start = std::time::Instant::now();
        with_sim_bf16_residual(self.sim_bf16, || {
            let (ops, overrides, cache_key) =
                prepared_operands_for_session(runtime, overlay, prepared_cache)?;
            let soft_prompt = prepared_cache.soft_prompt();
            let executes_patched = overrides.is_some();
            let has_soft_prompt = soft_prompt.is_some();

            let state_fp =
                super::disk_cache::state_fingerprint(cache_key.as_ref(), soft_prompt.as_deref());
            let dirty_layer = (!has_soft_prompt && executes_patched)
                .then(|| best_plain_dirty_layer(runtime.plan(), prepared_cache, cache_key.as_ref()))
                .flatten();
            let dirty_pfp = dirty_layer.and_then(|l| {
                super::disk_cache::prefix_state_fingerprint(
                    runtime.plan(),
                    cache_key.as_ref(),
                    None,
                    l,
                )
            });
            let resume_ckpt = dirty_layer.and_then(|max_l| {
                prepared_cache.get_prefix_layer_at_most(
                    runtime.plan(),
                    cache_key.as_ref(),
                    None,
                    &prompt_ids,
                    max_l,
                )
            });
            let cap_target = if resume_ckpt.is_none() {
                dirty_layer.zip(dirty_pfp.as_deref())
            } else {
                None
            };
            let hiddens = forward_hiddens_at_positions(
                runtime,
                &ops,
                prepared_cache,
                cache_key.as_ref(),
                state_fp.as_deref(),
                soft_prompt.as_deref(),
                &prompt_ids,
                &resolved_pos,
                cap_target,
                resume_ckpt.as_ref().map(|(rl, c)| (*rl, c.rows.as_slice())),
            )?;
            let resume_layer = if !hiddens.1 {
                resume_ckpt.map(|(rl, _)| rl)
            } else {
                None
            };
            let source = match &overrides {
                Some(ov) => OperandSource::overlaid(runtime.store(), ov),
                None => runtime.operands(),
            };

            let mut entries = Vec::with_capacity(resolved_pos.len() * plans.len());
            for (&pos, hidden) in resolved_pos.iter().zip(&hiddens.0) {
                for (pair_index, plan) in plans.iter().enumerate() {
                    let ev =
                        evaluate_contrastive_pair(runtime, tokenizer, &ops, &source, hidden, plan)?;
                    entries.push(MultiLogitDiffEntry {
                        position: pos,
                        pair_index,
                        target_a: ev.label_a,
                        token_id_a: ev.id_a,
                        logit_a: ev.logit_a,
                        target_b: ev.label_b,
                        token_id_b: ev.id_b,
                        logit_b: ev.logit_b,
                        logit_diff: ev.logit_a - ev.logit_b,
                    });
                }
            }

            Ok(MultiLogitDiffReport {
                prompt_ids,
                positions: resolved_pos,
                entries,
                executes_patched,
                has_soft_prompt,
                resume_layer,
                elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            })
        })
    }

    /// Thread-safe (`Sync`) multi-pair / multi-position `DIFF LOGIT DIFF`.
    pub fn diff_logit_diff_multi(
        &self,
        prompt: &str,
        pairs: &[(DlaTarget, DlaTarget)],
        positions: Option<&[isize]>,
    ) -> Result<MultiDiffLogitDiffReport, LqlError> {
        if pairs.is_empty() {
            return Err(LqlError::Execution(
                "diff_logit_diff_multi requires at least one (for, vs) pair".into(),
            ));
        }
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
        let resolved_pos = resolve_positions(prompt_ids.len(), positions)?;
        let plans: Vec<ContrastivePlan> = pairs
            .iter()
            .map(|(a, b)| plan_contrastive_targets(tokenizer, a, b, vocab_size))
            .collect::<Result<_, _>>()?;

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
            let (base_hiddens, base_cached) = forward_hiddens_at_positions(
                runtime,
                &ref_state.ops,
                prepared_cache,
                Some(&ref_state.key),
                Some(ref_state.state_fp.as_str()),
                None,
                &prompt_ids,
                &resolved_pos,
                dirty_layer.zip(dirty_pfp.as_deref()),
                None,
            )?;

            let mut resume_layer = None;
            let cand_fp =
                super::disk_cache::state_fingerprint(cand_key.as_ref(), soft_prompt.as_deref());
            let same_as_ref = cand_fp.as_deref() == Some(ref_state.state_fp.as_str());
            let (cand_hiddens, candidate_cached) = if same_as_ref {
                (base_hiddens.clone(), base_cached)
            } else {
                let resume_ckpt = cand_dirty_layer.and_then(|max_l| {
                    prepared_cache.get_prefix_layer_at_most(
                        runtime.plan(),
                        cand_key.as_ref(),
                        None,
                        &prompt_ids,
                        max_l,
                    )
                });
                let cand_cap_pfp = cand_dirty_layer.and_then(|l| {
                    super::disk_cache::prefix_state_fingerprint(
                        runtime.plan(),
                        cand_key.as_ref(),
                        None,
                        l,
                    )
                });
                let cand_cap = if resume_ckpt.is_none() {
                    cand_dirty_layer.zip(cand_cap_pfp.as_deref())
                } else {
                    None
                };
                let res = forward_hiddens_at_positions(
                    runtime,
                    &cand_ops,
                    prepared_cache,
                    cand_key.as_ref(),
                    cand_fp.as_deref(),
                    soft_prompt.as_deref(),
                    &prompt_ids,
                    &resolved_pos,
                    cand_cap,
                    resume_ckpt.as_ref().map(|(rl, c)| (*rl, c.rows.as_slice())),
                )?;
                if !res.1 {
                    resume_layer = resume_ckpt.map(|(rl, _)| rl);
                }
                res
            };

            let ref_source_op = match &ref_state.overrides {
                Some(ov) => OperandSource::overlaid(runtime.store(), ov),
                None => runtime.operands(),
            };
            let cand_source = match &cand_overrides {
                Some(ov) => OperandSource::overlaid(runtime.store(), ov),
                None => runtime.operands(),
            };
            let mut entries = Vec::with_capacity(resolved_pos.len() * plans.len());
            for (p_idx, &pos) in resolved_pos.iter().enumerate() {
                let bh = &base_hiddens[p_idx];
                let ch = &cand_hiddens[p_idx];
                for (pair_index, plan) in plans.iter().enumerate() {
                    let base_ev = evaluate_contrastive_pair(
                        runtime,
                        tokenizer,
                        &ref_state.ops,
                        &ref_source_op,
                        bh,
                        plan,
                    )?;
                    let cand_ev = if same_as_ref {
                        super::logit_diff::EvaluatedPair {
                            id_a: base_ev.id_a,
                            label_a: base_ev.label_a.clone(),
                            logit_a: base_ev.logit_a,
                            id_b: base_ev.id_b,
                            label_b: base_ev.label_b.clone(),
                            logit_b: base_ev.logit_b,
                        }
                    } else {
                        evaluate_contrastive_pair(
                            runtime,
                            tokenizer,
                            &cand_ops,
                            &cand_source,
                            ch,
                            plan,
                        )?
                    };
                    let b_ld = base_ev.logit_a - base_ev.logit_b;
                    let c_ld = cand_ev.logit_a - cand_ev.logit_b;
                    let show_base = plan.uses_max_other();
                    entries.push(MultiDiffLogitDiffEntry {
                        position: pos,
                        pair_index,
                        target_a: cand_ev.label_a,
                        token_id_a: cand_ev.id_a,
                        target_b: cand_ev.label_b,
                        token_id_b: cand_ev.id_b,
                        base_target_a: show_base.then_some(base_ev.label_a),
                        base_token_id_a: show_base.then_some(base_ev.id_a),
                        base_target_b: show_base.then_some(base_ev.label_b),
                        base_token_id_b: show_base.then_some(base_ev.id_b),
                        base_logit_a: base_ev.logit_a,
                        base_logit_b: base_ev.logit_b,
                        base_logit_diff: b_ld,
                        candidate_logit_a: cand_ev.logit_a,
                        candidate_logit_b: cand_ev.logit_b,
                        candidate_logit_diff: c_ld,
                        delta_logit_diff: c_ld - b_ld,
                    });
                }
            }

            Ok(MultiDiffLogitDiffReport {
                prompt_ids,
                positions: resolved_pos,
                entries,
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
}

fn resolve_positions(seq_len: usize, raw: Option<&[isize]>) -> Result<Vec<usize>, LqlError> {
    let Some(pos_list) = raw else {
        return Ok(vec![seq_len - 1]);
    };
    if pos_list.is_empty() {
        return Err(LqlError::Execution(
            "positions list must not be empty".into(),
        ));
    }
    let mut out = Vec::with_capacity(pos_list.len());
    for &p in pos_list {
        let resolved = if p < 0 {
            let neg = p.unsigned_abs();
            if neg > seq_len {
                return Err(LqlError::Execution(format!(
                    "position {p} is out of range for a {seq_len}-token prompt"
                )));
            }
            seq_len - neg
        } else {
            let idx = p as usize;
            if idx >= seq_len {
                return Err(LqlError::Execution(format!(
                    "position {p} is out of range for a {seq_len}-token prompt"
                )));
            }
            idx
        };
        out.push(resolved);
    }
    Ok(out)
}

/// Run a single prefill pass and return final-normed hidden rows for each position in `positions`.
/// Returns `(hiddens_per_position, was_cached)`.
#[allow(clippy::too_many_arguments)]
fn forward_hiddens_at_positions(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &PreparedCache,
    weight_key: Option<&PreparedCacheKey>,
    state_fp: Option<&str>,
    soft_prompt: Option<&SoftPromptState>,
    prompt_ids: &[u32],
    positions: &[usize],
    capture_layer: Option<(usize, &str)>,
    resume_from: Option<(usize, &[Vec<f32>])>,
) -> Result<(Vec<Vec<f32>>, bool), LqlError> {
    let last = prompt_ids.len() - 1;
    // Fast single-last-position path: reuses state-keyed hidden cache + prefix cache!
    if positions.len() == 1 && positions[0] == last {
        if let Some(hit) = state_fp.and_then(|fp| prepared_cache.get_state_hidden(fp, prompt_ids)) {
            return Ok((vec![hit], true));
        }
        let h = if let Some((rl, rows)) = resume_from {
            forward_final_hidden_resumed(runtime, ops, prompt_ids, rl, rows)?
        } else if capture_layer.is_some() {
            forward_final_hidden_capturing(
                runtime,
                ops,
                prepared_cache,
                weight_key,
                soft_prompt,
                prompt_ids,
                capture_layer,
            )?
        } else {
            forward_final_hidden(
                runtime,
                ops,
                prepared_cache,
                weight_key,
                soft_prompt,
                prompt_ids,
            )?
        };
        if let Some(fp) = state_fp {
            prepared_cache.put_state_hidden(fp, prompt_ids.to_vec(), h.clone());
        }
        return Ok((vec![h], false));
    }

    // Multi-position path: run one fresh (or resumed) prefill capturing the exit plane rows.
    let plan = runtime.plan();
    let last_layer = plan.layers.len().saturating_sub(1);
    let want_layer = capture_layer.filter(|&(l, fp)| {
        l > 0
            && l <= plan.layers.len()
            && soft_prompt.is_none()
            && resume_from.is_none()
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
    let mut exit_rows_captured: Option<Vec<Vec<f32>>> =
        resume_from.and_then(|(rl, rows)| (rl == plan.layers.len()).then(|| rows.to_vec()));
    let mut post_attn: Vec<Option<Vec<f32>>> =
        want_layer.map_or_else(Vec::new, |(l, _)| vec![None; l]);
    let mut post_layer: Vec<Option<Vec<f32>>> =
        want_layer.map_or_else(Vec::new, |(l, _)| vec![None; l]);

    let mut sink = |event: PlaneEvent| {
        match event {
            PlaneEvent::Embedded(plane) => {
                let rows = plane_rows(plane, "embedding")?;
                if want_layer.is_some() {
                    emb_last = rows.last().cloned();
                }
                if plan.layers.is_empty() {
                    exit_rows_captured = Some(rows.to_vec());
                }
            }
            PlaneEvent::Layer { index, trace } => {
                if let Some((limit, _)) = want_layer {
                    if index < limit {
                        post_attn[index] = plane_rows(&trace.post_attention, "post_attention")?
                            .last()
                            .cloned();
                        post_layer[index] =
                            plane_rows(&trace.post_layer, "post_layer")?.last().cloned();
                    }
                }
                if index == last_layer {
                    exit_rows_captured =
                        Some(plane_rows(&trace.post_layer, "post_layer")?.to_vec());
                }
            }
            _ => {}
        }
        Ok(())
    };

    let mut kv = v3_continuation(runtime)?.build();
    if let Some(sp) = soft_prompt {
        prefill_prepared_embeds(plan, ops, &sp.embeds, runtime.backend(), &mut *kv)
            .map_err(|e| LqlError::exec("soft-prompt prefix prefill failed", e))?;
    }
    let resume = resume_from.map(|(rl, rows)| ResumePoint {
        next_layer: rl,
        hidden: Plane::Rows(rows.to_vec()),
    });
    let tap_arg = (!tap_req.is_empty()).then_some((&tap_req, &mut tap_out));
    prefill_prepared_hidden_resumed(
        plan,
        ops,
        prompt_ids,
        runtime.backend(),
        &mut *kv,
        resume,
        &mut sink,
        tap_arg,
    )
    .map_err(|e| LqlError::exec("multi-position LOGIT DIFF forward pass failed", e))?;

    if let Some((l, fp)) = want_layer {
        if let Some(new_rows) = tap_out.layer_inputs.remove(&l) {
            prepared_cache.record_state_layer_tap(
                fp,
                prompt_ids,
                l,
                0,
                new_rows,
                emb_last,
                &post_attn,
                &post_layer,
            );
        }
    }

    let raw_rows = exit_rows_captured.ok_or_else(|| {
        LqlError::Execution("multi-position LOGIT DIFF captured no final residual rows".into())
    })?;
    let mut hiddens = Vec::with_capacity(positions.len());
    for &p in positions {
        let raw = raw_rows.get(p).ok_or_else(|| {
            LqlError::Execution(format!(
                "position {p} missing from captured {} residual rows",
                raw_rows.len()
            ))
        })?;
        let normed = ops.apply_final_norm(runtime.backend(), raw);
        if p == last {
            if let Some(fp) = state_fp {
                prepared_cache.put_state_hidden(fp, prompt_ids.to_vec(), normed.clone());
            }
        }
        hiddens.push(normed);
    }
    Ok((hiddens, false))
}
