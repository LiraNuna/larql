//! Execution, multi-anchor shared prefill, and comparison helpers for [`super::diff_rollout`].

use std::collections::HashSet;

use larql_inference::layer_graph::generate::detok::Detokenizer;
use larql_inference::vindex3::{LogitsSession, Vindex3Session};
use larql_inference::EosConfig;
use larql_kv::PrefixContinuation;
use larql_vindex::format::vindex3::opplan::exec::controls::with_sim_bf16_residual;
use larql_vindex::format::vindex3::opplan::exec::kv::KvState;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared, prefill_prepared_embeds, prefill_prepared_observed_with_taps, BatchTapOutput,
    BatchTapRequest,
};
use larql_vindex::tokenizers::Tokenizer;
use sha2::{Digest, Sha256};

use super::diff_rollout::{CachedRefRollout, DiffRolloutItem, RolloutStartSpec};
use super::generate::GreedyStopToken;
use super::{
    encode_raw_prompt, prefix_cache, v3_continuation, PreparedCache, PreparedCacheKey,
    SoftPromptState, V3Runtime,
};
use crate::error::LqlError;

/// One resolved anchor checkpoint for a single trace (`cut` = prefix length in `1..=full_len`).
pub(super) struct ResolvedAnchor {
    pub label: Option<String>,
    pub cut: usize,
    pub matched: bool,
}

pub(super) fn format_start_label(spec: &RolloutStartSpec) -> String {
    if let Some(ref anch) = spec.start_anchor {
        if spec.anchor_offset_tokens == 0 {
            anch.clone()
        } else {
            format!("{anch}:{:+}", spec.anchor_offset_tokens)
        }
    } else if let Some(at) = spec.start_at {
        format!("pos:{at}")
    } else {
        "full".to_string()
    }
}

/// Resolve one or more anchor cutoffs against `prompt` without re-encoding `full_ids`.
pub(super) fn resolve_prompt_anchors(
    tokenizer: &Tokenizer,
    prompt: &str,
    bos_token: Option<u32>,
    single_spec: Option<&RolloutStartSpec>,
    multi_anchors: &[RolloutStartSpec],
    id: &str,
) -> Result<(Vec<u32>, Vec<ResolvedAnchor>), LqlError> {
    let full_ids = encode_raw_prompt(tokenizer, prompt, bos_token)?;
    if full_ids.is_empty() {
        return Err(LqlError::Execution(format!(
            "diff_rollout: prompt `{id}` encoded to zero tokens"
        )));
    }
    let full_len = full_ids.len();
    if !multi_anchors.is_empty() {
        let mut out = Vec::with_capacity(multi_anchors.len());
        for st in multi_anchors {
            let (cut, matched) = resolve_cut(tokenizer, prompt, bos_token, st, full_len)?;
            out.push(ResolvedAnchor {
                label: Some(format_start_label(st)),
                cut,
                matched,
            });
        }
        return Ok((full_ids, out));
    }
    let (cut, matched) = match single_spec {
        Some(st) => resolve_cut(tokenizer, prompt, bos_token, st, full_len)?,
        None => (full_len, false),
    };
    Ok((
        full_ids,
        vec![ResolvedAnchor {
            label: single_spec.map(format_start_label),
            cut,
            matched,
        }],
    ))
}

fn resolve_cut(
    tokenizer: &Tokenizer,
    prompt: &str,
    bos_token: Option<u32>,
    st: &RolloutStartSpec,
    full_len: usize,
) -> Result<(usize, bool), LqlError> {
    if let Some(anchor) = st.start_anchor.as_deref().filter(|s| !s.is_empty()) {
        let byte_idx = if anchor.starts_with("```") {
            if let Some(cl_idx) = prompt.rfind("</think>") {
                prompt[cl_idx..].find(anchor).map(|rel| cl_idx + rel)
            } else {
                prompt.find(anchor)
            }
        } else if anchor == "<think>" {
            prompt.find(anchor)
        } else {
            prompt.rfind(anchor)
        };
        if let Some(bi) = byte_idx {
            let prefix_ids = encode_raw_prompt(tokenizer, &prompt[..bi], bos_token)?;
            let base_tok = prefix_ids.len() as isize;
            let cut = (base_tok + st.anchor_offset_tokens).clamp(1, full_len as isize) as usize;
            return Ok((cut, true));
        }
    }
    if let Some(raw_at) = st.start_at {
        let cut = if raw_at < 0 {
            full_len as isize + raw_at
        } else {
            raw_at
        }
        .clamp(1, full_len as isize) as usize;
        return Ok((cut, false));
    }
    Ok((full_len, false))
}

pub(super) fn build_stop_sets(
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

/// Run greedy rollouts across one or more cutoffs of the same `full_ids`, sharing ONE incremental
/// `PrefixContinuation` prefill when `cuts.len() > 1` and optionally sharing frozen `0..dirty_layer`
/// continuation states across Reference and Candidate checkpoints (`first_dirty_layer` resume).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_shared_multi_anchor_rollouts(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &PreparedCache,
    cache_key: Option<&PreparedCacheKey>,
    soft_prompt: Option<&SoftPromptState>,
    dirty_ctx: Option<(&str, usize)>,
    tokenizer: &Tokenizer,
    full_ids: &[u32],
    cuts_in_order: &[usize],
    max_new_tokens: usize,
    stop_ids: &HashSet<u32>,
    stop_strings: &[String],
    closure_token_id: Option<u32>,
    sim_bf16: bool,
) -> Result<Vec<(CachedRefRollout, bool)>, LqlError> {
    if cuts_in_order.is_empty() {
        return Ok(Vec::new());
    }
    if cuts_in_order.len() == 1 || !prefix_cache::plan_supports_prefix_cache(runtime) {
        let mut out = Vec::with_capacity(cuts_in_order.len());
        for &cut in cuts_in_order {
            out.push(run_tracked_greedy(
                runtime,
                ops,
                prepared_cache,
                cache_key,
                soft_prompt,
                dirty_ctx,
                tokenizer,
                &full_ids[..cut],
                max_new_tokens,
                stop_ids,
                stop_strings,
                closure_token_id,
                sim_bf16,
            )?);
        }
        return Ok(out);
    }

    // Sort indices by ascending cutoff so ONE `PrefixContinuation` advances strictly forward!
    let mut order: Vec<usize> = (0..cuts_in_order.len()).collect();
    order.sort_by_key(|&i| cuts_in_order[i]);
    let effective_dirty = dirty_ctx.filter(|_| soft_prompt.is_none());

    with_sim_bf16_residual(sim_bf16, || {
        // Fast path: if every anchor cutoff already has a frozen `0..dirty_layer` KV snapshot
        // (in RAM or on disk in `--base-cache`/`--ref-cache`), resume directly from `dirty_layer`!
        if let Some((pfp, dl)) = effective_dirty {
            let all_cached = cuts_in_order.iter().all(|&cut| {
                prepared_cache
                    .get_dirty_prefix_kv(runtime.plan(), pfp, dl, sim_bf16, &full_ids[..cut])
                    .is_some()
            });
            if all_cached {
                let mut out = Vec::with_capacity(cuts_in_order.len());
                for &cut in cuts_in_order {
                    let (mut kv, logits, resumed) = prefix_cache::prefill_with_dirty_layer_cache(
                        runtime,
                        ops,
                        prepared_cache,
                        pfp,
                        dl,
                        sim_bf16,
                        &full_ids[..cut],
                    )?;
                    let trace = decode_from_kv(
                        runtime,
                        ops,
                        tokenizer,
                        &mut kv,
                        logits,
                        &full_ids[..cut],
                        max_new_tokens,
                        stop_ids,
                        stop_strings,
                        closure_token_id,
                    )?;
                    out.push((trace, resumed));
                }
                return Ok(out);
            }
        }

        let mut shared_kv = PrefixContinuation::new();
        if let Some(sp) = soft_prompt {
            prefill_prepared_embeds(
                runtime.plan(),
                ops,
                &sp.embeds,
                runtime.backend(),
                &mut shared_kv,
            )
            .map_err(|e| LqlError::exec("diff_rollout soft-prompt prefill failed", e))?;
        }
        let mut results: Vec<Option<(CachedRefRollout, bool)>> = vec![None; cuts_in_order.len()];
        let mut prev_cut = 0usize;
        let mut prev_logits: Option<Vec<f32>> = None;
        let mut accum_layer_rows: Vec<Vec<f32>> = Vec::new();

        for idx in order {
            let cut = cuts_in_order[idx];
            if cut > prev_cut {
                let delta = &full_ids[prev_cut..cut];
                let l = if let Some((pfp, dl)) = effective_dirty {
                    let req = BatchTapRequest {
                        layer_inputs: std::collections::BTreeSet::from([dl]),
                        ..Default::default()
                    };
                    let mut taps = BatchTapOutput::default();
                    let out = prefill_prepared_observed_with_taps(
                        runtime.plan(),
                        ops,
                        delta,
                        runtime.backend(),
                        &mut shared_kv,
                        &mut |_| Ok(()),
                        Some((&req, &mut taps)),
                    )
                    .map_err(|e| {
                        LqlError::exec("diff_rollout shared dirty-tap prefill failed", e)
                    })?;
                    if let Some(rows) = taps.layer_inputs.remove(&dl) {
                        accum_layer_rows.extend(rows);
                        if accum_layer_rows.len() == cut {
                            prepared_cache.put_dirty_prefix_kv(
                                pfp,
                                dl,
                                sim_bf16,
                                full_ids[..cut].to_vec(),
                                shared_kv.clone(),
                                accum_layer_rows.clone(),
                            );
                        }
                    }
                    out.logits.ok_or_else(|| {
                        LqlError::Execution("component carries no output head".into())
                    })?
                } else {
                    prefill_prepared(
                        runtime.plan(),
                        ops,
                        delta,
                        runtime.backend(),
                        &mut shared_kv,
                    )
                    .map_err(|e| {
                        LqlError::exec("diff_rollout shared incremental prefill failed", e)
                    })?
                    .logits
                    .ok_or_else(|| LqlError::Execution("component carries no output head".into()))?
                };
                prev_cut = cut;
                prev_logits = Some(l);
            }
            let first_logits = prev_logits.clone().ok_or_else(|| {
                LqlError::Execution("diff_rollout: missing prefill logits".into())
            })?;
            let mut branch_kv = shared_kv.clone();
            let trace = decode_from_kv(
                runtime,
                ops,
                tokenizer,
                &mut branch_kv,
                first_logits,
                &full_ids[..cut],
                max_new_tokens,
                stop_ids,
                stop_strings,
                closure_token_id,
            )?;
            results[idx] = Some((trace, false));
        }
        Ok(results
            .into_iter()
            .map(|r| r.expect("populated anchor"))
            .collect())
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_tracked_greedy(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &PreparedCache,
    cache_key: Option<&PreparedCacheKey>,
    soft_prompt: Option<&SoftPromptState>,
    dirty_ctx: Option<(&str, usize)>,
    tokenizer: &Tokenizer,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    stop_ids: &HashSet<u32>,
    stop_strings: &[String],
    closure_token_id: Option<u32>,
    sim_bf16: bool,
) -> Result<(CachedRefRollout, bool), LqlError> {
    with_sim_bf16_residual(sim_bf16, || {
        let (mut kv, logits, resumed): (Box<dyn KvState>, Vec<f32>, bool) = if let Some((pfp, dl)) =
            dirty_ctx.filter(|_| {
                soft_prompt.is_none() && prefix_cache::plan_supports_prefix_cache(runtime)
            }) {
            let (state, l, res) = prefix_cache::prefill_with_dirty_layer_cache(
                runtime,
                ops,
                prepared_cache,
                pfp,
                dl,
                sim_bf16,
                prompt_ids,
            )?;
            (Box::new(state), l, res)
        } else if !sim_bf16 {
            if let Some(wkey) =
                cache_key.filter(|_| prefix_cache::plan_supports_prefix_cache(runtime))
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
                (Box::new(state), l, false)
            } else {
                let (st, l) = prefill_fresh(runtime, ops, soft_prompt, prompt_ids)?;
                (st, l, false)
            }
        } else {
            let (st, l) = prefill_fresh(runtime, ops, soft_prompt, prompt_ids)?;
            (st, l, false)
        };
        let trace = decode_from_kv(
            runtime,
            ops,
            tokenizer,
            &mut *kv,
            logits,
            prompt_ids,
            max_new_tokens,
            stop_ids,
            stop_strings,
            closure_token_id,
        )?;
        Ok((trace, resumed))
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_from_kv(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    tokenizer: &Tokenizer,
    kv: &mut dyn KvState,
    mut logits: Vec<f32>,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    stop_ids: &HashSet<u32>,
    stop_strings: &[String],
    closure_token_id: Option<u32>,
) -> Result<CachedRefRollout, LqlError> {
    let mut v3_sess = Vindex3Session::over_prepared(runtime.plan(), ops, runtime.backend(), kv)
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
    let mut stop_token_id = None;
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
            stop_token_id = Some(next_id);
            break;
        }
        if closure_token_id == Some(next_id) && close_pos.is_none() {
            close_pos = Some(step);
        }
        generated_ids.push(next_id);
        text.push_str(&detok.push(next_id));
        if let Some(pos) = stop_strings
            .iter()
            .filter_map(|s| text.find(s.as_str()))
            .min()
        {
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
        stop_token_id,
        margins,
        closure_logits,
        close_pos,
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

pub(super) fn top1_and_margin(logits: &[f32]) -> Result<(u32, f32), LqlError> {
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

pub(super) fn first_flip_between(a: &CachedRefRollout, b: &CachedRefRollout) -> Option<usize> {
    let min_len = a.generated_ids.len().min(b.generated_ids.len());
    for t in 0..min_len {
        if a.generated_ids[t] != b.generated_ids[t] {
            return Some(t);
        }
    }
    (a.generated_ids.len() != b.generated_ids.len()).then_some(min_len)
}

pub(super) fn common_closure_steps(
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
pub(super) fn compare_rollouts(
    id: &str,
    anchor_label: Option<String>,
    prompt_tokens: usize,
    full_prompt_tokens: usize,
    anchor_matched: bool,
    r: &CachedRefRollout,
    c: &CachedRefRollout,
    ref_self: Option<&CachedRefRollout>,
    ref_cached: bool,
    prefill_resumed: bool,
    borderline_margin: f32,
    low_margin_thr: f32,
    include_text: bool,
    tokenizer: &Tokenizer,
    elapsed_ms: f64,
) -> DiffRolloutItem {
    let first_flip_pos = first_flip_between(r, c);
    let exact_match = first_flip_pos.is_none();
    let min_len = r.generated_ids.len().min(c.generated_ids.len());

    let (ref_self_flipped, ref_self_first_flip_pos) = match ref_self {
        Some(rs) => {
            let fp = first_flip_between(r, rs);
            (Some(fp.is_some()), fp)
        }
        None => (None, None),
    };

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
    let min_cand_margin = c.margins.iter().copied().fold(f32::INFINITY, f32::min);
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
        anchor_label,
        prompt_tokens,
        full_prompt_tokens,
        anchor_matched,
        ref_cached,
        prefill_resumed,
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
        ref_self_flipped,
        ref_self_first_flip_pos,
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
        first_flip_dla: None,
        elapsed_ms,
    }
}

pub(super) fn rollout_cache_key(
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
