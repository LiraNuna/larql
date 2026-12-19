//! Session-scoped prefix KV & recurrent continuation-state cache for VINDEX3.
//!
//! Reuses exact `CanonicalKvState` snapshots (covering softmax KV rows, `ShortConv`
//! / recurrent buffers, and MLA latent caches) across consecutive statements in one
//! session when prompts share a common prefix or extend a prior prompt.
//!
//! Invalidated automatically whenever live weight patches change (`PreparedCacheKey`),
//! and bypassed for compose vector edits or non-single-stream topologies.

use std::sync::Mutex;

use larql_kv::CanonicalKvState;
use larql_vindex::format::vindex3::opplan::exec::continuation::plan_continuation_geometry;
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared, prefill_prepared_embeds, prefill_prepared_hidden,
    prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest, Plane, ResumePoint,
};

pub(crate) use super::prefix_plan::prefill_with_dirty_layer_cache;
use super::{PrefixCacheKey, PreparedCache, SoftPromptState, V3Runtime};
use crate::error::LqlError;

/// Minimum shared prefix length (in tokens) before splitting a prefill to snapshot the prefix.
pub(super) const MIN_SHARED_PREFIX_TOKENS: usize = 4;
/// Maximum number of prefix snapshots kept resident in one session (keeps RAM bounded while
/// supporting concurrent Reference + Candidate keys across interleaved multi-domain batches).
const MAX_SNAPSHOTS: usize = 48;
/// Maximum number of resumed-layer prefix snapshots kept resident in one session.
const MAX_RESUMED_SNAPSHOTS: usize = 32;
/// Number of recent prompts remembered for longest-common-prefix detection across interleaved ops.
const MAX_RECENT_PROMPTS: usize = 64;
/// Maximum number of soft-prompt base KV states kept resident across distinct cache keys.
const MAX_SOFT_BASES: usize = 8;
/// Maximum number of frozen-prefix `(0..dirty_layer)` KV + residual checkpoints kept in RAM across
/// Reference / Candidate comparisons in one session.
const MAX_DIRTY_PREFIX_KV: usize = 32;

struct PrefixSnapshot {
    key: PrefixCacheKey,
    tokens: Vec<u32>,
    kv: CanonicalKvState,
    last_logits: Option<Vec<f32>>,
    last_hidden: Option<Vec<f32>>,
    is_planned: bool,
}

struct ResumedPrefixSnapshot {
    key: PrefixCacheKey,
    start_layer: usize,
    tokens: Vec<u32>,
    kv: CanonicalKvState,
}

struct DirtyPrefixKvEntry {
    prefix_fp: String,
    layer: usize,
    sim_bf16: bool,
    tokens: Vec<u32>,
    kv: CanonicalKvState,
    layer_input_rows: Vec<Vec<f32>>,
}

#[derive(Default)]
struct PrefixCacheInner {
    soft_bases: Vec<(PrefixCacheKey, CanonicalKvState)>,
    entries: Vec<PrefixSnapshot>,
    recent_prompts: Vec<(PrefixCacheKey, Vec<u32>)>,
}

/// Thread-safe per-session cache of prefix `CanonicalKvState` snapshots.
#[derive(Default)]
pub(crate) struct PrefixStateCache {
    inner: Mutex<PrefixCacheInner>,
    /// Cross-overlay frozen-prefix `(0..dirty_layer)` KV + layer-input cache shared across
    /// Reference and Candidate checkpoints whose `0..dirty_layer` weights are identical.
    dirty_prefix_kv: Mutex<Vec<DirtyPrefixKvEntry>>,
    /// Upfront batch prefix-trie internal LCP split points (`len >= MIN_SHARED_PREFIX_TOKENS`),
    /// kept independent of `inner.key` so Ref/Cand switches inside one batch preserve the plan.
    planned_splits: Mutex<Vec<Vec<u32>>>,
    /// Resumed-layer (`start_layer > 0`) prefix `CanonicalKvState` snapshots so warm-disk
    /// `layer_L` resume stacks multiplicatively with shared-prefix trie skipping.
    resumed_entries: Mutex<Vec<ResumedPrefixSnapshot>>,
}

impl PrefixStateCache {
    pub(crate) fn clear(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.soft_bases.clear();
            guard.entries.clear();
            guard.recent_prompts.clear();
        }
        if let Ok(mut dguard) = self.dirty_prefix_kv.lock() {
            dguard.clear();
        }
        if let Ok(mut rguard) = self.resumed_entries.lock() {
            rguard.clear();
        }
    }

    pub(crate) fn set_planned_splits(&self, splits: Vec<Vec<u32>>) {
        if let Ok(mut guard) = self.planned_splits.lock() {
            *guard = splits;
        }
    }

    pub(crate) fn clear_planned_splits(&self) {
        if let Ok(mut guard) = self.planned_splits.lock() {
            guard.clear();
        }
        if let Ok(mut guard) = self.inner.lock() {
            for e in &mut guard.entries {
                e.is_planned = false;
            }
        }
    }

    /// Return all planned internal LCP split lengths strictly between `after_len` and `limit`
    /// that match a prefix of `tokens`, sorted ascending.
    pub(crate) fn planned_split_lengths(
        &self,
        tokens: &[u32],
        after_len: usize,
        limit: usize,
    ) -> Vec<usize> {
        let Ok(guard) = self.planned_splits.lock() else {
            return Vec::new();
        };
        let mut lens: Vec<usize> = guard
            .iter()
            .filter_map(|p| {
                let l = p.len();
                (l >= MIN_SHARED_PREFIX_TOKENS
                    && l > after_len
                    && l <= limit
                    && tokens.starts_with(p))
                .then_some(l)
            })
            .collect();
        lens.sort_unstable();
        lens.dedup();
        lens
    }

    fn find_longest_resumed_prefix(
        &self,
        key: &PrefixCacheKey,
        start_layer: usize,
        tokens: &[u32],
        limit: usize,
    ) -> Option<(usize, CanonicalKvState)> {
        let mut guard = self
            .resumed_entries
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let best_idx = guard
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.start_layer == start_layer
                    && e.key == *key
                    && !e.tokens.is_empty()
                    && e.tokens.len() <= limit
                    && tokens.starts_with(&e.tokens)
            })
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, _)| i)?;
        let res = (guard[best_idx].tokens.len(), guard[best_idx].kv.clone());
        let entry = guard.remove(best_idx);
        guard.push(entry);
        Some(res)
    }

    fn record_resumed_prefix(
        &self,
        key: &PrefixCacheKey,
        start_layer: usize,
        tokens: Vec<u32>,
        kv: CanonicalKvState,
    ) {
        if tokens.len() < MIN_SHARED_PREFIX_TOKENS {
            return;
        }
        let mut guard = self
            .resumed_entries
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard
            .iter()
            .position(|e| e.start_layer == start_layer && e.key == *key && e.tokens == tokens)
        {
            guard.remove(pos);
        } else if guard.len() >= MAX_RESUMED_SNAPSHOTS {
            guard.remove(0);
        }
        guard.push(ResumedPrefixSnapshot {
            key: key.clone(),
            start_layer,
            tokens,
            kv,
        });
    }

    pub(crate) fn get_dirty_prefix_kv(
        &self,
        prefix_fp: &str,
        layer: usize,
        sim_bf16: bool,
        tokens: &[u32],
    ) -> Option<(CanonicalKvState, Vec<Vec<f32>>)> {
        let mut guard = self
            .dirty_prefix_kv
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let pos = guard.iter().rposition(|e| {
            e.layer == layer
                && e.sim_bf16 == sim_bf16
                && e.prefix_fp == prefix_fp
                && e.tokens.as_slice() == tokens
        })?;
        let hit = (guard[pos].kv.clone(), guard[pos].layer_input_rows.clone());
        let entry = guard.remove(pos);
        guard.push(entry);
        Some(hit)
    }

    pub(crate) fn put_dirty_prefix_kv(
        &self,
        prefix_fp: &str,
        layer: usize,
        sim_bf16: bool,
        tokens: Vec<u32>,
        kv: CanonicalKvState,
        layer_input_rows: Vec<Vec<f32>>,
    ) {
        let mut guard = self
            .dirty_prefix_kv
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.iter().position(|e| {
            e.layer == layer
                && e.sim_bf16 == sim_bf16
                && e.prefix_fp == prefix_fp
                && e.tokens == tokens
        }) {
            guard.remove(pos);
        } else if guard.len() >= MAX_DIRTY_PREFIX_KV {
            guard.remove(0);
        }
        guard.push(DirtyPrefixKvEntry {
            prefix_fp: prefix_fp.to_string(),
            layer,
            sim_bf16,
            tokens,
            kv,
            layer_input_rows,
        });
    }

    fn push_recent(
        recent: &mut Vec<(PrefixCacheKey, Vec<u32>)>,
        key: &PrefixCacheKey,
        tokens: &[u32],
    ) {
        if tokens.len() < MIN_SHARED_PREFIX_TOKENS {
            return;
        }
        if let Some(pos) = recent
            .iter()
            .position(|(k, p)| k == key && p.as_slice() == tokens)
        {
            let item = recent.remove(pos);
            recent.push(item);
            return;
        }
        if recent.len() >= MAX_RECENT_PROMPTS {
            recent.remove(0);
        }
        recent.push((key.clone(), tokens.to_vec()));
    }

    fn find_exact_with_logits(
        &self,
        key: &PrefixCacheKey,
        tokens: &[u32],
    ) -> Option<(CanonicalKvState, Vec<f32>)> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let pos = guard
            .entries
            .iter()
            .rposition(|e| e.key == *key && e.tokens == tokens && e.last_logits.is_some())?;
        let hit = (
            guard.entries[pos].kv.clone(),
            guard.entries[pos].last_logits.clone().unwrap(),
        );
        // Touch LRU order.
        let entry = guard.entries.remove(pos);
        guard.entries.push(entry);
        Some(hit)
    }

    pub(crate) fn find_exact_hidden(
        &self,
        key: &PrefixCacheKey,
        tokens: &[u32],
    ) -> Option<Vec<f32>> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.entries.iter().rev().find_map(|e| {
            if e.key == *key && e.tokens == tokens {
                e.last_hidden.clone()
            } else {
                None
            }
        })
    }

    fn find_longest_prefix(
        &self,
        key: &PrefixCacheKey,
        tokens: &[u32],
        max_prefix_len: usize,
    ) -> Option<(usize, CanonicalKvState)> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let limit = max_prefix_len.min(tokens.len().saturating_sub(1));
        let best_idx = guard
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.key == *key
                    && !e.tokens.is_empty()
                    && e.tokens.len() <= limit
                    && tokens.starts_with(&e.tokens)
            })
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, _)| i)?;
        let res = (
            guard.entries[best_idx].tokens.len(),
            guard.entries[best_idx].kv.clone(),
        );
        // Touch LRU order.
        let entry = guard.entries.remove(best_idx);
        guard.entries.push(entry);
        Some(res)
    }

    fn shared_prefix_with_recent(
        &self,
        key: &PrefixCacheKey,
        tokens: &[u32],
        max_prefix_len: usize,
    ) -> usize {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let limit = max_prefix_len.min(tokens.len().saturating_sub(1));
        guard
            .recent_prompts
            .iter()
            .filter(|(k, _)| k == key)
            .map(|(_, prev)| common_prefix_len(prev, tokens).min(limit))
            .max()
            .unwrap_or(0)
    }

    fn cached_soft_base(&self, key: &PrefixCacheKey) -> Option<CanonicalKvState> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let pos = guard.soft_bases.iter().rposition(|(k, _)| k == key)?;
        let kv = guard.soft_bases[pos].1.clone();
        let item = guard.soft_bases.remove(pos);
        guard.soft_bases.push(item);
        Some(kv)
    }

    fn record_soft_base(&self, key: &PrefixCacheKey, kv: CanonicalKvState) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.soft_bases.iter().position(|(k, _)| k == key) {
            guard.soft_bases.remove(pos);
        } else if guard.soft_bases.len() >= MAX_SOFT_BASES {
            guard.soft_bases.remove(0);
        }
        guard.soft_bases.push((key.clone(), kv));
    }

    pub(crate) fn record_snapshot(
        &self,
        key: &PrefixCacheKey,
        tokens: Vec<u32>,
        kv: CanonicalKvState,
        last_logits: Option<Vec<f32>>,
    ) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::push_recent(&mut guard.recent_prompts, key, &tokens);
        if tokens.len() < MIN_SHARED_PREFIX_TOKENS {
            return;
        }
        let (merged_logits, merged_hidden, merged_planned) = if let Some(pos) = guard
            .entries
            .iter()
            .position(|e| e.key == *key && e.tokens == tokens)
        {
            let prev = guard.entries.remove(pos);
            (
                last_logits.or(prev.last_logits),
                prev.last_hidden,
                prev.is_planned,
            )
        } else {
            if guard.entries.len() >= MAX_SNAPSHOTS {
                evict_one_snapshot(&mut guard.entries);
            }
            (last_logits, None, false)
        };
        guard.entries.push(PrefixSnapshot {
            key: key.clone(),
            tokens,
            kv,
            last_logits: merged_logits,
            last_hidden: merged_hidden,
            is_planned: merged_planned,
        });
    }

    pub(crate) fn record_snapshot_hidden(
        &self,
        key: &PrefixCacheKey,
        tokens: Vec<u32>,
        kv: CanonicalKvState,
        last_hidden: Vec<f32>,
    ) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::push_recent(&mut guard.recent_prompts, key, &tokens);
        let (merged_logits, merged_planned) = if let Some(pos) = guard
            .entries
            .iter()
            .position(|e| e.key == *key && e.tokens == tokens)
        {
            let prev = guard.entries.remove(pos);
            (prev.last_logits, prev.is_planned)
        } else {
            if guard.entries.len() >= MAX_SNAPSHOTS {
                evict_one_snapshot(&mut guard.entries);
            }
            (None, false)
        };
        guard.entries.push(PrefixSnapshot {
            key: key.clone(),
            tokens,
            kv,
            last_logits: merged_logits,
            last_hidden: Some(last_hidden),
            is_planned: merged_planned,
        });
    }

    fn record_prefix_only(
        &self,
        key: &PrefixCacheKey,
        tokens: Vec<u32>,
        kv: CanonicalKvState,
        last_logits: Option<Vec<f32>>,
        is_planned: bool,
    ) {
        if tokens.len() < MIN_SHARED_PREFIX_TOKENS {
            return;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let (merged_logits, merged_hidden, merged_planned) = if let Some(pos) = guard
            .entries
            .iter()
            .position(|e| e.key == *key && e.tokens == tokens)
        {
            let prev = guard.entries.remove(pos);
            (
                last_logits.or(prev.last_logits),
                prev.last_hidden,
                prev.is_planned || is_planned,
            )
        } else {
            if guard.entries.len() >= MAX_SNAPSHOTS {
                evict_one_snapshot(&mut guard.entries);
            }
            (last_logits, None, is_planned)
        };
        guard.entries.push(PrefixSnapshot {
            key: key.clone(),
            tokens,
            kv,
            last_logits: merged_logits,
            last_hidden: merged_hidden,
            is_planned: merged_planned,
        });
    }

    pub(crate) fn record_last_prompt(&self, key: &PrefixCacheKey, tokens: &[u32]) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::push_recent(&mut guard.recent_prompts, key, tokens);
    }
}

fn evict_one_snapshot(entries: &mut Vec<PrefixSnapshot>) {
    if let Some(pos) = entries.iter().position(|e| !e.is_planned) {
        entries.remove(pos);
    } else if !entries.is_empty() {
        entries.remove(0);
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Whether `plan` can be snapshotted into a `CanonicalKvState` for prefix caching.
pub(crate) fn plan_supports_prefix_cache(runtime: &V3Runtime) -> bool {
    let plan = runtime.plan();
    plan.residual_topology.is_single_stream() && plan_continuation_geometry(plan).is_ok()
}

fn initial_kv_state(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    cache: &PrefixStateCache,
    key: &PrefixCacheKey,
    soft_prompt: Option<&SoftPromptState>,
) -> Result<CanonicalKvState, LqlError> {
    let Some(sp) = soft_prompt else {
        return Ok(CanonicalKvState::new());
    };
    if let Some(kv) = cache.cached_soft_base(key) {
        return Ok(kv);
    }
    let mut kv = CanonicalKvState::new();
    prefill_prepared_embeds(runtime.plan(), ops, &sp.embeds, runtime.backend(), &mut kv)
        .map_err(|e| LqlError::exec("soft-prompt prefix prefill failed", e))?;
    cache.record_soft_base(key, kv.clone());
    Ok(kv)
}

/// Acquire a `CanonicalKvState` positioned at `prefix_len <= max_prefix_len` for `prompt_ids`:
/// - Reuses the longest cached strict prefix snapshot if one matches;
/// - Advances through every uncached upfront planned trie LCP split point along `prompt_ids`,
///   snapshotting `CanonicalKvState` at each internal node (and optionally tapping
///   `layer_inputs[cap_l]` into RAM so `record_state_layer_tap` can stitch full-prompt
///   `layer_L` checkpoints to `--base-cache` without extra passes);
/// - Falls back to retroactive `recent_prompts` LCP detection when no batch plan covers it.
pub(crate) type PrefixAcquireOut = (CanonicalKvState, usize, Option<Vec<Vec<f32>>>);

#[allow(clippy::too_many_arguments)]
pub(crate) fn acquire_prefix_state_capturing(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    cache: &PrefixStateCache,
    key: &PrefixCacheKey,
    soft_prompt: Option<&SoftPromptState>,
    prompt_ids: &[u32],
    max_prefix_len: usize,
    capture_layer: Option<(&PreparedCache, usize, &str)>,
) -> Result<PrefixAcquireOut, LqlError> {
    let limit = max_prefix_len.min(prompt_ids.len().saturating_sub(1));
    let (cached_len, cached_kv) = match cache.find_longest_prefix(key, prompt_ids, limit) {
        Some((p, st)) => (p, Some(st)),
        None => (0, None),
    };
    let mut prefix_rows: Option<Vec<Vec<f32>>> = if cached_len > 0 {
        capture_layer
            .filter(|_| soft_prompt.is_none())
            .and_then(|(pc, cap_l, cap_fp)| {
                pc.get_state_layer_prefix(cap_fp, &prompt_ids[..cached_len], cap_l)
            })
    } else {
        None
    };

    let mut splits = cache.planned_split_lengths(prompt_ids, cached_len, limit);
    let mut is_planned_split = !splits.is_empty();
    if splits.is_empty() && cached_len == 0 {
        let lcp = cache.shared_prefix_with_recent(key, prompt_ids, limit);
        if lcp >= MIN_SHARED_PREFIX_TOKENS {
            splits.push(lcp);
            is_planned_split = false;
        }
    }

    if splits.is_empty() {
        if let Some(st) = cached_kv {
            return Ok((st, cached_len, prefix_rows));
        }
        let kv = initial_kv_state(runtime, ops, cache, key, soft_prompt)?;
        return Ok((kv, 0, None));
    }

    let mut kv = match cached_kv {
        Some(st) => st,
        None => initial_kv_state(runtime, ops, cache, key, soft_prompt)?,
    };
    let mut cur_len = cached_len;
    for split_len in splits {
        if split_len <= cur_len {
            continue;
        }
        let existing_split_rows =
            capture_layer
                .filter(|_| soft_prompt.is_none())
                .and_then(|(pc, cap_l, cap_fp)| {
                    pc.get_state_layer_prefix(cap_fp, &prompt_ids[..split_len], cap_l)
                });
        let need_tap = capture_layer.filter(|_| {
            soft_prompt.is_none()
                && existing_split_rows.is_none()
                && (cur_len == 0 || prefix_rows.as_ref().is_some_and(|r| r.len() == cur_len))
        });
        if let Some((pc, cap_l, cap_fp)) = need_tap {
            let mut tap_req = BatchTapRequest::default();
            tap_req.layer_inputs.insert(cap_l);
            let mut tap_out = BatchTapOutput::default();
            let _ = prefill_prepared_hidden_resumed(
                runtime.plan(),
                ops,
                &prompt_ids[cur_len..split_len],
                runtime.backend(),
                &mut kv,
                None,
                &mut |_| Ok(()),
                Some((&tap_req, &mut tap_out)),
            )
            .map_err(|e| LqlError::exec("v3 prefix tap prefill failed", e))?;
            if let Some(new_rows) = tap_out.layer_inputs.remove(&cap_l) {
                let stitched = if cur_len == 0 && new_rows.len() == split_len {
                    Some(new_rows.clone())
                } else if cur_len > 0 && new_rows.len() == split_len - cur_len {
                    prefix_rows.take().map(|mut full| {
                        full.extend(new_rows.iter().cloned());
                        full
                    })
                } else {
                    None
                };
                if let Some(full) = stitched {
                    pc.record_state_layer_prefix_ram(
                        cap_fp,
                        &prompt_ids[..split_len],
                        cap_l,
                        0,
                        full.clone(),
                    );
                    prefix_rows = Some(full);
                }
            }
        } else {
            let _ = prefill_prepared_hidden(
                runtime.plan(),
                ops,
                &prompt_ids[cur_len..split_len],
                runtime.backend(),
                &mut kv,
            )
            .map_err(|e| LqlError::exec("v3 prefix prefill failed", e))?;
            prefix_rows = existing_split_rows;
        }
        cache.record_prefix_only(
            key,
            prompt_ids[..split_len].to_vec(),
            kv.clone(),
            None,
            is_planned_split,
        );
        cur_len = split_len;
    }
    Ok((kv, cur_len, prefix_rows))
}

/// Acquire a `CanonicalKvState` positioned at `prefix_len <= max_prefix_len` for `prompt_ids`.
pub(crate) fn acquire_prefix_state(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    cache: &PrefixStateCache,
    key: &PrefixCacheKey,
    soft_prompt: Option<&SoftPromptState>,
    prompt_ids: &[u32],
    max_prefix_len: usize,
) -> Result<(CanonicalKvState, usize), LqlError> {
    let (kv, len, _) = acquire_prefix_state_capturing(
        runtime,
        ops,
        cache,
        key,
        soft_prompt,
        prompt_ids,
        max_prefix_len,
        None,
    )?;
    Ok((kv, len))
}

/// Acquire a resumed-layer (`start_layer > 0`) `CanonicalKvState` at the deepest cached or
/// planned LCP prefix along `prompt_ids`, so warm-disk `layer_L` resume stacks with batch
/// prefix-trie sharing across `start_layer..num_layers`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn acquire_resumed_prefix_state(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    cache: &PrefixStateCache,
    key: &PrefixCacheKey,
    start_layer: usize,
    prompt_ids: &[u32],
    layer_rows: &[Vec<f32>],
    max_prefix_len: usize,
) -> Result<(CanonicalKvState, usize), LqlError> {
    let limit = max_prefix_len.min(prompt_ids.len().saturating_sub(1));
    let (mut cur_len, mut kv) =
        match cache.find_longest_resumed_prefix(key, start_layer, prompt_ids, limit) {
            Some((p, st)) => (p, st),
            None => (0, CanonicalKvState::new()),
        };
    let splits = cache.planned_split_lengths(prompt_ids, cur_len, limit);
    for split_len in splits {
        if split_len <= cur_len {
            continue;
        }
        let resume = ResumePoint {
            next_layer: start_layer,
            hidden: Plane::Rows(layer_rows[cur_len..split_len].to_vec()),
        };
        let _ = prefill_prepared_hidden_resumed(
            runtime.plan(),
            ops,
            &prompt_ids[cur_len..split_len],
            runtime.backend(),
            &mut kv,
            Some(resume),
            &mut |_| Ok(()),
            None,
        )
        .map_err(|e| LqlError::exec("v3 resumed prefix prefill failed", e))?;
        cache.record_resumed_prefix(
            key,
            start_layer,
            prompt_ids[..split_len].to_vec(),
            kv.clone(),
        );
        cur_len = split_len;
    }
    Ok((kv, cur_len))
}

/// Prefill `prompt_ids` into a `CanonicalKvState` (reusing an exact cached match or shared
/// prefix snapshot, plus any active soft-prompt prefix) and return `(kv, last_logits)`.
pub(crate) fn prefill_for_generate_cached(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    cache: &PrefixStateCache,
    key: &PrefixCacheKey,
    soft_prompt: Option<&SoftPromptState>,
    prompt_ids: &[u32],
) -> Result<(CanonicalKvState, Vec<f32>), LqlError> {
    if let Some(hit) = cache.find_exact_with_logits(key, prompt_ids) {
        cache.record_last_prompt(key, prompt_ids);
        return Ok(hit);
    }
    let (mut kv, start) = acquire_prefix_state(
        runtime,
        ops,
        cache,
        key,
        soft_prompt,
        prompt_ids,
        prompt_ids.len().saturating_sub(1),
    )?;
    let out = prefill_prepared(
        runtime.plan(),
        ops,
        &prompt_ids[start..],
        runtime.backend(),
        &mut kv,
    )
    .map_err(|e| LqlError::exec("v3 prefill failed", e))?;
    let logits = out
        .logits
        .ok_or_else(|| LqlError::Execution("the component carries no output head".into()))?;
    cache.record_snapshot(key, prompt_ids.to_vec(), kv.clone(), Some(logits.clone()));
    Ok((kv, logits))
}
