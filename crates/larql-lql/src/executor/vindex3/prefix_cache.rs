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
    prefill_prepared_observed_resumed, prefill_prepared_observed_with_taps, BatchTapOutput,
    BatchTapRequest, Plane, ResumePoint,
};

use super::{PrefixCacheKey, PreparedCache, SoftPromptState, V3Runtime};
use crate::error::LqlError;

/// Minimum shared prefix length (in tokens) before splitting a prefill to snapshot the prefix.
const MIN_SHARED_PREFIX_TOKENS: usize = 4;
/// Maximum number of prefix snapshots kept resident in one session (keeps RAM bounded while
/// supporting interleaved multi-domain batches: 5-shot GSM8K, tool schemas, math pairs).
const MAX_SNAPSHOTS: usize = 16;
/// Number of recent prompts remembered for longest-common-prefix detection across interleaved ops.
const MAX_RECENT_PROMPTS: usize = 32;
/// Maximum number of frozen-prefix `(0..dirty_layer)` KV + residual checkpoints kept in RAM across
/// Reference / Candidate comparisons in one session.
const MAX_DIRTY_PREFIX_KV: usize = 32;

struct PrefixSnapshot {
    tokens: Vec<u32>,
    kv: CanonicalKvState,
    last_logits: Option<Vec<f32>>,
    last_hidden: Option<Vec<f32>>,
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
    key: Option<PrefixCacheKey>,
    soft_base: Option<CanonicalKvState>,
    entries: Vec<PrefixSnapshot>,
    recent_prompts: Vec<Vec<u32>>,
}

/// Thread-safe per-session cache of prefix `CanonicalKvState` snapshots.
#[derive(Default)]
pub(crate) struct PrefixStateCache {
    inner: Mutex<PrefixCacheInner>,
    /// Cross-overlay frozen-prefix `(0..dirty_layer)` KV + layer-input cache shared across
    /// Reference and Candidate checkpoints whose `0..dirty_layer` weights are identical.
    dirty_prefix_kv: Mutex<Vec<DirtyPrefixKvEntry>>,
}

impl PrefixStateCache {
    pub(crate) fn clear(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.key = None;
            guard.soft_base = None;
            guard.entries.clear();
            guard.recent_prompts.clear();
        }
        if let Ok(mut dguard) = self.dirty_prefix_kv.lock() {
            dguard.clear();
        }
    }

    pub(crate) fn get_dirty_prefix_kv(
        &self,
        prefix_fp: &str,
        layer: usize,
        sim_bf16: bool,
        tokens: &[u32],
    ) -> Option<(CanonicalKvState, Vec<Vec<f32>>)> {
        let mut guard = self.dirty_prefix_kv.lock().unwrap();
        let pos = guard.iter().rposition(|e| {
            e.layer == layer
                && e.sim_bf16 == sim_bf16
                && e.prefix_fp == prefix_fp
                && e.tokens.as_slice() == tokens
        })?;
        let hit = (
            guard[pos].kv.clone(),
            guard[pos].layer_input_rows.clone(),
        );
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
        let mut guard = self.dirty_prefix_kv.lock().unwrap();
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

    fn ensure_key(&self, key: &PrefixCacheKey) {
        let mut guard = self.inner.lock().unwrap();
        if guard.key.as_ref() != Some(key) {
            guard.key = Some(key.clone());
            guard.soft_base = None;
            guard.entries.clear();
            guard.recent_prompts.clear();
        }
    }

    fn push_recent(recent: &mut Vec<Vec<u32>>, tokens: &[u32]) {
        if tokens.len() < MIN_SHARED_PREFIX_TOKENS {
            return;
        }
        if let Some(pos) = recent.iter().position(|p| p.as_slice() == tokens) {
            let item = recent.remove(pos);
            recent.push(item);
            return;
        }
        if recent.len() >= MAX_RECENT_PROMPTS {
            recent.remove(0);
        }
        recent.push(tokens.to_vec());
    }

    fn find_exact_with_logits(
        &self,
        key: &PrefixCacheKey,
        tokens: &[u32],
    ) -> Option<(CanonicalKvState, Vec<f32>)> {
        let mut guard = self.inner.lock().unwrap();
        if guard.key.as_ref() != Some(key) {
            return None;
        }
        let pos = guard
            .entries
            .iter()
            .rposition(|e| e.tokens == tokens && e.last_logits.is_some())?;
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
        let guard = self.inner.lock().unwrap();
        if guard.key.as_ref() != Some(key) {
            return None;
        }
        guard.entries.iter().rev().find_map(|e| {
            if e.tokens == tokens {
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
        let mut guard = self.inner.lock().unwrap();
        if guard.key.as_ref() != Some(key) {
            return None;
        }
        let limit = max_prefix_len.min(tokens.len().saturating_sub(1));
        let best_idx = guard
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                !e.tokens.is_empty() && e.tokens.len() <= limit && tokens.starts_with(&e.tokens)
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
        let guard = self.inner.lock().unwrap();
        if guard.key.as_ref() != Some(key) {
            return 0;
        }
        let limit = max_prefix_len.min(tokens.len().saturating_sub(1));
        guard
            .recent_prompts
            .iter()
            .map(|prev| common_prefix_len(prev, tokens).min(limit))
            .max()
            .unwrap_or(0)
    }

    fn cached_soft_base(&self, key: &PrefixCacheKey) -> Option<CanonicalKvState> {
        let guard = self.inner.lock().unwrap();
        if guard.key.as_ref() != Some(key) {
            return None;
        }
        guard.soft_base.clone()
    }

    fn record_soft_base(&self, key: &PrefixCacheKey, kv: CanonicalKvState) {
        let mut guard = self.inner.lock().unwrap();
        if guard.key.as_ref() == Some(key) {
            guard.soft_base = Some(kv);
        }
    }

    pub(crate) fn record_snapshot(
        &self,
        key: &PrefixCacheKey,
        tokens: Vec<u32>,
        kv: CanonicalKvState,
        last_logits: Option<Vec<f32>>,
    ) {
        let mut guard = self.inner.lock().unwrap();
        if guard.key.as_ref() != Some(key) {
            return;
        }
        Self::push_recent(&mut guard.recent_prompts, &tokens);
        if tokens.len() < MIN_SHARED_PREFIX_TOKENS {
            return;
        }
        if let Some(pos) = guard.entries.iter().position(|e| e.tokens == tokens) {
            guard.entries.remove(pos);
        } else if guard.entries.len() >= MAX_SNAPSHOTS {
            guard.entries.remove(0);
        }
        guard.entries.push(PrefixSnapshot {
            tokens,
            kv,
            last_logits,
            last_hidden: None,
        });
    }

    pub(crate) fn record_snapshot_hidden(
        &self,
        key: &PrefixCacheKey,
        tokens: Vec<u32>,
        kv: CanonicalKvState,
        last_hidden: Vec<f32>,
    ) {
        let mut guard = self.inner.lock().unwrap();
        if guard.key.as_ref() != Some(key) {
            return;
        }
        Self::push_recent(&mut guard.recent_prompts, &tokens);
        if let Some(pos) = guard.entries.iter().position(|e| e.tokens == tokens) {
            guard.entries.remove(pos);
        } else if guard.entries.len() >= MAX_SNAPSHOTS {
            guard.entries.remove(0);
        }
        guard.entries.push(PrefixSnapshot {
            tokens,
            kv,
            last_logits: None,
            last_hidden: Some(last_hidden),
        });
    }

    fn record_prefix_only(
        &self,
        key: &PrefixCacheKey,
        tokens: Vec<u32>,
        kv: CanonicalKvState,
        last_logits: Option<Vec<f32>>,
    ) {
        if tokens.len() < MIN_SHARED_PREFIX_TOKENS {
            return;
        }
        let mut guard = self.inner.lock().unwrap();
        if guard.key.as_ref() != Some(key) {
            return;
        }
        if let Some(pos) = guard.entries.iter().position(|e| e.tokens == tokens) {
            guard.entries.remove(pos);
        } else if guard.entries.len() >= MAX_SNAPSHOTS {
            guard.entries.remove(0);
        }
        guard.entries.push(PrefixSnapshot {
            tokens,
            kv,
            last_logits,
            last_hidden: None,
        });
    }

    pub(crate) fn record_last_prompt(&self, key: &PrefixCacheKey, tokens: &[u32]) {
        let mut guard = self.inner.lock().unwrap();
        if guard.key.as_ref() == Some(key) {
            Self::push_recent(&mut guard.recent_prompts, tokens);
        }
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
/// - Otherwise, if `prompt_ids` shares a prefix of at least `MIN_SHARED_PREFIX_TOKENS` with
///   the previous prompt, prefills that shared prefix once (on top of any active soft prompt),
///   caches it, and returns it;
/// - Otherwise returns a fresh `CanonicalKvState` (prefilled with any active soft prompt).
pub(crate) fn acquire_prefix_state(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    cache: &PrefixStateCache,
    key: &PrefixCacheKey,
    soft_prompt: Option<&SoftPromptState>,
    prompt_ids: &[u32],
    max_prefix_len: usize,
) -> Result<(CanonicalKvState, usize), LqlError> {
    cache.ensure_key(key);
    let limit = max_prefix_len.min(prompt_ids.len().saturating_sub(1));
    if let Some((p, state)) = cache.find_longest_prefix(key, prompt_ids, limit) {
        return Ok((state, p));
    }
    let lcp = cache.shared_prefix_with_recent(key, prompt_ids, limit);
    if lcp >= MIN_SHARED_PREFIX_TOKENS {
        // If we already cached an even shorter strict prefix of `prompt_ids[..lcp]`, extend it
        // instead of prefilling from token 0!
        let (mut kv, base_len) = cache
            .find_longest_prefix(key, &prompt_ids[..lcp], lcp.saturating_sub(1))
            .map(|(p, st)| (st, p))
            .unwrap_or_else(|| {
                (
                    initial_kv_state(runtime, ops, cache, key, soft_prompt)
                        .unwrap_or_else(|_| CanonicalKvState::new()),
                    0,
                )
            });
        let _ = prefill_prepared_hidden(
            runtime.plan(),
            ops,
            &prompt_ids[base_len..lcp],
            runtime.backend(),
            &mut kv,
        )
        .map_err(|e| LqlError::exec("v3 prefix prefill failed", e))?;
        cache.record_prefix_only(key, prompt_ids[..lcp].to_vec(), kv.clone(), None);
        return Ok((kv, lcp));
    }
    let kv = initial_kv_state(runtime, ops, cache, key, soft_prompt)?;
    Ok((kv, 0))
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
    cache.ensure_key(key);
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

impl PreparedCache {
    /// Look up a frozen `0..dirty_layer` `(CanonicalKvState, layer_input_rows)` snapshot from
    /// RAM first, falling back to `--base-cache` / `--ref-cache` on disk and warming RAM on hit.
    pub(crate) fn get_dirty_prefix_kv(
        &self,
        plan: &larql_vindex::format::vindex3::opplan::ComponentOpPlan,
        prefix_fp: &str,
        layer: usize,
        sim_bf16: bool,
        tokens: &[u32],
    ) -> Option<(CanonicalKvState, Vec<Vec<f32>>)> {
        if let Some(hit) = self
            .prefix()
            .get_dirty_prefix_kv(prefix_fp, layer, sim_bf16, tokens)
        {
            return Some(hit);
        }
        let geom = plan_continuation_geometry(plan).ok()?;
        let (kv, rows) = self.disk_cache().lock().ok().and_then(|g| {
            g.as_ref()?.get_dirty_prefix_kv(prefix_fp, layer, sim_bf16, tokens, &geom)
        })?;
        if rows.len() != tokens.len() {
            return None;
        }
        self.prefix().put_dirty_prefix_kv(
            prefix_fp,
            layer,
            sim_bf16,
            tokens.to_vec(),
            kv.clone(),
            rows.clone(),
        );
        Some((kv, rows))
    }

    /// Persist a frozen `0..dirty_layer` `(CanonicalKvState, layer_input_rows)` snapshot into
    /// both session RAM and persistent `--base-cache` / `--ref-cache` on disk.
    pub(crate) fn put_dirty_prefix_kv(
        &self,
        prefix_fp: &str,
        layer: usize,
        sim_bf16: bool,
        tokens: Vec<u32>,
        kv: CanonicalKvState,
        layer_input_rows: Vec<Vec<f32>>,
    ) {
        if let Ok(guard) = self.disk_cache().lock() {
            if let Some(dc) = guard.as_ref() {
                dc.put_dirty_prefix_kv(prefix_fp, layer, sim_bf16, &tokens, &kv, &layer_input_rows);
            }
        }
        self.prefix()
            .put_dirty_prefix_kv(prefix_fp, layer, sim_bf16, tokens, kv, layer_input_rows);
    }
}

/// Prefill `prompt_ids` into a `CanonicalKvState` while sharing frozen `0..dirty_layer`
/// continuation state + residual inputs across checkpoints with identical `prefix_fp`
/// (backed by both RAM and persistent `--base-cache` / `--ref-cache` on disk).
///
/// - **Cache hit:** clones the cached `0..dirty_layer` `CanonicalKvState`, calls
///   `kv.reset_layers_from(dirty_layer)`, and executes ONLY `dirty_layer..num_layers` via
///   [`prefill_prepared_observed_resumed`], returning `(kv, logits, true)`.
/// - **Cache miss:** runs one full prefill tapping `layer_inputs[dirty_layer]`, stores
///   `(kv, layer_input_rows)` in RAM and disk cache for subsequent checkpoints/ops, and returns
///   `(kv, logits, false)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_with_dirty_layer_cache(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    prepared_cache: &PreparedCache,
    prefix_fp: &str,
    dirty_layer: usize,
    sim_bf16: bool,
    prompt_ids: &[u32],
) -> Result<(CanonicalKvState, Vec<f32>, bool), LqlError> {
    if let Some((mut kv, rows)) = prepared_cache.get_dirty_prefix_kv(
        runtime.plan(),
        prefix_fp,
        dirty_layer,
        sim_bf16,
        prompt_ids,
    ) {
        kv.reset_layers_from(dirty_layer);
        let out = prefill_prepared_observed_resumed(
            runtime.plan(),
            ops,
            prompt_ids,
            runtime.backend(),
            &mut kv,
            Some(ResumePoint {
                next_layer: dirty_layer,
                hidden: Plane::Rows(rows),
            }),
            &mut |_| Ok(()),
            None,
        )
        .map_err(|e| LqlError::exec("v3 dirty-layer resumed prefill failed", e))?;
        let logits = out
            .logits
            .ok_or_else(|| LqlError::Execution("the component carries no output head".into()))?;
        return Ok((kv, logits, true));
    }

    let mut kv = CanonicalKvState::new();
    let req = BatchTapRequest {
        layer_inputs: std::collections::BTreeSet::from([dirty_layer]),
        ..Default::default()
    };
    let mut taps = BatchTapOutput::default();
    let out = prefill_prepared_observed_with_taps(
        runtime.plan(),
        ops,
        prompt_ids,
        runtime.backend(),
        &mut kv,
        &mut |_| Ok(()),
        Some((&req, &mut taps)),
    )
    .map_err(|e| LqlError::exec("v3 dirty-layer capture prefill failed", e))?;
    let logits = out
        .logits
        .ok_or_else(|| LqlError::Execution("the component carries no output head".into()))?;
    if let Some(rows) = taps.layer_inputs.remove(&dirty_layer) {
        if rows.len() == prompt_ids.len() {
            prepared_cache.put_dirty_prefix_kv(
                prefix_fp,
                dirty_layer,
                sim_bf16,
                prompt_ids.to_vec(),
                kv.clone(),
                rows,
            );
        }
    }
    Ok((kv, logits, false))
}
