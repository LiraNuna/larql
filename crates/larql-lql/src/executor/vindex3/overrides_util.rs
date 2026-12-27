//! Override utility helpers (compose/execution override resolution, continuation selection,
//! layer residual capture, and top-k softmax) split out of `overrides.rs`.

use std::collections::HashMap;
use std::hash::Hash;

use larql_kv::{shipped_continuations, CanonicalFactory};
use larql_vindex::format::vindex3::opplan::exec::continuation_authority::ContinuationConfig;
use larql_vindex::format::vindex3::opplan::exec::continuation_registry::{
    ContinuationFactory, SelectedContinuation,
};
use larql_vindex::tokenizers::Tokenizer;

use super::{BaseLayerCheckpoint, V3Runtime};
use crate::error::LqlError;

/// Resumption payload for a DLA traversal entering at `next_layer = rl`:
/// - `Full`: full `[seq_len][hidden]` residual rows at layer `rl` (may still reuse a cached
///   prefix KV snapshot in `PrefixStateCache`).
/// - `SuffixWithKv`: only the `prompt_ids[prefix_len..]` residual rows at layer `rl`, paired
///   with the exact `PrefixContinuation` at `seq_len == prefix_len` already populated through
///   layers `>= rl` (captured directly during Stage-1 prefix-trie execution).
#[derive(Clone)]
pub(crate) enum DlaResumeCheckpoint {
    Full(std::sync::Arc<BaseLayerCheckpoint>),
    SuffixWithKv {
        prefix_len: usize,
        suffix_rows: Vec<Vec<f32>>,
        kv_at_prefix: Box<larql_kv::PrefixContinuation>,
        emb_last: Option<Vec<f32>>,
        post_attn_last: Vec<Vec<f32>>,
        post_layer_last: Vec<Vec<f32>>,
    },
}

impl DlaResumeCheckpoint {
    pub(crate) fn last_row(&self) -> Option<&Vec<f32>> {
        match self {
            Self::Full(c) => c.rows.last(),
            Self::SuffixWithKv { suffix_rows, .. } => suffix_rows.last(),
        }
    }

    pub(crate) fn emb_last(&self) -> Option<&Vec<f32>> {
        match self {
            Self::Full(c) => c.emb_last.as_ref(),
            Self::SuffixWithKv { emb_last, .. } => emb_last.as_ref(),
        }
    }

    pub(crate) fn post_attn_last(&self) -> &[Vec<f32>] {
        match self {
            Self::Full(c) => &c.post_attn_last,
            Self::SuffixWithKv { post_attn_last, .. } => post_attn_last,
        }
    }

    pub(crate) fn post_layer_last(&self) -> &[Vec<f32>] {
        match self {
            Self::Full(c) => &c.post_layer_last,
            Self::SuffixWithKv {
                post_layer_last, ..
            } => post_layer_last,
        }
    }

    pub(crate) fn satisfies_dla_layers(&self, rl: usize, req_layers: &[usize]) -> bool {
        req_layers.iter().all(|&l| l >= rl)
            || (self.emb_last().is_some()
                && self.post_attn_last().len() == rl
                && self.post_layer_last().len() == rl)
    }
}

/// Insert into a bounded RAM cache, evicting at most one existing entry instead of clearing
/// the entire map (which would drop concurrent workers' in-flight prefix entries).
pub(crate) fn insert_bounded<K: Eq + Hash + Clone, V>(
    map: &mut HashMap<K, V>,
    max: usize,
    key: K,
    val: V,
) {
    if map.len() >= max && !map.contains_key(&key) {
        if let Some(evict) = map.keys().next().cloned() {
            map.remove(&evict);
        }
    }
    map.insert(key, val);
}

/// The one raw-prompt encoder every V3 surface calls — the BOS rule
/// lives with it in larql-inference, not here.
pub(crate) use larql_inference::vindex3::encode_raw_prompt;

/// The overlay's compose edits as executor operand overrides — `None`
/// while no compose state exists, so callers keep the plain (bit-for-
/// bit identical) execution path.
pub(crate) fn compose_overrides(
    runtime: &V3Runtime,
    overlay: &larql_vindex::format::vindex3::knowledge::KnowledgeOverlay,
) -> Result<Option<larql_inference::vindex3::OperandOverrides>, LqlError> {
    if !overlay.has_vector_state() {
        return Ok(None);
    }
    overlay
        .operand_overrides(runtime.plan())
        .map(Some)
        .map_err(|e| LqlError::exec("failed to derive operand overrides", e))
}

/// What an EXECUTION of the session's program runs over: the replacements for its pending
/// stored-weight ops, or else its compose edits, or `None` when the overlay changes nothing
/// execution computes.
pub(crate) fn execution_overrides(
    runtime: &V3Runtime,
    overlay: &larql_vindex::format::vindex3::knowledge::KnowledgeOverlay,
) -> Result<Option<larql_inference::vindex3::OperandOverrides>, LqlError> {
    match overlay.live_weight_overrides() {
        Ok(Some(overrides)) => Ok(Some(overrides)),
        Ok(None) => compose_overrides(runtime, overlay),
        Err(refusal) => Err(LqlError::Execution(format!(
            "refused: stored-weight ops are pending in this session and cannot be executed, and \
             the stored weights will not be executed in their place: {refusal}"
        ))),
    }
}

/// End an execution by refusing its result unless every patched tensor was read through the
/// operand seam: a tensor loaded from the container instead means the run was not the patched
/// model.
pub(crate) fn confirm_patched_weights_ran(
    overrides: Option<&larql_inference::vindex3::OperandOverrides>,
) -> Result<(), LqlError> {
    match overrides {
        Some(overrides) => overrides
            .ensure_patched_read()
            .map_err(|e| LqlError::exec("refused: no result is reported", e)),
        None => Ok(()),
    }
}

pub(crate) fn capture_layer_residual(
    runtime: &V3Runtime,
    tokenizer: &Tokenizer,
    prompt: &str,
    layer: usize,
    overrides: Option<&larql_inference::vindex3::OperandOverrides>,
    bos: Option<u32>,
) -> Result<Vec<f32>, LqlError> {
    let prompt_ids = encode_raw_prompt(tokenizer, prompt, bos)?;
    let mut captured: Option<Vec<f32>> = None;
    let mut sink = |event: larql_inference::vindex3::PlaneEvent| {
        if let larql_inference::vindex3::PlaneEvent::Layer { index, trace } = event {
            if index == layer {
                captured = trace.ffn_input.last().cloned();
            }
        }
        Ok(())
    };
    let continuation = v3_continuation(runtime)?;
    match overrides {
        Some(overrides) => {
            runtime.execute_streaming_overlaid(&prompt_ids, overrides, &continuation, &mut sink)
        }
        None => runtime.execute_streaming(&prompt_ids, &continuation, &mut sink),
    }
    .map_err(|e| LqlError::exec("v3 capture pass failed", e))?;
    confirm_patched_weights_ran(overrides)?;
    captured.ok_or_else(|| LqlError::Execution(format!("no residual captured at layer {layer}")))
}

/// LQL's continuation provider — the canonical cache, named by its
/// factory's identity (CONTINUATION-PLUGIN-1, C3) and selected against the
/// runtime's program before anything runs.
pub(crate) fn v3_continuation(runtime: &V3Runtime) -> Result<SelectedContinuation, LqlError> {
    runtime
        .select_continuation(
            &shipped_continuations(),
            &CanonicalFactory.identity(),
            &ContinuationConfig::empty(),
        )
        .map_err(|e| LqlError::exec("v3 continuation selection failed", e))
}

/// Softmax over the logits, then the top-k `(token_id, probability)`
/// pairs, ties keeping the lower id (the greedy sampler's rule).
pub(crate) fn top_k_probs(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut scored: Vec<(u32, f32)> = exps
        .iter()
        .enumerate()
        .map(|(id, &e)| (id as u32, e / sum))
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(k);
    scored
}

impl super::PreparedCache {
    pub(crate) fn get_rollout_ref(
        &self,
        state_fp: &str,
        cache_key: &str,
    ) -> Option<std::sync::Arc<super::diff_rollout::CachedRefRollout>> {
        if let Some(hit) = self
            .rollout_ref_cache
            .lock()
            .ok()
            .and_then(|g| g.get(cache_key).cloned())
        {
            return Some(hit);
        }
        let disk_hit: super::diff_rollout::CachedRefRollout =
            self.disk_cache().lock().ok().and_then(|g| {
                let dc = g.as_ref()?;
                let fname = format!("rollout_{}_{cache_key}.json", dc.fingerprint());
                dc.get_json(state_fp, &fname)
            })?;
        let arc = std::sync::Arc::new(disk_hit);
        if let Ok(mut guard) = self.rollout_ref_cache.lock() {
            if guard.len() >= 128 {
                guard.clear();
            }
            guard.insert(cache_key.to_string(), std::sync::Arc::clone(&arc));
        }
        Some(arc)
    }

    pub(crate) fn put_rollout_ref(
        &self,
        state_fp: &str,
        cache_key: String,
        val: super::diff_rollout::CachedRefRollout,
    ) -> std::sync::Arc<super::diff_rollout::CachedRefRollout> {
        if let Ok(guard) = self.disk_cache().lock() {
            if let Some(dc) = guard.as_ref() {
                let fname = format!("rollout_{}_{cache_key}.json", dc.fingerprint());
                dc.put_json(state_fp, &fname, &val);
            }
        }
        let arc = std::sync::Arc::new(val);
        if let Ok(mut guard) = self.rollout_ref_cache.lock() {
            if guard.len() >= 128 && !guard.contains_key(&cache_key) {
                guard.clear();
            }
            guard.insert(cache_key, std::sync::Arc::clone(&arc));
        }
        arc
    }

    pub(crate) fn get_disk_json<T: serde::de::DeserializeOwned>(
        &self,
        fp: &str,
        name: &str,
    ) -> Option<T> {
        self.disk_cache().lock().ok()?.as_ref()?.get_json(fp, name)
    }

    pub(crate) fn put_disk_json<T: serde::Serialize>(&self, fp: &str, name: &str, val: &T) {
        if let Ok(g) = self.disk_cache().lock() {
            if let Some(dc) = g.as_ref() {
                dc.put_json(fp, name, val);
            }
        }
    }

    pub(crate) fn get_banked_overlay(
        &self,
        key: &str,
    ) -> Option<std::sync::Arc<larql_vindex::format::vindex3::knowledge::ExternalWeightOverlay>>
    {
        self.overlay_bank
            .lock()
            .ok()
            .and_then(|g| g.get(key).cloned())
    }

    pub(crate) fn put_banked_overlay(
        &self,
        key: String,
        overlay: std::sync::Arc<larql_vindex::format::vindex3::knowledge::ExternalWeightOverlay>,
    ) {
        if let Ok(mut g) = self.overlay_bank.lock() {
            insert_bounded(&mut g, 16, key, overlay);
        }
    }

    pub(crate) fn get_seq_kl_ref_normed(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        s_pos: usize,
        e_pos: usize,
    ) -> Option<Vec<Vec<f32>>> {
        self.disk_cache().lock().ok().and_then(|g| {
            g.as_ref()
                .and_then(|dc| dc.get_seq_kl_normed(state_fp, prompt_ids, s_pos, e_pos))
        })
    }

    pub(crate) fn put_seq_kl_ref_normed(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        s_pos: usize,
        e_pos: usize,
        rows: &[Vec<f32>],
    ) {
        if let Ok(guard) = self.disk_cache().lock() {
            if let Some(dc) = guard.as_ref() {
                dc.put_seq_kl_normed(state_fp, prompt_ids, s_pos, e_pos, rows);
            }
        }
    }

    pub(crate) fn get_state_hidden(&self, state_fp: &str, prompt_ids: &[u32]) -> Option<Vec<f32>> {
        let key = (state_fp.to_string(), prompt_ids.to_vec());
        if let Some(hit) = self
            .state_hidden_cache
            .lock()
            .ok()
            .and_then(|g| g.get(&key).cloned())
        {
            return Some(hit);
        }
        let disk_hit = self.disk_cache().lock().ok().and_then(|g| {
            g.as_ref()
                .and_then(|dc| dc.get_hidden(state_fp, prompt_ids))
        })?;
        if let Ok(mut guard) = self.state_hidden_cache.lock() {
            insert_bounded(&mut guard, 512, key, disk_hit.clone());
        }
        Some(disk_hit)
    }

    pub(crate) fn put_state_hidden(&self, state_fp: &str, prompt_ids: Vec<u32>, hidden: Vec<f32>) {
        if let Ok(guard) = self.disk_cache().lock() {
            if let Some(dc) = guard.as_ref() {
                dc.put_hidden(state_fp, &prompt_ids, &hidden);
            }
        }
        if let Ok(mut guard) = self.state_hidden_cache.lock() {
            insert_bounded(&mut guard, 512, (state_fp.to_string(), prompt_ids), hidden);
        }
    }

    pub(crate) fn set_ref_overlay(&self, slot: super::ref_overlay::RefOverlaySlot) {
        if let Ok(mut g) = self.ref_overlay.lock() {
            *g = Some(std::sync::Arc::new(slot));
        }
    }

    pub(crate) fn clear_ref_overlay(&self) -> bool {
        self.ref_overlay
            .lock()
            .map(|mut g| g.take().is_some())
            .unwrap_or(false)
    }

    pub(crate) fn ref_overlay(&self) -> Option<std::sync::Arc<super::ref_overlay::RefOverlaySlot>> {
        self.ref_overlay.lock().ok().and_then(|g| g.clone())
    }

    pub(crate) fn set_resume_overlay(&self, slot: super::ref_overlay::ResumeParentSlot) {
        if let Ok(mut g) = self.resume_overlay.lock() {
            *g = Some(std::sync::Arc::new(slot));
        }
    }

    pub(crate) fn clear_resume_overlay(&self) -> bool {
        self.resume_overlay
            .lock()
            .map(|mut g| g.take().is_some())
            .unwrap_or(false)
    }

    pub(crate) fn resume_overlay(
        &self,
    ) -> Option<std::sync::Arc<super::ref_overlay::ResumeParentSlot>> {
        self.resume_overlay.lock().ok().and_then(|g| g.clone())
    }

    pub(crate) fn get_state_attn_row(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        layer: usize,
        query_pos: usize,
    ) -> Option<Vec<f32>> {
        let key = (state_fp.to_string(), prompt_ids.to_vec(), layer, query_pos);
        if let Some(hit) = self
            .state_attn_cache
            .lock()
            .ok()
            .and_then(|g| g.get(&key).cloned())
        {
            return Some(hit);
        }
        let disk_hit = self.disk_cache().lock().ok().and_then(|g| {
            g.as_ref()
                .and_then(|dc| dc.get_attn_row(state_fp, prompt_ids, layer, query_pos))
        })?;
        if let Ok(mut guard) = self.state_attn_cache.lock() {
            insert_bounded(&mut guard, 64, key, disk_hit.clone());
        }
        Some(disk_hit)
    }

    pub(crate) fn put_state_attn_row(
        &self,
        state_fp: &str,
        prompt_ids: Vec<u32>,
        layer: usize,
        query_pos: usize,
        weights: Vec<f32>,
    ) {
        if let Ok(guard) = self.disk_cache().lock() {
            if let Some(dc) = guard.as_ref() {
                dc.put_attn_row(state_fp, &prompt_ids, layer, query_pos, &weights);
            }
        }
        if let Ok(mut guard) = self.state_attn_cache.lock() {
            insert_bounded(
                &mut guard,
                64,
                (state_fp.to_string(), prompt_ids, layer, query_pos),
                weights,
            );
        }
    }
}
