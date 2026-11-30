//! Override composition, residual capture and continuation for VINDEX3.

use std::sync::{Arc, Mutex};

use crate::error::LqlError;
use larql_kv::{shipped_continuations, CanonicalFactory};
use larql_vindex::format::vindex3::knowledge::{ExternalWeightOverlay, KnowledgeOverlay};
use larql_vindex::format::vindex3::opplan::exec::continuation_authority::ContinuationConfig;
use larql_vindex::format::vindex3::opplan::exec::continuation_registry::{
    ContinuationFactory, SelectedContinuation,
};
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use larql_vindex::tokenizers::Tokenizer;

/// Cache key uniquely identifying the resident `PreparedOperands` for a VINDEX3 session:
/// every live patched tensor's `(name, sha256)` in order (empty for unpatched base weights).
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct PreparedCacheKey {
    patched_tensors: Vec<(String, String)>,
}

impl PreparedCacheKey {
    pub(crate) fn from_patched(patched_tensors: Vec<(String, String)>) -> Self {
        Self { patched_tensors }
    }

    pub(crate) fn patched_tensors(&self) -> &[(String, String)] {
        &self.patched_tensors
    }
}

/// Cache key uniquely identifying a `PrefixStateCache` epoch: active weight digests plus any
/// active continuous soft-prompt digest.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct PrefixCacheKey {
    pub weights: PreparedCacheKey,
    pub soft_prompt_sha256: Option<String>,
}

pub(crate) struct CachedPrepared {
    key: PreparedCacheKey,
    operands: Arc<PreparedOperands>,
}

/// Cache key uniquely identifying a cached Base `DlaReport` (independent of any active overlay
/// or soft prompt, since the bound Base container is immutable for the lifetime of `USE`).
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct BaseDlaCacheKey {
    pub prompt_ids: Vec<u32>,
    pub token_id_a: u32,
    pub token_id_b: u32,
    pub layers: Vec<usize>,
    pub want_columns: bool,
    pub want_heads: bool,
    pub want_channels: bool,
}

const MAX_BASE_HIDDEN_ENTRIES: usize = 512;
const MAX_BASE_DLA_ENTRIES: usize = 128;
const MAX_BASE_LAYER_ENTRIES: usize = 48;
const MAX_SEQ_KL_REF_ENTRIES: usize = 12;

/// Cached residual entering a layer boundary `L` for Base (or a Reference overlay), allowing
/// sparse overlays whose `first_dirty_layer >= L` to resume directly at `L` with bit-exact parity.
#[derive(Clone)]
pub(crate) struct BaseLayerCheckpoint {
    /// Full `[seq_len][hidden]` residual entering `plan.layers[L]`.
    pub rows: Vec<Vec<f32>>,
    /// Last-position embedding residual (`[hidden]`) for exact DLA telescoping.
    pub emb_last: Option<Vec<f32>>,
    /// Last-position `post_attention` residuals for layers `0..L`.
    pub post_attn_last: Vec<Vec<f32>>,
    /// Last-position `post_layer` residuals for layers `0..L`.
    pub post_layer_last: Vec<Vec<f32>>,
}

type StateHiddenMap = std::collections::HashMap<(String, Vec<u32>), Vec<f32>>;
type StateDlaMap = std::collections::HashMap<(String, BaseDlaCacheKey), super::DlaReport>;
type StateLayerMap = std::collections::HashMap<(String, Vec<u32>, usize), Arc<BaseLayerCheckpoint>>;
type OverlayBankMap = std::collections::HashMap<String, Arc<ExternalWeightOverlay>>;
type OverlaySnapshotMap = std::collections::HashMap<String, Option<Arc<ExternalWeightOverlay>>>;
type SeqKlRefKey = (String, Vec<u32>, usize, usize);
type SeqKlRefLogitsMap = std::collections::HashMap<SeqKlRefKey, Arc<Vec<Vec<f32>>>>;

/// Session-resident cache of lowered `PreparedOperands`, active soft-prompt embeddings,
/// persistent state-keyed (Base + any overlay/soft-prompt fingerprint) hidden-state / DLA /
/// layer-boundary caches, pre-loaded overlay bank for zero-I/O `blend_overlays`, named in-RAM
/// overlay snapshots, cached Reference `diff_seq_kl` logits, and shared-prefix snapshots.
#[derive(Default)]
pub(crate) struct PreparedCache {
    base: Mutex<Option<Arc<PreparedOperands>>>,
    patched: Mutex<Option<CachedPrepared>>,
    soft_prompt: Mutex<Option<Arc<super::SoftPromptState>>>,
    state_hidden_cache: Mutex<StateHiddenMap>,
    state_dla_cache: Mutex<StateDlaMap>,
    state_layer_cache: Mutex<StateLayerMap>,
    seq_kl_ref_logits: Mutex<SeqKlRefLogitsMap>,
    overlay_bank: Mutex<OverlayBankMap>,
    overlay_snapshots: Mutex<OverlaySnapshotMap>,
    ref_overlay: Mutex<Option<Arc<super::ref_overlay::RefOverlaySlot>>>,
    disk_cache: Mutex<Option<super::disk_cache::DiskBaseCache>>,
    prefix: super::prefix_cache::PrefixStateCache,
}

impl PreparedCache {
    /// Attach or detach a persistent on-disk Base cache directory for this bound container.
    pub(crate) fn configure_disk_cache(
        &self,
        dir: Option<std::path::PathBuf>,
        container_path: &std::path::Path,
        rep_source: larql_vindex::format::vindex3::opplan::exec::operands::RepresentationSource,
    ) {
        if let Ok(mut guard) = self.disk_cache.lock() {
            *guard =
                dir.map(|d| super::disk_cache::DiskBaseCache::new(d, container_path, rep_source));
        }
    }

    /// Drop the active patched image and prefix snapshots while keeping the unpatched `base`
    /// image and immutable Base hidden/DLA caches resident across overlay swaps.
    pub(crate) fn clear_patched(&self) {
        if let Ok(mut guard) = self.patched.lock() {
            *guard = None;
        }
        self.prefix.clear();
    }

    /// Install an already-prepared `PreparedOperands` directly as the active patched image
    /// (used by `restore_ref_overlay` for `< 1 ms` zero-relowering RAM resets).
    pub(crate) fn set_patched_direct(
        &self,
        key: PreparedCacheKey,
        operands: Arc<PreparedOperands>,
    ) {
        if let Ok(mut guard) = self.patched.lock() {
            *guard = Some(CachedPrepared { key, operands });
        }
        self.prefix.clear();
    }

    pub(crate) fn save_overlay_snapshot(
        &self,
        name: String,
        ov: Option<Arc<ExternalWeightOverlay>>,
    ) {
        if let Ok(mut guard) = self.overlay_snapshots.lock() {
            guard.insert(name, ov);
        }
    }

    pub(crate) fn get_overlay_snapshot(
        &self,
        name: &str,
    ) -> Option<Option<Arc<ExternalWeightOverlay>>> {
        self.overlay_snapshots
            .lock()
            .ok()
            .and_then(|g| g.get(name).cloned())
    }

    pub(crate) fn get_seq_kl_ref_logits(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        s_pos: usize,
        e_pos: usize,
    ) -> Option<Arc<Vec<Vec<f32>>>> {
        let key = (state_fp.to_string(), prompt_ids.to_vec(), s_pos, e_pos);
        self.seq_kl_ref_logits
            .lock()
            .ok()
            .and_then(|g| g.get(&key).cloned())
    }

    pub(crate) fn put_seq_kl_ref_logits(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        s_pos: usize,
        e_pos: usize,
        logits: Vec<Vec<f32>>,
    ) -> Arc<Vec<Vec<f32>>> {
        let arc = Arc::new(logits);
        if let Ok(mut guard) = self.seq_kl_ref_logits.lock() {
            let key = (state_fp.to_string(), prompt_ids.to_vec(), s_pos, e_pos);
            if guard.len() >= MAX_SEQ_KL_REF_ENTRIES && !guard.contains_key(&key) {
                guard.clear();
            }
            guard.insert(key, Arc::clone(&arc));
        }
        arc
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
        let disk_hit = self.disk_cache.lock().ok().and_then(|g| {
            g.as_ref()
                .and_then(|dc| dc.get_hidden(state_fp, prompt_ids))
        })?;
        if let Ok(mut guard) = self.state_hidden_cache.lock() {
            if guard.len() >= MAX_BASE_HIDDEN_ENTRIES {
                guard.clear();
            }
            guard.insert(key, disk_hit.clone());
        }
        Some(disk_hit)
    }

    pub(crate) fn put_state_hidden(&self, state_fp: &str, prompt_ids: Vec<u32>, hidden: Vec<f32>) {
        if let Ok(guard) = self.disk_cache.lock() {
            if let Some(dc) = guard.as_ref() {
                dc.put_hidden(state_fp, &prompt_ids, &hidden);
            }
        }
        if let Ok(mut guard) = self.state_hidden_cache.lock() {
            let key = (state_fp.to_string(), prompt_ids);
            if guard.len() >= MAX_BASE_HIDDEN_ENTRIES && !guard.contains_key(&key) {
                guard.clear();
            }
            guard.insert(key, hidden);
        }
    }

    pub(crate) fn get_state_dla(
        &self,
        state_fp: &str,
        key: &BaseDlaCacheKey,
    ) -> Option<super::DlaReport> {
        let full_key = (state_fp.to_string(), key.clone());
        if let Some(hit) = self
            .state_dla_cache
            .lock()
            .ok()
            .and_then(|g| g.get(&full_key).cloned())
        {
            return Some(hit);
        }
        let disk_hit = self
            .disk_cache
            .lock()
            .ok()
            .and_then(|g| g.as_ref().and_then(|dc| dc.get_dla(state_fp, key)))?;
        if let Ok(mut guard) = self.state_dla_cache.lock() {
            if guard.len() >= MAX_BASE_DLA_ENTRIES {
                guard.clear();
            }
            guard.insert(full_key, disk_hit.clone());
        }
        Some(disk_hit)
    }

    pub(crate) fn put_state_dla(
        &self,
        state_fp: &str,
        key: BaseDlaCacheKey,
        report: super::DlaReport,
    ) {
        if let Ok(guard) = self.disk_cache.lock() {
            if let Some(dc) = guard.as_ref() {
                dc.put_dla(state_fp, &key, &report);
            }
        }
        if let Ok(mut guard) = self.state_dla_cache.lock() {
            let full_key = (state_fp.to_string(), key);
            if guard.len() >= MAX_BASE_DLA_ENTRIES && !guard.contains_key(&full_key) {
                guard.clear();
            }
            guard.insert(full_key, report);
        }
    }

    pub(crate) fn get_state_layer_exact(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        layer: usize,
    ) -> Option<Arc<BaseLayerCheckpoint>> {
        let full_key = (state_fp.to_string(), prompt_ids.to_vec(), layer);
        if let Some(hit) = self
            .state_layer_cache
            .lock()
            .ok()
            .and_then(|g| g.get(&full_key).cloned())
        {
            return Some(hit);
        }
        let disk_hit = self.disk_cache.lock().ok().and_then(|g| {
            g.as_ref()
                .and_then(|dc| dc.get_layer_exact(state_fp, prompt_ids, layer))
        })?;
        let arc = Arc::new(disk_hit);
        if let Ok(mut guard) = self.state_layer_cache.lock() {
            if guard.len() >= MAX_BASE_LAYER_ENTRIES {
                guard.clear();
            }
            guard.insert(full_key, Arc::clone(&arc));
        }
        Some(arc)
    }

    /// Highest cached layer-input checkpoint `0 < layer <= max_layer` for `state_fp` and `prompt_ids`.
    pub(crate) fn get_state_layer_at_most(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        max_layer: usize,
    ) -> Option<(usize, Arc<BaseLayerCheckpoint>)> {
        if max_layer == 0 {
            return None;
        }
        let ram_best = self.state_layer_cache.lock().ok().and_then(|guard| {
            guard
                .iter()
                .filter(|((fp, ids, l), _)| {
                    fp == state_fp && *l > 0 && *l <= max_layer && ids.as_slice() == prompt_ids
                })
                .max_by_key(|((_, _, l), _)| *l)
                .map(|((_, _, l), ckpt)| (*l, Arc::clone(ckpt)))
        });
        if ram_best.as_ref().is_some_and(|(l, _)| *l == max_layer) {
            return ram_best;
        }
        let disk_best = self.disk_cache.lock().ok().and_then(|g| {
            g.as_ref()
                .and_then(|dc| dc.get_layer_at_most(state_fp, prompt_ids, max_layer))
        });
        match (ram_best, disk_best) {
            (Some((rl, rckpt)), Some((dl, _))) if rl >= dl => Some((rl, rckpt)),
            (_, Some((dl, dckpt))) => {
                let arc = Arc::new(dckpt);
                if let Ok(mut guard) = self.state_layer_cache.lock() {
                    if guard.len() >= MAX_BASE_LAYER_ENTRIES {
                        guard.clear();
                    }
                    guard.insert(
                        (state_fp.to_string(), prompt_ids.to_vec(), dl),
                        Arc::clone(&arc),
                    );
                }
                Some((dl, arc))
            }
            (ram, None) => ram,
        }
    }

    pub(crate) fn put_state_layer(
        &self,
        state_fp: &str,
        prompt_ids: Vec<u32>,
        layer: usize,
        ckpt: BaseLayerCheckpoint,
    ) {
        if layer == 0 {
            return;
        }
        if let Ok(guard) = self.disk_cache.lock() {
            if let Some(dc) = guard.as_ref() {
                dc.put_layer(state_fp, &prompt_ids, layer, &ckpt);
            }
        }
        if let Ok(mut guard) = self.state_layer_cache.lock() {
            let key = (state_fp.to_string(), prompt_ids, layer);
            if guard.len() >= MAX_BASE_LAYER_ENTRIES && !guard.contains_key(&key) {
                guard.clear();
            }
            guard.insert(key, Arc::new(ckpt));
        }
    }

    /// Look up causal prefix rows `0..prefix_ids.len()` at `layer` from any cached checkpoint for
    /// `state_fp` whose prompt starts with `prefix_ids`.
    pub(crate) fn get_state_layer_prefix(
        &self,
        state_fp: &str,
        prefix_ids: &[u32],
        layer: usize,
    ) -> Option<Vec<Vec<f32>>> {
        if prefix_ids.is_empty() || layer == 0 {
            return None;
        }
        if let Some(exact) = self.get_state_layer_exact(state_fp, prefix_ids, layer) {
            if exact.rows.len() == prefix_ids.len() {
                return Some(exact.rows.clone());
            }
        }
        let guard = self.state_layer_cache.lock().ok()?;
        guard
            .iter()
            .find(|((fp, ids, l), ckpt)| {
                fp == state_fp
                    && *l == layer
                    && ids.len() >= prefix_ids.len()
                    && ckpt.rows.len() >= prefix_ids.len()
                    && ids[..prefix_ids.len()] == *prefix_ids
            })
            .map(|(_, ckpt)| ckpt.rows[..prefix_ids.len()].to_vec())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_state_layer_tap(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        layer: usize,
        prefix_len: usize,
        new_rows: Vec<Vec<f32>>,
        emb_last: Option<Vec<f32>>,
        post_attn: &[Option<Vec<f32>>],
        post_layer: &[Option<Vec<f32>>],
    ) {
        let full_rows = if prefix_len == 0 && new_rows.len() == prompt_ids.len() {
            Some(new_rows)
        } else if prefix_len > 0 && new_rows.len() == prompt_ids.len() - prefix_len {
            self.get_state_layer_prefix(state_fp, &prompt_ids[..prefix_len], layer)
                .map(|mut full| {
                    full.reserve(new_rows.len());
                    full.extend(new_rows);
                    full
                })
        } else {
            None
        };
        let Some(rows) = full_rows else { return };
        let pa: Vec<Vec<f32>> = post_attn.iter().take(layer).flatten().cloned().collect();
        let pl: Vec<Vec<f32>> = post_layer.iter().take(layer).flatten().cloned().collect();
        let (post_attn_last, post_layer_last) = if pa.len() == layer && pl.len() == layer {
            (pa, pl)
        } else {
            (Vec::new(), Vec::new())
        };
        self.put_state_layer(
            state_fp,
            prompt_ids.to_vec(),
            layer,
            BaseLayerCheckpoint {
                rows,
                emb_last,
                post_attn_last,
                post_layer_last,
            },
        );
    }

    pub(crate) fn set_soft_prompt(&self, state: super::SoftPromptState) {
        if let Ok(mut guard) = self.soft_prompt.lock() {
            *guard = Some(Arc::new(state));
        }
        self.prefix.clear();
    }

    pub(crate) fn clear_soft_prompt(&self) -> bool {
        let had = self
            .soft_prompt
            .lock()
            .map(|mut guard| guard.take().is_some())
            .unwrap_or(false);
        self.prefix.clear();
        had
    }

    pub(crate) fn soft_prompt(&self) -> Option<Arc<super::SoftPromptState>> {
        self.soft_prompt
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(Arc::clone))
    }

    pub(crate) fn prefix_key(&self, weights: PreparedCacheKey) -> PrefixCacheKey {
        PrefixCacheKey {
            weights,
            soft_prompt_sha256: self.soft_prompt().map(|sp| sp.sha256.clone()),
        }
    }

    pub(crate) fn prefix(&self) -> &super::prefix_cache::PrefixStateCache {
        &self.prefix
    }

    pub(crate) fn get_banked_overlay(&self, key: &str) -> Option<Arc<ExternalWeightOverlay>> {
        self.overlay_bank
            .lock()
            .ok()
            .and_then(|g| g.get(key).cloned())
    }

    pub(crate) fn put_banked_overlay(&self, key: String, overlay: Arc<ExternalWeightOverlay>) {
        if let Ok(mut g) = self.overlay_bank.lock() {
            if g.len() >= 16 && !g.contains_key(&key) {
                g.clear();
            }
            g.insert(key, overlay);
        }
    }

    pub(crate) fn set_ref_overlay(&self, slot: super::ref_overlay::RefOverlaySlot) {
        if let Ok(mut g) = self.ref_overlay.lock() {
            *g = Some(Arc::new(slot));
        }
    }

    pub(crate) fn clear_ref_overlay(&self) -> bool {
        self.ref_overlay
            .lock()
            .map(|mut g| g.take().is_some())
            .unwrap_or(false)
    }

    pub(crate) fn ref_overlay(&self) -> Option<Arc<super::ref_overlay::RefOverlaySlot>> {
        self.ref_overlay.lock().ok().and_then(|g| g.clone())
    }
}

pub(crate) type SessionPrepared = (
    Arc<PreparedOperands>,
    Option<larql_inference::vindex3::OperandOverrides>,
    Option<PreparedCacheKey>,
);

/// Resolve and return resident [`PreparedOperands`] for the session's current weight state,
/// reusing the cached image when the live patched-tensor digests match, incrementally reusing
/// untouched layers from `base` when a patch is active, and verifying every patched tensor was
/// read through the operand seam on a cache miss.
/// Compose vector edits bypass both the operand and prefix caches (`cache_key == None`).
pub(crate) fn prepared_operands_for_session(
    runtime: &V3Runtime,
    overlay: &KnowledgeOverlay,
    cache: &PreparedCache,
) -> Result<SessionPrepared, LqlError> {
    let overrides = execution_overrides(runtime, overlay)?;
    if overlay.has_vector_state() {
        let source = match &overrides {
            Some(ov) => OperandSource::overlaid(runtime.store(), ov),
            None => runtime.operands(),
        };
        let ops = PreparedOperands::load(
            runtime.plan(),
            source,
            runtime.backend(),
            ExecutionSlice::Full,
        )
        .map_err(|e| LqlError::exec("prepare operands failed", e))?;
        confirm_patched_weights_ran(overrides.as_ref())?;
        return Ok((Arc::new(ops), overrides, None));
    }

    let patched_tensors = match overlay.live_weights() {
        Ok(Some(view)) => view
            .tensors()
            .iter()
            .map(|t| (t.tensor.clone(), t.sha256.clone()))
            .collect(),
        Ok(None) => Vec::new(),
        Err(refusal) => {
            return Err(LqlError::Execution(format!(
                "refused: stored-weight ops are pending in this session and cannot be executed, \
                 and the stored weights will not be executed in their place: {refusal}"
            )));
        }
    };
    let key = PreparedCacheKey { patched_tensors };

    // Unpatched base model path: reuse `cache.base` directly (0ms on DISCARD WEIGHT EDITS).
    if key.patched_tensors.is_empty() {
        if let Some(base) = cache.base.lock().unwrap().as_ref() {
            return Ok((Arc::clone(base), overrides, Some(key)));
        }
        let ops = Arc::new(
            PreparedOperands::load(
                runtime.plan(),
                runtime.operands(),
                runtime.backend(),
                ExecutionSlice::Full,
            )
            .map_err(|e| LqlError::exec("prepare operands failed", e))?,
        );
        *cache.base.lock().unwrap() = Some(Arc::clone(&ops));
        return Ok((ops, overrides, Some(key)));
    }

    // Patched model path: hit `cache.patched` if same digest set, otherwise release previous
    // patched layer(s) and incrementally rebuild over `cache.base` when available.
    {
        let mut guard = cache.patched.lock().unwrap();
        if let Some(entry) = guard.as_ref().filter(|e| e.key == key) {
            return Ok((Arc::clone(&entry.operands), overrides, Some(key)));
        }
        *guard = None;
        cache.prefix.clear();
    }

    let source = match &overrides {
        Some(ov) => OperandSource::overlaid(runtime.store(), ov),
        None => runtime.operands(),
    };
    let base_ref = cache.base.lock().unwrap().as_ref().map(Arc::clone);
    let ops = Arc::new(match base_ref {
        Some(ref base) => PreparedOperands::load_reusing(
            runtime.plan(),
            source,
            runtime.backend(),
            ExecutionSlice::Full,
            base,
        )
        .map_err(|e| LqlError::exec("prepare operands failed", e))?,
        None => PreparedOperands::load(
            runtime.plan(),
            source,
            runtime.backend(),
            ExecutionSlice::Full,
        )
        .map_err(|e| LqlError::exec("prepare operands failed", e))?,
    });
    confirm_patched_weights_ran(overrides.as_ref())?;
    *cache.patched.lock().unwrap() = Some(CachedPrepared {
        key: key.clone(),
        operands: Arc::clone(&ops),
    });
    Ok((ops, overrides, Some(key)))
}

/// Return the unpatched base container's resident [`PreparedOperands`] (loading and caching
/// `cache.base` once if needed) without modifying `cache.patched` or any active soft prompt.
pub(crate) fn prepared_operands_for_base(
    runtime: &V3Runtime,
    cache: &PreparedCache,
) -> Result<(Arc<PreparedOperands>, PreparedCacheKey), LqlError> {
    let key = PreparedCacheKey {
        patched_tensors: Vec::new(),
    };
    if let Some(base) = cache.base.lock().unwrap().as_ref() {
        return Ok((Arc::clone(base), key));
    }
    let ops = Arc::new(
        PreparedOperands::load(
            runtime.plan(),
            runtime.operands(),
            runtime.backend(),
            ExecutionSlice::Full,
        )
        .map_err(|e| LqlError::exec("prepare base operands failed", e))?,
    );
    *cache.base.lock().unwrap() = Some(Arc::clone(&ops));
    Ok((ops, key))
}

/// The one raw-prompt encoder every V3 surface calls — the BOS rule
/// lives with it in larql-inference, not here.
pub(crate) use larql_inference::vindex3::encode_raw_prompt;

#[allow(unused_imports)]
use super::*;

/// One observed pass over the runtime's plan, returning the last
/// position's **normed FFN input** at `layer` — V2's exact install
/// statistic (its walk-FFN trace captures the post-norm vector the
/// gates multiply), so a gate built from it fires on the prompt that
/// produced it (V3-LQL-3B capture: the KNN key and the compose gate
/// direction). The pass is the same canonical traversal INFER runs;
/// the tap is a subscription, never a second executor.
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

/// What an EXECUTION of the session's program runs over: the replacements for its pending stored-weight ops,
/// or else its compose edits, or `None` when the overlay changes nothing execution computes.
///
/// Every statement that runs the program asks this, never [`compose_overrides`] — which is what CURRENT means
/// to `DIFF` and to the knowledge COMPILE, and deliberately leaves stored-weight ops out. With such an op in
/// effect the answer is its patched bytes or a refusal that says why; it is never the stored weights.
pub(crate) fn execution_overrides(
    runtime: &V3Runtime,
    overlay: &larql_vindex::format::vindex3::knowledge::KnowledgeOverlay,
) -> Result<Option<larql_inference::vindex3::OperandOverrides>, LqlError> {
    match overlay.live_weight_overrides() {
        Ok(Some(overrides)) => Ok(Some(overrides)),
        Ok(None) => compose_overrides(runtime, overlay),
        Err(refusal) => Err(LqlError::Execution(format!(
            "refused: stored-weight ops are pending in this session and cannot be executed, and the stored \
             weights will not be executed in their place: {refusal}"
        ))),
    }
}

/// End an execution by refusing its result unless every patched tensor was read through the operand seam:
/// a tensor loaded from the container instead means the run was not the patched model.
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
    // The capture runs over the same effective program INFER runs —
    // V2's contract (its capture forward observes the patch overlay).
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
