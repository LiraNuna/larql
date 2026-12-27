//! Override composition, residual capture and continuation for VINDEX3.

use std::sync::{Arc, Mutex};

use crate::error::LqlError;
use larql_vindex::format::vindex3::knowledge::{ExternalWeightOverlay, KnowledgeOverlay};
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};

pub(crate) use super::overrides_util::{
    capture_layer_residual, compose_overrides, confirm_patched_weights_ran, encode_raw_prompt,
    execution_overrides, top_k_probs, v3_continuation, DlaResumeCheckpoint,
};
use super::V3Runtime;

/// Cache key uniquely identifying the resident `PreparedOperands` for a VINDEX3 session:
/// every live patched tensor's `(name, sha256)` in order (empty for unpatched base weights).
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct PreparedCacheKey {
    patched_tensors: Vec<(String, String)>,
}

impl PreparedCacheKey {
    pub(crate) fn from_patched(mut patched_tensors: Vec<(String, String)>) -> Self {
        patched_tensors.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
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

const MAX_BASE_DLA_ENTRIES: usize = 128;
const MAX_BASE_LAYER_ENTRIES: usize = 128;
const MAX_SEQ_KL_REF_ENTRIES: usize = 32;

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
type StateAttnMap = std::collections::HashMap<(String, Vec<u32>, usize, usize), Vec<f32>>;
type StateDlaMap = std::collections::HashMap<(String, BaseDlaCacheKey), super::DlaReport>;
type StateLayerMap = std::collections::HashMap<(String, Vec<u32>, usize), Arc<BaseLayerCheckpoint>>;
type OverlayBankMap = std::collections::HashMap<String, Arc<ExternalWeightOverlay>>;
type OverlaySnapshotMap = std::collections::HashMap<String, Option<Arc<ExternalWeightOverlay>>>;
type SeqKlRefKey = (String, Vec<u32>, usize, usize);
type SeqKlRefLogitsMap = std::collections::HashMap<SeqKlRefKey, Arc<Vec<Vec<f32>>>>;
type RolloutRefMap = std::collections::HashMap<String, Arc<super::diff_rollout::CachedRefRollout>>;

/// Session-resident cache of lowered `PreparedOperands`, active soft-prompt embeddings,
/// persistent state-keyed (Base + any overlay/soft-prompt fingerprint) hidden-state / DLA /
/// layer-boundary caches, pre-loaded overlay bank for zero-I/O `blend_overlays`, named in-RAM
/// overlay snapshots, cached Reference `diff_seq_kl` / `diff_rollout` results, and prefix states.
#[derive(Default)]
pub(crate) struct PreparedCache {
    base: Mutex<Option<Arc<PreparedOperands>>>,
    patched: Mutex<Option<CachedPrepared>>,
    soft_prompt: Mutex<Option<Arc<super::SoftPromptState>>>,
    pub(super) state_hidden_cache: Mutex<StateHiddenMap>,
    pub(super) state_attn_cache: Mutex<StateAttnMap>,
    state_dla_cache: Mutex<StateDlaMap>,
    state_layer_cache: Mutex<StateLayerMap>,
    seq_kl_ref_logits: Mutex<SeqKlRefLogitsMap>,
    pub(super) rollout_ref_cache: Mutex<RolloutRefMap>,
    pub(super) overlay_bank: Mutex<OverlayBankMap>,
    overlay_snapshots: Mutex<OverlaySnapshotMap>,
    pub(super) ref_overlay: Mutex<Option<Arc<super::ref_overlay::RefOverlaySlot>>>,
    pub(super) resume_overlay: Mutex<Option<Arc<super::ref_overlay::ResumeParentSlot>>>,
    disk_cache: Mutex<Option<super::disk_cache::DiskBaseCache>>,
    prefix: super::prefix_cache::PrefixStateCache,
}

impl PreparedCache {
    /// Attach or detach persistent on-disk Base / Ref cache directories for this bound container.
    pub(crate) fn configure_disk_cache(
        &self,
        base_dir: Option<std::path::PathBuf>,
        ref_dir: Option<std::path::PathBuf>,
        container_path: &std::path::Path,
        rep_source: larql_vindex::format::vindex3::opplan::exec::operands::RepresentationSource,
        sim_bf16: bool,
    ) {
        if let Ok(mut guard) = self.disk_cache.lock() {
            *guard = if base_dir.is_some() || ref_dir.is_some() {
                Some(super::disk_cache::DiskBaseCache::new(
                    base_dir,
                    ref_dir,
                    container_path,
                    rep_source,
                    sim_bf16,
                ))
            } else {
                None
            };
        }
    }

    pub(crate) fn clear_state_caches(&self) {
        if let Ok(mut g) = self.state_hidden_cache.lock() {
            g.clear();
        }
        if let Ok(mut g) = self.state_attn_cache.lock() {
            g.clear();
        }
        if let Ok(mut g) = self.state_dla_cache.lock() {
            g.clear();
        }
        if let Ok(mut g) = self.state_layer_cache.lock() {
            g.clear();
        }
        if let Ok(mut g) = self.seq_kl_ref_logits.lock() {
            g.clear();
        }
        self.prefix.clear();
    }

    pub(super) fn disk_cache(&self) -> &Mutex<Option<super::disk_cache::DiskBaseCache>> {
        &self.disk_cache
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
            super::overrides_util::insert_bounded(
                &mut guard,
                MAX_SEQ_KL_REF_ENTRIES,
                key,
                Arc::clone(&arc),
            );
        }
        arc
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
            super::overrides_util::insert_bounded(
                &mut guard,
                MAX_BASE_DLA_ENTRIES,
                full_key,
                disk_hit.clone(),
            );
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
            super::overrides_util::insert_bounded(
                &mut guard,
                MAX_BASE_DLA_ENTRIES,
                (state_fp.to_string(), key),
                report,
            );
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
            .filter(|ckpt| ckpt.rows.len() == prompt_ids.len())
        {
            return Some(hit);
        }
        let disk_hit = self
            .disk_cache
            .lock()
            .ok()
            .and_then(|g| {
                g.as_ref()
                    .and_then(|dc| dc.get_layer_exact(state_fp, prompt_ids, layer))
            })
            .filter(|ckpt| ckpt.rows.len() == prompt_ids.len())?;
        let arc = Arc::new(disk_hit);
        if let Ok(mut guard) = self.state_layer_cache.lock() {
            super::overrides_util::insert_bounded(
                &mut guard,
                MAX_BASE_LAYER_ENTRIES,
                full_key,
                Arc::clone(&arc),
            );
        }
        Some(arc)
    }

    /// Highest cached layer-input checkpoint `0 < layer <= max_layer`, scanning downward from
    /// `max_layer` to `1` using each boundary's exact `0..l` prefix fingerprint so intermediate
    /// warmed checkpoints (`L_warm < max_layer`, e.g. `L16` warmed for a `L20..L23` child) and
    /// earlier untouched Base prefixes (`l <= base_dirty`, where `pfp == ""`) are always hit
    /// before falling back to the full `state_fingerprint`.
    pub(crate) fn get_prefix_layer_at_most(
        &self,
        plan: &larql_vindex::format::vindex3::opplan::ComponentOpPlan,
        weight_key: Option<&PreparedCacheKey>,
        soft_prompt: Option<&super::SoftPromptState>,
        prompt_ids: &[u32],
        max_layer: usize,
    ) -> Option<(usize, Arc<BaseLayerCheckpoint>)> {
        if max_layer == 0 {
            return None;
        }
        if weight_key.is_some() {
            for l in (1..=max_layer).rev() {
                if let Some(pfp) =
                    super::disk_cache::prefix_state_fingerprint(plan, weight_key, soft_prompt, l)
                {
                    if let Some(hit) = self.get_state_layer_exact(&pfp, prompt_ids, l) {
                        return Some((l, hit));
                    }
                }
            }
        }
        let full_fp = super::disk_cache::state_fingerprint(weight_key, soft_prompt)?;
        self.get_state_layer_at_most(&full_fp, prompt_ids, max_layer)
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
                .filter(|((fp, ids, l), ckpt)| {
                    fp == state_fp
                        && *l > 0
                        && *l <= max_layer
                        && ids.as_slice() == prompt_ids
                        && ckpt.rows.len() == prompt_ids.len()
                })
                .max_by_key(|((_, _, l), _)| *l)
                .map(|((_, _, l), ckpt)| (*l, Arc::clone(ckpt)))
        });
        if ram_best.as_ref().is_some_and(|(l, _)| *l == max_layer) {
            return ram_best;
        }
        let disk_best = self
            .disk_cache
            .lock()
            .ok()
            .and_then(|g| {
                g.as_ref()
                    .and_then(|dc| dc.get_layer_at_most(state_fp, prompt_ids, max_layer))
            })
            .filter(|(_, ckpt)| ckpt.rows.len() == prompt_ids.len());
        match (ram_best, disk_best) {
            (Some((rl, rckpt)), Some((dl, _))) if rl >= dl => Some((rl, rckpt)),
            (_, Some((dl, dckpt))) => {
                let arc = Arc::new(dckpt);
                if let Ok(mut guard) = self.state_layer_cache.lock() {
                    super::overrides_util::insert_bounded(
                        &mut guard,
                        MAX_BASE_LAYER_ENTRIES,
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
            super::overrides_util::insert_bounded(
                &mut guard,
                MAX_BASE_LAYER_ENTRIES,
                (state_fp.to_string(), prompt_ids, layer),
                Arc::new(ckpt),
            );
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

    /// Cache an internal prefix's `layer_inputs[layer]` rows in RAM only (not persisted to disk)
    /// so full-prompt suffixes branched off that prefix can stitch and persist complete `layer_L`
    /// checkpoints to `--base-cache` / `--ref-cache`.
    pub(crate) fn record_state_layer_prefix_ram(
        &self,
        state_fp: &str,
        prefix_ids: &[u32],
        layer: usize,
        prior_prefix_len: usize,
        new_rows: Vec<Vec<f32>>,
    ) {
        if layer == 0 || prefix_ids.is_empty() {
            return;
        }
        let full_rows = if prior_prefix_len == 0 && new_rows.len() == prefix_ids.len() {
            Some(new_rows)
        } else if prior_prefix_len > 0 && new_rows.len() == prefix_ids.len() - prior_prefix_len {
            self.get_state_layer_prefix(state_fp, &prefix_ids[..prior_prefix_len], layer)
                .map(|mut full| {
                    full.reserve(new_rows.len());
                    full.extend(new_rows);
                    full
                })
        } else {
            None
        };
        let Some(rows) = full_rows else { return };
        if let Ok(mut guard) = self.state_layer_cache.lock() {
            super::overrides_util::insert_bounded(
                &mut guard,
                MAX_BASE_LAYER_ENTRIES,
                (state_fp.to_string(), prefix_ids.to_vec(), layer),
                Arc::new(BaseLayerCheckpoint {
                    rows,
                    emb_last: None,
                    post_attn_last: Vec::new(),
                    post_layer_last: Vec::new(),
                }),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_state_layer_tap_with_prefix(
        &self,
        state_fp: &str,
        prompt_ids: &[u32],
        layer: usize,
        prefix_len: usize,
        prefix_rows: Option<Vec<Vec<f32>>>,
        new_rows: Vec<Vec<f32>>,
        emb_last: Option<Vec<f32>>,
        post_attn: &[Option<Vec<f32>>],
        post_layer: &[Option<Vec<f32>>],
    ) {
        let full_rows = if prefix_len == 0 && new_rows.len() == prompt_ids.len() {
            Some(new_rows)
        } else if prefix_len > 0 && new_rows.len() == prompt_ids.len() - prefix_len {
            prefix_rows
                .filter(|r| r.len() == prefix_len)
                .or_else(|| self.get_state_layer_prefix(state_fp, &prompt_ids[..prefix_len], layer))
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
        self.record_state_layer_tap_with_prefix(
            state_fp, prompt_ids, layer, prefix_len, None, new_rows, emb_last, post_attn,
            post_layer,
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
    if runtime.residency().is_some() {
        let ops = runtime
            .prepared_image(overrides.as_ref())
            .map_err(|e| LqlError::exec("prepare operands failed", e))?;
        confirm_patched_weights_ran(overrides.as_ref())?;
        let key = if overlay.has_vector_state() {
            None
        } else {
            let mut patched_tensors: Vec<(String, String)> = match overlay.live_weights() {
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
            patched_tensors.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            Some(PreparedCacheKey { patched_tensors })
        };
        return Ok((ops, overrides, key));
    }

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

    let mut patched_tensors: Vec<(String, String)> = match overlay.live_weights() {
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
    patched_tensors.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let key = PreparedCacheKey { patched_tensors };

    // Unpatched base model path: reuse `cache.base` directly (0ms on DISCARD WEIGHT EDITS).
    if key.patched_tensors.is_empty() {
        if let Some(base) = cache
            .base
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            if let Some(ov) = overrides.as_ref() {
                ov.credit_reads_of(base)
                    .map_err(|e| LqlError::exec("confirm patched weights failed", e))?;
            }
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
        *cache.base.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&ops));
        return Ok((ops, overrides, Some(key)));
    }

    // Patched model path: hit `cache.patched` if same digest set, otherwise release previous
    // patched layer(s) and incrementally rebuild over `cache.base` when available.
    {
        let mut guard = cache.patched.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = guard.as_ref().filter(|e| e.key == key) {
            if let Some(ov) = overrides.as_ref() {
                ov.credit_reads_of(&entry.operands)
                    .map_err(|e| LqlError::exec("confirm patched weights failed", e))?;
            }
            return Ok((Arc::clone(&entry.operands), overrides, Some(key)));
        }
        *guard = None;
        cache.prefix.clear();
    }

    let source = match &overrides {
        Some(ov) => OperandSource::overlaid(runtime.store(), ov),
        None => runtime.operands(),
    };
    let base_ref = cache
        .base
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(Arc::clone);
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
    *cache.patched.lock().unwrap_or_else(|e| e.into_inner()) = Some(CachedPrepared {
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
    let mut guard = cache.base.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(base) = guard.as_ref() {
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
    *guard = Some(Arc::clone(&ops));
    Ok((ops, key))
}
