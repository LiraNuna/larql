//! Reference overlay slot (`set_ref_overlay` / `clear_ref_overlay`) enabling direct
//! `Candidate vs Reference` `DIFF DLA`, `DIFF LOGIT DIFF`, and `diff_logit_diff_multi`
//! with exact `weight_term`/`act_term` decomposition relative to `Ref` and frozen-prefix
//! layer skipping between `Ref` and `Cand`.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use larql_inference::vindex3::OperandOverrides;
use larql_vindex::format::vindex3::knowledge::{
    load_safetensors_overlay, ExternalOverlaySummary, ExternalWeightOverlay,
};
use larql_vindex::format::vindex3::opplan::exec::controls::with_sim_bf16_residual;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use larql_vindex::format::vindex3::opplan::{ComponentOpPlan, LayerAttention};
use serde::{Deserialize, Serialize};

use super::disk_cache::{prefix_state_fingerprint, state_fingerprint};
use super::logit_diff_eval::{
    forward_final_hidden_capturing_with_tap, forward_final_hidden_resumed_upgrading_with_tap,
};
use super::prefix_plan::plan_prefix_trie_order;
use super::{
    encode_raw_prompt, prepared_operands_for_base, prepared_operands_for_session, PreparedCache,
    PreparedCacheKey, V3Runtime,
};
use crate::error::LqlError;
use crate::executor::{Backend, Session};

/// Baseline against which a differential operation compares the active Candidate overlay.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompareBaseline {
    /// Active `set_ref_overlay` if mounted, otherwise untouched canonical Base (legacy default).
    #[default]
    Ref,
    /// Active lightweight `set_resume_overlay` parent checkpoint (errors if not mounted).
    #[serde(alias = "resume")]
    ResumeRef,
    /// Untouched canonical Base container (ignores any mounted `set_ref_overlay`).
    Base,
}

/// Summary returned by [`Session::warm_resume_layer`].
#[derive(Debug, Clone, Serialize)]
pub struct WarmResumeReport {
    pub source: String,
    pub target_layer: usize,
    pub workers_used: usize,
    pub prompts_total: usize,
    pub already_cached: usize,
    pub warmed: usize,
    pub resumed_from_layers: Vec<Option<usize>>,
    pub elapsed_ms: f64,
}

/// Mounted reference overlay kept alongside Base so `diff_*` ops can compare `Cand` vs `Ref`.
pub(crate) struct RefOverlaySlot {
    pub source: String,
    pub key: PreparedCacheKey,
    pub state_fp: String,
    pub operands: Arc<PreparedOperands>,
    pub overlay: Arc<ExternalWeightOverlay>,
}

/// Lightweight frozen-prefix resume ancestor (`set_resume_overlay`): stores ONLY the parent
/// checkpoint's modified tensor SHA-256 digests + `Arc<ExternalWeightOverlay>` (already banked;
/// zero Q8 `PreparedOperands` lowering unless explicitly requested by `warm_resume_layer` or
/// `diff_resume_dla`!). Allows child checkpoints (e.g. Stage-3 Late-27 or L23 surgery) to resume
/// at `L16` / `L23` via `--ref-cache` while still comparing against untouched `RAW_BASE`.
pub(crate) struct ResumeParentSlot {
    pub source: String,
    pub key: PreparedCacheKey,
    pub state_fp: String,
    pub overlay: Arc<ExternalWeightOverlay>,
    operands: Mutex<Option<Arc<PreparedOperands>>>,
}

impl ResumeParentSlot {
    /// Lazily lower `PreparedOperands` for this resume parent (reusing untouched Base tensors)
    /// under a single mutex so concurrent `--batch-workers` never lower duplicate copies.
    pub(crate) fn ensure_operands(
        &self,
        runtime: &V3Runtime,
        prepared_cache: &PreparedCache,
    ) -> Result<Arc<PreparedOperands>, LqlError> {
        let mut guard = self.operands.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ops) = guard.as_ref() {
            return Ok(Arc::clone(ops));
        }
        let (base_ops, _) = prepared_operands_for_base(runtime, prepared_cache)?;
        let overrides = self
            .overlay
            .clone_overrides()
            .map_err(|e| LqlError::exec("resume_overlay build overrides failed", e))?;
        let source = OperandSource::overlaid(runtime.store(), &overrides);
        let ops = Arc::new(
            PreparedOperands::load_reusing(
                runtime.plan(),
                source,
                runtime.backend(),
                ExecutionSlice::Full,
                &base_ops,
            )
            .map_err(|e| LqlError::exec("resume_overlay prepare operands failed", e))?,
        );
        *guard = Some(Arc::clone(&ops));
        Ok(ops)
    }

    pub(crate) fn to_diff_ref_state(
        &self,
        runtime: &V3Runtime,
        prepared_cache: &PreparedCache,
    ) -> Result<DiffRefState, LqlError> {
        let ops = self.ensure_operands(runtime, prepared_cache)?;
        let overrides = self
            .overlay
            .clone_overrides()
            .map_err(|e| LqlError::exec("resume_overlay clone overrides failed", e))?;
        Ok(DiffRefState {
            ops,
            overrides: Some(overrides),
            key: self.key.clone(),
            state_fp: self.state_fp.clone(),
            ref_source: Some(self.source.clone()),
        })
    }
}

/// Resolved reference side for a `diff_*` call (either the mounted `Ref` overlay or untouched Base).
pub(crate) struct DiffRefState {
    pub ops: Arc<PreparedOperands>,
    pub overrides: Option<OperandOverrides>,
    pub key: PreparedCacheKey,
    pub state_fp: String,
    pub ref_source: Option<String>,
}

impl Session {
    /// Mount a safetensors checkpoint as the reference (`Ref`) baseline for subsequent `diff_dla`,
    /// `diff_logit_diff`, and `diff_logit_diff_multi` calls (isolating `Cand - Ref` deltas and
    /// `weight_term`/`act_term` without modifying the active Candidate overlay).
    pub fn set_ref_overlay(&mut self, ref_path: &str) -> Result<ExternalOverlaySummary, LqlError> {
        let Backend::Vindex3 {
            path,
            runtime,
            prepared_cache,
            ..
        } = &self.backend
        else {
            return Err(LqlError::Execution(
                "set_ref_overlay requires a bound VINDEX3 container".into(),
            ));
        };
        let src_path = Path::new(ref_path);
        let canon_key = std::fs::canonicalize(src_path)
            .unwrap_or_else(|_| src_path.to_path_buf())
            .display()
            .to_string();
        let arc_ov = if let Some(hit) = prepared_cache.get_banked_overlay(&canon_key) {
            hit
        } else {
            let ov = load_safetensors_overlay(path, runtime.plan(), src_path)
                .map_err(|e| LqlError::exec("set_ref_overlay failed", e))?;
            let arc = Arc::new(ov);
            prepared_cache.put_banked_overlay(canon_key, Arc::clone(&arc));
            arc
        };
        let summary = arc_ov.summary();
        let (base_ops, _) = prepared_operands_for_base(runtime, prepared_cache)?;
        let overrides = arc_ov
            .clone_overrides()
            .map_err(|e| LqlError::exec("set_ref_overlay build overrides failed", e))?;
        let source = OperandSource::overlaid(runtime.store(), &overrides);
        let operands = Arc::new(
            PreparedOperands::load_reusing(
                runtime.plan(),
                source,
                runtime.backend(),
                ExecutionSlice::Full,
                &base_ops,
            )
            .map_err(|e| LqlError::exec("set_ref_overlay prepare operands failed", e))?,
        );
        let patched_tensors: Vec<(String, String)> = arc_ov
            .tensors()
            .iter()
            .map(|t| (t.tensor.clone(), t.sha256.clone()))
            .collect();
        let key = PreparedCacheKey::from_patched(patched_tensors);
        let state_fp = state_fingerprint(Some(&key), None).unwrap_or_default();
        prepared_cache.set_ref_overlay(RefOverlaySlot {
            source: ref_path.to_string(),
            key,
            state_fp,
            operands,
            overlay: arc_ov,
        });
        Ok(summary)
    }

    /// Clear any active reference overlay, returning `diff_*` ops to comparing against untouched Base.
    pub fn clear_ref_overlay(&mut self) -> Result<bool, LqlError> {
        let Backend::Vindex3 { prepared_cache, .. } = &self.backend else {
            return Err(LqlError::Execution(
                "clear_ref_overlay requires a bound VINDEX3 container".into(),
            ));
        };
        Ok(prepared_cache.clear_ref_overlay())
    }

    /// Mount a lightweight frozen-prefix resume ancestor (`--resume-ref` parent checkpoint) without
    /// altering `diff_*` comparison baselines or lowering parent `PreparedOperands`. Subsequent
    /// checkpoints whose `0..L` weights match this parent automatically resume/upgrade at `L` via
    /// `--ref-cache` while still reporting exact `Cand vs Base` (or `Cand vs Ref`) deltas.
    pub fn set_resume_overlay(
        &mut self,
        parent_path: &str,
    ) -> Result<ExternalOverlaySummary, LqlError> {
        let Backend::Vindex3 {
            path,
            runtime,
            prepared_cache,
            ..
        } = &self.backend
        else {
            return Err(LqlError::Execution(
                "set_resume_overlay requires a bound VINDEX3 container".into(),
            ));
        };
        let src_path = Path::new(parent_path);
        let canon_key = std::fs::canonicalize(src_path)
            .unwrap_or_else(|_| src_path.to_path_buf())
            .display()
            .to_string();
        let arc_ov = if let Some(hit) = prepared_cache.get_banked_overlay(&canon_key) {
            hit
        } else {
            let ov = load_safetensors_overlay(path, runtime.plan(), src_path)
                .map_err(|e| LqlError::exec("set_resume_overlay failed", e))?;
            let arc = Arc::new(ov);
            prepared_cache.put_banked_overlay(canon_key, Arc::clone(&arc));
            arc
        };
        let summary = arc_ov.summary();
        let patched_tensors: Vec<(String, String)> = arc_ov
            .tensors()
            .iter()
            .map(|t| (t.tensor.clone(), t.sha256.clone()))
            .collect();
        let key = PreparedCacheKey::from_patched(patched_tensors);
        let state_fp = state_fingerprint(Some(&key), None).unwrap_or_default();
        prepared_cache.set_resume_overlay(ResumeParentSlot {
            source: parent_path.to_string(),
            key,
            state_fp,
            overlay: arc_ov,
            operands: Mutex::new(None),
        });
        Ok(summary)
    }

    /// Mount a previously saved in-RAM [`Session::snapshot_overlay`] directly as the lightweight
    /// frozen-prefix resume ancestor (`set_resume_overlay`) with zero disk I/O — enabling
    /// 2-stage in-RAM sweeps (e.g. SLERP parent -> snapshot -> `L16`/`L23` slot/graft sweeps).
    /// Returns `Ok(None)` (and clears `resume_overlay`) when the snapshot captured untouched Base.
    pub fn set_resume_overlay_from_snapshot(
        &mut self,
        name: &str,
    ) -> Result<Option<ExternalOverlaySummary>, LqlError> {
        let Backend::Vindex3 { prepared_cache, .. } = &self.backend else {
            return Err(LqlError::Execution(
                "set_resume_overlay_from_snapshot requires a bound VINDEX3 container".into(),
            ));
        };
        let snap = prepared_cache.get_overlay_snapshot(name).ok_or_else(|| {
            LqlError::Execution(format!(
                "set_resume_overlay_from_snapshot: unknown snapshot `{name}`"
            ))
        })?;
        let Some(arc_ov) = snap else {
            prepared_cache.clear_resume_overlay();
            return Ok(None);
        };
        let summary = arc_ov.summary();
        let patched_tensors: Vec<(String, String)> = arc_ov
            .tensors()
            .iter()
            .map(|t| (t.tensor.clone(), t.sha256.clone()))
            .collect();
        let key = PreparedCacheKey::from_patched(patched_tensors);
        let state_fp = state_fingerprint(Some(&key), None).unwrap_or_default();
        prepared_cache.set_resume_overlay(ResumeParentSlot {
            source: format!("snapshot:{name}"),
            key,
            state_fp,
            overlay: arc_ov,
            operands: Mutex::new(None),
        });
        Ok(Some(summary))
    }

    /// Pre-warm frozen-prefix layer checkpoints (`layer_<pfp>_L<target_layer>.bin`) and final
    /// hidden states for a list of prompts using the mounted `resume_overlay` (or `ref_overlay`,
    /// or active session state), resuming from the deepest earlier cached checkpoint (e.g. Base
    /// `L12`) and sharing internal prefix-trie KV snapshots. Guarantees subsequent child
    /// checkpoints immediately resume at `target_layer` without cold fallback.
    pub fn warm_resume_layer(
        &self,
        prompts: &[String],
        target_layer: Option<usize>,
    ) -> Result<WarmResumeReport, LqlError> {
        self.warm_resume_layer_with_workers(prompts, target_layer, 1)
    }

    /// Parallel variant of [`Session::warm_resume_layer`] that partitions prompts into
    /// independent top-level prefix-trie subtrees and executes subtrees concurrently across
    /// `workers` threads (preserving strict intra-subtree sequential LCP reuse).
    pub fn warm_resume_layer_with_workers(
        &self,
        prompts: &[String],
        target_layer: Option<usize>,
        workers: usize,
    ) -> Result<WarmResumeReport, LqlError> {
        let start = std::time::Instant::now();
        let (runtime, tokenizer, overlay, bos_token, prepared_cache) =
            self.v3_text_program("WARM RESUME LAYER")?;
        let plan = runtime.plan();
        let num_layers = plan.layers.len();
        let target_l = target_layer.unwrap_or_else(|| num_layers.saturating_sub(1));
        if target_l == 0 || target_l > num_layers {
            return Err(LqlError::Execution(format!(
                "warm_resume_layer: target layer {target_l} outside 1..={num_layers}"
            )));
        }
        let (source_label, ops, key, state_fp) = if let Some(slot) = prepared_cache.resume_overlay()
        {
            let ops = slot.ensure_operands(runtime, prepared_cache)?;
            (
                slot.source.clone(),
                ops,
                slot.key.clone(),
                slot.state_fp.clone(),
            )
        } else if let Some(slot) = prepared_cache.ref_overlay() {
            (
                slot.source.clone(),
                Arc::clone(&slot.operands),
                slot.key.clone(),
                slot.state_fp.clone(),
            )
        } else {
            let (ops, _, key_opt) =
                prepared_operands_for_session(runtime, overlay, prepared_cache)?;
            let key = key_opt.ok_or_else(|| {
                LqlError::Execution(
                    "warm_resume_layer requires a deterministic weight state".into(),
                )
            })?;
            let fp = state_fingerprint(Some(&key), None).unwrap_or_default();
            ("active".to_string(), ops, key, fp)
        };
        let target_pfp =
            prefix_state_fingerprint(plan, Some(&key), None, target_l).ok_or_else(|| {
                LqlError::Execution("warm_resume_layer: failed to fingerprint".into())
            })?;
        let mut token_seqs = Vec::with_capacity(prompts.len());
        for p in prompts {
            token_seqs.push(encode_raw_prompt(tokenizer, p, bos_token)?);
        }
        let trie = plan_prefix_trie_order(&token_seqs);
        let splits: Vec<Vec<u32>> = trie.shared_prefixes.into_iter().map(|(p, _)| p).collect();
        let _splits_guard = (!splits.is_empty())
            .then(|| prepared_cache.prefix().set_planned_splits_guard(splits));

        let sim_bf16 = self.sim_bf16;
        let subtrees = trie.subtrees;
        let eff_workers = workers.clamp(1, 64).min(subtrees.len().max(1));

        let warm_one = |idx: usize| -> Result<(bool, Option<usize>), LqlError> {
            let ids = &token_seqs[idx];
            if ids.is_empty() {
                return Ok((false, None));
            }
            if prepared_cache
                .get_state_layer_exact(&target_pfp, ids, target_l)
                .is_some()
                && prepared_cache.get_state_hidden(&state_fp, ids).is_some()
            {
                return Ok((true, Some(target_l)));
            }
            let (h, rl_used) = if let Some((rl, ckpt)) =
                prepared_cache.get_prefix_layer_at_most(plan, Some(&key), None, ids, target_l)
            {
                let (h, _, _) = forward_final_hidden_resumed_upgrading_with_tap(
                    runtime,
                    &ops,
                    prepared_cache,
                    Some(&key),
                    ids,
                    rl,
                    &ckpt,
                    Some((target_l, target_pfp.as_str())),
                    None,
                    None,
                )?;
                (h, Some(rl))
            } else {
                let (h, _, _) = forward_final_hidden_capturing_with_tap(
                    runtime,
                    &ops,
                    prepared_cache,
                    Some(&key),
                    None,
                    ids,
                    Some((target_l, target_pfp.as_str())),
                    None,
                    None,
                )?;
                (h, None)
            };
            prepared_cache.put_state_hidden(&state_fp, ids.clone(), h);
            Ok((false, rl_used))
        };

        let mut already_cached = 0usize;
        let mut warmed = 0usize;
        let mut resumed_from = vec![None; prompts.len()];

        let run_res: Result<(), LqlError> = if eff_workers <= 1 || subtrees.len() <= 1 {
            with_sim_bf16_residual(sim_bf16, || {
                for idx in trie.execution_order {
                    if token_seqs[idx].is_empty() {
                        continue;
                    }
                    let (was_cached, rl) = warm_one(idx)?;
                    resumed_from[idx] = rl;
                    if was_cached {
                        already_cached += 1;
                    } else {
                        warmed += 1;
                    }
                }
                Ok(())
            })
        } else {
            type WarmSlot = Mutex<Option<Result<(bool, Option<usize>), LqlError>>>;
            let next_st = AtomicUsize::new(0);
            let slots: Vec<WarmSlot> = (0..prompts.len()).map(|_| Mutex::new(None)).collect();
            std::thread::scope(|scope| {
                for _ in 0..eff_workers {
                    let next_ref = &next_st;
                    let st_ref = &subtrees;
                    let slots_ref = &slots;
                    let warm_ref = &warm_one;
                    let seqs_ref = &token_seqs;
                    scope.spawn(move || {
                        let _ = with_sim_bf16_residual(sim_bf16, || -> Result<(), LqlError> {
                            loop {
                                let si = next_ref.fetch_add(1, Ordering::Relaxed);
                                if si >= st_ref.len() {
                                    break;
                                }
                                for &idx in &st_ref[si] {
                                    if seqs_ref[idx].is_empty() {
                                        continue;
                                    }
                                    let res = warm_ref(idx);
                                    *slots_ref[idx].lock().unwrap_or_else(|e| e.into_inner()) =
                                        Some(res);
                                }
                            }
                            Ok(())
                        });
                    });
                }
            });
            let mut first_err: Option<LqlError> = None;
            for (idx, slot) in slots.into_iter().enumerate() {
                if token_seqs[idx].is_empty() {
                    continue;
                }
                match slot.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    Some(Ok((was_cached, rl))) => {
                        resumed_from[idx] = rl;
                        if was_cached {
                            already_cached += 1;
                        } else {
                            warmed += 1;
                        }
                    }
                    Some(Err(e)) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                    None => {
                        if first_err.is_none() {
                            first_err = Some(LqlError::Execution(
                                "warm_resume_layer missing worker result".into(),
                            ));
                        }
                    }
                }
            }
            match first_err {
                Some(e) => Err(e),
                None => Ok(()),
            }
        };
        drop(_splits_guard);
        run_res?;
        Ok(WarmResumeReport {
            source: source_label,
            target_layer: target_l,
            workers_used: eff_workers,
            prompts_total: prompts.len(),
            already_cached,
            warmed,
            resumed_from_layers: resumed_from,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Clear any active lightweight frozen-prefix resume ancestor.
    pub fn clear_resume_overlay(&mut self) -> Result<bool, LqlError> {
        let Backend::Vindex3 { prepared_cache, .. } = &self.backend else {
            return Err(LqlError::Execution(
                "clear_resume_overlay requires a bound VINDEX3 container".into(),
            ));
        };
        Ok(prepared_cache.clear_resume_overlay())
    }

    /// Instantly restore the active candidate overlay back to the mounted `set_ref_overlay` in RAM
    /// (`< 1 ms`, zero disk I/O, reusing `Ref`'s already-lowered `PreparedOperands`!).
    pub fn restore_ref_overlay(&mut self) -> Result<ExternalOverlaySummary, LqlError> {
        let Backend::Vindex3 {
            overlay,
            prepared_cache,
            ..
        } = &mut self.backend
        else {
            return Err(LqlError::Execution(
                "restore_ref_overlay requires a bound VINDEX3 container".into(),
            ));
        };
        let slot = prepared_cache.ref_overlay().ok_or_else(|| {
            LqlError::Execution(
                "restore_ref_overlay requires an active `set_ref_overlay` baseline".into(),
            )
        })?;
        let summary = slot.overlay.summary();
        overlay.set_external_overlay((*slot.overlay).clone());
        prepared_cache.set_patched_direct(slot.key.clone(), Arc::clone(&slot.operands));
        Ok(summary)
    }

    /// Save the active candidate overlay (or untouched Base) under a named in-RAM snapshot for
    /// instant [`Session::restore_overlay`] resets during hyperparameter sweeps.
    pub fn snapshot_overlay(
        &mut self,
        name: &str,
    ) -> Result<Option<ExternalOverlaySummary>, LqlError> {
        let Backend::Vindex3 {
            overlay,
            prepared_cache,
            ..
        } = &self.backend
        else {
            return Err(LqlError::Execution(
                "snapshot_overlay requires a bound VINDEX3 container".into(),
            ));
        };
        if name.trim().is_empty() {
            return Err(LqlError::Execution(
                "snapshot_overlay requires a non-empty snapshot `name`".into(),
            ));
        }
        let ov_opt = overlay.external_overlay().cloned().map(Arc::new);
        let summary = ov_opt.as_ref().map(|o| o.summary());
        prepared_cache.save_overlay_snapshot(name.to_string(), ov_opt);
        Ok(summary)
    }

    /// Restore a previously saved named in-RAM overlay snapshot (or Base if snapshotted unpatched).
    pub fn restore_overlay(
        &mut self,
        name: &str,
    ) -> Result<Option<ExternalOverlaySummary>, LqlError> {
        let Backend::Vindex3 {
            overlay,
            prepared_cache,
            ..
        } = &mut self.backend
        else {
            return Err(LqlError::Execution(
                "restore_overlay requires a bound VINDEX3 container".into(),
            ));
        };
        let snap = prepared_cache.get_overlay_snapshot(name).ok_or_else(|| {
            LqlError::Execution(format!("restore_overlay: unknown snapshot `{name}`"))
        })?;
        match snap {
            Some(arc_ov) => {
                let summary = arc_ov.summary();
                overlay.set_external_overlay((*arc_ov).clone());
                prepared_cache.clear_patched();
                Ok(Some(summary))
            }
            None => {
                overlay.clear_external_overlay();
                prepared_cache.clear_patched();
                Ok(None)
            }
        }
    }
}

/// Resolve the active reference side (`Ref` overlay if mounted, otherwise untouched Base).
pub(crate) fn resolve_diff_ref(
    runtime: &V3Runtime,
    prepared_cache: &PreparedCache,
) -> Result<DiffRefState, LqlError> {
    resolve_diff_baseline(runtime, prepared_cache, CompareBaseline::Ref)
}

/// Resolve a differential comparison baseline (`Ref` = mounted Ref overlay or Base, `ResumeRef` =
/// mounted lightweight `set_resume_overlay` parent, `Base` = untouched canonical Base).
pub(crate) fn resolve_diff_baseline(
    runtime: &V3Runtime,
    prepared_cache: &PreparedCache,
    baseline: CompareBaseline,
) -> Result<DiffRefState, LqlError> {
    match baseline {
        CompareBaseline::Ref => {
            if let Some(slot) = prepared_cache.ref_overlay() {
                let overrides = slot
                    .overlay
                    .clone_overrides()
                    .map_err(|e| LqlError::exec("clone ref overlay overrides failed", e))?;
                return Ok(DiffRefState {
                    ops: Arc::clone(&slot.operands),
                    overrides: Some(overrides),
                    key: slot.key.clone(),
                    state_fp: slot.state_fp.clone(),
                    ref_source: Some(slot.source.clone()),
                });
            }
            let (base_ops, base_key) = prepared_operands_for_base(runtime, prepared_cache)?;
            Ok(DiffRefState {
                ops: base_ops,
                overrides: None,
                key: base_key,
                state_fp: String::new(),
                ref_source: None,
            })
        }
        CompareBaseline::ResumeRef => {
            let slot = prepared_cache.resume_overlay().ok_or_else(|| {
                LqlError::Execution(
                    "compare_against=`resume_ref` requires an active `set_resume_overlay` parent"
                        .into(),
                )
            })?;
            slot.to_diff_ref_state(runtime, prepared_cache)
        }
        CompareBaseline::Base => {
            let (base_ops, base_key) = prepared_operands_for_base(runtime, prepared_cache)?;
            Ok(DiffRefState {
                ops: base_ops,
                overrides: None,
                key: base_key,
                state_fp: String::new(),
                ref_source: None,
            })
        }
    }
}

/// Lowest layer index where `cand` differs from untouched Base (`0..L` provably bit-identical
/// to the bound Base container), computed directly from `cand_key` without loading `cache.base`.
pub(crate) fn first_dirty_layer_vs_base(
    plan: &ComponentOpPlan,
    cand_key: Option<&PreparedCacheKey>,
) -> Option<usize> {
    if !plan.residual_topology.is_single_stream() {
        return None;
    }
    let ckey = cand_key?;
    if ckey.patched_tensors().is_empty() {
        return None;
    }
    let diff_tensors: std::collections::BTreeSet<&str> = ckey
        .patched_tensors()
        .iter()
        .map(|(n, _)| n.as_str())
        .collect();
    lowest_layer_touching(plan, &diff_tensors).filter(|&l| l > 0)
}

/// Lowest layer where `cand_key` differs from `parent_key` (`0..L` provably SHA-256 identical).
pub(crate) fn first_dirty_layer_vs_key(
    plan: &ComponentOpPlan,
    cand_key: Option<&PreparedCacheKey>,
    parent_key: &PreparedCacheKey,
) -> Option<usize> {
    if !plan.residual_topology.is_single_stream() {
        return None;
    }
    let ckey = cand_key?;
    let ref_map: BTreeMap<&str, &str> = parent_key
        .patched_tensors()
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_str()))
        .collect();
    let cand_map: BTreeMap<&str, &str> = ckey
        .patched_tensors()
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_str()))
        .collect();
    let mut diff_tensors: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for (&name, &sha) in &cand_map {
        if ref_map.get(name).copied() != Some(sha) {
            diff_tensors.insert(name);
        }
    }
    for (&name, &sha) in &ref_map {
        if cand_map.get(name).copied() != Some(sha) {
            diff_tensors.insert(name);
        }
    }
    if diff_tensors.is_empty() {
        return Some(plan.layers.len()).filter(|&l| l > 0);
    }
    lowest_layer_touching(plan, &diff_tensors).filter(|&l| l > 0)
}

/// Best frozen-prefix dirty layer for plain (`LOGIT DIFF` / `DLA`) execution: compares `cand_key`
/// against untouched Base, active `ref_overlay`, AND active `resume_overlay`, returning the
/// deepest bit-identical layer boundary.
pub(crate) fn best_plain_dirty_layer(
    plan: &ComponentOpPlan,
    prepared_cache: &PreparedCache,
    cand_key: Option<&PreparedCacheKey>,
) -> Option<usize> {
    let base_dirty = first_dirty_layer_vs_base(plan, cand_key);
    let ref_dirty = prepared_cache
        .ref_overlay()
        .and_then(|slot| first_dirty_layer_vs_key(plan, cand_key, &slot.key));
    let res_dirty = prepared_cache
        .resume_overlay()
        .and_then(|slot| first_dirty_layer_vs_key(plan, cand_key, &slot.key));
    [base_dirty, ref_dirty, res_dirty]
        .into_iter()
        .flatten()
        .max()
}

/// Best frozen-prefix resume layer for the Candidate side of `diff_*` ops: takes the maximum of
/// `first_dirty_layer_between(cand, ref)` and (when mounted) `first_dirty_layer_vs_key(cand, resume_overlay)`
/// so Stage-3 / L23 sweeps can resume at `L16` / `L23` while still comparing against `RAW_BASE`.
pub(crate) fn best_cand_resume_dirty_layer(
    runtime: &V3Runtime,
    prepared_cache: &PreparedCache,
    cand_ops: &PreparedOperands,
    cand_overrides: Option<&OperandOverrides>,
    cand_key: Option<&PreparedCacheKey>,
    ref_state: &DiffRefState,
) -> Option<usize> {
    let ref_dirty =
        first_dirty_layer_between(runtime, cand_ops, cand_overrides, cand_key, ref_state);
    let res_dirty = prepared_cache
        .resume_overlay()
        .and_then(|slot| first_dirty_layer_vs_key(runtime.plan(), cand_key, &slot.key));
    match (ref_dirty, res_dirty) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    }
}

/// Lowest layer index where `cand` differs from `ref_state` (returning `Some(L)` with `L > 0`
/// only when layers `0..L` are provably bit-identical between `Ref` and `Cand`).
pub(crate) fn first_dirty_layer_between(
    runtime: &V3Runtime,
    cand_ops: &PreparedOperands,
    cand_overrides: Option<&OperandOverrides>,
    cand_key: Option<&PreparedCacheKey>,
    ref_state: &DiffRefState,
) -> Option<usize> {
    let plan = runtime.plan();
    // Comparing against untouched Base: use exact PreparedOperands realization + override check.
    if ref_state.overrides.is_none() {
        return cand_overrides
            .and_then(|ov| {
                cand_ops.first_dirty_layer_vs(
                    plan,
                    &ref_state.ops,
                    OperandSource::overlaid(runtime.store(), ov),
                )
            })
            .filter(|&l| l > 0);
    }

    // Comparing `Cand` vs `Ref` overlay: requires deterministic keys and single-stream full stack.
    let ckey = cand_key?;
    if !plan.residual_topology.is_single_stream() {
        return None;
    }
    let ref_map: BTreeMap<&str, &str> = ref_state
        .key
        .patched_tensors()
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_str()))
        .collect();
    let cand_map: BTreeMap<&str, &str> = ckey
        .patched_tensors()
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_str()))
        .collect();

    let mut diff_tensors: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for (&name, &sha) in &cand_map {
        if ref_map.get(name).copied() != Some(sha) {
            diff_tensors.insert(name);
        }
    }
    for (&name, &sha) in &ref_map {
        if cand_map.get(name).copied() != Some(sha) {
            diff_tensors.insert(name);
        }
    }
    if diff_tensors.is_empty() {
        return None;
    }

    lowest_layer_touching(plan, &diff_tensors).filter(|&l| l > 0)
}

/// Return the exact sorted set of layer indices whose weights differ between Candidate and Reference.
pub(crate) fn edited_layers_between(
    plan: &ComponentOpPlan,
    cand_key: Option<&PreparedCacheKey>,
    ref_state: &DiffRefState,
) -> std::collections::BTreeSet<usize> {
    let mut out = std::collections::BTreeSet::new();
    let Some(ck) = cand_key else {
        return out;
    };
    let cand_map: BTreeMap<&str, &str> = ck
        .patched_tensors()
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_str()))
        .collect();
    let ref_map: BTreeMap<&str, &str> = ref_state
        .key
        .patched_tensors()
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_str()))
        .collect();
    let mut diff_tensors: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for (&name, &sha) in &cand_map {
        if ref_map.get(name).copied() != Some(sha) {
            diff_tensors.insert(name);
        }
    }
    for (&name, &sha) in &ref_map {
        if cand_map.get(name).copied() != Some(sha) {
            diff_tensors.insert(name);
        }
    }
    if diff_tensors.is_empty() {
        return out;
    }
    for planned in plan.planned_operands() {
        if let Some(l) = planned.layer {
            if diff_tensors.contains(planned.operand.tensor.as_str()) {
                out.insert(l);
            }
        }
    }
    out
}

/// Build the exact model-agnostic `tensor_name -> min_layer_index` map from `ComponentOpPlan`
/// (with `final_norm` / `output` mapped to `plan.layers.len()`).
pub(crate) fn tensor_layer_map(plan: &ComponentOpPlan) -> BTreeMap<String, usize> {
    let mut tensor_layer: BTreeMap<String, usize> = BTreeMap::new();
    for planned in plan.planned_operands() {
        if let Some(l) = planned.layer {
            tensor_layer
                .entry(planned.operand.tensor)
                .and_modify(|e| *e = (*e).min(l))
                .or_insert(l);
        }
    }
    for (l, lp) in plan.layers.iter().enumerate() {
        for norm in [
            &lp.pre_attention_norm,
            &lp.post_attention_norm,
            &lp.pre_ffn_norm,
            &lp.post_ffn_norm,
        ]
        .into_iter()
        .flatten()
        {
            tensor_layer.insert(norm.weight.tensor.clone(), l);
        }
        if let Some(s) = &lp.layer_scale {
            tensor_layer.insert(s.tensor.clone(), l);
        }
        match &lp.attention {
            LayerAttention::Softmax(a) => {
                if let Some(qk) = &a.qk_norm {
                    tensor_layer.insert(qk.q.tensor.clone(), l);
                    tensor_layer.insert(qk.k.tensor.clone(), l);
                }
                for b in [&a.q_bias, &a.k_bias, &a.v_bias, &a.o_bias]
                    .into_iter()
                    .flatten()
                {
                    tensor_layer.insert(b.tensor.clone(), l);
                }
            }
            LayerAttention::ShortConv(sc) => {
                tensor_layer.insert(sc.conv_weight.tensor.clone(), l);
                for b in [&sc.in_proj_bias, &sc.conv_bias, &sc.out_proj_bias]
                    .into_iter()
                    .flatten()
                {
                    tensor_layer.insert(b.tensor.clone(), l);
                }
            }
            _ => {}
        }
    }
    let exit_l = plan.layers.len();
    if let Some(n) = &plan.final_norm {
        tensor_layer
            .entry(n.weight.tensor.clone())
            .or_insert(exit_l);
    }
    if let Some(o) = &plan.output {
        tensor_layer
            .entry(o.projection.tensor.clone())
            .or_insert(exit_l);
    }
    if let Some(emb) = &plan.embedding {
        tensor_layer.insert(emb.table.tensor.clone(), 0);
    }
    tensor_layer
}

fn lowest_layer_touching(
    plan: &ComponentOpPlan,
    diff_tensors: &std::collections::BTreeSet<&str>,
) -> Option<usize> {
    if let Some(emb) = &plan.embedding {
        if diff_tensors.contains(emb.table.tensor.as_str()) {
            return Some(0);
        }
    }
    let tensor_layer = tensor_layer_map(plan);
    let mut min_layer: Option<usize> = None;
    for &t in diff_tensors {
        if let Some(&l) = tensor_layer.get(t) {
            min_layer = Some(min_layer.map_or(l, |cur| cur.min(l)));
        } else {
            // Unknown tensor outside mapped layers: fail closed at layer 0.
            return Some(0);
        }
    }
    min_layer
}
