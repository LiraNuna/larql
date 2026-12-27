//! Session-level overlay interference analysis (`overlay_interference`), orthogonal projection
//! / merging (`project_orthogonal`), and selective head/slice grafting (`graft_overlay`).

use std::path::Path;
use std::sync::Arc;

use larql_vindex::format::vindex3::knowledge::{
    analyze_overlay_interference_relative, detect_modified_ffn_slots, graft_external_overlays,
    load_safetensors_overlay, mount_ffn_slots_on_overlay, project_orthogonal_overlays,
    slerp_external_overlays, ExternalOverlaySummary, ExternalWeightOverlay, FfnSlotPatch,
    OrthogonalGranularity, OverlayInterferenceReport, SlerpSpec,
};

use super::overlay_ops::{resolve_target_edits, OverlayTargetSpec};
use super::PreparedCache;
use crate::error::LqlError;
use crate::executor::{Backend, Session};

fn load_banked_overlay(
    container: &Path,
    plan: &larql_vindex::format::vindex3::opplan::ComponentOpPlan,
    prepared_cache: &PreparedCache,
    raw_path: &str,
) -> Result<Arc<ExternalWeightOverlay>, LqlError> {
    if let Some(snap_name) = raw_path.strip_prefix("snapshot:") {
        let snap = prepared_cache
            .get_overlay_snapshot(snap_name)
            .ok_or_else(|| {
                LqlError::Execution(format!("unknown in-RAM overlay snapshot `{snap_name}`"))
            })?;
        return snap.ok_or_else(|| {
            LqlError::Execution(format!(
                "snapshot `{snap_name}` captured untouched Base (no overlay tensors)"
            ))
        });
    }
    if raw_path == "resume_ref" || raw_path == "resume" {
        let slot = prepared_cache.resume_overlay().ok_or_else(|| {
            LqlError::Execution(format!(
                "`{raw_path}` overlay requires an active `set_resume_overlay`"
            ))
        })?;
        return Ok(Arc::clone(&slot.overlay));
    }
    if raw_path == "ref" {
        let slot = prepared_cache.ref_overlay().ok_or_else(|| {
            LqlError::Execution("`ref` overlay requires an active `set_ref_overlay`".into())
        })?;
        return Ok(Arc::clone(&slot.overlay));
    }
    let p = Path::new(raw_path);
    let key = std::fs::canonicalize(p)
        .unwrap_or_else(|_| p.to_path_buf())
        .display()
        .to_string();
    if let Some(hit) = prepared_cache.get_banked_overlay(&key) {
        return Ok(hit);
    }
    let ov = load_safetensors_overlay(container, plan, p)
        .map_err(|e| LqlError::exec(format!("load overlay `{raw_path}` failed"), e))?;
    let arc = Arc::new(ov);
    prepared_cache.put_banked_overlay(key, Arc::clone(&arc));
    Ok(arc)
}

impl Session {
    /// Analyze per-tensor and per-(layer, head) interference (`cosine`, `subspace_overlap`,
    /// destructive/orthogonal/constructive classification, and safe non-colliding graft heads)
    /// between two checkpoint overlays over the bound Base VINDEX3 container.
    pub fn overlay_interference(
        &mut self,
        path_a: &str,
        path_b: &str,
        top_k: usize,
    ) -> Result<OverlayInterferenceReport, LqlError> {
        self.overlay_interference_with_base(path_a, path_b, None, top_k)
    }

    /// Parent-relative variant of [`Session::overlay_interference`]: measures incremental deltas
    /// `W_a - W_parent` vs `W_b - W_parent` (where `base_overlay` may be `None`/`"base"`,
    /// `"resume_ref"`, `"ref"`, `"snapshot:<name>"`, or a checkpoint path), including `gate_proj`
    /// head interference and 6-iter power-iteration spectral norm / effective rank telemetry.
    pub fn overlay_interference_with_base(
        &mut self,
        path_a: &str,
        path_b: &str,
        base_overlay: Option<&str>,
        top_k: usize,
    ) -> Result<OverlayInterferenceReport, LqlError> {
        let Backend::Vindex3 {
            path,
            runtime,
            overlay,
            prepared_cache,
            ..
        } = &self.backend
        else {
            return Err(LqlError::Execution(
                "overlay_interference requires a bound VINDEX3 container".into(),
            ));
        };
        let resolve_side = |spec: &str| -> Result<Arc<ExternalWeightOverlay>, LqlError> {
            if spec == "active" {
                let ov = overlay.external_overlay().cloned().ok_or_else(|| {
                    LqlError::Execution(
                        "overlay_interference side=`active` requires a mounted external overlay"
                            .into(),
                    )
                })?;
                return Ok(Arc::new(ov));
            }
            load_banked_overlay(path, runtime.plan(), prepared_cache, spec)
        };
        let ov_a = resolve_side(path_a)?;
        let ov_b = resolve_side(path_b)?;
        let base_ov: Option<Arc<ExternalWeightOverlay>> = match base_overlay {
            None | Some("base") => None,
            Some(spec) => {
                if let Some(snap_name) = spec.strip_prefix("snapshot:") {
                    prepared_cache
                        .get_overlay_snapshot(snap_name)
                        .ok_or_else(|| {
                            LqlError::Execution(format!(
                                "unknown in-RAM overlay snapshot `{snap_name}`"
                            ))
                        })?
                } else {
                    Some(resolve_side(spec)?)
                }
            }
        };
        analyze_overlay_interference_relative(
            path,
            runtime.plan(),
            base_ov.as_deref(),
            &ov_a,
            &ov_b,
            top_k,
        )
        .map_err(|e| LqlError::exec("overlay_interference failed", e))
    }

    /// Project `cand_path`'s delta orthogonal to `protect_path`'s delta at `tensor`, `head`, or
    /// `row` granularity in RAM, optionally adding `protect_path`'s delta (`add_protected = true`)
    /// to mount an interference-free orthogonal merge (`W_base + Δ_prot + weight * Δ_cand_⊥`).
    #[allow(clippy::too_many_arguments)]
    pub fn project_orthogonal(
        &mut self,
        cand_path: &str,
        protect_path: &str,
        weight: f64,
        granularity: OrthogonalGranularity,
        only_destructive: bool,
        add_protected: bool,
    ) -> Result<ExternalOverlaySummary, LqlError> {
        let Backend::Vindex3 {
            path,
            runtime,
            overlay,
            prepared_cache,
            ..
        } = &mut self.backend
        else {
            return Err(LqlError::Execution(
                "project_orthogonal requires a bound VINDEX3 container".into(),
            ));
        };
        let cand_ov = load_banked_overlay(path, runtime.plan(), prepared_cache, cand_path)?;
        let prot_ov = load_banked_overlay(path, runtime.plan(), prepared_cache, protect_path)?;
        let merged = project_orthogonal_overlays(
            path,
            runtime.plan(),
            &cand_ov,
            &prot_ov,
            weight,
            granularity,
            only_destructive,
            add_protected,
        )
        .map_err(|e| LqlError::exec("project_orthogonal failed", e))?;
        let summary = merged.summary();
        overlay.set_external_overlay(merged);
        prepared_cache.clear_patched();
        Ok(summary)
    }

    /// Graft targeted layers/heads/matrices/columns from `donor_path` (scaled by `scale`) onto
    /// `base_path` directly in RAM and mount the grafted result as the active external overlay.
    pub fn graft_overlay(
        &mut self,
        base_path: &str,
        donor_path: &str,
        targets: &[OverlayTargetSpec],
        scale: f64,
    ) -> Result<ExternalOverlaySummary, LqlError> {
        if targets.is_empty() {
            return Err(LqlError::Execution(
                "graft_overlay requires at least one target".into(),
            ));
        }
        let Backend::Vindex3 {
            path,
            runtime,
            overlay,
            prepared_cache,
            ..
        } = &mut self.backend
        else {
            return Err(LqlError::Execution(
                "graft_overlay requires a bound VINDEX3 container".into(),
            ));
        };
        let base_ov = load_banked_overlay(path, runtime.plan(), prepared_cache, base_path)?;
        let donor_ov = load_banked_overlay(path, runtime.plan(), prepared_cache, donor_path)?;
        let mut edits = Vec::new();
        for target in targets {
            resolve_target_edits(runtime.plan(), donor_ov.tensors(), target, &mut edits)?;
        }
        let grafted =
            graft_external_overlays(path, runtime.plan(), &base_ov, &donor_ov, &edits, scale)
                .map_err(|e| LqlError::exec("graft_overlay failed", e))?;
        let summary = grafted.summary();
        overlay.set_external_overlay(grafted);
        prepared_cache.clear_patched();
        Ok(summary)
    }

    /// Perform in-RAM tiered SLERP / LERP / delta-scaling / layer-grafting over one or two
    /// already-banked safetensors overlays, pinning sandwich post-norm ballast rows and any
    /// frozen attention head / KV-group slices to exact canonical Base with zero disk writes.
    pub fn slerp_overlays(
        &mut self,
        primary_path: &str,
        donor_path: Option<&str>,
        spec: &SlerpSpec,
    ) -> Result<ExternalOverlaySummary, LqlError> {
        let Backend::Vindex3 {
            path,
            runtime,
            overlay,
            prepared_cache,
            ..
        } = &mut self.backend
        else {
            return Err(LqlError::Execution(
                "slerp_overlays requires a bound VINDEX3 container".into(),
            ));
        };
        let primary_ov = load_banked_overlay(path, runtime.plan(), prepared_cache, primary_path)?;
        let donor_ov = match donor_path {
            Some(dp) => Some(load_banked_overlay(
                path,
                runtime.plan(),
                prepared_cache,
                dp,
            )?),
            None => None,
        };
        let merged =
            slerp_external_overlays(path, runtime.plan(), &primary_ov, donor_ov.as_deref(), spec)
                .map_err(|e| LqlError::exec("slerp_overlays failed", e))?;
        let summary = merged.summary();
        overlay.set_external_overlay(merged);
        prepared_cache.clear_patched();
        Ok(summary)
    }

    /// Mount sparse dense-FFN slot patches (`[(slot, w1_row, w3_row, w2_col, scale, zero)]`) on
    /// `layer` (default: final layer) directly in RAM on top of `anchor` (`"active"`, `"resume"`,
    /// `"ref"`, `"base"`, or a banked checkpoint path) with zero disk writes.
    pub fn mount_ffn_slots(
        &mut self,
        anchor: Option<&str>,
        layer: Option<usize>,
        slots: &[FfnSlotPatch],
        pin_ballast: bool,
        ballast_abs: f64,
        ballast_rel: Option<f64>,
    ) -> Result<ExternalOverlaySummary, LqlError> {
        let Backend::Vindex3 {
            path,
            runtime,
            overlay,
            prepared_cache,
            ..
        } = &mut self.backend
        else {
            return Err(LqlError::Execution(
                "mount_ffn_slots requires a bound VINDEX3 container".into(),
            ));
        };
        let target_layer = layer.unwrap_or_else(|| runtime.plan().layers.len().saturating_sub(1));
        let anchor_arc: Option<Arc<ExternalWeightOverlay>> = match anchor {
            None | Some("active") => overlay.external_overlay().cloned().map(Arc::new),
            Some("base") => None,
            Some("resume") | Some("resume_ref") => {
                let slot = prepared_cache.resume_overlay().ok_or_else(|| {
                    LqlError::Execution(
                        "mount_ffn_slots anchor=`resume_ref` requires an active `set_resume_overlay`"
                            .into(),
                    )
                })?;
                Some(Arc::clone(&slot.overlay))
            }
            Some("ref") => {
                let slot = prepared_cache.ref_overlay().ok_or_else(|| {
                    LqlError::Execution(
                        "mount_ffn_slots anchor=`ref` requires an active `set_ref_overlay`".into(),
                    )
                })?;
                Some(Arc::clone(&slot.overlay))
            }
            Some(p) => Some(load_banked_overlay(
                path,
                runtime.plan(),
                prepared_cache,
                p,
            )?),
        };
        let mounted = mount_ffn_slots_on_overlay(
            path,
            runtime.plan(),
            anchor_arc.as_deref(),
            target_layer,
            slots,
            pin_ballast,
            ballast_abs,
            ballast_rel,
        )
        .map_err(|e| LqlError::exec("mount_ffn_slots failed", e))?;
        let summary = mounted.summary();
        overlay.set_external_overlay(mounted);
        prepared_cache.clear_patched();
        Ok(summary)
    }

    /// Detect every dense-FFN slot in `layer` (default: final layer) modified between the active
    /// overlay and `anchor` (default: `resume_overlay` -> `ref_overlay` -> canonical Base), and
    /// mount a `zero(RAW)` overlay with ONLY those slots zeroed (ballast rows pinned to Base)
    /// in RAM for exact `zero(RAW)` vs `add(neuron)` causal decomposition.
    pub fn zero_modified_ffn_slots(
        &mut self,
        anchor: Option<&str>,
        layer: Option<usize>,
        pin_ballast: bool,
    ) -> Result<(Vec<usize>, ExternalOverlaySummary), LqlError> {
        let Backend::Vindex3 {
            path,
            runtime,
            overlay,
            prepared_cache,
            ..
        } = &mut self.backend
        else {
            return Err(LqlError::Execution(
                "zero_modified_ffn_slots requires a bound VINDEX3 container".into(),
            ));
        };
        let target_layer = layer.unwrap_or_else(|| runtime.plan().layers.len().saturating_sub(1));
        let cand_ov = overlay.external_overlay().cloned().ok_or_else(|| {
            LqlError::Execution(
                "zero_modified_ffn_slots requires an active external weight overlay".into(),
            )
        })?;
        let anchor_arc: Option<Arc<ExternalWeightOverlay>> = match anchor {
            None => prepared_cache
                .resume_overlay()
                .map(|s| Arc::clone(&s.overlay))
                .or_else(|| prepared_cache.ref_overlay().map(|s| Arc::clone(&s.overlay))),
            Some("base") => None,
            Some("resume") | Some("resume_ref") => {
                let s = prepared_cache.resume_overlay().ok_or_else(|| {
                    LqlError::Execution(
                        "zero_modified_ffn_slots anchor=`resume_ref` requires `set_resume_overlay`"
                            .into(),
                    )
                })?;
                Some(Arc::clone(&s.overlay))
            }
            Some("ref") => {
                let s = prepared_cache.ref_overlay().ok_or_else(|| {
                    LqlError::Execution(
                        "zero_modified_ffn_slots anchor=`ref` requires `set_ref_overlay`".into(),
                    )
                })?;
                Some(Arc::clone(&s.overlay))
            }
            Some(p) => Some(load_banked_overlay(
                path,
                runtime.plan(),
                prepared_cache,
                p,
            )?),
        };
        let modified = detect_modified_ffn_slots(
            path,
            runtime.plan(),
            anchor_arc.as_deref(),
            &cand_ov,
            target_layer,
        )
        .map_err(|e| LqlError::exec("detect_modified_ffn_slots failed", e))?;
        if modified.is_empty() {
            return Ok((Vec::new(), cand_ov.summary()));
        }
        let patches: Vec<FfnSlotPatch> = modified
            .iter()
            .copied()
            .map(FfnSlotPatch::zero_slot)
            .collect();
        // Mount zero-slot patches on `&cand_ov` (not `anchor_arc`) so non-`target_layer`
        // weights on the active candidate are preserved intact.
        let zeroed = mount_ffn_slots_on_overlay(
            path,
            runtime.plan(),
            Some(&cand_ov),
            target_layer,
            &patches,
            pin_ballast,
            1e-3,
            Some(0.10),
        )
        .map_err(|e| LqlError::exec("zero_modified_ffn_slots mount failed", e))?;
        let summary = zeroed.summary();
        overlay.set_external_overlay(zeroed);
        prepared_cache.clear_patched();
        Ok((modified, summary))
    }
}
