//! Execution of `OVERLAY SAFETENSORS`, `OVERLAY LORA`, and `OVERLAY CLEAR` on VINDEX3 bindings.

use std::path::Path;

use larql_vindex::format::vindex3::knowledge::{
    check_frozen_invariants, check_frozen_invariants_against,
    compute_relative_overlay_integrity_stats, load_lora_overlay, load_safetensors_overlay,
    AssertFrozenReport, ExternalOverlaySummary, FrozenCompareAgainst, FrozenSpec,
    OverlayIntegrityStats,
};

use crate::ast::OverlayKind;
use crate::error::LqlError;
use crate::executor::{Backend, Session};

impl Session {
    /// Typed operation behind `OVERLAY SAFETENSORS` / `OVERLAY LORA` / `OVERLAY CLEAR`.
    /// Returns `Some(summary)` when an overlay was mounted, or `None` when cleared.
    pub fn apply_external_overlay(
        &mut self,
        kind: &OverlayKind,
    ) -> Result<Option<ExternalOverlaySummary>, LqlError> {
        let (path, runtime, overlay, prepared_cache) = match &mut self.backend {
            Backend::Vindex3 {
                path,
                runtime,
                overlay,
                prepared_cache,
                ..
            } => (path, runtime, overlay, prepared_cache),
            Backend::None => return Err(LqlError::NoBackend),
            _ => {
                return Err(LqlError::Execution(
                    "OVERLAY requires a bound canonical VINDEX3 container".into(),
                ));
            }
        };

        if overlay.has_knowledge_state() {
            return Err(LqlError::Execution(
                "OVERLAY refused: knowledge edits (INSERT / UPDATE / DELETE) are pending in this session".into(),
            ));
        }

        let (summary, needs_refresh) = match kind {
            OverlayKind::Clear => {
                overlay.clear_external_overlay();
                prepared_cache.clear_patched();
                (None, overlay.has_weight_ops())
            }
            OverlayKind::Safetensors { path: src } => {
                let loaded = load_safetensors_overlay(path, runtime.plan(), Path::new(src))
                    .map_err(|e| LqlError::exec("OVERLAY SAFETENSORS failed", e))?;
                let summary = loaded.summary();
                overlay.set_external_overlay(loaded);
                prepared_cache.clear_patched();
                (Some(summary), overlay.has_weight_ops())
            }
            OverlayKind::Lora { path: src, scale } => {
                let loaded = load_lora_overlay(path, runtime.plan(), Path::new(src), *scale)
                    .map_err(|e| LqlError::exec("OVERLAY LORA failed", e))?;
                let summary = loaded.summary();
                overlay.set_external_overlay(loaded);
                prepared_cache.clear_patched();
                (Some(summary), overlay.has_weight_ops())
            }
        };
        if needs_refresh {
            let _ = self.refresh_live_weights();
        }
        Ok(summary)
    }

    pub(crate) fn exec_overlay(&mut self, kind: &OverlayKind) -> Result<Vec<String>, LqlError> {
        match self.apply_external_overlay(kind)? {
            None => Ok(vec![
                "Cleared external weight overlay (restored bound base container).".into(),
            ]),
            Some(s) => {
                let mut lines = vec![format!(
                    "Mounted {} overlay from {} ({} modified tensor(s), {} unchanged skipped, {} scanned, {:.0}ms):",
                    s.kind,
                    s.source,
                    s.overlaid_tensors,
                    s.unchanged_skipped,
                    s.total_scanned,
                    s.elapsed_ms,
                )];
                if let Some(sc) = s.lora_scale {
                    lines.push(format!("  lora_scale: {sc}"));
                }
                for name in s.tensors.iter().take(12) {
                    lines.push(format!("  overlaid:   {name}"));
                }
                if s.tensors.len() > 12 {
                    lines.push(format!("  ... and {} more tensor(s)", s.tensors.len() - 12));
                }
                Ok(lines)
            }
        }
    }

    /// Verify structural freeze and relative-ballast invariants on the currently mounted
    /// external weight overlay against the bound VINDEX3 container's `ComponentOpPlan`
    /// (comparing against canonical `Base`, mounted `resume_ref`, or mounted `ref` per `spec.against`).
    pub fn assert_frozen(&self, spec: &FrozenSpec) -> Result<AssertFrozenReport, LqlError> {
        let (rep, _) = self.assert_frozen_with_relative_stats(spec)?;
        Ok(rep)
    }

    /// Same as [`Session::assert_frozen`], also returning the computed relative
    /// [`OverlayIntegrityStats`] when `spec.against == ResumeRef` so mount telemetry can emit
    /// `||Δinit||` norms without recomputing them.
    pub fn assert_frozen_with_relative_stats(
        &self,
        spec: &FrozenSpec,
    ) -> Result<(AssertFrozenReport, Option<(String, OverlayIntegrityStats)>), LqlError> {
        let (path, runtime, overlay, prepared_cache) = match &self.backend {
            Backend::Vindex3 {
                path,
                runtime,
                overlay,
                prepared_cache,
                ..
            } => (path, runtime, overlay, prepared_cache),
            Backend::None => return Err(LqlError::NoBackend),
            _ => {
                return Err(LqlError::Execution(
                    "ASSERT FROZEN requires a bound canonical VINDEX3 container".into(),
                ));
            }
        };
        if overlay.has_weight_ops() {
            return Err(LqlError::Execution(
                "ASSERT FROZEN refused: staged session weight ops (PATCH / PROJECT OUT / UPDATE WEIGHTS) are active; discard weight edits before asserting overlay freeze invariants".into(),
            ));
        }
        match spec.against {
            FrozenCompareAgainst::Base => {
                let rep = check_frozen_invariants(runtime.plan(), overlay.external_overlay(), spec)
                    .map_err(|e| LqlError::exec("ASSERT FROZEN failed", e))?;
                Ok((rep, None))
            }
            FrozenCompareAgainst::ResumeRef => {
                let slot = prepared_cache.resume_overlay().ok_or_else(|| {
                    LqlError::Execution(
                        "ASSERT FROZEN against=`resume_ref` requires an active `set_resume_overlay` parent"
                            .into(),
                    )
                })?;
                let (rep, stats) = check_frozen_invariants_against(
                    path,
                    runtime.plan(),
                    overlay.external_overlay(),
                    Some(&slot.overlay),
                    spec,
                )
                .map_err(|e| LqlError::exec("ASSERT FROZEN (vs resume_ref) failed", e))?;
                Ok((rep, Some((slot.source.clone(), stats))))
            }
            FrozenCompareAgainst::Ref => {
                let slot = prepared_cache.ref_overlay().ok_or_else(|| {
                    LqlError::Execution(
                        "ASSERT FROZEN against=`ref` requires an active `set_ref_overlay` baseline"
                            .into(),
                    )
                })?;
                let (rep, _) = check_frozen_invariants_against(
                    path,
                    runtime.plan(),
                    overlay.external_overlay(),
                    Some(&slot.overlay),
                    spec,
                )
                .map_err(|e| LqlError::exec("ASSERT FROZEN (vs ref) failed", e))?;
                Ok((rep, None))
            }
        }
    }

    /// Compute incremental integrity norms (`||Δinit||` per-layer attn/FFN Frobenius norms,
    /// per-head norms, and relative ballast drift) of the active external overlay relative to
    /// the mounted `set_resume_overlay` parent. Returns `Ok(None)` when no `resume_overlay`
    /// is mounted.
    pub fn relative_resume_overlay_stats(
        &self,
    ) -> Result<Option<(String, OverlayIntegrityStats)>, LqlError> {
        let Backend::Vindex3 {
            path,
            runtime,
            overlay,
            prepared_cache,
            ..
        } = &self.backend
        else {
            return Ok(None);
        };
        let Some(slot) = prepared_cache.resume_overlay() else {
            return Ok(None);
        };
        let (stats, _) = compute_relative_overlay_integrity_stats(
            path,
            runtime.plan(),
            overlay.external_overlay(),
            Some(&slot.overlay),
        )
        .map_err(|e| LqlError::exec("compute delta vs resume_ref failed", e))?;
        Ok(Some((slot.source.clone(), stats)))
    }

    pub(crate) fn exec_assert_frozen(&self, spec: &FrozenSpec) -> Result<Vec<String>, LqlError> {
        let rep = self.assert_frozen(spec)?;
        if rep.ok {
            return Ok(vec![format!(
                "ASSERT FROZEN PASSED (checked {} modified tensor(s), rel_ballast={:.6} across {}r, tol={:.2e}).",
                rep.checked_tensors, rep.max_rel_ballast_drift, rep.rel_ballast_rows_checked, rep.tol
            )]);
        }
        let details: Vec<String> = rep
            .violations
            .iter()
            .take(16)
            .map(|v| {
                format!(
                    "{} {} ||ΔW||={:.6} > {:.2e}",
                    v.category, v.target, v.delta_norm, v.tol
                )
            })
            .collect();
        let extra = if rep.violations.len() > 16 {
            format!(" (+{} more)", rep.violations.len() - 16)
        } else {
            String::new()
        };
        Err(LqlError::Execution(format!(
            "ASSERT FROZEN FAILED ({} violation(s)): {}{}",
            rep.violations.len(),
            details.join("; "),
            extra
        )))
    }
}
