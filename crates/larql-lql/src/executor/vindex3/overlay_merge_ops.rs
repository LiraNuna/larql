//! Session-level overlay interference analysis (`overlay_interference`), orthogonal projection
//! / merging (`project_orthogonal`), and selective head/slice grafting (`graft_overlay`).

use std::path::Path;
use std::sync::Arc;

use larql_vindex::format::vindex3::knowledge::{
    analyze_overlay_interference, graft_external_overlays, load_safetensors_overlay,
    project_orthogonal_overlays, slerp_external_overlays, ExternalOverlaySummary,
    ExternalWeightOverlay, OrthogonalGranularity, OverlayInterferenceReport, SlerpSpec,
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
        let Backend::Vindex3 {
            path,
            runtime,
            prepared_cache,
            ..
        } = &self.backend
        else {
            return Err(LqlError::Execution(
                "overlay_interference requires a bound VINDEX3 container".into(),
            ));
        };
        let ov_a = load_banked_overlay(path, runtime.plan(), prepared_cache, path_a)?;
        let ov_b = load_banked_overlay(path, runtime.plan(), prepared_cache, path_b)?;
        analyze_overlay_interference(path, runtime.plan(), &ov_a, &ov_b, top_k)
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
}
