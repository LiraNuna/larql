//! Thread-safe (`Copy + Send + Sync`) read-only view over a bound VINDEX3 [`Session`].
//!
//! Enables zero-`unsafe` parallel execution of independent top-level prefix-trie subtrees
//! across worker threads (`std::thread::scope`) while sharing resident `PreparedOperands`,
//! `PrefixStateCache`, and `--base-cache`/`--ref-cache` handles without duplicating any
//! execution logic.

use larql_vindex::format::vindex3::knowledge::KnowledgeOverlay;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::tokenizers::Tokenizer;

use super::diff_attn::AttnSpanProbeSpec;
use super::dla::DlaReport;
use super::dla_diff::DlaDiffReport;
use super::logit_diff::{DiffLogitDiffReport, LogitDiffReport};
use super::logit_diff_eval::project_two_logits;
use super::ref_overlay::resolve_diff_ref;
use super::{prepared_operands_for_base, prepared_operands_for_session, PreparedCache, V3Runtime};
use crate::ast::{CaptureLayers, ConditionalDlaSpec, DlaTarget};
use crate::error::LqlError;
use crate::executor::Session;

/// Conditional trigger for automatic `Cand - ResumeRef` component DLA attribution when
/// `set_resume_overlay` is mounted and a probe breaches its gate or drifts past `max_drift`.
#[derive(Debug, Clone)]
pub struct ResumeDlaSpec {
    /// Run `Cand - ResumeRef` DLA whenever the probe's `conditional_dla` triggered (hard breach).
    pub on_breach: bool,
    /// Optional drift threshold vs `resume_ref`'s cached `logit_diff` (e.g. `0.05` logits).
    pub max_drift: Option<f64>,
    /// Optional signed direction for `max_drift`:
    /// - `Some(-1)`: trigger when `cand < resume - max_drift` (drop on `ge` probes)
    /// - `Some(1)`: trigger when `cand > resume + max_drift` (rise on `le` probes)
    /// - `None`: trigger when `|cand - resume| > max_drift` (either direction)
    pub drop_dir: Option<i8>,
    pub layers: Option<CaptureLayers>,
    pub top_columns: Option<u32>,
    pub top_heads: Option<u32>,
    pub top_channels: Option<u32>,
}

impl ResumeDlaSpec {
    pub fn should_trigger(&self, breached: bool, cand_val: f64, resume_val: Option<f64>) -> bool {
        if self.on_breach && breached {
            return true;
        }
        let (Some(thr), Some(rv)) = (self.max_drift, resume_val) else {
            return false;
        };
        if !cand_val.is_finite() || !rv.is_finite() {
            return true;
        }
        let delta = cand_val - rv;
        match self.drop_dir {
            Some(d) if d < 0 => delta < -thr.abs(),
            Some(d) if d > 0 => delta > thr.abs(),
            _ => delta.abs() > thr.abs(),
        }
    }
}

/// Evaluate `resume_ref`'s `logit(id_a) - logit(id_b)` in ~0.05ms when `resume_overlay` is
/// mounted AND its hidden state for `prompt_ids` is already cached in RAM/disk (zero forward
/// pass, and zero Q8 operand lowering when `output.projection` is untouched!).
fn eval_cached_resume_logit_diff(
    view: &V3ReadOnlyView<'_>,
    prompt_ids: &[u32],
    id_a: u32,
    id_b: u32,
) -> Option<f32> {
    let slot = view.prepared_cache.resume_overlay()?;
    let hidden = view
        .prepared_cache
        .get_state_hidden(&slot.state_fp, prompt_ids)?;
    let out_tensor = view
        .runtime
        .plan()
        .output
        .as_ref()
        .map(|o| o.projection.tensor.as_str());
    let output_patched = out_tensor.is_some_and(|ot| {
        slot.key
            .patched_tensors()
            .iter()
            .any(|(n, _)| n.as_str() == ot)
    });
    if !output_patched {
        let (base_ops, _) = prepared_operands_for_base(view.runtime, view.prepared_cache).ok()?;
        let (la, lb) = project_two_logits(
            view.runtime,
            &base_ops,
            &view.runtime.operands(),
            &hidden,
            id_a,
            id_b,
        )
        .ok()?;
        return Some(la - lb);
    }
    let ops = slot
        .ensure_operands(view.runtime, view.prepared_cache)
        .ok()?;
    let overrides = slot.overlay.clone_overrides().ok()?;
    let source = OperandSource::overlaid(view.runtime.store(), &overrides);
    let (la, lb) = project_two_logits(view.runtime, &ops, &source, &hidden, id_a, id_b).ok()?;
    Some(la - lb)
}

impl V3ReadOnlyView<'_> {
    /// `logit_diff_with_options` plus optional automatic `Cand - ResumeRef` component DLA
    /// attribution when `set_resume_overlay` is mounted and a probe breaches or drifts.
    #[allow(clippy::too_many_arguments)]
    pub fn logit_diff_with_resume_dla(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        conditional_dla: Option<&ConditionalDlaSpec>,
        attn_probe: Option<&AttnSpanProbeSpec>,
        resume_dla_spec: Option<&ResumeDlaSpec>,
    ) -> Result<LogitDiffReport, LqlError> {
        let mut r =
            self.logit_diff_with_options(prompt, target_a, target_b, conditional_dla, attn_probe)?;
        let resume_val =
            eval_cached_resume_logit_diff(self, &r.prompt_ids, r.token_id_a, r.token_id_b);
        r.resume_logit_diff = resume_val;
        if let Some(rspec) = resume_dla_spec {
            if self.prepared_cache.resume_overlay().is_some()
                && rspec.should_trigger(
                    r.dla.is_some(),
                    f64::from(r.logit_diff),
                    resume_val.map(f64::from),
                )
            {
                let rdla = self.diff_dla_against_resume_ref(
                    prompt,
                    DlaTarget::Id(r.token_id_a),
                    DlaTarget::Id(r.token_id_b),
                    rspec.layers.as_ref(),
                    rspec.top_columns,
                    rspec.top_heads,
                    rspec.top_channels,
                )?;
                r.resume_logit_diff = Some(rdla.base_logit_diff);
                r.resume_dla = Some(rdla);
            }
        }
        Ok(r)
    }

    /// `diff_logit_diff_with_options` plus optional automatic `Cand - ResumeRef` component DLA
    /// attribution when `set_resume_overlay` is mounted and a probe breaches or drifts.
    #[allow(clippy::too_many_arguments)]
    pub fn diff_logit_diff_with_resume_dla(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        conditional_dla: Option<&ConditionalDlaSpec>,
        attn_probe: Option<&AttnSpanProbeSpec>,
        resume_dla_spec: Option<&ResumeDlaSpec>,
    ) -> Result<DiffLogitDiffReport, LqlError> {
        let mut r = self.diff_logit_diff_with_options(
            prompt,
            target_a,
            target_b,
            conditional_dla,
            attn_probe,
        )?;
        let resume_val =
            eval_cached_resume_logit_diff(self, &r.prompt_ids, r.token_id_a, r.token_id_b);
        r.resume_logit_diff = resume_val;
        if let Some(rspec) = resume_dla_spec {
            if self.prepared_cache.resume_overlay().is_some()
                && rspec.should_trigger(
                    r.dla.is_some(),
                    f64::from(r.candidate_logit_diff),
                    resume_val.map(f64::from),
                )
            {
                let rdla = self.diff_dla_against_resume_ref(
                    prompt,
                    DlaTarget::Id(r.token_id_a),
                    DlaTarget::Id(r.token_id_b),
                    rspec.layers.as_ref(),
                    rspec.top_columns,
                    rspec.top_heads,
                    rspec.top_channels,
                )?;
                r.resume_logit_diff = Some(rdla.base_logit_diff);
                r.resume_dla = Some(rdla);
            }
        }
        Ok(r)
    }
}

/// Borrowed, immutable, `Send + Sync` execution handle over a bound VINDEX3 session.
#[derive(Clone, Copy)]
pub struct V3ReadOnlyView<'a> {
    pub(super) runtime: &'a V3Runtime,
    pub(super) tokenizer: &'a Tokenizer,
    pub(super) overlay: &'a KnowledgeOverlay,
    pub(super) bos_token: Option<u32>,
    pub(super) prepared_cache: &'a PreparedCache,
    pub(super) sim_bf16: bool,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<V3ReadOnlyView<'_>>();
};

impl Session {
    /// Borrow a `Send + Sync` read-only VINDEX3 handle without eager operand warming.
    pub(super) fn v3_read_only_raw(&self, op: &str) -> Result<V3ReadOnlyView<'_>, LqlError> {
        let (runtime, tokenizer, overlay, bos_token, prepared_cache) = self.v3_text_program(op)?;
        Ok(V3ReadOnlyView {
            runtime,
            tokenizer,
            overlay,
            bos_token,
            prepared_cache,
            sim_bf16: self.sim_bf16,
        })
    }

    /// Borrow a `Send + Sync` read-only VINDEX3 handle for parallel subtree execution,
    /// pre-warming active Candidate `PreparedOperands` (and Reference operands when `warm_ref`
    /// is true) once on the calling thread so workers never race on weight lowering.
    pub fn v3_read_only_view(&self, warm_ref: bool) -> Result<V3ReadOnlyView<'_>, LqlError> {
        let view = self.v3_read_only_raw("PARALLEL BATCH")?;
        let _ = prepared_operands_for_session(view.runtime, view.overlay, view.prepared_cache)?;
        if warm_ref {
            let _ = resolve_diff_ref(view.runtime, view.prepared_cache)?;
        }
        Ok(view)
    }

    /// Fast forward-only `logit(target_a) - logit(target_b)` at the prompt's final position.
    pub fn logit_diff(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
    ) -> Result<LogitDiffReport, LqlError> {
        self.logit_diff_with_options(prompt, target_a, target_b, None, None)
    }

    /// Fast forward-only `LOGIT DIFF` with an optional single-pass conditional DLA trigger.
    pub fn logit_diff_with_conditional_dla(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        conditional_dla: Option<&ConditionalDlaSpec>,
    ) -> Result<LogitDiffReport, LqlError> {
        self.logit_diff_with_options(prompt, target_a, target_b, conditional_dla, None)
    }

    /// Fast forward-only `LOGIT DIFF` with optional conditional DLA and/or fused `attn_spans`.
    pub fn logit_diff_with_options(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        conditional_dla: Option<&ConditionalDlaSpec>,
        attn_probe: Option<&AttnSpanProbeSpec>,
    ) -> Result<LogitDiffReport, LqlError> {
        self.v3_read_only_raw("LOGIT DIFF")?
            .logit_diff_with_options(prompt, target_a, target_b, conditional_dla, attn_probe)
    }

    /// Fast forward-only `DIFF LOGIT DIFF` comparing active state against Reference / Base.
    pub fn diff_logit_diff(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
    ) -> Result<DiffLogitDiffReport, LqlError> {
        self.diff_logit_diff_with_options(prompt, target_a, target_b, None, None)
    }

    /// Fast forward-only `DIFF LOGIT DIFF` with an optional single-pass conditional `DIFF DLA`.
    pub fn diff_logit_diff_with_conditional_dla(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        conditional_dla: Option<&ConditionalDlaSpec>,
    ) -> Result<DiffLogitDiffReport, LqlError> {
        self.diff_logit_diff_with_options(prompt, target_a, target_b, conditional_dla, None)
    }

    /// Fast forward-only `DIFF LOGIT DIFF` with optional conditional `DIFF DLA` and/or `attn_spans`.
    pub fn diff_logit_diff_with_options(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        conditional_dla: Option<&ConditionalDlaSpec>,
        attn_probe: Option<&AttnSpanProbeSpec>,
    ) -> Result<DiffLogitDiffReport, LqlError> {
        self.v3_read_only_raw("DIFF LOGIT DIFF")?
            .diff_logit_diff_with_options(prompt, target_a, target_b, conditional_dla, attn_probe)
    }

    /// Fast forward-only `LOGIT DIFF` with optional conditional DLA, fused `attn_spans`, and
    /// automatic `Cand - ResumeRef` component attribution (`resume_dla_spec`).
    #[allow(clippy::too_many_arguments)]
    pub fn logit_diff_with_resume_dla(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        conditional_dla: Option<&ConditionalDlaSpec>,
        attn_probe: Option<&AttnSpanProbeSpec>,
        resume_dla_spec: Option<&ResumeDlaSpec>,
    ) -> Result<LogitDiffReport, LqlError> {
        self.v3_read_only_raw("LOGIT DIFF")?
            .logit_diff_with_resume_dla(
                prompt,
                target_a,
                target_b,
                conditional_dla,
                attn_probe,
                resume_dla_spec,
            )
    }

    /// Fast forward-only `DIFF LOGIT DIFF` with optional conditional `DIFF DLA`, fused `attn_spans`,
    /// and automatic `Cand - ResumeRef` component attribution (`resume_dla_spec`).
    #[allow(clippy::too_many_arguments)]
    pub fn diff_logit_diff_with_resume_dla(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        conditional_dla: Option<&ConditionalDlaSpec>,
        attn_probe: Option<&AttnSpanProbeSpec>,
        resume_dla_spec: Option<&ResumeDlaSpec>,
    ) -> Result<DiffLogitDiffReport, LqlError> {
        self.v3_read_only_raw("DIFF LOGIT DIFF")?
            .diff_logit_diff_with_resume_dla(
                prompt,
                target_a,
                target_b,
                conditional_dla,
                attn_probe,
                resume_dla_spec,
            )
    }

    /// Direct `Cand - ResumeRef` `DIFF DLA` against the mounted `set_resume_overlay` ancestor.
    #[allow(clippy::too_many_arguments)]
    pub fn diff_dla_against_resume_ref(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        layers: Option<&CaptureLayers>,
        top_columns: Option<u32>,
        top_heads: Option<u32>,
        top_channels: Option<u32>,
    ) -> Result<DlaDiffReport, LqlError> {
        self.v3_read_only_raw("DIFF RESUME DLA")?
            .diff_dla_against_resume_ref(
                prompt,
                target_a,
                target_b,
                layers,
                top_columns,
                top_heads,
                top_channels,
            )
    }

    /// Typed direct logit attribution for `target_a` vs `target_b` (text literal or explicit
    /// token ID) at the prompt's final position.
    #[allow(clippy::too_many_arguments)]
    pub fn dla(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        layers: Option<&CaptureLayers>,
        top_columns: Option<u32>,
        top_heads: Option<u32>,
        top_channels: Option<u32>,
    ) -> Result<DlaReport, LqlError> {
        self.v3_read_only_raw("DLA")?.dla(
            prompt,
            target_a,
            target_b,
            layers,
            top_columns,
            top_heads,
            top_channels,
        )
    }
}
