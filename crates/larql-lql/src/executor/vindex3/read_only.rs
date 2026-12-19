//! Thread-safe (`Copy + Send + Sync`) read-only view over a bound VINDEX3 [`Session`].
//!
//! Enables zero-`unsafe` parallel execution of independent top-level prefix-trie subtrees
//! across worker threads (`std::thread::scope`) while sharing resident `PreparedOperands`,
//! `PrefixStateCache`, and `--base-cache`/`--ref-cache` handles without duplicating any
//! execution logic.

use larql_vindex::format::vindex3::knowledge::KnowledgeOverlay;
use larql_vindex::tokenizers::Tokenizer;

use super::diff_attn::AttnSpanProbeSpec;
use super::dla::DlaReport;
use super::logit_diff::{DiffLogitDiffReport, LogitDiffReport};
use super::ref_overlay::resolve_diff_ref;
use super::{prepared_operands_for_session, PreparedCache, V3Runtime};
use crate::ast::{CaptureLayers, ConditionalDlaSpec, DlaTarget};
use crate::error::LqlError;
use crate::executor::Session;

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
