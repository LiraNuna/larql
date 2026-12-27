//! Streaming entry points over a prepared plan.

use super::super::ComponentOpPlan;
use crate::error::VindexError;
use backend::PlanBackend;
use continuation_registry::BoxedContinuation;
use exit_demand::ExitDemand;
use hyper_connection::Mutation;
use kv::{settle_block, KvState};
use operands::OperandSource;
use prepared::{ExecutionSlice, PreparedOperands};

#[allow(unused_imports)]
use super::*;

/// [`execute_plan_streaming`] over operands the caller already
/// prepared. One-shot callers keep the source-taking form above, which
/// prepares and discards; a server prepares once and calls this.
pub fn execute_prepared_streaming<B: PlanBackend + ?Sized>(
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    tokens: &[u32],
    backend: &B,
    resume: Option<ResumePoint>,
    sink: &mut dyn FnMut(PlaneEvent) -> Result<(), VindexError>,
) -> Result<FinalOutput, VindexError> {
    execute_prepared_streaming_with(
        plan,
        ops,
        tokens,
        backend,
        resume,
        sink,
        None,
        Mutation::None,
    )
}

/// [`execute_prepared_streaming`] over continuation state the caller
/// selected (see [`execute_slice_in`]).
///
/// **Consumes the provider.** A one-shot traversal owns its continuation
/// state for exactly one pass and leaves nothing to continue: it never
/// advances the position, and a resumed pass writes no rows for the
/// layers it skipped. Taking the provider by value makes continuing from
/// it unrepresentable (RESIDUAL-BUS-2). The caller still chooses WHICH
/// provider (CONTINUATION-PLUGIN-1 C3); a stateful session owns its own.
pub fn execute_prepared_streaming_in<B: PlanBackend + ?Sized>(
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    tokens: &[u32],
    backend: &B,
    resume: Option<ResumePoint>,
    sink: &mut dyn FnMut(PlaneEvent) -> Result<(), VindexError>,
    mut state: BoxedContinuation,
) -> Result<FinalOutput, VindexError> {
    execute_prepared_streaming_with(
        plan,
        ops,
        tokens,
        backend,
        resume,
        sink,
        Some(&mut *state),
        Mutation::None,
    )
}

/// [`execute_prepared_streaming`] under a deliberate defect — the
/// wave-19b negative controls on the batch path. Test-only: production
/// has exactly one way in, and it passes [`Mutation::None`].
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn execute_prepared_streaming_mutated<B: PlanBackend + ?Sized>(
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    tokens: &[u32],
    backend: &B,
    resume: Option<ResumePoint>,
    sink: &mut dyn FnMut(PlaneEvent) -> Result<(), VindexError>,
    mutation: Mutation,
    state: Option<&mut dyn KvState>,
) -> Result<FinalOutput, VindexError> {
    execute_prepared_streaming_with(plan, ops, tokens, backend, resume, sink, state, mutation)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_prepared_streaming_with<B: PlanBackend + ?Sized>(
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    tokens: &[u32],
    backend: &B,
    resume: Option<ResumePoint>,
    sink: &mut dyn FnMut(PlaneEvent) -> Result<(), VindexError>,
    state: Option<&mut dyn KvState>,
    mutation: Mutation,
) -> Result<FinalOutput, VindexError> {
    execute_prepared_streaming_with_taps(
        plan, ops, tokens, backend, resume, sink, state, mutation, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_prepared_streaming_with_taps<B: PlanBackend + ?Sized>(
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    tokens: &[u32],
    backend: &B,
    resume: Option<ResumePoint>,
    sink: &mut dyn FnMut(PlaneEvent) -> Result<(), VindexError>,
    state: Option<&mut dyn KvState>,
    mutation: Mutation,
    taps: Option<(&BatchTapRequest, &mut BatchTapOutput)>,
) -> Result<FinalOutput, VindexError> {
    // A pin whose provider has gone or changed invalidates the image;
    // nothing here falls back to another realization. The registry is
    // the image's own — the store's — never a built-in default.
    ops.ensure_stack_ready()?;
    ops.ensure_providers_in(ops.registry())?;
    // And the pin's OTHER authority: the provider executing these pins
    // is the provider that decided them (LOWERING-PLUGIN-1, L4).
    if matches!(ops.slice(), prepared::ExecutionSlice::Endpoints) {
        return Err(VindexError::Parse(
            "endpoints-only operands require a distributed coordinator".into(),
        ));
    }
    ops.ensure_lowered_by(backend)?;
    // A one-shot forward starts a sequence, so any state it is given must
    // be fresh; it then runs over that state exactly as prefill would.
    if let Some(state) = state {
        if state.position() != 0 {
            return Err(VindexError::Parse(format!(
                "a one-shot forward starts a sequence, but its continuation state is already \
                 at position {}; resuming is prefill's job",
                state.position()
            )));
        }
        state.prepare_continuation(
            &continuation::plan_continuation_geometry(plan).map_err(VindexError::Parse)?,
        )?;
        return traverse_with_taps(
            plan,
            ops,
            tokens,
            backend,
            resume,
            sink,
            Some(state),
            mutation,
            taps,
            ExitDemand::EveryRow,
        );
    }
    // Without state, only a wholly-softmax stack can run: `None` keeps its
    // behaviour exactly, including not materialising KV rows a caller
    // never asked for. A stack with a recurrence cannot run without
    // durable buffers, and the executor does not choose who holds them —
    // that is the caller's selection (CONTINUATION-PLUGIN-1, C3). It
    // refuses rather than manufacturing a default provider.
    if let Some(layer) = first_stateful_layer(plan) {
        return Err(VindexError::Parse(format!(
            "layer {layer} keeps continuation state beyond softmax attention; a one-shot \
             forward over this stack needs a continuation provider the caller selected — use \
             the `_in` form of this call"
        )));
    }
    traverse_with_taps(
        plan,
        ops,
        tokens,
        backend,
        resume,
        sink,
        None::<&mut dyn KvState>,
        mutation,
        taps,
        ExitDemand::EveryRow,
    )
}

/// Whether a one-shot forward over `plan` needs continuation state the
/// caller selected — the `_in` forms of the execute calls. True when any
/// layer's attention is not softmax (a recurrence, a conv history, a
/// latent cache): the one rule the executor applies, exposed so a caller
/// asks it rather than re-deriving it.
pub fn requires_continuation(plan: &ComponentOpPlan) -> bool {
    first_stateful_layer(plan).is_some()
}

pub(super) fn first_stateful_layer(plan: &ComponentOpPlan) -> Option<usize> {
    plan.layers
        .iter()
        .position(|l| l.attention.softmax().is_none())
}

/// Batch prefill (VI3-INF-3): the batch traversal over `tokens`,
/// populating the **caller's** continuation state — the same provider
/// a [`decode::DecodeSession`] then resumes via
/// [`with_kv_state`](decode::DecodeSession::with_kv_state). There is
/// no batch-state → decode-state translation and the executor never
/// manufactures a state implementation: continuation state belongs to
/// the caller for its entire lifetime, and execution modes merely
/// consume and update it.
///
/// The provider is `prepare`d with the plan's geometry, appended one
/// conditioned K/V row pair per layer per position (all positions for
/// layer 0, then layer 1 — the opposite interleaving to the decode
/// step's), and its logical position advanced past `tokens`. A
/// provider already holding state is *extended*: positions continue
/// from `kv.position()`, so a long prompt can prefill in chunks.
///
/// Returns the last position's final-normed hidden state and logits,
/// so generation can sample the first continuation token without an
/// extra step.
pub fn prefill_plan<'s, B: PlanBackend + ?Sized>(
    plan: &ComponentOpPlan,
    store: impl Into<OperandSource<'s>>,
    tokens: &[u32],
    backend: &B,
    kv: &mut dyn KvState,
) -> Result<FinalOutput, VindexError> {
    let ops = PreparedOperands::load(plan, store, backend, ExecutionSlice::Full)?;
    prefill_prepared(plan, &ops, tokens, backend, kv)
}

/// [`prefill_plan`] over operands the caller already prepared.
///
/// This is the serve path's prefill: the point of preparing a model
/// once is that batch prefill and the decode session that follows it
/// read the *same* resident operands, instead of each materialising the
/// model for itself.
pub fn prefill_prepared<B: PlanBackend + ?Sized>(
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    tokens: &[u32],
    backend: &B,
    kv: &mut dyn KvState,
) -> Result<FinalOutput, VindexError> {
    prefill_with_demand(
        plan,
        ops,
        tokens,
        backend,
        kv,
        &mut |_| Ok(()),
        ExitDemand::LastRow,
    )
}

/// [`prefill_prepared`] with its planes and transitions delivered to
/// `sink`, so a chunked prefill can be observed.
///
/// **An observation and testing surface, not a product API**
/// (RESIDUAL-BUS-2 D6). It exists so the absolute-position claim (A2) can
/// be witnessed where it matters: the server prefills in chunks, and a
/// provider that already holds state names every transition from its own
/// base position, exactly as decode does. A caller that only wants the
/// logits uses [`prefill_prepared`].
pub fn prefill_prepared_observed<B: PlanBackend + ?Sized>(
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    tokens: &[u32],
    backend: &B,
    kv: &mut dyn KvState,
    sink: &mut dyn FnMut(PlaneEvent) -> Result<(), VindexError>,
) -> Result<FinalOutput, VindexError> {
    prefill_with_demand(plan, ops, tokens, backend, kv, sink, ExitDemand::EveryRow)
}

/// [`prefill_prepared_observed`], additionally collecting batch-prefill taps
/// (`ffn.down_input`, `ffn.down_output`, `short_conv.*`, `attn.head_out`, and `attn.weights`)
/// on `tokens` (both fresh and prefix-cached traversals).
#[allow(clippy::too_many_arguments)]
pub fn prefill_prepared_observed_with_taps<B: PlanBackend + ?Sized>(
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    tokens: &[u32],
    backend: &B,
    kv: &mut dyn KvState,
    sink: &mut dyn FnMut(PlaneEvent) -> Result<(), VindexError>,
    taps: Option<(&BatchTapRequest, &mut BatchTapOutput)>,
) -> Result<FinalOutput, VindexError> {
    prefill_prepared_observed_resumed(plan, ops, tokens, backend, kv, None, sink, taps)
}

/// [`prefill_prepared_observed_with_taps`], optionally resuming mid-stack from a
/// [`ResumePoint`] (skipping frozen prefix layers `0..resume.next_layer`).
#[allow(clippy::too_many_arguments)]
pub fn prefill_prepared_observed_resumed<B: PlanBackend + ?Sized>(
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    tokens: &[u32],
    backend: &B,
    kv: &mut dyn KvState,
    resume: Option<ResumePoint>,
    sink: &mut dyn FnMut(PlaneEvent) -> Result<(), VindexError>,
    taps: Option<(&BatchTapRequest, &mut BatchTapOutput)>,
) -> Result<FinalOutput, VindexError> {
    prefill_with_demand_and_taps(
        plan,
        ops,
        tokens,
        backend,
        kv,
        resume,
        sink,
        taps,
        ExitDemand::EveryRow,
    )
}

/// The one prefill: `demand` says whether the caller can see the final
/// layer's earlier rows.
fn prefill_with_demand<B: PlanBackend + ?Sized>(
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    tokens: &[u32],
    backend: &B,
    kv: &mut dyn KvState,
    sink: &mut dyn FnMut(PlaneEvent) -> Result<(), VindexError>,
    demand: ExitDemand,
) -> Result<FinalOutput, VindexError> {
    prefill_with_demand_and_taps(plan, ops, tokens, backend, kv, None, sink, None, demand)
}

#[allow(clippy::too_many_arguments)]
fn prefill_with_demand_and_taps<B: PlanBackend + ?Sized>(
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    tokens: &[u32],
    backend: &B,
    kv: &mut dyn KvState,
    resume: Option<ResumePoint>,
    sink: &mut dyn FnMut(PlaneEvent) -> Result<(), VindexError>,
    taps: Option<(&BatchTapRequest, &mut BatchTapOutput)>,
    demand: ExitDemand,
) -> Result<FinalOutput, VindexError> {
    ops.ensure_stack_ready()?;
    if matches!(ops.slice(), prepared::ExecutionSlice::Endpoints) {
        return Err(VindexError::Parse(
            "endpoints-only operands require a distributed coordinator".into(),
        ));
    }
    // The pins the one-shot path holds a run to, held here too, and before
    // `kv` is touched.
    ops.ensure_providers_in(ops.registry())?;
    ops.ensure_lowered_by(backend)?;
    // The FULL geometry, KV and recurrent alike. `plan_kv_geometry` is
    // the KV-only adapter and refuses a hybrid plan outright, which was
    // the right answer while nothing could execute one.
    kv.prepare_continuation(
        &continuation::plan_continuation_geometry(plan).map_err(VindexError::Parse)?,
    )?;
    let base = kv.position();
    if let Some(reason) = kv.invalidated() {
        return Err(super::kv::unusable(reason));
    }
    if resume.is_none() {
        ops.admit_tokens(tokens, base)?;
    }
    let outcome = traverse_with_taps(
        plan,
        ops,
        tokens,
        backend,
        resume,
        sink,
        Some(&mut *kv),
        Mutation::None,
        taps,
        demand,
    );
    // A failed prefill has already appended rows. Left in place, a retry would
    // attend to them; no session holds this state yet, so the provider records it.
    settle_block(kv, base, tokens.len(), &mut None, outcome)
}

/// Batch-prefill continuous prefix embeddings (`[n_soft][hidden]`) into `kv` and advance
/// `kv.position()` by `embeds.len()`. Enables native soft-prompt prefix injection: subsequent
/// [`prefill_prepared`] / [`execute_prepared_prefill_position_exits_with_taps`] calls over
/// token IDs execute directly at positions `n_soft .. n_soft + tokens.len()` over the
/// populated KV / ShortConv continuation state.
pub fn prefill_prepared_embeds<B: PlanBackend + ?Sized>(
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    embeds: &[Vec<f32>],
    backend: &B,
    kv: &mut dyn KvState,
) -> Result<FinalOutput, VindexError> {
    ops.ensure_stack_ready()?;
    if matches!(ops.slice(), prepared::ExecutionSlice::Endpoints) {
        return Err(VindexError::Parse(
            "endpoints-only operands require a distributed coordinator".into(),
        ));
    }
    kv.prepare_continuation(
        &continuation::plan_continuation_geometry(plan).map_err(VindexError::Parse)?,
    )?;
    let base = kv.position();
    if let Some(reason) = kv.invalidated() {
        return Err(super::kv::unusable(reason));
    }
    let outcome = traverse_inputs_with_taps(
        plan,
        ops,
        &[],
        Some(embeds),
        backend,
        None,
        &mut |_| Ok(()),
        Some(&mut *kv),
        Mutation::None,
        None,
        false,
        ExitDemand::LastRow,
    );
    settle_block(kv, base, embeds.len(), &mut None, outcome)
}

/// Fast forward-only batch prefill that stops at the final-normed hidden state (`FinalState::Hidden`)
/// and skips the full vocabulary `lm_head` projection (`logits == None`). Callers such as `LOGIT DIFF`
/// can then project ONLY the 2 target vocabulary rows via
/// [`PreparedOperands::head_over_normed_for_tokens`] with bit-exact parity.
pub fn prefill_prepared_hidden<B: PlanBackend + ?Sized>(
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    tokens: &[u32],
    backend: &B,
    kv: &mut dyn KvState,
) -> Result<FinalOutput, VindexError> {
    prefill_prepared_hidden_resumed(plan, ops, tokens, backend, kv, None, &mut |_| Ok(()), None)
}

/// [`prefill_prepared_hidden`], optionally resuming mid-stack from a [`ResumePoint`],
/// forwarding [`PlaneEvent`]s to `sink`, and collecting requested [`BatchTapRequest`] planes
/// (such as `layer_inputs` for frozen-prefix residual checkpointing).
#[allow(clippy::too_many_arguments)]
pub fn prefill_prepared_hidden_resumed<B: PlanBackend + ?Sized>(
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    tokens: &[u32],
    backend: &B,
    kv: &mut dyn KvState,
    resume: Option<ResumePoint>,
    sink: &mut dyn FnMut(PlaneEvent) -> Result<(), VindexError>,
    taps: Option<(&BatchTapRequest, &mut BatchTapOutput)>,
) -> Result<FinalOutput, VindexError> {
    ops.ensure_stack_ready()?;
    if matches!(ops.slice(), prepared::ExecutionSlice::Endpoints) {
        return Err(VindexError::Parse(
            "endpoints-only operands require a distributed coordinator".into(),
        ));
    }
    kv.prepare_continuation(
        &continuation::plan_continuation_geometry(plan).map_err(VindexError::Parse)?,
    )?;
    let base = kv.position();
    if let Some(reason) = kv.invalidated() {
        return Err(super::kv::unusable(reason));
    }
    if resume.is_none() {
        ops.admit_tokens(tokens, base)?;
    }
    let outcome = traverse_inputs_with_taps(
        plan,
        ops,
        tokens,
        None,
        backend,
        resume,
        sink,
        Some(&mut *kv),
        Mutation::None,
        taps,
        false,
        ExitDemand::EveryRow,
    );
    settle_block(kv, base, tokens.len(), &mut None, outcome)
}
