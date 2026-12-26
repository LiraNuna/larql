//! The typed operations behind the VINDEX3 introspection and weight-edit statements, and what they return.
//!
//! Each is a [`super::Session`] method the statement's executor calls and then formats, so other
//! interfaces (CLI batch runner, Python bindings) get the same structured values without building
//! LQL text or parsing console output.

pub use super::patch_statements::{
    AppliedPatch, PatchSummary, PatchesReport, RemovedPatch, SavedPatch,
};
pub use super::vindex3::{
    npy_file_bytes, operand_bits_from_values, operand_origin, plan_prefix_trie_order, AttnKeySpan,
    AttnPositionDiff, AttnSpanMass, AttnSpanProbeSpec, AuditProbeSpec, AuditTraceSpec,
    AuditTraceSummary, BlendComponent, CaptureGeometry, CaptureSpec, Captured, CausalGranularity,
    CausalSweepReport, CausalSweepUnit, CompareBaseline, CompetingToken, CulpritLayerRow,
    CulpritUnitRow, DiffAttnHeadReport, DiffAttnReport, DiffLogitDiffReport,
    DiffOpenerTreeOptions, DiffOpenerTreeReport, DiffRolloutItem, DiffRolloutOptions,
    DiffRolloutReport, DiffSeqKlBatchEntry, DiffSeqKlBatchOptions, DiffSeqKlBatchReport,
    DiffSeqKlReport, DiffTraceDivergenceOptions, DiffTraceDivergenceReport, DiscardedWeightEdits,
    DivergenceCulpritSummary, DlaChannelDelta, DlaChannelRow, DlaColumnDelta, DlaColumnRow,
    DlaDiffReport, DlaHeadDelta, DlaHeadRow, DlaLayerDelta, DlaLayerRow, DlaReport, EditedElement,
    FfnColumnSnrEntry, FfnSlotScanEntry, FitSwigluNeuronOptions, FitSwigluNeuronReport,
    FitSwigluNeuronsOptions, FitSwigluNeuronsReport, FitSwigluTokenDelta, Generated,
    GreedyBatchReport, GreedyPromptResult, GreedyPromptSpec, GreedyStopToken, HeadMaskEntry,
    HeadMaskProbe, HeadSnrEntry, LayerChaosEntry, LayerChaosOptions, LayerChaosReport,
    LogitDiffReport, MarginErosionEntry, MarginFlipEvent, MultiDiffLogitDiffEntry,
    MultiDiffLogitDiffReport, MultiLogitDiffEntry, MultiLogitDiffReport, NpyDescr,
    NullspaceModuleStat, NullspaceProjectOptions, NullspaceProjectReport, NullspaceSpaceStat,
    NullspaceTokenWeightRule, NullspaceTraceSpec, OpenerFlagSummary, OpenerPathDelta,
    OpenerTreePromptReport, OperandValues, OverlayTargetSpec, Prediction, Predictions,
    PrefixTriePlan, ProfileNullspaceSnrOptions, ProfileNullspaceSnrReport, ProjectOutSummary,
    ResumeDlaSpec, RolloutStartSpec, ScaleOverlayOptions, ScaleOverlayReport, ScanFfnRankBy,
    ScanFfnSlotsOptions, ScanFfnSlotsReport, SeqKlBatchItem, SeqKlBucket, SeqKlFlipDla,
    SeqKlPosition, SeqKlTeacher, SnrGroupResult, SoftPromptSummary, SolveHeadDeltaOptions,
    SolveHeadDeltaReport, SolveProtectedConstraint, SolveTargetConstraint, SolvedColumnDeltaStat,
    SolvedHeadDeltaStat, SolvedProbeOutcome, SolvedProtectedSummary, SolvedTargetSummary,
    StagedLowRank, StagedWeightDelta, SuggestHeadMaskReport, SuperpositionAuditReport,
    SuperpositionProbeRow, SwigluCvGridEntry, SwigluCvReport, SwigluNegLeak,
    SwigluNeuronFitOutcome, SwigluNeuronSpec, SwigluQuantSafety, SwigluTokenDeltaOutcome,
    TopTokenDiff, TraceDivergenceItem, TraceDivergenceItemReport, V3ReadOnlyView,
    WarmResumeReport, WeightRead,
};
pub use crate::ast::{
    CaptureContinuation, CaptureLayers, CapturePositions, CaptureSite, ConditionalDlaSpec,
    DlaTarget, ThresholdOp,
};
pub use larql_vindex::format::vindex3::export_delta::{ApplyDeltaReport, SparseDeltaExportReport};
pub use larql_vindex::format::vindex3::knowledge::{
    load_ffn_slot_patches_from_safetensors, AssertFrozenReport, AttentionLayerDeltaNorms,
    FfnSlotPatch, FrozenCompareAgainst, FrozenSpec, FrozenViolation, HeadInterference,
    LayerInterferenceSummary, OrthogonalGranularity, OverlayIntegrityStats,
    OverlayInterferenceReport, OverlayMutationResult, SlerpComponentFilter, SlerpMode, SlerpRule,
    SlerpSpec, TensorInterference,
};
pub use larql_vindex::format::vindex3::stored_tensor::{BareName, TensorListing};
pub use larql_vindex::format::vindex3::weight_patch::structured::OperandBits;
pub use larql_vindex::format::vindex3::weight_patch::LowRankColumnsOp;
