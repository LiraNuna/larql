//! Secondary AST clause and target types split out of `ast.rs`.

use serde::{Deserialize, Serialize};

use super::CaptureLayers;

/// Target projection matrices for `PROJECT OUT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectOutTarget {
    W2,
    OProj,
    ConvOut,
    All,
}

impl ProjectOutTarget {
    pub fn label(self) -> &'static str {
        match self {
            Self::W2 => "w2",
            Self::OProj => "o_proj",
            Self::ConvOut => "conv_out",
            Self::All => "all",
        }
    }
}

/// Target unit specification for counterfactual `PATCH ... AT LAYER <l> SCALE <s>;`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatchUnitTarget {
    Heads(Vec<usize>),
    Columns(Vec<usize>),
    Channels(Vec<usize>),
}

/// Target specification for `OVERLAY`.
#[derive(Debug, Clone, PartialEq)]
pub enum OverlayKind {
    Safetensors { path: String },
    Lora { path: String, scale: Option<f64> },
    Clear,
}

/// Target token specification for `DLA` and `LOGIT DIFF`: a single-token text literal, an explicit
/// vocabulary ID, or (`LOGIT DIFF` / `DIFF LOGIT DIFF` only) `MAX_OTHER [EXCEPT (...)]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DlaTarget {
    Text(String),
    Id(u32),
    MaxOther { except: Vec<DlaTarget> },
}

impl From<&str> for DlaTarget {
    fn from(s: &str) -> Self {
        Self::Text(s.to_string())
    }
}

impl From<String> for DlaTarget {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}

impl From<u32> for DlaTarget {
    fn from(id: u32) -> Self {
        Self::Id(id)
    }
}

impl From<&DlaTarget> for DlaTarget {
    fn from(target: &DlaTarget) -> Self {
        target.clone()
    }
}

/// Threshold comparison operator for `LOGIT DIFF ... WITH DLA IF <op> <thresh>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThresholdOp {
    /// Trigger DLA when `candidate_logit_diff < threshold`.
    Lt,
    /// Trigger DLA when `candidate_logit_diff <= threshold`.
    Le,
    /// Trigger DLA when `candidate_logit_diff > threshold`.
    Gt,
    /// Trigger DLA when `candidate_logit_diff >= threshold`.
    Ge,
    /// Trigger DLA when `|candidate_logit_diff - threshold| > band_tol`.
    OutsideBand,
    /// Trigger DLA when `|candidate_logit_diff - base_logit_diff| > band_tol`
    /// (falling back to `threshold` if no reference `base_logit_diff` is present).
    OutsideBaseBand,
}

/// Optional conditional DLA trigger attached to `LOGIT DIFF` / `DIFF LOGIT DIFF`.
///
/// When the fast forward-only logit difference satisfies [`Self::matches`], the session
/// immediately runs targeted DLA in the same hot session — reusing cached frozen-prefix
/// checkpoints, prefix-trie KV snapshots, or an ephemeral layer-input tap captured at zero
/// extra FLOPs during the Stage-1 forward pass.
#[derive(Debug, Clone, PartialEq)]
pub struct ConditionalDlaSpec {
    pub op: ThresholdOp,
    pub threshold: f32,
    pub band_tol: Option<f32>,
    pub layers: Option<CaptureLayers>,
    pub top_columns: Option<u32>,
    pub top_heads: Option<u32>,
    pub top_channels: Option<u32>,
}

impl ConditionalDlaSpec {
    /// Evaluate whether the conditional DLA pass should trigger.
    ///
    /// Fails closed (returns `true`) on non-finite values so NaN/Inf always surface diagnostics.
    pub fn matches(&self, candidate_val: f32, base_val: Option<f32>) -> bool {
        if !candidate_val.is_finite() {
            return true;
        }
        match self.op {
            ThresholdOp::Lt => candidate_val < self.threshold,
            ThresholdOp::Le => candidate_val <= self.threshold,
            ThresholdOp::Gt => candidate_val > self.threshold,
            ThresholdOp::Ge => candidate_val >= self.threshold,
            ThresholdOp::OutsideBand => {
                let tol = self.band_tol.unwrap_or(0.0).abs();
                (candidate_val - self.threshold).abs() > tol
            }
            ThresholdOp::OutsideBaseBand => {
                let tol = self.band_tol.unwrap_or(0.0).abs();
                let ref_val = base_val.unwrap_or(self.threshold);
                if !ref_val.is_finite() {
                    return true;
                }
                (candidate_val - ref_val).abs() > tol
            }
        }
    }
}
