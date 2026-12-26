//! Native `DIFF DLA` execution: compares the current VINDEX3 session state (active `OVERLAY`,
//! live weight edits, and/or active `SOFT_PROMPT`) against the untouched bound Base container
//! in a single hot session (reusing resident `cache.base` in 0ms), computing exact per-layer,
//! per-head, per-column/neuron, and per-channel attribution deltas (`candidate - base`).

use std::collections::BTreeMap;

use larql_vindex::format::vindex3::opplan::exec::controls::with_sim_bf16_residual;
use larql_vindex::format::vindex3::opplan::{LayerAttention, LayerFfn};
use serde::Serialize;

use super::dla::compute_dla_on_ids;
use super::dla_math::{dot_f64, resolve_dla_layers, resolve_dla_target, DlaCheckpointOpts};
use super::ref_overlay::{first_dirty_layer_between, resolve_diff_ref, DiffRefState};
use super::{
    encode_raw_prompt, prepared_operands_for_session, BaseDlaCacheKey, DlaResumeCheckpoint,
};
use crate::ast::{CaptureLayers, DlaTarget};
use crate::error::LqlError;
use crate::executor::Session;

/// Per-layer attribution delta (`candidate - base`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DlaLayerDelta {
    pub layer: usize,
    pub mixer: &'static str,
    pub base_operator_dla: f32,
    pub candidate_operator_dla: f32,
    pub delta_operator_dla: f32,
    pub base_ffn_dla: f32,
    pub candidate_ffn_dla: f32,
    pub delta_ffn_dla: f32,
    pub base_layer_dla: f32,
    pub candidate_layer_dla: f32,
    pub delta_layer_dla: f32,
}

/// Per-head attention attribution delta (`candidate - base`), decomposed additively into:
/// - `weight_term`: `dot(base_head_out, cand_head_proj - base_head_proj)` (direct `o_proj` / downstream norm effect)
/// - `act_term`: `dot(cand_head_out - base_head_out, cand_head_proj)` (upstream routing / QKV / gate effect)
///
/// Satisfies `weight_term + act_term == delta`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DlaHeadDelta {
    pub layer: usize,
    pub head: usize,
    pub base: f32,
    pub candidate: f32,
    pub delta: f32,
    pub weight_term: f32,
    pub act_term: f32,
}

/// Per-column/neuron FFN attribution delta (`candidate - base`), decomposed additively into:
/// - `weight_term`: `base_act * (cand_proj - base_proj)` (direct `w2` column / downstream norm effect)
/// - `act_term`: `(cand_act - base_act) * cand_proj` (upstream `w1`/`w3` gate activation effect)
///
/// Satisfies `weight_term + act_term == delta`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DlaColumnDelta {
    pub layer: usize,
    pub column: usize,
    pub base: f32,
    pub candidate: f32,
    pub delta: f32,
    pub weight_term: f32,
    pub act_term: f32,
}

/// Per-channel ShortConv attribution delta (`candidate - base`), decomposed additively into:
/// - `weight_term`: `base_act * (cand_proj - base_proj)` (direct `out_proj` / downstream norm effect)
/// - `act_term`: `(cand_act - base_act) * cand_proj` (upstream `in_proj`/`conv` gating effect)
///
/// Satisfies `weight_term + act_term == delta`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DlaChannelDelta {
    pub layer: usize,
    pub channel: usize,
    pub base: f32,
    pub candidate: f32,
    pub delta: f32,
    pub weight_term: f32,
    pub act_term: f32,
}

/// Structured result of `DIFF DLA "<prompt>" FOR ... VS ...;`.
#[derive(Debug, Clone, Serialize)]
pub struct DlaDiffReport {
    pub prompt_ids: Vec<u32>,
    pub target_a: String,
    pub token_id_a: u32,
    pub target_b: String,
    pub token_id_b: u32,
    pub base_logit_diff: f32,
    pub candidate_logit_diff: f32,
    pub delta_logit_diff: f32,
    pub base_embedding_dla: f32,
    pub candidate_embedding_dla: f32,
    pub delta_embedding_dla: f32,
    pub candidate_has_weight_edits: bool,
    pub candidate_has_soft_prompt: bool,
    pub base_cached: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub candidate_cached: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume_layer: Option<usize>,
    pub layer_deltas: Vec<DlaLayerDelta>,
    pub head_deltas: Vec<DlaHeadDelta>,
    pub column_deltas: Vec<DlaColumnDelta>,
    pub channel_deltas: Vec<DlaChannelDelta>,
    pub elapsed_ms: f64,
}

impl Session {
    /// Compare DLA on the session's active state (weight overlay/edits + soft prompt) against
    /// the untouched base container without reloading base weights.
    #[allow(clippy::too_many_arguments)]
    pub fn diff_dla(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        layers: Option<&CaptureLayers>,
        top_columns: Option<u32>,
        top_heads: Option<u32>,
        top_channels: Option<u32>,
    ) -> Result<DlaDiffReport, LqlError> {
        self.diff_dla_with_cand_resume(
            prompt,
            target_a,
            target_b,
            layers,
            top_columns,
            top_heads,
            top_channels,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn diff_dla_with_cand_resume(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        layers: Option<&CaptureLayers>,
        top_columns: Option<u32>,
        top_heads: Option<u32>,
        top_channels: Option<u32>,
        cand_resume_override: Option<(usize, DlaResumeCheckpoint)>,
    ) -> Result<DlaDiffReport, LqlError> {
        self.v3_read_only_raw("DIFF DLA")?
            .diff_dla_with_cand_resume(
                prompt,
                target_a,
                target_b,
                layers,
                top_columns,
                top_heads,
                top_channels,
                cand_resume_override,
            )
    }
}

impl super::V3ReadOnlyView<'_> {
    /// Thread-safe (`Sync`) `DIFF DLA` over a read-only VINDEX3 view.
    #[allow(clippy::too_many_arguments)]
    pub fn diff_dla(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        layers: Option<&CaptureLayers>,
        top_columns: Option<u32>,
        top_heads: Option<u32>,
        top_channels: Option<u32>,
    ) -> Result<DlaDiffReport, LqlError> {
        self.diff_dla_with_cand_resume(
            prompt,
            target_a,
            target_b,
            layers,
            top_columns,
            top_heads,
            top_channels,
            None,
        )
    }

    /// Compare Candidate DLA directly against the mounted lightweight `set_resume_overlay`
    /// ancestor (`Cand - ResumeRef`) with exact `weight_term` / `act_term` decomposition.
    /// When `layers` is `None`, automatically attributes only the unlocked layers
    /// `first_dirty_layer(Cand, ResumeRef)..num_layers` so both sides resume at the dirty boundary.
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
        let slot = self.prepared_cache.resume_overlay().ok_or_else(|| {
            LqlError::Execution(
                "diff_dla_against_resume_ref requires an active `set_resume_overlay` parent".into(),
            )
        })?;
        let ref_state = slot.to_diff_ref_state(self.runtime, self.prepared_cache)?;
        let auto_layers: Option<CaptureLayers> = if layers.is_none() {
            let soft_prompt = self.prepared_cache.soft_prompt();
            let (cand_ops, cand_overrides, cand_key) =
                prepared_operands_for_session(self.runtime, self.overlay, self.prepared_cache)?;
            let n_layers = self.runtime.plan().layers.len();
            if soft_prompt.is_some() || cand_key.is_none() {
                None
            } else if cand_key.as_ref() == Some(&ref_state.key) {
                (n_layers > 0).then(|| CaptureLayers::One(n_layers - 1))
            } else {
                match first_dirty_layer_between(
                    self.runtime,
                    &cand_ops,
                    cand_overrides.as_ref(),
                    cand_key.as_ref(),
                    &ref_state,
                ) {
                    Some(l) if l < n_layers => Some(CaptureLayers::Many((l..n_layers).collect())),
                    Some(_) if n_layers > 0 => Some(CaptureLayers::One(n_layers - 1)),
                    // Differing keys with `None` means L00 / embed_tokens / unmapped tensor changed:
                    // attribute all layers rather than dropping 0..n_layers-1.
                    _ => None,
                }
            }
        } else {
            None
        };
        let eff_layers = layers.or(auto_layers.as_ref());
        self.diff_dla_against_ref_state(
            ref_state,
            prompt,
            target_a,
            target_b,
            eff_layers,
            top_columns,
            top_heads,
            top_channels,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn diff_dla_with_cand_resume(
        &self,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        layers: Option<&CaptureLayers>,
        top_columns: Option<u32>,
        top_heads: Option<u32>,
        top_channels: Option<u32>,
        cand_resume_override: Option<(usize, DlaResumeCheckpoint)>,
    ) -> Result<DlaDiffReport, LqlError> {
        let ref_state = resolve_diff_ref(self.runtime, self.prepared_cache)?;
        self.diff_dla_against_ref_state(
            ref_state,
            prompt,
            target_a,
            target_b,
            layers,
            top_columns,
            top_heads,
            top_channels,
            cand_resume_override,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn diff_dla_against_ref_state(
        &self,
        ref_state: DiffRefState,
        prompt: &str,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        layers: Option<&CaptureLayers>,
        top_columns: Option<u32>,
        top_heads: Option<u32>,
        top_channels: Option<u32>,
        cand_resume_override: Option<(usize, DlaResumeCheckpoint)>,
    ) -> Result<DlaDiffReport, LqlError> {
        let prompt_ids = encode_raw_prompt(self.tokenizer, prompt, self.bos_token)?;
        self.diff_dla_against_ref_state_ids(
            &ref_state,
            prompt_ids,
            target_a,
            target_b,
            layers,
            top_columns,
            top_heads,
            top_channels,
            cand_resume_override,
        )
    }

    /// Exact token-ID variant of `DIFF DLA` against an already-resolved [`DiffRefState`],
    /// avoiding BPE round-trip mismatch at arbitrary divergence prefixes `prefix_ids`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn diff_dla_against_ref_state_ids(
        &self,
        ref_state: &DiffRefState,
        prompt_ids_for_key: Vec<u32>,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        layers: Option<&CaptureLayers>,
        top_columns: Option<u32>,
        top_heads: Option<u32>,
        top_channels: Option<u32>,
        cand_resume_override: Option<(usize, DlaResumeCheckpoint)>,
    ) -> Result<DlaDiffReport, LqlError> {
        self.diff_dla_against_ref_state_ids_with_sim(
            ref_state,
            prompt_ids_for_key,
            target_a,
            target_b,
            layers,
            top_columns,
            top_heads,
            top_channels,
            cand_resume_override,
            self.sim_bf16,
            self.sim_bf16,
        )
    }

    /// Asymmetric-`sim_bf16` token-ID `DIFF DLA`: runs Reference with `sim_bf16_ref` and
    /// Candidate with `sim_bf16_cand`. Any side whose `sim_bf16` differs from `self.sim_bf16`
    /// bypasses all session RAM & disk caches so `f32`/`bf16` cache entries are never mixed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn diff_dla_against_ref_state_ids_with_sim(
        &self,
        ref_state: &DiffRefState,
        prompt_ids_for_key: Vec<u32>,
        target_a: impl Into<DlaTarget>,
        target_b: impl Into<DlaTarget>,
        layers: Option<&CaptureLayers>,
        top_columns: Option<u32>,
        top_heads: Option<u32>,
        top_channels: Option<u32>,
        cand_resume_override: Option<(usize, DlaResumeCheckpoint)>,
        sim_bf16_ref: bool,
        sim_bf16_cand: bool,
    ) -> Result<DlaDiffReport, LqlError> {
        let target_a = target_a.into();
        let target_b = target_b.into();
        let (runtime, tokenizer, overlay, prepared_cache) = (
            self.runtime,
            self.tokenizer,
            self.overlay,
            self.prepared_cache,
        );
        let start = std::time::Instant::now();
        let ref_cache_ok = sim_bf16_ref == self.sim_bf16;
        let cand_cache_ok = sim_bf16_cand == self.sim_bf16;

        // Build immutable Base DLA cache key so multi-checkpoint overlay sweeps reuse Base DLA!
        let plan = runtime.plan();
        let output_op = plan
            .output
            .as_ref()
            .ok_or_else(|| LqlError::Execution("the component carries no output head".into()))?;
        let vocab_size = output_op.projection.shape[0];
        let (id_a, _) = resolve_dla_target(tokenizer, &target_a, "FOR", vocab_size)?;
        let (id_b, _) = resolve_dla_target(tokenizer, &target_b, "VS", vocab_size)?;
        let req_layers = resolve_dla_layers(layers, plan.layers.len())?;
        let base_dla_key = BaseDlaCacheKey {
            prompt_ids: prompt_ids_for_key.clone(),
            token_id_a: id_a,
            token_id_b: id_b,
            layers: req_layers.clone(),
            want_columns: top_columns.unwrap_or(0) > 0,
            want_heads: top_heads.unwrap_or(0) > 0,
            want_channels: top_channels.unwrap_or(0) > 0,
        };

        // Resolve Candidate against the supplied `ref_state` (Base, Ref overlay, or Resume parent).
        let (cand_ops, cand_overrides, cand_key) =
            prepared_operands_for_session(runtime, overlay, prepared_cache)?;
        let soft_prompt = prepared_cache.soft_prompt();
        let candidate_has_weight_edits = cand_overrides.is_some();
        let candidate_has_soft_prompt = soft_prompt.is_some();

        let dirty_layer = (!candidate_has_soft_prompt)
            .then(|| {
                first_dirty_layer_between(
                    runtime,
                    &cand_ops,
                    cand_overrides.as_ref(),
                    cand_key.as_ref(),
                    ref_state,
                )
            })
            .flatten();
        let min_tap_layer = req_layers
            .iter()
            .copied()
            .filter(|&l| {
                (base_dla_key.want_columns
                    && plan.layers[l]
                        .ffn
                        .as_ref()
                        .and_then(LayerFfn::dense)
                        .is_some())
                    || (base_dla_key.want_heads && plan.layers[l].attention.softmax().is_some())
                    || (base_dla_key.want_channels
                        && matches!(plan.layers[l].attention, LayerAttention::ShortConv(_)))
            })
            .min()
            .unwrap_or(plan.layers.len());
        let target_resume = dirty_layer.map(|d| d.min(min_tap_layer)).filter(|&l| l > 0);
        let resume_pfp = target_resume
            .and_then(|l| {
                super::disk_cache::prefix_state_fingerprint(plan, Some(&ref_state.key), None, l)
            })
            .unwrap_or_else(|| ref_state.state_fp.clone());

        // 1. Run Reference (Base or mounted Ref overlay) via state-keyed DLA cache when
        // `sim_bf16_ref == self.sim_bf16`; otherwise run cache-isolated without polluting caches.
        let (base_report, base_cached) =
            with_sim_bf16_residual(sim_bf16_ref, || -> Result<_, LqlError> {
            if ref_cache_ok {
                if let Some(cached) =
                    prepared_cache.get_state_dla(&ref_state.state_fp, &base_dla_key)
                {
                    return Ok((cached, true));
                }
            }
            let base_ckpt_opts = if ref_cache_ok {
                let target_already_cached = target_resume.is_none_or(|tr| {
                    prepared_cache
                        .get_state_layer_exact(&resume_pfp, &prompt_ids_for_key, tr)
                        .is_some()
                });
                let base_resume = target_already_cached
                    .then(|| {
                        prepared_cache
                            .get_prefix_layer_at_most(
                                plan,
                                Some(&ref_state.key),
                                None,
                                &prompt_ids_for_key,
                                min_tap_layer,
                            )
                            .map(|(rl, c)| (rl, DlaResumeCheckpoint::Full(c)))
                            .filter(|(rl, ckpt)| ckpt.satisfies_dla_layers(*rl, &req_layers))
                    })
                    .flatten();
                DlaCheckpointOpts {
                    capture_layer: if base_resume.is_some() {
                        None
                    } else {
                        target_resume
                    },
                    capture_state_fp: resume_pfp.clone(),
                    resume_from: base_resume,
                }
            } else {
                DlaCheckpointOpts {
                    capture_layer: None,
                    capture_state_fp: String::new(),
                    resume_from: None,
                }
            };
            let report = compute_dla_on_ids(
                runtime,
                tokenizer,
                prepared_cache,
                &ref_state.ops,
                ref_state.overrides.as_ref(),
                ref_cache_ok.then(|| ref_state.key.clone()),
                None,
                prompt_ids_for_key.clone(),
                &target_a,
                &target_b,
                layers,
                top_columns,
                top_heads,
                top_channels,
                false,
                &base_ckpt_opts,
                start,
            )?;
            if ref_cache_ok {
                prepared_cache.put_state_dla(
                    &ref_state.state_fp,
                    base_dla_key.clone(),
                    report.clone(),
                );
            }
            Ok((report, false))
        })?;

        // 2. Run Candidate (active overlay/weight edits + active soft prompt), checking
        // overlay-keyed cache first when `sim_bf16_cand == self.sim_bf16`; otherwise run
        // cache-isolated under `sim_bf16_cand`.
        let (cand_report, candidate_cached, resume_layer) =
            with_sim_bf16_residual(sim_bf16_cand, || -> Result<_, LqlError> {
                let cand_fp = if cand_cache_ok {
                    super::disk_cache::state_fingerprint(cand_key.as_ref(), soft_prompt.as_deref())
                } else {
                    None
                };
                if let Some(cached) = cand_fp
                    .as_deref()
                    .and_then(|fp| prepared_cache.get_state_dla(fp, &base_dla_key))
                {
                    return Ok((cached, true, None));
                }
                let (rl, cand_ckpt_opts) = if cand_cache_ok {
                    let resume_from = cand_resume_override
                        .filter(|(rl, ckpt)| {
                            *rl <= min_tap_layer && ckpt.satisfies_dla_layers(*rl, &req_layers)
                        })
                        .or_else(|| {
                            target_resume
                                .and_then(|max_l| {
                                    prepared_cache.get_prefix_layer_at_most(
                                        plan,
                                        Some(&ref_state.key),
                                        None,
                                        &prompt_ids_for_key,
                                        max_l,
                                    )
                                })
                                .map(|(rl, c)| (rl, DlaResumeCheckpoint::Full(c)))
                                .filter(|(rl, ckpt)| ckpt.satisfies_dla_layers(*rl, &req_layers))
                        });
                    let rl = resume_from.as_ref().map(|(rl, _)| *rl);
                    let opts = DlaCheckpointOpts {
                        capture_layer: if resume_from.is_none() {
                            target_resume
                        } else {
                            None
                        },
                        capture_state_fp: if resume_from.is_none() {
                            resume_pfp
                        } else {
                            String::new()
                        },
                        resume_from,
                    };
                    (rl, opts)
                } else {
                    (
                        None,
                        DlaCheckpointOpts {
                            capture_layer: None,
                            capture_state_fp: String::new(),
                            resume_from: None,
                        },
                    )
                };
                let report = compute_dla_on_ids(
                    runtime,
                    tokenizer,
                    prepared_cache,
                    &cand_ops,
                    cand_overrides.as_ref(),
                    if cand_cache_ok { cand_key } else { None },
                    soft_prompt.as_deref(),
                    prompt_ids_for_key,
                    &target_a,
                    &target_b,
                    layers,
                    top_columns,
                    top_heads,
                    top_channels,
                    false,
                    &cand_ckpt_opts,
                    start,
                )?;
                if let Some(fp) = cand_fp.as_deref() {
                    prepared_cache.put_state_dla(fp, base_dla_key, report.clone());
                }
                Ok((report, false, rl))
            })?;

        let _ = (base_cached, candidate_cached);

            let layer_deltas: Vec<DlaLayerDelta> = base_report
                .layers
                .iter()
                .zip(cand_report.layers.iter())
                .map(|(b, c)| DlaLayerDelta {
                    layer: b.layer,
                    mixer: b.mixer,
                    base_operator_dla: b.operator_dla,
                    candidate_operator_dla: c.operator_dla,
                    delta_operator_dla: c.operator_dla - b.operator_dla,
                    base_ffn_dla: b.ffn_dla,
                    candidate_ffn_dla: c.ffn_dla,
                    delta_ffn_dla: c.ffn_dla - b.ffn_dla,
                    base_layer_dla: b.layer_dla,
                    candidate_layer_dla: c.layer_dla,
                    delta_layer_dla: c.layer_dla - b.layer_dla,
                })
                .collect();

            let top_h = top_heads.unwrap_or(0) as usize;
            let mut head_deltas = Vec::new();
            if top_h > 0 {
                let base_map: BTreeMap<(usize, usize), &super::DlaHeadRow> = base_report
                    .top_heads
                    .iter()
                    .map(|r| ((r.layer, r.head), r))
                    .collect();
                for c in &cand_report.top_heads {
                    let (b_val, weight_term, act_term) = match base_map.get(&(c.layer, c.head)) {
                        Some(b) => {
                            let cross = if !b.head_out.is_empty()
                                && b.head_out.len() == c.head_proj.len()
                            {
                                dot_f64(&b.head_out, &c.head_proj)
                            } else {
                                b.contribution as f64
                            };
                            let wt = (cross - (b.contribution as f64)) as f32;
                            let at = ((c.contribution as f64) - cross) as f32;
                            (b.contribution, wt, at)
                        }
                        None => (0.0, 0.0, c.contribution),
                    };
                    head_deltas.push(DlaHeadDelta {
                        layer: c.layer,
                        head: c.head,
                        base: b_val,
                        candidate: c.contribution,
                        delta: c.contribution - b_val,
                        weight_term,
                        act_term,
                    });
                }
                head_deltas.sort_by(|a, b| {
                    b.delta
                        .abs()
                        .total_cmp(&a.delta.abs())
                        .then_with(|| a.layer.cmp(&b.layer))
                        .then_with(|| a.head.cmp(&b.head))
                });
                head_deltas.truncate(top_h);
            }

            let top_k = top_columns.unwrap_or(0) as usize;
            let mut column_deltas = Vec::new();
            if top_k > 0 {
                let base_map: BTreeMap<(usize, usize), (f32, f32, f32)> = base_report
                    .top_columns
                    .iter()
                    .map(|r| {
                        (
                            (r.layer, r.column),
                            (r.contribution, r.activation, r.projection),
                        )
                    })
                    .collect();
                for c in &cand_report.top_columns {
                    let (b_val, b_act, b_proj) = base_map
                        .get(&(c.layer, c.column))
                        .copied()
                        .unwrap_or((0.0, 0.0, 0.0));
                    let weight_term =
                        ((b_act as f64) * ((c.projection as f64) - (b_proj as f64))) as f32;
                    let act_term =
                        (((c.activation as f64) - (b_act as f64)) * (c.projection as f64)) as f32;
                    column_deltas.push(DlaColumnDelta {
                        layer: c.layer,
                        column: c.column,
                        base: b_val,
                        candidate: c.contribution,
                        delta: c.contribution - b_val,
                        weight_term,
                        act_term,
                    });
                }
                column_deltas.sort_by(|a, b| {
                    b.delta
                        .abs()
                        .total_cmp(&a.delta.abs())
                        .then_with(|| a.layer.cmp(&b.layer))
                        .then_with(|| a.column.cmp(&b.column))
                });
                column_deltas.truncate(top_k);
            }

            let top_c = top_channels.unwrap_or(0) as usize;
            let mut channel_deltas = Vec::new();
            if top_c > 0 {
                let base_map: BTreeMap<(usize, usize), (f32, f32, f32)> = base_report
                    .top_channels
                    .iter()
                    .map(|r| {
                        (
                            (r.layer, r.channel),
                            (r.contribution, r.activation, r.projection),
                        )
                    })
                    .collect();
                for c in &cand_report.top_channels {
                    let (b_val, b_act, b_proj) = base_map
                        .get(&(c.layer, c.channel))
                        .copied()
                        .unwrap_or((0.0, 0.0, 0.0));
                    let weight_term =
                        ((b_act as f64) * ((c.projection as f64) - (b_proj as f64))) as f32;
                    let act_term =
                        (((c.activation as f64) - (b_act as f64)) * (c.projection as f64)) as f32;
                    channel_deltas.push(DlaChannelDelta {
                        layer: c.layer,
                        channel: c.channel,
                        base: b_val,
                        candidate: c.contribution,
                        delta: c.contribution - b_val,
                        weight_term,
                        act_term,
                    });
                }
                channel_deltas.sort_by(|a, b| {
                    b.delta
                        .abs()
                        .total_cmp(&a.delta.abs())
                        .then_with(|| a.layer.cmp(&b.layer))
                        .then_with(|| a.channel.cmp(&b.channel))
                });
                channel_deltas.truncate(top_c);
            }

            Ok(DlaDiffReport {
                prompt_ids: cand_report.prompt_ids,
                target_a: cand_report.target_a,
                token_id_a: cand_report.token_id_a,
                target_b: cand_report.target_b,
                token_id_b: cand_report.token_id_b,
                base_logit_diff: base_report.exact_logit_diff,
                candidate_logit_diff: cand_report.exact_logit_diff,
                delta_logit_diff: cand_report.exact_logit_diff - base_report.exact_logit_diff,
                base_embedding_dla: base_report.embedding_dla,
                candidate_embedding_dla: cand_report.embedding_dla,
                delta_embedding_dla: cand_report.embedding_dla - base_report.embedding_dla,
                candidate_has_weight_edits,
                candidate_has_soft_prompt,
                base_cached,
                candidate_cached,
                ref_source: ref_state.ref_source.clone(),
                resume_layer,
                layer_deltas,
                head_deltas,
                column_deltas,
                channel_deltas,
                elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            })
    }
}

impl Session {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_diff_dla(
        &self,
        prompt: &str,
        target_a: &DlaTarget,
        target_b: &DlaTarget,
        layers: Option<&CaptureLayers>,
        top_columns: Option<u32>,
        top_heads: Option<u32>,
        top_channels: Option<u32>,
    ) -> Result<Vec<String>, LqlError> {
        let r = self.diff_dla(
            prompt,
            target_a.clone(),
            target_b.clone(),
            layers,
            top_columns,
            top_heads,
            top_channels,
        )?;
        let mut out = vec![
            format!(
                "DIFF DLA ({} prompt tokens; candidate weights_edited={} soft_prompt={}):",
                r.prompt_ids.len(),
                r.candidate_has_weight_edits,
                r.candidate_has_soft_prompt
            ),
            format!(
                "  Target A: {:?} [id {}]  vs  Target B: {:?} [id {}]",
                r.target_a, r.token_id_a, r.target_b, r.token_id_b
            ),
            format!(
                "  Logit diff: base {:+.4} -> cand {:+.4}  (delta {:+.4})",
                r.base_logit_diff, r.candidate_logit_diff, r.delta_logit_diff
            ),
            String::new(),
            format!(
                "  {:<6} {:<12} {:>10} {:>10} {:>10}",
                "Layer", "Mixer", "ΔOp DLA", "ΔFFN DLA", "ΔLayer"
            ),
            format!("  {}", "-".repeat(52)),
        ];
        for row in &r.layer_deltas {
            out.push(format!(
                "  L{:<5} {:<12} {:>+10.4} {:>+10.4} {:>+10.4}",
                row.layer,
                row.mixer,
                row.delta_operator_dla,
                row.delta_ffn_dla,
                row.delta_layer_dla
            ));
        }
        if !r.head_deltas.is_empty() {
            out.push(String::new());
            out.push(format!(
                "Top {} head deltas (|cand - base|):",
                r.head_deltas.len()
            ));
            for (i, h) in r.head_deltas.iter().enumerate() {
                out.push(format!(
                    "  {:>2}. L{:02}.H{:02}  base {:>+8.4} -> cand {:>+8.4}  (delta {:>+8.4}  w {:>+7.3}  a {:>+7.3})",
                    i + 1,
                    h.layer,
                    h.head,
                    h.base,
                    h.candidate,
                    h.delta,
                    h.weight_term,
                    h.act_term
                ));
            }
        }
        if !r.column_deltas.is_empty() {
            out.push(String::new());
            out.push(format!(
                "Top {} neuron/column deltas (|cand - base|):",
                r.column_deltas.len()
            ));
            for (i, c) in r.column_deltas.iter().enumerate() {
                out.push(format!(
                    "  {:>2}. L{:02}:{:<5} base {:>+8.4} -> cand {:>+8.4}  (delta {:>+8.4}  w {:>+7.3}  a {:>+7.3})",
                    i + 1,
                    c.layer,
                    c.column,
                    c.base,
                    c.candidate,
                    c.delta,
                    c.weight_term,
                    c.act_term
                ));
            }
        }
        if !r.channel_deltas.is_empty() {
            out.push(String::new());
            out.push(format!(
                "Top {} ShortConv channel deltas (|cand - base|):",
                r.channel_deltas.len()
            ));
            for (i, ch) in r.channel_deltas.iter().enumerate() {
                out.push(format!(
                    "  {:>2}. L{:02}:ch{:<4} base {:>+8.4} -> cand {:>+8.4}  (delta {:>+8.4}  w {:>+7.3}  a {:>+7.3})",
                    i + 1,
                    ch.layer,
                    ch.channel,
                    ch.base,
                    ch.candidate,
                    ch.delta,
                    ch.weight_term,
                    ch.act_term
                ));
            }
        }
        out.push(format!("  {:.0}ms", r.elapsed_ms));
        Ok(out)
    }
}
