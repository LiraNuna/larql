//! Per-layer AlphaEdit nullspace projector collection & loading for [`super::solve_head_delta`],
//! covering both attention `o_proj` heads and dense FFN `w2` columns in one shared forward pass.

use std::collections::BTreeMap;
use std::path::Path;

use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest,
};

use super::nullspace_math::{
    protected_output_rms, read_projectors_safetensors, NullspaceProjector,
};
use super::{encode_raw_prompt, v3_continuation, V3Runtime};
use crate::error::LqlError;

/// Optional per-layer AlphaEdit nullspace projectors (`P_⊥^(L)`) and collected trace activations
/// for nullspace-constrained `solve_head_delta` (both `o_proj` heads and FFN `w2` columns).
pub(super) struct SolverNullspaceBundle {
    pub attn_projectors: BTreeMap<usize, NullspaceProjector>,
    pub attn_samples: BTreeMap<usize, Vec<Vec<f32>>>,
    pub ffn_projectors: BTreeMap<usize, NullspaceProjector>,
    pub ffn_samples: BTreeMap<usize, Vec<Vec<f32>>>,
    pub tokens_collected: usize,
}

impl SolverNullspaceBundle {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn protected_rms(
        &self,
        hidden: usize,
        heads_by_layer: &BTreeMap<usize, Vec<usize>>,
        head_dim_by_layer: &BTreeMap<usize, usize>,
        head_deltas: &BTreeMap<(usize, usize), Vec<f64>>,
        ffn_cols_by_layer: &BTreeMap<usize, Vec<usize>>,
        ffn_deltas: &BTreeMap<(usize, usize), Vec<f64>>,
    ) -> Option<f64> {
        if self.attn_samples.is_empty() && self.ffn_samples.is_empty() {
            return None;
        }
        let mut sum_sq = 0.0f64;
        for (&l, samples) in &self.attn_samples {
            let hs = &heads_by_layer[&l];
            let hd = head_dim_by_layer[&l];
            let cols = hs.len() * hd;
            let mut packed_delta = vec![0.0f64; hidden * cols];
            for (hi, &h) in hs.iter().enumerate() {
                let hbuf = &head_deltas[&(l, h)];
                for r in 0..hidden {
                    packed_delta[r * cols + hi * hd..r * cols + (hi + 1) * hd]
                        .copy_from_slice(&hbuf[r * hd..(r + 1) * hd]);
                }
            }
            let rms = protected_output_rms(&packed_delta, hidden, cols, samples);
            sum_sq += rms * rms;
        }
        for (&l, samples) in &self.ffn_samples {
            let cols_vec = &ffn_cols_by_layer[&l];
            let cols = cols_vec.len();
            let mut packed_delta = vec![0.0f64; hidden * cols];
            for (ci, &c) in cols_vec.iter().enumerate() {
                let cbuf = &ffn_deltas[&(l, c)];
                for (r, &v) in cbuf.iter().enumerate() {
                    packed_delta[r * cols + ci] = v;
                }
            }
            let rms = protected_output_rms(&packed_delta, hidden, cols, samples);
            sum_sq += rms * rms;
        }
        Some(sum_sq.sqrt())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_solver_nullspace_projectors(
    runtime: &V3Runtime,
    ops: &PreparedOperands,
    tokenizer: &larql_inference::tokenizers::Tokenizer,
    bos_token: Option<u32>,
    heads_by_layer: &BTreeMap<usize, Vec<usize>>,
    head_dim_by_layer: &BTreeMap<usize, usize>,
    ffn_cols_by_layer: &BTreeMap<usize, Vec<usize>>,
    nullspace_traces: &[String],
    nullspace_rel_lam: f64,
    projector_path: Option<&str>,
) -> Result<Option<SolverNullspaceBundle>, LqlError> {
    if projector_path.is_none() && nullspace_traces.is_empty() {
        return Ok(None);
    }
    if projector_path.is_some() && !nullspace_traces.is_empty() {
        return Err(LqlError::Execution(
            "solve_head_delta: pass either `nullspace_traces` or `projector_path`, not both".into(),
        ));
    }

    if let Some(p) = projector_path {
        let loaded = read_projectors_safetensors(Path::new(p))?;
        let mut attn_projectors = BTreeMap::new();
        for (&l, hs) in heads_by_layer {
            let key = format!("layers.{l}.o_proj.projector");
            let (shape, vals) = loaded.get(&key).ok_or_else(|| {
                LqlError::Execution(format!(
                    "solve_head_delta: projector file `{p}` missing tensor `{key}`"
                ))
            })?;
            if shape.len() != 2 || shape[0] != shape[1] {
                return Err(LqlError::Execution(format!(
                    "solve_head_delta: `{key}` must be square 2D, got shape {shape:?}"
                )));
            }
            let hd = head_dim_by_layer[&l];
            let mut indices = Vec::with_capacity(hs.len() * hd);
            for &h in hs {
                for k in 0..hd {
                    indices.push(h * hd + k);
                }
            }
            let proj = NullspaceProjector::from_dense_submatrix(vals, shape[0], &indices)?;
            attn_projectors.insert(l, proj);
        }
        let mut ffn_projectors = BTreeMap::new();
        for (&l, cols) in ffn_cols_by_layer {
            let key = format!("layers.{l}.w2.projector");
            let (shape, vals) = loaded.get(&key).ok_or_else(|| {
                LqlError::Execution(format!(
                    "solve_head_delta: projector file `{p}` missing tensor `{key}`"
                ))
            })?;
            if shape.len() != 2 || shape[0] != shape[1] {
                return Err(LqlError::Execution(format!(
                    "solve_head_delta: `{key}` must be square 2D, got shape {shape:?}"
                )));
            }
            let proj = NullspaceProjector::from_dense_submatrix(vals, shape[0], cols)?;
            ffn_projectors.insert(l, proj);
        }
        return Ok(Some(SolverNullspaceBundle {
            attn_projectors,
            attn_samples: BTreeMap::new(),
            ffn_projectors,
            ffn_samples: BTreeMap::new(),
            tokens_collected: 0,
        }));
    }

    if !nullspace_rel_lam.is_finite() || nullspace_rel_lam <= 0.0 {
        return Err(LqlError::Execution(format!(
            "solve_head_delta nullspace_rel_lam must be finite and > 0, got {nullspace_rel_lam}"
        )));
    }
    let plan = runtime.plan();
    let mut tap_req = BatchTapRequest::default();
    for &l in heads_by_layer.keys() {
        tap_req.attn_head_out.insert(l);
    }
    for &l in ffn_cols_by_layer.keys() {
        tap_req.ffn_down_input.insert(l);
    }

    let mut attn_samples: BTreeMap<usize, Vec<Vec<f32>>> = BTreeMap::new();
    let mut ffn_samples: BTreeMap<usize, Vec<Vec<f32>>> = BTreeMap::new();
    let mut tokens_collected = 0usize;
    for (ti, text) in nullspace_traces.iter().enumerate() {
        let prompt_ids = encode_raw_prompt(tokenizer, text, bos_token)?;
        if prompt_ids.is_empty() {
            return Err(LqlError::Execution(format!(
                "solve_head_delta: nullspace trace {ti} encoded to zero tokens"
            )));
        }
        tokens_collected += prompt_ids.len();
        let mut kv = v3_continuation(runtime)?.build();
        let mut tap_out = BatchTapOutput::default();
        prefill_prepared_hidden_resumed(
            plan,
            ops,
            &prompt_ids,
            runtime.backend(),
            &mut *kv,
            None,
            &mut |_| Ok(()),
            Some((&tap_req, &mut tap_out)),
        )
        .map_err(|e| LqlError::exec("solve_head_delta nullspace trace forward failed", e))?;

        for (&l, hs) in heads_by_layer {
            let hd = head_dim_by_layer[&l];
            let rows = tap_out.attn_head_out.remove(&l).ok_or_else(|| {
                LqlError::Execution(format!(
                    "solve_head_delta: missing attn_head_out tap at L{l}"
                ))
            })?;
            let entry = attn_samples.entry(l).or_default();
            for row in rows {
                let mut packed = Vec::with_capacity(hs.len() * hd);
                for &h in hs {
                    packed.extend_from_slice(&row[h * hd..(h + 1) * hd]);
                }
                entry.push(packed);
            }
        }
        for (&l, cols) in ffn_cols_by_layer {
            let rows = tap_out.ffn_down_input.remove(&l).ok_or_else(|| {
                LqlError::Execution(format!(
                    "solve_head_delta: missing ffn_down_input tap at L{l}"
                ))
            })?;
            let entry = ffn_samples.entry(l).or_default();
            for row in rows {
                let packed: Vec<f32> = cols.iter().map(|&c| row[c]).collect();
                entry.push(packed);
            }
        }
    }

    let mut attn_projectors = BTreeMap::new();
    for (&l, samples) in &attn_samples {
        let proj = NullspaceProjector::from_activations(samples, nullspace_rel_lam)?;
        attn_projectors.insert(l, proj);
    }
    let mut ffn_projectors = BTreeMap::new();
    for (&l, samples) in &ffn_samples {
        let proj = NullspaceProjector::from_activations(samples, nullspace_rel_lam)?;
        ffn_projectors.insert(l, proj);
    }
    Ok(Some(SolverNullspaceBundle {
        attn_projectors,
        attn_samples,
        ffn_projectors,
        ffn_samples,
        tokens_collected,
    }))
}
