//! Per-layer AlphaEdit nullspace projector collection, persistence, & loading for
//! [`super::solve_head_delta`], supporting coupled `(H·d_h)×(H·d_h)` AND fast block-diagonal
//! per-head `d_h×d_h` projectors alongside dense FFN `w2` columns in one shared forward pass.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::exec::{
    prefill_prepared_hidden_resumed, BatchTapOutput, BatchTapRequest,
};
use rayon::prelude::*;

use super::nullspace_math::{
    compute_trace_token_weights, protected_output_rms_weighted, read_projectors_safetensors,
    write_projectors_safetensors, NullspaceProjector, NullspaceTokenWeightRule, NullspaceTraceSpec,
};
use super::{encode_raw_prompt, v3_continuation, V3Runtime};
use crate::error::LqlError;

/// Per-layer attention `o_proj` nullspace projector: either one coupled `(H·d_h) × (H·d_h)`
/// matrix or `H` independent block-diagonal `d_h × d_h` per-head projectors (`~256×` faster build).
pub(super) enum AttnLayerProjector {
    Coupled(NullspaceProjector),
    BlockDiagonal {
        head_dim: usize,
        heads: Vec<NullspaceProjector>,
    },
}

impl AttnLayerProjector {
    pub(super) fn apply_vec(&self, packed: &[f64]) -> Vec<f64> {
        match self {
            Self::Coupled(p) => p.apply_vec(packed),
            Self::BlockDiagonal { head_dim, heads } => {
                let hd = *head_dim;
                let mut out = Vec::with_capacity(packed.len());
                for (hi, p) in heads.iter().enumerate() {
                    out.extend_from_slice(&p.apply_vec(&packed[hi * hd..(hi + 1) * hd]));
                }
                out
            }
        }
    }
}

/// Optional per-layer AlphaEdit nullspace projectors (`P_⊥^(L)`) and collected trace activations
/// for nullspace-constrained `solve_head_delta` (both `o_proj` heads and FFN `w2` columns).
pub(super) struct SolverNullspaceBundle {
    pub attn_projectors: BTreeMap<usize, AttnLayerProjector>,
    pub attn_samples: BTreeMap<usize, Vec<Vec<f32>>>,
    pub ffn_projectors: BTreeMap<usize, NullspaceProjector>,
    pub ffn_samples: BTreeMap<usize, Vec<Vec<f32>>>,
    pub sample_weights: Vec<f64>,
    pub tokens_collected: usize,
    pub saved_projector_path: Option<String>,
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
            let rms = protected_output_rms_weighted(
                &packed_delta,
                hidden,
                cols,
                samples,
                &self.sample_weights,
            );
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
            let rms = protected_output_rms_weighted(
                &packed_delta,
                hidden,
                cols,
                samples,
                &self.sample_weights,
            );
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
    nullspace_traces: &[NullspaceTraceSpec],
    token_weight_rules: &[NullspaceTokenWeightRule],
    nullspace_rel_lam: f64,
    block_diagonal: bool,
    ffn_diagonal_nullspace: bool,
    projector_path: Option<&str>,
    save_projector_path: Option<&str>,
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
        return load_projectors_from_file(
            p,
            heads_by_layer,
            head_dim_by_layer,
            ffn_cols_by_layer,
            block_diagonal,
            nullspace_rel_lam,
        )
        .map(Some);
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
    let mut sample_weights: Vec<f64> = Vec::new();
    let mut tok_w_cache: HashMap<u32, f64> = HashMap::new();
    let mut tokens_collected = 0usize;
    for (ti, spec) in nullspace_traces.iter().enumerate() {
        let prompt_ids = encode_raw_prompt(tokenizer, &spec.text, bos_token)?;
        if prompt_ids.is_empty() {
            return Err(LqlError::Execution(format!(
                "solve_head_delta: nullspace trace {ti} encoded to zero tokens"
            )));
        }
        let tw = compute_trace_token_weights(
            tokenizer,
            &prompt_ids,
            spec.weight,
            token_weight_rules,
            &mut tok_w_cache,
        )?;
        sample_weights.extend(tw);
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
        if block_diagonal {
            let hs = &heads_by_layer[&l];
            let hd = head_dim_by_layer[&l];
            let per_head: Result<Vec<NullspaceProjector>, LqlError> = (0..hs.len())
                .into_par_iter()
                .map(|hi| {
                    let h_samples: Vec<Vec<f32>> = samples
                        .iter()
                        .map(|r| r[hi * hd..(hi + 1) * hd].to_vec())
                        .collect();
                    NullspaceProjector::from_weighted_activations(
                        &h_samples,
                        &sample_weights,
                        nullspace_rel_lam,
                    )
                })
                .collect();
            attn_projectors.insert(
                l,
                AttnLayerProjector::BlockDiagonal {
                    head_dim: hd,
                    heads: per_head?,
                },
            );
        } else {
            let proj = NullspaceProjector::from_weighted_activations(
                samples,
                &sample_weights,
                nullspace_rel_lam,
            )?;
            attn_projectors.insert(l, AttnLayerProjector::Coupled(proj));
        }
    }
    let mut ffn_projectors = BTreeMap::new();
    for (&l, samples) in &ffn_samples {
        let proj = if ffn_diagonal_nullspace {
            NullspaceProjector::from_weighted_diagonal_rms(
                samples,
                &sample_weights,
                nullspace_rel_lam,
            )?
        } else {
            NullspaceProjector::from_weighted_activations(
                samples,
                &sample_weights,
                nullspace_rel_lam,
            )?
        };
        ffn_projectors.insert(l, proj);
    }

    let saved_projector_path = if let Some(out_path) = save_projector_path {
        save_bundle_projectors(
            Path::new(out_path),
            heads_by_layer,
            head_dim_by_layer,
            &attn_projectors,
            ffn_cols_by_layer,
            &ffn_projectors,
            nullspace_rel_lam,
            tokens_collected,
            block_diagonal,
        )?;
        Some(out_path.to_string())
    } else {
        None
    };

    Ok(Some(SolverNullspaceBundle {
        attn_projectors,
        attn_samples,
        ffn_projectors,
        ffn_samples,
        sample_weights,
        tokens_collected,
        saved_projector_path,
    }))
}

#[allow(clippy::too_many_arguments)]
fn save_bundle_projectors(
    out_path: &Path,
    heads_by_layer: &BTreeMap<usize, Vec<usize>>,
    head_dim_by_layer: &BTreeMap<usize, usize>,
    attn_projectors: &BTreeMap<usize, AttnLayerProjector>,
    ffn_cols_by_layer: &BTreeMap<usize, Vec<usize>>,
    ffn_projectors: &BTreeMap<usize, NullspaceProjector>,
    rel_lam: f64,
    tokens_collected: usize,
    block_diagonal: bool,
) -> Result<(), LqlError> {
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut meta = BTreeMap::new();
    meta.insert("schema".into(), "larql-nullspace-projector/v1".into());
    meta.insert("rel_lam".into(), format!("{rel_lam}"));
    meta.insert("tokens_collected".into(), tokens_collected.to_string());
    meta.insert("block_diagonal".into(), block_diagonal.to_string());

    for (&l, proj) in attn_projectors {
        let hs = &heads_by_layer[&l];
        let hd = head_dim_by_layer[&l];
        meta.insert(
            format!("attn_heads.{l}"),
            hs.iter()
                .map(|h| h.to_string())
                .collect::<Vec<_>>()
                .join(","),
        );
        match proj {
            AttnLayerProjector::BlockDiagonal { heads, .. } => {
                for (&h, hp) in hs.iter().zip(heads) {
                    tensors.push((
                        format!("layers.{l}.head.{h}.o_proj.projector"),
                        vec![hd, hd],
                        hp.materialize_f32(),
                    ));
                }
            }
            AttnLayerProjector::Coupled(p) => {
                let d = p.dim();
                tensors.push((
                    format!("layers.{l}.o_proj.selected.projector"),
                    vec![d, d],
                    p.materialize_f32(),
                ));
            }
        }
    }
    for (&l, p) in ffn_projectors {
        let cols = &ffn_cols_by_layer[&l];
        meta.insert(
            format!("ffn_cols.{l}"),
            cols.iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(","),
        );
        let d = p.dim();
        tensors.push((
            format!("layers.{l}.w2.cols.projector"),
            vec![d, d],
            p.materialize_f32(),
        ));
    }
    write_projectors_safetensors(out_path, &tensors, meta)?;
    Ok(())
}

fn load_projectors_from_file(
    p: &str,
    heads_by_layer: &BTreeMap<usize, Vec<usize>>,
    head_dim_by_layer: &BTreeMap<usize, usize>,
    ffn_cols_by_layer: &BTreeMap<usize, Vec<usize>>,
    block_diagonal: bool,
    nullspace_rel_lam: f64,
) -> Result<SolverNullspaceBundle, LqlError> {
    let (meta, loaded) = read_projectors_safetensors(Path::new(p))?;
    if meta.get("schema").map(String::as_str) == Some("larql-protected-snr-stats/v1") {
        return load_projectors_from_snr_stats(
            p,
            &meta,
            &loaded,
            heads_by_layer,
            head_dim_by_layer,
            ffn_cols_by_layer,
            nullspace_rel_lam,
        );
    }
    let mut attn_projectors = BTreeMap::new();
    for (&l, hs) in heads_by_layer {
        let hd = head_dim_by_layer[&l];
        let all_per_head_present = hs
            .iter()
            .all(|&h| loaded.contains_key(&format!("layers.{l}.head.{h}.o_proj.projector")));
        if all_per_head_present {
            let mut per_head = Vec::with_capacity(hs.len());
            for &h in hs {
                let key = format!("layers.{l}.head.{h}.o_proj.projector");
                let (shape, vals) = &loaded[&key];
                if shape.as_slice() != [hd, hd] {
                    return Err(LqlError::Execution(format!(
                        "solve_head_delta: `{key}` expected [{hd}, {hd}], got {shape:?}"
                    )));
                }
                let idxs: Vec<usize> = (0..hd).collect();
                per_head.push(NullspaceProjector::from_dense_submatrix(vals, hd, &idxs)?);
            }
            attn_projectors.insert(
                l,
                AttnLayerProjector::BlockDiagonal {
                    head_dim: hd,
                    heads: per_head,
                },
            );
            continue;
        }
        let sel_key = format!("layers.{l}.o_proj.selected.projector");
        if let Some((shape, vals)) = loaded.get(&sel_key) {
            let saved_heads = parse_csv_usize(meta.get(&format!("attn_heads.{l}")))?;
            let indices = map_head_subset_indices(&saved_heads, hs, hd, p, &sel_key)?;
            if block_diagonal {
                let mut per_head = Vec::with_capacity(hs.len());
                for hi in 0..hs.len() {
                    let slice = &indices[hi * hd..(hi + 1) * hd];
                    per_head.push(NullspaceProjector::from_dense_submatrix(
                        vals, shape[0], slice,
                    )?);
                }
                attn_projectors.insert(
                    l,
                    AttnLayerProjector::BlockDiagonal {
                        head_dim: hd,
                        heads: per_head,
                    },
                );
            } else {
                let proj = NullspaceProjector::from_dense_submatrix(vals, shape[0], &indices)?;
                attn_projectors.insert(l, AttnLayerProjector::Coupled(proj));
            }
            continue;
        }
        let full_key = format!("layers.{l}.o_proj.projector");
        let (shape, vals) = loaded.get(&full_key).ok_or_else(|| {
            LqlError::Execution(format!(
                "solve_head_delta: projector file `{p}` missing `{full_key}` (or per-head projectors for L{l})"
            ))
        })?;
        if shape.len() != 2 || shape[0] != shape[1] {
            return Err(LqlError::Execution(format!(
                "solve_head_delta: `{full_key}` must be square 2D, got shape {shape:?}"
            )));
        }
        if block_diagonal {
            let mut per_head = Vec::with_capacity(hs.len());
            for &h in hs {
                let idxs: Vec<usize> = (h * hd..(h + 1) * hd).collect();
                per_head.push(NullspaceProjector::from_dense_submatrix(
                    vals, shape[0], &idxs,
                )?);
            }
            attn_projectors.insert(
                l,
                AttnLayerProjector::BlockDiagonal {
                    head_dim: hd,
                    heads: per_head,
                },
            );
        } else {
            let mut indices = Vec::with_capacity(hs.len() * hd);
            for &h in hs {
                indices.extend(h * hd..(h + 1) * hd);
            }
            let proj = NullspaceProjector::from_dense_submatrix(vals, shape[0], &indices)?;
            attn_projectors.insert(l, AttnLayerProjector::Coupled(proj));
        }
    }

    let mut ffn_projectors = BTreeMap::new();
    for (&l, cols) in ffn_cols_by_layer {
        let cols_key = format!("layers.{l}.w2.cols.projector");
        if let Some((shape, vals)) = loaded.get(&cols_key) {
            let saved_cols = parse_csv_usize(meta.get(&format!("ffn_cols.{l}")))?;
            let mut indices = Vec::with_capacity(cols.len());
            for &c in cols {
                let pos = saved_cols.iter().position(|&sc| sc == c).ok_or_else(|| {
                    LqlError::Execution(format!(
                        "solve_head_delta: saved `{cols_key}` in `{p}` does not include FFN column {c}"
                    ))
                })?;
                indices.push(pos);
            }
            ffn_projectors.insert(
                l,
                NullspaceProjector::from_dense_submatrix(vals, shape[0], &indices)?,
            );
            continue;
        }
        let full_key = format!("layers.{l}.w2.projector");
        let (shape, vals) = loaded.get(&full_key).ok_or_else(|| {
            LqlError::Execution(format!(
                "solve_head_delta: projector file `{p}` missing `{full_key}`"
            ))
        })?;
        if shape.len() != 2 || shape[0] != shape[1] {
            return Err(LqlError::Execution(format!(
                "solve_head_delta: `{full_key}` must be square 2D, got shape {shape:?}"
            )));
        }
        ffn_projectors.insert(
            l,
            NullspaceProjector::from_dense_submatrix(vals, shape[0], cols)?,
        );
    }

    let tokens_collected = meta
        .get("tokens_collected")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    Ok(SolverNullspaceBundle {
        attn_projectors,
        attn_samples: BTreeMap::new(),
        ffn_projectors,
        ffn_samples: BTreeMap::new(),
        sample_weights: Vec::new(),
        tokens_collected,
        saved_projector_path: None,
    })
}

fn parse_csv_usize(val: Option<&String>) -> Result<Vec<usize>, LqlError> {
    let s = val.ok_or_else(|| {
        LqlError::Execution("saved projector missing index metadata".into())
    })?;
    if s.trim().is_empty() {
        return Ok(Vec::new());
    }
    s.split(',')
        .map(|tok| {
            tok.trim()
                .parse::<usize>()
                .map_err(|e| LqlError::Execution(format!("bad projector index `{tok}`: {e}")))
        })
        .collect()
}

fn map_head_subset_indices(
    saved_heads: &[usize],
    req_heads: &[usize],
    hd: usize,
    path: &str,
    key: &str,
) -> Result<Vec<usize>, LqlError> {
    let mut indices = Vec::with_capacity(req_heads.len() * hd);
    for &h in req_heads {
        let pos = saved_heads.iter().position(|&sh| sh == h).ok_or_else(|| {
            LqlError::Execution(format!(
                "solve_head_delta: saved `{key}` in `{path}` does not include head {h}"
            ))
        })?;
        indices.extend(pos * hd..(pos + 1) * hd);
    }
    Ok(indices)
}

#[allow(clippy::too_many_arguments)]
fn load_projectors_from_snr_stats(
    p: &str,
    meta: &BTreeMap<String, String>,
    loaded: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    heads_by_layer: &BTreeMap<usize, Vec<usize>>,
    head_dim_by_layer: &BTreeMap<usize, usize>,
    ffn_cols_by_layer: &BTreeMap<usize, Vec<usize>>,
    nullspace_rel_lam: f64,
) -> Result<SolverNullspaceBundle, LqlError> {
    let mut attn_projectors = BTreeMap::new();
    for (&l, hs) in heads_by_layer {
        let hd = head_dim_by_layer[&l];
        let mut per_head = Vec::with_capacity(hs.len());
        for &h in hs {
            let key = format!("layers.{l}.head.{h}.cov");
            let (shape, cov) = loaded.get(&key).ok_or_else(|| {
                LqlError::Execution(format!(
                    "solve_head_delta: protected stats `{p}` missing `{key}`"
                ))
            })?;
            if shape.as_slice() != [hd, hd] {
                return Err(LqlError::Execution(format!(
                    "solve_head_delta: `{key}` expected [{hd}, {hd}], got {shape:?}"
                )));
            }
            per_head.push(NullspaceProjector::from_covariance_f32(
                cov,
                hd,
                nullspace_rel_lam,
            )?);
        }
        attn_projectors.insert(
            l,
            AttnLayerProjector::BlockDiagonal {
                head_dim: hd,
                heads: per_head,
            },
        );
    }
    let mut ffn_projectors = BTreeMap::new();
    for (&l, cols) in ffn_cols_by_layer {
        let key = format!("layers.{l}.ffn.rms");
        let (shape, rms) = loaded.get(&key).ok_or_else(|| {
            LqlError::Execution(format!(
                "solve_head_delta: protected stats `{p}` missing `{key}`"
            ))
        })?;
        if shape.len() != 1 || rms.len() != shape[0] {
            return Err(LqlError::Execution(format!(
                "solve_head_delta: `{key}` expected 1D tensor, got {shape:?}"
            )));
        }
        let mut rms_sq = Vec::with_capacity(cols.len());
        for &c in cols {
            let r = *rms.get(c).ok_or_else(|| {
                LqlError::Execution(format!(
                    "solve_head_delta: FFN column {c} out of range for `{key}` len {}",
                    rms.len()
                ))
            })?;
            let rf = r as f64;
            rms_sq.push(rf * rf);
        }
        ffn_projectors.insert(
            l,
            NullspaceProjector::from_diagonal_rms_sq(&rms_sq, nullspace_rel_lam)?,
        );
    }
    let tokens_collected = meta
        .get("tokens_collected")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    Ok(SolverNullspaceBundle {
        attn_projectors,
        attn_samples: BTreeMap::new(),
        ffn_projectors,
        ffn_samples: BTreeMap::new(),
        sample_weights: Vec::new(),
        tokens_collected,
        saved_projector_path: None,
    })
}
