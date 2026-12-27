//! AlphaEdit-style covariance nullspace projector mathematics (`P_⊥ = λ (C + λ I)^(-1)`).
//!
//! Automatically selects between the exact **Woodbury Matrix Identity** (`N < d`, solving an
//! `N × N` Cholesky system without materializing `d × d`!) and **Direct Cholesky** (`N >= d`,
//! solving `d × d` on `C + λ I_d`), guaranteeing identical `f64` arithmetic in both regimes,
//! plus standard Hugging Face `.safetensors` export for `--projector-out` PyTorch LoRA hooks.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;

use crate::error::LqlError;

/// One protected trace with optional scalar covariance weight (default `1.0`).
#[derive(Debug, Clone)]
pub struct NullspaceTraceSpec {
    pub text: String,
    pub weight: f64,
}

impl From<String> for NullspaceTraceSpec {
    fn from(text: String) -> Self {
        Self { text, weight: 1.0 }
    }
}

impl From<&str> for NullspaceTraceSpec {
    fn from(text: &str) -> Self {
        Self {
            text: text.to_string(),
            weight: 1.0,
        }
    }
}

/// Token-level covariance upweighting rule (e.g., `contains_any: [".", "\n", ":"]`, `weight: 40.0`).
#[derive(Debug, Clone)]
pub struct NullspaceTokenWeightRule {
    pub contains_any: Vec<String>,
    pub weight: f64,
}

/// Compute per-token covariance weights `w_t = trace_weight * max_matching_rule_weight` using a
/// decode cache so each unique vocab ID is decoded at most once across all traces.
pub(super) fn compute_trace_token_weights(
    tokenizer: &larql_inference::tokenizers::Tokenizer,
    prompt_ids: &[u32],
    trace_weight: f64,
    rules: &[NullspaceTokenWeightRule],
    tok_weight_cache: &mut HashMap<u32, f64>,
) -> Result<Vec<f64>, LqlError> {
    if !trace_weight.is_finite() || trace_weight <= 0.0 {
        return Err(LqlError::Execution(format!(
            "nullspace trace weight must be finite and > 0, got {trace_weight}"
        )));
    }
    if rules.is_empty() {
        return Ok(vec![trace_weight; prompt_ids.len()]);
    }
    for (ri, r) in rules.iter().enumerate() {
        if !r.weight.is_finite() || r.weight <= 0.0 {
            return Err(LqlError::Execution(format!(
                "nullspace_token_weights[{ri}].weight must be finite and > 0, got {}",
                r.weight
            )));
        }
    }
    let mut out = Vec::with_capacity(prompt_ids.len());
    for &tid in prompt_ids {
        let base_w = *tok_weight_cache.entry(tid).or_insert_with(|| {
            let piece = tokenizer.decode(&[tid], false).unwrap_or_default();
            let mut w = 1.0f64;
            for r in rules {
                if r.contains_any
                    .iter()
                    .any(|pat| !pat.is_empty() && piece.contains(pat.as_str()))
                {
                    w = w.max(r.weight);
                }
            }
            w
        });
        out.push(trace_weight * base_w);
    }
    Ok(out)
}

/// Exact AlphaEdit ridge projector `P_⊥ = λ (C + λ I)^(-1)` with `C = (1/N) X^T X`.
pub(super) enum NullspaceProjector {
    /// Exact Woodbury form for `N < d`: `P_⊥ = I_d - X^T (X X^T + N λ I_N)^(-1) X`.
    Woodbury {
        d: usize,
        n: usize,
        lam: f64,
        trace_c: f64,
        x_rows: Vec<Vec<f64>>,
        chol_l: Vec<Vec<f64>>,
    },
    /// Direct covariance form for `N >= d`: `P_⊥ = λ (C + λ I_d)^(-1)` via `C + λ I = L L^T`.
    Direct {
        d: usize,
        lam: f64,
        trace_c: f64,
        chol_l: Vec<Vec<f64>>,
    },
    /// Precomputed symmetric `[d, d]` projector loaded from `.safetensors` (or a principal
    /// submatrix `P[S, S]` restricted to selected head/column indices `S`).
    Dense { d: usize, mat: Vec<f64> },
    /// Per-column diagonal protected-RMS metric `P_⊥ = diag(sqrt(λ / (rms_c^2 + λ)))` so
    /// `P_⊥^2 = diag(λ / (rms_c^2 + λ))` minimizes `Σ_c (rms_c^2 + λ) ||Δw_c||_2^2` in `O(d)`!
    Diagonal {
        d: usize,
        diag: Vec<f64>,
        lam: f64,
        trace_c: f64,
    },
}

impl NullspaceProjector {
    /// Build `P_⊥ = λ (C + λ I)^(-1)` from `N` token-weighted activation vectors of width `d`,
    /// where `C = (1 / Σ w_t) Σ w_t x_t x_t^T` and `λ = rel_lam * (tr(C) / d)`.
    pub(super) fn from_weighted_activations(
        samples: &[Vec<f32>],
        weights: &[f64],
        rel_lam: f64,
    ) -> Result<Self, LqlError> {
        let n = samples.len();
        if n == 0 {
            return Err(LqlError::Execution(
                "nullspace_project_overlay: zero activation tokens collected".into(),
            ));
        }
        if weights.len() != n {
            return Err(LqlError::Execution(format!(
                "nullspace weights length {} != samples length {n}",
                weights.len()
            )));
        }
        let d = samples[0].len();
        if d == 0 {
            return Err(LqlError::Execution(
                "nullspace_project_overlay: zero activation dimension".into(),
            ));
        }
        let sum_w: f64 = weights.iter().copied().sum();
        if !sum_w.is_finite() || sum_w <= 0.0 {
            return Err(LqlError::Execution(format!(
                "nullspace total token weight must be finite and > 0, got {sum_w}"
            )));
        }
        // Scale rows by `sqrt(w_t)` so `C = (1 / sum_w) X_tilde^T X_tilde` identically in both paths.
        let x_rows: Vec<Vec<f64>> = samples
            .par_iter()
            .zip(weights.par_iter())
            .map(|(r, &w)| {
                let sw = w.max(0.0).sqrt();
                r.iter().map(|&v| (v as f64) * sw).collect()
            })
            .collect();
        let total_sq: f64 = x_rows
            .par_iter()
            .map(|r| r.iter().map(|v| v * v).sum::<f64>())
            .sum();
        let trace_c = total_sq / sum_w;
        let mean_eig = (trace_c / (d as f64)).max(1e-12);
        let lam = (rel_lam * mean_eig).max(1e-12);

        if n < d {
            // Exact Woodbury Gram matrix lower triangle `M = X̃ X̃^T + (sum_w * λ) I_N`.
            let w_lam = sum_w * lam;
            let gram: Vec<Vec<f64>> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let xi = &x_rows[i];
                    let mut row = vec![0.0f64; i + 1];
                    for j in 0..=i {
                        let dot: f64 = xi.iter().zip(&x_rows[j]).map(|(a, b)| a * b).sum();
                        row[j] = if i == j { dot + w_lam } else { dot };
                    }
                    row
                })
                .collect();
            let chol_l = cholesky_spd(&gram)?;
            Ok(Self::Woodbury {
                d,
                n,
                lam,
                trace_c,
                x_rows,
                chol_l,
            })
        } else {
            // Direct covariance lower triangle `C + λ I_d = (1 / sum_w) X̃^T X̃ + λ I_d`.
            let inv_w = 1.0 / sum_w;
            let cov: Vec<Vec<f64>> = (0..d)
                .into_par_iter()
                .map(|i| {
                    let mut row = vec![0.0f64; i + 1];
                    for x in &x_rows {
                        let xi = x[i] * inv_w;
                        if xi == 0.0 {
                            continue;
                        }
                        for (dst, &xj) in row.iter_mut().zip(x.iter()) {
                            *dst += xi * xj;
                        }
                    }
                    row[i] += lam;
                    row
                })
                .collect();
            let chol_l = cholesky_spd(&cov)?;
            Ok(Self::Direct {
                d,
                lam,
                trace_c,
                chol_l,
            })
        }
    }

    /// Build `P_⊥ = λ (C + λ I_d)^(-1)` directly from a precomputed symmetric `[d, d]`
    /// covariance matrix `cov` (`C = (1/W) Σ w_t x_t x_t^T`), with `λ = rel_lam * (tr(C) / d)`.
    pub(super) fn from_covariance_f32(
        cov: &[f32],
        d: usize,
        rel_lam: f64,
    ) -> Result<Self, LqlError> {
        if d == 0 || cov.len() != d * d {
            return Err(LqlError::Execution(format!(
                "nullspace covariance length {} does not match {d}x{d}",
                cov.len()
            )));
        }
        let mut trace_c = 0.0f64;
        for i in 0..d {
            trace_c += (cov[i * d + i] as f64).max(0.0);
        }
        let mean_eig = (trace_c / (d as f64)).max(1e-12);
        let lam = (rel_lam * mean_eig).max(1e-12);
        let mut lower: Vec<Vec<f64>> = Vec::with_capacity(d);
        for i in 0..d {
            let mut row = vec![0.0f64; i + 1];
            for (j, dst) in row.iter_mut().enumerate() {
                let v = 0.5 * (cov[i * d + j] as f64 + cov[j * d + i] as f64);
                *dst = if i == j { v + lam } else { v };
            }
            lower.push(row);
        }
        let chol_l = cholesky_spd(&lower)?;
        Ok(Self::Direct {
            d,
            lam,
            trace_c,
            chol_l,
        })
    }

    /// Build a per-column diagonal protected-RMS projector `P_⊥ = diag(sqrt(λ / (rms_c^2 + λ)))`
    /// directly from per-column mean-squared protected activations `rms_sq[c]`.
    pub(super) fn from_diagonal_rms_sq(rms_sq: &[f64], rel_lam: f64) -> Result<Self, LqlError> {
        let d = rms_sq.len();
        if d == 0 {
            return Err(LqlError::Execution(
                "diagonal nullspace projector requires at least one column".into(),
            ));
        }
        if !rel_lam.is_finite() || rel_lam <= 0.0 {
            return Err(LqlError::Execution(format!(
                "nullspace rel_lam must be finite and > 0, got {rel_lam}"
            )));
        }
        let trace_c: f64 = rms_sq.iter().map(|&v| v.max(0.0)).sum();
        let mean_eig = (trace_c / (d as f64)).max(1e-12);
        let lam = (rel_lam * mean_eig).max(1e-12);
        let diag: Vec<f64> = rms_sq
            .iter()
            .map(|&v| (lam / (v.max(0.0) + lam)).sqrt())
            .collect();
        Ok(Self::Diagonal {
            d,
            diag,
            lam,
            trace_c,
        })
    }

    /// Build a per-column diagonal protected-RMS projector from weighted activation rows in `O(N·d)`.
    pub(super) fn from_weighted_diagonal_rms(
        samples: &[Vec<f32>],
        weights: &[f64],
        rel_lam: f64,
    ) -> Result<Self, LqlError> {
        let n = samples.len();
        if n == 0 || n != weights.len() {
            return Err(LqlError::Execution(
                "diagonal nullspace projector requires non-empty samples matching weights".into(),
            ));
        }
        let d = samples[0].len();
        let w_sum: f64 = weights.iter().copied().sum();
        if !w_sum.is_finite() || w_sum <= 0.0 {
            return Err(LqlError::Execution(
                "diagonal nullspace weights must sum to a finite positive value".into(),
            ));
        }
        let mut rms_sq = vec![0.0f64; d];
        for (row, &w) in samples.iter().zip(weights) {
            if row.len() != d {
                return Err(LqlError::Execution(format!(
                    "nullspace sample width {} != expected {d}",
                    row.len()
                )));
            }
            for (acc, &x) in rms_sq.iter_mut().zip(row) {
                let xf = x as f64;
                *acc += w * xf * xf;
            }
        }
        for acc in &mut rms_sq {
            *acc /= w_sum;
        }
        Self::from_diagonal_rms_sq(&rms_sq, rel_lam)
    }

    /// Build a symmetric projector from the principal submatrix `full[indices, indices]` of a
    /// precomputed `[full_dim, full_dim]` row-major `f32` projector loaded from `.safetensors`.
    pub(super) fn from_dense_submatrix(
        full: &[f32],
        full_dim: usize,
        indices: &[usize],
    ) -> Result<Self, LqlError> {
        if full.len() != full_dim * full_dim {
            return Err(LqlError::Execution(format!(
                "projector tensor length {} does not match {}x{}",
                full.len(),
                full_dim,
                full_dim
            )));
        }
        let d = indices.len();
        if d == 0 {
            return Err(LqlError::Execution(
                "projector submatrix requires at least one index".into(),
            ));
        }
        for &idx in indices {
            if idx >= full_dim {
                return Err(LqlError::Execution(format!(
                    "projector index {idx} out of range for dimension {full_dim}"
                )));
            }
        }
        let mut mat = vec![0.0f64; d * d];
        for (ri, &src_r) in indices.iter().enumerate() {
            let src_row = &full[src_r * full_dim..(src_r + 1) * full_dim];
            for (ci, &src_c) in indices.iter().enumerate() {
                // Symmetrize `(P[r,c] + P[c,r]) / 2` to guard against float rounding in saved f32.
                let a = src_row[src_c] as f64;
                let b = full[src_c * full_dim + src_r] as f64;
                mat[ri * d + ci] = 0.5 * (a + b);
            }
        }
        Ok(Self::Dense { d, mat })
    }

    pub(super) fn dim(&self) -> usize {
        match self {
            Self::Woodbury { d, .. }
            | Self::Direct { d, .. }
            | Self::Dense { d, .. }
            | Self::Diagonal { d, .. } => *d,
        }
    }

    pub(super) fn lam(&self) -> f64 {
        match self {
            Self::Woodbury { lam, .. } | Self::Direct { lam, .. } | Self::Diagonal { lam, .. } => {
                *lam
            }
            Self::Dense { .. } => 0.0,
        }
    }

    pub(super) fn trace_c(&self) -> f64 {
        match self {
            Self::Woodbury { trace_c, .. }
            | Self::Direct { trace_c, .. }
            | Self::Diagonal { trace_c, .. } => *trace_c,
            Self::Dense { .. } => 0.0,
        }
    }

    pub(super) fn solver_kind(&self) -> &'static str {
        match self {
            Self::Woodbury { .. } => "woodbury",
            Self::Direct { .. } => "direct_cholesky",
            Self::Dense { .. } => "loaded_safetensors",
            Self::Diagonal { .. } => "diagonal_rms",
        }
    }

    /// Apply `w_proj = P_⊥ w` to a single vector `w ∈ R^d`.
    pub(super) fn apply_vec(&self, w: &[f64]) -> Vec<f64> {
        match self {
            Self::Woodbury {
                d,
                n,
                x_rows,
                chol_l,
                ..
            } => {
                let mut v = vec![0.0f64; *n];
                for (i, x) in x_rows.iter().enumerate() {
                    v[i] = x.iter().zip(w).map(|(a, b)| a * b).sum();
                }
                let z = cholesky_solve(chol_l, &v);
                let mut out = w.to_vec();
                for (zi, x) in z.iter().zip(x_rows) {
                    if *zi == 0.0 {
                        continue;
                    }
                    for k in 0..*d {
                        out[k] -= zi * x[k];
                    }
                }
                out
            }
            Self::Direct { lam, chol_l, .. } => {
                let mut sol = cholesky_solve(chol_l, w);
                for v in &mut sol {
                    *v *= *lam;
                }
                sol
            }
            Self::Dense { d, mat } => {
                let mut out = vec![0.0f64; *d];
                for (r, dst) in out.iter_mut().enumerate() {
                    let row = &mat[r * *d..(r + 1) * *d];
                    *dst = row.iter().zip(w).map(|(a, b)| a * b).sum();
                }
                out
            }
            Self::Diagonal { diag, .. } => diag.iter().zip(w).map(|(p, x)| p * x).collect(),
        }
    }

    /// Project every row of `delta` (`[rows, cols]` with `cols == d`) on the right:
    /// `ΔW_proj = ΔW · P_⊥`, zeroing any row where `row_mask` is `Some(m)` and `!m[r]`.
    pub(super) fn project_matrix_right(
        &self,
        delta: &[f64],
        rows: usize,
        cols: usize,
        row_mask: Option<&[bool]>,
    ) -> Vec<f64> {
        let proj_rows: Vec<Vec<f64>> = (0..rows)
            .into_par_iter()
            .map(|r| {
                if row_mask.is_some_and(|m| !m[r]) {
                    return vec![0.0f64; cols];
                }
                let row = &delta[r * cols..(r + 1) * cols];
                if row.iter().all(|&v| v == 0.0) {
                    return vec![0.0f64; cols];
                }
                self.apply_vec(row)
            })
            .collect();
        let mut flat = Vec::with_capacity(rows * cols);
        for pr in proj_rows {
            flat.extend_from_slice(&pr);
        }
        flat
    }

    /// Materialize the exact symmetric `[d, d]` projector `P_⊥` in `f32` row-major layout
    /// for `.safetensors` export (`--projector-out`).
    pub(super) fn materialize_f32(&self) -> Vec<f32> {
        let d = self.dim();
        let rows: Vec<Vec<f32>> = (0..d)
            .into_par_iter()
            .map(|i| {
                let mut e = vec![0.0f64; d];
                e[i] = 1.0;
                let col = self.apply_vec(&e);
                col.into_iter().map(|v| v as f32).collect()
            })
            .collect();
        let mut flat = Vec::with_capacity(d * d);
        for r in rows {
            flat.extend_from_slice(&r);
        }
        flat
    }
}

/// RMS output perturbation `sqrt((1/Σw) sum_t w_t ||ΔW x_t||^2)` on weighted protected samples.
pub(super) fn protected_output_rms_weighted(
    delta: &[f64],
    rows: usize,
    cols: usize,
    samples: &[Vec<f32>],
    weights: &[f64],
) -> f64 {
    let sum_w: f64 = weights.iter().copied().sum();
    if samples.is_empty() || sum_w <= 0.0 {
        return 0.0;
    }
    let total_sq: f64 = samples
        .par_iter()
        .zip(weights.par_iter())
        .map(|(x, &w)| {
            let mut sq = 0.0f64;
            for r in 0..rows {
                let row = &delta[r * cols..(r + 1) * cols];
                let mut dot = 0.0f64;
                for (&wv, &xi) in row.iter().zip(x) {
                    dot += wv * (xi as f64);
                }
                sq += dot * dot;
            }
            w * sq
        })
        .sum();
    (total_sq / sum_w).sqrt()
}

/// Lower-triangular Cholesky factorization `A = L L^T` for symmetric positive-definite `A`.
fn cholesky_spd(a: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, LqlError> {
    let n = a.len();
    let mut l = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let dot: f64 = l[i][..j].iter().zip(&l[j][..j]).map(|(x, y)| x * y).sum();
            let sum = a[i][j] - dot;
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return Err(LqlError::Execution(format!(
                        "nullspace_project_overlay: Cholesky failed at pivot {i} (val={sum}); increase `rel_lam`"
                    )));
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    Ok(l)
}

/// Solve `L L^T x = b` given lower-triangular Cholesky factor `L`.
fn cholesky_solve(l: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    x
}

/// Write a set of `F32` projector tensors to a standard Hugging Face `.safetensors` file,
/// directly loadable via `safetensors.torch.load_file(path)` in PyTorch.
pub(super) fn write_projectors_safetensors(
    out_path: &Path,
    tensors: &[(String, Vec<usize>, Vec<f32>)],
    metadata: BTreeMap<String, String>,
) -> Result<u64, LqlError> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                LqlError::exec(format!("create projector dir {}", parent.display()), e)
            })?;
        }
    }
    let mut header_map = serde_json::Map::new();
    let mut meta_obj = serde_json::Map::new();
    meta_obj.insert("format".into(), serde_json::Value::String("pt".into()));
    for (k, v) in metadata {
        meta_obj.insert(k, serde_json::Value::String(v));
    }
    header_map.insert("__metadata__".into(), serde_json::Value::Object(meta_obj));

    let mut offset = 0u64;
    for (name, shape, vals) in tensors {
        let len = (vals.len() * 4) as u64;
        header_map.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [offset, offset + len],
            }),
        );
        offset += len;
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))
        .map_err(|e| LqlError::exec("serialize projector safetensors header", e))?;
    let header_len = header_bytes.len() as u64;

    let file = File::create(out_path)
        .map_err(|e| LqlError::exec(format!("create projector {}", out_path.display()), e))?;
    let mut w = BufWriter::with_capacity(4 << 20, file);
    w.write_all(&header_len.to_le_bytes())
        .map_err(|e| LqlError::exec("write projector header len", e))?;
    w.write_all(&header_bytes)
        .map_err(|e| LqlError::exec("write projector header", e))?;
    for (_, _, vals) in tensors {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&raw)
            .map_err(|e| LqlError::exec("write projector payload", e))?;
    }
    w.flush()
        .map_err(|e| LqlError::exec("flush projector file", e))?;
    Ok(8 + header_len + offset)
}

pub(super) type LoadedProjectors = BTreeMap<String, (Vec<usize>, Vec<f32>)>;
pub(super) type LoadedProjectorFile = (BTreeMap<String, String>, LoadedProjectors);

/// Read `F32` projector tensors and `__metadata__` from a `.safetensors` file exported by
/// `nullspace_project_overlay` or `solve_head_delta` (`save_projector_path`).
pub(super) fn read_projectors_safetensors(in_path: &Path) -> Result<LoadedProjectorFile, LqlError> {
    let raw = std::fs::read(in_path)
        .map_err(|e| LqlError::exec(format!("read projector {}", in_path.display()), e))?;
    if raw.len() < 8 {
        return Err(LqlError::Execution(format!(
            "projector safetensors `{}` truncated (< 8 bytes)",
            in_path.display()
        )));
    }
    let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
    let payload_start = 8usize.checked_add(header_len).ok_or_else(|| {
        LqlError::Execution(format!(
            "projector safetensors `{}` header length overflow",
            in_path.display()
        ))
    })?;
    if payload_start > raw.len() {
        return Err(LqlError::Execution(format!(
            "projector safetensors `{}` header exceeds file length",
            in_path.display()
        )));
    }
    let header: serde_json::Value = serde_json::from_slice(&raw[8..payload_start])
        .map_err(|e| LqlError::exec("parse projector safetensors header", e))?;
    let obj = header.as_object().ok_or_else(|| {
        LqlError::Execution("projector safetensors header must be a JSON object".into())
    })?;
    let payload = &raw[payload_start..];
    let mut metadata = BTreeMap::new();
    let mut out = BTreeMap::new();
    for (name, meta) in obj {
        if name == "__metadata__" {
            if let Some(mobj) = meta.as_object() {
                for (mk, mv) in mobj {
                    if let Some(ms) = mv.as_str() {
                        metadata.insert(mk.clone(), ms.to_string());
                    }
                }
            }
            continue;
        }
        let dtype = meta.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
        if dtype != "F32" {
            return Err(LqlError::Execution(format!(
                "projector tensor `{name}` has unsupported dtype `{dtype}` (expected F32)"
            )));
        }
        let shape: Vec<usize> = meta
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| LqlError::Execution(format!("projector `{name}` missing shape")))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .map(|u| u as usize)
                    .ok_or_else(|| LqlError::Execution(format!("projector `{name}` bad shape")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let offsets = meta
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .filter(|a| a.len() == 2)
            .ok_or_else(|| {
                LqlError::Execution(format!("projector `{name}` missing data_offsets"))
            })?;
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| LqlError::Execution(format!("projector `{name}` bad start offset")))?
            as usize;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| LqlError::Execution(format!("projector `{name}` bad end offset")))?
            as usize;
        if end > payload.len() || start > end || !(end - start).is_multiple_of(4) {
            return Err(LqlError::Execution(format!(
                "projector `{name}` data_offsets [{start}, {end}] out of bounds"
            )));
        }
        let slice = &payload[start..end];
        let vals: Vec<f32> = slice
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        out.insert(name.clone(), (shape, vals));
    }
    Ok((metadata, out))
}
