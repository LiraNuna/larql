//! Projected Gauss-Seidel + exact active-set dual QP solver for [`super::solve_head_delta`].

use std::collections::BTreeMap;

use super::solve_head_math::CompiledProbe;
use crate::error::LqlError;

/// Constraint type for one row of the closed-form dual QP in [`solve_dual_qp`].
#[derive(Debug, Clone, Copy)]
pub(super) enum ConstraintKind {
    /// One-sided lower bound `Δy_k >= lo` (`α_k >= 0`).
    LowerBound(f64),
    /// One-sided upper bound `Δy_k <= hi` (`α_k <= 0`).
    UpperBound(f64),
    /// Two-sided box `lo <= Δy_k <= hi` (`α_k > 0` at lower, `< 0` at upper, `0` strictly inside).
    Box(f64, f64),
    /// Hard equality `Δy_k == eq` (`α_k` unconstrained).
    Equality(f64),
}

/// Exact non-negative constraint violation `>= 0.0` for stopping and reporting.
pub(super) fn constraint_violation(cp: &CompiledProbe, before: f32, cur: f32) -> f32 {
    if !cp.is_target {
        (before - cur).abs()
    } else {
        match (cp.target_margin, cp.max_margin) {
            (Some(lo), Some(hi)) => (lo - cur).max(0.0).max((cur - hi).max(0.0)),
            (Some(lo), None) => (lo - cur).max(0.0),
            (None, Some(hi)) => (cur - hi).max(0.0),
            (None, None) => (before + cp.target_delta.unwrap_or(0.0) - cur).abs(),
        }
    }
}

/// Solve the strictly convex dual QP over SPD Gram matrix `G`:
/// - `LowerBound(lo)`: `(G α)_k >= lo`, `α_k >= 0`, `α_k ((G α)_k - lo) == 0`
/// - `UpperBound(hi)`: `(G α)_k <= hi`, `α_k <= 0`, `α_k ((G α)_k - hi) == 0`
/// - `Box(lo, hi)`:    `lo <= (G α)_k <= hi`
/// - `Equality(eq)`:   `(G α)_k == eq`, `α_k` free
///
/// Uses incremental Projected Gauss-Seidel followed by exact active-set linear polish so
/// overshooting inequalities cost zero norm budget while active constraints hit machine precision.
pub(super) fn solve_dual_qp(
    gram: &[Vec<f64>],
    constraints: &[ConstraintKind],
) -> Result<Vec<f64>, LqlError> {
    let m = constraints.len();
    if m == 0 {
        return Ok(Vec::new());
    }
    if constraints
        .iter()
        .all(|c| matches!(c, ConstraintKind::Equality(_)))
    {
        let rhs: Vec<f64> = constraints
            .iter()
            .map(|c| match *c {
                ConstraintKind::Equality(v) => v,
                _ => unreachable!(),
            })
            .collect();
        return solve_linear_system(gram.to_vec(), rhs);
    }

    for (k, row) in gram.iter().enumerate() {
        if !row[k].is_finite() || row[k] <= 1e-18 {
            return Err(LqlError::Execution(format!(
                "solve_head_delta: non-positive Gram diagonal G[{k}][{k}]={} (increase `ridge`)",
                row[k]
            )));
        }
    }

    let mut alpha = vec![0.0f64; m];
    let mut g_alpha = vec![0.0f64; m];
    for _ in 0..6000 {
        let mut max_da = 0.0f64;
        for (k, &c) in constraints.iter().enumerate() {
            let diag = gram[k][k];
            let old_a = alpha[k];
            let s_k = g_alpha[k] - diag * old_a;
            let new_a = match c {
                ConstraintKind::LowerBound(lo) => ((lo - s_k) / diag).max(0.0),
                ConstraintKind::UpperBound(hi) => ((hi - s_k) / diag).min(0.0),
                ConstraintKind::Box(lo, hi) => {
                    if s_k < lo {
                        (lo - s_k) / diag
                    } else if s_k > hi {
                        (hi - s_k) / diag
                    } else {
                        0.0
                    }
                }
                ConstraintKind::Equality(eq) => (eq - s_k) / diag,
            };
            let da = new_a - old_a;
            if da != 0.0 {
                alpha[k] = new_a;
                let col_k = &gram[k]; // `gram` is symmetric, so row k == col k
                for (ga, &g_jk) in g_alpha.iter_mut().zip(col_k) {
                    *ga += g_jk * da;
                }
                max_da = max_da.max(da.abs());
            }
        }
        if max_da < 1e-11 {
            break;
        }
    }

    // Active-set exact linear polish on `{k : Equality || alpha[k] != 0}` for `1e-14` accuracy.
    let mut active: Vec<(usize, f64)> = Vec::new();
    for (k, &c) in constraints.iter().enumerate() {
        match c {
            ConstraintKind::Equality(eq) => active.push((k, eq)),
            ConstraintKind::LowerBound(lo) if alpha[k] > 1e-12 => active.push((k, lo)),
            ConstraintKind::UpperBound(hi) if alpha[k] < -1e-12 => active.push((k, hi)),
            ConstraintKind::Box(lo, _) if alpha[k] > 1e-12 => active.push((k, lo)),
            ConstraintKind::Box(_, hi) if alpha[k] < -1e-12 => active.push((k, hi)),
            _ => {}
        }
    }
    if !active.is_empty() {
        let na = active.len();
        let mut sub_g = vec![vec![0.0f64; na]; na];
        let mut sub_b = Vec::with_capacity(na);
        for (i, &(ki, rhs)) in active.iter().enumerate() {
            sub_b.push(rhs);
            for (j, &(kj, _)) in active.iter().enumerate() {
                sub_g[i][j] = gram[ki][kj];
            }
        }
        if let Ok(sol_a) = solve_linear_system(sub_g, sub_b) {
            let mut cand = vec![0.0f64; m];
            for (&(k, _), &v) in active.iter().zip(&sol_a) {
                cand[k] = v;
            }
            let signs_ok = constraints.iter().enumerate().all(|(k, &c)| match c {
                ConstraintKind::LowerBound(_) => cand[k] >= -1e-9,
                ConstraintKind::UpperBound(_) => cand[k] <= 1e-9,
                ConstraintKind::Box(_, _) | ConstraintKind::Equality(_) => true,
            });
            if signs_ok {
                let mut cand_ga = vec![0.0f64; m];
                for (i, row) in gram.iter().enumerate() {
                    cand_ga[i] = row.iter().zip(&cand).map(|(a, b)| a * b).sum();
                }
                let primal_ok = constraints.iter().enumerate().all(|(k, &c)| match c {
                    ConstraintKind::LowerBound(lo) => cand_ga[k] >= lo - 1e-7,
                    ConstraintKind::UpperBound(hi) => cand_ga[k] <= hi + 1e-7,
                    ConstraintKind::Box(lo, hi) => {
                        cand_ga[k] >= lo - 1e-7 && cand_ga[k] <= hi + 1e-7
                    }
                    ConstraintKind::Equality(eq) => (cand_ga[k] - eq).abs() <= 1e-7,
                });
                if primal_ok {
                    for (k, &c) in constraints.iter().enumerate() {
                        match c {
                            ConstraintKind::LowerBound(_) if cand[k] < 0.0 => cand[k] = 0.0,
                            ConstraintKind::UpperBound(_) if cand[k] > 0.0 => cand[k] = 0.0,
                            _ => {}
                        }
                    }
                    return Ok(cand);
                }
            }
        }
    }

    Ok(alpha)
}

/// Solve `A x = b` via Gaussian elimination with partial pivoting in `f64`.
pub(super) fn solve_linear_system(
    mut a: Vec<Vec<f64>>,
    mut b: Vec<f64>,
) -> Result<Vec<f64>, LqlError> {
    let n = b.len();
    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_val = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > pivot_val {
                pivot_val = v;
                pivot_row = r;
            }
        }
        if pivot_val < 1e-18 {
            return Err(LqlError::Execution(
                "solve_head_delta: singular Gram matrix (increase `ridge` or add more heads)"
                    .into(),
            ));
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        let (head_rows, tail_rows) = a.split_at_mut(col + 1);
        let pivot_slice = &head_rows[col][col..n];
        for (offset, row) in tail_rows.iter_mut().enumerate() {
            let r = col + 1 + offset;
            let factor = row[col] / diag;
            if factor == 0.0 {
                continue;
            }
            for (dst, &pv) in row[col..n].iter_mut().zip(pivot_slice) {
                *dst -= factor * pv;
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
    }
    Ok(x)
}

/// Apply optional per-column, per-group (FFN & attention), and global Frobenius norm caps
/// in order: `max_column_norm` -> `max_ffn_norm` -> `max_attn_norm` -> `max_delta_norm`.
pub(super) fn apply_group_norm_caps(
    head_deltas: &mut BTreeMap<(usize, usize), Vec<f64>>,
    ffn_deltas: &mut BTreeMap<(usize, usize), Vec<f64>>,
    max_column_norm: Option<f64>,
    max_ffn_norm: Option<f64>,
    max_attn_norm: Option<f64>,
    max_delta_norm: Option<f64>,
) {
    if let Some(cap) = max_column_norm.filter(|c| c.is_finite() && *c > 0.0) {
        for col_buf in ffn_deltas.values_mut() {
            let norm = col_buf.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > cap {
                let factor = cap / norm;
                for x in col_buf {
                    *x *= factor;
                }
            }
        }
    }
    if let Some(cap) = max_ffn_norm.filter(|c| c.is_finite() && *c > 0.0) {
        let norm = ffn_deltas
            .values()
            .flat_map(|v| v.iter())
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        if norm > cap {
            let factor = cap / norm;
            for v in ffn_deltas.values_mut() {
                for x in v {
                    *x *= factor;
                }
            }
        }
    }
    if let Some(cap) = max_attn_norm.filter(|c| c.is_finite() && *c > 0.0) {
        let norm = head_deltas
            .values()
            .flat_map(|v| v.iter())
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        if norm > cap {
            let factor = cap / norm;
            for v in head_deltas.values_mut() {
                for x in v {
                    *x *= factor;
                }
            }
        }
    }
    if let Some(cap) = max_delta_norm.filter(|c| c.is_finite() && *c > 0.0) {
        let norm = head_deltas
            .values()
            .chain(ffn_deltas.values())
            .flat_map(|v| v.iter())
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        if norm > cap {
            let factor = cap / norm;
            for v in head_deltas.values_mut().chain(ffn_deltas.values_mut()) {
                for x in v {
                    *x *= factor;
                }
            }
        }
    }
}

/// Return `(attn_delta_norm, ffn_delta_norm, max_ffn_column_norm)` for telemetry reporting.
pub(super) fn compute_group_norms(
    head_deltas: &BTreeMap<(usize, usize), Vec<f64>>,
    ffn_deltas: &BTreeMap<(usize, usize), Vec<f64>>,
) -> (f64, f64, f64) {
    let attn_norm = head_deltas
        .values()
        .flat_map(|v| v.iter())
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    let mut ffn_sq = 0.0f64;
    let mut max_col = 0.0f64;
    for col in ffn_deltas.values() {
        let csq: f64 = col.iter().map(|x| x * x).sum();
        ffn_sq += csq;
        max_col = max_col.max(csq.sqrt());
    }
    (attn_norm, ffn_sq.sqrt(), max_col)
}
