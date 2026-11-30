//! L-BFGS convex max-margin SwiGLU gate optimizer and linear solver for `fit_swiglu_neuron`.
//!
//! Solves the strictly convex smooth max-margin objective in `u ∈ R^d`:
//!   `L(u) = mean_{x in P} softplus_beta(pos_tgt - u·x)`
//!         `+ neg_weight * weighted_mean_{x in N} [softplus_beta(u·x - neg_tgt) + 0.3 * relu(u·x + 3)^2]`
//!         `+ l2 * ||u||_2^2`
//! with `beta = 2.0`, then calibrates `v = mean(P) / (||mean(P)||^2 + 1e-8)` so `mean(P @ v) = 1.0`.

use rayon::prelude::*;

const SOFTPLUS_BETA: f64 = 2.0;
const NEG_HINGE_MARGIN: f64 = -3.0;
const NEG_HINGE_COEFF: f64 = 0.3;
const LBFGS_HISTORY: usize = 10;

pub(super) struct GateFitParams {
    pub pos_tgt: f64,
    pub neg_tgt: f64,
    pub l2: f64,
    pub neg_weight: f64,
    pub max_iter: usize,
}

pub(super) struct GateFitResult {
    pub u: Vec<f32>,
    pub v: Vec<f32>,
    pub iterations: usize,
    pub final_loss: f64,
    pub grad_norm: f64,
    pub act_pos_mean: f64,
    pub act_pos_min: f64,
    pub act_neg_trace_max: f64,
    pub act_neg_prompt_max: f64,
    pub snr: f64,
}

#[inline]
fn softplus_and_deriv(z: f64, beta: f64) -> (f64, f64) {
    let bz = beta * z;
    let val = if bz > 30.0 {
        z
    } else if bz < -30.0 {
        (bz.exp()) / beta
    } else if bz > 0.0 {
        z + (-bz).exp().ln_1p() / beta
    } else {
        bz.exp().ln_1p() / beta
    };
    let sig = if bz >= 0.0 {
        1.0 / (1.0 + (-bz).exp())
    } else {
        let eb = bz.exp();
        eb / (1.0 + eb)
    };
    (val, sig)
}

#[inline]
pub(super) fn silu_f64(z: f64) -> f64 {
    let sig = if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    };
    z * sig
}

#[inline]
fn dot_f32_f64(x: &[f32], u: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for (&xi, &ui) in x.iter().zip(u) {
        s += (xi as f64) * ui;
    }
    s
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn eval_loss_and_grad(
    u: &[f64],
    x_pos: &[Vec<f32>],
    x_neg: &[(Vec<f32>, f64)],
    neg_weight_sum: f64,
    params: &GateFitParams,
) -> (f64, Vec<f64>) {
    let d = u.len();
    let inv_p = 1.0 / x_pos.len().max(1) as f64;
    let mut pos_loss = 0.0f64;
    let mut grad = vec![0.0f64; d];
    for x in x_pos {
        let z = dot_f32_f64(x, u);
        let (sp, sig) = softplus_and_deriv(params.pos_tgt - z, SOFTPLUS_BETA);
        pos_loss += sp * inv_p;
        let coeff = -sig * inv_p;
        for (g, &xi) in grad.iter_mut().zip(x) {
            *g += coeff * (xi as f64);
        }
    }

    // Parallel reduction across negative vectors (typically 2K–20K rows).
    let neg_scale = params.neg_weight / neg_weight_sum.max(1e-12);
    let (neg_loss, neg_grad) = x_neg
        .par_iter()
        .fold(
            || (0.0f64, vec![0.0f64; d]),
            |(mut l_acc, mut g_acc), (x, w)| {
                let z = dot_f32_f64(x, u);
                let (sp, sig) = softplus_and_deriv(z - params.neg_tgt, SOFTPLUS_BETA);
                let mut row_l = sp;
                let mut row_g = sig;
                let hinge = z - NEG_HINGE_MARGIN;
                if hinge > 0.0 {
                    row_l += NEG_HINGE_COEFF * hinge * hinge;
                    row_g += 2.0 * NEG_HINGE_COEFF * hinge;
                }
                let sw = (*w) * neg_scale;
                l_acc += sw * row_l;
                let gc = sw * row_g;
                for (g, &xi) in g_acc.iter_mut().zip(x) {
                    *g += gc * (xi as f64);
                }
                (l_acc, g_acc)
            },
        )
        .reduce(
            || (0.0f64, vec![0.0f64; d]),
            |(l1, mut g1), (l2, g2)| {
                for (a, b) in g1.iter_mut().zip(&g2) {
                    *a += *b;
                }
                (l1 + l2, g1)
            },
        );

    let mut reg_loss = 0.0f64;
    for i in 0..d {
        reg_loss += params.l2 * u[i] * u[i];
        grad[i] += neg_grad[i] + 2.0 * params.l2 * u[i];
    }
    (pos_loss + neg_loss + reg_loss, grad)
}

/// Fit sharp nonlinear SiLU gate `(u, v)` via two-loop L-BFGS with Armijo backtracking.
pub(super) fn fit_silu_gate_lbfgs(
    x_pos: &[Vec<f32>],
    x_neg_traces: &[(Vec<f32>, f64)],
    x_neg_prompts: &[(Vec<f32>, f64)],
    params: &GateFitParams,
) -> GateFitResult {
    let d = x_pos[0].len();
    let mut all_neg: Vec<(Vec<f32>, f64)> =
        Vec::with_capacity(x_neg_traces.len() + x_neg_prompts.len());
    all_neg.extend(x_neg_traces.iter().cloned());
    all_neg.extend(x_neg_prompts.iter().cloned());
    let neg_weight_sum: f64 = all_neg.iter().map(|(_, w)| *w).sum();

    let mut u = vec![0.0f64; d];
    let (mut f, mut g) = eval_loss_and_grad(&u, x_pos, &all_neg, neg_weight_sum, params);
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(LBFGS_HISTORY);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(LBFGS_HISTORY);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(LBFGS_HISTORY);

    let max_iter = params.max_iter.max(1);
    let mut iters = 0usize;
    let mut gnorm = dot_f64(&g, &g).sqrt();

    for iter in 0..max_iter {
        iters = iter + 1;
        if gnorm < 1e-6 {
            break;
        }
        // Two-loop L-BFGS recursion for search direction `p = -H_k g`.
        let mut q = g.clone();
        let m = s_hist.len();
        let mut alpha = vec![0.0f64; m];
        for i in (0..m).rev() {
            alpha[i] = rho_hist[i] * dot_f64(&s_hist[i], &q);
            for j in 0..d {
                q[j] -= alpha[i] * y_hist[i][j];
            }
        }
        let gamma = if m > 0 {
            let sy = dot_f64(&s_hist[m - 1], &y_hist[m - 1]);
            let yy = dot_f64(&y_hist[m - 1], &y_hist[m - 1]);
            if yy > 1e-20 && sy > 0.0 {
                sy / yy
            } else {
                1.0
            }
        } else {
            1.0 / gnorm.max(1.0)
        };
        let mut r: Vec<f64> = q.iter().map(|&v| v * gamma).collect();
        for i in 0..m {
            let beta = rho_hist[i] * dot_f64(&y_hist[i], &r);
            let diff = alpha[i] - beta;
            for j in 0..d {
                r[j] += s_hist[i][j] * diff;
            }
        }
        let mut p: Vec<f64> = r.into_iter().map(|v| -v).collect();
        let mut dg = dot_f64(&p, &g);
        if dg >= 0.0 {
            // Reset direction to steepest descent if curvature drifted.
            for j in 0..d {
                p[j] = -g[j];
            }
            dg = -dot_f64(&g, &g);
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
        }

        // Armijo backtracking line search.
        let mut step = 1.0f64;
        let mut u_next = vec![0.0f64; d];
        let mut f_next = f;
        let mut g_next = g.clone();
        let mut accepted = false;
        for _ in 0..24 {
            for j in 0..d {
                u_next[j] = u[j] + step * p[j];
            }
            let (fn_val, gn_val) =
                eval_loss_and_grad(&u_next, x_pos, &all_neg, neg_weight_sum, params);
            if fn_val.is_finite() && fn_val <= f + 1e-4 * step * dg {
                f_next = fn_val;
                g_next = gn_val;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }

        let s_vec: Vec<f64> = (0..d).map(|j| u_next[j] - u[j]).collect();
        let y_vec: Vec<f64> = (0..d).map(|j| g_next[j] - g[j]).collect();
        let sy = dot_f64(&s_vec, &y_vec);
        if sy > 1e-14 {
            if s_hist.len() == LBFGS_HISTORY {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s_vec);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / sy);
        }

        u = u_next;
        f = f_next;
        g = g_next;
        gnorm = dot_f64(&g, &g).sqrt();
    }

    // Calibrate `v` along positive-class mean so `mean(X_pos @ v) = 1.0`.
    let mut mu_p = vec![0.0f64; d];
    let inv_p = 1.0 / x_pos.len().max(1) as f64;
    for x in x_pos {
        for (dst, &xi) in mu_p.iter_mut().zip(x) {
            *dst += (xi as f64) * inv_p;
        }
    }
    let mu_sq = dot_f64(&mu_p, &mu_p) + 1e-8;
    let v_f64: Vec<f64> = mu_p.iter().map(|&m| m / mu_sq).collect();

    let eval_act = |x: &[f32]| -> f64 { silu_f64(dot_f32_f64(x, &u)) * dot_f32_f64(x, &v_f64) };
    let mut pos_sum = 0.0f64;
    let mut pos_min = f64::INFINITY;
    for x in x_pos {
        let a = eval_act(x);
        pos_sum += a;
        if a < pos_min {
            pos_min = a;
        }
    }
    let act_pos_mean = pos_sum * inv_p;
    if !pos_min.is_finite() {
        pos_min = 0.0;
    }

    let act_neg_trace_max = x_neg_traces
        .par_iter()
        .map(|(x, _)| eval_act(x).abs())
        .reduce(|| 0.0f64, f64::max);
    let act_neg_prompt_max = x_neg_prompts
        .par_iter()
        .map(|(x, _)| eval_act(x).abs())
        .reduce(|| 0.0f64, f64::max);
    let denom = act_neg_trace_max.max(act_neg_prompt_max).max(1e-6);

    GateFitResult {
        u: u.into_iter().map(|x| x as f32).collect(),
        v: v_f64.into_iter().map(|x| x as f32).collect(),
        iterations: iters,
        final_loss: f,
        grad_norm: gnorm,
        act_pos_mean,
        act_pos_min: pos_min,
        act_neg_trace_max,
        act_neg_prompt_max,
        snr: act_pos_mean.abs() / denom,
    }
}

/// Solve small dense linear system `A x = b` (`k x k`) via Gaussian elimination with partial pivoting.
pub(super) fn solve_small_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>, String> {
    let n = b.len();
    for i in 0..n {
        let mut piv = i;
        let mut best = a[i][i].abs();
        for (r, row) in a.iter().enumerate().skip(i + 1) {
            if row[i].abs() > best {
                best = row[i].abs();
                piv = r;
            }
        }
        if best < 1e-15 {
            return Err(format!("singular w2 Jacobian system at pivot {i}"));
        }
        if piv != i {
            a.swap(i, piv);
            b.swap(i, piv);
        }
        let diag = a[i][i];
        let pivot_row = a[i].clone();
        for r in (i + 1)..n {
            let factor = a[r][i] / diag;
            if factor == 0.0 {
                continue;
            }
            for (dst, &pv) in a[r][i..n].iter_mut().zip(&pivot_row[i..n]) {
                *dst -= factor * pv;
            }
            b[r] -= factor * b[i];
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in (i + 1)..n {
            s -= a[i][c] * x[c];
        }
        x[i] = s / a[i][i];
    }
    Ok(x)
}
