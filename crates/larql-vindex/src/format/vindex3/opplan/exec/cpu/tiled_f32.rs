//! Deterministic L1-packed AVX2+FMA F32 GEMV & 4-row × 3-token GEMM for `x86_64`.
//!
//! Avoids OpenBLAS's non-deterministic multithreaded reduction order under concurrent `std::thread::scope`
//! workers and eliminates OpenBLAS's 32-thread busy-wait contention with `CpuExecutor`'s Rayon pool,
//! while keeping single-token and multi-token F32 projections **bit-identical** to each other.

#[cfg(target_arch = "x86_64")]
use super::tiled_gemm::has_avx2_fma;

#[cfg(target_arch = "x86_64")]
const ROW_TILE: usize = 64;
#[cfg(target_arch = "x86_64")]
const TOK_BLOCK: usize = 96;

/// Project `out.len()` F32 rows against one activation `x`. Returns `true` if handled via AVX2+FMA.
pub(super) fn try_f32_project_rows_x86(w: &[f32], x: &[f32], out: &mut [f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: guarded by runtime AVX2+FMA detection; slice lengths match caller contract.
        unsafe { x86::f32_project_rows_avx2(w, x, out) };
        return true;
    }
    let _ = (w, x, out);
    false
}

/// Project `rows = out.len() / n` F32 rows against `n` activations in position-minor order
/// (`out[r * n + t]`). Returns `true` if handled via AVX2+FMA.
pub(super) fn try_f32_project_rows_many_x86(
    w: &[f32],
    xs: &[&[f32]],
    out: &mut [f32],
    n: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        if n == 0 || out.is_empty() {
            return true;
        }
        let rows = out.len() / n;
        let in_dim = xs[0].len();
        // Parallelize across `CpuExecutor`'s persistent pool when work is large and caller is not
        // already inside Rayon, keeping zero cross-pool oversubscription.
        let total_flops = rows.saturating_mul(in_dim).saturating_mul(n);
        if total_flops >= 16_000_000 && rows >= 64 && rayon::current_thread_index().is_none() {
            if let Ok(exec) = super::executor::shared() {
                let workers = exec.workers().min(rows / 32).max(1);
                if workers > 1 {
                    let chunk_rows = rows.div_ceil(workers);
                    exec.parallel_chunks_mut(out, chunk_rows * n, |idx, slot| {
                        let r_start = idx * chunk_rows;
                        let r_cnt = slot.len() / n;
                        let w_slab = &w[r_start * in_dim..(r_start + r_cnt) * in_dim];
                        // SAFETY: AVX2+FMA checked above; slab geometry matches `slot`.
                        unsafe { x86::f32_project_rows_many_avx2(w_slab, xs, slot, n) };
                    });
                    return true;
                }
            }
        }
        // SAFETY: guarded by runtime AVX2+FMA detection; caller guarantees valid slices.
        unsafe { x86::f32_project_rows_many_avx2(w, xs, out, n) };
        return true;
    }
    let _ = (w, xs, out, n);
    false
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s1 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s1, _mm_movehdup_ps(s1));
        let s3 = _mm_add_ss(s2, _mm_movehl_ps(s2, s2));
        _mm_cvtss_f32(s3)
    }

    #[inline(always)]
    unsafe fn f32_row_1tok_avx2(wp: *const f32, xp: *const f32, in_dim: usize) -> f32 {
        let mut a0 = _mm256_setzero_ps();
        let mut k = 0usize;
        while k + 8 <= in_dim {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(k)), _mm256_loadu_ps(xp.add(k)), a0);
            k += 8;
        }
        let mut s = hsum256_ps(a0);
        while k < in_dim {
            s += *wp.add(k) * *xp.add(k);
            k += 1;
        }
        s
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn f32_project_rows_avx2(w: &[f32], x: &[f32], out: &mut [f32]) {
        let in_dim = x.len();
        let rows = out.len();
        let xp = x.as_ptr();
        let mut r = 0usize;
        while r + 4 <= rows {
            let p0 = w.as_ptr().add(r * in_dim);
            let p1 = w.as_ptr().add((r + 1) * in_dim);
            let p2 = w.as_ptr().add((r + 2) * in_dim);
            let p3 = w.as_ptr().add((r + 3) * in_dim);
            let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut a2, mut a3) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let mut k = 0usize;
            while k + 8 <= in_dim {
                let xv = _mm256_loadu_ps(xp.add(k));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(k)), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(k)), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(k)), xv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(k)), xv, a3);
                k += 8;
            }
            let (mut s0, mut s1) = (hsum256_ps(a0), hsum256_ps(a1));
            let (mut s2, mut s3) = (hsum256_ps(a2), hsum256_ps(a3));
            while k < in_dim {
                let xv = *xp.add(k);
                s0 += *p0.add(k) * xv;
                s1 += *p1.add(k) * xv;
                s2 += *p2.add(k) * xv;
                s3 += *p3.add(k) * xv;
                k += 1;
            }
            *out.get_unchecked_mut(r) = s0;
            *out.get_unchecked_mut(r + 1) = s1;
            *out.get_unchecked_mut(r + 2) = s2;
            *out.get_unchecked_mut(r + 3) = s3;
            r += 4;
        }
        while r < rows {
            *out.get_unchecked_mut(r) = f32_row_1tok_avx2(w.as_ptr().add(r * in_dim), xp, in_dim);
            r += 1;
        }
    }

    #[inline(always)]
    unsafe fn f32_4row_3tok_avx2(
        wps: [*const f32; 4],
        px: *const f32,
        xps: [*const f32; 3],
        in_dim: usize,
        out_base: *mut f32,
        n_stride: usize,
    ) {
        let (mut a00, mut a01, mut a02) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let (mut a10, mut a11, mut a12) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let (mut a20, mut a21, mut a22) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let (mut a30, mut a31, mut a32) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let (mut k, mut pk) = (0usize, 0usize);
        while k + 8 <= in_dim {
            let x0 = _mm256_loadu_ps(px.add(pk));
            let x1 = _mm256_loadu_ps(px.add(pk + 8));
            let x2 = _mm256_loadu_ps(px.add(pk + 16));
            let w0 = _mm256_loadu_ps(wps[0].add(k));
            a00 = _mm256_fmadd_ps(w0, x0, a00);
            a01 = _mm256_fmadd_ps(w0, x1, a01);
            a02 = _mm256_fmadd_ps(w0, x2, a02);
            let w1 = _mm256_loadu_ps(wps[1].add(k));
            a10 = _mm256_fmadd_ps(w1, x0, a10);
            a11 = _mm256_fmadd_ps(w1, x1, a11);
            a12 = _mm256_fmadd_ps(w1, x2, a12);
            let w2 = _mm256_loadu_ps(wps[2].add(k));
            a20 = _mm256_fmadd_ps(w2, x0, a20);
            a21 = _mm256_fmadd_ps(w2, x1, a21);
            a22 = _mm256_fmadd_ps(w2, x2, a22);
            let w3 = _mm256_loadu_ps(wps[3].add(k));
            a30 = _mm256_fmadd_ps(w3, x0, a30);
            a31 = _mm256_fmadd_ps(w3, x1, a31);
            a32 = _mm256_fmadd_ps(w3, x2, a32);
            k += 8;
            pk += 24;
        }
        let mut s = [
            [hsum256_ps(a00), hsum256_ps(a01), hsum256_ps(a02)],
            [hsum256_ps(a10), hsum256_ps(a11), hsum256_ps(a12)],
            [hsum256_ps(a20), hsum256_ps(a21), hsum256_ps(a22)],
            [hsum256_ps(a30), hsum256_ps(a31), hsum256_ps(a32)],
        ];
        while k < in_dim {
            let (x0, x1, x2) = (*xps[0].add(k), *xps[1].add(k), *xps[2].add(k));
            for i in 0..4 {
                let wf = *wps[i].add(k);
                s[i][0] += wf * x0;
                s[i][1] += wf * x1;
                s[i][2] += wf * x2;
            }
            k += 1;
        }
        for (i, row) in s.iter().enumerate() {
            let dst = out_base.add(i * n_stride);
            *dst = row[0];
            *dst.add(1) = row[1];
            *dst.add(2) = row[2];
        }
    }

    #[inline(always)]
    unsafe fn f32_1row_3tok_avx2(
        wp: *const f32,
        px: *const f32,
        xps: [*const f32; 3],
        in_dim: usize,
        dst: *mut f32,
    ) {
        let (mut a0, mut a1, mut a2) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let (mut k, mut pk) = (0usize, 0usize);
        while k + 8 <= in_dim {
            let wv = _mm256_loadu_ps(wp.add(k));
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(px.add(pk)), a0);
            a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(px.add(pk + 8)), a1);
            a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(px.add(pk + 16)), a2);
            k += 8;
            pk += 24;
        }
        let mut s = [hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2)];
        while k < in_dim {
            let wf = *wp.add(k);
            for j in 0..3 {
                s[j] += wf * *xps[j].add(k);
            }
            k += 1;
        }
        *dst = s[0];
        *dst.add(1) = s[1];
        *dst.add(2) = s[2];
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn f32_project_rows_many_avx2(
        w: &[f32],
        xs: &[&[f32]],
        out: &mut [f32],
        n: usize,
    ) {
        let rows = out.len() / n;
        let in_dim = xs[0].len();
        if n == 1 {
            f32_project_rows_avx2(w, xs[0], out);
            return;
        }
        let xptrs: Vec<*const f32> = xs.iter().take(n).map(|x| x.as_ptr()).collect();
        let k_vec = in_dim & !7usize;
        let mut packed = vec![0.0f32; (TOK_BLOCK / 3) * 3 * k_vec];

        for t0 in (0..n).step_by(TOK_BLOCK) {
            let t_end = (t0 + TOK_BLOCK).min(n);
            let n_triples = (t_end - t0) / 3;
            let triple_stride = 3 * k_vec;
            for g in 0..n_triples {
                let (p0, p1, p2) = (
                    xptrs[t0 + g * 3],
                    xptrs[t0 + g * 3 + 1],
                    xptrs[t0 + g * 3 + 2],
                );
                let dst_base = packed.as_mut_ptr().add(g * triple_stride);
                let (mut k, mut pk) = (0usize, 0usize);
                while k < k_vec {
                    _mm256_storeu_ps(dst_base.add(pk), _mm256_loadu_ps(p0.add(k)));
                    _mm256_storeu_ps(dst_base.add(pk + 8), _mm256_loadu_ps(p1.add(k)));
                    _mm256_storeu_ps(dst_base.add(pk + 16), _mm256_loadu_ps(p2.add(k)));
                    k += 8;
                    pk += 24;
                }
            }
            let t_rem_start = t0 + n_triples * 3;
            for r0 in (0..rows).step_by(ROW_TILE) {
                let r_end = (r0 + ROW_TILE).min(rows);
                for g in 0..n_triples {
                    let t = t0 + g * 3;
                    let px = packed.as_ptr().add(g * triple_stride);
                    let ptrs = [xptrs[t], xptrs[t + 1], xptrs[t + 2]];
                    let mut r = r0;
                    while r + 4 <= r_end {
                        let wps = [
                            w.as_ptr().add(r * in_dim),
                            w.as_ptr().add((r + 1) * in_dim),
                            w.as_ptr().add((r + 2) * in_dim),
                            w.as_ptr().add((r + 3) * in_dim),
                        ];
                        f32_4row_3tok_avx2(
                            wps,
                            px,
                            ptrs,
                            in_dim,
                            out.as_mut_ptr().add(r * n + t),
                            n,
                        );
                        r += 4;
                    }
                    while r < r_end {
                        f32_1row_3tok_avx2(
                            w.as_ptr().add(r * in_dim),
                            px,
                            ptrs,
                            in_dim,
                            out.as_mut_ptr().add(r * n + t),
                        );
                        r += 1;
                    }
                }
                for (off, &xp) in xptrs[t_rem_start..t_end].iter().enumerate() {
                    let t = t_rem_start + off;
                    for r in r0..r_end {
                        *out.as_mut_ptr().add(r * n + t) =
                            f32_row_1tok_avx2(w.as_ptr().add(r * in_dim), xp, in_dim);
                    }
                }
            }
        }
    }
}
