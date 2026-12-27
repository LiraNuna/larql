//! Chunked weight-stationary SIMD GEMM kernels for CPU prefill & decode.
//!
//! Eliminates memory-bandwidth-bound token-by-token GEMV during batch prefill by tiling
//! output rows (`ROW_TILE = 64`, L2-resident) against token chunks (`TOK_TILE = 64`),
//! streaming each weight row ONCE across 8 activations in AVX2+FMA registers:
//!
//! - [`bf16_project_rows`] / [`bf16_project_rows_many`]: exact BF16→f32 widen-in-registers
//!   with 1-YMM accumulation per token (bit-identical between single-token and multi-token!).
//! - [`q8_project_rows`] / [`q8_project_rows_many`]: FusedQ8 widen-in-registers with per-block
//!   scaling (bit-identical between single-token and multi-token!).
//! - [`q8_row_sym_avx2`] / [`q8_row_asym_avx2`] / [`q8xq8_project_rows_many_x86`]: exact i32
//!   AVX2 `vpmaddwd` dot products for `Q8xQ8`, hoisting weight loads and `w·1` sums across
//!   8 tokens (bit-identical to `q8_row_portable` and `q8_row_asym_portable`!).

#[cfg(target_arch = "x86_64")]
use super::integer::{quantise_activation_asymmetric, quantise_activation_blocked};
#[cfg(target_arch = "x86_64")]
use super::stationary::Geometry;

const ROW_TILE: usize = 64;
const TOK_TILE: usize = 64;

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

// ── BF16 single-token & chunked weight-stationary GEMM ──────────────────────

/// Project `out.len()` BF16 rows against one activation `x`.
pub(super) fn bf16_project_rows(w: &[u16], x: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: guarded by runtime AVX2+FMA detection; slice lengths match caller contract.
        unsafe { bf16_project_rows_avx2(w, x, out) };
        return;
    }
    let in_dim = x.len();
    for (o, slot) in out.iter_mut().enumerate() {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        *slot = super::kernels::bf16_dot(row, x);
    }
}

/// Project `rows = out.len() / n` BF16 rows against `n` activations in position-minor order
/// (`out[r * n + t]`), streaming each `ROW_TILE`-row slab from L2 cache across `TOK_TILE` tokens.
pub(super) fn bf16_project_rows_many(w: &[u16], xs: &[&[f32]], out: &mut [f32], n: usize) {
    if n == 0 || out.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: guarded by runtime AVX2+FMA detection; caller guarantees valid slices.
        unsafe { bf16_project_rows_many_avx2(w, xs, out, n) };
        return;
    }
    let rows = out.len() / n;
    let in_dim = xs[0].len();
    for r0 in (0..rows).step_by(ROW_TILE) {
        let r_end = (r0 + ROW_TILE).min(rows);
        for t0 in (0..n).step_by(TOK_TILE) {
            let t_end = (t0 + TOK_TILE).min(n);
            for r in r0..r_end {
                let row = &w[r * in_dim..(r + 1) * in_dim];
                let out_row = &mut out[r * n..r * n + n];
                for t in t0..t_end {
                    out_row[t] = super::kernels::bf16_dot(row, xs[t]);
                }
            }
        }
    }
}

// ── FusedQ8 single-token & chunked weight-stationary GEMM ───────────────────

/// Project `out.len()` Q8 rows against one f32 activation `x`.
pub(super) fn q8_project_rows(
    codes: &[i8],
    scales: &[f32],
    block: usize,
    x: &[f32],
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: guarded by runtime AVX2+FMA detection; slice lengths match caller contract.
        unsafe { q8_project_rows_avx2(codes, scales, block, x, out) };
        return;
    }
    let in_dim = x.len();
    let per_row = in_dim.div_ceil(block);
    for (o, slot) in out.iter_mut().enumerate() {
        let row = &codes[o * in_dim..(o + 1) * in_dim];
        let row_scales = &scales[o * per_row..(o + 1) * per_row];
        *slot = super::kernels::q8_dot(row, row_scales, block, x);
    }
}

/// Project `rows = out.len() / n` Q8 rows against `n` f32 activations in position-minor order.
pub(super) fn q8_project_rows_many(
    codes: &[i8],
    scales: &[f32],
    block: usize,
    xs: &[&[f32]],
    out: &mut [f32],
    n: usize,
) {
    if n == 0 || out.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: guarded by runtime AVX2+FMA detection; caller guarantees valid slices.
        unsafe { q8_project_rows_many_avx2(codes, scales, block, xs, out, n) };
        return;
    }
    let rows = out.len() / n;
    let in_dim = xs[0].len();
    let per_row = in_dim.div_ceil(block);
    for r0 in (0..rows).step_by(ROW_TILE) {
        let r_end = (r0 + ROW_TILE).min(rows);
        for t0 in (0..n).step_by(TOK_TILE) {
            let t_end = (t0 + TOK_TILE).min(n);
            for r in r0..r_end {
                let row = &codes[r * in_dim..(r + 1) * in_dim];
                let row_scales = &scales[r * per_row..(r + 1) * per_row];
                let out_row = &mut out[r * n..r * n + n];
                for t in t0..t_end {
                    out_row[t] = super::kernels::q8_dot(row, row_scales, block, xs[t]);
                }
            }
        }
    }
}

// ── x86_64 AVX2+FMA microkernels ────────────────────────────────────────────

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
    unsafe fn hsum256_epi32(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256(v, 1);
        let lo = _mm256_castsi256_si128(v);
        let s1 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b01_00_11_10));
        let s3 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01));
        _mm_cvtsi128_si32(s3)
    }

    #[inline(always)]
    unsafe fn load_bf16_x8(ptr: *const u16) -> __m256 {
        let w16 = _mm_loadu_si128(ptr as *const __m128i);
        let w32 = _mm256_cvtepu16_epi32(w16);
        _mm256_castsi256_ps(_mm256_slli_epi32(w32, 16))
    }

    #[inline(always)]
    unsafe fn load_i8_x8_ps(ptr: *const i8) -> __m256 {
        let c8 = _mm_loadl_epi64(ptr as *const __m128i);
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c8))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn bf16_project_rows_avx2(w: &[u16], x: &[f32], out: &mut [f32]) {
        let in_dim = x.len();
        let rows = out.len();
        let xp = x.as_ptr();
        let mut r = 0usize;
        // 4 rows per step shares `x_vec` 4x and hides FMA latency with 4 independent accumulators,
        // while keeping each row's 1-YMM accumulation order bit-identical to `bf16_row_many`.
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
                a0 = _mm256_fmadd_ps(load_bf16_x8(p0.add(k)), xv, a0);
                a1 = _mm256_fmadd_ps(load_bf16_x8(p1.add(k)), xv, a1);
                a2 = _mm256_fmadd_ps(load_bf16_x8(p2.add(k)), xv, a2);
                a3 = _mm256_fmadd_ps(load_bf16_x8(p3.add(k)), xv, a3);
                k += 8;
            }
            let (mut s0, mut s1) = (hsum256_ps(a0), hsum256_ps(a1));
            let (mut s2, mut s3) = (hsum256_ps(a2), hsum256_ps(a3));
            while k < in_dim {
                let xv = *xp.add(k);
                s0 += f32::from_bits((*p0.add(k) as u32) << 16) * xv;
                s1 += f32::from_bits((*p1.add(k) as u32) << 16) * xv;
                s2 += f32::from_bits((*p2.add(k) as u32) << 16) * xv;
                s3 += f32::from_bits((*p3.add(k) as u32) << 16) * xv;
                k += 1;
            }
            *out.get_unchecked_mut(r) = s0;
            *out.get_unchecked_mut(r + 1) = s1;
            *out.get_unchecked_mut(r + 2) = s2;
            *out.get_unchecked_mut(r + 3) = s3;
            r += 4;
        }
        while r < rows {
            let p0 = w.as_ptr().add(r * in_dim);
            *out.get_unchecked_mut(r) = bf16_row_1tok_avx2(p0, xp, in_dim);
            r += 1;
        }
    }

    #[inline(always)]
    unsafe fn bf16_row_1tok_avx2(wp: *const u16, xp: *const f32, in_dim: usize) -> f32 {
        let mut a0 = _mm256_setzero_ps();
        let mut k = 0usize;
        while k + 8 <= in_dim {
            let wv = load_bf16_x8(wp.add(k));
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xp.add(k)), a0);
            k += 8;
        }
        let mut s0 = hsum256_ps(a0);
        while k < in_dim {
            s0 += f32::from_bits((*wp.add(k) as u32) << 16) * *xp.add(k);
            k += 1;
        }
        s0
    }

    /// 4 weight rows × 3 packed tokens in 12 YMM accumulators + 3 x-vectors + 1 weight register
    /// (zero register spills on AVX2, 100% bit-identical to `bf16_row_1tok_avx2`).
    #[inline(always)]
    unsafe fn bf16_4row_3tok_avx2(
        wps: [*const u16; 4],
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
        let mut k = 0usize;
        let mut pk = 0usize;
        while k + 8 <= in_dim {
            let x0 = _mm256_loadu_ps(px.add(pk));
            let x1 = _mm256_loadu_ps(px.add(pk + 8));
            let x2 = _mm256_loadu_ps(px.add(pk + 16));
            let w0 = load_bf16_x8(wps[0].add(k));
            a00 = _mm256_fmadd_ps(w0, x0, a00);
            a01 = _mm256_fmadd_ps(w0, x1, a01);
            a02 = _mm256_fmadd_ps(w0, x2, a02);
            let w1 = load_bf16_x8(wps[1].add(k));
            a10 = _mm256_fmadd_ps(w1, x0, a10);
            a11 = _mm256_fmadd_ps(w1, x1, a11);
            a12 = _mm256_fmadd_ps(w1, x2, a12);
            let w2 = load_bf16_x8(wps[2].add(k));
            a20 = _mm256_fmadd_ps(w2, x0, a20);
            a21 = _mm256_fmadd_ps(w2, x1, a21);
            a22 = _mm256_fmadd_ps(w2, x2, a22);
            let w3 = load_bf16_x8(wps[3].add(k));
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
                let wf = f32::from_bits((*wps[i].add(k) as u32) << 16);
                s[i][0] += wf * x0;
                s[i][1] += wf * x1;
                s[i][2] += wf * x2;
            }
            k += 1;
        }
        for (i, row) in s.iter().enumerate() {
            let dst = out_base.add(i * n_stride);
            (*dst, *dst.add(1), *dst.add(2)) = (row[0], row[1], row[2]);
        }
    }

    #[inline(always)]
    unsafe fn bf16_1row_3tok_avx2(
        wp: *const u16,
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
            let wv = load_bf16_x8(wp.add(k));
            a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(px.add(pk)), a0);
            a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(px.add(pk + 8)), a1);
            a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(px.add(pk + 16)), a2);
            k += 8;
            pk += 24;
        }
        let mut s = [hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2)];
        while k < in_dim {
            let wf = f32::from_bits((*wp.add(k) as u32) << 16);
            for j in 0..3 {
                s[j] += wf * *xps[j].add(k);
            }
            k += 1;
        }
        (*dst, *dst.add(1), *dst.add(2)) = (s[0], s[1], s[2]);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn bf16_project_rows_many_avx2(
        w: &[u16],
        xs: &[&[f32]],
        out: &mut [f32],
        n: usize,
    ) {
        let rows = out.len() / n;
        let in_dim = xs[0].len();
        if n == 1 {
            bf16_project_rows_avx2(w, xs[0], out);
            return;
        }
        let xptrs: Vec<*const f32> = xs.iter().take(n).map(|x| x.as_ptr()).collect();
        let k_vec = in_dim & !7usize;
        const TOK_BLOCK: usize = 96; // multiple of 3; packs into L2/L3 while keeping each 3-tok panel in L1d
        let mut packed = vec![0.0f32; (TOK_BLOCK / 3) * 3 * k_vec];

        for t0 in (0..n).step_by(TOK_BLOCK) {
            let t_end = (t0 + TOK_BLOCK).min(n);
            let n_triples = (t_end - t0) / 3;
            let triple_stride = 3 * k_vec;
            // Pack each 3-token group into sequential `[k_vec/8][3][8]` layout ONCE across all row tiles.
            for g in 0..n_triples {
                let p0 = xptrs[t0 + g * 3];
                let p1 = xptrs[t0 + g * 3 + 1];
                let p2 = xptrs[t0 + g * 3 + 2];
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
                        bf16_4row_3tok_avx2(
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
                        bf16_1row_3tok_avx2(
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
                            bf16_row_1tok_avx2(w.as_ptr().add(r * in_dim), xp, in_dim);
                    }
                }
            }
        }
    }

    // ── FusedQ8 AVX2+FMA ────────────────────────────────────────────────────

    #[inline(always)]
    unsafe fn q8_row_1tok_avx2(
        cp: *const i8,
        sp: *const f32,
        n_blocks: usize,
        block: usize,
        xp: *const f32,
        in_dim: usize,
    ) -> f32 {
        let mut acc = 0.0f32;
        for b in 0..n_blocks {
            let lo = b * block;
            let hi = (lo + block).min(in_dim);
            let mut a0 = _mm256_setzero_ps();
            let mut k = lo;
            while k + 8 <= hi {
                a0 = _mm256_fmadd_ps(load_i8_x8_ps(cp.add(k)), _mm256_loadu_ps(xp.add(k)), a0);
                k += 8;
            }
            let mut bs = hsum256_ps(a0);
            while k < hi {
                bs += (*cp.add(k) as f32) * *xp.add(k);
                k += 1;
            }
            acc += *sp.add(b) * bs;
        }
        acc
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn q8_project_rows_avx2(
        codes: &[i8],
        scales: &[f32],
        block: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        let in_dim = x.len();
        let per_row = in_dim.div_ceil(block);
        let xp = x.as_ptr();
        for (r, slot) in out.iter_mut().enumerate() {
            let cp = codes.as_ptr().add(r * in_dim);
            let sp = scales.as_ptr().add(r * per_row);
            *slot = q8_row_1tok_avx2(cp, sp, per_row, block, xp, in_dim);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn q8_project_rows_many_avx2(
        codes: &[i8],
        scales: &[f32],
        block: usize,
        xs: &[&[f32]],
        out: &mut [f32],
        n: usize,
    ) {
        let rows = out.len() / n;
        let in_dim = xs[0].len();
        let per_row = in_dim.div_ceil(block);
        let xptrs: Vec<*const f32> = xs.iter().take(n).map(|x| x.as_ptr()).collect();
        for r0 in (0..rows).step_by(ROW_TILE) {
            let r_end = (r0 + ROW_TILE).min(rows);
            for t0 in (0..n).step_by(TOK_TILE) {
                let t_end = (t0 + TOK_TILE).min(n);
                for r in r0..r_end {
                    let cp = codes.as_ptr().add(r * in_dim);
                    let sp = scales.as_ptr().add(r * per_row);
                    let row_out = out.as_mut_ptr().add(r * n);
                    let mut t = t0;
                    while t + 8 <= t_end {
                        let ptrs = [
                            xptrs[t],
                            xptrs[t + 1],
                            xptrs[t + 2],
                            xptrs[t + 3],
                            xptrs[t + 4],
                            xptrs[t + 5],
                            xptrs[t + 6],
                            xptrs[t + 7],
                        ];
                        let mut acc = [0.0f32; 8];
                        for b in 0..per_row {
                            let lo = b * block;
                            let hi = (lo + block).min(in_dim);
                            let sc = *sp.add(b);
                            let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                            let (mut a2, mut a3) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                            let (mut a4, mut a5) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                            let (mut a6, mut a7) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                            let mut k = lo;
                            while k + 8 <= hi {
                                let wv = load_i8_x8_ps(cp.add(k));
                                a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(ptrs[0].add(k)), a0);
                                a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(ptrs[1].add(k)), a1);
                                a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(ptrs[2].add(k)), a2);
                                a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(ptrs[3].add(k)), a3);
                                a4 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(ptrs[4].add(k)), a4);
                                a5 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(ptrs[5].add(k)), a5);
                                a6 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(ptrs[6].add(k)), a6);
                                a7 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(ptrs[7].add(k)), a7);
                                k += 8;
                            }
                            let mut bs = [
                                hsum256_ps(a0),
                                hsum256_ps(a1),
                                hsum256_ps(a2),
                                hsum256_ps(a3),
                                hsum256_ps(a4),
                                hsum256_ps(a5),
                                hsum256_ps(a6),
                                hsum256_ps(a7),
                            ];
                            while k < hi {
                                let wf = *cp.add(k) as f32;
                                for j in 0..8 {
                                    bs[j] += wf * *ptrs[j].add(k);
                                }
                                k += 1;
                            }
                            for j in 0..8 {
                                acc[j] += sc * bs[j];
                            }
                        }
                        for (j, &v) in acc.iter().enumerate() {
                            *row_out.add(t + j) = v;
                        }
                        t += 8;
                    }
                    while t < t_end {
                        *row_out.add(t) =
                            q8_row_1tok_avx2(cp, sp, per_row, block, xptrs[t], in_dim);
                        t += 1;
                    }
                }
            }
        }
    }

    // ── Q8xQ8 exact-i32 AVX2 (NO FMA contraction -> 100% bit-identical to portable!) ──

    #[target_feature(enable = "avx2")]
    pub(in super::super) unsafe fn q8_row_sym_avx2(
        codes: &[i8],
        scales: &[f32],
        qx: &[i8],
        in_dim: usize,
        block: usize,
    ) -> f32 {
        let mut acc = 0.0f32;
        let cp = codes.as_ptr();
        let xp = qx.as_ptr();
        for (b, &scale) in scales.iter().enumerate() {
            let lo = b * block;
            let hi = (lo + block).min(in_dim);
            if lo >= hi {
                break;
            }
            let mut sum_v = _mm256_setzero_si256();
            let mut k = lo;
            while k + 16 <= hi {
                let w16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(cp.add(k) as *const __m128i));
                let x16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(k) as *const __m128i));
                sum_v = _mm256_add_epi32(sum_v, _mm256_madd_epi16(w16, x16));
                k += 16;
            }
            let mut sum = hsum256_epi32(sum_v);
            while k < hi {
                sum += *cp.add(k) as i32 * *xp.add(k) as i32;
                k += 1;
            }
            acc += scale * sum as f32;
        }
        acc
    }

    #[target_feature(enable = "avx2")]
    pub(in super::super) unsafe fn q8_row_asym_avx2(
        codes: &[i8],
        fold_scale: &[f32],
        fold_mid: &[f32],
        qx: &[i8],
        in_dim: usize,
        block: usize,
    ) -> f32 {
        let mut acc = 0.0f32;
        let cp = codes.as_ptr();
        let xp = qx.as_ptr();
        let ones = _mm256_set1_epi16(1);
        for (b, (&s, &m)) in fold_scale.iter().zip(fold_mid).enumerate() {
            let lo = b * block;
            let hi = (lo + block).min(in_dim);
            if lo >= hi {
                break;
            }
            let mut dot_v = _mm256_setzero_si256();
            let mut wsum_v = _mm256_setzero_si256();
            let mut k = lo;
            while k + 16 <= hi {
                let w16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(cp.add(k) as *const __m128i));
                let x16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(k) as *const __m128i));
                dot_v = _mm256_add_epi32(dot_v, _mm256_madd_epi16(w16, x16));
                wsum_v = _mm256_add_epi32(wsum_v, _mm256_madd_epi16(w16, ones));
                k += 16;
            }
            let mut dot = hsum256_epi32(dot_v);
            let mut wsum = hsum256_epi32(wsum_v);
            while k < hi {
                let c = *cp.add(k) as i32;
                dot += c * *xp.add(k) as i32;
                wsum += c;
                k += 1;
            }
            acc += s * dot as f32 + m * wsum as f32;
        }
        acc
    }

    #[target_feature(enable = "avx2")]
    pub(in super::super) unsafe fn q8xq8_project_rows_many_avx2(
        codes: &[i8],
        wscales: &[f32],
        wblock: usize,
        xs: &[&[f32]],
        out: &mut [f32],
        n: usize,
        geo: Geometry,
    ) {
        let rows = out.len() / n;
        let in_dim = xs[0].len();
        let ablock = geo.ablock; // 16
        let per_weight = wblock / ablock;
        let per_row = in_dim.div_ceil(wblock);
        let n_ablocks = in_dim / ablock;

        // Quantize all `n` activations once up front (each independently from its own block stats).
        let mut qxs: Vec<Vec<i8>> = Vec::with_capacity(n);
        let mut ascales: Vec<Vec<f32>> = Vec::with_capacity(n);
        let mut amids: Vec<Vec<f32>> = Vec::with_capacity(if geo.asym { n } else { 0 });
        for x in xs.iter().take(n) {
            if geo.asym {
                let (c, s, m) = quantise_activation_asymmetric(x, ablock);
                qxs.push(c);
                ascales.push(s);
                amids.push(m);
            } else {
                let (c, s) = quantise_activation_blocked(x, ablock);
                qxs.push(c);
                ascales.push(s);
            }
        }
        let ones = _mm256_set1_epi16(1);

        for r0 in (0..rows).step_by(ROW_TILE) {
            let r_end = (r0 + ROW_TILE).min(rows);
            for t0 in (0..n).step_by(TOK_TILE) {
                let t_end = (t0 + TOK_TILE).min(n);
                for r in r0..r_end {
                    let cp = codes.as_ptr().add(r * in_dim);
                    let wsp = wscales.as_ptr().add(r * per_row);
                    let row_out = out.as_mut_ptr().add(r * n);
                    let mut t = t0;
                    while t + 8 <= t_end {
                        let qps = [
                            qxs[t].as_ptr(),
                            qxs[t + 1].as_ptr(),
                            qxs[t + 2].as_ptr(),
                            qxs[t + 3].as_ptr(),
                            qxs[t + 4].as_ptr(),
                            qxs[t + 5].as_ptr(),
                            qxs[t + 6].as_ptr(),
                            qxs[t + 7].as_ptr(),
                        ];
                        let sps = [
                            ascales[t].as_ptr(),
                            ascales[t + 1].as_ptr(),
                            ascales[t + 2].as_ptr(),
                            ascales[t + 3].as_ptr(),
                            ascales[t + 4].as_ptr(),
                            ascales[t + 5].as_ptr(),
                            ascales[t + 6].as_ptr(),
                            ascales[t + 7].as_ptr(),
                        ];
                        let mut acc = [0.0f32; 8];
                        if geo.asym {
                            let mps = [
                                amids[t].as_ptr(),
                                amids[t + 1].as_ptr(),
                                amids[t + 2].as_ptr(),
                                amids[t + 3].as_ptr(),
                                amids[t + 4].as_ptr(),
                                amids[t + 5].as_ptr(),
                                amids[t + 6].as_ptr(),
                                amids[t + 7].as_ptr(),
                            ];
                            for b in 0..n_ablocks {
                                let lo = b * 16;
                                let ws = *wsp.add(b / per_weight);
                                let w16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                    cp.add(lo) as *const __m128i
                                ));
                                let wsum = hsum256_epi32(_mm256_madd_epi16(w16, ones)) as f32;
                                for j in 0..8 {
                                    let x16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                        qps[j].add(lo) as *const __m128i
                                    ));
                                    let dot = hsum256_epi32(_mm256_madd_epi16(w16, x16)) as f32;
                                    let fs = ws * *sps[j].add(b);
                                    let fm = ws * *mps[j].add(b);
                                    acc[j] += fs * dot + fm * wsum;
                                }
                            }
                        } else {
                            for b in 0..n_ablocks {
                                let lo = b * 16;
                                let ws = *wsp.add(b / per_weight);
                                let w16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                    cp.add(lo) as *const __m128i
                                ));
                                for j in 0..8 {
                                    let x16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                        qps[j].add(lo) as *const __m128i
                                    ));
                                    let dot = hsum256_epi32(_mm256_madd_epi16(w16, x16)) as f32;
                                    let fs = ws * *sps[j].add(b);
                                    acc[j] += fs * dot;
                                }
                            }
                        }
                        for (j, &v) in acc.iter().enumerate() {
                            *row_out.add(t + j) = v;
                        }
                        t += 8;
                    }
                    while t < t_end {
                        let qp = qxs[t].as_ptr();
                        let sp = ascales[t].as_ptr();
                        let mut acc = 0.0f32;
                        if geo.asym {
                            let mp = amids[t].as_ptr();
                            for b in 0..n_ablocks {
                                let lo = b * 16;
                                let ws = *wsp.add(b / per_weight);
                                let w16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                    cp.add(lo) as *const __m128i
                                ));
                                let x16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                    qp.add(lo) as *const __m128i
                                ));
                                let dot = hsum256_epi32(_mm256_madd_epi16(w16, x16)) as f32;
                                let wsum = hsum256_epi32(_mm256_madd_epi16(w16, ones)) as f32;
                                acc += (ws * *sp.add(b)) * dot + (ws * *mp.add(b)) * wsum;
                            }
                        } else {
                            for b in 0..n_ablocks {
                                let lo = b * 16;
                                let ws = *wsp.add(b / per_weight);
                                let w16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                    cp.add(lo) as *const __m128i
                                ));
                                let x16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                                    qp.add(lo) as *const __m128i
                                ));
                                let dot = hsum256_epi32(_mm256_madd_epi16(w16, x16)) as f32;
                                acc += (ws * *sp.add(b)) * dot;
                            }
                        }
                        *row_out.add(t) = acc;
                        t += 1;
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
use x86::{
    bf16_project_rows_avx2, bf16_project_rows_many_avx2, q8_project_rows_avx2,
    q8_project_rows_many_avx2,
};

#[cfg(target_arch = "x86_64")]
pub(super) use x86::{q8_row_asym_avx2, q8_row_sym_avx2, q8xq8_project_rows_many_avx2};
