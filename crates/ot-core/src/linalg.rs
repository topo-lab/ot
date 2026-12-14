//! Dense matrix products: the Gromov–Wasserstein gradient's, and the f32
//! product behind the npm package's `GpuMatmul` at sizes too small to repay a
//! GPU round trip ([`matmul_f32`]).
//!
//! `C = A·B` with row-major `A` (n×k), `B` (k×m). The product is blocked for
//! registers: a 2×16 tile of `C` lives in 32 accumulators (16 f64x2 registers
//! on wasm `simd128`) while `k` runs, and the 16-column panel of `B` is copied
//! once into contiguous memory so the inner loop streams it. Every entry is
//! accumulated in increasing `k` starting from zero, exactly like the naive
//! triple loop, so the result is bit-identical to it (and to itself on every
//! target); the speed comes from register reuse, not from reassociation.
//! Measured on 256×256 in Node 24 on an Apple M2 Ultra: 24.6 GFLOP/s in
//! wasm against 9 for the row-axpy loop (2026-10-05, the wasm of 147b767);
//! the f32 variant (twice the lanes) 41–47 GFLOP/s from n = 32 up when 16
//! divides `m` (2026-10-06, the wasm of eeae969).
//!
//! Columns past the last full panel (all of them when m < 16): in f64 the
//! row-axpy loop, in the same k order. In f32 (the `GpuMatmul` path), with 8
//! rows or more, register tiles on a zero-padded copy of the remaining
//! columns, of which only the real columns are stored: 2×16 tiles for more
//! than 8 columns, 8×4 tiles on a k×4 panel for at most 4 columns after a
//! full panel, and 4×8 tiles on an 8-wide panel for m ≤ 8 and for 5 to 8
//! columns after a full panel. Each stored entry is the same sum in the same
//! order, so the bits do not change. These tiles live in their own function
//! (`rest_f32`, not inlined), so the full panels compile as before. Fewer
//! than 8 rows keep the row-axpy loop: there, copying the panel costs more
//! than the tiles save.
//!
//! Measured on 2026-11-27 on an Apple M2 Ultra (24 cores, 1-minute load
//! average 13 to 18), through the `matmul_f32` export with its copies,
//! A/B interleaved against the same build with the row-axpy loop for every
//! remainder (wasm of 5df9588, rustc 1.98.1, wasm-opt 123), in Node v24.4.0
//! and in Chromium 156.0.8078.4 (Playwright, headless). Speed-ups, Node /
//! Chromium: n = k = m = 100, 127, 150, 180: 1.58 / 1.57, 1.74 / 1.68,
//! 1.42 / 1.40, 1.38 / 1.37; 180×180 times 180×m for m = 17 to 31: 3.2 to
//! 3.7 / 3.1 to 3.6; m < 16 with n ≥ 64: 2.9 to 6.3 / 2.8 to 6.2; n = k = m
//! = 8, 12, 15: 1.19 / 1.07, 1.39 / 1.27, 1.74 / 1.56; 8 or 9 rows: 1.17 to
//! 2.29 / 1.06 to 2.67. When 16 divides m the two builds were within 3% of
//! each other in both directions (run-to-run noise). Below 8 rows, where
//! both run the row-axpy loop, 0.95 to 1.27 (the loop now compiles in its
//! own function); the readings under 1 were within the noise when re-run.
//! Measured and left out: 4×8 tiles for 9 to 15 columns (the 2×16 tiles on
//! the padded panel were faster, 3.8 against 2.9 times the row-axpy loop at
//! 64×64 times 64×12 in Node), the k×4 panels for 5 to 8 columns (1.20
//! against 1.75 at 8×64 times 64×24), and the tiles below 8 rows (0.34
//! times the row-axpy loop at 1×180 times 180×4, 0.97 at 6×64 times 64×17).

use crate::OtError;

/// `c = a · b` (`a` n×k, `b` k×m, `c` n×m, row-major) for one float type,
/// with `$mr × $nr` register tiles. Measured in wasm on 256³ (f64 / f32;
/// Node 24 on an Apple M2 Ultra, 2026-10-05 and 2026-10-06, the wasm of
/// 147b767 and eeae969): 2×16 24.6 / 45.7 GFLOP/s, 3×16 – / 45.7, 4×8 23.2 /
/// 41.1, 6×8 23.1 / 41.0, 4×12 23.3 / 34.7, 4×16 11.5 / 17.6, 8×8 9.4 / 15.0
/// (the last two spill their accumulators).
macro_rules! matmul_impl {
    ($name:ident, $tile:ident, $t:ty, $mr:expr, $nr:expr, $rest:ident) => {
        pub(crate) fn $name(a: &[$t], b: &[$t], c: &mut [$t], n: usize, k: usize, m: usize) {
            const MR: usize = $mr;
            const NR: usize = $nr;
            let (a, b, c) = (&a[..n * k], &b[..k * m], &mut c[..n * m]);
            let m_full = m - m % NR;
            let n_full = n - n % MR;
            let mut panel = memory_phase::capacity_repeat!([0.0 as $t; NR], k, (k) as u64);
            for j0 in (0..m_full).step_by(NR) {
                for (p, brow) in panel.iter_mut().zip(b.chunks_exact(m)) {
                    p.copy_from_slice(&brow[j0..j0 + NR]);
                }
                for i0 in (0..n_full).step_by(MR) {
                    $tile::<MR>(a, &panel, c, i0, j0, k, m);
                }
                for i0 in n_full..n {
                    $tile::<1>(a, &panel, c, i0, j0, k, m);
                }
            }
            // Columns past the last full panel (all of them when m < NR).
            if m_full < m {
                $rest(a, b, c, n, k, m, m_full, &mut panel);
            }
        }

        /// `C[i0..i0+R][j0..j0+NR] = Σ_k A[i0+r][k] · panel[k]`.
        #[inline(always)]
        fn $tile<const R: usize>(
            a: &[$t],
            panel: &[[$t; $nr]],
            c: &mut [$t],
            i0: usize,
            j0: usize,
            k: usize,
            m: usize,
        ) {
            const NR: usize = $nr;
            let rows: [&[$t]; R] = core::array::from_fn(|r| &a[(i0 + r) * k..(i0 + r + 1) * k]);
            let mut acc = [[0.0 as $t; NR]; R];
            for (kk, bk) in panel.iter().enumerate() {
                for r in 0..R {
                    let x = rows[r][kk];
                    for q in 0..NR {
                        acc[r][q] += x * bk[q];
                    }
                }
            }
            for r in 0..R {
                c[(i0 + r) * m + j0..(i0 + r) * m + j0 + NR].copy_from_slice(&acc[r]);
            }
        }
    };
}

/// Columns `m_full..m` of `c = a · b` by plain row-axpy in the same k order.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn row_axpy<T>(
    a: &[T],
    b: &[T],
    c: &mut [T],
    n: usize,
    k: usize,
    m: usize,
    m_full: usize,
    _panel: &mut [[T; 16]],
) where
    T: Copy + Default + core::ops::AddAssign + core::ops::Mul<Output = T>,
{
    for i in 0..n {
        let out = &mut c[i * m + m_full..(i + 1) * m];
        for x in out.iter_mut() {
            *x = T::default();
        }
        for (&aik, brow) in a[i * k..(i + 1) * k].iter().zip(b.chunks_exact(m)) {
            for (o, &bv) in out.iter_mut().zip(&brow[m_full..]) {
                *o += aik * bv;
            }
        }
    }
}

matmul_impl!(matmul, tile, f64, 2, 16, row_axpy);
matmul_impl!(matmul_f32_into, tile_f32, f32, 2, 16, rest_f32);

/// f32 columns `m_full..m` of `c = a · b`, past the last full 16-column
/// panel (all of them when m < 16); `panel` is the k×16 panel buffer, free
/// to overwrite. Every entry is summed in increasing `k` from zero, as in
/// the tiles, so the result is the row-axpy loop's bit for bit. Fewer than
/// 8 rows keep the row-axpy loop: copying a panel does not pay there.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn rest_f32(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    n: usize,
    k: usize,
    m: usize,
    m_full: usize,
    panel: &mut [[f32; 16]],
) {
    let w = m - m_full;
    if n < 8 {
        row_axpy(a, b, c, n, k, m, m_full, panel);
    } else if w > 8 {
        // 2×16 tiles on a zero-padded 16-wide panel.
        fill_panel::<16>(panel, b, m, m_full, w);
        let n2 = n - n % 2;
        for i0 in (0..n2).step_by(2) {
            store::<2, 16>(&acc_f32::<2, 16>(a, panel, i0, k), c, i0, m_full, m, w);
        }
        for i0 in n2..n {
            store::<1, 16>(&acc_f32::<1, 16>(a, panel, i0, k), c, i0, m_full, m, w);
        }
    } else if w <= 4 && m_full > 0 {
        // 8×4 tiles on a zero-padded k×4 panel.
        fill_panel::<4>(panel, b, m, m_full, w);
        let n8 = n - n % 8;
        for i0 in (0..n8).step_by(8) {
            store::<8, 4>(&acc_f32::<8, 4>(a, panel, i0, k), c, i0, m_full, m, w);
        }
        for i0 in n8..n {
            store::<1, 4>(&acc_f32::<1, 4>(a, panel, i0, k), c, i0, m_full, m, w);
        }
    } else {
        // 4×8 tiles on a zero-padded 8-wide panel (m ≤ 8, or 5 to 8
        // columns past the full panels).
        fill_panel::<8>(panel, b, m, m_full, w);
        let n4 = n - n % 4;
        for i0 in (0..n4).step_by(4) {
            store::<4, 8>(&acc_f32::<4, 8>(a, panel, i0, k), c, i0, m_full, m, w);
        }
        for i0 in n4..n {
            store::<1, 8>(&acc_f32::<1, 8>(a, panel, i0, k), c, i0, m_full, m, w);
        }
    }
}

/// `panel[kk][..w] = B[kk][j0..j0 + w]`, zeros up to `NR`.
#[inline(always)]
fn fill_panel<const NR: usize>(panel: &mut [[f32; 16]], b: &[f32], m: usize, j0: usize, w: usize) {
    for (p, brow) in panel.iter_mut().zip(b.chunks_exact(m)) {
        p[..w].copy_from_slice(&brow[j0..j0 + w]);
        p[w..NR].fill(0.0);
    }
}

/// `Σ_k A[i0+r][k] · panel[k][q]` for `r < R`, `q < NR`, in increasing `k`.
#[inline(always)]
fn acc_f32<const R: usize, const NR: usize>(
    a: &[f32],
    panel: &[[f32; 16]],
    i0: usize,
    k: usize,
) -> [[f32; NR]; R] {
    let rows: [&[f32]; R] = core::array::from_fn(|r| &a[(i0 + r) * k..(i0 + r + 1) * k]);
    let mut acc = [[0.0f32; NR]; R];
    for (kk, bk) in panel.iter().enumerate() {
        for r in 0..R {
            let x = rows[r][kk];
            for q in 0..NR {
                acc[r][q] += x * bk[q];
            }
        }
    }
    acc
}

/// `C[i0+r][j0..j0 + w] = acc[r][..w]`.
#[inline(always)]
fn store<const R: usize, const NR: usize>(
    acc: &[[f32; NR]; R],
    c: &mut [f32],
    i0: usize,
    j0: usize,
    m: usize,
    w: usize,
) {
    for r in 0..R {
        c[(i0 + r) * m + j0..(i0 + r) * m + j0 + w].copy_from_slice(&acc[r][..w]);
    }
}

/// `A · B` in f32 for row-major `a` (`n×k`) and `b` (`k×m`), as a new `n×m`
/// row-major vector. The register-tiled kernel of the module documentation:
/// each entry is summed in increasing `k` from zero with separate multiplies
/// and adds, so the result is bit-identical to the naive triple loop in f32.
/// Errors: a zero dimension, or a slice whose length is not `n·k` (`a`) or
/// `k·m` (`b`).
pub fn matmul_f32(a: &[f32], b: &[f32], n: usize, k: usize, m: usize) -> Result<Vec<f32>, OtError> {
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(16);
    if n == 0 || k == 0 || m == 0 {
        return Err(OtError::Empty("matrix"));
    }
    for (x, rows, cols, what) in [(a, n, k, "a"), (b, k, m, "b")] {
        if rows.checked_mul(cols) != Some(x.len()) {
            return Err(OtError::Shape {
                expected: crate::util::matrix_len(rows, cols),
                got: x.len(),
                what,
            });
        }
    }
    // n · m in u64: on wasm32 a product of 2³² or more is refused as too
    // large to allocate, where `n * m` in a 32-bit usize would wrap
    let len = crate::util::matrix_len(n, m);
    let mut c =
        memory_phase::capacity_repeat!(0.0, usize::try_from(len).unwrap_or(usize::MAX), len);
    matmul_f32_into(a, b, &mut c, n, k, m);
    Ok(c)
}

/// `bᵀ` of a row-major n×m matrix (m×n).
pub(crate) fn transpose(b: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut t = memory_phase::capacity_repeat!(0.0, n * m, (n) as u64 * (m) as u64);
    for i in 0..n {
        for j in 0..m {
            t[j * n + i] = b[i * m + j];
        }
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_is_bit_identical_to_the_naive_loop() {
        let mut s: u64 = 0x2545F4914F6CDD1D;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for &(n, k, m) in &[
            (1, 1, 1),
            (3, 5, 7),
            (4, 8, 8),
            (9, 13, 17),
            (16, 3, 24),
            (5, 0, 9),
            (7, 6, 33),
        ] {
            let a: Vec<f64> = (0..n * k).map(|_| next()).collect();
            let b: Vec<f64> = (0..k * m).map(|_| next()).collect();
            let mut c = vec![f64::NAN; n * m];
            matmul(&a, &b, &mut c, n, k, m);
            for i in 0..n {
                for j in 0..m {
                    let mut x = 0.0;
                    for kk in 0..k {
                        x += a[i * k + kk] * b[kk * m + j];
                    }
                    assert_eq!(
                        c[i * m + j].to_bits(),
                        x.to_bits(),
                        "({n},{k},{m}) at ({i},{j})"
                    );
                }
            }
        }
        for &(n, k, m) in &[
            (1, 1, 1),
            (3, 5, 7),
            (4, 8, 16),
            (9, 13, 37),
            (5, 0, 9),
            (8, 8, 8),
        ] {
            let a: Vec<f32> = (0..n * k).map(|_| next() as f32).collect();
            let b: Vec<f32> = (0..k * m).map(|_| next() as f32).collect();
            let mut c = vec![f32::NAN; n * m];
            matmul_f32_into(&a, &b, &mut c, n, k, m);
            for i in 0..n {
                for j in 0..m {
                    let mut x = 0.0f32;
                    for kk in 0..k {
                        x += a[i * k + kk] * b[kk * m + j];
                    }
                    assert_eq!(
                        c[i * m + j].to_bits(),
                        x.to_bits(),
                        "f32 ({n},{k},{m}) at ({i},{j})"
                    );
                }
            }
        }
        assert_eq!(
            transpose(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
    }

    #[test]
    fn public_f32_product_checks_its_input() {
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2×3
        let b = [1.0f32, 0.5, -1.0, 2.0, 0.0, 1.0]; // 3×2
        assert_eq!(
            matmul_f32(&a, &b, 2, 3, 2).unwrap(),
            vec![-1.0, 7.5, -1.0, 18.0]
        );
        assert_eq!(matmul_f32(&a, &b, 2, 0, 2), Err(OtError::Empty("matrix")));
        assert_eq!(
            matmul_f32(&a[..5], &b, 2, 3, 2),
            Err(OtError::Shape {
                expected: 6,
                got: 5,
                what: "a"
            })
        );
        assert_eq!(
            matmul_f32(&a, &b, 2, 3, 3),
            Err(OtError::Shape {
                expected: 9,
                got: 6,
                what: "b"
            })
        );
        assert_eq!(
            matmul_f32(&a, &b, usize::MAX, 3, 2),
            Err(OtError::Shape {
                expected: crate::util::matrix_len(usize::MAX, 3),
                got: 6,
                what: "a"
            })
        );
    }

    /// The f32 kernel before the remainder kernels (2×16 tiles on full
    /// panels, row-axpy past them), kept as the oracle of
    /// `f32_kernels_are_bit_identical_to_the_previous_kernel`.
    fn previous_f32(a: &[f32], b: &[f32], c: &mut [f32], n: usize, k: usize, m: usize) {
        const NR: usize = 16;
        let m_full = m - m % NR;
        let n_full = n - n % 2;
        let mut panel = vec![[0.0f32; NR]; k];
        let tile = |rows: usize, i0: usize, j0: usize, panel: &[[f32; NR]], c: &mut [f32]| {
            let mut acc = [[0.0f32; NR]; 2];
            for (kk, bk) in panel.iter().enumerate() {
                for r in 0..rows {
                    let x = a[(i0 + r) * k + kk];
                    for q in 0..NR {
                        acc[r][q] += x * bk[q];
                    }
                }
            }
            for r in 0..rows {
                c[(i0 + r) * m + j0..(i0 + r) * m + j0 + NR].copy_from_slice(&acc[r]);
            }
        };
        for j0 in (0..m_full).step_by(NR) {
            for (p, brow) in panel.iter_mut().zip(b.chunks_exact(m)) {
                p.copy_from_slice(&brow[j0..j0 + NR]);
            }
            for i0 in (0..n_full).step_by(2) {
                tile(2, i0, j0, &panel, c);
            }
            for i0 in n_full..n {
                tile(1, i0, j0, &panel, c);
            }
        }
        if m_full < m {
            for i in 0..n {
                let out = &mut c[i * m + m_full..(i + 1) * m];
                out.fill(0.0);
                for (&aik, brow) in a[i * k..(i + 1) * k].iter().zip(b.chunks_exact(m)) {
                    for (o, &bv) in out.iter_mut().zip(&brow[m_full..]) {
                        *o += aik * bv;
                    }
                }
            }
        }
    }

    /// Random f32 entries of mixed sign and scale (|x| from 2^-30 to 2^30),
    /// with exact zeros, negative zeros and subnormals among them.
    fn entries(len: usize, s: &mut u64) -> Vec<f32> {
        (0..len)
            .map(|_| {
                *s ^= *s << 13;
                *s ^= *s >> 7;
                *s ^= *s << 17;
                let r = *s >> 11;
                match r % 64 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => {
                        f32::from_bits((r >> 8) as u32 & 0x007f_ffff)
                            * if r & 64 == 0 { 1.0 } else { -1.0 }
                    }
                    _ => {
                        let mantissa = (r >> 8) as u32 & 0x007f_ffff;
                        let exponent = 97 + ((r >> 40) % 61) as u32;
                        f32::from_bits((((r >> 39) & 1) as u32) << 31 | exponent << 23 | mantissa)
                    }
                }
            })
            .collect()
    }

    /// Every remainder class of m modulo 16, 8 and 4, m < 16, odd sizes and
    /// 1, with n and k from 1 to 300: the kernels give the previous kernel's
    /// bits (the same products, summed in the same order), and so the naive
    /// loop's. The random entries stay below 2^31 in magnitude, so with k ≤
    /// 300 no product or sum overflows there; infinities, NaN and overflow
    /// are in `f32_kernels_agree_on_infinities_nan_and_overflow`.
    #[test]
    fn f32_kernels_are_bit_identical_to_the_previous_kernel() {
        let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
        let sizes = [
            1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 31, 33, 64, 100, 129, 257, 300,
        ];
        let mut shapes = Vec::new();
        for m in 1..=300 {
            // every m, with an n and a k that cycle through the sizes
            shapes.push((sizes[m % sizes.len()], sizes[(3 * m + 1) % sizes.len()], m));
            shapes.push((sizes[(m / 3) % sizes.len()], sizes[(m / 7) % 9], m));
        }
        for n in 1..=24 {
            for m in 1..=40 {
                shapes.push((n, 1 + (n * m) % 23, m));
            }
        }
        for _ in 0..200 {
            let mut pick = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                1 + (s >> 20) as usize % 300
            };
            shapes.push((pick(), pick(), pick()));
        }
        for &(n, k, m) in &shapes {
            let a = entries(n * k, &mut s);
            let b = entries(k * m, &mut s);
            let mut got = vec![f32::NAN; n * m];
            let mut want = vec![f32::NAN; n * m];
            matmul_f32_into(&a, &b, &mut got, n, k, m);
            previous_f32(&a, &b, &mut want, n, k, m);
            for (at, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "({n},{k},{m}) at {at}: {g} vs {w}"
                );
            }
        }
        // the naive loop on a sample of the shapes
        for &(n, k, m) in shapes.iter().step_by(17) {
            let a = entries(n * k, &mut s);
            let b = entries(k * m, &mut s);
            let mut got = vec![f32::NAN; n * m];
            matmul_f32_into(&a, &b, &mut got, n, k, m);
            for i in 0..n {
                for j in 0..m {
                    let mut x = 0.0f32;
                    for kk in 0..k {
                        x += a[i * k + kk] * b[kk * m + j];
                    }
                    assert_eq!(
                        got[i * m + j].to_bits(),
                        x.to_bits(),
                        "naive ({n},{k},{m}) at ({i},{j})"
                    );
                }
            }
        }
    }

    fn same_f32(p: f32, q: f32) -> bool {
        p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan())
    }

    #[test]
    fn kernel_comparison_ignores_only_nan_payloads() {
        assert!(same_f32(f32::NAN, f32::from_bits(0x7fc0_1234)));
        assert!(!same_f32(f32::NAN, f32::INFINITY));
        assert!(!same_f32(0., -0.));
    }

    /// Operands with infinities, NaN, f32::MAX and sums that overflow: ±∞ ·
    /// 0 in a real column (and, through the zero padding, in the padded
    /// ones), products past f32::MAX, a sum of finite products past it, NaN
    /// in A's last row and in one of B's columns. Every kernel path: the
    /// row-axpy loop (n < 8), the 2×16 tiles on a padded panel (9 to 15
    /// columns left), the 8×4 tiles (1 to 4 left after a full panel) and the
    /// 4×8 tiles (m ≤ 8, or 5 to 8 left). The results agree with the previous
    /// kernel and the naive loop bit for bit, or are NaN in all three (NaN
    /// payloads are not specified).
    #[test]
    fn f32_kernels_agree_on_infinities_nan_and_overflow() {
        let mut s: u64 = 0x2545_F491_4F6C_DD1D;
        let shapes = [
            (5, 7, 3),
            (2, 1, 1),
            (3, 17, 21),
            (9, 4, 13),
            (33, 5, 47),
            (12, 5, 12),
            (10, 4, 30),
            (9, 4, 17),
            (16, 4, 20),
            (17, 6, 36),
            (9, 4, 5),
            (8, 3, 8),
            (9, 4, 21),
            (16, 7, 24),
            (1, 3, 5),
        ];
        for &(n, k, m) in &shapes {
            let mut a = entries(n * k, &mut s);
            let mut b = entries(k * m, &mut s);
            // +∞ · 0 in column 0 and, in rows 0 and 1, ±∞ times the padding
            a[0] = f32::INFINITY;
            b[0] = 0.0;
            if n > 1 {
                a[k + k - 1] = f32::NEG_INFINITY;
                b[(k - 1) * m + m - 1] = 0.0;
            }
            if n > 3 && m > 1 {
                // f32::MAX times entries up to 2^31: products overflow; and
                // in column 1 sums of f32::MAX / 2 overflow when k ≥ 3
                for kk in 0..k {
                    a[2 * k + kk] = f32::MAX;
                    a[3 * k + kk] = f32::MAX / 2.0;
                    b[kk * m + 1] = 1.0;
                }
            }
            // A NaN in the only row would mask every infinite result.
            if n > 1 {
                a[n * k - 1] = f32::NAN;
            }
            b[(k / 2) * m + m - 1] = f32::NAN;
            b[k * m / 2] = f32::NEG_INFINITY;
            if k * m > 2 {
                b[k * m - 2] = f32::MAX;
            }
            let mut got = vec![0.0f32; n * m];
            let mut want = vec![0.0f32; n * m];
            matmul_f32_into(&a, &b, &mut got, n, k, m);
            previous_f32(&a, &b, &mut want, n, k, m);
            let (mut infinite, mut nan) = (0, 0);
            for i in 0..n {
                for j in 0..m {
                    let mut x = 0.0f32;
                    for kk in 0..k {
                        x += a[i * k + kk] * b[kk * m + j];
                    }
                    let (g, w) = (got[i * m + j], want[i * m + j]);
                    assert!(
                        same_f32(g, w) && same_f32(g, x),
                        "({n},{k},{m}) at ({i},{j}): {g} vs {w} vs naive {x}"
                    );
                    infinite += usize::from(g.is_infinite());
                    nan += usize::from(g.is_nan());
                }
            }
            assert!(
                infinite > 0 && nan > 0,
                "({n},{k},{m}): {infinite} infinite, {nan} NaN"
            );
        }
    }
}
