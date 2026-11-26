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
//! Measured on 256×256: 24.6 GFLOP/s in wasm against 9 for the row-axpy
//! loop; the f32 variant (twice the lanes) 41–47 GFLOP/s from n = 32 up when
//! 16 divides `m` (Node 24, M2 Ultra). Columns past the last full panel use
//! the row-axpy loop: 3 GFLOP/s at n = 8, 10–26 at n = 24–100. Measured
//! alternatives and their cost in shipped wasm: the tiles on a zero-padded
//! last panel (2× at those sizes, +4.8 KB; with the narrower store in the
//! same function, V8 compiled the full panels 10–20% slower), a k×4
//! zero-padded panel for the remainder (1.7–2× at n = 24–100, not at n = 8,
//! +1.8 KB), and a 4×8 f32 kernel for m < 16 (4× at n = 8, +2.0 KB). The
//! shipped wasm has a 256 KiB budget, so the remainder stays as it is.

use crate::OtError;

/// `c = a · b` (`a` n×k, `b` k×m, `c` n×m, row-major) for one float type,
/// with `$mr × $nr` register tiles. Measured in wasm on 256³ (f64 / f32):
/// 2×16 24.6 / 45.7 GFLOP/s, 3×16 – / 45.7, 4×8 23.2 / 41.1, 6×8 23.1 / 41.0,
/// 4×12 23.3 / 34.7, 4×16 11.5 / 17.6, 8×8 9.4 / 15.0 (the last two spill
/// their accumulators).
macro_rules! matmul_impl {
    ($name:ident, $tile:ident, $t:ty, $mr:expr, $nr:expr) => {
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
            // Columns past the last full panel: plain row-axpy in the same k order.
            if m_full < m {
                for i in 0..n {
                    let out = &mut c[i * m + m_full..(i + 1) * m];
                    for x in out.iter_mut() {
                        *x = 0.0;
                    }
                    for (&aik, brow) in a[i * k..(i + 1) * k].iter().zip(b.chunks_exact(m)) {
                        for (o, &bv) in out.iter_mut().zip(&brow[m_full..]) {
                            *o += aik * bv;
                        }
                    }
                }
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

matmul_impl!(matmul, tile, f64, 2, 16);
matmul_impl!(matmul_f32_into, tile_f32, f32, 2, 16);

/// `A · B` in f32 for row-major `a` (`n×k`) and `b` (`k×m`), as a new `n×m`
/// row-major vector. The register-tiled kernel of the module documentation:
/// each entry is summed in increasing `k` from zero with separate multiplies
/// and adds, so the result is bit-identical to the naive triple loop in f32.
/// Errors: a zero dimension, or a slice whose length is not `n·k` (`a`) or
/// `k·m` (`b`).
pub fn matmul_f32(a: &[f32], b: &[f32], n: usize, k: usize, m: usize) -> Result<Vec<f32>, OtError> {
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(10);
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
}
