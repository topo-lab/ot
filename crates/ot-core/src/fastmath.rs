//! Vectorisable `exp` and lane-wise reductions for the hot loops.
//!
//! Safe Rust only. Every operation is a plain IEEE float op, an integer op on
//! the bit pattern, or a compare-and-select, so LLVM vectorises loops that
//! call these (f64x2 on wasm `simd128`, NEON on aarch64). Rust never
//! contracts `a * b + c` into an FMA, so these functions return the same bits
//! on native targets and in wasm (unlike the platform `exp` and `ln`).
//!
//! **`exp`**: Cody–Waite reduction `x = k ln2 + r`, `|r| ≤ ln2/2`, with `k`
//! from the round-to-nearest shifter `1.5·2^52`; `e^r = 1 + r + r² q(r)` with
//! `q` a degree-9 near-minimax (Chebyshev) fit computed with mpmath at 60
//! digits; `2^k` is assembled in the exponent field (Cody & Waite 1980,
//! *Software Manual for the Elementary Functions*, Ch. 6; Muller 2016,
//! *Elementary Functions*, 3rd ed., §11). Domain: inputs below −708.39 return
//! `0` (results that would be subnormal are flushed), inputs above 709.43
//! return `+∞` (true overflow is at 709.78), `NaN` propagates. Measured error
//! against mpmath: at most 0.96 ulp on [−708, 709].
//!
//! **Reductions** keep 4 or 8 independent partial sums in fixed lanes and
//! combine them in a fixed order. This is what lets the loops vectorise
//! without allowing the compiler to reassociate (which `algebraic_add` would,
//! and which needs Rust 1.98): the summation order is fixed by the source, so
//! it is the same on every target. It differs from a sequential left-to-right
//! sum in the last bits only. In wasm the 8-lane dot product measured
//! 0.20 ns per element against 0.45 for an `algebraic_add` loop, and a
//! fused 4-row kernel sweep 0.268 against 0.282 for the `algebraic_*` 2-row
//! form; only `Σ exp` is slower this way (2.41 against 2.25 ns per element). A map-then-reduce over a buffer is used for
//! `Σ exp`, because a reduction fused with the exp body stays scalar.

/// ln 2 split into a head with 32 significant bits (so `k·LN2_HI` is exact
/// for every `|k| ≤ 1100`) and a tail (fdlibm's `ln2_hi`, `ln2_lo`).
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
/// 1.5·2^52: adding it rounds to an integer held in the low mantissa bits.
const SHIFT: f64 = 6_755_399_441_055_744.0;
const EXP_LO: f64 = -708.39;
const EXP_HI: f64 = 709.43;

/// `q(r)` with `e^r ≈ 1 + r + r² q(r)` on `|r| ≤ ln2/2`, lowest degree first.
const Q: [f64; 10] = [
    0.500_000_000_000_000_1,
    0.166_666_666_666_666_69,
    0.041_666_666_666_624_164,
    0.008_333_333_333_330_065,
    0.001_388_888_891_719_672,
    0.000_198_412_698_630_405_45,
    2.480_152_132_236_869_2e-5,
    2.755_726_848_031_002_4e-6,
    2.762_007_587_998_336_7e-7,
    2.510_037_583_256_123_4e-8,
];

/// The constants of [`ExpK::exp`] as a value.
///
/// [`ExpK::new`] passes them through `black_box` once per call site, outside
/// the hot loop: V8 otherwise re-materialises every `v128.const` inside a
/// vectorised loop (measured 4.3 → 2.3 ns per element). The field-by-field
/// copy matters too: `black_box` returns the struct through a stack slot
/// whose address escaped, and a loop that stores to memory would reload every
/// constant per iteration and stay scalar.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ExpK {
    lo: f64,
    hi: f64,
    log2e: f64,
    shift: f64,
    nshift: f64,
    nln2hi: f64,
    nln2lo: f64,
    one: f64,
    inf: f64,
    bias: u64,
    q: [f64; 10],
}

const EXPK: ExpK = ExpK {
    lo: EXP_LO,
    hi: EXP_HI,
    log2e: std::f64::consts::LOG2_E,
    shift: SHIFT,
    nshift: -SHIFT,
    nln2hi: -LN2_HI,
    nln2lo: -LN2_LO,
    one: 1.0,
    inf: f64::INFINITY,
    bias: 1023 << 52,
    q: Q,
};

impl ExpK {
    /// The constants, hidden from constant folding (call outside hot loops).
    #[inline(always)]
    pub(crate) fn new() -> ExpK {
        let k = std::hint::black_box(EXPK);
        ExpK {
            lo: k.lo,
            hi: k.hi,
            log2e: k.log2e,
            shift: k.shift,
            nshift: k.nshift,
            nln2hi: k.nln2hi,
            nln2lo: k.nln2lo,
            one: k.one,
            inf: k.inf,
            bias: k.bias,
            q: [
                k.q[0], k.q[1], k.q[2], k.q[3], k.q[4], k.q[5], k.q[6], k.q[7], k.q[8], k.q[9],
            ],
        }
    }

    /// [`ExpK::new`], except that `e^x` above the range is `f64::MAX`
    /// instead of `+∞`, so a product with a zero weight stays zero.
    #[inline(always)]
    pub(crate) fn saturating() -> ExpK {
        ExpK {
            inf: f64::MAX,
            ..ExpK::new()
        }
    }

    /// Vectorisable `e^x` (see the module docs for domain and accuracy).
    #[inline(always)]
    pub(crate) fn exp(&self, x: f64) -> f64 {
        let tiny = x < self.lo;
        let huge = x > self.hi;
        let xc = if tiny {
            self.lo
        } else if huge {
            self.hi
        } else {
            x
        };
        // t = k + 1.5·2^52 exactly; kf = k as a float.
        let t = xc * self.log2e + self.shift;
        let kf = t + self.nshift;
        let r = (xc + kf * self.nln2hi) + kf * self.nln2lo;
        let q = &self.q;
        let mut p = q[9];
        p = p * r + q[8];
        p = p * r + q[7];
        p = p * r + q[6];
        p = p * r + q[5];
        p = p * r + q[4];
        p = p * r + q[3];
        p = p * r + q[2];
        p = p * r + q[1];
        p = p * r + q[0];
        let y = self.one + (r + (r * r) * p);
        // The low 12 bits of t's pattern hold k mod 4096 (bits(SHIFT) has
        // zeros there); shifted to the top and biased they are the exponent
        // field of 2^k, valid because the clamp keeps k in [−1022, 1023].
        let scale = f64::from_bits((t.to_bits() << 52).wrapping_add(self.bias));
        let y = y * scale;
        if tiny {
            0.0
        } else if huge {
            self.inf
        } else {
            y
        }
    }
}

/// `max_j v_j` with four lanes; `−∞` for an empty slice. NaN entries are
/// ignored (a comparison with NaN is false).
#[inline]
pub(crate) fn max(v: &[f64]) -> f64 {
    let mut m = [f64::NEG_INFINITY; 4];
    let c = v.chunks_exact(4);
    let rem = c.remainder();
    for ch in c {
        for l in 0..4 {
            m[l] = if ch[l] > m[l] { ch[l] } else { m[l] };
        }
    }
    let mut mx = if m[1] > m[0] { m[1] } else { m[0] };
    let m23 = if m[3] > m[2] { m[3] } else { m[2] };
    mx = if m23 > mx { m23 } else { mx };
    for &x in rem {
        if x > mx {
            mx = x;
        }
    }
    mx
}

/// `Σ_j v_j` with four lanes.
#[inline]
pub(crate) fn sum(v: &[f64]) -> f64 {
    let mut s = [0.0f64; 4];
    let c = v.chunks_exact(4);
    let rem = c.remainder();
    for ch in c {
        for l in 0..4 {
            s[l] += ch[l];
        }
    }
    let mut t = (s[0] + s[1]) + (s[2] + s[3]);
    for &x in rem {
        t += x;
    }
    t
}

/// `Σ_j a_j b_j` over `a.len()` entries with eight lanes (four f64x2
/// accumulators hide the add latency).
#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let b = &b[..a.len()];
    let mut s = [0.0f64; 8];
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (x, y) in (&mut ca).zip(&mut cb) {
        for l in 0..8 {
            s[l] += x[l] * y[l];
        }
    }
    let mut t = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for (&x, &y) in ca.remainder().iter().zip(cb.remainder()) {
        t += x * y;
    }
    t
}

/// Log-sum-exp of `v`, overwriting `v` with `exp(v_j − max v)`; `−∞` when
/// every entry is `−∞` or `v` is empty.
#[inline]
pub(crate) fn logsumexp_in_place(v: &mut [f64]) -> f64 {
    let mx = max(v);
    if mx == f64::NEG_INFINITY {
        return mx;
    }
    let k = ExpK::new();
    for x in v.iter_mut() {
        *x = k.exp(*x - mx);
    }
    mx + sum(v).ln()
}

/// `out_j = w_j − c_j·inv` for `j < out.len()`; returns `max_j out_j`.
#[inline]
pub(crate) fn affine_max(out: &mut [f64], w: &[f64], c: &[f64], inv: f64) -> f64 {
    let n = out.len();
    let (w, c) = (&w[..n], &c[..n]);
    for ((o, &ww), &cc) in out.iter_mut().zip(w).zip(c) {
        *o = ww - cc * inv;
    }
    max(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ulp distance between two finite values of equal sign.
    fn ulps(a: f64, b: f64) -> u64 {
        (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs()
    }

    #[test]
    fn exp_is_within_two_ulps_of_libm_and_handles_the_domain_edges() {
        let k = ExpK::new();
        let mut worst = 0;
        let mut x = -708.0;
        while x < 709.0 {
            worst = worst.max(ulps(k.exp(x), x.exp()));
            x += 0.000_731;
        }
        // libm itself is within 0.5 ulp, ours within 0.96 ulp of the truth.
        assert!(worst <= 2, "worst {worst} ulps");
        assert_eq!(k.exp(0.0), 1.0);
        assert_eq!(k.exp(f64::NEG_INFINITY), 0.0);
        assert_eq!(k.exp(-708.5), 0.0);
        assert_eq!(k.exp(709.5), f64::INFINITY);
        assert_eq!(k.exp(f64::INFINITY), f64::INFINITY);
        assert!(k.exp(f64::NAN).is_nan());
        // the clamp boundaries themselves are finite, normal results
        assert!(k.exp(EXP_LO) >= f64::MIN_POSITIVE);
        assert!(k.exp(EXP_HI).is_finite());
    }

    #[test]
    fn reductions_match_sequential_sums() {
        for n in [0usize, 1, 3, 4, 7, 8, 9, 31, 64, 100] {
            let v: Vec<f64> = (0..n).map(|i| ((i * 37) % 11) as f64 - 4.5).collect();
            let w: Vec<f64> = (0..n).map(|i| ((i * 13) % 7) as f64 * 0.25).collect();
            let seq_sum: f64 = v.iter().sum();
            let seq_dot: f64 = v.iter().zip(&w).map(|(x, y)| x * y).sum();
            // small integers and quarters: every partial sum is exact
            assert_eq!(sum(&v), seq_sum);
            assert_eq!(dot(&v, &w), seq_dot);
            let seq_max = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            assert_eq!(max(&v), seq_max);
        }
        // NaN entries are skipped by max, in the lanes and in the remainder
        assert_eq!(max(&[f64::NAN, 1.0, 2.0, f64::NAN, 3.0]), 3.0);
        assert_eq!(max(&[1.0, 5.0, 2.0, 3.0, 4.0, 0.0, 9.0, 1.0]), 9.0);
        assert_eq!(max(&[1.0, 2.0, 7.0, 3.0]), 7.0);
    }

    #[test]
    fn logsumexp_and_affine_max() {
        assert_eq!(logsumexp_in_place(&mut []), f64::NEG_INFINITY);
        assert_eq!(
            logsumexp_in_place(&mut [f64::NEG_INFINITY; 3]),
            f64::NEG_INFINITY
        );
        assert!((logsumexp_in_place(&mut [0.0, 0.0]) - 2f64.ln()).abs() < 1e-15);
        let big = logsumexp_in_place(&mut [1000.0, 1000.0, f64::NEG_INFINITY]);
        assert!((big - (1000.0 + 2f64.ln())).abs() < 1e-12);
        let mut out = [0.0; 5];
        let m = affine_max(&mut out, &[1.0; 5], &[0.0, 1.0, 2.0, 3.0, -4.0], 0.5);
        assert_eq!(out, [1.0, 0.5, 0.0, -0.5, 3.0]);
        assert_eq!(m, 3.0);
    }
}
