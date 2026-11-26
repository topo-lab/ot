//! Reproducible random unit directions on the sphere `S^(d−1)`: the
//! projections of the sliced Wasserstein distance
//! ([`crate::one_d::sliced_wasserstein`]).
//!
//! **Generator.** xoshiro128** (Blackman & Vigna 2021, *Scrambled linear
//! pseudorandom number generators*, ACM TOMS 47(4):36), 32-bit outputs,
//! seeded by four steps of splitmix32 (Steele, Lea & Flood 2014's SplitMix
//! with the 32-bit MurmurHash3 finaliser: increment `0x9e3779b9`,
//! multipliers `0x85ebca6b` and `0xc2b2ae35`, shifts 16, 13, 16). The
//! finaliser is a bijection of 32-bit words that maps only 0 to 0, and the
//! four words it is applied to are distinct, so at most one state word is
//! zero and the state is never the zero state (which xoshiro never leaves).
//! The TypeScript generator replaced a zero state by `s₀ = 1`, a branch no
//! seed reaches; it is not kept.
//!
//! **Uniform pairs.** An output read as a signed 32-bit integer `r`
//! (`−2³¹ ≤ r < 2³¹`) gives `r · 2⁻³¹ ∈ [−1, 1)`, exactly. Pairs `(x, y)` are
//! redrawn until `0 < q = x² + y² < 1`: a uniform point of the unit disc.
//!
//! **Directions.** d = 1: `±1` by the sign of `x`. d = 2: `(x, y) / √q`.
//! d = 3: `(2x√(1 − q), 2y√(1 − q), 1 − 2q)` (Marsaglia 1972, *Choosing a
//! point from the surface of a sphere*, Ann. Math. Stat. 43(2):645). d ≥ 4:
//! `d` standard normals from the polar method (Marsaglia & Bray 1964, *A
//! convenient method for generating normal variables*, SIAM Review
//! 6(3):260), `x·√(−2 ln q / q)` and then `y·√(−2 ln q / q)`, the second kept
//! for the next coordinate (across directions too), normalised by
//! `1 / √(Σ z²)`. `ln` is fdlibm's (`fdlibm.rs`), so the bits do not
//! depend on the host.
//!
//! **JavaScript semantics.** The stream is defined with JavaScript's
//! 32-bit integer operations (the recorded fixtures hold it); each has its
//! Rust counterpart here:
//!
//! | JavaScript | here |
//! |---|---|
//! | `seed >>> 0` (ToUint32 of a safe integer: `seed mod 2³²`, so `−1` → `2³² − 1`, `2³²` → `0`) | [`fold_seed`]: `seed as u32`, the low 32 bits of the two's complement |
//! | `(a + b) \| 0` | `u32::wrapping_add` (the same 32 bits) |
//! | `Math.imul(a, b)` | `u32::wrapping_mul` |
//! | `a >>> k`, `a << k` | `u32` shifts (`>>>` reads the bits as unsigned) |
//! | `(t << 7) \| (t >>> 25)` | `u32::rotate_left(7)` |
//! | an `Int32Array` slot, `^`, `\|` | `u32` bits; only `r` is read as `i32` |
//! | `r * 4.656612873077393e-10` | `f64::from(r as i32) * 2⁻³¹`; the literal is exactly 2⁻³¹ (checked in a test) |
//! | `Math.sqrt` | `f64::sqrt` (both correctly rounded) |
//! | `Math.log` | `fdlibm.rs`'s `log` (V8's `Math.log` on x86-64; arm64 V8 differs, see that module) |
//! | `x * x + y * y` | the same, unfused (neither language contracts) |

use crate::fdlibm;
use crate::OtError;

/// The scale from a signed 32-bit output to `[−1, 1)`: `2⁻³¹`, spelled as
/// the TypeScript generator spelled it.
const SCALE: f64 = 4.656_612_873_077_393e-10;

/// Most values one call may produce, `count · d ≤ 2³¹ − 1` (the bound of
/// the JavaScript API, whose arrays are indexed by 32-bit integers).
pub const MAX_VALUES: usize = 0x7fff_ffff;

/// The 32-bit seed of a safe integer `seed` (`|seed| ≤ 2⁵³ − 1`), as
/// JavaScript's `seed >>> 0` computes it: `seed mod 2³²` in `[0, 2³²)`.
/// Any `i64` folds the same way.
pub fn fold_seed(seed: i64) -> u32 {
    seed as u32
}

/// xoshiro128** with splitmix32 seeding.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Xoshiro128 {
    s: [u32; 4],
}

impl Xoshiro128 {
    fn new(seed: u32) -> Self {
        let mut sm = seed;
        let mut s = [0u32; 4];
        for slot in &mut s {
            sm = sm.wrapping_add(0x9e37_79b9);
            let z = (sm ^ (sm >> 16)).wrapping_mul(0x85eb_ca6b);
            let z = (z ^ (z >> 13)).wrapping_mul(0xc2b2_ae35);
            *slot = z ^ (z >> 16);
        }
        Self { s }
    }

    #[inline(always)]
    fn next(&mut self) -> u32 {
        let s = &mut self.s;
        let r = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 9;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(11);
        r
    }

    /// A uniform point `(x, y, q = x² + y²)` of the square `[−1, 1)²`.
    #[inline(always)]
    fn candidate(&mut self) -> (f64, f64, f64) {
        let x = f64::from(self.next() as i32) * SCALE;
        let y = f64::from(self.next() as i32) * SCALE;
        (x, y, x * x + y * y)
    }

    /// A uniform point `(x, y, q = x² + y²)` of the unit disc, `0 < q < 1`.
    #[inline(always)]
    fn disc(&mut self) -> (f64, f64, f64) {
        loop {
            let (x, y, q) = self.candidate();
            if q < 1.0 && q != 0.0 {
                return (x, y, q);
            }
        }
    }
}

/// A stream of unit directions in `d` dimensions: [`Directions::fill`]
/// called repeatedly writes what one call of [`random_directions`] with the
/// total count would (the polar method's spare normal is carried over).
#[derive(Clone, Debug)]
pub struct Directions {
    rng: Xoshiro128,
    d: usize,
    spare: Option<f64>,
}

impl Directions {
    /// The stream for `seed` (folded by [`fold_seed`]) in `d ≥ 1`
    /// dimensions.
    pub fn new(d: usize, seed: i64) -> Result<Self, OtError> {
        if d == 0 {
            return Err(at_least_one("d"));
        }
        Ok(Self {
            rng: Xoshiro128::new(fold_seed(seed)),
            d,
            spare: None,
        })
    }

    /// Coordinates per direction.
    pub fn dimension(&self) -> usize {
        self.d
    }

    /// Write the next `out.len() / d` directions into `out`, row-major
    /// (`out.len()` must be a multiple of `d`, else the remainder is left
    /// as it is).
    pub fn fill(&mut self, out: &mut [f64]) {
        // the state in a local, so that the loops keep it in registers
        let mut rng = self.rng.clone();
        match self.d {
            1 => {
                let mut k = 0;
                while k < out.len() {
                    let (x, _, q) = rng.candidate();
                    out[k] = if x < 0.0 { -1.0 } else { 1.0 };
                    k += usize::from(q < 1.0 && q != 0.0);
                }
            }
            2 => {
                let rows = out.len() / 2;
                let mut k = 0;
                while k < rows {
                    let (x, y, q) = rng.candidate();
                    let w = 1.0 / q.sqrt();
                    let row = &mut out[2 * k..2 * k + 2];
                    row[0] = x * w;
                    row[1] = y * w;
                    k += usize::from(q < 1.0 && q != 0.0);
                }
            }
            // d ≤ 3: branch-free rejection. Every candidate is written to
            // the next free row, which advances only if the candidate lies in
            // the disc: the rejection branch is unpredictable and cost more
            // than the work spent on rejected candidates (in wasm at d = 3,
            // 4096 directions: 20.5 → 15.6 µs)
            3 => {
                let rows = out.len() / 3;
                let mut k = 0;
                while k < rows {
                    let (x, y, q) = rng.candidate();
                    let h = 2.0 * (1.0 - q).sqrt();
                    let row = &mut out[3 * k..3 * k + 3];
                    row[0] = x * h;
                    row[1] = y * h;
                    row[2] = 1.0 - 2.0 * q;
                    k += usize::from(q < 1.0 && q != 0.0);
                }
            }
            d => {
                let mut spare = self.spare.take();
                for row in out.chunks_exact_mut(d) {
                    let mut n2 = 0.0;
                    for z in row.iter_mut() {
                        let v = match spare.take() {
                            Some(v) => v,
                            None => {
                                let (x, y, q) = rng.disc();
                                let f = (-2.0 * fdlibm::log(q) / q).sqrt();
                                spare = Some(y * f);
                                x * f
                            }
                        };
                        *z = v;
                        n2 += v * v;
                    }
                    let w = 1.0 / n2.sqrt();
                    for z in row.iter_mut() {
                        *z *= w;
                    }
                }
                self.spare = spare;
            }
        }
        self.rng = rng;
    }
}

/// `count` unit directions in `d` dimensions from `seed`, row-major
/// (`count × d`): uniform on the sphere and the same on every host. Needs
/// `count ≥ 1`, `d ≥ 1` and `count · d ≤` [`MAX_VALUES`].
pub fn random_directions(count: usize, d: usize, seed: i64) -> Result<Vec<f64>, OtError> {
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(14);
    if count == 0 {
        return Err(at_least_one("count"));
    }
    let mut stream = Directions::new(d, seed)?;
    let len =
        count
            .checked_mul(d)
            .filter(|&l| l <= MAX_VALUES)
            .ok_or(OtError::InvalidParameter {
                name: "count · d",
                value: count as f64 * d as f64,
                valid: "at most 2147483647",
            })?;
    let mut out = memory_phase::capacity_repeat!(0.0, len, (len) as u64);
    stream.fill(&mut out);
    Ok(out)
}

/// A count that must be at least 1 was 0.
fn at_least_one(name: &'static str) -> OtError {
    OtError::InvalidParameter {
        name,
        value: 0.0,
        valid: "at least 1",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_is_exactly_two_to_the_minus_31() {
        assert_eq!(SCALE, 2f64.powi(-31));
        assert_eq!(f64::from(i32::MIN) * SCALE, -1.0);
        assert!(f64::from(i32::MAX) * SCALE < 1.0);
    }

    #[test]
    fn seeds_fold_as_javascript_unsigned_shift() {
        // `seed >>> 0` for these safe integers, evaluated in Node
        let cases: &[(i64, u32)] = &[
            (0, 0),
            (1, 1),
            (-1, 0xffff_ffff),
            (-42, 4_294_967_254),
            (1 << 31, 1 << 31),
            (-(1 << 31), 1 << 31),
            (1 << 32, 0),
            ((1 << 32) + 1, 1),
            ((1 << 53) - 1, 0xffff_ffff),
            (-((1 << 53) - 1), 1),
        ];
        for &(seed, folded) in cases {
            assert_eq!(fold_seed(seed), folded, "{seed}");
        }
    }

    #[test]
    fn generator_matches_the_reference_xoshiro128starstar() {
        // Blackman & Vigna's xoshiro128starstar.c from the state 1, 2, 3, 4
        let mut g = Xoshiro128 { s: [1, 2, 3, 4] };
        let first: Vec<u32> = (0..6).map(|_| g.next()).collect();
        assert_eq!(first, [11520, 0, 5927040, 70819200, 2031721883, 1637235492]);
    }

    #[test]
    fn seeding_never_gives_the_zero_state() {
        // the seeds whose k-th splitmix word is 0: only that state word is 0
        for k in 1..=4u32 {
            let seed = 0u32.wrapping_sub(k.wrapping_mul(0x9e37_79b9));
            let s = Xoshiro128::new(seed).s;
            for (i, &w) in s.iter().enumerate() {
                assert_eq!(w == 0, i as u32 == k - 1, "seed {seed}: {s:?}");
            }
        }
    }

    #[test]
    fn rejects_bad_arguments() {
        assert_eq!(random_directions(0, 3, 1), Err(at_least_one("count")));
        assert_eq!(random_directions(3, 0, 1), Err(at_least_one("d")));
        let too_many = |value| OtError::InvalidParameter {
            name: "count · d",
            value,
            valid: "at most 2147483647",
        };
        assert_eq!(
            random_directions(65536, 32768, 1),
            Err(too_many(2147483648.0))
        );
        assert_eq!(
            random_directions(usize::MAX, 2, 1),
            Err(too_many(usize::MAX as f64 * 2.0))
        );
        assert_eq!(
            random_directions(65536, 32768, 1).unwrap_err().to_string(),
            "count · d must be at most 2147483647, got 2147483648"
        );
        assert_eq!(Directions::new(5, 1).unwrap().dimension(), 5);
    }

    #[test]
    fn directions_are_unit_vectors() {
        for d in 1..=9 {
            let v = random_directions(500, d, 7).unwrap();
            for row in v.chunks_exact(d) {
                let n: f64 = row.iter().map(|x| x * x).sum();
                assert!((n.sqrt() - 1.0).abs() < 1e-15, "d={d}: {n}");
            }
        }
    }
}
