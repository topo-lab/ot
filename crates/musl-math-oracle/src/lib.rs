//! The oracle for `musl-math`: musl results on a fixed corpus, recorded as
//! fixtures, and the check of an implementation against them.
//!
//! The corpus, per function ([`Func`]):
//!
//! * **edge cases** ([`edges`]): special values (±0, ±∞, NaNs with several
//!   payloads, subnormals, the extremes), the boundaries of each branch and
//!   reduction range of musl's code (with neighbours a few ulps away), and
//!   exact cases (integers, powers of two, Pythagorean triples), and the
//!   arguments of `fixtures/sensitive.txt`, where a reassociated variant of
//!   the port rounds differently. Their musl results are recorded in full: `fixtures/<name>.edges.bin`, one
//!   little-endian `u64` per case, in corpus order.
//! * **random cases** ([`ranges`], [`random_args`]): `2^18` seeded
//!   SplitMix64 arguments per range, four to six ranges per function (at
//!   least `10^6` per function), over the arguments the engines pass (the
//!   persistence image's Gaussian and weight, the Wasserstein root) and over
//!   whole exponent spreads. Their musl results are recorded as one FNV-1a
//!   hash per chunk of [`CHUNK`] results: `fixtures/random.txt`.
//!
//! `fixtures/sample.txt` lists a small subset in readable form (every 97th
//! edge case and the first four cases of each random range).
//!
//! A NaN result is compared as "is NaN" (WebAssembly does not fix NaN
//! payloads or signs); every other result bit for bit, the sign of zero
//! included.
//!
//! `tests/oracle.rs` checks `musl-math` natively; `run_wasm.mjs`
//! checks it on `wasm32-unknown-unknown` through the exports at the end of
//! this file.

use std::fmt;

/// Random cases per range.
pub const RANGE_CASES: usize = 1 << 18;
/// Results per hashed chunk.
pub const CHUNK: usize = 4096;

/// The functions of the oracle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Func {
    /// `exp(x)`.
    Exp,
    /// `log(x)`.
    Log,
    /// `pow(x, y)`.
    Pow,
    /// `hypot(x, y)`.
    Hypot,
}

impl Func {
    /// Every function, in fixture order.
    pub const ALL: [Func; 4] = [Func::Exp, Func::Log, Func::Pow, Func::Hypot];

    /// musl's name.
    pub fn name(self) -> &'static str {
        match self {
            Func::Exp => "exp",
            Func::Log => "log",
            Func::Pow => "pow",
            Func::Hypot => "hypot",
        }
    }

    /// The number of arguments.
    pub fn arity(self) -> usize {
        match self {
            Func::Exp | Func::Log => 1,
            Func::Pow | Func::Hypot => 2,
        }
    }

    /// The position in [`Func::ALL`].
    pub fn index(self) -> u32 {
        match self {
            Func::Exp => 0,
            Func::Log => 1,
            Func::Pow => 2,
            Func::Hypot => 3,
        }
    }

    /// The function at `i` in [`Func::ALL`].
    pub fn from_index(i: u32) -> Option<Func> {
        Func::ALL.get(i as usize).copied()
    }
}

/// The implementation under test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Imp {
    /// `musl_math::{exp, log, pow, hypot}`.
    MuslMath,
    /// Rust's `f64::{exp, ln, powf, hypot}` on the current target.
    Std,
    /// `musl_math::Exp::eval` (the form for loops) for `exp`; for the other
    /// functions the same as [`Imp::MuslMath`].
    MuslMathExpLoop,
}

/// Evaluates `func` of `imp` on `args` (`func.arity()` values).
#[inline]
pub fn apply(func: Func, imp: Imp, args: &[f64]) -> f64 {
    match (imp, func) {
        (Imp::MuslMath, Func::Exp) => musl_math::exp(args[0]),
        (Imp::MuslMathExpLoop, Func::Exp) => musl_math::Exp::new().eval(args[0]),
        (Imp::MuslMath | Imp::MuslMathExpLoop, Func::Log) => musl_math::log(args[0]),
        (Imp::MuslMath | Imp::MuslMathExpLoop, Func::Pow) => musl_math::pow(args[0], args[1]),
        (Imp::MuslMath | Imp::MuslMathExpLoop, Func::Hypot) => musl_math::hypot(args[0], args[1]),
        (Imp::Std, Func::Exp) => args[0].exp(),
        (Imp::Std, Func::Log) => args[0].ln(),
        (Imp::Std, Func::Pow) => args[0].powf(args[1]),
        (Imp::Std, Func::Hypot) => args[0].hypot(args[1]),
    }
}

/// The bits compared: a NaN of any payload and sign as one pattern.
#[inline]
pub fn canonical(x: f64) -> u64 {
    if x.is_nan() {
        0x7ff8_0000_0000_0000
    } else {
        x.to_bits()
    }
}

/// FNV-1a (64 bits) over the little-endian bytes of `bits`.
pub fn fnv1a(bits: &[u64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bits {
        for byte in b.to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// SplitMix64 (Steele, Lea and Flood, 2014).
#[derive(Clone, Debug)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// A generator with `seed`.
    pub fn new(seed: u64) -> Self {
        SplitMix64(seed)
    }

    /// The next 64 bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A multiple of `2^-53` in `[0, 1)` (exact).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// An integer in `[0, n)` (`n > 0`; the modulo bias is irrelevant here).
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// The sign of a [`Gen::Bits`] value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sign {
    /// Positive.
    Pos,
    /// Negative.
    Neg,
    /// Either, with equal odds.
    Both,
}

/// How one argument of a random range is drawn. Every generator uses IEEE
/// operations only, so the corpus is the same on every target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gen {
    /// `lo + (hi - lo) * u`, `u` a multiple of `2^-53` in `[0, 1)`.
    Uniform(f64, f64),
    /// `1 / (lo + (hi - lo) * u)`.
    Recip(f64, f64),
    /// An integer in `[lo, hi]`.
    Int(i64, i64),
    /// A biased exponent in `[lo, hi]` (0 = subnormal or zero), a random
    /// 52-bit mantissa and the sign.
    Bits(u64, u64, Sign),
}

impl Gen {
    /// One argument.
    pub fn sample(self, rng: &mut SplitMix64) -> f64 {
        match self {
            Gen::Uniform(lo, hi) => lo + (hi - lo) * rng.unit(),
            Gen::Recip(lo, hi) => 1.0 / (lo + (hi - lo) * rng.unit()),
            Gen::Int(lo, hi) => (lo + rng.below((hi - lo + 1) as u64) as i64) as f64,
            Gen::Bits(lo, hi, sign) => {
                let e = lo + rng.below(hi - lo + 1);
                let m = rng.next_u64() & 0x000f_ffff_ffff_ffff;
                let s = match sign {
                    Sign::Pos => 0,
                    Sign::Neg => 1,
                    Sign::Both => rng.next_u64() >> 63,
                };
                f64::from_bits((s << 63) | (e << 52) | m)
            }
        }
    }

    /// A description without spaces (written to and checked against the
    /// fixture, so that a changed corpus cannot pass against old hashes).
    pub fn describe(self) -> String {
        match self {
            Gen::Uniform(lo, hi) => format!("uniform({lo:?},{hi:?})"),
            Gen::Recip(lo, hi) => format!("recip({lo:?},{hi:?})"),
            Gen::Int(lo, hi) => format!("int({lo},{hi})"),
            Gen::Bits(lo, hi, sign) => format!("bits(0x{lo:03x},0x{hi:03x},{sign:?})"),
        }
    }
}

/// One random range: a generator per argument.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Range {
    /// The first argument.
    pub x: Gen,
    /// The second argument (functions of two arguments).
    pub y: Option<Gen>,
}

impl Range {
    /// The range's description in the fixture.
    pub fn describe(&self) -> String {
        match self.y {
            None => format!("x={}", self.x.describe()),
            Some(y) => format!("x={};y={}", self.x.describe(), y.describe()),
        }
    }
}

const fn one(x: Gen) -> Range {
    Range { x, y: None }
}

const fn two(x: Gen, y: Gen) -> Range {
    Range { x, y: Some(y) }
}

/// The random ranges of `func`.
pub fn ranges(func: Func) -> Vec<Range> {
    use Gen::*;
    use Sign::*;
    match func {
        Func::Exp => vec![
            // The persistence image's Gaussian, exp(-d² / 2σ²).
            one(Uniform(-50.0, 0.0)),
            // Every finite result.
            one(Uniform(-745.2, 709.8)),
            // |x| from 2^-64 to 2^10: the tiny-x shortcut, the main path and
            // the special case |x| > 512.
            one(Bits(0x3bf, 0x409, Both)),
            // Every exponent, subnormals and overflow included.
            one(Bits(0x000, 0x7fe, Both)),
            // Subnormal and zero results.
            one(Uniform(-746.0, -700.0)),
            // Results near overflow.
            one(Uniform(700.0, 710.0)),
        ],
        Func::Log => vec![
            one(Uniform(0.0, 1000.0)),
            // Every positive finite value, subnormals included.
            one(Bits(0x000, 0x7fe, Pos)),
            // The near-1 path and its boundaries.
            one(Uniform(0.9, 1.1)),
            one(Uniform(1.0e-300, 1.0e-290)),
        ],
        Func::Pow => vec![
            // The persistence image's weight, persistence^p.
            two(Uniform(0.0, 10.0), Uniform(-3.0, 3.0)),
            // The Wasserstein root, total^(1/q).
            two(Uniform(0.0, 100.0), Recip(1.0, 10.0)),
            // Every positive x against |y| from 2^-73 to 2^64.
            two(Bits(0x000, 0x7fe, Pos), Bits(0x3b6, 0x43f, Both)),
            // Overflow, underflow and subnormal results.
            two(Uniform(0.5, 2.0), Uniform(-2000.0, 2000.0)),
            // Negative x with an integer y (odd and even).
            two(Bits(0x3f0, 0x410, Neg), Int(-100, 100)),
            // Wasserstein ground costs, |a - b|^q.
            two(Uniform(0.0, 1000.0), Uniform(1.0, 10.0)),
        ],
        Func::Hypot => vec![
            two(Uniform(-10.0, 10.0), Uniform(-10.0, 10.0)),
            two(Bits(0x000, 0x7fe, Both), Bits(0x000, 0x7fe, Both)),
            // Around the scaling threshold for large x.
            two(Bits(0x5f0, 0x600, Both), Bits(0x5f0, 0x600, Both)),
            // Around the scaling threshold for small y.
            two(Bits(0x235, 0x245, Both), Bits(0x235, 0x245, Both)),
        ],
    }
}

/// The seed of range `r` of `func`.
pub fn seed(func: Func, r: usize) -> u64 {
    0x6d75_736c_0000_0000 ^ (u64::from(func.index()) << 16) ^ r as u64
}

/// The arguments of range `r` of `func`: [`RANGE_CASES`] cases of
/// `func.arity()` values each, flattened.
pub fn random_args(func: Func, r: usize) -> Vec<f64> {
    let range = ranges(func)[r];
    let mut rng = SplitMix64::new(seed(func, r));
    let mut out = Vec::with_capacity(RANGE_CASES * func.arity());
    for _ in 0..RANGE_CASES {
        out.push(range.x.sample(&mut rng));
        if let Some(y) = range.y {
            out.push(y.sample(&mut rng));
        }
    }
    out
}

const INF: u64 = 0x7ff0_0000_0000_0000;
const SIGN: u64 = 0x8000_0000_0000_0000;

/// Values every function sees, as bit patterns (positive; [`signed`] adds
/// the negatives): zero, infinity, NaNs (quiet, signalling, all ones), the
/// subnormal and normal extremes, and small exact values.
const SPECIALS: [u64; 22] = [
    0,
    INF,
    0x7ff8_0000_0000_0000,
    0x7ff8_0000_0000_0001,
    0x7ff0_0000_0000_0001,
    0x7ff4_0000_0000_0000,
    0x7fff_ffff_ffff_ffff,
    0x0000_0000_0000_0001,
    0x0000_0000_0000_0002,
    0x0008_0000_0000_0000,
    0x000f_ffff_ffff_ffff,
    0x0010_0000_0000_0000,
    0x0010_0000_0000_0001,
    0x7fef_ffff_ffff_ffff,
    0x7fef_ffff_ffff_fffe,
    0x3ff0_0000_0000_0000,
    0x3ff0_0000_0000_0001,
    0x3fef_ffff_ffff_ffff,
    0x3fe0_0000_0000_0000,
    0x4000_0000_0000_0000,
    0x4008_0000_0000_0000,
    0x3fb9_9999_9999_999a,
];

fn f(bits: u64) -> f64 {
    f64::from_bits(bits)
}

/// `bits` and its negative, for each.
fn signed(bits: &[u64]) -> Vec<f64> {
    bits.iter().flat_map(|&b| [f(b), f(b | SIGN)]).collect()
}

/// `v` and its neighbours up to `n` ulps away on both sides (finite,
/// non-zero `v` away from the ends of its sign's range).
fn around(v: f64, n: i64, out: &mut Vec<f64>) {
    let b = v.to_bits() as i64;
    for d in -n..=n {
        out.push(f((b + d) as u64));
    }
}

/// `fixtures/sensitive.txt`: arguments where a reassociated variant of the
/// port rounds differently (the file says how they were found).
pub const SENSITIVE: &str = include_str!("../fixtures/sensitive.txt");

/// The arguments of `func` in [`SENSITIVE`], flattened.
pub fn sensitive(func: Func) -> Vec<f64> {
    let mut out = Vec::new();
    for line in SENSITIVE.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.is_empty() || t[0].starts_with('#') || t[0] != func.name() {
            continue;
        }
        assert_eq!(
            t.len(),
            2 + func.arity(),
            "fixtures/sensitive.txt: {line:?}"
        );
        for h in &t[2..] {
            let bits = u64::from_str_radix(h.trim_start_matches("0x"), 16)
                .expect("fixtures/sensitive.txt: hex");
            out.push(f(bits));
        }
    }
    out
}

/// The edge cases of `func`, `func.arity()` values each, flattened; the
/// [`sensitive`] arguments come last.
pub fn edges(func: Func) -> Vec<f64> {
    let mut out = Vec::new();
    match func {
        Func::Exp => {
            out.extend(signed(&SPECIALS));
            // top12 thresholds: 2^-54, 512, 1024; the overflow threshold
            // (ln of the largest double), the first subnormal result, the
            // last result that rounds to the smallest subnormal and the
            // first that rounds to zero.
            for v in [
                f(0x3c90_0000_0000_0000),
                f(0x3ca0_0000_0000_0000),
                512.0,
                1024.0,
                f(0x4086_2e42_fefa_39ef),
                f(0x4086_232b_dd7a_bcd2),
                f(0x4087_4385_446d_71c3),
                f(0x4087_4910_d52d_3051),
                f(0x4087_4910_d52d_3052),
                1.0,
                0.5,
            ] {
                around(v, 4, &mut out);
                around(-v, 4, &mut out);
            }
            for k in -760..=720 {
                out.push(f64::from(k));
            }
            // The reduction's grid k ln2/128 and its midpoints.
            for k in -300..=300 {
                let k = f64::from(k);
                out.push(k * core::f64::consts::LN_2 / 128.0);
                around((k + 0.5) * core::f64::consts::LN_2 / 128.0, 1, &mut out);
            }
            for k in 1..=80 {
                let v = f((1023 - k as u64) << 52);
                out.extend([v, -v]);
            }
        }
        Func::Log => {
            out.extend(signed(&SPECIALS));
            around(1.0, 16, &mut out);
            // The near-1 path: [1 - 2^-4, 1 + 0x1.09p-4).
            around(0.9375, 4, &mut out);
            around(1.064_697_265_625, 4, &mut out);
            // Every power of two and its neighbours.
            for e in 0..2046u64 {
                let v = f((e + 1) << 52);
                around(v, 1, &mut out);
            }
            for m in [1u64, 2, 3, 0x0008_0000_0000_0000, 0x000f_ffff_ffff_ffff] {
                out.push(f(m));
            }
            // The table's subintervals: OFF + (j << 45), a few exponents.
            for j in 0..128u64 {
                for e in [-2i64, -1, 0, 1, 2, 500, -500] {
                    let ix = 0x3fe6_0000_0000_0000u64
                        .wrapping_add(j << 45)
                        .wrapping_add((e << 52) as u64);
                    around(f(ix), 1, &mut out);
                }
            }
            for k in 1..=2000 {
                out.push(f64::from(k));
            }
        }
        Func::Pow => {
            let xs = signed(&[
                0,
                INF,
                0x7ff8_0000_0000_0000,
                0x7ff0_0000_0000_0001,
                0x3ff0_0000_0000_0000,
                0x3ff0_0000_0000_0001,
                0x3fef_ffff_ffff_ffff,
                0x3fe0_0000_0000_0000,
                0x4000_0000_0000_0000,
                0x4008_0000_0000_0000,
                0x4024_0000_0000_0000,
                0x3fb9_9999_9999_999a,
                0x0000_0000_0000_0001,
                0x000f_ffff_ffff_ffff,
                0x0010_0000_0000_0000,
                0x7fef_ffff_ffff_ffff,
                0x3ff0_0000_0001_0000,
                0x4005_bf0a_8b14_5769,
                0x3810_0000_0000_0000,
                0x37f0_0000_0000_0000,
            ]);
            let ys = signed(&[
                0,
                INF,
                0x7ff8_0000_0000_0000,
                0x7ff0_0000_0000_0001,
                0x3ff0_0000_0000_0000,
                0x4000_0000_0000_0000,
                0x4008_0000_0000_0000,
                0x3fe0_0000_0000_0000,
                0x3ff8_0000_0000_0000,
                0x3fd5_5555_5555_5555,
                0x3fe5_5555_5555_5555,
                0x3fd0_0000_0000_0000,
                // |y| at 2^-65 (top12 0x3be) and its neighbours.
                0x3be0_0000_0000_0000,
                0x3bdf_ffff_ffff_ffff,
                0x3be0_0000_0000_0001,
                0x3bd0_0000_0000_0000,
                // |y| at 2^63 (top12 0x43e) and its neighbours.
                0x43e0_0000_0000_0000,
                0x43df_ffff_ffff_ffff,
                0x43d0_0000_0000_0000,
                // checkint's boundaries: 2^52, 2^52 + 1, 2^53, 2^53 + 2.
                0x4330_0000_0000_0000,
                0x4330_0000_0000_0001,
                0x4340_0000_0000_0000,
                0x4340_0000_0000_0001,
                0x433f_ffff_ffff_ffff,
                // 1023, 1024, 1074, 1075, 2^31 + 1.
                0x408f_f800_0000_0000,
                0x4090_0000_0000_0000,
                0x4090_c800_0000_0000,
                0x4090_cc00_0000_0000,
                0x41e0_0000_0020_0000,
                0x7fef_ffff_ffff_ffff,
                0x0000_0000_0000_0001,
                0x01a5_6e1f_c2f8_f359,
            ]);
            for &x in &xs {
                for &y in &ys {
                    out.extend([x, y]);
                }
            }
            for k in -1080..=1030 {
                out.extend([2.0, f64::from(k)]);
                out.extend([-2.0, f64::from(k)]);
            }
            for k in -330..=310 {
                out.extend([10.0, f64::from(k)]);
            }
            for k in -760..=720 {
                out.extend([core::f64::consts::E, f64::from(k)]);
            }
            for k in 1..=200 {
                let x = f64::from(k) * 0.1;
                for y in [1.0 / 1.5, 1.0 / 3.0, 1.5, 3.0] {
                    out.extend([x, y]);
                }
            }
            // log_inline's table: OFF + (j << 45), OFF = 0x3fe6955500000000.
            for j in 0..128u64 {
                let mut xs = Vec::new();
                around(f(0x3fe6_9555_0000_0000 + (j << 45)), 1, &mut xs);
                for x in xs {
                    out.extend([x, 1.5]);
                }
            }
        }
        Func::Hypot => {
            let v = signed(&SPECIALS);
            for &x in &v {
                for &y in &v {
                    out.extend([x, y]);
                }
            }
            for (a, b) in [
                (3.0, 4.0),
                (5.0, 12.0),
                (8.0, 15.0),
                (7.0, 24.0),
                (20.0, 21.0),
            ] {
                for k in [
                    -1020, -600, -460, -451, -450, -449, 0, 500, 509, 510, 511, 512, 1000,
                ] {
                    let s = f(((1023 + k) as u64) << 52);
                    let (x, y): (f64, f64) = (a * s, b * s);
                    out.extend([x, y, -y, x, x, -y]);
                }
            }
            // The exponent gap of 64 (above it, x + y).
            for k in 60..=70u64 {
                let y = f((1023 - k) << 52);
                out.extend([1.0, y, 1.0, 1.5 * y, f(0x3ff8_0000_0000_0000), y]);
            }
            // The scaling thresholds: ex > 0x3ff + 510, ey < 0x3ff - 450.
            for e in [0x5fc_u64, 0x5fd, 0x5fe, 0x5ff] {
                let x = f((e << 52) | 0x0001_2345_6789_abcd);
                out.extend([x, 0.75 * x, x, 1e-5 * x]);
            }
            for e in [0x1ba_u64, 0x1bb, 0x1bc, 0x1bd] {
                let y = f((e << 52) | 0x0001_2345_6789_abcd);
                out.extend([1.3 * y, y, 1e5 * y, y]);
            }
        }
    }
    out.extend(sensitive(func));
    out
}

/// The fixtures, as committed.
pub mod fixtures {
    use super::Func;

    /// `fixtures/random.txt`.
    pub const RANDOM: &str = include_str!("../fixtures/random.txt");

    /// `fixtures/<name>.edges.bin`.
    pub fn edges(func: Func) -> &'static [u8] {
        match func {
            Func::Exp => include_bytes!("../fixtures/exp.edges.bin"),
            Func::Log => include_bytes!("../fixtures/log.edges.bin"),
            Func::Pow => include_bytes!("../fixtures/pow.edges.bin"),
            Func::Hypot => include_bytes!("../fixtures/hypot.edges.bin"),
        }
    }
}

/// One differing edge case.
#[derive(Clone, Debug)]
pub struct Mismatch {
    /// The arguments.
    pub args: Vec<f64>,
    /// musl's result.
    pub expected: u64,
    /// The implementation's result.
    pub got: u64,
}

/// The outcome of [`check`].
#[derive(Clone, Debug)]
pub struct Report {
    /// The function.
    pub func: Func,
    /// The implementation.
    pub imp: Imp,
    /// Edge cases compared.
    pub edges: usize,
    /// Edge cases that differ.
    pub edge_failures: usize,
    /// The first differing edge cases (up to 8).
    pub first: Vec<Mismatch>,
    /// Random cases compared.
    pub cases: usize,
    /// Chunks compared.
    pub chunks: usize,
    /// Chunks whose hash differs.
    pub chunk_failures: usize,
}

impl Report {
    /// Every edge case and every chunk equal.
    pub fn ok(&self) -> bool {
        self.edge_failures == 0 && self.chunk_failures == 0
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({:?}): {} of {} edge cases differ; {} of {} chunks ({} random cases) differ",
            self.func.name(),
            self.imp,
            self.edge_failures,
            self.edges,
            self.chunk_failures,
            self.chunks,
            self.cases
        )?;
        for m in &self.first {
            let args: Vec<String> = m
                .args
                .iter()
                .map(|a| format!("{a:?} (0x{:016x})", a.to_bits()))
                .collect();
            write!(
                f,
                "\n  {}({}): musl 0x{:016x} ({:?}), got 0x{:016x} ({:?})",
                self.func.name(),
                args.join(", "),
                m.expected,
                f64::from_bits(m.expected),
                m.got,
                f64::from_bits(m.got)
            )?;
        }
        Ok(())
    }
}

/// The range descriptions and the `(range, chunk, hash)` triples of a function.
type Recorded = (Vec<String>, Vec<(usize, usize, u64)>);

/// The recorded chunk hashes of `func`: `(range, chunk, hash)`, and the
/// range descriptions, from `random` (the text of `fixtures/random.txt`).
fn recorded(func: Func, random: &str) -> Result<Recorded, String> {
    let mut descs = Vec::new();
    let mut hashes = Vec::new();
    for (n, line) in random.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let t: Vec<&str> = line.split_whitespace().collect();
        let bad = || format!("fixtures/random.txt:{}: malformed line {line:?}", n + 1);
        match t.as_slice() {
            ["range", name, r, desc] if *name == func.name() => {
                let r: usize = r.parse().map_err(|_| bad())?;
                if r != descs.len() {
                    return Err(bad());
                }
                descs.push((*desc).to_string());
            }
            ["chunk", name, r, c, h] if *name == func.name() => {
                let r: usize = r.parse().map_err(|_| bad())?;
                let c: usize = c.parse().map_err(|_| bad())?;
                let h = u64::from_str_radix(h, 16).map_err(|_| bad())?;
                hashes.push((r, c, h));
            }
            ["range", ..] | ["chunk", ..] => {}
            _ => return Err(bad()),
        }
    }
    Ok((descs, hashes))
}

/// Checks `imp`'s `func` against the fixtures (`edges_bin`, the bytes of
/// `fixtures/<name>.edges.bin`, and `random`, the text of
/// `fixtures/random.txt`). An error means the fixtures do not describe the
/// current corpus (re-record them).
pub fn check(func: Func, imp: Imp, edges_bin: &[u8], random: &str) -> Result<Report, String> {
    let a = func.arity();
    let args = edges(func);
    let n = args.len() / a;
    if edges_bin.len() != 8 * n {
        return Err(format!(
            "fixtures/{}.edges.bin has {} results; the corpus has {n} edge cases (re-record)",
            func.name(),
            edges_bin.len() / 8
        ));
    }
    let mut report = Report {
        func,
        imp,
        edges: n,
        edge_failures: 0,
        first: Vec::new(),
        cases: 0,
        chunks: 0,
        chunk_failures: 0,
    };
    for (i, case) in args.chunks_exact(a).enumerate() {
        let mut word = [0u8; 8];
        word.copy_from_slice(&edges_bin[8 * i..8 * i + 8]);
        let expected = u64::from_le_bytes(word);
        let got = apply(func, imp, case);
        if canonical(got) != expected {
            report.edge_failures += 1;
            if report.first.len() < 8 {
                report.first.push(Mismatch {
                    args: case.to_vec(),
                    expected,
                    got: got.to_bits(),
                });
            }
        }
    }
    let (descs, hashes) = recorded(func, random)?;
    let rs = ranges(func);
    if descs.len() != rs.len() || descs.iter().zip(&rs).any(|(d, r)| *d != r.describe()) {
        return Err(format!(
            "fixtures/random.txt: the ranges of {} differ from the corpus (re-record)",
            func.name()
        ));
    }
    let per_range = RANGE_CASES.div_ceil(CHUNK);
    if hashes.len() != rs.len() * per_range {
        return Err(format!(
            "fixtures/random.txt: {} chunks of {}, expected {}",
            hashes.len(),
            func.name(),
            rs.len() * per_range
        ));
    }
    let mut bits = Vec::with_capacity(CHUNK);
    for (r, _) in rs.iter().enumerate() {
        let args = random_args(func, r);
        for (c, chunk) in args.chunks(CHUNK * a).enumerate() {
            bits.clear();
            bits.extend(
                chunk
                    .chunks_exact(a)
                    .map(|case| canonical(apply(func, imp, case))),
            );
            let want = hashes
                .iter()
                .find(|&&(hr, hc, _)| hr == r && hc == c)
                .map(|&(_, _, h)| h)
                .ok_or_else(|| {
                    format!(
                        "fixtures/random.txt: no chunk {c} of range {r} of {}",
                        func.name()
                    )
                })?;
            report.cases += bits.len();
            report.chunks += 1;
            if fnv1a(&bits) != want {
                report.chunk_failures += 1;
            }
        }
    }
    Ok(report)
}

/// [`check`] against the committed fixtures.
pub fn check_committed(func: Func, imp: Imp) -> Result<Report, String> {
    check(func, imp, fixtures::edges(func), fixtures::RANDOM)
}

/// The `wasm32-unknown-unknown` driver's exports (`run_wasm.mjs`).
#[cfg(target_arch = "wasm32")]
pub mod wasm {
    use super::{check_committed, Func, Imp, Report};
    use std::cell::RefCell;

    thread_local! {
        static LAST: RefCell<Option<Report>> = const { RefCell::new(None) };
    }

    fn field(get: impl Fn(&Report) -> usize) -> u32 {
        LAST.with(|l| l.borrow().as_ref().map_or(u32::MAX, |r| get(r) as u32))
    }

    /// Checks function `func` (index in `Func::ALL`) of `imp` (0: musl-math,
    /// 1: Rust's std, 2: musl-math with `exp` in its loop form,
    /// `musl_math::Exp`); 1 when every case agrees, 0 when some differ, -1
    /// when the fixtures do not match the corpus.
    #[no_mangle]
    pub extern "C" fn oracle_run(func: u32, imp: u32) -> i32 {
        let (Some(func), Some(imp)) = (
            Func::from_index(func),
            [Imp::MuslMath, Imp::Std, Imp::MuslMathExpLoop]
                .get(imp as usize)
                .copied(),
        ) else {
            return -1;
        };
        match check_committed(func, imp) {
            Ok(r) => {
                let ok = r.ok();
                LAST.with(|l| *l.borrow_mut() = Some(r));
                i32::from(ok)
            }
            Err(_) => -1,
        }
    }

    /// Edge cases compared in the last run.
    #[no_mangle]
    pub extern "C" fn oracle_edges() -> u32 {
        field(|r| r.edges)
    }

    /// Edge cases that differed in the last run.
    #[no_mangle]
    pub extern "C" fn oracle_edge_failures() -> u32 {
        field(|r| r.edge_failures)
    }

    /// Random cases compared in the last run.
    #[no_mangle]
    pub extern "C" fn oracle_cases() -> u32 {
        field(|r| r.cases)
    }

    /// Chunks compared in the last run.
    #[no_mangle]
    pub extern "C" fn oracle_chunks() -> u32 {
        field(|r| r.chunks)
    }

    /// Chunks that differed in the last run.
    #[no_mangle]
    pub extern "C" fn oracle_chunk_failures() -> u32 {
        field(|r| r.chunk_failures)
    }
}
