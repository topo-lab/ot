//! Native timing of musl-math against Rust's `f64` methods (the platform's
//! libm) on the oracle's random ranges. Single thread, alternating rounds,
//! the same arguments; before timing, every result pair is compared (at
//! most 1 ulp apart, NaN with NaN). Timings mean something only on a quiet
//! machine (research/rust-port-2026-10/CONTEXT.md, rule 6).
//!
//!   cargo run --release -p musl-math-oracle --example bench [rounds]

use musl_math_oracle::{apply, random_args, ranges, Func, Imp};
use std::hint::black_box;
use std::time::Instant;

fn ulps(a: f64, b: f64) -> u64 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }
    if a.is_nan() || b.is_nan() || a.is_sign_negative() != b.is_sign_negative() {
        return if a == b { 0 } else { u64::MAX };
    }
    a.to_bits().abs_diff(b.to_bits())
}

fn time(func: Func, imp: Imp, args: &[f64]) -> f64 {
    let a = func.arity();
    let t = Instant::now();
    let mut acc = 0.0;
    for case in args.chunks_exact(a) {
        acc += apply(func, imp, black_box(case));
    }
    black_box(acc);
    t.elapsed().as_secs_f64() * 1e9 / (args.len() / a) as f64
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let rounds: usize = std::env::args().nth(1).map_or(11, |s| s.parse().unwrap());
    println!("func range               musl-math ns  std ns  ratio  max ulps  differing");
    for func in Func::ALL {
        for (r, range) in ranges(func).iter().enumerate() {
            let args = random_args(func, r);
            let a = func.arity();
            let (mut max, mut differ) = (0u64, 0usize);
            for case in args.chunks_exact(a) {
                let u = ulps(
                    apply(func, Imp::MuslMath, case),
                    apply(func, Imp::Std, case),
                );
                max = max.max(u);
                differ += usize::from(u != 0);
            }
            assert!(
                max <= 1,
                "{} range {r}: results {max} ulps apart",
                func.name()
            );
            let (mut m, mut s) = (Vec::new(), Vec::new());
            for k in 0..rounds {
                if k % 2 == 0 {
                    m.push(time(func, Imp::MuslMath, &args));
                    s.push(time(func, Imp::Std, &args));
                } else {
                    s.push(time(func, Imp::Std, &args));
                    m.push(time(func, Imp::MuslMath, &args));
                }
            }
            let (mm, sm) = (median(&mut m), median(&mut s));
            println!(
                "{:<5} {r} {:<18} {mm:>9.2} {sm:>7.2} {:>6.2} {max:>9} {differ:>10}",
                func.name(),
                range.describe().chars().take(18).collect::<String>(),
                mm / sm
            );
        }
    }
}
