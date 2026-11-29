use criterion::{criterion_group, criterion_main, Criterion};
use topolab_ot::cost::{pairwise, Metric};
use topolab_ot::emd::{emd, EmdOptions};
use topolab_ot::persistence::{bottleneck, wasserstein};
use topolab_ot::sinkhorn::{sinkhorn, SinkhornOptions};
use std::hint::black_box;

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 11) as f64) / ((1u64 << 53) as f64)
}

fn problem(n: usize, m: usize, d: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut s = 42u64;
    let x: Vec<f64> = (0..n * d).map(|_| lcg(&mut s)).collect();
    let y: Vec<f64> = (0..m * d).map(|_| lcg(&mut s)).collect();
    let a = vec![1.0 / n as f64; n];
    let b = vec![1.0 / m as f64; m];
    let c = pairwise(&x, &y, d, Metric::SqEuclidean).unwrap();
    let _ = (a.clone(), b.clone());
    (a, b, c)
}

fn bench(c: &mut Criterion) {
    for &n in &[128usize, 512, 1024] {
        let (a, b, cost) = problem(n, n, 2);
        c.bench_function(&format!("sinkhorn_log_n{n}_eps0.01"), |bch| {
            bch.iter(|| {
                sinkhorn(
                    black_box(&a),
                    &b,
                    &cost,
                    &SinkhornOptions {
                        reg: 0.01,
                        tol: 1e-6,
                        ..Default::default()
                    },
                )
                .unwrap()
            })
        });
        c.bench_function(&format!("emd_n{n}"), |bch| {
            bch.iter(|| emd(black_box(&a), &b, &cost, &EmdOptions::default()).unwrap())
        });
    }
}

/// Births uniform in [0, 1), persistence exponential with mean 1/8; the
/// second diagram is a ±0.003 perturbation of the first (so the bottleneck
/// distance is a point–point distance found by the candidate search).
fn diagrams(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut s = 7u64;
    let mut x = Vec::with_capacity(2 * n);
    for _ in 0..n {
        let b = lcg(&mut s);
        x.push(b);
        x.push(b - 0.125 * (1.0 - lcg(&mut s)).ln());
    }
    let y: Vec<f64> = x
        .chunks_exact(2)
        .flat_map(|p| {
            let (b, d) = (
                p[0] + 0.006 * (lcg(&mut s) - 0.5),
                p[1] + 0.006 * (lcg(&mut s) - 0.5),
            );
            [b, d.max(b)]
        })
        .collect();
    (x, y)
}

fn bench_diagrams(c: &mut Criterion) {
    for &n in &[200usize, 1000] {
        let (x, y) = diagrams(n);
        c.bench_function(&format!("diagram_w2_linf_n{n}"), |bch| {
            bch.iter(|| wasserstein(black_box(&x), &y, 2.0, f64::INFINITY).unwrap())
        });
        c.bench_function(&format!("diagram_bottleneck_n{n}"), |bch| {
            bch.iter(|| bottleneck(black_box(&x), &y).unwrap())
        });
    }
}

criterion_group!(benches, bench, bench_diagrams);
criterion_main!(benches);
