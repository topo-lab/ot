use criterion::{black_box, criterion_group, criterion_main, Criterion};
use ot_core::cost::{pairwise, Metric};
use ot_core::emd::{emd, EmdOptions};
use ot_core::sinkhorn::{sinkhorn, SinkhornOptions};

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

criterion_group!(benches, bench);
criterion_main!(benches);
