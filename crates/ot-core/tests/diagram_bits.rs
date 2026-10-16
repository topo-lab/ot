//! `persistence::wasserstein` gives the bits of @topolab/tda-wasm's
//! `diagramWasserstein` wherever it calls `pow` (an order other than 1 and 2,
//! or a finite ground metric other than L_1 and L_2): the distance bit for bit
//! and the same matching. The fixture (`test/fixtures/diagram_wasserstein_bits.json`,
//! recorded by `scripts/record_diagram_bits.sh` from tda-wasm's copy of this
//! code, whose `pow` is musl's) is what tda-wasm's Emscripten module returns;
//! `packages/ot-wasm/test/diagram_bits.test.mjs` holds the shipped wasm to the
//! same fixture.

use serde::Deserialize;

#[derive(Deserialize, Clone, Copy)]
#[serde(untagged)]
enum Num {
    F(f64),
    S(Inf),
}

#[derive(Deserialize, Clone, Copy)]
enum Inf {
    #[serde(rename = "inf")]
    Pos,
    #[serde(rename = "-inf")]
    Neg,
}

impl Num {
    fn get(self) -> f64 {
        match self {
            Num::F(x) => x,
            Num::S(Inf::Pos) => f64::INFINITY,
            Num::S(Inf::Neg) => f64::NEG_INFINITY,
        }
    }
}

#[derive(Deserialize)]
struct Fixture {
    oracle: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    x: Vec<Num>,
    y: Vec<Num>,
    results: Vec<Expected>,
}

#[derive(Deserialize)]
struct Expected {
    order: f64,
    internal_p: Num,
    bits: String,
    matching: Vec<i64>,
    report15: Option<String>,
}

fn load() -> Fixture {
    let path = format!(
        "{}/../../test/fixtures/diagram_wasserstein_bits.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let s = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&s).unwrap()
}

#[test]
fn diagram_wasserstein_has_tda_wasms_bits_where_it_calls_pow() {
    let fx = load();
    assert!(fx.oracle.contains("musl_math::pow"), "{}", fx.oracle);
    let (mut compared, mut report15) = (0, 0);
    let mut differ = Vec::new();
    for c in &fx.cases {
        let x: Vec<f64> = c.x.iter().map(|v| v.get()).collect();
        let y: Vec<f64> = c.y.iter().map(|v| v.get()).collect();
        for e in &c.results {
            let p = e.internal_p.get();
            let r = ot_core::persistence::wasserstein(&x, &y, e.order, p).unwrap();
            let want = u64::from_str_radix(&e.bits, 16).unwrap();
            let matching: Vec<i64> = r
                .matching
                .iter()
                .flat_map(|&(i, j)| [i.map_or(-1, |v| v as i64), j.map_or(-1, |v| v as i64)])
                .collect();
            if r.distance.to_bits() != want || matching != e.matching {
                differ.push(format!(
                    "{} (order {}, internal_p {p}): {:016x} ({}) vs tda-wasm {} ({}){}",
                    c.name,
                    e.order,
                    r.distance.to_bits(),
                    r.distance,
                    e.bits,
                    f64::from_bits(want),
                    if matching == e.matching {
                        ""
                    } else {
                        ", matching differs"
                    }
                ));
            }
            compared += 1;
            report15 += usize::from(e.report15.is_some());
        }
    }
    assert!(compared >= 800, "{compared} results");
    assert_eq!(report15, 7, "report 15's seven calls");
    assert!(
        differ.is_empty(),
        "{} of {compared} results differ from tda-wasm's:\n{}",
        differ.len(),
        differ.join("\n")
    );
}
