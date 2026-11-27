#!/usr/bin/env bash
# Records test/fixtures/diagram_wasserstein_bits.json: the bits of the exact
# Wasserstein distance between persistence diagrams (and its matching) as
# @topolab/tda computes it, on a grid of orders and ground metrics, so
# that topolab OT's diagramWasserstein can be held to them bit for bit
# (it links the same musl pow, crates/musl-math).
#
#   scripts/record_diagram_bits.sh <tda-wasm checkout> [ref] [--out file]
#
# Oracle: tda-wasm's rust/ot-diagram at <ref> (default origin/main), the copy
# of ot-core's persistence.rs whose four pow calls are musl_math::pow (its
# port of the musl pow that tda-wasm's Emscripten module links), built
# natively. musl-math gives the same bits natively and on wasm32 (its oracle),
# so these are the bits of tda-wasm's shipped module.
#
# Inputs:
#   - engine_routing: the distance cases of tda-wasm's
#     test/fixtures/engine_routing/inputs.mjs that its tests run at order 1.5,
#     all dimensions together and each dimension alone, as that test passes
#     them (birth, death per point, in list order);
#   - python_oracles: two diagram pairs of tda-wasm's
#     test/fixtures/python_oracles.json (run at order 3 there), written below;
#   - crafted: one pair whose order-2 root tells musl's pow(x, 0.5) from sqrt;
#   - persistence: the cases of ot-wasm's test/fixtures/persistence.json with
#     at most 60 points per diagram.
# Orders 1, 1.5, 2, 2.5, 3 and ground metrics L_1, L_1.063, L_1.5, L_2, L_3,
# L_inf, all 30 pairs. persistence.rs calls pow for the final root
# total^(1/order) at every order (exact at order 1; at order 2 musl's pow and
# a sqrt can differ), for the costs at an order other than 1 and 2, and for
# the ground metric and the diagonal factor at a finite internalP other than 1
# and 2. L_1.063 is there for the diagonal factor 2^(1/p - 1):
# compiler_builtins' pow and musl's agree on it for p = 1.5 and 3 (and for
# every p = k/100 below 20), not for p = 1.063.
#
# There are seven calls where the
# wasm-bindgen build's f64::powf (compiler_builtins' libm) gave other bits than
# tda-wasm's Emscripten build; each is a result here and the script checks
# that the recorded value is the Emscripten value printed there.
#
# Needs git, node and cargo; writes only the fixture (and a temporary
# directory, removed at exit).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$ROOT/test/fixtures/diagram_wasserstein_bits.json
POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT=$2; shift 2 ;;
    *) POS+=("$1"); shift ;;
  esac
done
[ ${#POS[@]} -ge 1 ] || { echo "usage: scripts/record_diagram_bits.sh <tda-wasm checkout> [ref] [--out file]" >&2; exit 2; }
TDA=${POS[0]}
REF=${POS[1]:-origin/main}
COMMIT=$(git -C "$TDA" rev-parse "$REF^{commit}")

WORK=$(mktemp -d "${TMPDIR:-/tmp}/diagram-bits.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
git -C "$TDA" archive "$COMMIT" rust/memory-phase rust/musl-math rust/ot-diagram test/fixtures/engine_routing/inputs.mjs | tar -x -C "$WORK"
cp "$ROOT/rust-toolchain.toml" "$WORK/rust/"
cat > "$WORK/rust/Cargo.toml" <<'EOF'
[workspace]
resolver = "2"
members = ["musl-math", "ot-diagram", "recorder"]

[workspace.package]
version = "0.0.0"
edition = "2021"
license = "MIT"
repository = "https://github.com/topo-lab/tda"
authors = ["topolab"]
rust-version = "1.85"
EOF
mkdir -p "$WORK/rust/recorder/src"
cat > "$WORK/rust/recorder/Cargo.toml" <<'EOF'
[package]
name = "recorder"
version = "0.0.0"
edition = "2021"
publish = false

[dependencies]
ot-diagram = { path = "../ot-diagram" }
serde_json = { version = "1", features = ["float_roundtrip"] }
EOF
cat > "$WORK/rust/recorder/src/main.rs" <<'EOF'
use serde_json::{json, Value};

fn num(v: &Value) -> f64 {
    match v {
        Value::String(s) if s == "inf" => f64::INFINITY,
        Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
        Value::Number(n) => n.as_f64().unwrap(),
        _ => panic!("not a number: {v}"),
    }
}

fn out(x: f64) -> Value {
    if x == f64::INFINITY {
        json!("inf")
    } else if x == f64::NEG_INFINITY {
        json!("-inf")
    } else {
        json!(x)
    }
}

fn nums(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(num).collect()
}

fn main() {
    let input: Value = serde_json::from_str(&std::io::read_to_string(std::io::stdin()).unwrap()).unwrap();
    let qs = [1.0, 1.5, 2.0, 2.5, 3.0];
    let ps = [1.0, 1.063, 1.5, 2.0, 3.0, f64::INFINITY];
    let mut cases = Vec::new();
    for c in input.as_array().unwrap() {
        let (x, y) = (nums(&c["x"]), nums(&c["y"]));
        let mut results = Vec::new();
        for q in qs {
            for p in ps {
                let r = ot_diagram::persistence::wasserstein(&x, &y, q, p).unwrap();
                let matching: Vec<i64> = r
                    .matching
                    .iter()
                    .flat_map(|&(i, j)| [i.map_or(-1, |v| v as i64), j.map_or(-1, |v| v as i64)])
                    .collect();
                results.push(json!({
                    "order": q, "internal_p": out(p), "distance": out(r.distance),
                    "bits": format!("{:016x}", r.distance.to_bits()), "matching": matching,
                }));
            }
        }
        cases.push(json!({
            "name": c["name"], "x": x.iter().map(|&v| out(v)).collect::<Vec<_>>(),
            "y": y.iter().map(|&v| out(v)).collect::<Vec<_>>(), "results": results,
        }));
    }
    println!("{}", serde_json::to_string(&cases).unwrap());
}
EOF

cat > "$WORK/inputs.mjs" <<'EOF'
import { distanceCases } from './test/fixtures/engine_routing/inputs.mjs';
import { readFileSync } from 'node:fs';
const inf = (v) => (v === Infinity ? 'inf' : v === -Infinity ? '-inf' : v);
const pairsOf = (list, dim) => list.filter((q) => dim === undefined || q.dimension === dim).flatMap((q) => [q.birth, q.death]).map(inf);
const cases = [];
for (const c of distanceCases()) {
  if (!c.qs.includes(1.5)) continue;
  cases.push({ name: `engine_routing/${c.name}/all`, x: pairsOf(c.a), y: pairsOf(c.b) });
  for (const d of [...new Set([...c.a, ...c.b].map((q) => q.dimension))].sort()) {
    cases.push({ name: `engine_routing/${c.name}/H${d}`, x: pairsOf(c.a, d), y: pairsOf(c.b, d) });
  }
}
// tda-wasm test/fixtures/python_oracles.json, Wasserstein cases at order 3
// (the fingerprints 94b06e4f and 8a5f7318).
cases.push({ name: 'python_oracles/94b06e4f',
  x: [1.5297319820744886, 2.4970569926215918, 1.7612492085055347, 4.786394640911664, 0.3552836454074877, 'inf'],
  y: [0.4945054557535997, 'inf'] });
cases.push({ name: 'python_oracles/8a5f7318',
  x: [1.5807200899923264, 2.6722310296860026, 1.0851878107795971, 3.077037358788134, 0.9838883371712756,
    4.699769476287268, 0.8026121962954912, 3.524454355791424, 1.6329374473663831, 3.073463911127554],
  y: [0.7408846974136127, 4.704880717510957, 0.6065587697093673, 4.508353743873093] });
// Order 2 takes the final root as pow(total, 0.5), which differs from sqrt
// (compiler_builtins' pow(x, 0.5)) on about 0.1% of arguments: here total =
// 0.055^2 + 0.56^2 is one of them (internalP Infinity).
cases.push({ name: 'crafted/order2_root', x: [0, 0.11, 0, 1.12], y: [] });
const pd = JSON.parse(readFileSync(process.argv[2], 'utf8'));
pd.cases.forEach((c, k) => {
  if (c.x.length / 2 <= 60 && c.y.length / 2 <= 60) cases.push({ name: `persistence/${k}/${c.kind}`, x: c.x, y: c.y });
});
process.stdout.write(JSON.stringify(cases));
EOF

(cd "$WORK" && node inputs.mjs "$ROOT/test/fixtures/persistence.json") > "$WORK/inputs.json"
RUSTC=$(cd "$WORK/rust" && rustc --version)
HOST=$(cd "$WORK/rust" && rustc -vV | sed -n 's/^host: //p')
(cd "$WORK/rust" && CARGO_TARGET_DIR="$WORK/target" cargo run --quiet --release -p recorder) < "$WORK/inputs.json" > "$WORK/cases.json"

node - "$WORK/cases.json" "$OUT" "$COMMIT" "$RUSTC" "$HOST" <<'EOF'
const [casesFile, out, commit, rustc, host] = process.argv.slice(2);
const fs = await import('node:fs');
const cases = JSON.parse(fs.readFileSync(casesFile, 'utf8'));
// The seven calls: case, order (internalP Infinity), Emscripten value.
const emscriptenPow = [
  ['4ebf56e8', 'engine_routing/empty_vs_three/all', 1.5, 0.24698191315155213],
  ['b9f80a4d', 'engine_routing/one_vs_one/all', 1.5, 0.2000000000000001],
  ['19be0769', 'engine_routing/random_40_vs_35/all', 1.5, 1.1788010510851803],
  ['3d02bbe5', 'engine_routing/duplicates/all', 1.5, 0.7937005259840998],
  ['1f1188cf', 'engine_routing/multi_dimension/H0', 1.5, 0.9355246976587904],
  ['94b06e4f', 'python_oracles/94b06e4f', 3, 1.5292653907644633],
  ['8a5f7318', 'python_oracles/8a5f7318', 3, 1.355552000673099],
];
for (const [fp, name, q, value] of emscriptenPow) {
  const r = cases.find((c) => c.name === name)?.results.find((r) => r.order === q && r.internal_p === 'inf');
  if (!r || r.distance !== value) throw new Error(`${fp} (${name}, order ${q}): recorded ${r?.distance}, Emscripten ${value}`);
  r.emscripten_pow = fp;
}
const fixture = {
  oracle: `diagramWasserstein of @topolab/tda: rust/ot-diagram of tda-wasm ${commit} (ot-core's persistence.rs with musl_math::pow, the port of Emscripten 4.0.15's musl pow), built natively (${rustc}, ${host}) by scripts/record_diagram_bits.sh on ${new Date().toISOString().slice(0, 10)}. bits: the distance's IEEE-754 bit pattern; matching: [i, j] per matched pair as the API returns it (-1 = the diagonal). emscripten_pow: the seven calls where compiler_builtins' pow (the wasm-bindgen build's f64::powf) gave other bits than tda-wasm's Emscripten build; each recorded value equals the Emscripten module's value printed there.`,
  cases,
};
fs.writeFileSync(out, JSON.stringify(fixture) + '\n');
console.log(`${out}: ${cases.length} diagram pairs, ${cases.reduce((n, c) => n + c.results.length, 0)} results; the seven emscripten_pow calls equal the Emscripten values`);
EOF
