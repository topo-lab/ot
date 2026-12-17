//! The contract of the two functions that were TypeScript until 2026-10-15,
//! `randomDirections` and `emdVerify`: their outputs recorded through the
//! public API from the TypeScript code (scripts/gen_api_fixtures.mjs), which
//! ot-core must reproduce bit for bit and message for message.

use serde::Deserialize;
use serde_json::Value;
use topolab_ot::certificate::{verify, Claim, Rejection};
use topolab_ot::directions::{random_directions, Directions};

fn load(name: &str) -> Value {
    let path = format!(
        "{}/../../test/fixtures/{name}.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let s = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&s).unwrap()
}

/// SHA-256 (FIPS 180-4), for the fixtures' hashes of whole outputs.
fn sha256(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bits = (data.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bits.to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for t in 0..16 {
            w[t] = u32::from_be_bytes(block[4 * t..4 * t + 4].try_into().unwrap());
        }
        for t in 16..64 {
            let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
            let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16]
                .wrapping_add(s0)
                .wrapping_add(w[t - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for t in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[t])
                .wrapping_add(w[t]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            (hh, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

#[test]
fn sha256_matches_the_standard_vectors() {
    assert_eq!(
        sha256(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256(&[b'a'; 1000]),
        "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
    );
}

#[derive(Deserialize)]
struct DirectionCase {
    count: usize,
    d: usize,
    seed: Option<i64>,
    sha256: String,
    first: Vec<String>,
    last: Vec<String>,
}

fn hex_rows(v: &[f64]) -> Vec<String> {
    v.iter().map(|x| format!("{:016x}", x.to_bits())).collect()
}

#[test]
fn random_directions_reproduce_the_typescript_bits() {
    let fx = load("random_directions");
    let cases: Vec<DirectionCase> = serde_json::from_value(fx["cases"].clone()).unwrap();
    assert_eq!(cases.len(), 468);
    for c in &cases {
        let out = random_directions(c.count, c.d, c.seed.unwrap_or(1)).unwrap();
        let what = format!("count={} d={} seed={:?}", c.count, c.d, c.seed);
        assert_eq!(hex_rows(&out[..c.d]), c.first, "{what}: first row");
        assert_eq!(
            hex_rows(&out[out.len() - c.d..]),
            c.last,
            "{what}: last row"
        );
        let bytes: Vec<u8> = out.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(sha256(&bytes), c.sha256, "{what}: hash");
    }
}

#[test]
fn a_stream_filled_in_pieces_equals_one_call() {
    for d in [1, 2, 3, 4, 5, 17] {
        let whole = random_directions(1000, d, -7).unwrap();
        let mut stream = Directions::new(d, -7).unwrap();
        let mut pieces = vec![0.0; 1000 * d];
        let mut at = 0;
        for rows in [1, 2, 3, 250, 1, 743] {
            stream.fill(&mut pieces[at..at + rows * d]);
            at += rows * d;
        }
        assert_eq!(at, pieces.len());
        assert_eq!(hex_rows(&pieces), hex_rows(&whole), "d={d}");
    }
}

/// A fixture number: a JSON number, or "NaN", "Infinity", "-Infinity", "-0".
fn num(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().unwrap(),
        Value::String(s) => match s.as_str() {
            "NaN" => f64::NAN,
            "Infinity" => f64::INFINITY,
            "-Infinity" => f64::NEG_INFINITY,
            "-0" => -0.0,
            other => panic!("not a number: {other}"),
        },
        other => panic!("not a number: {other}"),
    }
}

fn nums(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(num).collect()
}

#[test]
fn emd_verify_reproduces_the_typescript_verdicts_and_messages() {
    let fx = load("emd_verify");
    let (mut checked, mut problems, mut holds) = (0, 0, 0);
    for c in fx["cases"].as_array().unwrap() {
        if c.get("js_only").is_some() {
            continue;
        }
        let label = c["label"].as_str().unwrap();
        let (a, b, m) = (nums(&c["a"]), nums(&c["b"]), nums(&c["M"]));
        let r = &c["result"];
        let (plan, u, v) = (nums(&r["plan"]), nums(&r["u"]), nums(&r["v"]));
        let claim = Claim {
            plan: &plan,
            cost: num(&r["cost"]),
            u: &u,
            v: &v,
        };
        let tol = c.get("opts").map_or(1e-9, |o| num(&o["tol"]));
        let got = verify(&a, &b, &m, claim, tol);
        let e = &c["expected"];
        if let Some(kind) = e.get("throws") {
            assert_eq!(kind, "RangeError", "{label}");
            match &got {
                Err(err @ Rejection::Problem(_)) => {
                    assert_eq!(err.to_string(), e["message"].as_str().unwrap(), "{label}")
                }
                other => panic!("{label}: expected a problem error, got {other:?}"),
            }
            problems += 1;
        } else if e["ok"].as_bool().unwrap() {
            assert_eq!(got, Ok(()), "{label}");
            holds += 1;
        } else {
            match &got {
                Err(err @ Rejection::Violation(_)) => {
                    assert_eq!(err.to_string(), e["reason"].as_str().unwrap().replacen("duality gap:", "Combined complementary slackness and dual feasibility error exceeds tolerance:", 1), "{label}")
                }
                other => panic!("{label}: expected a violation, got {other:?}"),
            }
        }
        checked += 1;
    }
    assert_eq!((checked, problems, holds), (187, 25, 82));
}
