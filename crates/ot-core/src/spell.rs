//! JavaScript's spelling of numbers, for messages that must read the same
//! natively as through the wasm bindings (which pass JavaScript's own
//! `String(x)` and `x.toExponential()` instead, so none of this is linked
//! into the wasm).
//!
//! Both start from the shortest round-trip digits: the fewest decimal digits
//! that read back as `x`, the closest to `x` when several have that length,
//! and of two equally close the even one, which is the digit string
//! ECMAScript's `Number::toString` specifies (ECMA-262, 6.1.6.1.20). Rust's
//! `{:e}` gives the same digits except in that tie, which it rounds up
//! (`2⁻²⁵ = 2.98023223876953125e-8`: Rust `…313e-8`, JavaScript `…312e-8`),
//! so a tie is detected from the exact expansion and broken to even. Checked
//! against Node on the 2,704 numbers of `test/fixtures/js_math.json`.

/// The shortest digits of a finite, non-zero `x`, without sign, and the
/// decimal exponent `n` with `|x| = 0.d₁d₂… × 10ⁿ`.
fn digits(x: f64) -> (String, i32) {
    let shortest = split(&format!("{:e}", x.abs()));
    // The exact value (a double has at most 767 significant digits). A tie
    // between two k-digit strings is an exact value of k + 1 digits ending
    // in 5.
    let (exact, n) = split(&format!("{:.800e}", x.abs()));
    let exact = exact.trim_end_matches('0');
    let k = shortest.0.len();
    if exact.len() != k + 1 || !exact.ends_with('5') {
        return shortest;
    }
    let low = &exact[..k];
    let even = if low.as_bytes()[k - 1] % 2 == 0 {
        (low.to_string(), n)
    } else {
        increment(low, n)
    };
    // Next to a power of two the two neighbours are not equally far in
    // binary: the even one may not read back as `x`, and then the other
    // (Rust's) is the only shortest string.
    let reads_back =
        format!("{}.{}e{}", &even.0[..1], &even.0[1..], even.1 - 1).parse() == Ok(x.abs());
    if reads_back {
        even
    } else {
        shortest
    }
}

/// `d + 1` in the last place, without trailing zeros (`99 + 1 = 1e2`).
fn increment(d: &str, n: i32) -> (String, i32) {
    let mut up = d.as_bytes().to_vec();
    for at in (0..up.len()).rev() {
        if up[at] < b'9' {
            up[at] += 1;
            return (trim(&up), n);
        }
        up[at] = b'0';
    }
    up.insert(0, b'1');
    (trim(&up), n + 1)
}

/// The digits and `n` of Rust's `d.ddde±x` spelling.
fn split(s: &str) -> (String, i32) {
    let (mantissa, exponent) = s.split_once('e').unwrap_or((s, "0"));
    let n = exponent.parse::<i32>().unwrap_or(0) + 1;
    (mantissa.replace('.', ""), n)
}

/// Digits without trailing zeros.
fn trim(d: &[u8]) -> String {
    String::from_utf8_lossy(d).trim_end_matches('0').to_string()
}

/// `String(x)` in JavaScript: `NaN`, `Infinity`, `0` for both zeros,
/// positional notation for `1e-7 < |x| < 1e21`, else `1.5e-7`, `1e+21`.
pub(crate) fn number(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x == 0.0 {
        return "0".into();
    }
    let sign = if x < 0.0 { "-" } else { "" };
    if x.is_infinite() {
        return format!("{sign}Infinity");
    }
    let (d, n) = digits(x);
    let k = d.len() as i32;
    let body = if k <= n && n <= 21 {
        format!("{d}{}", "0".repeat((n - k) as usize))
    } else if 0 < n && n <= 21 {
        format!("{}.{}", &d[..n as usize], &d[n as usize..])
    } else if -6 < n && n <= 0 {
        format!("0.{}{d}", "0".repeat((-n) as usize))
    } else {
        exponential_form(&d, n)
    };
    format!("{sign}{body}")
}

/// `x.toExponential()` in JavaScript (no argument: as many digits as `x`
/// needs): `1.5e-7`, `1e+0`, `0e+0` for both zeros, `NaN`, `-Infinity`.
pub(crate) fn exponential(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x == 0.0 {
        return "0e+0".into();
    }
    let sign = if x < 0.0 { "-" } else { "" };
    if x.is_infinite() {
        return format!("{sign}Infinity");
    }
    let (d, n) = digits(x);
    format!("{sign}{}", exponential_form(&d, n))
}

/// `d₁.d₂…e±(n − 1)`, or `d₁e±(n − 1)` for one digit.
fn exponential_form(d: &str, n: i32) -> String {
    let e = n - 1;
    let sign = if e < 0 { '-' } else { '+' };
    let (first, rest) = d.split_at(1);
    if rest.is_empty() {
        format!("{first}e{sign}{}", e.abs())
    } else {
        format!("{first}.{rest}e{sign}{}", e.abs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn increments_with_carries() {
        assert_eq!(increment("123", 4), ("124".to_string(), 4));
        assert_eq!(increment("1299", 4), ("13".to_string(), 4));
        assert_eq!(increment("999", 4), ("1".to_string(), 5));
    }

    #[test]
    fn spells_numbers_as_javascript_does() {
        let cases: &[(f64, &str, &str)] = &[
            (f64::NAN, "NaN", "NaN"),
            (f64::INFINITY, "Infinity", "Infinity"),
            (f64::NEG_INFINITY, "-Infinity", "-Infinity"),
            (0.0, "0", "0e+0"),
            (-0.0, "0", "0e+0"),
            (1.0, "1", "1e+0"),
            (-10.0, "-10", "-1e+1"),
            (0.1 + 0.2, "0.30000000000000004", "3.0000000000000004e-1"),
            (1e21, "1e+21", "1e+21"),
            (123e19, "1.23e+21", "1.23e+21"),
            (1e20, "100000000000000000000", "1e+20"),
            (1.5e-7, "1.5e-7", "1.5e-7"),
            (1e-6, "0.000001", "1e-6"),
            (-1.25e-6, "-0.00000125", "-1.25e-6"),
            (123.456, "123.456", "1.23456e+2"),
            (5e-324, "5e-324", "5e-324"),
            // ties between two shortest strings go to the even one
            (
                2f64.powi(-25),
                "2.9802322387695312e-8",
                "2.9802322387695312e-8",
            ),
            // … unless the even one does not read back (below a power of two)
            (
                2f64.powi(-24),
                "5.960464477539063e-8",
                "5.960464477539063e-8",
            ),
            (
                f64::MAX,
                "1.7976931348623157e+308",
                "1.7976931348623157e+308",
            ),
        ];
        for &(x, s, e) in cases {
            assert_eq!(number(x), s, "String({x:e})");
            assert_eq!(exponential(x), e, "({x:e}).toExponential()");
        }
    }

    /// `String(x)` and `x.toExponential()` of Node 24.4.0 (the same on arm64
    /// and x86-64) on 2,704 numbers (`test/fixtures/js_math.json`).
    #[test]
    fn matches_node_on_the_recorded_numbers() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../test/fixtures/js_math.json")).unwrap();
        let cases = fx["spelling"].as_array().unwrap();
        assert!(cases.len() > 2700);
        for c in cases {
            let x = f64::from_bits(u64::from_str_radix(c[0].as_str().unwrap(), 16).unwrap());
            assert_eq!(number(x), c[1].as_str().unwrap(), "{c:?}");
            assert_eq!(exponential(x), c[2].as_str().unwrap(), "{c:?}");
        }
    }
}
