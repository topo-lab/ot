// Compiled alongside the hash-pinned upstream source by ci-local.sh.
// log calls the private musl helper with sign 1 for both zeros.
#[test]
fn division_by_zero_preserves_the_requested_sign() {
    assert_eq!(divzero(0), f64::INFINITY);
    assert_eq!(divzero(1), f64::NEG_INFINITY);
    assert_eq!(log(0.0), divzero(1));
    assert_eq!(log(-0.0), divzero(1));
}
