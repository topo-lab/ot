#[test]
fn wasm_single_allocation_boundary_is_checked_in_wide_arithmetic() {
    use memory_phase::excess_bytes;
    assert_eq!(
        excess_bytes::<[u32; 8]>(7 * 16_777_216),
        Some(3_758_096_384)
    );
    assert_eq!(excess_bytes::<u64>(268_435_455), None);
    assert_eq!(excess_bytes::<u64>(268_435_456), Some(2_147_483_648));
    assert_eq!(excess_bytes::<u64>(1u64 << 32), Some(34_359_738_368));
    assert_eq!(excess_bytes::<()>(u64::MAX), None);
}
