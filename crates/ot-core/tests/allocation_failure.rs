use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
struct Budget;
static REJECT_AT: AtomicUsize = AtomicUsize::new(usize::MAX);
unsafe impl GlobalAlloc for Budget {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= REJECT_AT.load(Ordering::Relaxed) { std::ptr::null_mut() }
        else { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) { System.dealloc(p, layout) }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if size >= REJECT_AT.load(Ordering::Relaxed) { std::ptr::null_mut() }
        else { System.realloc(p, layout, size) }
    }
}
#[global_allocator] static ALLOC: Budget = Budget;

#[test]
fn allocation_failure_is_recoverable() {
    let x = vec![0.0; 512];
    REJECT_AT.store(1024 * 1024, Ordering::Relaxed);
    let result = ot_core::cost::pairwise(&x, &x, 1, ot_core::cost::Metric::SqEuclidean);
    REJECT_AT.store(usize::MAX, Ordering::Relaxed);
    let message = result.expect_err("allocation must return Err").to_string();
    assert!(message.contains("bytes"), "{message}");
    assert!(ot_core::cost::pairwise(&[0.0], &[1.0], 1, ot_core::cost::Metric::SqEuclidean).is_ok());
}
