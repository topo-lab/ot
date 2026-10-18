use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
struct Budget;
static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static REJECT_AT: AtomicUsize = AtomicUsize::new(usize::MAX);
unsafe impl GlobalAlloc for Budget {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= REJECT_AT.load(Ordering::Relaxed) {
            std::ptr::null_mut()
        } else {
            System.alloc(layout)
        }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        System.dealloc(p, layout)
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if size >= REJECT_AT.load(Ordering::Relaxed) {
            std::ptr::null_mut()
        } else {
            System.realloc(p, layout, size)
        }
    }
}
#[global_allocator]
static ALLOC: Budget = Budget;

#[test]
fn allocation_failure_is_recoverable() {
    let _guard = TEST_LOCK.lock().unwrap();
    let x = vec![0.0; 512];
    REJECT_AT.store(1024 * 1024, Ordering::Relaxed);
    let result = ot_core::cost::pairwise(&x, &x, 1, ot_core::cost::Metric::SqEuclidean);
    REJECT_AT.store(usize::MAX, Ordering::Relaxed);
    let message = result.expect_err("allocation must return Err").to_string();
    assert!(message.contains("bytes"), "{message}");
    assert!(ot_core::cost::pairwise(&[0.0], &[1.0], 1, ot_core::cost::Metric::SqEuclidean).is_ok());
}

#[test]
fn one_d_sort_allocation_is_recoverable() {
    let _guard = TEST_LOCK.lock().unwrap();
    let x = vec![0.0; 65536];
    let a = vec![1.0; 65536];
    REJECT_AT.store(1024 * 1024, Ordering::Relaxed);
    let result = ot_core::one_d::wasserstein_1d(&x, &x, &a, &a, 1.0);
    REJECT_AT.store(usize::MAX, Ordering::Relaxed);
    assert!(matches!(
        result,
        Err(ot_core::OtError::Allocation {
            phase: "sorted-support",
            requested_bytes: 1048576,
            ..
        })
    ));
    assert_eq!(
        ot_core::one_d::wasserstein_1d(&[0.0], &[1.0], &[1.0], &[1.0], 1.0),
        Ok(1.0)
    );
}
