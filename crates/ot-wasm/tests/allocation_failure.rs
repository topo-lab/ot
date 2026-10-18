#![cfg(not(target_arch = "wasm32"))]
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::Ordering;
struct Budget;
static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static REJECT_AT: ThreadLimit = ThreadLimit;

struct ThreadLimit;
thread_local! { static LOCAL_LIMIT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) }; }
impl ThreadLimit {
    fn load(&self, _: Ordering) -> usize {
        LOCAL_LIMIT
            .try_with(|limit| limit.get())
            .unwrap_or(usize::MAX)
    }
    fn store(&self, value: usize, _: Ordering) {
        LOCAL_LIMIT.with(|limit| limit.set(value));
    }
}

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
fn failed_scratch_growth_preserves_the_previous_buffer() {
    let _guard = TEST_LOCK.lock().unwrap();
    let make =
        std::hint::black_box(ot_wasm::api::EmdScratch::new as fn() -> ot_wasm::api::EmdScratch);
    let mut scratch = make();
    assert_ne!(scratch.reserve(16), 0);
    scratch.buffer()[..3].copy_from_slice(&[1.0, 1.0, 2.0]);
    REJECT_AT.store(1024 * 1024, Ordering::Relaxed);
    let failure = scratch.try_reserve(1 << 24).unwrap_err();
    let refused = scratch.reserve(1 << 24);
    REJECT_AT.store(usize::MAX, Ordering::Relaxed);
    assert!(!failure.is_argument());
    assert!(matches!(
        failure.error,
        ot_core::OtError::Allocation {
            phase: "emd-scratch",
            requested_bytes: 134217728,
            ..
        }
    ));
    assert_eq!(refused, 0);
    assert_eq!(scratch.buffer().len(), 16);
    assert!(scratch.error().contains("134217728"));
    assert_eq!(scratch.run(1, 1, 1, 0), 1);
    assert_eq!(scratch.buffer()[3], 2.0);
}

#[test]
fn directions_scratch_recovers_after_a_refused_allocation() {
    let _guard = TEST_LOCK.lock().unwrap();
    let make = std::hint::black_box(
        ot_wasm::api::DirectionsScratch::new as fn() -> ot_wasm::api::DirectionsScratch,
    );
    let mut scratch = make();
    scratch.start(2, 1.0).unwrap();
    REJECT_AT.store(1024 * 1024, Ordering::Relaxed);
    let result = scratch.fill(1 << 24);
    REJECT_AT.store(usize::MAX, Ordering::Relaxed);
    assert!(result.is_err());
    assert!(scratch.fill(2).is_ok());
    assert_eq!(scratch.buffer().len(), 4);
}
