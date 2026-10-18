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

thread_local! {
    static ALLOCATION_STEP: std::cell::Cell<(usize,usize)> = const { std::cell::Cell::new((0,0)) };
}
thread_local! {static REMAINING_BYTES:std::cell::Cell<usize>=const {std::cell::Cell::new(usize::MAX)};}
fn reject_allocation(size: usize) -> bool {
    let nth = ALLOCATION_STEP
        .try_with(|s| {
            let (count, fail) = s.get();
            if fail == 0 {
                return false;
            }
            s.set((count + 1, fail));
            count + 1 == fail
        })
        .unwrap_or(false);
    let exhausted = REMAINING_BYTES
        .try_with(|left| {
            let n = left.get();
            if n == usize::MAX {
                return false;
            }
            if size > n {
                true
            } else {
                left.set(n - size);
                false
            }
        })
        .unwrap_or(false);
    nth || exhausted || size >= REJECT_AT.load(Ordering::Relaxed)
}

unsafe impl GlobalAlloc for Budget {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if reject_allocation(layout.size()) {
            std::ptr::null_mut()
        } else {
            System.alloc(layout)
        }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        System.dealloc(p, layout)
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if reject_allocation(size) {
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

#[test]
fn sinkhorn_returns_an_error_at_each_allocation() {
    let _guard = TEST_LOCK.lock().unwrap();
    for method in [
        ot_core::sinkhorn::Method::Log,
        ot_core::sinkhorn::Method::Dense,
    ] {
        for cost in [[0.0, 1.0, 2.0, 0.0, 3.0, 1.0], [1000.0; 6]] {
            let opts = ot_core::sinkhorn::SinkhornOptions {
                method,
                max_iter: 3,
                ..Default::default()
            };
            let solve = || ot_core::sinkhorn::sinkhorn(&[0.4, 0.6], &[0.2, 0.3, 0.5], &cost, &opts);
            ALLOCATION_STEP.with(|s| s.set((0, usize::MAX)));
            let baseline = solve();
            let count = ALLOCATION_STEP.with(|s| {
                let (n, _) = s.get();
                s.set((0, 0));
                n
            });
            assert!(baseline.is_ok());
            for fail in 1..=count {
                eprintln!("{method:?}: refusing allocation {fail}/{count}");
                ALLOCATION_STEP.with(|s| s.set((0, fail)));
                let result = solve();
                ALLOCATION_STEP.with(|s| s.set((0, 0)));
                assert!(
                    matches!(result, Err(ot_core::OtError::Allocation { .. })),
                    "allocation {fail} must return typed Err"
                );
                assert!(solve().is_ok());
            }
        }
    }
}

#[test]
fn capacity_error_can_be_formatted_when_allocations_are_refused() {
    use core::fmt::Write;
    struct Count(usize);
    impl core::fmt::Write for Count {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            self.0 += s.len();
            Ok(())
        }
    }
    let _guard = TEST_LOCK.lock().unwrap();
    let error = ot_core::OtError::Allocation {
        phase: "cost",
        requested_bytes: 1048576,
    };
    let mut output = Count(0);
    REJECT_AT.store(1, Ordering::Relaxed);
    let result = write!(&mut output, "{error}");
    REJECT_AT.store(usize::MAX, Ordering::Relaxed);
    assert!(result.is_ok());
    assert!(output.0 > 20);
}

#[test]
fn sorted_transport_fits_a_two_support_buffer_allocation_budget() {
    let _guard = TEST_LOCK.lock().unwrap();
    let x: Vec<f64> = (0..64).map(|i| i as f64).collect();
    let a = vec![1.0; 64];
    // Two (value,index) buffers fit; a second index-buffer copy does not.
    // Budget is total bytes requested during the call, not host free memory.
    REMAINING_BYTES.with(|b| b.set(40 * x.len()));
    let result = ot_core::one_d::wasserstein_1d(&x, &x, &a, &a, 1.0);
    REMAINING_BYTES.with(|b| b.set(usize::MAX));
    assert_eq!(result, Ok(0.0));
}
