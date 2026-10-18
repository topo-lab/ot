//! Allocation-free phase telemetry for unshared WebAssembly builds.
#![forbid(unsafe_code)]

#[cfg(target_arch = "wasm32")]
use core::sync::atomic::{AtomicUsize, Ordering};
#[cfg(target_arch = "wasm32")]
static PHASE: AtomicUsize = AtomicUsize::new(0);

/// Set the current large stage. With unshared wasm this is one i32 store.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub fn set(id: usize) {
    PHASE.store(id, Ordering::Relaxed);
}

/// Read the stage only when an allocation fails.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub fn get() -> usize {
    PHASE.load(Ordering::Relaxed)
}
