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

/// The wasm32 single-allocation ceiling, independent of linear memory size.
pub const SINGLE_ALLOCATION_LIMIT: u64 = i32::MAX as u64;

/// Requested bytes when an array cannot have a wasm32 Rust Layout.
/// Counts and products stay wide even on wasm32. Zero-sized arrays need no buffer.
#[inline(always)]
pub fn excess_bytes<T>(count: u64) -> Option<u64> {
    let bytes = count.saturating_mul(core::mem::size_of::<T>() as u64);
    (bytes > SINGLE_ALLOCATION_LIMIT).then_some(bytes)
}

#[cfg(target_arch = "wasm32")]
static CAPACITY: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];

/// Whether a panic's payload is the standard library's "capacity overflow":
/// a buffer whose size has no `Layout` on the target (on wasm32, more than
/// 2,147,483,647 bytes), refused before the allocator sees it.
pub fn capacity_overflow(payload: &(dyn core::any::Any + Send)) -> bool {
    const MESSAGE: &str = "capacity overflow";
    payload
        .downcast_ref::<&str>()
        .is_some_and(|m| *m == MESSAGE)
        || payload
            .downcast_ref::<String>()
            .is_some_and(|m| m == MESSAGE)
}

/// Installs, once, the panic hook that reports a [`capacity_overflow`]
/// panic, a buffer grown past the ceiling on a path whose size is not
/// checked, in the capacity record, as a refusal of at least 2^31 bytes
/// with alignment 0 (size not known) in the current phase: the host then
/// reports it as it reports a checked refusal. Any other panic leaves the
/// record empty. A module calls this on entry to every export.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub fn install_capacity_hook() {
    // Unshared wasm runs one thread: a flag is enough (and, unlike
    // `Once::call_once`, puts no caller location into the module).
    static INSTALLED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
    if !INSTALLED.swap(true, Ordering::Relaxed) {
        std::panic::set_hook(Box::new(|info| {
            if capacity_overflow(info.payload()) {
                record_capacity_overflow();
            }
        }));
    }
}

#[cfg(target_arch = "wasm32")]
#[cold]
fn record_capacity_overflow() {
    CAPACITY[0].store(1 << 31, Ordering::Relaxed);
    CAPACITY[1].store(0, Ordering::Relaxed);
    CAPACITY[2].store(0, Ordering::Relaxed);
    CAPACITY[3].store(get(), Ordering::Relaxed);
    CAPACITY[4].store(core::arch::wasm32::memory_size::<0>(), Ordering::Relaxed);
}

/// Separate record for Layout refusals: byte low/high words, alignment, phase, pages.
#[cfg(target_arch = "wasm32")]
pub fn capacity_record() -> *const AtomicUsize {
    CAPACITY.as_ptr()
}

/// Refuse before narrowing a capacity or entering Vec's capacity-overflow panic.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub fn checked_count<T>(count: u64) -> usize {
    if let Some(bytes) = excess_bytes::<T>(count) {
        refuse(bytes, core::mem::align_of::<T>());
    }
    count as usize
}

#[cfg(target_arch = "wasm32")]
#[cold]
fn refuse(bytes: u64, align: usize) -> ! {
    CAPACITY[0].store(bytes as usize, Ordering::Relaxed);
    CAPACITY[1].store((bytes >> 32) as usize, Ordering::Relaxed);
    CAPACITY[2].store(align, Ordering::Relaxed);
    CAPACITY[3].store(get(), Ordering::Relaxed);
    CAPACITY[4].store(core::arch::wasm32::memory_size::<0>(), Ordering::Relaxed);
    core::arch::wasm32::unreachable()
}

/// Vec allocation with a wide wasm count; native expansion is the original Vec call.
#[macro_export]
macro_rules! capacity_vec {
    ($native:expr, $wide:expr) => {{
        #[cfg(not(target_arch = "wasm32"))]
        {
            Vec::with_capacity($native)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _count_type = || -> usize { $native };
            $crate::with_capacity($wide)
        }
    }};
}

/// Repeated Vec allocation with the same native specialization as vec!.
#[macro_export]
macro_rules! capacity_repeat {
    ($value:expr, $native:expr, $wide:expr) => {{
        #[cfg(not(target_arch = "wasm32"))]
        {
            vec![$value; $native]
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _count_type = || -> usize { $native };
            let value = $value;
            let count = $crate::count_for_value(&value, $wide);
            vec![value; count]
        }
    }};
}

/// Reserve with a wide total-size check, retaining Vec's native growth policy.
#[macro_export]
macro_rules! capacity_reserve {
    ($vec:expr, $native:expr, $wide:expr, $method:ident) => {{
        #[cfg(target_arch = "wasm32")]
        $crate::check_reserve(&$vec, $wide, stringify!($method).ends_with("exact"));
        $vec.$method($native);
    }};
}

/// Allocate a checked capacity (wasm only).
#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub fn with_capacity<T>(count: u64) -> Vec<T> {
    Vec::with_capacity(checked_count::<T>(count))
}

/// Infer the repeated element's type without cloning or allocating it.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub fn count_for_value<T>(_: &T, count: u64) -> usize {
    checked_count::<T>(count)
}

/// Check a reservation's total capacity before Vec tries its Layout.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub fn check_reserve<T>(vec: &Vec<T>, additional: u64, exact: bool) {
    if additional <= (vec.capacity() - vec.len()) as u64 {
        return;
    }
    let required = (vec.len() as u64).saturating_add(additional);
    let target = if exact {
        required
    } else {
        // RawVec's amortized growth: max(required, 2*capacity, MIN_NON_ZERO_CAP).
        let minimum = if core::mem::size_of::<T>() == 1 {
            8
        } else if core::mem::size_of::<T>() <= 1024 {
            4
        } else {
            1
        };
        required.max((vec.capacity() as u64) * 2).max(minimum)
    };
    checked_count::<T>(target);
}

/// Resize with a checked wide count on wasm; native code is unchanged.
#[macro_export]
macro_rules! capacity_resize {
    ($vec:expr, $native:expr, $wide:expr, $value:expr) => {{
        #[cfg(not(target_arch = "wasm32"))]
        $vec.resize($native, $value);
        #[cfg(target_arch = "wasm32")]
        {
            let _count_type = || -> usize { $native };
            let count = $crate::count_for_vec(&$vec, $wide);
            $vec.resize(count, $value);
        }
    }};
}

/// Infer a buffer's element type for a checked replacement length.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub fn count_for_vec<T>(vec: &Vec<T>, count: u64) -> usize {
    checked_count::<T>(count);
    if count > vec.len() as u64 {
        check_reserve(vec, count - vec.len() as u64, false);
    }
    count as usize
}

/// Retain the existing fallible path while recording Layout overflow on wasm.
#[macro_export]
macro_rules! capacity_try_reserve {
    ($vec:expr, $native:expr, $wide:expr, $method:ident) => {{
        #[cfg(target_arch = "wasm32")]
        $crate::check_reserve(&$vec, $wide, stringify!($method).ends_with("exact"));
        $vec.$method($native)
    }};
}

/// Collect a Vec after checking its up-front iterator reservation on wasm.
#[macro_export]
macro_rules! capacity_collect {
    ($iterator:expr) => {{
        #[cfg(not(target_arch = "wasm32"))]
        {
            ($iterator).collect::<Vec<_>>()
        }
        #[cfg(target_arch = "wasm32")]
        {
            $crate::collect($iterator)
        }
    }};
}

/// Check the iterator's lower size hint, which Vec uses for initial capacity.
/// Unknown later growth remains the allocator's responsibility.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
pub fn collect<T>(iterator: impl Iterator<Item = T>) -> Vec<T> {
    checked_count::<T>(iterator.size_hint().0 as u64);
    iterator.collect()
}

#[cfg(test)]
mod tests {
    use super::capacity_overflow;

    /// The panic of a buffer too large to lay out is told apart from every
    /// other panic.
    #[test]
    fn a_capacity_overflow_panic_is_told_apart() {
        let caught = |f: fn() -> usize| std::panic::catch_unwind(f).unwrap_err();
        let reserved = caught(|| Vec::<u64>::with_capacity(usize::MAX).len());
        let grown = caught(|| {
            let mut v = vec![0u32; 4];
            v.reserve(usize::MAX - 2);
            v.len()
        });
        let repeated = caught(|| vec![0u16; usize::MAX].len());
        for payload in [&reserved, &grown, &repeated] {
            assert!(capacity_overflow(payload.as_ref()));
        }
        let index = caught(|| {
            let v: Vec<u8> = Vec::new();
            v[std::hint::black_box(1)] as usize
        });
        assert!(!capacity_overflow(index.as_ref()));
        assert!(!capacity_overflow(
            caught(|| panic!("capacity overflows")).as_ref()
        ));
    }
}
