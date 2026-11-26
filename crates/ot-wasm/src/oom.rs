//! wasm-only null-allocation telemetry. No allocation, formatting, or JS call
//! is permitted on the failure path. The host reads this record after a trap.
use std::alloc::{GlobalAlloc, Layout, System};

struct Recording;
#[global_allocator]
static ALLOCATOR: Recording = Recording;
// ABI: requested bytes, alignment, function id, phase id (0 = allocator),
// committed wasm pages. JS clears requested bytes at each outer call.
static mut RECORD: [usize; 5] = [0; 5];

#[inline(always)]
pub(crate) fn enter(id: usize, phase: usize) {
    // A capacity-overflow panic is reported as TOO_LARGE (memory-phase).
    memory_phase::install_capacity_hook();
    // Single-threaded wasm only: no shared-memory/atomics build is supported.
    unsafe {
        core::ptr::write_volatile(core::ptr::addr_of_mut!(RECORD).cast::<usize>().add(2), id);
        memory_phase::set(phase)
    };
}

#[cold]
unsafe fn failed(size: usize, align: usize) {
    let p = core::ptr::addr_of_mut!(RECORD).cast::<usize>();
    unsafe {
        p.write_volatile(size);
        p.add(1).write_volatile(align);
        p.add(3).write_volatile(memory_phase::get());
        p.add(4)
            .write_volatile(core::arch::wasm32::memory_size::<0>());
    }
}

unsafe impl GlobalAlloc for Recording {
    #[inline(never)]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if p.is_null() {
            unsafe { failed(layout.size(), layout.align()) };
        }
        p
    }
    #[inline(never)]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if p.is_null() {
            unsafe { failed(layout.size(), layout.align()) };
        }
        p
    }
    #[inline(never)]
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let next = unsafe { System.realloc(p, layout, size) };
        if next.is_null() {
            unsafe { failed(size, layout.align()) };
        }
        next
    }
    #[inline(never)]
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn __oom_record() -> *const usize {
    core::ptr::addr_of!(RECORD).cast()
}

// Input copies are the one cheap fallible allocation boundary. Use the same
// allocator: a refused reservation returns zero without invoking the OOM handler.
// The generated shim owns successful copies and frees them with System.
#[unsafe(no_mangle)]
pub extern "C" fn oom_reserve(elements: usize, width: usize) -> *mut u8 {
    let Some(size) = elements.checked_mul(width) else {
        return core::ptr::null_mut();
    };
    if size == 0 && width.is_power_of_two() {
        return width as *mut u8;
    }
    let Ok(layout) = Layout::from_size_align(size, width) else {
        return core::ptr::null_mut();
    };
    unsafe { ALLOCATOR.alloc(layout) }
}

/// Layout-refusal record, separate from null-allocation telemetry.
#[unsafe(no_mangle)]
pub extern "C" fn __capacity_record() -> *const core::sync::atomic::AtomicUsize {
    memory_phase::capacity_record()
}
