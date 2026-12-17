// SPDX-License-Identifier: CC0-1.0
//! Requested-byte accounting for an opt-in instrumented Rust allocator.
//!
//! Python/NumPy/Blender allocations and system allocator overhead are outside this
//! module. Normal builds use the ordinary allocator with no tracking branch or atomics.
use pyo3::prelude::*;

type Snapshot = (usize, usize, usize, usize, usize, usize);

#[cfg(feature = "allocation-profile")]
mod tracking {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    pub(crate) struct Tracking {
        live: AtomicUsize,
        peak: AtomicUsize,
        allocations: AtomicUsize,
        allocated: AtomicUsize,
        reallocations: AtomicUsize,
        freed: AtomicUsize,
    }
    impl Tracking {
        pub(crate) const fn new() -> Self {
            Self {
                live: AtomicUsize::new(0),
                peak: AtomicUsize::new(0),
                allocations: AtomicUsize::new(0),
                allocated: AtomicUsize::new(0),
                reallocations: AtomicUsize::new(0),
                freed: AtomicUsize::new(0),
            }
        }
        fn acquired(&self, bytes: usize) {
            self.allocated.fetch_add(bytes, SeqCst);
            let live = self.live.fetch_add(bytes, SeqCst) + bytes;
            self.peak.fetch_max(live, SeqCst);
        }
        pub(crate) fn snapshot(&self, reset_peak: bool) -> super::Snapshot {
            let live = self.live.load(SeqCst);
            if reset_peak {
                // Reset only between operations after all earlier worker jobs have joined.
                self.peak.store(live, SeqCst);
            }
            (
                live,
                self.peak.load(SeqCst),
                self.allocations.load(SeqCst),
                self.allocated.load(SeqCst),
                self.reallocations.load(SeqCst),
                self.freed.load(SeqCst),
            )
        }
    }
    // SAFETY: every request is delegated unchanged to System. No returned pointer is
    // dereferenced here; atomic accounting neither allocates, locks nor unwinds.
    unsafe impl GlobalAlloc for Tracking {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            // SAFETY: GlobalAlloc's caller supplies a valid, nonzero allocation layout.
            let pointer = unsafe { System.alloc(layout) };
            if !pointer.is_null() {
                self.allocations.fetch_add(1, SeqCst);
                self.acquired(layout.size());
            }
            pointer
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            // SAFETY: the caller's valid layout is forwarded unchanged to System.
            let pointer = unsafe { System.alloc_zeroed(layout) };
            if !pointer.is_null() {
                self.allocations.fetch_add(1, SeqCst);
                self.acquired(layout.size());
            }
            pointer
        }
        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            // SAFETY: our allocations come from System; the caller supplies their live
            // pointer and original layout, with no remaining access after deallocation.
            unsafe { System.dealloc(pointer, layout) };
            self.live.fetch_sub(layout.size(), SeqCst);
            self.freed.fetch_add(layout.size(), SeqCst);
        }
        unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            // SAFETY: the caller supplies a live System allocation, its layout and a
            // valid new size. System preserves the old allocation on failure.
            let result = unsafe { System.realloc(pointer, layout, size) };
            if !result.is_null() {
                self.reallocations.fetch_add(1, SeqCst);
                self.allocated.fetch_add(size, SeqCst);
                self.freed.fetch_add(layout.size(), SeqCst);
                if size >= layout.size() {
                    let live =
                        self.live.fetch_add(size - layout.size(), SeqCst) + size - layout.size();
                    self.peak.fetch_max(live, SeqCst);
                } else {
                    self.live.fetch_sub(layout.size() - size, SeqCst);
                }
            }
            result
        }
    }
}

#[cfg(feature = "allocation-profile")]
#[global_allocator]
static ALLOCATOR: tracking::Tracking = tracking::Tracking::new();

#[pyfunction]
#[pyo3(signature=(reset_peak=false))]
pub(crate) fn allocation_snapshot(reset_peak: bool) -> Option<Snapshot> {
    #[cfg(feature = "allocation-profile")]
    {
        Some(ALLOCATOR.snapshot(reset_peak))
    }
    #[cfg(not(feature = "allocation-profile"))]
    {
        let _ = reset_peak;
        None
    }
}

#[cfg(all(test, feature = "allocation-profile"))]
#[path = "../../tests/allocation.rs"]
mod tests;
