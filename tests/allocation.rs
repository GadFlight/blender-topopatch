// SPDX-License-Identifier: CC0-1.0
//! A private counter instance isolates allocator assertions from parallel Rust tests.
use super::tracking::Tracking;
use std::alloc::{GlobalAlloc, Layout};

#[test]
fn requested_bytes_survive_zeroing_growth_shrink_and_aligned_free() {
    let allocator = Tracking::new();
    let layout = Layout::from_size_align(64, 64).unwrap();
    // Each pointer is used only within its allocation and freed with its current layout.
    unsafe {
        let pointer = allocator.alloc_zeroed(layout);
        assert!(!pointer.is_null());
        assert_eq!(pointer as usize % 64, 0);
        assert!((0..64).all(|i| *pointer.add(i) == 0));
        pointer.write_bytes(17, 64);
        assert_eq!(allocator.snapshot(false), (64, 64, 1, 64, 0, 0));
        let pointer = allocator.realloc(pointer, layout, 128);
        assert!(!pointer.is_null());
        assert!((0..64).all(|i| *pointer.add(i) == 17));
        assert_eq!(allocator.snapshot(false), (128, 128, 1, 192, 1, 64));
        let pointer = allocator.realloc(pointer, Layout::from_size_align(128, 64).unwrap(), 32);
        assert!(!pointer.is_null());
        assert!((0..32).all(|i| *pointer.add(i) == 17));
        assert_eq!(allocator.snapshot(true), (32, 32, 1, 224, 2, 192));
        allocator.dealloc(pointer, Layout::from_size_align(32, 64).unwrap());
    }
    assert_eq!(allocator.snapshot(false), (0, 32, 1, 224, 2, 224));
}
