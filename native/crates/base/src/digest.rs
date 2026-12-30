// SPDX-License-Identifier: CC0-1.0
//! The result cache's input identity: BLAKE3, hashing large buffers on several threads.
//!
//! The digest names cache entries within one Blender session; it is not a security
//! boundary. The Python fallback keeps BLAKE2b, so the two engines' digests differ and
//! a cache filled by one is not reused by the other.
/// Below this size one thread is faster than splitting the work.
const PARALLEL_BYTES: usize = 1 << 20;

pub fn feed(hasher: &mut blake3::Hasher, data: &[u8]) {
    if data.len() >= PARALLEL_BYTES {
        hasher.update_rayon(data);
    } else {
        hasher.update(data);
    }
}
