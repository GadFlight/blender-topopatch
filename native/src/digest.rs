// SPDX-License-Identifier: CC0-1.0
//! The result cache's input identity: BLAKE3, hashing large buffers on several threads.
//!
//! The digest names cache entries within one Blender session; it is not a security
//! boundary. The Python fallback keeps BLAKE2b, so the two engines' digests differ and
//! a cache filled by one is not reused by the other.
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Below this size one thread is faster than splitting the work.
const PARALLEL_BYTES: usize = 1 << 20;

fn feed(hasher: &mut blake3::Hasher, data: &[u8]) {
    if data.len() >= PARALLEL_BYTES {
        hasher.update_rayon(data);
    } else {
        hasher.update(data);
    }
}

#[pyclass(module = "_analysis")]
pub(crate) struct Digest(blake3::Hasher);

#[pymethods]
impl Digest {
    #[new]
    #[pyo3(signature = (data=b"".as_slice()))]
    fn new(py: Python<'_>, data: &[u8]) -> Self {
        let mut digest = Self(blake3::Hasher::new());
        digest.update(py, data);
        digest
    }

    fn update(&mut self, py: Python<'_>, data: &[u8]) {
        let hasher = &mut self.0;
        py.detach(|| feed(hasher, data));
    }

    fn digest<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.0.finalize().as_bytes())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn parallel_and_chunked_updates_match_one_serial_hash() {
        let data: Vec<u8> = (0..3_000_000u32)
            .map(|i| i.wrapping_mul(2_654_435_761) as u8)
            .collect();
        let mut parallel = blake3::Hasher::new();
        super::feed(&mut parallel, &data);
        let mut chunked = blake3::Hasher::new();
        for part in data.chunks(1000) {
            super::feed(&mut chunked, part);
        }
        let expected = blake3::hash(&data);
        assert_eq!(parallel.finalize(), expected);
        assert_eq!(chunked.finalize(), expected);
    }
}
