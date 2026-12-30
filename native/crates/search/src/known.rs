// SPDX-License-Identifier: CC0-1.0
//! Finished results kept by key, so that searches reaching the same layout do not judge it again.
use crate::adaptive::Input;
use crate::errors::Error;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

/// The layout's own points and faces, bit for bit.
#[derive(Clone)]
pub struct Geometry(pub Arc<Input>);

impl Geometry {
    fn bits(&self) -> impl Iterator<Item = [u32; 3]> {
        self.0.points.iter().map(|p| p.map(f32::to_bits))
    }
}

impl PartialEq for Geometry {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || self.0.boundary == other.0.boundary
                && self.0.points.len() == other.0.points.len()
                && self.0.faces == other.0.faces
                && self.bits().eq(other.bits())
    }
}

impl Eq for Geometry {}

impl Hash for Geometry {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.boundary.hash(state);
        for point in self.bits() {
            point.hash(state);
        }
        self.0.faces.hash(state);
    }
}

/// Finished results by key. Once their layouts hold `FACES` faces in all, no more are kept.
pub struct Known<K, V>(Mutex<Results<K, V>>);

struct Results<K, V> {
    by_key: HashMap<K, V>,
    faces: usize,
}

const FACES: usize = 1 << 16;

impl<K, V> Default for Known<K, V> {
    fn default() -> Self {
        Self(Mutex::new(Results {
            by_key: HashMap::new(),
            faces: 0,
        }))
    }
}

impl<K: Eq + Hash, V: Clone> Known<K, V> {
    pub fn get(&self, key: &K) -> Option<V> {
        self.0.lock().unwrap().by_key.get(key).cloned()
    }

    /// Keep `value` unless another thread was first, and return the one kept.
    pub fn keep(&self, key: K, faces: usize, value: V) -> V {
        let mut results = self.0.lock().unwrap();
        if let Some(first) = results.by_key.get(&key) {
            return first.clone();
        }
        if results.faces + faces <= FACES {
            results.faces += faces;
            results.by_key.insert(key, value.clone());
        }
        value
    }

    /// The result for `key`, or what `make` returns. A search that ran out of time is not kept,
    /// so a later one can finish it. Two threads may make the same result, which are then equal.
    pub fn result(
        &self,
        key: K,
        faces: usize,
        make: impl FnOnce() -> Result<V, Error>,
    ) -> Result<V, Error> {
        if let Some(value) = self.get(&key) {
            return Ok(value);
        }
        let value = make()?;
        Ok(self.keep(key, faces, value))
    }
}
