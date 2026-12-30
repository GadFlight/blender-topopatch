// SPDX-License-Identifier: CC0-1.0
//! The `_analysis` Python extension module. Every binding lives in the engine crate
//! (`topopatch-analysis`); this crate only exports the module's entry point.
use pyo3::prelude::*;

#[pymodule]
fn _analysis(module: &Bound<'_, PyModule>) -> PyResult<()> {
    engine::register(module)
}
