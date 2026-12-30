// SPDX-License-Identifier: CC0-1.0
//! Topopatch's optional native engine: owned mesh capture, planning, search and screening
//! behind the Python `analysis_engine.Engine` protocol, which keeps a Python fallback.
use pyo3::prelude::*;
pub use topopatch_bands::band_build;
pub use topopatch_base::{
    Point, Point64, PointTuple64, Position, budget, candidate_archive, candidate_audit, circle_fit,
    digest, domains, errors, face_checks, fill, fill_options, fill_score, orbits, row_case,
    screening, tessellation, validation, vector, virtual_graph,
};
pub use topopatch_disk::{
    disk_prepare, local_relaxation, polygon_fit, recovery_disk, surface_rows,
};
pub use topopatch_fill::{
    band_recovery, material_disk, material_flow, material_layout, material_recovery,
    material_strips,
};
pub use topopatch_rows::{disk_input, row_source, unfold};
pub use topopatch_shapes::{
    band_field, circle_construction, circle_copies, circle_goal, circle_relax, circle_source_relax,
    density_inset, goal_surface, material_contours, material_crossings, material_domains,
    material_source, path_reflection, path_route, path_spline, path_validation, row_mesh,
    surface_field,
};
pub mod surface_projector;
pub mod work_queue;
pub use topopatch_mesh::{
    area, band_intersection, flow_returns, geometric, mesh_measure, repair_topology,
    source_reflection, splice,
};
pub use topopatch_search::{
    adaptive, area_fit, border_recovery, boundary_fill, clipped_grid, clone_plan, density_band,
    diffusion, dome, explore, flow, inner, layout, neighborhood, physical_relax,
};
mod band_relax;
mod circle_coordinates;
mod circle_finish;
mod circle_patch;
mod face_set;
pub mod fill_origins;
pub mod mesh_input;
mod path_finish;
pub mod point_index;
mod polygon_shape;
pub mod py_base;
pub mod py_errors;
mod py_fill;
pub mod reflection;
pub mod region;
pub mod region_conform;
pub mod region_context;
pub mod region_relax;
pub mod result_quality;
pub mod source_constraints;

/// Fill the `_analysis` Python module, which `crates/extension` exports.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add(
        "SolveError",
        module.py().get_type::<py_errors::SolveError>(),
    )?;
    // Must equal `INTERFACE` in analysis_engine.py; raise both when an export changes.
    module.add("INTERFACE", 163)?;
    module.add_function(wrap_pyfunction!(fill_origins::fill_origins, module)?)?;
    module.add_class::<py_base::Digest>()?;
    module.add_class::<py_base::PyPosition>()?;
    module.add_function(wrap_pyfunction!(py_base::start_candidates, module)?)?;
    module.add_function(wrap_pyfunction!(py_base::discard_candidates, module)?)?;
    module.add_function(wrap_pyfunction!(py_base::finish_candidates, module)?)?;
    module.add_function(wrap_pyfunction!(py_base::set_surface_fit, module)?)?;
    module.add_function(wrap_pyfunction!(py_base::set_score_weights, module)?)?;
    module.add_class::<py_base::SurfaceSettings>()?;
    module.add_function(wrap_pyfunction!(py_base::set_fill_elapsed, module)?)?;
    module.add_function(wrap_pyfunction!(face_set::free_face_set, module)?)?;
    module.add_class::<py_errors::Failure>()?;
    module.add_function(wrap_pyfunction!(py_errors::failure_details, module)?)?;
    module.add("MIRROR_DISTANCE", reflection::MIRROR_DISTANCE)?;
    module.add(
        "EngineError",
        module.py().get_type::<py_errors::EngineError>(),
    )?;
    module.add(
        "ReflectionError",
        module.py().get_type::<py_errors::ReflectionError>(),
    )?;
    module.add_function(wrap_pyfunction!(point_index::nearest_rows, module)?)?;
    module.add_function(wrap_pyfunction!(point_index::matching_faces, module)?)?;
    module.add_function(wrap_pyfunction!(
        surface_projector::attribute_samples,
        module
    )?)?;
    module.add_class::<work_queue::PyExpanded>()?;
    module.add_class::<region_context::PyRegionContext>()?;
    module.add_class::<source_constraints::SourceConstraints>()?;
    module.add_function(wrap_pyfunction!(reflection::mesh_reflection_maps, module)?)?;
    module.add_class::<mesh_input::PyMeshInput>()?;
    module.add_class::<mesh_input::IndexBuffer>()?;
    module.add_class::<mesh_input::MeshBuffer>()?;
    module.add_class::<region::plan::RepairPlan>()?;
    module.add_class::<py_fill::PyDensityBrowser>()?;
    Ok(())
}
