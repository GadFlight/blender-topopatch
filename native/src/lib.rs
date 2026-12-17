// SPDX-License-Identifier: CC0-1.0
//! Topopatch's optional native engine: owned mesh capture, planning, search and screening
//! behind the Python `analysis_engine.Engine` protocol, which keeps a Python fallback.
use pyo3::prelude::*;
mod adaptive;
mod allocation;
mod area;
mod area_fit;
mod band_build;
mod band_field;
mod band_goal;
mod band_intersection;
mod band_relax;
mod border_recovery;
mod boundary_fill;
mod budget;
mod candidate_archive;
mod candidate_audit;
mod circle_construction;
mod circle_coordinates;
mod circle_finish;
mod circle_fit;
mod circle_goal;
mod circle_patch;
mod circle_relax;
mod circle_replace;
mod circle_source_relax;
mod circle_transition;
mod clipped_grid;
mod clone_plan;
mod coarse;
mod coarse_queue;
mod completed_relax;
mod concentric;
mod concentric_grid;
mod density_inset;
mod density_plan;
mod density_quality;
mod diffusion;
mod digest;
mod disk_input;
mod dome;
mod errors;
mod explore;
mod face_checks;
mod face_set;
mod fill_origins;
mod fill_score;
mod flow;
mod full_search;
mod geometric;
mod goal_projection;
mod graph_context;
mod inner;
mod layout;
mod local_relaxation;
mod material_contours;
mod material_crossings;
mod material_layout;
mod material_source;
mod material_strips;
mod mesh_input;
mod mesh_measure;
mod mixed_layout;
mod mixed_positions;
mod mixed_search;
mod neighborhood;
mod orbits;
mod partition;
mod path_finish;
mod path_reflection;
mod path_route;
mod path_spline;
mod path_validation;
mod physical_relax;
mod point_index;
mod pole_grid;
mod polygon_fit;
mod polygon_shape;
mod preview_plan;
mod reflection;
mod region;
mod region_conform;
mod region_context;
mod region_relax;
mod repair_topology;
mod result_quality;
mod rim_quality;
mod screening;
mod search_boundary;
mod simple_grid;
mod source_constraints;
mod source_reflection;
mod splice;
mod surface_field;
mod surface_projector;
mod surface_spacing;
mod tessellation;
mod three_sided;
mod validation;
mod vector;
mod virtual_graph;
mod work_queue;

#[cfg(test)]
#[path = "../../tests/native_search.rs"]
mod native_search_tests;

#[cfg(test)]
#[path = "../../tests/tessellation.rs"]
mod tessellation_tests;

type Point = [f32; 3];
type Point64 = [f64; 3];
/// An f64 point as the tuple PyO3 converts to and from a Python `(x, y, z)`.
type PointTuple64 = (f64, f64, f64);

#[pymodule]
fn _analysis(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(allocation::allocation_snapshot, module)?)?;
    let solve_error = module.py().get_type::<errors::SolveError>();
    // The class default: only a queue admission's failure identifies its job.
    solve_error.setattr("job_id", module.py().None())?;
    module.add("SolveError", solve_error)?;
    // Must equal `INTERFACE` in analysis_engine.py; raise both when an export changes.
    module.add("INTERFACE", 149)?;
    module.add_function(wrap_pyfunction!(fill_origins::fill_origins, module)?)?;
    module.add_class::<digest::Digest>()?;
    module.add_function(wrap_pyfunction!(candidate_audit::start_candidates, module)?)?;
    module.add_function(wrap_pyfunction!(
        candidate_audit::discard_candidates,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        candidate_audit::finish_candidates,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(budget::set_surface_fit, module)?)?;
    module.add_function(wrap_pyfunction!(budget::set_fill_elapsed, module)?)?;
    module.add_function(wrap_pyfunction!(face_set::free_face_set, module)?)?;
    module.add_class::<errors::Failure>()?;
    module.add_function(wrap_pyfunction!(errors::failure_details, module)?)?;
    module.add("MIRROR_DISTANCE", reflection::MIRROR_DISTANCE)?;
    module.add("EngineError", module.py().get_type::<errors::EngineError>())?;
    module.add(
        "ReflectionError",
        module.py().get_type::<errors::ReflectionError>(),
    )?;
    module.add_function(wrap_pyfunction!(point_index::nearest_rows, module)?)?;
    module.add_function(wrap_pyfunction!(point_index::matching_faces, module)?)?;
    module.add_function(wrap_pyfunction!(
        surface_projector::attribute_samples,
        module
    )?)?;
    module.add_class::<work_queue::Expanded>()?;
    module.add_class::<region_context::RegionContext>()?;
    module.add_class::<source_constraints::SourceConstraints>()?;
    module.add_class::<circle_finish::CircleFinished>()?;
    module.add_function(wrap_pyfunction!(reflection::mesh_reflection_maps, module)?)?;
    module.add_class::<mesh_input::MeshInput>()?;
    module.add_class::<mesh_input::IndexBuffer>()?;
    module.add_class::<mesh_input::MeshBuffer>()?;
    module.add_class::<region::plan::RepairPlan>()?;
    module.add_class::<density_inset::DensityBrowser>()?;
    Ok(())
}
