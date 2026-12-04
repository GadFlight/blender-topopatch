//! Topopatch's optional native engine: owned mesh capture, planning, search and screening
//! behind the Python `analysis_engine.Engine` protocol, which keeps a Python fallback.
use pyo3::prelude::*;
mod adaptive;
mod allocation;
mod area;
mod area_fit;
mod band_build;
mod band_chart;
mod band_intersection;
mod band_relax;
mod border_recovery;
mod boundary_fill;
mod budget;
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
mod flow;
mod full_search;
mod geometric;
mod goal_projection;
mod graph_context;
mod inner;
mod layout;
mod local_relaxation;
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
mod surface_coordinates;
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
    module.add("INTERFACE", 108)?;
    module.add_class::<digest::Digest>()?;
    module.add_function(wrap_pyfunction!(budget::set_surface_tolerance, module)?)?;
    module.add_function(wrap_pyfunction!(budget::set_fill_elapsed, module)?)?;
    module.add_function(wrap_pyfunction!(face_set::free_face_set, module)?)?;
    module.add_function(wrap_pyfunction!(
        region_context::images::face_cycle_keys,
        module
    )?)?;
    module.add_class::<errors::Failure>()?;
    module.add_function(wrap_pyfunction!(errors::failure_details, module)?)?;
    module.add("MIRROR_DISTANCE", reflection::MIRROR_DISTANCE)?;
    module.add("EngineError", module.py().get_type::<errors::EngineError>())?;
    module.add(
        "ReflectionError",
        module.py().get_type::<errors::ReflectionError>(),
    )?;
    module.add_function(wrap_pyfunction!(screening::suspect_faces, module)?)?;
    module.add_function(wrap_pyfunction!(face_checks::intrinsic_faces, module)?)?;
    module.add_function(wrap_pyfunction!(coarse::expand_coarse, module)?)?;
    module.add_function(wrap_pyfunction!(concentric::concentric_layout, module)?)?;
    module.add_function(wrap_pyfunction!(concentric::concentric_candidate, module)?)?;
    module.add_function(wrap_pyfunction!(screening::suspect_indexed, module)?)?;
    module.add_function(wrap_pyfunction!(validation::candidate_possible, module)?)?;
    module.add_function(wrap_pyfunction!(validation::quad_checks, module)?)?;
    module.add_function(wrap_pyfunction!(validation::trial_checks, module)?)?;
    module.add_function(wrap_pyfunction!(band_intersection::band_valid, module)?)?;
    module.add_function(wrap_pyfunction!(goal_projection::flat_frame, module)?)?;
    module.add_function(wrap_pyfunction!(validation::checked_faces, module)?)?;
    module.add_function(wrap_pyfunction!(partition::boundary_partitions, module)?)?;
    module.add_function(wrap_pyfunction!(diffusion::solve_diffusion, module)?)?;
    module.add_function(wrap_pyfunction!(material_layout::material_reflect, module)?)?;
    module.add_function(wrap_pyfunction!(point_index::nearest_rows, module)?)?;
    module.add_function(wrap_pyfunction!(point_index::matching_faces, module)?)?;
    module.add_function(wrap_pyfunction!(
        surface_projector::attribute_samples,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(material_layout::material_domains, module)?)?;
    module.add_function(wrap_pyfunction!(
        material_crossings::material_crossings,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(density_inset::density_stop, module)?)?;
    module.add_function(wrap_pyfunction!(
        density_inset::density_neighborhoods,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(material_strips::material_strips, module)?)?;
    module.add_function(wrap_pyfunction!(material_layout::material_repairs, module)?)?;
    module.add_function(wrap_pyfunction!(material_layout::material_choices, module)?)?;
    module.add_function(wrap_pyfunction!(
        material_layout::material_assemble,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        material_layout::material_diagonals,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(material_layout::material_layout, module)?)?;
    module.add_function(wrap_pyfunction!(flow::score_candidates, module)?)?;
    module.add_function(wrap_pyfunction!(inner::circularize, module)?)?;
    module.add_function(wrap_pyfunction!(flow::rank_quad_candidates, module)?)?;
    module.add_class::<explore::Neighborhood>()?;
    module.add_class::<explore::RotationPlan>()?;
    module.add_class::<work_queue::LayoutQueue>()?;
    module.add_class::<mixed_positions::EarPositions>()?;
    module.add_class::<search_boundary::SearchBoundary>()?;
    module.add_class::<goal_projection::GoalProjection>()?;
    module.add_class::<graph_context::GraphContext>()?;
    module.add_class::<border_recovery::BorderRecoveries>()?;
    module.add_function(wrap_pyfunction!(
        search_boundary::retained_boundary,
        module
    )?)?;
    module.add_class::<dome::DomeProjector>()?;
    module.add_function(wrap_pyfunction!(clipped_grid::has_clipped_grid, module)?)?;
    module.add_class::<work_queue::Fitted>()?;
    module.add_class::<work_queue::Expanded>()?;
    module.add_class::<coarse_queue::CoarseQueue>()?;
    module.add_class::<adaptive::RankedPreview>()?;
    module.add_class::<adaptive::FullResolutionQueue>()?;
    module.add_class::<adaptive::PreviewPortfolio>()?;
    module.add_class::<adaptive::PreviewFits>()?;
    module.add_class::<preview_plan::FullPlan>()?;
    module.add_class::<preview_plan::DeferredQueue>()?;
    module.add_class::<explore::RotationQueue>()?;
    module.add_class::<region::Region>()?;
    module.add_class::<region_context::RegionContext>()?;
    module.add_class::<disk_input::DiskInput>()?;
    module.add_class::<source_constraints::SourceConstraints>()?;
    module.add_class::<circle_finish::CircleFinished>()?;
    module.add_class::<region_context::recovery::RecoverySearch>()?;
    module.add_function(wrap_pyfunction!(reflection::retains_reflection, module)?)?;
    module.add_function(wrap_pyfunction!(validation::repair_faces_valid, module)?)?;
    module.add_function(wrap_pyfunction!(reflection::reflection_maps, module)?)?;
    module.add_function(wrap_pyfunction!(reflection::mesh_reflection_maps, module)?)?;
    module.add_function(wrap_pyfunction!(physical_relax::smooth_patch, module)?)?;
    module.add_function(wrap_pyfunction!(density_inset::inset_search, module)?)?;
    module.add_function(wrap_pyfunction!(density_plan::minimum_quads, module)?)?;
    module.add_function(wrap_pyfunction!(concentric::fan_center, module)?)?;
    module.add_function(wrap_pyfunction!(concentric_grid::fixed_rings, module)?)?;
    module.add_function(wrap_pyfunction!(concentric_grid::loops_layout, module)?)?;
    module.add_class::<diffusion::Diffusion>()?;
    module.add_class::<repair_topology::RepairContext>()?;
    module.add_class::<mesh_input::MeshInput>()?;
    module.add_class::<mesh_input::IndexBuffer>()?;
    module.add_class::<mesh_input::MeshBuffer>()?;
    module.add_class::<region::plan::RepairPlan>()?;
    module.add_class::<surface_coordinates::Chart>()?;
    module.add_class::<surface_projector::SurfaceProjector>()?;
    module.add_class::<rim_quality::RimQueue>()?;
    module.add_class::<density_plan::DensityPlan>()?;
    module.add_class::<density_plan::DensityQueue>()?;
    module.add_class::<density_inset::InsetCache>()?;
    module.add_class::<density_inset::DensityBrowser>()?;
    module.add_function(wrap_pyfunction!(rim_quality::score_layout, module)?)?;
    module.add_function(wrap_pyfunction!(neighborhood::adaptive_boundary, module)?)?;
    module.add_class::<area::PolygonArea>()?;
    module.add_class::<local_relaxation::LocalRelaxation>()?;
    module.add_function(wrap_pyfunction!(circle_fit::circle_fit, module)?)?;
    module.add_function(wrap_pyfunction!(tessellation::tessellate, module)?)?;
    module.add_function(wrap_pyfunction!(mesh_input::selected_rows, module)?)?;
    module.add_function(wrap_pyfunction!(density_quality::density_quality, module)?)?;
    module.add_function(wrap_pyfunction!(virtual_graph::graph_prepared, module)?)?;
    module.add_function(wrap_pyfunction!(virtual_graph::graph_with_face, module)?)?;
    module.add_class::<orbits::Orbits>()?;
    Ok(())
}
