// SPDX-License-Identifier: CC0-1.0
//! Layout generation and search: candidate layouts, their queues and fitting, flow and
//! quality ranking, surface projection and the density plans.
pub use topopatch_base::{
    Point, Point64, PointTuple64, Position, budget, candidate_archive, candidate_audit, circle_fit,
    digest, domains, errors, face_checks, fill, fill_options, fill_score, orbits, row_case,
    screening, tessellation, validation, vector, virtual_graph,
};
pub use topopatch_mesh::{
    area, band_intersection, flow_returns, geometric, mesh_input, mesh_measure, point_index,
    reflection, region_context, repair_topology, source_constraints, source_reflection, splice,
};
pub mod adaptive;
pub mod area_fit;
pub mod border_recovery;
pub mod boundary_fill;
pub mod clipped_grid;
pub mod clone_plan;
pub mod density_band;
pub mod diffusion;
pub mod dome;
pub mod explore;
pub mod flow;
pub mod inner;
pub mod known;
pub mod layout;
pub mod neighborhood;
pub mod physical_relax;
pub mod region_adapt;
pub mod region_bands;
pub mod region_images;
pub mod region_quality;
pub mod region_selection;
pub mod result_quality;
pub mod seam_crossings;
pub mod stray_faces;
mod stretch_relax;
pub mod surface_projector;
pub mod work_queue;
