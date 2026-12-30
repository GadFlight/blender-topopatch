// SPDX-License-Identifier: CC0-1.0
//! Fill building blocks below the disk and band fills: circle and path rims, the surface
//! field, band goals, density inset rings, and material domains, crossings and contours.
pub use topopatch_base::{
    Point, Point64, PointTuple64, Position, budget, candidate_archive, candidate_audit, circle_fit,
    digest, domains, errors, face_checks, fill, fill_options, fill_score, orbits, row_case,
    screening, tessellation, validation, vector, virtual_graph,
};
pub use topopatch_mesh::{
    area, band_intersection, flow_returns, geometric, mesh_input, mesh_measure, point_index,
    reflection, region_context, repair_topology, source_constraints, source_reflection, splice,
};
pub use topopatch_search::{
    adaptive, area_fit, border_recovery, boundary_fill, clipped_grid, clone_plan, density_band,
    diffusion, dome, explore, flow, inner, layout, neighborhood, physical_relax, region_adapt,
    region_bands, region_images, region_quality, region_selection, result_quality,
    surface_projector, work_queue,
};
pub mod band_field;
pub mod circle_construction;
pub mod circle_copies;
pub mod circle_goal;
pub mod circle_relax;
pub mod circle_source_relax;
pub mod density_inset;
pub mod factor;
pub mod goal_surface;
pub mod material_contours;
pub mod material_crossings;
pub mod material_domains;
pub mod material_source;
pub mod path_reflection;
pub mod path_route;
pub mod path_spline;
pub mod path_validation;
pub mod row_mesh;
pub mod surface_field;
