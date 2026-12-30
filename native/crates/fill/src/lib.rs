// SPDX-License-Identifier: CC0-1.0
//! Material fills and the finishing of band and material fills, above the disk and band
//! crates.
pub use topopatch_bands::band_build;
pub use topopatch_base::{
    Point, Point64, PointTuple64, Position, budget, candidate_archive, candidate_audit, circle_fit,
    digest, domains, errors, face_checks, fill, fill_options, fill_score, orbits, row_case,
    screening, tessellation, validation, vector, virtual_graph,
};
pub use topopatch_disk::{
    disk_prepare, local_relaxation, polygon_fit, recovery_disk, surface_rows,
};
pub use topopatch_mesh::{
    area, band_intersection, flow_returns, geometric, mesh_input, mesh_measure, point_index,
    reflection, region_context, repair_topology, source_constraints, source_reflection, splice,
};
pub use topopatch_rows::{disk_input, layout_checks, row_source};
pub use topopatch_search::{
    adaptive, area_fit, border_recovery, boundary_fill, clipped_grid, clone_plan, density_band,
    diffusion, dome, explore, flow, inner, layout, neighborhood, physical_relax, region_adapt,
    region_bands, region_images, region_quality, region_selection, result_quality, seam_crossings,
    surface_projector, work_queue,
};
pub use topopatch_shapes::{
    band_field, circle_construction, circle_copies, circle_goal, circle_relax, circle_source_relax,
    density_inset, material_contours, material_crossings, material_domains, material_source,
    path_reflection, path_route, path_spline, path_validation, row_mesh, surface_field,
};
pub mod band_recovery;
pub mod material_disk;
pub mod material_flow;
pub mod material_layout;
pub mod material_recovery;
pub mod material_strips;
