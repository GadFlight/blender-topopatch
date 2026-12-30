// SPDX-License-Identifier: CC0-1.0
//! The Rust tests of the engine's computation crates (`native/crates`), linked against
//! `topopatch-fill` and the crates below it, so they compile while the engine crate does.
//! Each module tests one engine module through its public items.
#[path = "curled_strip.rs"]
mod curled_strip;
#[path = "density_inset.rs"]
mod density_inset;
#[path = "face_checks.rs"]
mod face_checks;
#[path = "inset_expiry.rs"]
mod inset_expiry;
#[path = "material_flow.rs"]
mod material_flow;
#[path = "material_seam.rs"]
mod material_seam;
#[path = "mirrored_grids.rs"]
mod mirrored_grids;
#[path = "native_area.rs"]
mod native_area;
#[path = "native_area_fit.rs"]
mod native_area_fit;
#[path = "native_band_build.rs"]
mod native_band_build;
#[path = "native_band_field.rs"]
mod native_band_field;
#[path = "native_band_intersection.rs"]
mod native_band_intersection;
#[path = "native_band_sectors.rs"]
mod native_band_sectors;
#[path = "native_candidate_archive.rs"]
mod native_candidate_archive;
#[path = "native_circle_fit.rs"]
mod native_circle_fit;
#[path = "native_circle_relax.rs"]
mod native_circle_relax;
#[path = "native_diffusion.rs"]
mod native_diffusion;
#[path = "native_diffusion_cancellation_tests.rs"]
mod native_diffusion_cancellation_tests;
#[path = "native_diffusion_unit.rs"]
mod native_diffusion_unit;
#[path = "native_digest.rs"]
mod native_digest;
#[path = "native_errors.rs"]
mod native_errors;
#[path = "native_fill_origins.rs"]
mod native_fill_origins;
#[path = "native_fill_score.rs"]
mod native_fill_score;
#[path = "native_flow.rs"]
mod native_flow;
#[path = "native_flow_unit.rs"]
mod native_flow_unit;
#[path = "native_geometric.rs"]
mod native_geometric;
#[path = "native_inner.rs"]
mod native_inner;
#[path = "native_layout_checks.rs"]
mod native_layout_checks;
#[path = "native_local_relaxation.rs"]
mod native_local_relaxation;
#[path = "native_material_disk.rs"]
mod native_material_disk;
#[path = "native_material_rotation.rs"]
mod native_material_rotation;
#[path = "native_mesh_input.rs"]
mod native_mesh_input;
#[path = "native_orbits.rs"]
mod native_orbits;
#[path = "native_polygon_fit.rs"]
mod native_polygon_fit;
#[path = "native_quad_validation.rs"]
mod native_quad_validation;
#[path = "native_reflected_contours.rs"]
mod native_reflected_contours;
#[path = "native_reflection.rs"]
mod native_reflection;
#[path = "native_result_quality.rs"]
mod native_result_quality;
#[path = "native_row_maps.rs"]
mod native_row_maps;
#[path = "native_screening.rs"]
mod native_screening;
#[path = "native_source_constraints.rs"]
mod native_source_constraints;
#[path = "native_source_context.rs"]
mod native_source_context;
#[path = "native_source_reflection.rs"]
mod native_source_reflection;
#[path = "native_surface_field.rs"]
mod native_surface_field;
#[path = "native_surface_rows.rs"]
mod native_surface_rows;
#[path = "native_triangle_distance.rs"]
mod native_triangle_distance;
#[path = "native_validation.rs"]
mod native_validation;
#[path = "native_vector.rs"]
mod native_vector;
#[path = "native_virtual_graph.rs"]
mod native_virtual_graph;
#[path = "neighborhood.rs"]
mod neighborhood;
#[path = "phase_reflection.rs"]
mod phase_reflection;
#[path = "physical_relax.rs"]
mod physical_relax;
#[path = "tessellation.rs"]
mod tessellation;
