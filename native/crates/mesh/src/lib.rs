// SPDX-License-Identifier: CC0-1.0
//! The captured mesh and region source: owned mesh tables, flags, mirror correspondence,
//! reflection maps, composition and the contact checks against surrounding faces.
pub use topopatch_base::{
    Point, Point64, PointTuple64, Position, budget, candidate_archive, candidate_audit, circle_fit,
    digest, domains, errors, face_checks, fill, fill_options, fill_score, orbits, row_case,
    screening, tessellation, validation, vector, virtual_graph,
};
pub mod area;
pub mod band_intersection;
pub mod crossings;
pub mod flow_returns;
pub mod geometric;
pub mod hole_lids;
pub mod mesh_input;
pub mod mesh_measure;
pub mod point_index;
pub mod reflection;
pub mod region_context;
pub mod repair_topology;
pub mod source_constraints;
pub mod source_reflection;
pub mod splice;
