// SPDX-License-Identifier: CC0-1.0
//! The Rust tests of the engine crate (`topopatch-analysis`: region orchestration and the
//! Python bindings). Each module tests one engine module through its public items.
#[path = "native_path_selection.rs"]
mod native_path_selection;
#[path = "native_recovery_fit.rs"]
mod native_recovery_fit;
#[path = "native_region.rs"]
mod native_region;
#[path = "native_region_finish.rs"]
mod native_region_finish;
#[path = "native_region_recovery.rs"]
mod native_region_recovery;
#[path = "native_search.rs"]
mod native_search;
#[path = "work_queue.rs"]
mod work_queue;
