# Component notices

Topopatch as a whole is licensed under GPL-3.0-or-later. See LICENSE at the package root. GadFlight distributes the combined work using the later-version permission on the Blender adaptations.

The Python and Rust tessellators adapt Blender code and carry GPL-2.0-or-later notices in their source files. The upstream polyfill_2d.cc is copyright 2023 Blender Authors. The upstream mesh_tessellate.cc is copyright 2001-2002 NaN Holding BV. All rights reserved. GadFlight modified the implementations for Topopatch’s packed geometry (Python revision 2026-11-10; Rust revision 2026-11-14). The GPL version 2 text is provided in GPL-2.0.txt.

The point index in native/src/point_index.rs adapts BLI_kdtree.hh (copyright 2023 Blender Authors) under GPL-2.0-or-later for Topopatch’s point queries. See LICENSE_README.md for the dedication of GadFlight’s original contributions.

The selection helpers in mesh_utils.py carry a GadFlight CC0 dedication. The CC0 1.0 text is provided in CC0-1.0.txt.

The face-disjoint continuation rule in adaptive_topology.py also follows GadFlight’s CC0 Edgy implementation. Native installations include Cargo dependency notices and the Rust toolchain’s standard-library copyright report.

For the matching buildable source, obtain topopatch-source.zip from the same release as this add-on. It includes the Rust and Python code, Cargo dependencies, and build and installation scripts.
