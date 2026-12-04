# Topopatch geometry

This standalone Rust crate partitions a wound polygonal rim into quads using only its existing vertices. It uses the Rust standard library and has no Cargo dependencies. Its source is dedicated to the public domain under CC0 1.0. A downstream compiled program also incorporates whatever runtime and dependencies its own build uses.

Copy this directory into your project and add `topopatch-geometry = { path = "geometry" }` under Cargo's dependencies. Call `topopatch_geometry::quadrangulate` with an ordered rim and a matching surface normal. The returned face indices address the input vertices. Run `cargo test` here for the executable example. The Blender add-on calls the cancellable form during fitting.
