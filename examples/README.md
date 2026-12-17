# Synthetic topology examples

Generate an OBJ from the repository root, for example

```console
python examples/topologies.py crowded-band crowded-band.obj
```

| Example | Geometry | Regression to look for |
| --- | --- | --- |
| `crowded-band` | Six octagonal rings form a tube. The lowest interior row is just 0.04 units from a fixed rim. | Regularization should redistribute the interior rows while preserving both open rims and winding. The production solver test in [native_band_rows.rs](../tests/native_band_rows.rs) checks row coordinates, density changes and edge incidence. |
| `crossed-quad` | Four corners of a square visited in bow-tie order. | Reversing the winding of a valid face is harmless for intrinsic validity. Crossing the edges must be rejected. See [face_checks.rs](../tests/face_checks.rs). |
| `concave-cap` | A five-sided polygon with an inward corner. | Triangulation should cover the polygon exactly, with three consistently oriented triangles. |
| `material-seams` | One octagonal band with four quads per material group. | Increasing density splits each seam into two shared edges while preserving labels, winding and both rims. The [regression](../tests/material_seam.rs) calls the production row splitter. The OBJ uses named face groups to show the material assignments. |
| `rounded-quad` | A sloping quad translated by 2²⁴ units along Y. | At the origin its projected area is positive. At the translated location Blender mesh precision collapses the Y separation, so publication along Z must refuse it. |
| `curled-strip` | Three quads fold back toward the first face. Moving the free tip through Z=0 introduces one nonadjacent crossing. | The [contact regression](../tests/curled_strip.rs) identifies exactly the first and last faces, accepts the separated control and repeats both on the reflected strip. |

The generators use only Python's standard library. After building the optional engine, exercise the generated coordinates directly with `python tools/check_examples.py --engine PATH_TO_EXTENSION`. On Windows the development build writes `native/target/release/_analysis.dll`. The check uploads the crowded band through the add-on’s packed mesh interface and verifies both reflection maps. Run `cargo test --locked --manifest-path native/Cargo.toml` for the geometry checks, including crossed faces, mesh precision, fixed-rim parity and concave tessellation.
