# Topopatch

Topopatch is distributed under the [GNU GPL version 3 or later](LICENSE). See [Using and redistributing Topopatch](LICENSE_README.md) for the standalone CC0 geometry crate and commercial redistribution terms. Individual components retain their [original notices](licenses/NOTICE.md).

Topopatch rebuilds a local mesh patch in Blender Edit Mode. Use it to fill a hole, replace an existing patch at a different density, or relax a patch while retaining its boundary.

AI coding tools wrote most of Topopatch under active human direction. [Read the maintainer’s account of AI use and testing.](AI_USE.md)

## Install

From the [GitHub Releases page](https://github.com/GadFlight/blender-topopatch/releases), download topopatch.zip for the Python add-on or topopatch-windows-x64.zip for the accelerated Windows x64 build. The accelerated build requires a CPU with x86-64-v3 support. If you are unsure whether your CPU supports it, choose topopatch.zip. Install either ZIP directly from disk in Blender. Developers can download topopatch-source.zip for the buildable release or topopatch-geometry.zip for the standalone CC0 Rust crate. The equivalent standalone Python module is in topopatch-python-geometry.zip.

Linux, macOS, and other Windows builders are welcome to contribute accelerated builds. See [Build for your platform](MAINTAINING.md#build-for-your-platform) for instructions, including ARM64 Linux on a DGX Spark.

To build the installable add-on from the repository root, use Python 3.13 or newer.

```console
python tools/package_addon.py
```

In Blender, open **Preferences → Add-ons → Install from Disk**, select **dist/topopatch.zip**, and enable **Topopatch**. The ZIP contains the Python implementation and runs with Blender's bundled Python and NumPy. The add-on declares Blender 5.2 as its minimum version. A Windows x64 build can also include the optional Rust engine. See [Building and maintaining Topopatch](MAINTAINING.md).

## Rebuild a patch

1. In Mesh Edit Mode, select a connected patch of faces or a closed boundary around a hole.
2. Press **Alt-T → Topopatch**, or find **Topopatch** with **F3**.
3. Open **Adjust Last Operation** to change the fill. **Adaptive Fill** chooses a layout. **Adaptive Density** searches for a layout near the requested density. The existing border constrains the spacing that a fill can achieve.
4. Choose **Original Surface** to follow the source surface. Use **Flat** for a planar result. When an operation refuses a selection or candidate, read the reported reason before enabling additional allowances.

A fixed boundary with an odd number of edges needs at least one triangle. Enable **Allow Tris** if that is acceptable. **Select Largest Patch** helps isolate a connected selection when stray elements are selected.

## Other common selections

| Selection and goal | Command |
| --- | --- |
| Two complete open rims around an empty gap | In Edge Select, select both rims and run **Topopatch** to bridge the gap. Both rims stay fixed. |
| A face band around a cylinder | Use **Relax Patch** with **Original Surface** to redistribute vertices between the rims and retain the existing connections. Use **Adaptive Fill** to replace the band. |
| Corner vertices around a filled convex region | Run **Polygon from Corners**. Leave intermediate side vertices unselected. **Angle Regularity** and **Equal Sides** control the fitted shape. |
| A patch containing a material island | Run **Patch to New Material** and enable **Preserve Other Materials** to recolor the material touching the inside of the border while keeping enclosed islands. |

For a bug report, include the operator, settings, Blender version, and a small mesh that reproduces the issue. **Checkpoint** and the **Auto checkpoints** preference save full local scenes. Auto checkpoints are off by default. Use the synthetic examples as starting points for shareable reproductions.

The [synthetic topology examples](examples/README.md) demonstrate winding, concavity, material seams, mesh precision and two-rim geometry. They can be generated and tested outside Blender.
