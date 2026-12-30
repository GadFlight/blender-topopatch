# Topopatch

**GadFlight dedicates all of its Topopatch source code and documentation to the public domain under [CC0 1.0](licenses/CC0-1.0.txt).** Use any part of it for any purpose, including commercial projects. No attribution required.

[**Download the CC0 source**](https://github.com/GadFlight/blender-topopatch/releases/download/v0.3.0/topopatch-source.zip) · [Get the Blender add-on](https://github.com/GadFlight/blender-topopatch/releases/latest)

**Good mesh, troublesome patch?** Pick the part of your Blender model that needs work. Give it fresh edge flow, fit a precise circle, or smooth a stubborn kink while the rest of the model stays in place. All in Mesh Edit Mode, with the surrounding wireframe right there to judge the result.

[Install](#install) · [Try it in a minute](#try-it-in-a-minute) · [Choose your topology](#choose-your-topology) · [Source and license](#source-and-license)

## Keep the border. Rethink what’s inside.

Replace a whole tangle of edges in one go. **Adaptive Fill** looks for a quad layout that follows the shape of the patch and picks up the flow of the surrounding edges. It weighs clean rows, few poles and well-shaped faces, and the way the old interior was cut doesn’t steer the result. Choose from **five algorithms** with different controls over topology and density. Press **F9** to explore alternatives.

By default, the new mesh follows the original 3D surface. You decide how closely it must fit.

## Fix the border. Keep what’s inside.

Turn a rough loop into a perfect circle with **TopoCircle**. Smooth a winding path, straighten a row of vertices, or turn a handful of corners into a regular polygon. **Keep your existing topology** while reshaping the boundary, or rebuild the interior to suit its new shape.

## Put detail where it earns its keep.

Give a tight bend more geometry or take excess faces out of a broad, quiet surface. **Adaptive Density** lets you step through the available fills with **Looser** and **Denser**. Topopatch transfers UVs, material assignments, vertex weights and other supported attributes from the original faces.

New vertices get interpolated values. Check seams and fine texture details after a rebuild, especially when you remove a lot of faces.

## Two open rims. One continuous band.

In Edge Select, select both complete open rims and run **Topopatch**. The new faces bridge the gap while both rims stay fixed. Adjust **Coarseness** to explore how the rows cross from one side to the other.

## Install

Topopatch requires **Blender 5.3 or newer** and works independently of other add-ons.

1. Open the [latest release](https://github.com/GadFlight/blender-topopatch/releases/latest) and download **one** installer from **Assets**.

   | Download | Choose it for |
   | --- | --- |
   | [`topopatch.zip`](https://github.com/GadFlight/blender-topopatch/releases/latest/download/topopatch.zip) | Blender’s bundled Python on Windows, macOS or Linux. Choose this if you’re unsure. |
   | [`topopatch-windows-x64.zip`](https://github.com/GadFlight/blender-topopatch/releases/latest/download/topopatch-windows-x64.zip) | Faster searches with the Rust helper on Windows x64. Requires an x86-64-v3 capable CPU. |

2. Leave the ZIP packed. In Blender, open **Edit → Preferences → Add-ons**. Open the menu at the upper right and choose **Install from Disk**.
3. Select the ZIP and make sure **Topopatch** is enabled.

## Try it in a minute

Start with a cube so you can see exactly which edges change.

1. Select the cube, press **Tab** for Edit Mode, then **A** to select everything. Right-click, choose **Subdivide**, and set **Number of Cuts** to **3** in **Adjust Last Operation**.
2. Switch to Face Select. Select just the four middle faces on one side, making a 2 × 2 square. Leave a row of faces around it.
3. With the pointer over the 3D Viewport, press **Alt-T** and choose **Topopatch**. You can also use **Vertex → Topopatch** or search with **F3**.
4. The first fill may look just like the original square. Press **F9** for **Adjust Last Operation**. Set **Interior** to **Inset Grid** and **Loops** to **1**. Eight new quads frame a smaller 2 × 2 grid.
5. Change **Loops** to **0**. The grid now meets the border directly. Switch to **Inset** and watch eight triangles converge on one point. Press **Ctrl-Z** to undo the operation.

The regular square makes the differences easy to see. On your own model, try **Adaptive Fill** on a curved patch with uneven edge spacing.

## Choose your topology

The **Interior** menu gives you five ways to rebuild the same selection.

| Choose | When you want to… |
| --- | --- |
| **Adaptive Fill** | Explore different ways to connect the border. Start on Auto, then change **Coarseness** to compare layouts. **0** selects Simple Fill. |
| **Adaptive Density** | Match the scale of nearby faces or step toward a lighter or denser patch. |
| **Inset** | Follow the outline inward with rings and finish with a central triangle fan. |
| **Inset Grid** | Frame the patch with rings and keep a grid through the middle. |
| **Alt Density** | Try a different layout search for the same density goal. |

**Goal Shape** controls the surface. Start with **Original Surface** to follow the existing contours. Choose **Flat** for a planar cap or **Dome** for a rounded rise or depression. You can also select the closed rim of an empty hole and fill it. With no surface inside to follow, try **Flat** first.

**Flat** and **Dome** reshape the surface first, then lay the new faces out on it. A selected patch with missing faces inside gets them back along with the rest of the fill.

For **Topopatch → Original Surface**, **1×** aims for the typical face area just outside the patch. **2×** aims for half that area. A fixed rim limits the available fills, so check the achieved density and face count in **Adjust Last Operation**.

## More things to try

- **Smooth a silhouette.** Select an open chain and run **Smooth / Straighten Path**. Both ends stay put. Set **Control Points** to **0** for a straight line, or turn on **Even Spacing** to redistribute the vertices along the curve.
- **Square up a panel.** Select just the four corner vertices of a convex, filled region. Run **Polygon from Corners** with **Flat**. Turn **Angle Regularity** up to **1** for a rectangle, then **Equal Sides** to **1** for a square.
- **Keep the edges you like.** Run **Relax Patch** to redistribute vertices without changing their connections. Try **Relax Outward** to soften the transition into the surrounding mesh.
- **Work on both sides.** With mesh symmetry enabled, try a patch with a matching counterpart. **Topopatch Mirror / Unmirror Selection** lets you inspect the paired selection or return to one side.
- **Mark a patch for later.** **Patch to New Material** gives the region a distinct color and a sculpt face set. Enable **Preserve Other Materials** to keep islands of other materials inside a patch with one material along its border. Those boundaries can also guide a remesher that respects material IDs.
- **Decide what counts as good.** Open **Scoring Weights** in the Topopatch sidebar to change what each flaw costs, from poles and bent rows to stretched faces. One button restores the defaults.

## When a patch won’t fill

Read the result in **Adjust Last Operation**. It tells you when Topopatch kept an earlier result, changed the repair area or couldn’t find a suitable fill. Open **Details** for the explanation. **Show Problem Vertices** can highlight the trouble spot when Topopatch identifies specific vertices.

- **Stray selection?** Try **Select Largest Patch**.
- **Need the exact border?** Turn off **Cleanse Border**. It starts enabled and can add or remove whole faces near a difficult boundary.
- **Odd number of border edges?** An all-quad disk needs an even border. **Allow Tris** permits a triangle so the rim can stay put.
- **Ran out of time?** Try **Search Longer**. If the reported surface gap is too large, inspect the fit before relaxing **Surface Fit Target**.
- **Faces already crossing?** **Repair Intersections** can separate them. It may move the rim and nearby vertices.

For a [bug report](https://github.com/GadFlight/blender-topopatch/issues), include your Blender version, the installer you used, the command, its settings and a small mesh that reproduces the problem. **Checkpoint** and optional **Auto checkpoints** save full scenes locally. Review the contents before sharing.

## Source and license

To build the add-on from the repository root with Python 3.13 or newer, run `python tools/package_addon.py`. Install the resulting `dist/topopatch.zip` as above. See the [build and maintenance guide](MAINTAINING.md) for the Rust helper and other platforms, or explore the [synthetic mesh examples](examples/README.md).

AI coding tools wrote most of Topopatch under active human direction. [How the project uses AI and tests the results](AI_USE.md).

`topopatch-source.zip` contains the full project without third-party libraries. Copy just the files you need. The standalone Rust and Python geometry downloads are smaller subsets.

Building the native helper uses Cargo's normal dependency cache. Blender supplies the Python APIs and NumPy. The combined Blender add-on is distributed under the [GNU GPL version 3 or later](LICENSE). Third-party components retain their own terms. See [reuse and redistribution](LICENSE_README.md) and [component notices](licenses/NOTICE.md).
