# Using and redistributing Topopatch

GadFlight dedicates the copyright and related rights it holds in its original contributions to this release under CC0 1.0 Universal. The intent is to give people as much freedom as possible to use, change, share and sell that work. Third-party contributions retain their own terms.

**For developers reusing geometry**, download topopatch-geometry.zip. The same standalone `native/geometry` directory in the source release includes the CC0 Rust implementation, Cargo manifest, example and dedication. You can copy that directory into a proprietary or open-source project. It has no Cargo dependencies and builds independently of Blender and Python. Rust's standard library and any other code you link into your own binary carry their own terms.

**For Python developers**, topopatch-python-geometry.zip contains the same CC0 numerical function used by the add-on fallback, packaged for ordinary Python. NumPy is an external runtime dependency. The Blender-facing drivers are distributed with the combined add-on under the GPL.

**For Blender users**, either installer can be used for personal or commercial work. The combined add-on and native extension are distributed under GPL version 3 or later. You may sell copies. When redistributing, retain the applicable copyright and license notices and license the combined work under the GPL. For an online binary distribution, provide equivalent access to its complete matching source, including your changes and the build scripts, at no additional charge. The matching topopatch-source.zip accompanies the project's binary release.

**For developers adapting Blender-derived code**, the Python batch_tessellation.py and Rust tessellation.rs adapt Blender's polygon fill and mesh tessellation. The Rust point_index.rs adapts Blender's BLI_kdtree.hh. These adaptations retain Blender Authors' GPL-2.0-or-later terms. The component notice and source comments identify the upstream implementations. The native installer also carries notices for the Rust dependencies and standard library under licenses/.

**Patents and warranties.** CC0 addresses copyright and related rights. It excludes patent and trademark rights and provides the work as-is. GadFlight makes no representation of patent clearance. See the full terms in LICENSE and licenses/CC0-1.0.txt.
