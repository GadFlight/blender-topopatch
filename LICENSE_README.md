# Using and redistributing Topopatch

GadFlight dedicates all copyright and related rights it holds in the source and documentation in this repository under [CC0 1.0 Universal](licenses/CC0-1.0.txt). You may use, change, share and sell that work. The dedication applies to every GadFlight file, including examples, tests, tooling, configuration, build instructions and files without an individual notice.

**For the complete first-party source**, use `topopatch-source.zip`. You can copy individual files without fetching libraries or installing Blender. Cargo resolves the packages pinned in `native/Cargo.lock`. Blender supplies its Python APIs and NumPy. See [the build guide](MAINTAINING.md).

**Third-party material retains its terms.** The texts in `LICENSE`, `native/geometry/LICENSE`, `licenses/CC0-1.0.txt`, `licenses/GPL-2.0.txt`, `licenses/NATIVE-DEPENDENCIES.txt` and `licenses/RUST-STANDARD-LIBRARY.html` accompany the source for reference and redistribution. The dedication covers only GadFlight's contributions to any mixed content. It does not extend to upstream software, quoted notices or external libraries.

**For developers reusing geometry**, download topopatch-geometry.zip. The same standalone `native/geometry` directory in the source release includes the CC0 Rust implementation, Cargo manifest, example and dedication. You can copy that directory into a proprietary or open-source project. It has no Cargo dependencies and builds independently of Blender and Python. Rust's standard library and any other code you link into your own binary carry their own terms.

**For Python developers**, topopatch-python-geometry.zip contains the same CC0 numerical function used by the add-on fallback, packaged for ordinary Python. NumPy is an external runtime dependency. The Blender-facing drivers are distributed with the combined add-on under the GPL.

**For Blender users**, either installer can be used for personal or commercial work. The combined add-on and native extension are distributed under GPL version 3 or later. You may sell copies. When redistributing, retain the applicable copyright and license notices and license the combined work under the GPL. For an online binary distribution, provide equivalent access to its complete matching source, including your changes and the build scripts, at no additional charge. The matching topopatch-source.zip accompanies the project's binary release.

**For the native dependency sources**, extract the matching source ZIP and run `cargo fetch --locked --manifest-path native/Cargo.toml` from its root. Cargo obtains the versions recorded in `native/Cargo.lock` from crates.io and reuses cached packages. The native installer includes dependency and standard library notices. See the build guide for the toolchain source.

**Patents and warranties.** CC0 addresses copyright and related rights. It excludes patent and trademark rights and provides the work as-is. GadFlight makes no representation of patent clearance. See the full terms in LICENSE and licenses/CC0-1.0.txt.
