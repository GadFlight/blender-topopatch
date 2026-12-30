# Building and maintaining Topopatch

## Source layout

`topopatch/` holds the installable Blender package. `native/` implements the optional Rust helper as a Cargo workspace. The computation crates under `native/crates/` build in dependency order: `base`, `mesh`, `search`, `shapes`, `rows`, `disk`, `bands` and `fill`. The root crate in `native/src/` adds the Python bindings, and `native/crates/extension` links the importable module. Two test packages compile the Rust tests in `tests/`. The Python package has no runtime dependency on this source tree's tests, examples or build tools.

## Build and verify

The complete GadFlight source and documentation are available under CC0 1.0.
Use `topopatch-source.zip` or the matching Git tag. Only the native build
needs Cargo. It reuses cached packages and fetches missing crates according
to `native/Cargo.lock`. Dependency licenses remain in force. The Cargo
package license describes the project's source. The Python wheel metadata
describes the combined native distribution.

Use Python 3.13 or newer and Rust with Cargo. The engine tests embed CPython, so the development libraries and interpreter must be available to PyO3. Cargo resolves dependencies using the committed lockfile. From the repository root run

```console
cargo fmt --manifest-path native/Cargo.toml --all -- --check
cargo clippy --locked --manifest-path native/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --locked --manifest-path native/Cargo.toml --workspace
python -m unittest discover -s tests -p "test_*.py"
python tools/package_addon.py
```

To exercise the Python geometry fallback, install NumPy in a Python 3.13+ environment and run `python tools/check_fallback.py`. It checks tessellation and face areas against known values without starting Blender.

The default ZIP contains the reachable Python modules starting from registration. It excludes the native engine, generated examples and developer tools. ZIP members have fixed timestamps and permissions.

On Windows x64, install maturin and run `./native/build.ps1` in PowerShell for a CPU-tuned development engine. Run `./native/build.ps1 -Distribution` to build the x86-64-v3 distribution variant. After a native dependency update, run `./tools/native_notices.ps1` and review the regenerated license notices. For a native release, audit the distribution binary and then package it explicitly:

```console
python tools/package_addon.py --engine native/target/dist/_analysis.dll --output dist/topopatch-windows-x64.zip
```

The packager places the extension in the add-on under the SHA-256 digest expected by its loader. Review binary strings and embedded debugging paths as well as the ZIP file list before distributing any native build. Keep machine-tuned binaries for local use.

## Build for your platform

Start with the matching topopatch-source.zip, or check out the release tag. Build on the target OS with the same CPU architecture as the Blender process. Use a Rust toolchain compatible with the lockfile (the published build uses 1.98.0), a C compiler and linker, standard CPython 3.13 or newer with development headers, and maturin 1.x (at least 1.9). Linux builders need a working system development toolchain, macOS builders need Xcode Command Line Tools, and Windows MSVC builds need Visual Studio C++ Build Tools and the Windows SDK. Run these commands from the source root. The native engine runs on the CPU; an ARM64 Linux build on a DGX Spark uses the regular Linux toolchain.

In an activated Python virtual environment, install the build tools and compile with the host Rust target and its default CPU baseline:

```console
python -m pip install "maturin>=1.9,<2" numpy
rustc -vV
cd native
maturin build --locked --profile dist --target-dir ../build
cd ..
```

Run maturin inside `native/`, where `pyproject.toml` selects the extension package.

Choose the library and output name for the host. For example, on ARM64 Linux:

```console
python tools/check_examples.py --engine build/dist/lib_analysis.so
python tools/package_addon.py --engine build/dist/lib_analysis.so --output dist/topopatch-linux-aarch64.zip
```

On x86-64 Linux use the same library and name the ZIP topopatch-linux-x86_64.zip. On macOS use build/dist/lib_analysis.dylib and label the ZIP macos-arm64 or macos-x86_64 to match Blender. On Windows MSVC use build/dist/_analysis.dll and label the ZIP with the architecture and CPU baseline you built for. The existing PowerShell distribution recipe targets x86-64-v3 specifically. The packager installs the library under the import name Blender’s Python expects. Install the add-on ZIP from disk, restart Blender, enable Topopatch and exercise a fill with the Rust engine enabled. Check the backend status in the add-on preferences. The wheel produced by maturin is a build product; the add-on ZIP includes the Blender registration code.

### Contribute a platform build

Open a GitHub issue offering the build, or a pull request with a repeatable build recipe. Include the release tag or commit, OS and architecture, Blender and Python versions, Rust host triple, compiler flags, test results and SHA-256 of the ZIP. Specify the oldest OS and CPU you verified. For a DGX Spark, identify it as the tested ARM64 Linux machine. Linux builders should record the glibc version and inspect the library dependencies with `ldd`; on macOS use `otool -L` and record the deployment target. Libraries available on the build host may be missing on another user's system. Verify the ZIP on the system you claim to support. Prefer a baseline CPU target for shared builds; label machine-tuned builds explicitly.

Before distributing, regenerate the native copyright notices with the build toolchain and target (PowerShell 7: `./tools/native_notices.ps1 -Target <rust-host-triple>`), review the linked libraries and package the ZIP again. Include corresponding source for the exact build and any changes. Record any additional libraries you bundle and their licenses. Maintainers can reproduce and review the build before attaching it to a release.

## Bring a change into the public tree

Review the changed operator and follow its imports through both backends. Copy the required source and regression assertions. Keep changes to public build paths, packaging and tests when applying upstream edits. When changing a runtime module loaded by name, update the packaging entry points and check the generated ZIP. List a new Rust test module in `tests/native_crates.rs`, or in `tests/native_engine.rs` if it needs the Python bindings.

Reduce reported mesh problems to a procedural example with a named invariant. A few vertices, an edge loop or two rings are often enough. Preserve face order when winding matters. Use the actual production geometry routine for the assertion. Keep generated meshes, scenes, captures, logs and source snapshots outside version control. Update the examples guide when a new shape becomes reusable.

Before each publication, review candidate filenames and contents, clean-build from the candidate tree, run the checks above, and inspect every archive member. Check Git author, committer and tagger identities and scan the entire outgoing history and artifacts against the maintainer's private identity and path list. Keep that list outside this repository. Preserve historical credits in licenses/NOTICE.md and CC0 credits in the source. Review changed files and any new third-party inputs before redistribution. Release the combined add-on under GPL-3.0-or-later. Existing component notices ship with the ZIP.

## Corresponding source for a binary release

Stage the reviewed project files and run `python -B -m tools.package_source` to create the project and standalone source downloads. Packaging needs Git and Python. The extracted archive needs no Git checkout. It includes the manifests and lockfile. Run `cargo fetch --locked --manifest-path native/Cargo.toml` from the extracted root to obtain the exact dependency sources from crates.io without compiling.

To rebuild the Windows distribution from this ZIP, extract it to a fresh directory. From that directory run the following in PowerShell with Rust 1.98.0 (Windows MSVC x64), the MSVC C++ toolchain and Windows SDK, Python 3.13+ and maturin installed:

```powershell
./native/build.ps1 -Distribution
python -B tools/package_addon.py --engine native/target/dist/_analysis.dll --output dist/topopatch-windows-x64.zip
```

The Rust toolchain supplies the standard library. Its upstream source is identified by `rustc -Vv` ([this build’s standard library source](https://github.com/rust-lang/rust/tree/88d9e12ae178fab0fb5cc050a94da85685d449ea/library)). Regenerate both native notice files with the exact build toolchain when upgrading. Review nested third-party source headers as well as the generated notices. Provide the source ZIP alongside both installable downloads on the same release and identify the matching tag and SHA-256 checksums. Put the locked dependency retrieval command next to the binary download. Verify continued access to the exact sources and provide an alternative location if needed.

## Contributing geometry

Please submit original contributions across the project under CC0 1.0. Please confirm in your contribution that you own the necessary rights and agree to CC0, and identify any upstream material. For the combined engine, document upstream sources and their terms before inclusion. Run the standalone example with `cargo test --manifest-path native/geometry/Cargo.toml`. The native engine links this same source through Cargo.
