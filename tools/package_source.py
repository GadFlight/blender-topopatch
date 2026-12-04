"""Build the corresponding-source ZIP from the reviewed Git index and locked Cargo sources."""
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile

from .package_addon import ROOT, add


CONFIG = b'[source.crates-io]\nreplace-with = "release-vendor"\n[source.release-vendor]\ndirectory = "vendor"\n'


def members(work: Path) -> Iterator[tuple[str, bytes]]:
    _ = subprocess.run(['git', 'diff', '--quiet'], cwd=ROOT, check=True)
    tree = subprocess.check_output(['git', 'write-tree'], cwd=ROOT).decode().strip()
    snapshot = subprocess.check_output(['git', 'archive', '--format=zip', tree], cwd=ROOT)
    with ZipFile(BytesIO(snapshot)) as reviewed:
        if 'LICENSE' not in reviewed.namelist():
            raise ValueError('Stage the reviewed release before packaging it')
        for entry in reviewed.infolist():
            if not entry.is_dir():
                yield entry.filename, reviewed.read(entry)
    vendor = work / 'vendor'
    _ = subprocess.run(['cargo', 'vendor', '--locked', '--offline', '--versioned-dirs',
                    '--manifest-path', str(ROOT / 'native/Cargo.toml'), str(vendor)],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    yield '.cargo/config.toml', CONFIG
    for path in sorted(vendor.rglob('*')):
        if path.is_file():
            yield path.relative_to(work).as_posix(), path.read_bytes()


if __name__ == '__main__':
    output = ROOT / 'dist/topopatch-source.zip'
    output.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix='.partial', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with TemporaryDirectory() as folder, ZipFile(temporary, 'w', allowZip64=True) as archive:
            for name, data in members(Path(folder)):
                add(archive, name, data)
        _ = temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)

    python_files = {'topopatch/topopatch_geometry.py': 'topopatch_geometry.py',
                    'python-geometry/pyproject.toml': 'pyproject.toml',
                    'python-geometry/README.md': 'README.md', 'licenses/CC0-1.0.txt': 'LICENSE'}
    with NamedTemporaryFile(dir=output.parent, suffix='.partial', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with ZipFile(output) as source, ZipFile(temporary, 'w') as archive:
            for origin, name in python_files.items():
                add(archive, name, source.read(origin))
        _ = temporary.replace(output.parent / 'topopatch-python-geometry.zip')
    finally:
        temporary.unlink(missing_ok=True)

    # Keep the independently reusable crate available as a small release download.
    with NamedTemporaryFile(dir=output.parent, suffix='.partial', delete=False) as handle:
        geometry = Path(handle.name)
    try:
        with ZipFile(output) as source, ZipFile(geometry, 'w') as archive:
            for name in source.namelist():
                if name.startswith('native/geometry/'):
                    add(archive, name.removeprefix('native/geometry/'), source.read(name))
        _ = geometry.replace(output.parent / 'topopatch-geometry.zip')
    finally:
        geometry.unlink(missing_ok=True)
