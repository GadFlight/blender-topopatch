# SPDX-License-Identifier: CC0-1.0
"""Package the reviewed source snapshot without external dependencies."""
import argparse
from collections.abc import Iterator, Mapping
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
import subprocess
from zipfile import ZipFile

from .package_addon import ROOT, write_archive


CC0_REQUIRED = frozenset(
    ('LICENSE', 'LICENSE_README.md', 'MAINTAINING.md', 'README.md', 'licenses/CC0-1.0.txt',
     'licenses/GPL-2.0.txt', 'licenses/NATIVE-DEPENDENCIES.txt', 'licenses/NOTICE.md',
     'licenses/RUST-STANDARD-LIBRARY.html', 'native/Cargo.lock', 'native/Cargo.toml',
     'native/build.ps1', 'native/geometry/Cargo.toml', 'native/geometry/LICENSE',
     'native/pyproject.toml', 'tools/package_addon.py', 'tools/package_source.py',
     'native/geometry/src/lib.rs', 'topopatch/topopatch_geometry.py',
     'python-geometry/pyproject.toml', 'python-geometry/README.md'))
PYTHON_FILES = {'topopatch_geometry.py': 'topopatch/topopatch_geometry.py',
                'pyproject.toml': 'python-geometry/pyproject.toml',
                'README.md': 'python-geometry/README.md', 'LICENSE': 'licenses/CC0-1.0.txt'}


def indexed_sources() -> dict[str, bytes]:
    git = ['git', '--no-replace-objects']
    _ = subprocess.run([*git, 'diff', '--quiet'], cwd=ROOT, check=True)
    tree = subprocess.check_output([*git, 'write-tree'], cwd=ROOT).decode().strip(' \r\n')
    snapshot = subprocess.check_output([*git, 'archive', '--format=zip', tree], cwd=ROOT)
    with ZipFile(BytesIO(snapshot)) as reviewed:
        return {entry.filename: reviewed.read(entry) for entry in reviewed.infolist()
                if not entry.is_dir()}


def cc0_members(sources: Mapping[str, bytes],
                approved: Mapping[str, str] | None) -> Iterator[tuple[str, bytes]]:
    """The release audit supplies reviewed hashes. Local builds use the staged tree."""
    selected = sources.keys() if approved is None else approved.keys()
    if missing := (CC0_REQUIRED | selected) - sources.keys():
        raise ValueError(f'Missing staged CC0 archive members: {sorted(missing)}')
    if missing := CC0_REQUIRED - selected:
        raise ValueError(f'Missing approved CC0 build or dedication files: {sorted(missing)}')
    if extra := sources.keys() - selected:
        raise ValueError(f'Unreviewed source paths: {sorted(extra)}')
    for path in selected:
        member = PurePosixPath(path)
        if (path == '' or path != member.as_posix() or member.is_absolute() or '\\' in path
                or any(part.casefold() in {'..', '.git', '.cargo', 'vendor'}
                       for part in member.parts)):
            raise ValueError(f'Invalid CC0 archive member: {path}')
        if approved is not None and sha256(sources[path]).hexdigest() != approved[path]:
            raise ValueError(f'CC0 review does not match the staged source: {path}')
    yield from ((name, sources[name]) for name in sorted(selected))


def build_sources(output: Path, sources: Mapping[str, bytes],
                  approved: Mapping[str, str] | None = None) -> None:
    write_archive(output / 'topopatch-source.zip', cc0_members(sources, approved))
    write_archive(output / 'topopatch-python-geometry.zip',
                  ((name, sources[origin]) for name, origin in PYTHON_FILES.items()))
    write_archive(output / 'topopatch-geometry.zip',
                  ((name.removeprefix('native/geometry/'), data) for name, data in sources.items()
                   if name.startswith('native/geometry/')))


class Arguments(argparse.Namespace):
    output_dir: Path = ROOT / 'dist'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument('--output-dir', type=Path, default=ROOT / 'dist')
    args = parser.parse_args(namespace=Arguments())
    build_sources(args.output_dir, indexed_sources())
