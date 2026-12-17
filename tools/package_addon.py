# SPDX-License-Identifier: CC0-1.0
"""Build an installable add-on ZIP from the registered package's runtime imports."""
import argparse
import ast
from collections.abc import Iterable, Iterator
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'topopatch'


def runtime_modules() -> list[Path]:
    # The package loads registration by name so Blender can inspect bl_info first.
    pending = {'__init__', 'registration'}
    found: set[str] = set()
    while pending:
        name = pending.pop()
        if name in found:
            continue
        path = PACKAGE / (name + '.py')
        tree = ast.parse(path.read_bytes(), filename=path.name)
        found.add(name)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                if node.level != 1:
                    raise ValueError(f'Import outside the package in {path.name}')
                names = [node.module] if node.module else [item.name for item in node.names]
                pending.update(names)
    return sorted(PACKAGE / (name + '.py') for name in found)


def add(archive: ZipFile, name: str, data: bytes) -> None:
    entry = ZipInfo(name)
    entry.create_system = 3
    entry.external_attr = 0o100644 << 16
    archive.writestr(entry, data, compress_type=ZIP_DEFLATED)


def write_archive(output: Path, members: Iterable[tuple[str, bytes]]) -> None:
    """Replace a download only after every member has been written successfully."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix='.partial', delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with ZipFile(temporary, 'w') as archive:
            for name, data in members:
                add(archive, name, data)
        _ = temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def installer_members(engine: Path | None = None) -> Iterator[tuple[str, bytes]]:
    for module in runtime_modules():
        yield 'topopatch/' + module.name, module.read_bytes()
    notices = ('LICENSE', 'LICENSE_README.md', 'licenses/NOTICE.md', 'licenses/GPL-2.0.txt',
               'licenses/CC0-1.0.txt')
    if engine is not None:
        notices += ('licenses/NATIVE-DEPENDENCIES.txt', 'licenses/RUST-STANDARD-LIBRARY.html')
    for name in notices:
        yield 'topopatch/' + name, (ROOT / name).read_bytes()
    if engine is not None:
        extensions = {'.dll': '.pyd', '.pyd': '.pyd', '.so': '.so', '.dylib': '.so'}
        suffix = extensions.get(engine.suffix.lower())
        if suffix is None:
            raise ValueError(f'Unsupported native library extension: {engine.name}')
        data = engine.read_bytes()
        version = sha256(data).hexdigest()
        yield f'topopatch/native/deployed/{version}/_analysis{suffix}', data
        yield 'topopatch/native/active.txt', (version + '\n').encode('ascii')


def build(output: Path, engine: Path | None = None) -> None:
    write_archive(output, installer_members(engine))


class Arguments(argparse.Namespace):
    output: Path = ROOT / 'dist/topopatch.zip'
    engine: Path | None = None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument('--output', type=Path, default=ROOT / 'dist/topopatch.zip')
    _ = parser.add_argument('--engine', type=Path, help='Reviewed Windows x64 _analysis extension')
    args = parser.parse_args(namespace=Arguments())
    build(args.output, args.engine)
