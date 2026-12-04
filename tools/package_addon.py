"""Build an installable add-on ZIP from the registered package's runtime imports."""
import argparse
import ast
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


def build(output: Path, engine: Path | None = None) -> None:
    modules = runtime_modules()
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix='.partial', delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with ZipFile(temporary, 'w') as archive:
            for module in modules:
                add(archive, 'topopatch/' + module.name, module.read_bytes())
            add(archive, 'topopatch/LICENSE', (ROOT / 'LICENSE').read_bytes())
            add(archive, 'topopatch/LICENSE_README.md', (ROOT / 'LICENSE_README.md').read_bytes())
            for filename in ('NOTICE.md', 'GPL-2.0.txt', 'CC0-1.0.txt'):
                add(archive, 'topopatch/licenses/' + filename, (ROOT / 'licenses' / filename).read_bytes())
            if engine is not None:
                notices = ROOT / 'licenses/NATIVE-DEPENDENCIES.txt'
                add(archive, 'topopatch/licenses/' + notices.name, notices.read_bytes())
                standard = ROOT / 'licenses/RUST-STANDARD-LIBRARY.html'
                add(archive, 'topopatch/licenses/' + standard.name, standard.read_bytes())
                extensions = {'.dll': '.pyd', '.pyd': '.pyd', '.so': '.so', '.dylib': '.so'}
                suffix = extensions.get(engine.suffix.lower())
                if suffix is None:
                    raise ValueError(f'Unsupported native library extension: {engine.name}')
                data = engine.read_bytes()
                version = sha256(data).hexdigest()
                add(archive, f'topopatch/native/deployed/{version}/_analysis{suffix}', data)
                add(archive, 'topopatch/native/active.txt', (version + '\n').encode('ascii'))
        _ = temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


class Arguments(argparse.Namespace):
    output: Path = ROOT / 'dist/topopatch.zip'
    engine: Path | None = None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument('--output', type=Path, default=ROOT / 'dist/topopatch.zip')
    _ = parser.add_argument('--engine', type=Path, help='Reviewed Windows x64 _analysis extension')
    args = parser.parse_args(namespace=Arguments())
    build(args.output, args.engine)
