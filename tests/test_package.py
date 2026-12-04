"""Check the installation archive without starting Blender."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from tools.package_addon import PACKAGE, build, runtime_modules


class InstallationArchive(unittest.TestCase):
    def test_source_package(self) -> None:
        with TemporaryDirectory() as folder:
            target = Path(folder) / 'topopatch.zip'
            build(target)
            baseline = target.read_bytes()
            with ZipFile(target) as archive:
                names = archive.namelist()
                expected = {'topopatch/' + path.name for path in PACKAGE.glob('*.py')}
                expected.update(('topopatch/LICENSE', 'topopatch/LICENSE_README.md'))
                expected.update('topopatch/licenses/' + f for f in ('NOTICE.md', 'GPL-2.0.txt', 'CC0-1.0.txt'))
                self.assertEqual(set(names), expected)
                self.assertEqual(len(names), len(expected))
                self.assertIn('topopatch/registration.py', names)
                for member in names:
                    if not member.endswith('.py'):
                        continue
                    source = archive.read(member)
                    self.assertEqual(source, (PACKAGE.parent / member).read_bytes())
                    _ = compile(source, member, 'exec')
            build(target)
            self.assertEqual(target.read_bytes(), baseline)

    def test_unix_native_layout(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for suffix in ('.so', '.dylib'):
                with self.subTest(suffix=suffix):
                    engine = root / ('lib_analysis' + suffix)
                    data = b'synthetic Unix layout payload'
                    _ = engine.write_bytes(data)
                    build(root / 'addon.zip', engine)
                    with ZipFile(root / 'addon.zip') as archive:
                        digest = sha256(data).hexdigest()
                        self.assertEqual(archive.read(f'topopatch/native/deployed/{digest}/_analysis.so'), data)

    def test_native_layout(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            engine = root / '_analysis.pyd'
            _ = engine.write_bytes(b'synthetic payload for archive layout test')
            output = root / 'native.zip'
            build(output, engine)
            with ZipFile(output) as archive:
                digest = sha256(engine.read_bytes()).hexdigest()
                self.assertEqual(archive.read('topopatch/native/active.txt'), (digest+'\n').encode())
                name = f'topopatch/native/deployed/{digest}/_analysis.pyd'
                self.assertEqual(archive.read(name), engine.read_bytes())
                self.assertEqual(len(archive.namelist()), len(runtime_modules()) + 9)
