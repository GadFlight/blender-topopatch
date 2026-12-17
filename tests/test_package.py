# SPDX-License-Identifier: CC0-1.0
"""Check release archive layouts and member contents without starting Blender."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from tools.package_addon import PACKAGE, build, runtime_modules
from tools.package_source import CC0_REQUIRED, build_sources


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


class CC0SourceArchive(unittest.TestCase):
    def test_contains_exactly_the_reviewed_files(self) -> None:
        sources = {name: name.encode() for name in CC0_REQUIRED}
        sources.update({'topopatch/example.py': b'original runtime source',
                        'tests/example.rs': b'original test',
                        'examples/example.py': b'original example'})
        approved = {name: sha256(data).hexdigest() for name, data in sources.items()}
        with TemporaryDirectory() as folder:
            target = Path(folder) / 'topopatch-source.zip'
            build_sources(target.parent, sources, approved)
            self.assertEqual({p.name for p in target.parent.iterdir()},
                             {'topopatch-source.zip', 'topopatch-geometry.zip',
                              'topopatch-python-geometry.zip'})
            with ZipFile(target) as archive:
                self.assertEqual(archive.namelist(), sorted(sources))
                for name, data in sources.items():
                    self.assertEqual(archive.read(name), data)

    def test_rejects_unreviewed_changes_and_dependency_copies(self) -> None:
        sources = {name: name.encode() for name in CC0_REQUIRED}
        approved = {name: sha256(data).hexdigest() for name, data in sources.items()}
        notice = 'licenses/CC0-1.0.txt'
        dependency = 'vendor/example-1.0.0/src/lib.rs'
        with TemporaryDirectory() as folder:
            target = Path(folder) / 'topopatch-source.zip'
            without_notice = {name: data for name, data in sources.items() if name != notice}
            with self.assertRaisesRegex(ValueError, 'Missing staged CC0 archive members'):
                build_sources(target.parent, without_notice, approved)
            with self.assertRaisesRegex(ValueError, 'Missing approved CC0 build or dedication'):
                build_sources(target.parent, sources, {name: d for name, d in approved.items() if name != notice})
            with self.assertRaisesRegex(ValueError, 'does not match the staged source'):
                build_sources(target.parent, {**sources, notice: b'changed dedication'}, approved)
            with self.assertRaisesRegex(ValueError, 'Invalid CC0 archive member'):
                build_sources(target.parent, {**sources, dependency: b'upstream code'},
                              {**approved, dependency: sha256(b'upstream code').hexdigest()})
            with self.assertRaisesRegex(ValueError, 'Unreviewed source paths'):
                build_sources(target.parent, {**sources, 'extra.py': b''}, approved)
            for path in (dependency, '.cargo/config.toml'):
                with self.assertRaisesRegex(ValueError, 'Invalid CC0 archive member'):
                    build_sources(target.parent, {**sources, path: b''})
            self.assertFalse(target.exists())
