# SPDX-License-Identifier: CC0-1.0
"""Local development recordings: native input scenes, exact source and rejection evidence."""
from . import candidate_audit
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from fnmatch import fnmatch
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import move, rmtree
from time import monotonic
import traceback
from typing import TextIO, TypeIs
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED
import bpy
from bpy.types import Context, Operator
from .analysis_engine import deployed_binary, using_native
from .capture_lock import storage_access
from .preferences import addon_preferences, improved_matching, stretch_relaxation, trial_seconds
from .mesh_utils import CandidateRefusal, RefusedInput

ROOT = Path(__file__).resolve().parent / 'development-captures'


def root() -> Path:
    """The capture root in force now; replay and tests reassign `ROOT`."""
    return ROOT
# Intentional checkpoints live apart from automatic captures so the latter can be cleared alone.
CHECKPOINTS = 'checkpoints'
type Json = None | bool | int | float | str | list[Json] | dict[str, Json]


# Typed as returning `object`, so every caller narrows the decoded value before using it.
read_json: Callable[[str], object] = json.loads


def decoded_object(value: object) -> TypeIs[dict[str, object]]:
    """Whether a `read_json` result is a JSON object; its keys are then always strings."""
    return isinstance(value, dict)


def decoded_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def keywords(operator: Operator) -> dict[str, Json]:
    values = operator.as_keywords(ignore=('all_allowances',))
    result: dict[str, Json] = {}
    for name, value in values.items():
        if value is None or isinstance(value, (str, int, float, bool)):
            result[name] = value
        else:
            raise TypeError(f'Cannot record operator property {name}: {type(value).__name__}')
    return result


@dataclass
class Recording:
    stream: TextIO
    started: float
    error: str = ''  # The first trace write failure; later events are dropped and it is reported.


@dataclass
class Removal:
    """What `clear` deleted under the capture root."""
    directories: int = 0
    archives: int = 0
    size: int = 0


_active: Recording | None = None
_sources: dict[str, bytes] = {}
@dataclass(frozen=True)
class Digested:
    """The frozen source last hashed and its digest: hashing it again on every recorded
    operation would read several megabytes, including the Rust helper's binary."""
    sources: dict[str, bytes]
    digest: str


_digested: Digested | None = None


@dataclass(frozen=True, slots=True)
class SourceFile:
    """A source file's content as read, with the stamp that shows it is still current."""
    modified: int
    size: int
    content: bytes


# Registration runs on every enable; rereading an unchanged file (the Rust helper's binary
# is about 18 MB) would cost most of an enable.
_read: dict[str, SourceFile] = {}


def frozen_folders(root: Path) -> dict[str, tuple[str, ...]]:
    """Each directory whose source is frozen, relative to the package, with the name patterns
    frozen from it. A packaged or extracted copy can lack the Rust source folders."""
    crates = root / 'native/crates'
    folders: dict[str, tuple[str, ...]] = {'': ('*.py',), 'native': ('Cargo.*', '*.toml')}
    for crate in ('native', 'native/geometry', *(f'native/crates/{path.name}' for path in
                  (sorted(crates.iterdir()) if crates.is_dir() else ()))):
        _ = folders.setdefault(crate, ('Cargo.toml',))
        folders[f'{crate}/src'] = ('*.rs',)
    return {folder: patterns for folder, patterns in folders.items() if (root / folder).is_dir()}


def current(path: str, stat: os.stat_result) -> bytes:
    """The file's content, read again only when its modification time or size changed."""
    known = _read.get(path)
    if known is None or known.modified != stat.st_mtime_ns or known.size != stat.st_size:
        with open(path, 'rb') as stream:
            known = _read[path] = SourceFile(stat.st_mtime_ns, stat.st_size, stream.read())
    return known.content


def initialize() -> None:
    """Freeze the source at registration so later disk edits cannot mislabel a recording."""
    global _sources, _digested
    root = Path(__file__).parent
    found: dict[str, bytes] = {}
    for folder, patterns in frozen_folders(root).items():
        # On Windows a directory listing carries each file's stat without another system call.
        with os.scandir(root / folder) as entries:
            for entry in entries:
                if entry.is_file() and any(fnmatch(entry.name, p) for p in patterns):
                    found[f'{folder}/{entry.name}' if folder else entry.name] = current(
                        entry.path, entry.stat())
    sources = dict(sorted(found.items()))
    binary = deployed_binary()
    if binary is not None:
        # A running Blender retains its loaded engine after native/active.txt changes.
        version = binary.parent.name
        sources[f'native/deployed/{version}/{binary.name}'] = current(str(binary), binary.stat())
        sources['native/active.txt'] = (version+'\n').encode('ascii')
    # Unchanged source keeps the frozen mapping, and with it the archive digest.
    if sources != _sources:
        _sources = sources
        _digested = None


def event(kind: str, **details: Json) -> None:
    if _active is not None and _active.error == '':
        try:
            _ = _active.stream.write(json.dumps(dict(event=kind,
                seconds=monotonic()-_active.started, **details)) + '\n')
            _active.stream.flush()
        except OSError as error:
            _active.error = str(error)


def active() -> bool:
    return _active is not None


def rejection(error: BaseException) -> None:
    candidates = error.candidates if isinstance(error, RefusedInput) else ()
    event('rejected', reason=str(error), exception=type(error).__name__,
          diagnostic=error.diagnostic if isinstance(error, RefusedInput) else '',
          candidates=refused_candidates(candidates),
          traceback=''.join(traceback.format_exception(error)))


def refused_candidates(candidates: tuple[CandidateRefusal, ...]) -> list[Json]:
    return [dict(border=row.border, stage=row.stage, reason=row.message, reasons=row.reasons,
                 vertices=list(row.vertices), measured=None if row.measured is None else
                 dict(reached=row.measured.reached, requested=row.measured.requested),
                 diagnostic=row.diagnostic) for row in candidates]


def archive_sources() -> Path:
    """Write the content-addressed archive of the registered source once; return its path."""
    with storage_access(ROOT):
        if len(_sources) == 0:
            initialize()
        global _digested
        if _digested is None or _digested.sources is not _sources:
            # Length prefixes keep name/content boundaries unambiguous, so different
            # sources cannot share one archive name.
            hashed = sha256()
            for name, data in _sources.items():
                for part in (name.encode(), data):
                    hashed.update(len(part).to_bytes(8, 'little'))
                    hashed.update(part)
            _digested = Digested(_sources, hashed.hexdigest())
        digest = _digested.digest
        archive = ROOT / (digest + '.zip')
        if not archive.exists():
            # Write beside the final name and rename: an interrupted write must not leave a
            # truncated archive that later captures of the same source would reuse by name.
            # Each Blender process owns its temporary file even when capturing identical code.
            partial = ROOT / (digest + '.' + uuid4().hex + '.zip.partial')
            try:
                with ZipFile(partial, 'w', compression=ZIP_DEFLATED) as target:
                    for name, data in _sources.items():
                        target.writestr('topopatch/' + name, data)
                _ = partial.replace(archive)
            finally:
                partial.unlink(missing_ok=True)
        return archive


def manifest(context: Context, idname: str, options: dict[str, Json], archive: Path,
             **details: Json) -> dict[str, object]:
    return dict(operator=idname, options=options, blender=bpy.app.version_string,
                build=bpy.app.build_hash.decode(), executable=bpy.app.binary_path,
                source_archive=archive.name, original_file=bpy.data.filepath, mode=context.mode,
                active_object=context.object.name if context.object is not None else None,
                native_analysis=using_native(), exact_gap=improved_matching(context),
                least_stretch=stretch_relaxation(context),
                trial_seconds=trial_seconds(context), **details)


def save_input(directory: Path) -> None:
    """Save a compressed copy of the whole current scene without changing the user's file path."""
    result = bpy.ops.wm.save_as_mainfile(filepath=str(directory / 'input.blend'), copy=True,
        compress=True, relative_remap=False, show_save_modified_images_dialog=False)
    if result != {'FINISHED'}:
        raise OSError('Blender did not save the development input snapshot')


def new_directory(parent: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    return parent / (stamp + '-' + uuid4().hex[:10])


@contextmanager
def capture(context: Context, operator: Operator) -> Generator[str]:
    """Record before execution, outside its calculation budget; never overwrite the user's file."""
    global _active
    preferences = addon_preferences(context)
    enabled = preferences is not None and preferences.development_capture
    if not enabled or _active is not None:
        yield ''
        return
    with ExitStack() as resources:
        directory = new_directory(ROOT)
        try:
            _ = resources.enter_context(storage_access(ROOT))
            directory.mkdir(parents=True)
            data = manifest(context, operator.bl_idname, keywords(operator), archive_sources())
            _ = (directory / 'attempt.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
            save_input(directory)
            stream = (directory / 'events.jsonl').open('w', encoding='utf-8')
        except (OSError, RuntimeError, TypeError) as error:
            operator.report({'WARNING'}, f'Topopatch development capture failed: {error}')
            # A directory without input.blend cannot be replayed; the warning above is the record.
            rmtree(directory, ignore_errors=True)
            yield ''
            return
        with stream:
            _active = Recording(stream, monotonic())
            try:
                event('begin')
                yield str(directory)
            except BaseException as error:
                rejection(error)
                raise
            finally:
                if _active.error != '':
                    operator.report({'WARNING'}, 'Development trace incomplete: ' + _active.error)
                _active = None


def checkpoint(context: Context, idname: str, options: dict[str, Json], *, capture_path: str,
               evidence: candidate_audit.Archive | None = None,
               warn: Callable[[str],None] = lambda _: None, **details: Json) -> Path:
    """Keep one attempt deliberately: promote its automatic capture, or save the input now.

    Promotion moves the capture directory, trace included, under `checkpoints/`. Saving now
    records the current scene, which equals the attempt's input only while the mesh is still
    unchanged, as after a refusal; the caller decides that by passing an empty `capture_path`.
    Raises RuntimeError when `capture_path` names no promotable capture, and OSError,
    RuntimeError or TypeError when nothing could be written, leaving no partial directory.
    The candidate evidence is optional: `warn` reports its failure and the attempt is kept.
    """
    with storage_access(ROOT):
        checkpoints = ROOT / CHECKPOINTS
        if capture_path != '':
            existing = Path(capture_path)
            # Saving now instead would label the current mesh, possibly the result, as the input.
            if not (existing / 'input.blend').is_file() or existing.resolve().parent != ROOT.resolve():
                raise RuntimeError(f'The capture {existing} is not an automatic capture under {ROOT}')
            checkpoints.mkdir(parents=True, exist_ok=True)
            promoted = checkpoints / existing.name
            _ = move(str(existing), str(promoted))
            return promoted
        directory = new_directory(checkpoints)
        directory.mkdir(parents=True)
        try:
            data = manifest(context, idname, options, archive_sources(), kind='checkpoint',
                            **details)
            _ = (directory / 'attempt.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
            save_input(directory)
        except (OSError, RuntimeError, TypeError):
            rmtree(directory, ignore_errors=True)
            raise
        if evidence is not None:
            candidate_audit.save(directory,evidence,warn)
        return directory


def referenced_archives(checkpoints: Path) -> set[str] | None:
    """Archive names checkpoints cite; None when any checkpoint's metadata is incomplete."""
    names: set[str] = set()
    if not checkpoints.is_dir():
        return names
    for directory in checkpoints.iterdir():
        if not directory.is_dir():
            continue
        path = directory / 'attempt.json'
        try:
            data = read_json(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None
        if not decoded_object(data):
            return None
        archive = data.get('source_archive')
        if not isinstance(archive, str) or archive == '':
            return None
        names.add(archive)
    return names


def clear(*, everything: bool) -> Removal:
    """Delete automatic captures, or every record, directly under the capture root.

    Automatic clearing keeps `checkpoints/` and the source archives its manifests reference
    (every archive when checkpoint metadata is incomplete). Both modes refuse while a capture
    writer holds the shared storage lock. Partial archives remain untouched, including those
    left by interrupted writers or writers running older code without storage locking.
    Entries that resolve outside the root, such as links, are never followed. OSError from a
    deletion propagates after the entries already removed; the caller reports it.
    """
    with storage_access(ROOT, exclusive=True):
        removal = Removal()
        root = ROOT.resolve()
        if not root.is_dir():
            return removal
        kept = set[str]() if everything else referenced_archives(root / CHECKPOINTS)
        for entry in sorted(root.iterdir()):
            resolved = entry.resolve()
            if resolved.parent != root:
                continue
            if entry.is_dir():
                if entry.name == CHECKPOINTS and not everything:
                    continue
                removal.size += sum(path.stat().st_size for path in entry.rglob('*') if path.is_file())
                rmtree(entry)
                removal.directories += 1
            elif entry.suffix == '.zip' or entry.name.endswith('.zip.partial'):
                # Another Blender process may still be writing a partial archive.
                if kept is None or entry.name in kept or entry.name.endswith('.partial'):
                    continue
                removal.size += entry.stat().st_size
                entry.unlink()
                removal.archives += 1
        return removal
