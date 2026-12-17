# SPDX-License-Identifier: CC0-1.0
"""Cached capture-folder size, scanned in short timer slices outside panel drawing."""
from collections.abc import Generator
from dataclasses import dataclass
import os
from pathlib import Path
from time import monotonic
import bpy
from .development import root


def file_sizes(root: Path) -> Generator[int]:
    """Count regular files without following links outside the capture directory."""
    pending = [root]
    while len(pending) > 0:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink() or entry.is_junction():
                            yield 0
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(Path(entry.path))
                        yield entry.stat(follow_symlinks=False).st_size if entry.is_file(
                            follow_symlinks=False) else 0
                    except FileNotFoundError:
                        continue  # Captures can be cleared while a scan is in progress.
        except FileNotFoundError:
            continue


@dataclass
class Storage:
    root: Path | None = None
    size: int | None = None
    updated: float = float('-inf')
    revision: int = 0
    scanning_revision: int = 0
    scan: Generator[int] | None = None
    total: int = 0
    failed: bool = False


STORAGE = Storage()


def cancel() -> None:
    if bpy.app.timers.is_registered(advance):
        bpy.app.timers.unregister(advance)
    if STORAGE.scan is not None:
        STORAGE.scan.close()
        STORAGE.scan = None


def invalidate() -> None:
    STORAGE.revision += 1
    STORAGE.updated = float('-inf')


def advance() -> float | None:
    scan = STORAGE.scan
    if scan is None:
        return None
    deadline = monotonic()+.005
    try:
        while monotonic() < deadline:
            STORAGE.total += next(scan)
        return .05
    except StopIteration:
        STORAGE.size = STORAGE.total
        STORAGE.failed = False
    except OSError:
        STORAGE.failed = True
    scan.close()
    STORAGE.scan = None
    STORAGE.updated = (
        monotonic() if STORAGE.revision == STORAGE.scanning_revision else float('-inf'))
    manager = bpy.context.window_manager
    if manager is not None:
        for window in manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()
    return None


def label() -> str:
    if STORAGE.root != root():
        cancel()
        STORAGE.root, STORAGE.size = root(), None
        STORAGE.failed = False
        invalidate()
    if STORAGE.scan is None and monotonic()-STORAGE.updated >= 30:
        STORAGE.total = 0
        STORAGE.scanning_revision = STORAGE.revision
        STORAGE.scan = file_sizes(root())
        bpy.app.timers.register(advance, first_interval=0, persistent=True)
    if STORAGE.failed:
        return 'Capture storage: unavailable'
    size = STORAGE.size
    if size is None:
        return 'Capture storage: calculating…'
    amount = f'{size/2**30:.2f} GiB' if size >= 2**30 else f'{size/2**20:.1f} MiB'
    return f'Capture storage: {amount}'
