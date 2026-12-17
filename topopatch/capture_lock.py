# SPDX-License-Identifier: CC0-1.0
"""Nonblocking process locks keep capture clearing separate from active writers."""
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
import ctypes
from ctypes import wintypes
from errno import EACCES, EAGAIN
from typing import final
try:
    import msvcrt
except ImportError:
    msvcrt = None


@final
class Overlapped(ctypes.Structure):
    _fields_ = [('internal', ctypes.c_size_t), ('internal_high', ctypes.c_size_t),
                ('offset', wintypes.DWORD), ('offset_high', wintypes.DWORD),
                ('event', wintypes.HANDLE)]


if msvcrt is not None:
    locking = ctypes.WinDLL('kernel32', use_last_error=True).LockFileEx
    locking.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                        wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(Overlapped)]
    locking.restype = wintypes.BOOL
else:
    locking = ctypes.CDLL(None, use_errno=True).flock
    locking.argtypes = [ctypes.c_int, ctypes.c_int]
    locking.restype = ctypes.c_int


LOCKFILE_FAIL_IMMEDIATELY = 1
LOCKFILE_EXCLUSIVE_LOCK = 2
ERROR_LOCK_VIOLATION = 33
LOCK_SH, LOCK_EX, LOCK_NB = 1, 2, 4  # POSIX flock values on Linux and macOS.
BUSY = 'Capture storage is busy; retry after recording or clearing'


@contextmanager
def storage_access(root: Path, *, exclusive: bool = False) -> Generator[None]:
    """Writers coexist; clearing refuses while any writer is active, without blocking Blender.

    Replay roots share their parent capture root's lock. Keep the lock file permanently:
    unlinking it would let two processes lock different files at the same path. Closing the
    handle releases the lock, including on process termination; no stale-owner cleanup is needed.
    """
    root = root.resolve()
    while root.name == 'replays':
        root = root.parent
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.capture.lock').open('a+b') as stream:
        if msvcrt is not None:
            overlapped = Overlapped()
            handle = msvcrt.get_osfhandle(stream.fileno())
            if not locking(handle, LOCKFILE_FAIL_IMMEDIATELY
                           | (LOCKFILE_EXCLUSIVE_LOCK if exclusive else 0), 0, 1, 0,
                           ctypes.byref(overlapped)):
                error = ctypes.get_last_error()
                if error == ERROR_LOCK_VIOLATION:
                    raise PermissionError(BUSY)
                raise ctypes.WinError(error)
        else:
            if locking(stream.fileno(), (LOCK_EX if exclusive else LOCK_SH) | LOCK_NB) != 0:
                error = ctypes.get_errno()
                if error in (EACCES, EAGAIN):
                    raise PermissionError(BUSY)
                raise OSError(error, 'Capture storage lock failed; retry after recording or clearing')
        yield
