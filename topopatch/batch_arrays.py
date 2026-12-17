# SPDX-License-Identifier: CC0-1.0
"""Owned numeric buffer types shared by capture and batch planning without Blender imports."""
import numpy as np
from typing import TypeIs
from numpy.typing import NDArray
from .analysis_engine import current_engine

type Floats = np.ndarray[tuple[int, int], np.dtype[np.float32]]
type FloatVector = np.ndarray[tuple[int], np.dtype[np.float32]]
type Integers = np.ndarray[tuple[int, ...], np.dtype[np.int32]]
type Flags = np.ndarray[tuple[int, ...], np.dtype[np.bool_]]

# Blender's foreach_get/foreach_set copy a whole block only for a buffer whose format is
# exactly 'i' (bpy_rna.cc, foreach_compat_buffer). NumPy's int32 reports 'l' on Windows and
# silently takes the per-element path: 36 ms against 0.2 ms for 1.6 million corners. intc is
# 'i' on every platform and has int32's bytes, so `.view(np.int32)` and `.tobytes()` agree.
BlenderInt = np.intc


def blender_ints[T: np.generic](values: NDArray[T]) -> NDArray[np.intc]:
    """View four-byte integers as the buffer `foreach_set` block-copies; nothing is copied."""
    assert values.dtype.kind == 'i' and values.dtype.itemsize == 4, values.dtype
    return values.view(BlenderInt)


def frozen[T: np.generic](values: NDArray[T]) -> NDArray[T]:
    """Own immutable bytes, rather than a read-only view of someone else's mutable storage."""
    return np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)


def is_array(value: object) -> TypeIs[NDArray[np.generic]]:
    return isinstance(value, np.ndarray)


def array_base(values: NDArray[np.generic]) -> object:
    """What a NumPy array borrows its memory from, or None when it owns it.

    NumPy's stubs declare an array or None, but the owner can be any buffer exporter:
    bytes, a memoryview or the native engine's buffers. Callers narrow the result.
    """
    return values.base


def is_view(value: object) -> TypeIs[memoryview]:
    return isinstance(value, memoryview)


def exporter(view: memoryview) -> object:
    """The object a memoryview exposes, to be narrowed before use."""
    return view.obj


def immutable[T:np.generic](values:NDArray[T])->bool:
    """Prove bytes or the package's immutable native exporter, including every NumPy view."""
    base: object = values
    while is_array(base):
        if base.flags.writeable:
            return False
        base = array_base(base)
    if is_view(base):
        if not base.readonly:
            return False
        base = exporter(base)
    engine = current_engine()
    return (isinstance(base, bytes) or engine is not None
            and isinstance(base, (engine.IndexBuffer, engine.MeshBuffer)))



def integer_list(values: Integers) -> list[int]:
    result: list[int] = values.ravel().tolist()
    return result
