# SPDX-License-Identifier: CC0-1.0
"""Owned numeric buffer types shared by capture and batch planning without Blender imports."""
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
import numpy as np
from typing import Final, TypeIs, final, override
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


@dataclass(frozen=True, slots=True)
class Matches:
    """The rows that name a counterpart, and the counterpart each of them names."""
    rows: Integers
    partners: Integers


class Created(Enum):
    """What a composed row came from when no source row gave it."""
    CREATED = 'created'


class Removed(Enum):
    """Where a source row went when the edit removed it."""
    REMOVED = 'removed'


class Unpaired(Enum):
    """The mirror partner of a vertex that has none on an axis."""
    UNPAIRED = 'unpaired'


class Outside(Enum):
    """Where a source row lies when a subset leaves it out."""
    OUTSIDE = 'outside'


class Supplied(Enum):
    """Which row a fill's row created when the surviving source already supplied it."""
    SUPPLIED = 'supplied'


CREATED: Final = Created.CREATED
REMOVED: Final = Removed.REMOVED
UNPAIRED: Final = Unpaired.UNPAIRED
OUTSIDE: Final = Outside.OUTSIDE
SUPPLIED: Final = Supplied.SUPPLIED

# What the shared int32 buffer holds for a row without a counterpart. Only the maps below
# read or write it; their callers see each map's named case.
_ABSENT = -1


def _placed(count: int, rows: Integers, counterparts: Integers) -> Integers:
    """A buffer of `count` rows in which each of `rows` names its counterpart."""
    values = np.full(count, _ABSENT, dtype=np.int32)
    values[rows] = counterparts
    return frozen(values)


def _leading(counterparts: Integers, count: int) -> Integers:
    """A buffer of `count` rows whose first rows name `counterparts` in order."""
    return _placed(count, np.arange(len(counterparts), dtype=np.int32), counterparts)


def _packed(rows: Iterable[int | Enum]) -> Integers:
    return frozen(np.array([_ABSENT if isinstance(row, Enum) else row for row in rows],
                           dtype=np.int32))


class RowMap[Absent: Enum](ABC):
    """The counterpart each row names, or the map's own named case for a row without one
    (native `region_context::RowMap`). Each relation is its own subclass. `rows` exposes the
    int32 buffer only for exchange with the Rust helper and Python's captured buffers."""
    def __init__(self, rows: Integers) -> None:
        """Wrap a buffer from the Rust helper, which validated it, or one built here."""
        self._rows: Integers = rows

    @property
    @abstractmethod
    def absent(self) -> Absent:
        """What a row without a counterpart gives."""

    @property
    def rows(self) -> Integers:
        """The shared int32 buffer, for the Rust helper and captured buffers only."""
        return self._rows

    def __len__(self) -> int:
        return len(self._rows)

    @override
    def __eq__(self, other: object) -> bool:
        return (isinstance(other, RowMap) and self.absent is other.absent
                and np.array_equal(self._rows, other.rows))

    @override
    def __hash__(self) -> int:
        return hash(self._rows.tobytes())

    @override
    def __repr__(self) -> str:
        return f'{type(self).__name__}({[self.get(row) for row in range(len(self))]!r})'

    def get(self, row: int) -> int | Absent:
        """The counterpart of `row`, which must exist."""
        value = int(self._rows.item(row))
        return self.absent if value < 0 else value

    def image(self, row: int) -> int:
        """The counterpart of `row`, which must have one."""
        value = int(self._rows.item(row))
        if value < 0:
            raise ValueError(f'Row {row} is {self.absent.name}')
        return value

    def pairs(self) -> dict[int, int]:
        """Every row that has a counterpart, with it."""
        found = self.matches()
        return dict(zip(integer_list(found.rows), integer_list(found.partners), strict=True))

    def matches(self) -> Matches:
        """Every row that has a counterpart, with it, as arrays."""
        rows = np.flatnonzero(self.matched()).astype(np.int32)
        return Matches(rows, self._rows[rows])

    def matches_at(self, rows: Integers) -> Matches:
        """The positions within `rows` whose row has a counterpart, with it."""
        images = self._rows[rows]
        found = np.flatnonzero(images >= 0).astype(np.int32)
        return Matches(found, images[found])

    def naming(self, targets: set[int]) -> list[int]:
        """The rows whose counterpart is one of `targets`."""
        wanted = np.array(sorted(targets), dtype=np.int32)
        return integer_list(np.flatnonzero(np.isin(self._rows, wanted)).astype(np.int32))

    def matched(self) -> Flags:
        """Whether each row has a counterpart."""
        return self._rows >= 0

    def matched_at(self, rows: Integers) -> Flags:
        """Whether each of `rows` has a counterpart."""
        return self._rows[rows] >= 0

    def complete_images(self, rows: Integers) -> Integers | None:
        """The counterparts of `rows`, or None when any of them has none."""
        images = self._rows[rows]
        return None if np.any(images < 0) else images

    def images(self, rows: Integers) -> Integers:
        """The counterparts of `rows`, every one of which must have one."""
        images = self.complete_images(rows)
        if images is None:
            raise ValueError(f'A mapped row is {self.absent.name}')
        return images


@final
class SourceRows(RowMap[Created]):
    """The source row each composed row came from, `CREATED` for a new one."""

    @property
    @override
    def absent(self) -> Created:
        return CREATED

    @classmethod
    def leading(cls, sources: Integers, count: int) -> 'SourceRows':
        """`count` composed rows: the survivors, naming `sources` in order, then created rows."""
        return cls(_leading(sources, count))

    def inverse(self, count: int) -> 'KeptRows':
        """Where each of `count` source rows went."""
        found = self.matches()
        return KeptRows(_placed(count, found.partners, found.rows))


@final
class KeptRows(RowMap[Removed]):
    """The composed row each source row became, `REMOVED` for one the edit removed."""

    @property
    @override
    def absent(self) -> Removed:
        return REMOVED

    @classmethod
    def compacted(cls, keep: Flags) -> 'KeptRows':
        """Where each row lands when only the rows `keep` marks survive, in order."""
        kept = np.flatnonzero(keep).astype(np.int32)
        return cls(_placed(len(keep), kept, np.arange(len(kept), dtype=np.int32)))



@final
class SubsetRows(RowMap[Outside]):
    """Each source row's position in a subset, `OUTSIDE` for a row the subset leaves out."""

    @property
    @override
    def absent(self) -> Outside:
        return OUTSIDE

    @classmethod
    def of(cls, chosen: Integers, count: int) -> 'SubsetRows':
        """The positions of `chosen` among `count` source rows."""
        return cls(_placed(count, chosen, np.arange(len(chosen), dtype=np.int32)))


@final
class FillRows(RowMap[Supplied]):
    """The composed row each row of one fill created, `SUPPLIED` for one, such as a rim
    vertex, that the surviving source already had."""

    @property
    @override
    def absent(self) -> Supplied:
        return SUPPLIED

    @classmethod
    def of(cls, rows: Iterable[int | Supplied]) -> 'FillRows':
        return cls(_packed(rows))


@final
class MirrorRows(RowMap[Unpaired]):
    """Each vertex's mirror partner on one axis, `UNPAIRED` for a vertex without one."""

    @property
    @override
    def absent(self) -> Unpaired:
        return UNPAIRED

    @classmethod
    def of(cls, partners: Iterable[int | Unpaired]) -> 'MirrorRows':
        return cls(_packed(partners))

    @classmethod
    def partial(cls, count: int, rows: Integers, partners: Integers) -> 'MirrorRows':
        """A map of `count` vertices in which only `rows` are paired, each with the matching
        `partners` row."""
        return cls(_placed(count, rows, partners))

    def at(self, row: int) -> int | Unpaired:
        """The partner of `row`; a row past the captured vertices is unpaired."""
        return self.get(row) if 0 <= row < len(self._rows) else UNPAIRED

    def partner_or_self(self) -> Integers:
        """Each row's partner, or the row itself when it has none."""
        return np.where(self.matched(), self._rows, np.arange(len(self._rows), dtype=np.int32)
                        ).astype(np.int32)

    def reciprocal(self) -> Flags:
        """Whether each row names a partner that names it back."""
        ids = np.arange(len(self._rows), dtype=np.int32)
        return self.matched() & np.equal(self._rows[self.partner_or_self()], ids)

    def fixed(self) -> Flags:
        """Whether each row is its own partner: it lies on the mirror plane."""
        return np.equal(self._rows, np.arange(len(self._rows), dtype=np.int32))

    def differs_at(self, rows: Integers, expected: Integers) -> Flags:
        """Whether each of `rows` has no partner or one other than its `expected` row."""
        return np.not_equal(self._rows[rows], expected)

    def agrees(self, other: 'MirrorRows') -> Flags:
        """Whether each row has the same partner, or none, in both maps."""
        return np.equal(self._rows, other.rows)

    def with_pairs(self, rows: Integers, partners: Integers) -> 'MirrorRows':
        """A copy that also pairs each of `rows` with the matching `partners` row, both ways."""
        values = self._rows.copy()
        values[rows] = partners
        values[partners] = rows
        return MirrorRows(frozen(values))

    def without(self, row: int) -> 'MirrorRows':
        """A copy in which `row` names no partner."""
        rows = self._rows.copy()
        rows[row] = _ABSENT
        return MirrorRows(rows)


@dataclass(frozen=True, slots=True)
class AxisMap:
    """One enabled mirror axis (0, 1 or 2) with each source vertex's partner row across it."""
    axis: int
    map: MirrorRows


@dataclass(frozen=True, slots=True)
class AxisRows:
    """One mirror axis with its raw int32 partner rows, as the Rust helper reads them."""
    axis: int
    rows: Integers


# Each enabled mirror axis with its partner rows.
type Maps = tuple[AxisMap, ...]


def kept_maps(maps: Maps, points: Integers, count: int) -> Maps:
    """`maps` of a mesh of `count` vertices, for the mesh with only its `points`."""
    places = np.full(count,_ABSENT,dtype=np.int32)
    places[points] = np.arange(len(points),dtype=np.int32)
    result: list[AxisMap] = []
    for entry in maps:
        partners = entry.map.rows[points]
        kept: Integers = np.where(partners<0,_ABSENT,places[partners]).astype(np.int32)
        result.append(AxisMap(entry.axis,MirrorRows(frozen(kept))))
    return tuple(result)


def axis_maps(maps: Maps) -> dict[int, MirrorRows]:
    """Each axis of `maps` with its partner rows."""
    return {entry.axis: entry.map for entry in maps}


def map_buffers(maps: Maps) -> tuple[AxisRows, ...]:
    """The raw partner rows of `maps`, for the Rust helper."""
    return tuple(AxisRows(entry.axis, entry.map.rows) for entry in maps)
