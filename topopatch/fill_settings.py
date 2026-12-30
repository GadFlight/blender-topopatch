# SPDX-License-Identifier: CC0-1.0
"""Fill settings that either name a choice or give a number (native `fill_options.rs`).

Blender's number properties hold these as one integer or float, and saved operator records keep
that number. The `read_` functions turn a stored number into a setting where an operator or a
record is read, and the `stored_` functions turn it back.
"""
from dataclasses import dataclass, replace
from enum import Enum, StrEnum, auto
from typing import Final, Literal
import numpy as np

STORED_AUTOMATIC: Final = -1
"""The Coarseness and Loops properties' number for an automatic choice."""

AUTOMATIC_COARSE_START = 20  # Highest level automatic coarseness tries, before rim capping.


class Scan(StrEnum):
    """What a Density request searches for: its factor itself, or a step beyond it."""
    EXACT = 'EXACT'
    LOOSER = 'LOOSER'
    DENSER = 'DENSER'


type Direction = Literal[Scan.LOOSER, Scan.DENSER]


def read_scan(stored: int) -> Scan:
    match stored:
        case -1: return Scan.LOOSER
        case 0: return Scan.EXACT
        case 1: return Scan.DENSER
        case _: raise ValueError(f'Unknown stored scan: {stored}')


def stored_scan(scan: Scan) -> int:
    match scan:
        case Scan.LOOSER: return -1
        case Scan.EXACT: return 0
        case Scan.DENSER: return 1


def passes(direction: Direction, origin: float, density: float) -> bool:
    """Whether `density` lies beyond `origin` this way, in the single precision Blender
    stores a station in."""
    before, after = np.float32(origin), np.float32(density)
    return bool(after<before if direction is Scan.LOOSER else after>before)


class AutomaticLoops(StrEnum):
    AUTOMATIC = 'AUTOMATIC'


AUTOMATIC: Final = AutomaticLoops.AUTOMATIC
type Loops = int | AutomaticLoops
"""The concentric loops a request asks for: a count, or `AUTOMATIC` for the fill's own."""


def read_loops(stored: int) -> Loops:
    return AUTOMATIC if stored==STORED_AUTOMATIC else stored


class Simple(StrEnum):
    SIMPLE = 'SIMPLE'


SIMPLE: Final = Simple.SIMPLE
type Level = int | Simple
"""The coarseness of one fill: rows this many edges apart, or Simple Fill's plain grid."""


@dataclass(frozen=True, slots=True)
class Automatic:
    """A request for the best coarseness no coarser than `coarsest`."""
    coarsest: int = AUTOMATIC_COARSE_START


type Coarseness = Level | Automatic


def row_spacing(coarseness: Coarseness) -> int:
    """The spacing of rows that set their density directly: full resolution unless one
    spacing was requested."""
    return coarseness if isinstance(coarseness,int) else 1


def alternatives(coarseness: Coarseness, rim: int) -> tuple[Coarseness,...]:
    """The requests a search compares for a border of `rim` edges, coarsest first and
    `coarseness` itself last (native `Coarseness::alternatives`)."""
    if not isinstance(coarseness,Automatic) or rim<=4:
        return (coarseness,)
    return (*range(min(coarseness.coarsest,rim//4),1,-1),coarseness)


def read_coarseness(stored: int) -> Coarseness:
    return Automatic() if stored==STORED_AUTOMATIC else SIMPLE if stored==0 else stored


def stored_level(level: Level) -> int:
    """The Coarseness property's number for one level; Simple Fill is 0."""
    return 0 if level is SIMPLE else level


def read_level(level: int | str) -> Level:
    """A level as the Rust helper returns it."""
    return level if isinstance(level,int) else Simple(level)


class Reference(Enum):
    """The count a `FaceTarget` factor multiplies (native `fill_options::Reference`)."""
    SOURCE = auto()  # The faces replaced. Only a Density request, a share of them, uses it.
    BORDER = auto()  # Square faces as wide as the border's mean edge, whatever the source's faces.


@dataclass(frozen=True, slots=True)
class FaceTarget:
    """The face count a fill aims for, as a multiple of a reference count."""
    factor: float
    reference: Reference
    spacing: int = 1
    """How many border edges long the cells should be."""

    def spaced(self, spacing: int) -> 'FaceTarget':
        """This target at rows `spacing` edges apart."""
        return replace(self,factor=self.factor/spacing,spacing=spacing)


class SearchTime(Enum):
    PREFERRED = 'preferred'


PREFERRED: Final = SearchTime.PREFERRED
"""The search time set in the add-on preferences."""


def read_search_time(stored: float) -> float | SearchTime:
    return PREFERRED if stored<0. else stored