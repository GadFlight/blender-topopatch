# SPDX-License-Identifier: CC0-1.0
"""Shared surrounding-layer ownership and damped relaxation over local BTR rows."""
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .surface_nearest import nearest_point
from . import physical_relax
from .batch_arrays import Flags, Floats, FloatVector, Integers, integer_list
from .batch_data import MeshData
from .batch_repair import Context
from .geometry import CircleRetry, check_deadline
from .batch_boundary import HIDDEN_CONTACT
from .symmetry import Orbit

class FaceChecks(Protocol):
    polygons: list[Integers]
    def blocked(self, positions: Floats, reference: Floats, deadline: float | None, *,
                final: bool = False) -> set[int]: ...

type OrbitOf = Callable[[int], Orbit]
type Project = Callable[[Floats, list[int]], None]
type Expand = Callable[[set[int]], set[int]]
type FinalBlocks = Callable[[Floats, Floats], set[int]]


@dataclass(frozen=True)
class Grown:
    """The vertices surrounding layers reached, ring and interior included, and those of
    them that may move."""
    reached: set[int]
    movable: set[int]


def grow(data: MeshData, ring: set[int], interior: set[int], layers: int, move_boundary: bool,
         deadline: float | None) -> Grown:
    """Grow through visible edges, preserving hidden vertices and open mesh rims."""
    context = Context(data,deadline=deadline)
    reached, frontier = ring | interior, set(ring)
    movable = set(ring) if move_boundary else set[int]()
    for _ in range(layers):
        check_deadline(deadline, 'finding surrounding layers')
        frontier = set(integer_list(context.layer(np.array(sorted(frontier), dtype=np.int32),
                                                  np.array(sorted(reached), dtype=np.int32))))
        if len(frontier) == 0:
            break
        reached.update(frontier)
        movable.update(frontier)
    return Grown(reached, movable)


def protect(movable: set[int], ring: set[int], interior: set[int], move_boundary: bool,
            hidden: Flags, orbit: OrbitOf, *, pin_hidden: bool = False) -> None:
    """Keep fixed orbits out of the move and apply the caller's hidden-geometry policy."""
    protected = {v for root in interior | (set[int]() if move_boundary else ring)
                 for v in orbit(root).vertices()}
    for vertex in tuple(movable):
        members = set(orbit(vertex).vertices())
        if members & protected:
            movable.difference_update(members)
        elif any(hidden.item(v) for v in members):
            if not pin_hidden:
                raise CircleRetry(HIDDEN_CONTACT)
            movable.difference_update(members)
        else:
            movable.update(members)
    movable.difference_update(interior)


def sweep_passes(tangent: bool) -> int:
    return 30 if tangent else 20


@dataclass
class Sweep:
    """Share numerical steps while callers own projection and final-face policy."""
    source: Floats
    movable: Integers
    neighbors: list[list[int]]
    table: FaceChecks
    tolerance: float
    tangent: bool
    deadline: float | None
    project: Project
    expand: Expand
    final_blocks: FinalBlocks
    surface: BVHTree | None = None
    # For movable rows, the two boundary neighbours a boundary vertex balanced on one side
    # only may slide between (native LocalRelaxation::slides).
    slides: dict[int, tuple[int, int]] = field(default_factory=dict)

    def projected(self, proposal: Floats, only: list[int]) -> None:
        if self.surface is not None:
            for v in only:
                check_deadline(self.deadline,'projecting the relaxed surroundings')
                hit = nearest_point(self.surface,Vector((
                    proposal.item(v,0),proposal.item(v,1),proposal.item(v,2)))).location
                if hit is not None:
                    proposal[v] = hit.x,hit.y,hit.z
        self.project(proposal,only)

    def limit(self, proposal: Floats, baseline: Floats, *, final: bool = False) -> Floats:
        original = proposal[self.movable].copy()
        attempts = np.zeros(len(self.movable), dtype=np.int32)
        while True:
            check_deadline(self.deadline, 'limiting local relaxation')
            bad = self.table.blocked(proposal, baseline, self.deadline)
            if final:
                bad.update(self.final_blocks(proposal, baseline))
            if len(bad) == 0:
                return proposal
            blocked = np.array(sorted(self.expand(bad)), dtype=np.int32)
            different: Flags = np.asarray(
                np.any( np.not_equal( proposal[self.movable], baseline[self.movable]), axis=1),
                dtype=np.bool_)
            rows = np.flatnonzero(np.logical_and(np.isin(self.movable, blocked), different))
            if len(rows) == 0 or np.all(attempts[rows] >= 14):
                return baseline.copy()
            attempts[rows] += 1
            fractions = np.where(attempts[rows] < 14, .5**attempts[rows], 0).astype(np.float32)
            indices = self.movable[rows]
            delta = (original[rows]-baseline[indices])*fractions[:, None]
            proposal[indices] = baseline[indices]+delta
            self.projected(proposal, integer_list(indices))

    def run(self, passes: int | None = None) -> Floats:
        counts = np.array([len(row) for row in self.neighbors], dtype=np.int32)
        owners = np.repeat(np.arange(len(self.movable)), counts)
        linked = np.array([v for row in self.neighbors for v in row], dtype=np.int32)
        positions = self.source.copy()
        moving = integer_list(self.movable)
        if self.tangent:
            if self.surface is None:
                self.surface = physical_relax.surface(self.source,self.table.polygons,self.deadline)
            if self.surface is None:
                return positions
        if passes is None:
            passes = sweep_passes(self.tangent)
        for _ in range(passes):
            check_deadline(self.deadline, 'relaxing the surroundings')
            sums: Floats = np.zeros((len(self.movable), 3), dtype=np.float32)
            np.add.at(sums, owners, positions[linked])
            delta: Floats = (sums/np.maximum(counts[:, None], 1)-positions[self.movable]).astype(
                np.float32)
            delta[counts == 0] = 0
            # A boundary vertex balanced on one side only moves along the boundary.
            for row,(a,b) in self.slides.items():
                along: FloatVector = np.asarray(positions[b]-positions[a],dtype=np.float32)
                step: FloatVector = np.asarray(delta[row],dtype=np.float32)
                length = np.float32(np.sum(along*along,dtype=np.float32))
                delta[row] = along*(np.float32(np.sum(step*along,dtype=np.float32))/length) if length>0 else 0
            proposal = positions.copy()
            proposal[self.movable] += np.float32(.5 if self.tangent else .8)*delta
            self.projected(proposal, moving)
            proposal = self.limit(proposal, positions)
            displacement: Floats = proposal[self.movable]-positions[self.movable]
            movements: FloatVector = np.asarray(np.linalg.norm(displacement, axis=1),
                                                dtype=np.float32)
            positions = proposal
            if float(np.max(movements)) <= self.tolerance:
                break
        if len(self.final_blocks(positions, positions)) > 0:
            positions = self.limit(positions, self.source, final=True)
        return positions
