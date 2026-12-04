"""Owned ordered diffusion rows and vectorized assembly, independent of Blender mesh handles."""
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
import numpy as np
from mathutils import Vector
from .geometry_core import remaining_seconds
from .batch_data import Flags, Floats, Integers, MeshData, integer_list
from .batch_repair import Context as RepairContext
from . import geometry
from .analysis_engine import current_engine,using_native

if TYPE_CHECKING:
    from .analysis_engine import Engine, NativeDiffusion, NativeMesh

type Weights = np.ndarray[tuple[int], np.dtype[np.float64]]


def local_indices(rows: Integers, targets: Integers) -> Integers:
    """Map sparse source IDs to local rows without a source-sized lookup array."""
    result = np.full(len(targets),-1,dtype=np.int32)
    if not len(rows):
        return result
    order = np.argsort(rows,kind='stable')
    ordered = rows[order]
    positions = np.searchsorted(ordered,targets,side='right')-1
    found: Flags = np.logical_and(positions>=0,np.equal(ordered[np.maximum(positions,0)],targets))
    result[found] = order[positions[found]]
    return result


@dataclass
class System:
    owners: Integers
    neighbors: Integers
    weights: Weights
    external: np.ndarray[tuple[int], np.dtype[np.bool_]]
    diagonal: list[float]
    adjacent: list[list[tuple[int, float]]]


@dataclass
class Context:
    """Owned positions and disk-ordered rows support changed constraints on an unchanged source."""
    positions: Floats = field(default_factory=lambda: np.empty((0, 3), dtype=np.float32))
    rows: dict[int, list[int]] = field(default_factory=dict)
    key: tuple[tuple[int, ...], float, bool] | None = None
    packed: System | None = None
    source_edges: Integers | None = None
    repair: RepairContext | None = None
    edge_rows: dict[int, list[int]] = field(default_factory=dict)
    native: 'NativeDiffusion | None' = None
    native_engine: 'Engine | None' = None
    native_tolerance: float | None = None
    native_source: 'NativeMesh | None' = None

    def native_for(self, mesh: 'NativeMesh', tolerance: float) -> 'NativeDiffusion':
        engine = current_engine()
        assert engine is not None
        if (self.native_engine is not engine or self.native_tolerance != tolerance
                or self.native_source is not mesh):
            self.native = engine.Diffusion(mesh,tolerance)
            self.native_engine,self.native_tolerance,self.native_source = engine,tolerance,mesh
        assert self.native is not None
        return self.native

    def owned_rows(self, data: MeshData, vertices: list[int], deadline: float | None) -> None:
        """Acquire stable source-edge order from owned incidence, without native disk cycles."""
        data.index()
        missing = [v for v in vertices if v not in self.edge_rows]
        for start in range(0, len(missing), 256):
            geometry.check_deadline(deadline, 'preparing diffusion neighbors')
            self.capture_edges(
                [ (v, integer_list(data.vertex_edges.at(v))) for v in missing[start:start+256]])

    def distribute(self, data: MeshData, vertices: list[int], targets: dict[int, Vector],
                   tolerance: float, deadline: float | None) -> dict[int, Vector]:
        """Solve absolute interior positions near the origin, retaining fixed source rows."""
        stage = 'distributing interior points'
        geometry.check_deadline(deadline, stage)
        if self.repair is None:
            self.repair = RepairContext(data)
        movable = self.repair.movable_rows(vertices,targets,deadline)
        if not movable:
            return dict(targets)
        mesh = data.native_input()
        engine = current_engine() if using_native() else None
        if engine is not None and mesh is not None:
            native = self.native_for(mesh,tolerance)
            with geometry.native_call(stage, failure=True):
                solved = native.distribute(
                    movable, [(v,(p.x,p.y,p.z)) for v,p in targets.items()],
                    remaining_seconds(deadline))
            return targets | {v:Vector(p) for v,p in zip(movable,solved,strict=True)}
        self.owned_rows(data, movable, deadline)
        return targets | self.solve_positions(movable, targets, tolerance, deadline)

    def solve_positions(self, movable: list[int], targets: dict[int, Vector],
                        tolerance: float, deadline: float | None) -> dict[int, Vector]:
        """Uniformly interpolate captured rows around the ordered fixed-target mean.

        Callers own neighbor order and movable selection. Unspecified external rows
        retain source positions; this differs from weighted displacement diffusion.
        """
        if not movable:
            return {}
        origin = sum(targets.values(), Vector())/len(targets)
        fixed = {v: position-origin for v, position in targets.items()}
        adjacent, diagonal, rhs = self.assemble(movable, fixed, origin, tolerance, True)
        rows = geometry.solve_diffusion(adjacent, diagonal, rhs, tolerance, deadline,
                                        'distributing interior points')
        return {v: origin+Vector(row) for v, row in zip(movable, rows, strict=True)}

    def capture_edges(self, rows: list[tuple[int, list[int]]]) -> None:
        """Supplement an owned source with disk order; never replace its positions/topology."""
        assert self.source_edges is not None
        if not rows:
            return
        vertices = np.array([v for v, _ in rows], dtype=np.int32)
        if any(v in self.edge_rows for v, _ in rows) or len(np.unique(vertices)) != len(vertices):
            raise ValueError('Diffusion source rows must be captured only once')
        counts = np.array([len(edges) for _, edges in rows], dtype=np.int32)
        owners = np.repeat(vertices, counts)
        edge_ids = np.array([edge for _, edges in rows for edge in edges], dtype=np.int32)
        if (np.any(vertices < 0) or np.any(vertices >= len(self.positions))
                or np.any(edge_ids < 0) or np.any(edge_ids >= len(self.source_edges))):
            raise ValueError('Diffusion rows do not belong to the captured input')
        endpoints = self.source_edges[edge_ids]
        first: Integers = endpoints[:, 0]
        second: Integers = endpoints[:, 1]
        left: Flags = np.equal(first, owners)
        right: Flags = np.equal(second, owners)
        if not np.all(np.logical_or(left, right)):
            raise ValueError('Diffusion edge order does not match the captured topology')
        self.edge_rows.update((vertex, edges.copy()) for vertex, edges in rows)
        self.key = None
        self.packed = None

    def extend(self, positions: list[tuple[float, float, float]],
               rows: list[tuple[int, list[int]]]) -> None:
        if self.source_edges is not None:
            raise ValueError('An indexed diffusion source cannot acquire new vertex positions')
        if positions:
            self.positions = np.concatenate((self.positions, np.array(positions, dtype=np.float32)))
        for vertex, neighbors in rows:
            self.rows[vertex] = neighbors.copy()
        self.key = None
        self.packed = None

    def neighbors(self, vertices: list[int]) -> dict[int, list[int]]:
        """Decode previously captured disk order without consulting mesh elements."""
        if self.source_edges is None:
            return {v: self.rows[v].copy() for v in vertices}
        counts = np.array([len(self.edge_rows[v]) for v in vertices], dtype=np.int32)
        edges = np.array([e for v in vertices for e in self.edge_rows[v]], dtype=np.int32)
        owners = np.repeat(np.array(vertices, dtype=np.int32), counts)
        endpoints = self.source_edges[edges]
        first: Integers = endpoints[:, 0]
        second: Integers = endpoints[:, 1]
        others: Integers = np.where(np.equal(first, owners), second, first)
        rows = integer_list(others)
        ends = integer_list(np.cumsum(counts, dtype=np.int32))
        return {v: rows[end-count:end] for v, count,
                end in zip(vertices, integer_list(counts), ends, strict=True)}

    def system(self, movable: list[int], tolerance: float, redistribute: bool) -> System:
        key = tuple(movable), tolerance, redistribute
        if self.key == key and self.packed is not None:
            return self.packed
        rows = self.rows if self.source_edges is None else self.edge_rows
        counts = np.array([len(rows[v]) for v in movable], dtype=np.int32)
        owners = np.repeat(np.arange(len(movable), dtype=np.int32), counts)
        neighbors = np.array([n for v in movable for n in rows[v]], dtype=np.int32)
        if self.source_edges is not None:
            endpoints = self.source_edges[neighbors]
            first: Integers = endpoints[:, 0]
            second: Integers = endpoints[:, 1]
            source_rows = np.array(movable, dtype=np.int32)[owners]
            left: Flags = np.equal(first, source_rows)
            neighbors = np.where(left, second, first)
        weights = np.ones(len(neighbors))
        if not redistribute:
            delta: Floats = self.positions[movable][owners] - self.positions[neighbors]
            squared = delta[:, 0]*delta[:, 0] + delta[:, 1]*delta[:, 1]
            squared += delta[:, 2]*delta[:, 2]
            lengths = np.sqrt(squared).astype(np.float64)
            weights = 1. / np.maximum(lengths, tolerance)
        columns = local_indices(np.array(movable,dtype=np.int32),neighbors)
        diagonal = np.zeros(len(movable))
        # add.at preserves source disk order, including float32 RHS accumulation below.
        np.add.at(diagonal, owners, weights)
        adjacent: list[list[tuple[int, float]]] = [[] for _ in movable]
        internal = columns >= 0
        internal_weights: Weights = weights[internal]
        for owner, column, weight in zip(integer_list(owners[internal]),
                                         integer_list(columns[internal]),
                                         internal_weights.tolist(), strict=True):
            adjacent[owner].append((column, weight))
        self.packed = System(owners, neighbors, weights, ~internal, diagonal.tolist(), adjacent)
        self.key = key
        return self.packed

    def assemble(
            self, movable: list[int], fixed: dict[int, Vector], origin: Vector, tolerance: float,
            redistribute: bool) -> tuple[list[list[tuple[int, float]]], list[float], list[Vector]]:
        system = self.system(movable, tolerance, redistribute)
        neighbors = system.neighbors[system.external]
        values = (self.positions[neighbors]-np.array(tuple(origin),dtype=np.float32) if redistribute
                  else np.zeros((len(neighbors),3),dtype=np.float32))
        indices = np.array(list(fixed),dtype=np.int32)
        if len(indices):
            # Preserve source-index bounds and NumPy's existing negative-index convention.
            if np.any(indices>=len(self.positions)) or np.any(indices < -len(self.positions)):
                raise IndexError('Fixed diffusion vertex lies outside the source')
            locations = local_indices(indices % len(self.positions),neighbors)
            matched = locations>=0
            anchors = np.array([tuple(value) for value in fixed.values()],dtype=np.float32)
            values[matched] = anchors[locations[matched]]
        values *= system.weights[system.external].astype(np.float32)[:,None]
        rhs = np.zeros((len(movable), 3), dtype=np.float32)
        np.add.at(rhs, system.owners[system.external], values)
        return system.adjacent, system.diagonal, [Vector(row) for row in rhs.tolist()]
