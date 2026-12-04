"""Blender-independent quad transition templates and pure-loop connectivity scoring.

The face-disjoint continuation rule follows Edgy's CC0 loop_search implementation.
Geometry records are immutable Python values; accepted layouts may also retain their
native computation owner for composition. Candidate evaluation never accesses live meshes.
"""
from dataclasses import InitVar, dataclass
from typing import TYPE_CHECKING, override
from functools import cached_property, lru_cache
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from types import MappingProxyType
from math import acos, isfinite, pi, sqrt
import numpy as np

if TYPE_CHECKING:
    from .analysis_engine import NativeExpansion

type Point = tuple[float, float, float]
type Quad = tuple[int, int, int, int]
type UV = tuple[float, float]


def boundary_topology(boundary: int, faces: Sequence[Sequence[int]]) -> tuple[tuple[int, ...], ...]:
    """Canonical oriented disk connectivity with every boundary vertex fixed.

    Walking from boundary edge 0-1 removes dependence on face order, cyclic face
    starts and interior numbering. Coordinates never enter this comparison.
    """
    directed = {(a, b): i for i, face in enumerate(faces)
                for a, b in zip(face, (*face[1:], face[0]))}
    labels = dict(zip(range(boundary), range(boundary)))
    pending = [(0, 1) if (0, 1) in directed else (1, 0)]
    seen: set[int] = set()
    result: list[tuple[int, ...]] = []
    for a, b in pending:
        index = directed.get((a, b))
        if index is None or index in seen:
            continue
        seen.add(index)
        face = tuple(faces[index])
        start = next(i for i, v in enumerate(face) if v == a and face[(i+1)%len(face)] == b)
        face = face[start:]+face[:start]
        for v in face:
            if v not in labels:
                labels[v] = len(labels)
        result.append(tuple(labels[v] for v in face))
        pending.extend((v, u) for u, v in zip(face, face[1:]+face[:1]))
    if len(seen) != len(faces):
        raise ValueError('Topology comparison requires a connected oriented disk')
    return tuple(result)


@dataclass(frozen=True)
class Transition:
    row: int
    change: int  # -2 reduces; +2 expands the same quad graph in reverse.
    start: int
    span: int  # Wide-side cells participating: 3, 4 and 5 give the familiar families.


@dataclass(frozen=True)
class Template:
    boundary: int
    uv: tuple[UV, ...]
    faces: tuple[Quad, ...]
    width: int
    height: int
    lower: int


@lru_cache(maxsize=512)
def regular_key(width: int, height: int, start: int) -> tuple[int, ...]:
    """An unmodified rectangular grid is identified by its four boundary corners."""
    count = 2*(width+height)
    return tuple(sorted((start+i) % count for i in (0, width, width+height, 2*width+height)))


@lru_cache(maxsize=512)
def template(width: int, height: int, transitions: tuple[Transition, ...] = ()) -> Template:
    """Tile ordinary rows and reduction/expansion bands, preserving every boundary edge."""
    if width < 1 or height < 1:
        raise ValueError('A grid needs positive side counts')
    changes: dict[int,list[Transition]] = {}
    for edit in transitions:
        if not 0 <= edit.row < height or edit.change not in (-2,2):
            raise ValueError('A transition changes an existing row by two')
        changes.setdefault(edit.row,[]).append(edit)
    widths = [width]
    for row in range(height):
        edits = changes.get(row,[])
        if len({e.change for e in edits})>1:
            raise ValueError('Transitions in a row must change width in the same direction')
        widths.append(widths[-1]+sum(e.change for e in edits))
    if min(widths) < 1:
        raise ValueError('A transition cannot consume the entire grid')
    lower = widths[-1]
    boundary = width + lower + 2*height
    uv: list[UV] = ([(i/width, 0.0) for i in range(width)]
                   + [(1.0, j/height) for j in range(height)]
                   + [(1-i/lower, 1.0) for i in range(lower)]
                   + [(0.0, 1-j/height) for j in range(height)])
    rows: list[list[int]] = []
    for j, count in enumerate(widths):
        if j == 0:
            row = list(range(width+1))
        elif j == height:
            row = [width+height+lower-i for i in range(lower+1)]
        else:
            row = [boundary-j]
            for i in range(1, count):
                row.append(len(uv))
                uv.append((i/count, j/height))
            row.append(width+j)
        rows.append(row)
    faces: list[Quad] = []
    for j in range(height):
        top, bottom = rows[j], rows[j+1]
        edits = changes.get(j)
        if edits is None:
            faces.extend((a, b, bottom[i+1], bottom[i])
                         for i, (a, b) in enumerate(zip(top, top[1:])))
            continue
        reverse = edits[0].change>0
        wide, narrow = (bottom, top) if reverse else (top, bottom)
        band: list[Quad] = []
        cursor=0
        for index,edit in enumerate(sorted(edits,key=lambda e:e.start)):
            k,span=edit.start,edit.span
            if span<3 or k<cursor or k+span>=len(wide):
                raise ValueError('Reduction spans overlap or lie outside their wide row')
            shift=2*index
            q=k-shift
            if q+span-2>=len(narrow):
                raise ValueError('Reduction span leaves too few narrow-side cells')
            for i in range(cursor,k):
                band.append((wide[i],wide[i+1],narrow[i-shift+1],narrow[i-shift]))
            middle: list[int] = []
            for i in range(span-1):
                middle.append(len(uv))
                a,b=uv[wide[k+i+1]],uv[narrow[q+i]]
                uv.append(((a[0]+b[0])/2,(a[1]+b[1])/2))
            band.append((wide[k],wide[k+1],middle[0],narrow[q]))
            for i in range(span-2):
                band.append((wide[k+i+1],wide[k+i+2],middle[i+1],middle[i]))
                band.append((middle[i],middle[i+1],narrow[q+i+1],narrow[q+i]))
            band.append((wide[k+span-1],wide[k+span],narrow[q+span-2],middle[-1]))
            cursor=k+span
        shift=2*len(edits)
        for i in range(cursor,len(wide)-1):
            band.append((wide[i],wide[i+1],narrow[i-shift+1],narrow[i-shift]))
        faces.extend((d, c, b, a) if reverse else (a, b, c, d) for a, b, c, d in band)
    return Template(boundary, tuple(uv), tuple(faces), width, height, lower)


def geometry_values(points: Sequence[Sequence[float]], faces: Sequence[Sequence[int]]
                    ) -> tuple[tuple[Point, ...], tuple[tuple[int, ...], ...]]:
    return tuple((p[0], p[1], p[2]) for p in points), tuple(tuple(face) for face in faces)


@dataclass(slots=True)
class PatchGeometry:
    """Private lazy cache; its tuple values stay immutable after acquisition."""
    points: tuple[Point, ...] | None = None
    faces: tuple[tuple[int, ...], ...] | None = None
    owner: 'NativeExpansion | None' = None

    def acquire(self) -> None:
        if self.points is None or self.faces is None:
            if self.owner is None:
                raise ValueError('A retained patch lost its geometry owner')
            self.points, self.faces = geometry_values(*self.owner.geometry())


class PatchPoints:
    def __get__(self, instance: 'Patch | None', _owner: type['Patch']) -> tuple[Point, ...]:
        if instance is None:
            return ()
        instance.geometry_cache.acquire()
        points = instance.geometry_cache.points
        assert points is not None
        return points

    def __set__(self, instance: 'Patch', value: tuple[Point, ...]) -> None:
        instance.geometry_cache.points = value


class PatchFaces:
    def __get__(self, instance: 'Patch | None', _owner: type['Patch']) -> tuple[tuple[int, ...], ...]:
        if instance is None:
            return ()
        instance.geometry_cache.acquire()
        faces = instance.geometry_cache.faces
        assert faces is not None
        return faces

    def __set__(self, instance: 'Patch', value: tuple[tuple[int, ...], ...]) -> None:
        instance.geometry_cache.faces = value


@dataclass(frozen=True)
class Patch:
    boundary: int
    points: PatchPoints = PatchPoints()
    faces: PatchFaces = PatchFaces()
    native: InitVar['NativeExpansion | None'] = None

    @cached_property
    def geometry_cache(self) -> PatchGeometry:
        return PatchGeometry()

    def __post_init__(self, native: 'NativeExpansion | None') -> None:
        # Replacing coordinates/connectivity must drop the old computation owner.
        self.geometry_cache.owner = native

    @cached_property
    def _value_hash(self) -> int:
        return hash((self.boundary, self.points, self.faces))

    @override
    def __hash__(self) -> int:
        return self._value_hash

    @property
    def owner(self) -> 'NativeExpansion | None':
        return self.geometry_cache.owner

    @property
    def triangle_count(self) -> int:
        owner = self.owner
        return (owner.triangle_count if owner is not None else
                sum(len(face) == 3 for face in self.faces))

    @classmethod
    def from_geometry(cls, boundary: int, points: Sequence[Sequence[float]],
                      faces: Sequence[Sequence[int]]) -> 'Patch':
        """Own immutable Python geometry when a caller needs a materialized native result."""
        return cls(boundary, *geometry_values(points, faces))

    @classmethod
    def from_owned(cls, boundary: int, owner: 'NativeExpansion') -> 'Patch':
        result = cls(boundary, (), (), native=owner)
        result.geometry_cache.points = result.geometry_cache.faces = None
        return result


def sector_fans(points: tuple[Point, ...]) -> Iterator[Patch]:
    """Try both boundary pairings around one degree-three, four or five center."""
    count = len(points)
    if count not in (6, 8, 10):
        return
    center: Point = (sum(p[0] for p in points)/count, sum(p[1] for p in points)/count,
                     sum(p[2] for p in points)/count)
    for phase in (0, 1):
        faces = tuple((i, (i+1) % count, (i+2) % count, count)
                      for i in range(phase, count, 2))
        yield Patch(count, points+(center,), faces)


type Coordinates = np.ndarray[tuple[int, int], np.dtype[np.float64]]
type Rows = np.ndarray[tuple[int], np.dtype[np.intp]]


def reflected_partners(points: Coordinates, mask: int, tolerance: float) -> list[int] | None:
    """Each point's unique match within `tolerance` of its reflection, or None.

    Candidates come from a window along the widest axis; the full distance decides.
    """
    count = len(points)
    if count == 0:
        return []
    spans: np.ndarray[tuple[int], np.dtype[np.float64]] = np.asarray(np.ptp(points, axis=0),
                                                                     dtype=np.float64)
    axis = int(np.argmax(spans))
    order: Rows = np.asarray(np.argsort(points[:, axis], kind='stable'), dtype=np.intp)
    along: np.ndarray[tuple[int], np.dtype[np.float64]] = np.asarray(points[order, axis],
                                                                       dtype=np.float64)
    signs = np.array([-1. if mask & (1 << k) else 1. for k in range(3)], dtype=np.float64)
    targets: Coordinates = np.asarray(points * signs, dtype=np.float64)
    reach = tolerance * (1 + 1e-9)
    low: Rows = np.asarray(np.searchsorted(along, targets[:, axis] - reach, side='left'),
                           dtype=np.intp)
    high: Rows = np.asarray(np.searchsorted(along, targets[:, axis] + reach, side='right'),
                            dtype=np.intp)
    counts: Rows = high - low
    owners: Rows = np.repeat(np.arange(count, dtype=np.intp), counts)
    first: Rows = np.repeat(low - np.cumsum(counts) + counts, counts)
    candidates: Rows = order[first + np.arange(len(owners), dtype=np.intp)]
    gaps: Coordinates = np.asarray(targets[owners] - points[candidates], dtype=np.float64)
    close = np.asarray(np.sum(gaps * gaps, axis=1) <= tolerance * tolerance, dtype=np.bool_)
    matches: Rows = np.asarray(np.bincount(owners[close], minlength=count), dtype=np.intp)
    if bool(np.any(np.not_equal(matches, 1))):
        return None
    found: Rows = np.empty(count, dtype=np.intp)
    found[owners[close]] = candidates[close]
    return [found.item(i) for i in range(count)]


def reflection_maps(patch: Patch, masks: tuple[int, ...], tolerance: float,
                    check: Callable[[], None] = lambda: None) -> tuple[tuple[int, ...], ...] | None:
    """Require one tolerance match for every reflected point and matching face sets."""
    check()
    if not masks:
        return ()
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError('Reflection tolerance must be finite and nonnegative')
    points: Coordinates = np.asarray(patch.points, dtype=np.float64).reshape(-1, 3)
    if not bool(np.all(np.isfinite(points))):
        raise ValueError('Reflection coordinates must be finite')
    check()
    faces: set[frozenset[int]] = set()
    for index, face in enumerate(patch.faces):
        if index % 256 == 0:
            check()
        faces.add(frozenset(face))
    maps: list[tuple[int, ...]] = []
    for mask in masks:
        check()
        mapping = reflected_partners(points, mask, tolerance)
        if mapping is None:
            return None
        check()
        for index, face in enumerate(patch.faces):
            if index % 256 == 0:
                check()
            if frozenset(mapping[v] for v in face) not in faces:
                return None
        maps.append(tuple(mapping))
    check()
    return tuple(maps)


def invariant(patch: Patch, masks: tuple[int, ...], tolerance: float) -> bool:
    return reflection_maps(patch, masks, tolerance) is not None


@dataclass(frozen=True)
class Port:
    """An outside edge at a rim vertex: where a flow enters or leaves the patch."""
    vertex: int
    neighbor: int


@dataclass(frozen=True)
class Outside:
    points: Mapping[int, Point]  # Non-rim identifiers are negative.
    faces: tuple[tuple[int, ...], ...]
    ports: tuple[Port, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, 'points', MappingProxyType(dict(self.points)))


@dataclass(frozen=True)
class FlowScore:
    """How the fill treats the flows that enter it; what happens outside is not scored.

    A flow is traced straight through regular vertices from its port. It either leaves
    through another port or stops inside at a pole, a cycle or an irregular rim vertex.
    Loop closure through the surrounding mesh is not scored.
    """
    considered: int  # Ports whose flow enters the patch; outside-only corner hops excluded.
    exits: int  # Considered flows that leave through another port.
    worst_bend: float  # 1-cos(turn) over every step of every considered path.
    mean_bend: float
    mean_winding: float  # Total unsigned turning per considered path, in half turns.
    worst_winding: float
    poles: int  # Patch vertices, rim included, that are not regular.
    path_cost: float  # Mean plus quarter worst bounded per-port continuity/turning loss.

    @property
    def terminated(self) -> float:
        return (self.considered - self.exits)/max(1, self.considered)

    def rank(self, quality: float = 0.0) -> tuple[float, ...]:
        """Flow-led shortlist order: clean flows first, then local smoothness."""
        return (-self.exits, self.worst_bend + .1*quality, self.mean_bend, self.mean_winding,
                self.poles)


def distance(a: Point, b: Point) -> float:
    ax, ay, az = a
    bx, by, bz = b
    return sqrt(sum(((ax-bx)**2, (ay-by)**2, (az-bz)**2)))


def bend(a: Point, b: Point, c: Point) -> float:
    ax, ay, az = a
    bx, by, bz = b
    cx, cy, cz = c
    ux, uy, uz = bx-ax, by-ay, bz-az
    vx, vy, vz = cx-bx, cy-by, cz-bz
    scale = sqrt(sum((ux*ux, uy*uy, uz*uz)) * sum((vx*vx, vy*vy, vz*vz)))
    return 2.0 if scale == 0 else 1 - max(-1.0, min(1.0, sum((ux*vx, uy*vy, uz*vz))/scale))


def path_loss(completed: bool, winding: float, mean_bend: float, worst_bend: float) -> float:
    """Stopping a flow cannot improve its turning loss merely by shortening its trace."""
    if not completed:
        return 1.0
    turning = mean_bend + .25*worst_bend + .5*max(0., winding-.5)
    return turning/(1.+turning)


def evaluate(patch: Patch, outside: Outside) -> FlowScore:
    """Trace every incoming flow straight through regular vertices until it leaves or stops.

    `flow.rs` is a parity port of this walk; keep the two in step, including summation order.
    """
    points = dict(outside.points)
    points.update(enumerate(patch.points))
    neighbors: defaultdict[int, set[int]] = defaultdict(set)
    corners: defaultdict[int, list[tuple[int,int]]] = defaultdict(list)
    nonquads: set[int] = set()
    for face in (*outside.faces, *patch.faces):
        if len(face) != 4:
            nonquads.update(face)
        size = len(face)
        for i, vertex in enumerate(face):
            # The walk stops as soon as it reaches a negative outside row.
            if vertex < 0:
                continue
            a, b = face[i-1], face[(i+1) % size]
            adjacent = neighbors[vertex]
            adjacent.add(a)
            adjacent.add(b)
            corners[vertex].append((a,b))
    regular = {v for v, adjacent in neighbors.items()
               if len(adjacent) == 4 and len(corners[v]) == 4 and v not in nonquads}
    exits = {(port.vertex, port.neighbor): i for i, port in enumerate(outside.ports)}
    considered = left_count = 0
    turns: list[float] = []
    windings: list[float] = []
    losses: list[float] = []
    continuation: dict[tuple[int,int],int | None] = {}
    for index, port in enumerate(outside.ports):
        previous, current = port.neighbor, port.vertex
        path = [previous, current]
        visited: set[tuple[int, int]] = set()
        corner = left = False
        while current in regular:
            state = (previous, current)
            if state in visited:
                break  # A cycle inside the patch: the flow never leaves.
            visited.add(state)
            if state not in continuation:
                choices = neighbors[current].copy()
                choices.discard(previous)
                for a,b in corners[current]:
                    if a == previous:
                        choices.discard(b)
                    if b == previous:
                        choices.discard(a)
                continuation[state] = next(iter(choices)) if len(choices)==1 else None
            following = continuation[state]
            if following is None:
                break  # A pole: no single straight continuation.
            path.append(following)
            endpoint = exits.get((current, following))
            if endpoint is not None:
                # An outside-only hop at a convex rim corner never entered the fill.
                if len(path) <= 3:
                    corner = True
                elif endpoint != index:
                    left = True
                break
            if following < 0:
                left = True
                break
            previous, current = current, following
        if corner:
            continue
        considered += 1
        left_count += left
        bends = [bend(points[a], points[b], points[c]) for a, b, c in zip(path, path[1:], path[2:])]
        turns.extend(bends)
        winding = sum(acos(max(-1.0, min(1.0, 1-b))) for b in bends)/pi
        windings.append(winding)
        losses.append(path_loss(left, winding, sum(bends)/max(1, len(bends)),
                                max(bends, default=0.)))
    return FlowScore(considered, left_count, max(turns, default=0.0),
                     sum(turns)/max(1, len(turns)), sum(windings)/max(1, len(windings)),
                     max(windings, default=0.0),
                     sum(v not in regular for v in range(len(patch.points))),
                     sum(losses)/max(1, len(losses)) + .25*max(losses, default=0.))
