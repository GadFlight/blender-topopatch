# SPDX-License-Identifier: CC0-1.0
"""Blender-independent quad transition templates and pure-loop connectivity scoring.

The face-disjoint continuation rule follows Edgy's CC0 loop_search implementation.
Geometry records are immutable Python values; accepted layouts may also retain their
native computation owner for composition. Candidate evaluation never accesses live meshes.
"""
from . import candidate_audit
from dataclasses import InitVar, dataclass, field
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary
from functools import lru_cache
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from types import MappingProxyType
from math import acos, isfinite, pi, sqrt
import numpy as np
from . import fill_score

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


type Geometry = tuple[tuple[Point,...],tuple[tuple[int,...],...]]


@dataclass(frozen=True,slots=True,weakref_slot=True,eq=False)
class Retained:
    """Share the frozen Rust expansion. Python tuples live only as long as the handle."""
    owner: 'NativeExpansion'

    def values(self) -> Geometry:
        values=_materialized.get(self)
        if values is None:
            values=geometry_values(*self.owner.geometry())
            _materialized[self]=values
        return values


_materialized: WeakKeyDictionary[Retained,Geometry] = WeakKeyDictionary()


class PatchPoints:
    def __get__(self, instance: 'Patch | None', _owner: type['Patch']) -> tuple[Point, ...]:
        if instance is None:
            return ()
        if instance.retained is not None:
            return instance.retained.values()[0]
        return instance.stored_points

    def __set__(self, instance: 'Patch', value: tuple[Point, ...]) -> None:
        object.__setattr__(instance,'stored_points',value)


class PatchFaces:
    def __get__(self, instance: 'Patch | None', _owner: type['Patch']) -> tuple[tuple[int, ...], ...]:
        if instance is None:
            return ()
        if instance.retained is not None:
            return instance.retained.values()[1]
        return instance.stored_faces

    def __set__(self, instance: 'Patch', value: tuple[tuple[int, ...], ...]) -> None:
        object.__setattr__(instance,'stored_faces',value)


@dataclass(frozen=True)
class Patch:
    boundary: int
    points: PatchPoints = PatchPoints()
    faces: PatchFaces = PatchFaces()
    native: InitVar['NativeExpansion | None'] = None
    retained: Retained | None = field(default=None,init=False,compare=False,repr=False)
    stored_points: tuple[Point,...] = field(init=False,compare=False,repr=False)
    stored_faces: tuple[tuple[int,...],...] = field(init=False,compare=False,repr=False)
    evidence: candidate_audit.Candidate | None = field(default=None,compare=False,repr=False)

    def assessed(self, item: candidate_audit.Candidate) -> 'Patch':
        return Patch(self.boundary,self.points,self.faces,self.owner,item)

    def __post_init__(self, native: 'NativeExpansion | None') -> None:
        if native is not None:
            handle=Retained(native)
            if self.stored_points or self.stored_faces:
                _materialized[handle]=(self.stored_points,self.stored_faces)
            object.__setattr__(self,'retained',handle)

    @property
    def owner(self) -> 'NativeExpansion | None':
        return self.retained.owner if self.retained is not None else None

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
        return cls(boundary, (), (), native=owner)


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


@dataclass(frozen=True, slots=True)
class _ReflectionLeaf:
    rows: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _ReflectionSplit:
    axis: int
    coordinate: float
    left: '_ReflectionLeaf | _ReflectionSplit'
    right: '_ReflectionLeaf | _ReflectionSplit'


def _reflection_tree(points: Coordinates, rows: Rows, check: Callable[[], None]
                     ) -> _ReflectionLeaf | _ReflectionSplit:
    check()
    if len(rows) <= 16:
        return _ReflectionLeaf(tuple(rows.item(i) for i in range(len(rows))))
    values = points[rows]
    spans = np.asarray(np.ptp(values, axis=0), dtype=np.float64)
    axis = int(np.argmax(spans))
    middle = len(rows) // 2
    order: Rows = np.asarray(np.argpartition(values[:, axis], middle), dtype=np.intp)
    ordered: Rows = rows[order]
    return _ReflectionSplit(axis, points.item(ordered.item(middle), axis),
                            _reflection_tree(points, ordered[:middle], check),
                            _reflection_tree(points, ordered[middle:], check))


class _ReflectionIndex:
    """Resolve exact partners first and index the 3D points only when needed."""

    points: tuple[Point, ...]
    exact: dict[Point, int]
    tree: _ReflectionLeaf | _ReflectionSplit | None
    check: Callable[[], None]

    def __init__(self, points: tuple[Point, ...], check: Callable[[], None]) -> None:
        self.points = points
        self.exact = {}
        self.tree = None
        self.check = check
        for row, point in enumerate(points):
            if row % 256 == 0:
                check()
            self.exact[point] = -1 if point in self.exact else row

    def within(self, target: Point, radius_squared: float) -> int | None:
        """Return the sole match, stopping as soon as two matches are found."""
        if self.tree is None:
            points: Coordinates = np.asarray(self.points, dtype=np.float64).reshape(-1, 3)
            rows: Rows = np.arange(len(points), dtype=np.intp)
            self.tree = _reflection_tree(points, rows, self.check)
        pending = [self.tree]
        match = None
        visited = 0
        while pending:
            if visited % 256 == 0:
                self.check()
            visited += 1
            node = pending.pop()
            if isinstance(node, _ReflectionSplit):
                delta = target[node.axis] - node.coordinate
                near, far = ((node.left, node.right) if delta < 0
                             else (node.right, node.left))
                if delta * delta <= radius_squared:
                    pending.append(far)
                pending.append(near)
                continue
            x, y, z = target
            for row in node.rows:
                a, b, c = self.points[row]
                dx, dy, dz = x-a, y-b, z-c
                if dx*dx + dy*dy + dz*dz <= radius_squared:
                    if match is not None:
                        return None
                    match = row
        return match

    def partners(self, mask: int, tolerance: float) -> list[int] | None:
        signs = tuple(-1 if mask & (1 << axis) else 1 for axis in range(3))
        sx, sy, sz = signs
        radius_squared = tolerance * tolerance
        found: list[int] = []
        for row, (x, y, z) in enumerate(self.points):
            if row % 256 == 0:
                self.check()
            target = (sx*x, sy*y, sz*z)
            match = self.exact.get(target)
            if match is None and tolerance > 0.:
                match = self.within(target, radius_squared)
            if match is None or match < 0:
                return None
            found.append(match)
        self.check()
        if any(found[partner] != row for row, partner in enumerate(found)):
            return None
        return found


def same_reflection_maps(points: Coordinates, masks: tuple[int,...], maps: tuple[tuple[int,...],...],
                         tolerance: float, check: Callable[[], None]) -> bool:
    """Verify reciprocal partners at moved coordinates, sharing one index across masks."""
    pairs = tuple(zip(masks, maps, strict=True))
    if not pairs:
        return True
    check()
    rows: list[Point] = []
    for i in range(len(points)):
        if i % 256 == 0:
            check()
        rows.append((points.item(i, 0), points.item(i, 1), points.item(i, 2)))
    search = _ReflectionIndex(tuple(rows), check)
    return all(search.partners(mask, tolerance) == list(mapping) for mask, mapping in pairs)


def reflection_maps(patch: Patch, masks: tuple[int, ...], tolerance: float,
                    check: Callable[[], None] = lambda: None) -> tuple[tuple[int, ...], ...] | None:
    """Require one tolerance match for every reflected point and matching face sets."""
    check()
    if not masks:
        return ()
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError('Reflection tolerance must be finite and nonnegative')
    if not all(isfinite(value) for point in patch.points for value in point):
        raise ValueError('Reflection coordinates must be finite')
    check()
    faces: set[frozenset[int]] = set()
    for index, face in enumerate(patch.faces):
        if index % 256 == 0:
            check()
        faces.add(frozenset(face))
    search = _ReflectionIndex(patch.points, check)
    maps: list[tuple[int, ...]] = []
    for mask in masks:
        check()
        mapping = search.partners(mask, tolerance)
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


@dataclass(frozen=True,slots=True)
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

    cells: float | None = None
    triangles: int = 0

    def cost(self, goal: fill_score.Goal | None = None) -> float:
        if goal is None:
            goal = fill_score.Goal()
        return (fill_score.cost(self.path_cost,self.considered,self.exits,self.poles,self.cells or 0.)
                +goal.penalty(self.triangles))

    def terms(self,expected: int=0) -> candidate_audit.Terms:
        return (('path',self.path_cost),('exits',self.exits),('considered',self.considered),
                ('poles',self.poles),('cells',self.cells or 0.),('triangles',self.triangles),('expected',expected))

    def assess(self, layout: Patch, stage: str, tolerance: float, target: float | None,
               gap: float, prefix: tuple[float,...] = (), extra: float = 0.,
               terms: candidate_audit.Terms = (), labels: tuple[int,...] = (),
               parents: tuple[candidate_audit.Candidate | None,...] = (),expected: int=0) -> Patch:
        parameters = candidate_audit.Parameters(tolerance,fill_score.surface_fit_weight.get(),target)
        base=self.cost(fill_score.Goal(expected_triangles=expected))
        surface=parameters.weight*gap
        total=base+surface+extra
        values=self.terms(expected)+(
                ('base',base),('surface',surface),('gap',gap),('extra',extra),('total',total))
        return layout.assessed(candidate_audit.assess(stage,layout.boundary,layout.points,layout.faces,parameters,values+terms,(*prefix,total),
                                                      (layout.evidence,*parents),labels))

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


def interior_turn(patch: Patch) -> float:
    """Upper-tail turning angle along opposite edges at regular interior vertices."""
    fans: dict[int,list[tuple[int,int]]]={}
    for face in patch.faces:
        for i,v in enumerate(face):
            if v>=patch.boundary:
                fans.setdefault(v,[]).append((face[i-1],face[(i+1)%len(face)]))
    points=patch.points
    turns: list[float]=[]
    for v,fan in fans.items():
        if len(fan)!=4:
            continue
        neighbors={w for corners in fan for w in corners}
        if len(neighbors)!=4:
            continue
        for a in fan[0]:
            opposite=next((b for b in neighbors if b!=a and (a,b) not in fan and (b,a) not in fan),None)
            if opposite is not None:
                turns.append(acos(1.-bend(points[a],points[v],points[opposite])))
    turns.sort()
    return turns[9*(len(turns)-1)//10] if turns else pi/2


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
                     sum(losses)/max(1, len(losses)) + .25*max(losses, default=0.),
                     fill_score.cells(patch.points,patch.faces),sum(len(f)==3 for f in patch.faces))
