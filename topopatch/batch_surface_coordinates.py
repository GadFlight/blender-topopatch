"""Surface coordinates shared by ordinary disk layout, coarseness and relaxation planning."""
from dataclasses import dataclass
from collections.abc import Callable, Sequence
from math import cos, isqrt, sin, tau, pi, atan2
import numpy as np
from numpy.typing import NDArray
from mathutils import Vector
from .patch_intersections import triangles_clear
from .geometry_core import remaining_seconds
from .adaptive_topology import Patch, Point
from .batch_data import MeshData, integer_list, placed
from .batch_trials import Layout
from .analysis_engine import NativeExpansion, NativeSurfaceCoordinates, current_engine
from . import geometry
from . import batch_geometry
from . import batch_patch
from .symmetry import MIRROR_DISTANCE


class OutsideDomain(Exception):
    """A candidate left the source parameterization; the source itself is still usable."""


class TriangleLocator:
    """The first chart triangle containing a UV point, found through a uniform grid.

    Equivalent to testing every triangle in row order with the same barycentric slack:
    each query tests its cell's triangles and the broad triangles stored once outside
    the grid, in ascending row order, with slack-expanded bounds.
    """
    SLACK: float = 1e-6
    a: NDArray[np.float64]
    ab: NDArray[np.float64]
    ac: NDArray[np.float64]
    determinant: NDArray[np.float64]
    origin: tuple[float, float]
    top: tuple[float, float]
    count: int
    size: tuple[float, float]
    cells: dict[int, list[int]]
    broad: list[int]
    broad_coefficients: list[list[float]]
    prepared: dict[int, list[list[float]]]

    def __init__(self, xy: NDArray[np.float64], deadline: float | None = None) -> None:
        """`xy` holds one row of three UV corners per triangle."""
        self.a = xy[:, 0]
        self.ab = xy[:, 1]-xy[:, 0]
        self.ac = xy[:, 2]-xy[:, 0]
        self.determinant = (
            self.ab[:, 0]*self.ac[:, 1]-self.ab[:, 1]*self.ac[:, 0])
        low: NDArray[np.float64] = np.asarray(xy.min(axis=1), dtype=np.float64)
        high: NDArray[np.float64] = np.asarray(xy.max(axis=1), dtype=np.float64)
        # The slack admits points a few millionths of a triangle's extent outside it.
        margin: NDArray[np.float64] = np.asarray(
            (high-low).max(axis=1, keepdims=True)*1e-4+1e-12, dtype=np.float64)
        low, high = low-margin, high+margin
        bounds: np.ndarray[tuple[int, int], np.dtype[np.float64]] = np.concatenate(
            (low, high), axis=1).reshape(-1, 4)
        limits: list[list[float]] = bounds.tolist()
        lows = [row[:2] for row in limits]
        highs = [row[2:] for row in limits]
        self.origin = (min(p[0] for p in lows), min(p[1] for p in lows))
        self.top = (max(p[0] for p in highs), max(p[1] for p in highs))
        self.count = max(1, isqrt(len(xy)))
        self.size = (
            max((self.top[0]-self.origin[0])/self.count, 1e-300),
            max((self.top[1]-self.origin[1])/self.count, 1e-300))
        cells: dict[int, list[int]] = {}
        self.broad = []
        for row, (least, most) in enumerate(zip(lows, highs)):
            geometry.check_deadline(deadline, 'indexing the source chart')
            first, last = self.cell(least[0], least[1]), self.cell(most[0], most[1])
            # Long thin triangles can span the entire grid. Store them once rather
            # than letting a valid fan triangulation require quadratic index memory.
            if (last[0]-first[0]+1)*(last[1]-first[1]+1) > 16:
                self.broad.append(row)
                continue
            for i in range(first[0], last[0]+1):
                for j in range(first[1], last[1]+1):
                    cells.setdefault(i*self.count+j, []).append(row)
        self.cells = cells
        self.broad_coefficients = self.coefficients(self.broad) if len(self.broad) <= 4 else []
        self.prepared = {}

    def coefficients(self, rows: Sequence[int]) -> list[list[float]]:
        indices = np.array(rows, dtype=np.intp)
        values: np.ndarray[tuple[int, int], np.dtype[np.float64]] = np.column_stack(
            (self.a[indices], self.ab[indices], self.ac[indices], self.determinant[indices]))
        return values.tolist()

    def first_containing(self, x: float, y: float, rows: Sequence[int],
                         coefficients: list[list[float]], before: int
                         ) -> tuple[int, float, float] | None:
        for row, (ax,ay,bx,by,cx,cy,det) in zip(rows,coefficients,strict=True):
            if row >= before:
                break
            if det == 0.:
                continue
            qx,qy = x-ax,y-ay
            u = (qx*cy-qy*cx)/det
            v = (bx*qy-by*qx)/det
            if u >= -self.SLACK and v >= -self.SLACK and u+v <= 1+self.SLACK:
                return row,u,v
        return None

    def cell(self, x: float, y: float) -> tuple[int, int]:
        """Monotonic in both coordinates, so a bounded point shares a cell with its bounds."""
        return (min(self.count-1, max(0, int((x-self.origin[0])/self.size[0]))),
                min(self.count-1, max(0, int((y-self.origin[1])/self.size[1]))))

    def find(self, x: float, y: float) -> tuple[int, float, float] | None:
        """Triangle row and its two barycentric weights, or None outside every triangle."""
        if not (self.origin[0] <= x <= self.top[0] and self.origin[1] <= y <= self.top[1]):
            return None
        i, j = self.cell(x, y)
        key = i*self.count+j
        local = self.cells.get(key, ())
        if len(self.broad) <= 4:
            # Reused cells are small on ordinary charts. Keep broad triangles
            # in a separate table and compare the first hits by source row.
            coefficients = self.prepared.get(key)
            if coefficients is None:
                coefficients = self.coefficients(local)
                self.prepared[key] = coefficients
            total = len(self.determinant)
            found = self.first_containing(x,y,local,coefficients,total)
            if self.broad:
                return self.first_containing(x,y,self.broad,self.broad_coefficients,
                                             total if found is None else found[0]) or found
            return found
        rows = np.array(sorted((*self.broad,*local)),dtype=np.intp)
        a,ab,ac,determinant = self.a[rows],self.ab[rows],self.ac[rows],self.determinant[rows]
        q = np.array((x, y))-a
        u = (q[:, 0]*ac[:, 1]-q[:, 1]*ac[:, 0])/determinant
        v = (ab[:, 0]*q[:, 1]-ab[:, 1]*q[:, 0])/determinant
        found = np.flatnonzero((u >= -self.SLACK) & (v >= -self.SLACK) & (u+v <= 1+self.SLACK))
        if len(found) == 0:
            return None
        chosen = found.item(0)
        return rows.item(chosen), u.item(chosen), v.item(chosen)


@dataclass
class Coordinates:
    _positions: dict[int, Point] | None
    masks: tuple[int, ...]
    project: Callable[[Patch, float | None], Patch | None]
    valid: Callable[[Patch, float | None], bool]
    smooth: Callable[[tuple[tuple[int, ...], ...], tuple[int, ...], float | None], Patch | None]
    project_owned: Callable[[NativeExpansion, float | None], NativeExpansion | None] | None = None
    preview: Callable[[Patch, float | None], Patch | None] | None = None
    chart: NativeSurfaceCoordinates | None = None
    metric: Callable[[tuple[Point, ...], float | None],
                     list[tuple[Point, Point] | None]] | None = None
    rate: Callable[[Patch,float | None],float | None] | None = None
    pullback: Callable[[tuple[Point, ...],tuple[Point, ...],float | None],
                       tuple[Point, ...]] | None = None

    @property
    def positions(self) -> dict[int,Point]:
        if self._positions is None:
            assert self.chart is not None
            rows,points,_ = self.chart.coordinates()
            self._positions = dict(zip(rows,((p[0],p[1],p[2]) for p in points),strict=True))
        return self._positions

    @property
    def keys(self) -> frozenset[int]:
        return frozenset(self.chart.keys() if self.chart is not None else self.positions)

    def rim(self, ring: tuple[int,...]) -> tuple[Point,...]:
        return (tuple(self.chart.rim()) if self.chart is not None else
                tuple(self.positions[v] for v in ring))


def prepare(data: MeshData, ring: tuple[int, ...], faces: set[int], normal: Vector,
            deadline: float | None, masks: tuple[int, ...] = (), *,
            positions: dict[int, Vector] | None = None, strength: float = 1.,
            retained: NativeSurfaceCoordinates | None = None,
            concave_chart: bool = True, seam_axes: tuple[int, ...] = ()) -> Coordinates | None:
    """Source coordinates, or `None` when the working plane needs no chart.

    A concave border whose faces all point forward gets the convex chart only with
    `concave_chart`; planning tries the plane first (`batch_region_plan.plan`).
    A Rust chart refuses mappings with a face across a `seam_axes` mirror plane, so its
    consumers need no separate check. The Python fallback ignores `seam_axes`: callers
    check `chart.seam_axes()` and apply the rule themselves when no chart carries it.
    """
    geometry.check_deadline(deadline, 'parameterizing the source surface')
    native = data.native_input()
    if native is not None:
        engine = current_engine()
        assert engine is not None
        with geometry.native_call('parameterizing the source surface', retry=True):
            chart = retained if retained is not None else native.surface_coordinates(
                ring, sorted(faces), (normal.x, normal.y, normal.z), masks,
                {v: (p.x, p.y, p.z) for v, p in (positions or {}).items()}, remaining_seconds(deadline),
                concave_chart)
        if chart is None:
            return None
        if seam_axes:
            chart = chart.with_seam(seam_axes, MIRROR_DISTANCE)
        working_masks = chart.masks()
        def project(patch: Patch, stop: float | None) -> Patch | None:
            with geometry.native_call('mapping the new fill onto the surface', retry=True):
                built = chart.project(patch.points, patch.faces, strength, remaining_seconds(stop))
            if built is None:
                return None
            points, faces = built
            return Patch.from_geometry(patch.boundary, points, faces)
        def valid(patch: Patch, stop: float | None) -> bool:
            with geometry.native_call('checking the mapped surface', retry=True):
                return chart.valid(patch.points, patch.faces, strength, remaining_seconds(stop))
        def preview(patch: Patch, stop: float | None) -> Patch | None:
            with geometry.native_call('mapping layout previews onto the surface'):
                built = chart.preview(patch.points,patch.faces,strength,remaining_seconds(stop))
            if built is None: return None
            points,faces = built
            return Patch.from_geometry(patch.boundary, points, faces)
        def project_owned(candidate: NativeExpansion, stop: float | None) -> NativeExpansion | None:
            with geometry.native_call('checking the mapped surface', retry=True):
                return chart.project_expansion(candidate, strength, remaining_seconds(stop))
        def smooth(faces: tuple[tuple[int, ...], ...], fixed: tuple[int, ...],
                   stop: float | None) -> Patch | None:
            with geometry.native_call('smoothing the source surface', retry=True):
                result = chart.smooth(faces, fixed, strength, remaining_seconds(stop))
            if result is None:
                return None
            points, polygons = result
            return Patch.from_geometry(len(ring), points, polygons)
        def metric(query: tuple[Point, ...],
                   stop: float | None) -> list[tuple[Point, Point] | None]:
            with geometry.native_call('ranking layouts on the source surface', retry=True):
                return chart.metric_samples(query,strength,remaining_seconds(stop))
        def rate(patch: Patch,stop: float | None) -> float | None:
            with geometry.native_call('ranking the mapped grid', retry=True):
                return chart.layout_quality(patch.points,patch.faces,strength,remaining_seconds(stop))
        def pullback(query: tuple[Point, ...], shifts: tuple[Point, ...],
                     stop: float | None) -> tuple[Point, ...]:
            with geometry.native_call('transforming surface displacements'):
                return tuple(chart.pullback_steps(query,shifts,strength,remaining_seconds(stop)))
        return Coordinates(None, tuple(working_masks), project, valid, smooth, project_owned,
                           preview, chart, metric, rate, pullback)
    return fallback(data, ring, faces, normal, deadline, masks, positions or {}, strength,
                    concave_chart)


def harmonic(points: list[Point], boundary: int, polygons: tuple[tuple[int, ...], ...],
             deadline: float | None, physical: list[Vector] | None = None) -> list[Point]:
    neighbors = [set[int]() for _ in points]
    for face in polygons:
        for a, b in zip(face, face[1:]+face[:1]):
            neighbors[a].add(b)
            neighbors[b].add(a)
    def weight(i: int, v: int) -> float:
        if physical is None:
            return 1.
        length_squared = sum((physical[i][k]-physical[v][k])**2 for k in range(3))
        if length_squared == 0:
            raise geometry.CircleRetry('Two connected source vertices have identical positions.')
        return 1./length_squared
    movable = [[(v,weight(i,v)) for v in sorted(neighbors[i])] for i in range(boundary,len(points))]
    diagonal = [sum(w for _,w in row) for row in movable]
    adjacent = [[(v-boundary,w) for v,w in row if v >= boundary] for row in movable]
    rhs = [Vector(tuple(sum(points[v][axis]*w for v,w in row if v < boundary)
                        for axis in range(3))) for row in movable]
    result = geometry.solve_diffusion(adjacent, diagonal, rhs, 1e-8, deadline,
                                      'parameterizing the source surface') if movable else []
    return points[:boundary]+[(p[0], p[1], p[2]) for p in result]


def conform(source: list[Vector], uv: list[Point], proposed: list[Point],
            faces: tuple[tuple[int, ...], ...], points: tuple[Point, ...],
            masks: tuple[int, ...], deadline: float | None) -> tuple[Point, ...] | None:
    if not masks:
        return points
    xy = np.array(proposed, dtype=np.float64)
    original = np.array(points, dtype=np.float64)
    result = original.copy()
    x = np.fromiter((p[0] for p in proposed), dtype=np.float64)
    y = np.fromiter((p[1] for p in proposed), dtype=np.float64)
    keys = {frozenset(face) for face in faces}
    for mask in masks:
        target = Vector(
            tuple( source[0][axis]*(-1 if mask & (1 << axis) else 1) for axis in range(3)))
        row = next((i for i, p in enumerate(source) if (p-target).length < 1e-5), None)
        if row is None:
            return None
        a, b = uv[0], uv[row]
        c, s = ((a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0]) if mask.bit_count() % 2 else
                (a[0]*b[0]+a[1]*b[1], a[0]*b[1]-a[1]*b[0]))
        reflected = xy.copy()
        reflected[:, 0] = c*xy[:, 0]+(s if mask.bit_count() % 2 else -s)*xy[:, 1]
        reflected[:, 1] = s*xy[:, 0]+(-c if mask.bit_count() % 2 else c)*xy[:, 1]
        mapping: list[int] = []
        for vertex in range(len(reflected)):
            if vertex % 64 == 0:
                geometry.check_deadline(deadline, 'matching reflected surface coordinates')
            squared = (x-reflected.item(vertex, 0))**2+(y-reflected.item(vertex, 1))**2
            found = np.flatnonzero(squared <= 4e-10)
            if len(found) != 1:
                return None
            mapping.append(found.item(0))
        if any(frozenset(mapping[v] for v in face) not in keys for face in faces):
            return None
        for axis in range(3):
            result[:, axis] += original[mapping, axis]*(-1 if mask & (1 << axis) else 1)
    result /= len(masks)+1
    return tuple((result.item(row, 0), result.item(row, 1), result.item(row, 2))
                 for row in range(len(result)))


def concave_border(points: list[Vector], normal: Vector) -> bool:
    """Whether a border turns inward in the working plane used for source charts."""
    return any((b-a).cross(c-b).dot(normal) < -1e-6*(b-a).length*(c-b).length
               for a, b, c in zip(points[-1:]+points[:-1], points, points[1:]+points[:1]))


def fallback(data: MeshData, ring: tuple[int, ...], faces: set[int], normal: Vector,
             deadline: float | None, masks: tuple[int, ...], positions: dict[int, Vector],
             strength: float, concave_chart: bool = True) -> Coordinates | None:
    rows = list(ring)+sorted({v for f in faces for v in integer_list(data.corners(f))}-set(ring))
    index = {v: i for i, v in enumerate(rows)}
    polygons = [data.corners(f) for f in sorted(faces)]
    offsets = np.zeros(len(polygons)+1, dtype=np.int32)
    offsets[1:] = np.cumsum([len(face) for face in polygons], dtype=np.int32)
    source = [placed(data, v, positions) for v in rows]
    coordinates = np.array([tuple(p) for p in source], dtype=np.float32)
    corners = np.array([index[v] for face in polygons for v in integer_list(face)], dtype=np.int32)
    triangles, owners = batch_geometry.triangles(coordinates, offsets, corners)
    physical = coordinates.astype(np.float64)[triangles]
    nonzero = np.asarray(np.any(np.not_equal(np.cross(physical[:,1]-physical[:,0],
                                           physical[:,2]-physical[:,0]),0.),axis=1),dtype=np.bool_)
    if len(np.unique(owners[nonzero]))!=len(polygons):
        raise geometry.CircleRetry('A face in this patch has zero surface area.')
    triples = tuple(tuple(triangles.item(i, j) for j in range(3)) for i in range(len(triangles)))
    normals = [(source[b]-source[a]).cross(source[c]-source[a]) for a, b, c in triples]
    count = len(ring)
    concave = concave_chart and concave_border(source[:count], normal)
    if all(n.dot(normal) > 0 for n in normals) and not concave:
        return None
    lengths = [(source[(i+1) % count]-source[i]).length for i in range(count)]
    perimeter = sum(lengths)
    if perimeter <= 0:
        raise geometry.CircleRetry('The surface boundary has zero length.')
    # An edge whose chart angle is below float32 resolution would collapse two rim stations.
    uniform_rim = min(lengths)/perimeter*tau < float(np.finfo(np.float32).eps)
    angle = 0.
    uv: list[Point] = []
    for distance in lengths:
        uv.append((cos(angle), sin(angle), 0.))
        angle += (1/count if uniform_rim else distance/perimeter)*tau
    if not uniform_rim:
        fixed = triangles[np.all(triangles<count,axis=1)]
        if len(fixed):
            # Interior solves cannot open a triangle whose three stations are fixed.
            points = np.asarray(uv,dtype=np.float32).astype(np.float64)[fixed]
            areas = np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])[:,2]
            if np.any(np.abs(areas)<=1e-12):
                uv = [(cos(tau*i/count),sin(tau*i/count),0.) for i in range(count)]
    source_faces = tuple(tuple(index[v] for v in integer_list(face)) for face in polygons)
    uv = harmonic(uv+[(0., 0., 0.)]*(len(rows)-count), count, source_faces, deadline)
    working_masks: list[int] = []
    reflected_rows: list[tuple[int,int]] = []
    for mask in masks:
        target = Vector(tuple(source[0][axis]*(-1 if mask & (1 << axis) else 1) for axis in range(3)))
        row = next((i for i in range(count) if (source[i]-target).length<1e-5),None)
        if row is None:
            raise geometry.CircleRetry('The surface boundary has no reflected correspondence.')
        reflected_rows.append((mask,row))
    for mask,row in reflected_rows:
        if mask.bit_count() % 2:
            angle = (pi-atan2(uv[row][1], uv[row][0]))*.5
            c, sn = cos(angle), sin(angle)
            uv = [(c*p[0]-sn*p[1], sn*p[0]+c*p[1], 0.) for p in uv]
            break
    for _,row in reflected_rows:
        candidate = next((m for m in (1, 2, 3) if all(
            abs(uv[0][axis]*(-1 if m & (1 << axis) else 1)-uv[row][axis]) < 2e-5
            for axis in range(2))),None)
        if candidate is None:
            raise geometry.CircleRetry('Surface reflections cannot be aligned.')
        working_masks.append(candidate)
    diagonals_added = False
    triangulated = False
    weighted = False
    while True:
        packed = np.array(uv,dtype=np.float32)
        uv = [(packed.item(i,0),packed.item(i,1),packed.item(i,2)) for i in range(len(uv))]
        locator = TriangleLocator(packed.astype(np.float64)[triangles,:2],deadline)
        if np.all(locator.determinant>1e-12):
            break
        if not diagonals_added and any(len(f)==4 for f in source_faces):
            diagonals = tuple((f[i],f[i+2]) for f in source_faces if len(f)==4 for i in (0,1))
            uv = harmonic(uv,count,source_faces+diagonals,deadline)
            diagonals_added = True
        elif not triangulated:
            uv = harmonic(uv,count,triples,deadline)
            triangulated = True
        elif not weighted:
            uv = harmonic(uv,count,triples,deadline,source)
            weighted = True
        else:
            # The chart stays usable where it is valid. A layout is mapped only through
            # triangles that kept a positive area, a point no such triangle covers
            # refuses that layout alone, and every mapped fill is checked again in 3D.
            kept = [i for i in range(len(triples)) if locator.determinant.item(i)>1e-12]
            if not kept:
                raise geometry.CircleRetry('The disk mapping has no triangle with a positive area.')
            triangles = triangles[kept]
            triples = tuple(triples[i] for i in kept)
            normals = [normals[i] for i in kept]
            locator = TriangleLocator(packed.astype(np.float64)[triangles,:2],deadline)
            break
    chart_rim = tuple(uv[:count])
    fixed_rim = tuple((p.x,p.y,p.z) for p in source[:count])
    center = sum(source[:count], Vector())/count
    depth_reduction = 1-strength

    def sample(p: Point) -> tuple[Vector, int]:
        located = locator.find(p[0], p[1])
        if located is None:
            raise OutsideDomain
        row, u, v = located
        first, second, third = triples[row]
        point = source[first]*(1-u-v)
        point += source[second]*u+source[third]*v
        return point, row
    def mapped(patch: Patch, stop: float | None, validate: bool) -> Patch | None:
        if deadline is not None:
            stop = deadline if stop is None else min(deadline, stop)
        geometry.check_deadline(stop, 'mapping the new fill onto the surface')
        boundary = patch.boundary
        if boundary == count and patch.points[:count] == chart_rim:
            fixed = fixed_rim
        else:
            sampled = metric(patch.points[:boundary],stop)
            if any(p is None for p in sampled):
                return None
            fixed = tuple(p[0] for p in sampled if p is not None)
        interior: list[Point] = []
        for i, p in enumerate(patch.points[boundary:]):
            if i % 64 == 0:
                geometry.check_deadline(stop, 'mapping the new layout onto the source surface')
            point, _ = sample(p)
            interior.append((point.x, point.y, point.z))
        points = fixed + tuple(interior)
        matched = conform(source, uv, list(patch.points), patch.faces, points, masks, stop)
        if matched is None:
            return None
        if masks or depth_reduction:
            # Symmetric averaging produces double-precision tuples. Keep the existing
            # float32 coordinate conversion before checking and returning the fit.
            shaped = [Vector(p) for p in matched[boundary:]]
            if depth_reduction:
                for p in shaped:
                    p -= normal*(p-center).dot(normal)*depth_reduction
            points = fixed + tuple((p.x, p.y, p.z) for p in shaped)
        target = Patch(boundary, points, patch.faces)
        if not validate:
            return target
        checked = batch_patch.checked(target,None,stop)
        return checked if checked is not None and triangles_clear(checked,stop) else None
    def project(patch: Patch, stop: float | None) -> Patch | None:
        try:
            return mapped(patch,stop,True)
        except OutsideDomain:
            return None
    def preview(patch: Patch, stop: float | None) -> Patch | None:
        try:
            return mapped(patch,stop,False)
        except OutsideDomain:
            return None
    def smooth(faces: tuple[tuple[int, ...], ...], fixed: tuple[int, ...],
               stop: float | None) -> Patch | None:
        current=np.array(uv,dtype=np.float64)
        physical=np.array([tuple(p) for p in source],dtype=np.float64)
        edges = sorted(
            {tuple(sorted((a, b))) for face in faces for a, b in zip(face, face[1:]+face[:1])})
        first=np.array([a for a,_b in edges]+[b for _a,b in edges],dtype=np.int32)
        second=np.array([b for _a,b in edges]+[a for a,_b in edges],dtype=np.int32)
        frozen=set(fixed)|set(range(count))
        moving=np.array([i for i in range(len(current)) if i not in frozen],dtype=np.int32)
        best=None
        for _ in range(20):
            geometry.check_deadline(stop,'smoothing the source surface')
            span: np.ndarray[tuple[int], np.dtype[np.float64]] = np.asarray(
                np.sum((current[first]-current[second])**2, axis=1), dtype=np.float64)
            if np.any(span<=0):
                raise geometry.CircleRetry('The surface contains a collapsed parameter edge.')
            weights: np.ndarray[tuple[int], np.dtype[np.float64]] = np.asarray(
                np.sum((physical[first]-physical[second])**2, axis=1)/span, dtype=np.float64)
            totals=np.zeros(len(current));sums=np.zeros_like(current)
            np.add.at(totals,first,weights);np.add.at(sums,first,current[second]*weights[:,None])
            accepted=None
            for fraction in (.5,.25,.125,.0625):
                proposed=current.copy()
                proposed[moving]+=(sums[moving]/totals[moving,None]-current[moving])*fraction
                packed = tuple((proposed.item(i, 0), proposed.item(i, 1), proposed.item(i, 2))
                               for i in range(len(proposed)))
                shaped=project(Patch(count,packed,faces),stop)
                if shaped is not None:
                    points=list(shaped.points)
                    for i in frozen:
                        p=source[i];points[i]=p.x,p.y,p.z
                    shaped=batch_patch.checked(Patch(count,tuple(points),shaped.faces),None,stop)
                    if shaped is not None:
                        accepted=proposed,shaped;break
            if accepted is None:
                break
            proposed,shaped=accepted
            movement=max(abs(current.item(i,axis)-proposed.item(i,axis))
                         for i in range(len(current)) for axis in range(2))
            current=proposed;physical=np.array(shaped.points,dtype=np.float64);best=shaped
            if movement<1e-6:
                break
        return best
    def metric(query: tuple[Point, ...], stop: float | None) -> list[tuple[Point, Point] | None]:
        result: list[tuple[Point,Point] | None] = []
        if deadline is not None:
            stop = deadline if stop is None else min(deadline, stop)
        boundary_rows = {p:i for i,p in enumerate(uv[:count])}
        for p in query:
            geometry.check_deadline(stop,'ranking layouts on the source surface')
            row = boundary_rows.get(p)
            try:
                position, triangle = sample(p)
                local_normal = normals[triangle].normalized()
            except OutsideDomain:
                if row is None:
                    result.append(None)
                    continue
                position = source[row]
                local_normal = sum((normals[i] for i,tri in enumerate(triples) if row in tri),
                                   Vector()).normalized()
            co = source[row] if row is not None else position
            if row is None and depth_reduction:
                co -= normal*(co-center).dot(normal)*depth_reduction
            result.append(((co.x,co.y,co.z), (local_normal.x,local_normal.y,local_normal.z)))
        return result
    def rate(patch: Patch,stop: float | None) -> float | None:
        mapped = project(patch,stop)
        return (None if mapped is None else
                Layout(mapped.boundary, [Vector(p) for p in mapped.points],
                       list(mapped.faces)).score())
    def pullback(query: tuple[Point, ...], shifts: tuple[Point, ...],
                 stop: float | None) -> tuple[Point, ...]:
        result: list[Point] = []
        for p,delta in zip(query,shifts,strict=True):
            geometry.check_deadline(stop,'transforming surface displacements')
            located = locator.find(p[0], p[1])
            if located is None:
                result.append((0.,0.,0.));continue
            first,second,third = triples[located[0]]
            e,g = source[second]-source[first],source[third]-source[first]
            e -= normal*e.dot(normal)*(1-strength)
            g -= normal*g.dot(normal)*(1-strength)
            ee,eg,gg = e.dot(e),e.dot(g),g.dot(g)
            det = ee*gg-eg*eg
            if det<=1e-30*max(ee,gg)**2:
                result.append((0.,0.,0.));continue
            de,dg = Vector(delta).dot(e),Vector(delta).dot(g)
            first_weight,second_weight = (de*gg-dg*eg)/det,(dg*ee-de*eg)/det
            before,after = Vector(uv[second])-Vector(uv[first]),Vector(uv[third])-Vector(uv[first])
            step = before*first_weight+after*second_weight
            result.append((step.x,step.y,step.z))
        return tuple(result)
    return Coordinates(dict(zip(rows, uv, strict=True)), tuple(working_masks), project,
                       lambda patch, stop: project(patch, stop) is not None, smooth,
                       preview=preview, metric=metric, rate=rate, pullback=pullback)
