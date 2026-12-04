"""Owned patch projection and fixed-border relaxation of an uninstalled geometry phase."""
from .geometry_core import triangles_forward
from dataclasses import dataclass
from math import cos, sin, radians
import numpy as np
from numpy.typing import NDArray
from mathutils import Vector
from mathutils.geometry import normal as polygon_normal
from . import geometry
from . import physical_relax
from . import batch_face_checks as face_checks
from . import batch_trials as trials
from . import batch_diffusion as diffusion
from . import batch_outward as outward
from . import batch_reflection as reflection
from . import surface
from . import symmetric_regions
from .geometry_core import remaining_seconds
from .adaptive_topology import Patch, Point
from .diagnostics import readable_reason
from . import symmetry
from .analysis_engine import current_engine, using_native

type Array = NDArray[np.float64]


def checked(layout: Patch, normal: Vector | None, deadline: float | None) -> Patch | None:
    """Choose an equivalent quad cycle only when both canonical and publication checks pass."""
    engine = current_engine() if using_native() else None
    if engine is not None:
        with geometry.native_call('checking the finished patch'):
            supported, native_faces = engine.checked_faces(layout.points, layout.faces,
                None if normal is None else tuple(normal),
                remaining_seconds(deadline))
        if supported:
            return (None if native_faces is None else
                    Patch(layout.boundary,layout.points,tuple(tuple(f) for f in native_faces)))
    sizes = np.array([len(f) for f in layout.faces], dtype=np.int32)
    offsets = np.concatenate((np.zeros(1,dtype=np.int32),np.cumsum(sizes,dtype=np.int32)))
    indices = np.array([v for f in layout.faces for v in f],dtype=np.int32)
    coordinates = np.array(layout.points,dtype=np.float32)
    invalid = face_checks.failures(coordinates[indices], offsets, deadline)
    if invalid:
        faces=list(layout.faces)
        for i in invalid:
            face=faces[i]
            if len(face)!=4:
                return None
            faces[i]=face[1:]+face[:1]
        indices=np.array([v for f in faces for v in f],dtype=np.int32)
        if face_checks.failures(coordinates[indices],offsets,deadline):
            return None
        layout=Patch(layout.boundary,layout.points,tuple(faces))
    if normal is None:
        return layout
    clear = clearly_valid_quads(layout, coordinates, normal)
    geometry.check_deadline(deadline, "checking finished quads")
    points = [Vector(p) for p in layout.points]
    faces: list[tuple[int, ...]] = []
    for index, face in enumerate(layout.faces):
        if clear[index]:
            faces.append(face)
            continue
        alternatives = (face, face[1:]+face[:1]) if len(face) == 4 else (face,)
        for candidate in alternatives:
            polygon = [points[i] for i in candidate]
            local = polygon_normal(polygon)
            if (trials.valid(polygon, normal, deadline, native=True)
                    and triangles_forward(polygon, local)):
                faces.append(candidate)
                break
        else:
            return None
    return Patch(layout.boundary, layout.points, tuple(faces))


def clearly_valid_quads(layout: Patch, coordinates: NDArray[np.float32], normal: Vector) -> list[bool]:
    """Quads that pass `batch_trials.valid` along `normal` by a clear margin, in bulk.

    Every corner turns the same way around `normal` well beyond rounding, so the quad is
    convex in that plane: it cannot fold or collapse, and either diagonal gives forward
    triangles. Its projected area must also clear the squeeze limit of `polygon_failure`
    (2% of its own area) with margin. Anything near a limit is left to the scalar check.
    """
    rows = [i for i, face in enumerate(layout.faces) if len(face) == 4]
    clear = [False]*len(layout.faces)
    if not rows:
        return clear
    points = coordinates.astype(np.float64)
    quads: Array = points[np.asarray([layout.faces[i] for i in rows], dtype=np.int64)]
    axis: Array = np.asarray(tuple(normal), dtype=np.float64)
    edges: Array = np.roll(quads, -1, axis=1)-quads
    turns: Array = np.asarray(np.cross(np.roll(edges, 1, axis=1), edges) @ axis, dtype=np.float64)
    lengths: Array = np.asarray(np.einsum('fij,fij->fi', edges, edges), dtype=np.float64)
    scale: Array = np.asarray(np.max(lengths, axis=1), dtype=np.float64)*normal.length
    local: Array = quads-quads[:, :1]
    projected: Array = np.asarray(
        np.sum(np.cross(local, np.roll(local, -1, axis=1)) @ axis, axis=1), dtype=np.float64)*.5
    a, b = quads, np.roll(quads, -1, axis=1)
    own: Array = np.asarray(np.sum(np.stack(((a[...,1]-b[...,1])*(a[...,2]+b[...,2]),
                                             (a[...,2]-b[...,2])*(a[...,0]+b[...,0]),
                                             (a[...,0]-b[...,0])*(a[...,1]+b[...,1])), axis=-1),
                                   axis=1, dtype=np.float32), dtype=np.float64)
    newell: Array = np.asarray(np.linalg.norm(own, axis=1), dtype=np.float64)*.5
    # `checked` also needs every triangle to face the polygon's own normal; test the
    # triangles of both diagonals so either tessellation choice passes.
    p0, p1, p2, p3 = quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]
    facing: Array = np.stack([np.asarray(np.einsum('fi,fi->f', np.cross(y-x, z-x), own),
                                         dtype=np.float64)
                              for x, y, z in ((p0, p1, p3), (p1, p2, p3), (p0, p1, p2), (p0, p2, p3))],
                             axis=1)
    passed: NDArray[np.bool_] = np.asarray(
        np.all(turns > 1e-6*scale[:, None], axis=1) & np.all(np.isfinite(quads), axis=(1, 2))
        & (newell > 1e-18) & (newell < 1e18) & (projected > .02*newell*(1+1e-6)+1e-300)
        & np.all(facing > 1e-6*(scale*newell)[:, None], axis=1), dtype=np.bool_)
    chosen = np.flatnonzero(passed)
    for i in range(len(chosen)):
        clear[rows[chosen.item(i)]] = True
    return clear


def finish(layout: Patch, boundary: tuple[Point, ...], normal: Vector,
           guide: surface.SurfaceGuide | surface.DomeGuide | None, strength: float,
           status: surface.ProjectionStatus, masks: tuple[int, ...],
           deadline: float | None) -> Patch:
    """Project and validate a replacement before any native interior is removed."""
    points = [Vector(p) for p in layout.points]
    if not all(trials.valid([points[i] for i in face], normal, deadline) for face in layout.faces):
        raise geometry.CircleRetry('Moving the existing vertices failed the projected face '
            + 'checks near the border. Relax Patch preserves every connection, so it cannot '
            + 'repair this layout. Simple Fill can rebuild those connections.')
    maps = tuple((mask, reflection.mapping(
        points, layout.faces, mask, symmetry.MIRROR_DISTANCE,
        lambda: geometry.check_deadline(deadline, 'matching reflected layout vertices'),
        symmetry.SymmetryMismatch)) for mask in masks) if guide is not None else ()
    movable = {i: points[i] for i in range(layout.boundary, len(points))}
    shaped = (guide.project(
        movable, strength, status,
        check=lambda: geometry.check_deadline(deadline, 'projecting the new fill'),
        deadline=deadline)
              if guide is not None else movable)
    shaped = symmetric_regions.project_correspondence(shaped, maps,
                                                      lambda i: (*layout.points[i], i))
    for i, co in shaped.items():
        points[i] = co
    points[:layout.boundary] = [Vector(p) for p in boundary]
    target = Patch(layout.boundary, tuple((p.x, p.y, p.z) for p in points), layout.faces)
    result = checked(target, normal, deadline)
    if result is None:
        raise geometry.CircleRetry('With this Goal Shape, a face collapses, crosses itself in '
            + 'projection, or faces away from the patch. Try a different Goal Shape.')
    return result


def plane(points: list[Vector], ids: set[int]) -> tuple[Vector, Vector]:
    center = sum(points, Vector())/len(points)
    normal = sum(((a-center).cross(b-center) for a, b in zip(points, points[1:]+points[:1])),
                 Vector())
    scale = max((p-center).length for p in points)
    if normal.length <= scale*scale*1e-8:
        raise geometry.PatchProblem.from_indices(
            'The border does not define a stable plane. It may be nearly straight or its turns '
            + 'may cancel out.', ids)
    return center, normal.normalized()


def facing(points: list[Vector], normal: Vector, deadline: float | None, masks: tuple[int, ...],
           ids: set[int]) -> Vector:
    def check(direction: Vector) -> None:
        failure = geometry.polygon_failure(points, direction, trials.area(points), deadline)
        if failure is not None:
            raise geometry.PatchProblem.from_indices(
                'The projected border cannot be filled. ' + readable_reason(failure.message)
                + ' Use Show Problem Vertices to inspect the border.', ids)
    try:
        check(normal)
        return normal
    except geometry.PatchProblem as original:
        tangents: list[Vector] = []
        for axis in range(3):
            direction = Vector(tuple(float(i == axis) for i in range(3)))
            tangent = direction-normal*direction.dot(normal)
            if tangent.length < 1e-6:
                continue
            tangent.normalize()
            if any(abs(tangent[i]) > 1e-6 for mask in masks for i in range(3) if mask & (1 << i)):
                continue
            tangents.append(tangent)
        for degrees in (10, 15, 20, 30):
            angle = radians(degrees)
            for tangent in tangents:
                for sign in (-1, 1):
                    geometry.check_deadline(deadline, 'choosing a noncrossing patch projection')
                    candidate = normal*cos(angle)+tangent*(sign*sin(angle))
                    try:
                        check(candidate)
                    except geometry.PatchProblem:
                        continue
                    return candidate
        raise original


@dataclass(frozen=True)
class Relax:
    boundary: int
    points: tuple[Point, ...]
    faces: tuple[tuple[int, ...], ...]
    neighbors: tuple[tuple[int, ...], ...]
    fixed: tuple[int, ...]
    movable: tuple[int, ...]
    hidden_vertices: tuple[bool, ...]
    hidden_faces: tuple[bool, ...]
    ids: tuple[int, ...]
    center: Point
    normal: Point

    def smooth(self, deadline: float | None, masks: tuple[int, ...] = ()) -> dict[int, Vector]:
        """Smooth on the patch's own surface, moving exactly the vertices `project` would."""
        moving = set(self.movable)
        shaped = physical_relax.relax(
            Patch(self.boundary, self.points, self.faces), masks, deadline,
            tuple(i for i in range(len(self.points)) if i not in moving), source_ids=self.ids)
        return {i: Vector(p) for i, p in enumerate(shaped.points)}

    def plan(self, deadline: float | None, status: surface.ProjectionStatus,
             masks: tuple[int, ...] = ()) -> dict[int, Vector]:
        """Match Relax Patch's flatten/solve/project sequence while retaining the source phase."""
        geometry.check_deadline(deadline, 'relaxing the completed patch')
        points = [Vector(p) for p in self.points]
        center, normal = Vector(self.center), Vector(self.normal)
        fixed = {i: points[i].copy() for i in self.fixed}
        flat = {i: co-normal*(co-center).dot(normal) for i, co in fixed.items()}
        offsets = np.zeros(len(self.faces)+1, dtype=np.int32)
        offsets[1:] = np.cumsum([len(f) for f in self.faces], dtype=np.int32)
        corners = np.array([v for face in self.faces for v in face], dtype=np.int32)
        coordinates = np.array(self.points, dtype=np.float32)
        polygons = [np.array(face, dtype=np.int32) for face in self.faces]
        _, areas = outward.PolygonTable(polygons, np.empty(0, dtype=np.int32)).face_geometry(
            coordinates)
        bad_faces = [face for i, face in enumerate(self.faces) if areas.item(i) == 0]
        if bad_faces:
            bad = {self.ids[v] for face in bad_faces for v in face if self.ids[v] >= 0}
            raise geometry.PatchProblem.from_indices('Some original faces have zero area. These '
                + 'faces cannot guide the replacement surface. Show Problem Vertices selects '
                + 'their vertices. A replacement Interior with Goal Shape Flat can rebuild '
                + 'them while keeping the rim.', bad)
        guide = surface.SurfaceGuide.from_arrays(
            coordinates, offsets, corners, np.array(self.hidden_vertices, dtype=np.bool_),
            np.array(self.hidden_faces, dtype=np.bool_),
            np.arange(len(self.faces), dtype=np.int32), list(flat.values())[:self.boundary], 1.,
            normal, True, deadline=deadline)
        started = status.projection_started
        try:
            return self.project(guide, 1., status, deadline, masks)
        finally:
            status.projection_started |= started

    def project(self, guide: surface.SurfaceGuide | surface.DomeGuide | None, strength: float,
                status: surface.ProjectionStatus, deadline: float | None,
                masks: tuple[int, ...] = ()) -> dict[int, Vector]:
        """Relax against an already acquired goal, including Flat and Dome."""
        geometry.check_deadline(deadline, 'relaxing the patch')
        points = [Vector(p) for p in self.points]
        center, normal = Vector(self.center), Vector(self.normal)
        fixed = {i: points[i].copy() for i in self.fixed}
        flat = {i: co-normal*(co-center).dot(normal) for i, co in fixed.items()}
        for i, co in flat.items():
            points[i] = co
        if self.movable:
            scale = max((co-center).length for co in flat.values())
            context = diffusion.Context()
            context.extend([(p.x, p.y, p.z) for p in points],
                           [(i, list(self.neighbors[i])) for i in self.movable])
            for i, position in context.solve_positions(
                    list(self.movable), flat, scale*1e-6, deadline).items():
                points[i] = position
        if not all(trials.valid([points[i] for i in face], normal, deadline, native=False)
                   for face in self.faces):
            raise geometry.CircleRetry('Moving the existing vertices failed the projected '
                + 'face checks near the border. Relax Patch preserves every connection, '
                + 'so it cannot repair this layout. Simple Fill can rebuild those connections.')
        maps = tuple((mask, reflection.mapping(
            points, self.faces, mask, symmetry.MIRROR_DISTANCE,
            lambda: geometry.check_deadline(deadline, 'matching reflected layout vertices'),
            symmetry.SymmetryMismatch, result_name='relaxed patch')) for mask in masks
                     ) if guide is not None else ()
        movable = {i: points[i] for i in range(len(points)) if i not in fixed}
        shaped = (guide.project(
            movable, strength, status,
            check=lambda: geometry.check_deadline(deadline, 'projecting the new fill'),
        deadline=deadline)
                  if guide is not None else movable)
        shaped = symmetric_regions.project_correspondence(shaped, maps, lambda i: tuple(points[i]))
        for i, co in (shaped | fixed).items():
            points[i] = co
        if not all(trials.valid([points[i] for i in face], normal, deadline, native=True)
                   for face in self.faces):
            raise geometry.CircleRetry('With this Goal Shape, a face collapses, crosses itself in '
                + 'projection, or faces away from the patch. Try a different Goal Shape.')
        return dict(enumerate(points))
