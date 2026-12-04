"""Harmonic source-surface correspondence for a protected half-band."""
from collections import deque
from math import cos,sin,tau
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .adaptive_topology import Patch
from .symmetry import MIRROR_DISTANCE
from . import geometry
from . import batch_trials as trials
from . import batch_diffusion as diffusion

type Chart = tuple[BVHTree, tuple[tuple[int, int, int], ...], tuple[Vector, ...],
                   tuple[Vector, ...], tuple[int,int] | None]


def prepare(layout: Patch, lower: list[int], upper: list[int],
            axis: int | None, deadline: float | None) -> Chart:
    """Map a half-band through its two fixed border arcs and existing plane seams."""
    source = tuple(Vector(p) for p in layout.points)
    faces = [face for face in layout.faces
             if axis is None or all(source[v][axis] >= -MIRROR_DISTANCE for v in face)]
    members = sorted({v for face in faces for v in face})
    indices = {v: i for i, v in enumerate(members)}
    points = tuple(source[v] for v in members)
    polygons = [tuple(indices[v] for v in face) for face in faces]
    if any(v not in indices for v in lower+upper):
        raise geometry.CircleRetry('Topopatch could not trace the fixed border through the selected band faces.')
    bottom, top = [indices[v] for v in lower], [indices[v] for v in upper]
    fixed: dict[int,Vector] = {}
    for row,ring in enumerate((bottom,top)):
        for i,v in enumerate(ring):
            fixed[v] = (Vector((i/(len(ring)-1),row,0.)) if axis is not None else
                        Vector((cos(tau*i/len(ring)),sin(tau*i/len(ring)),row)))
    neighbors: list[set[int]] = [set() for _ in points]
    for face in polygons:
        for a, b in zip(face, face[1:]+face[:1]):
            neighbors[a].add(b)
            neighbors[b].add(a)
    for a, b, u in ((bottom[0], top[0], 0.), (bottom[-1], top[-1], 1.)):
        if axis is None:
            break
        previous: dict[int, int | None] = {a: None}
        pending = deque([a])
        while pending and b not in previous:
            geometry.check_deadline(deadline, 'finding the protected band seam')
            v = pending.popleft()
            for other in sorted(neighbors[v]):
                if abs(points[other][axis]) <= MIRROR_DISTANCE and other not in previous:
                    previous[other] = v
                    pending.append(other)
        if b not in previous:
            raise geometry.CircleRetry('The protected band needs an existing edge seam on '
                + 'the symmetry plane. Source faces are not split.')
        path = [b]
        while (parent := previous[path[-1]]) is not None:
            path.append(parent)
        path.reverse()
        lengths = [0.]
        for first, second in zip(path, path[1:]):
            lengths.append(lengths[-1]+(points[second]-points[first]).length)
        if lengths[-1] == 0:
            raise geometry.CircleRetry('The protected band seam has zero length.')
        fixed.update({v: Vector((u, length/lengths[-1], 0.))
                      for v, length in zip(path, lengths, strict=True)})
    movable = [i for i in range(len(points)) if i not in fixed]
    context = diffusion.Context()
    context.extend([(p.x, p.y, p.z) for p in points],
                   [(i, sorted(neighbors[i])) for i in movable])
    adjacent, diagonal, rhs = context.assemble(movable, fixed, Vector(), 1e-9, False)
    solved = geometry.solve_diffusion(adjacent, diagonal, rhs, 1e-9, deadline,
                                     'mapping the protected band surface')
    coordinates = dict(fixed)
    coordinates.update((v, Vector(p)) for v, p in zip(movable, solved, strict=True))
    uv = tuple(coordinates[i] for i in range(len(points)))
    if axis is None:
        if any(p.x*p.x+p.y*p.y<1e-16 for p in uv):
            raise geometry.CircleRetry('Band chart lost its angular correspondence.')
        uv = tuple(Vector((p.x,p.y,0.)).normalized()*(1+p.z) for p in uv)
    triangles: list[tuple[int, int, int]] = []
    for face in polygons:
        polygon = [uv[i] for i in face]
        for a, b, c in trials.triangles(polygon):
            if abs((b-a).cross(c-a).z) < 1e-14:
                # Ears with three fixed vertices on one border have zero chart area.
                # Their original border edges remain fixed in the replacement.
                continue
            triangles.append((face[polygon.index(a)], face[polygon.index(b)],
                              face[polygon.index(c)]))
    if not triangles:
        raise geometry.CircleRetry('The protected band surface mapping collapsed.')
    chart_tree = BVHTree.FromPolygons([(p.x, p.y, p.z) for p in uv], triangles, all_triangles=True)
    result = chart_tree, tuple(triangles), uv, points, None if axis is not None else (len(bottom),len(top))
    return result


def sample(chart: Chart, u: float, v: float) -> Vector:
    tree, triangles, uv_points, source_points, counts = chart
    query = Vector((u,v,0.))
    if counts is not None:
        def station(n: int) -> Vector:
            i = int(u*n)
            t = u*n-i
            def circle(j: int) -> Vector:
                return Vector((cos(tau*j/n),sin(tau*j/n),0.))
            return circle(i)*(1-t)+circle(i+1)*t
        query = station(counts[0])*(1-v)+station(counts[1])*(2*v)
    hit, _, face, distance = tree.find_nearest(query)
    if hit is None or face is None or distance is None or distance > 1e-5:
        raise geometry.CircleRetry('A generated strip between the two fixed borders could not '
                                   + 'place all of its new vertices on the selected surface.')
    a, b, c = triangles[face]
    ab, ac, delta = uv_points[b]-uv_points[a], uv_points[c]-uv_points[a], hit-uv_points[a]
    determinant = ab.x*ac.y-ab.y*ac.x
    first = (delta.x*ac.y-delta.y*ac.x)/determinant
    second = (ab.x*delta.y-ab.y*delta.x)/determinant
    return source_points[a]*(1-first-second)+source_points[b]*first+source_points[c]*second
