"""Concentric ring trials on owned coordinates, with no transient Blender geometry."""
from mathutils import Vector
from . import batch_trials as trials
from . import geometry
from .analysis_engine import current_engine, using_native


def inset(points: list[Vector], normal: Vector, distance: float) -> list[Vector] | None:
    directions = [(b-a).normalized() for a, b in zip(points, points[1:]+points[:1])]
    result: list[Vector] = []
    for i, point in enumerate(points):
        previous, following = normal.cross(directions[i-1]), normal.cross(directions[i])
        denominator = 1+previous.dot(following)
        if denominator < 1e-6:
            return None
        result.append(point+(previous+following)*(distance/denominator))
    if any((b-a).dot(direction) <= 0 for a, b, direction in
           zip(result, result[1:]+result[:1], directions)):
        return None
    return result


def area_center(points: list[Vector]) -> Vector:
    origin = points[0]
    area = x = y = 0.
    for a,b in zip(points,points[1:]+points[:1]):
        ax,ay,bx,by = a.x-origin.x,a.y-origin.y,b.x-origin.x,b.y-origin.y
        weight = ax*by-ay*bx
        area += weight
        x += weight*(ax+bx)
        y += weight*(ay+by)
    if area <= 0:
        raise geometry.CircleRetry('The common visible center has no positive area.')
    return Vector((origin.x+x/(3*area),origin.y+y/(3*area),0.))


def fan_center(points: list[Vector], normal: Vector) -> Vector:
    if using_native():
        engine = current_engine()
        assert engine is not None
        with geometry.native_call('placing the fan center', retry=True):
            return Vector(engine.fan_center(tuple((p.x,p.y,p.z) for p in points),
                                            (normal.x,normal.y,normal.z)))
    origin = points[0]
    u = (points[1]-origin).normalized()
    v = normal.cross(u)
    projected = [Vector(((p-origin).dot(u), (p-origin).dot(v), 0)) for p in points]
    extent = max(point.length for point in projected)*2
    polygon = [Vector((-extent, -extent, 0)), Vector((extent, -extent, 0)),
               Vector((extent, extent, 0)), Vector((-extent, extent, 0))]
    for a, b in zip(projected, projected[1:]+projected[:1]):
        edge = b-a
        clipped: list[Vector] = []
        for p, q in zip(polygon, polygon[1:]+polygon[:1]):
            first, second = edge.cross(p-a).z, edge.cross(q-a).z
            if first >= 0:
                clipped.append(p)
            if (first < 0) != (second < 0):
                clipped.append(p+(q-p)*(first/(first-second)))
        polygon = clipped
        if not polygon:
            break
    if not polygon:
        raise geometry.CircleRetry('The outline bends inward too far for every face to meet at one '
            + 'center without crossing the border. A grid or triangle fill is needed.')
    centroid = area_center(projected)
    center = (centroid if all((b-a).cross(centroid-a).z > 0
                         for a, b in zip(projected, projected[1:]+projected[:1])) else
              area_center(polygon))
    return origin+u*center.x+v*center.y


def strip(outer: list[int], inner: list[int]) -> list[tuple[int, ...]]:
    return [(a, outer[(i+1) % len(outer)], inner[(i+1) % len(inner)], inner[i])
            for i, a in enumerate(outer)]


def inset_rings(points: list[Vector], normal: Vector, deadline: float | None
                ) -> tuple[trials.Layout, list[int]]:
    """Python fallback for a non-star outline's parallel rings and open grid core."""
    perimeter = sum((b-a).length for a, b in zip(points, points[1:]+points[:1]))
    origin = points[0]
    area = abs(sum(normal.dot((a-origin).cross(b-origin))
                   for a, b in zip(points, points[1:]+points[:1])))/2
    spacing = perimeter/len(points)
    layers = max(1, round(2*area/perimeter/spacing))
    step = 2*area/perimeter/layers
    layout = trials.Layout(len(points), [p.copy() for p in points], [])
    outer = list(range(len(points)))
    for _ in range(1, layers):
        geometry.check_deadline(deadline, 'building parallel interior rings')
        previous = [layout.points[i] for i in outer]
        exact = inset(previous, normal, step)
        if exact is None:
            break
        inner = list(range(len(layout.points), len(layout.points)+len(outer)))
        faces = strip(outer, inner)
        candidate = exact
        proposed = layout.points+candidate
        if not (all(trials.valid([proposed[i] for i in f], normal, deadline, native=True)
                    for f in faces) and trials.valid(candidate, normal, deadline)):
            break
        layout.points.extend(candidate)
        layout.faces.extend(faces)
        outer = inner
        inner_area = sum(normal.dot((a-origin).cross(b-origin))
                         for a, b in zip(candidate, candidate[1:]+candidate[:1]))/2
        if inner_area <= area*.25:
            break
    return layout, outer
