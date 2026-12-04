"""One boundary upload for visibility-center fan and scaled concentric rings."""
from math import exp, log
from collections.abc import Callable
from mathutils import Vector
from .geometry_core import native_call
from .adaptive_topology import Patch, Point
from .analysis_engine import current_engine, using_native
from .geometry_core import CircleRetry, check_deadline, remaining_seconds
from .batch_rings import fan_center
from . import batch_rings as rings


def layout(points: tuple[Point, ...], normal: Point, mixed: bool,
           deadline: float | None, max_layers: int | None = None
           ) -> tuple[Patch, tuple[int, ...]]:
    if max_layers is not None and max_layers < 1:
        raise ValueError('Concentric needs at least one layer')
    check_deadline(deadline, 'building concentric rings')
    engine = current_engine() if using_native() else None
    if engine is not None:
        with native_call('building concentric rings', retry=True):
            coordinates, native_faces, core = engine.concentric_layout(points, normal, mixed,
                remaining_seconds(deadline), max_layers)
        return (Patch.from_geometry(len(points), coordinates, native_faces), tuple(core))
    vectors = [Vector(p) for p in points]
    try:
        center = fan_center(vectors, Vector(normal))
    except CircleRetry:
        if not mixed:
            raise
        proposed, core = rings.inset_rings(vectors, Vector(normal), deadline)
        return (Patch(len(points), tuple((p.x, p.y, p.z) for p in proposed.points),
                      tuple(proposed.faces)), tuple(core))
    spacing = sum((b-a).length for a, b in zip(vectors, vectors[1:]+vectors[:1]))/len(points)
    distances = [(p-center).length for p in vectors]
    if spacing <= 0 or min(distances) <= 0:
        raise CircleRetry('The boundary has no positive clearance around its center.')
    layers = max(1, round(exp(sum(log(d) for d in distances)/len(points))/spacing))
    if max_layers is not None:
        layers = min(layers,max_layers)
    coordinates = list(points)
    faces: list[tuple[int, ...]] = []
    outer = tuple(range(len(points)))
    for level in range(1, layers):
        check_deadline(deadline, 'building concentric rings')
        fraction = 1-level/layers
        inner = tuple(range(len(coordinates), len(coordinates)+len(points)))
        coordinates.extend(
            (p.x, p.y, p.z) for point in vectors for p in (center+(point-center)*fraction,))
        faces.extend((a, outer[(i+1) % len(points)], inner[(i+1) % len(points)], inner[i]) for i,
                     a in enumerate(outer))
        outer = inner
        if mixed and fraction <= .5:
            break
    if not mixed:
        pole = len(coordinates)
        coordinates.append((center.x, center.y, center.z))
        faces.extend((a, b, pole) for a, b in zip(outer, outer[1:]+outer[:1]))
        outer = ()
    return Patch(len(points), tuple(coordinates), tuple(faces)), outer


def with_loops(points: tuple[Point,...], normal: Point, loops: int, grid: bool,
               deadline: float | None, depth: float = 1.) -> tuple[Patch,tuple[int,...]]:
    """Exactly this many quad rings; reserve half the radius for a grid core."""
    if (loops+1)*len(points)>65536:
        raise CircleRetry('Requested loop count exceeds the 65536-cell construction budget.')
    engine = current_engine() if using_native() else None
    if engine is not None:
        with native_call('placing concentric loops',retry=True):
            layout,core = engine.fixed_rings(points,normal,loops,grid,depth,remaining_seconds(deadline))
        return Patch.from_owned(len(points),layout),tuple(core)
    vectors = [Vector(p) for p in points]
    center = fan_center(vectors,Vector(normal))
    coords = list(points)
    faces: list[tuple[int,...]] = []
    outer = tuple(range(len(points)))
    for step in range(1,loops+1):
        check_deadline(deadline,'placing concentric loops')
        fraction = depth*step/(2*loops if grid else loops+1)
        inner = tuple(range(len(coords),len(coords)+len(points)))
        coords.extend((q.x,q.y,q.z) for p in vectors for q in (p+(center-p)*fraction,))
        faces.extend((a,outer[(i+1)%len(outer)],inner[(i+1)%len(inner)],inner[i])
                     for i,a in enumerate(outer))
        outer = inner
    if not grid:
        pole = len(coords)
        coords.append((center.x,center.y,center.z))
        faces.extend((a,outer[(i+1)%len(outer)],pole) for i,a in enumerate(outer))
        outer = ()
    return Patch(len(points),tuple(coords),tuple(faces)),outer


def fitted(points: tuple[Point, ...], normal: Point, deadline: float | None,
           accept: Callable[[Patch],bool] | None) -> Patch:
    """Keep the Concentric family when surface mapping invalidates a thin outer ring."""
    built,_ = layout(points,normal,False,deadline)
    if accept is None or accept(built):
        return built
    layers = (len(built.points)-1)//len(points)
    limit = layers//2
    while limit >= 1:
        built,_ = layout(points,normal,False,deadline,max_layers=limit)
        if accept(built):
            return built
        limit //= 2
    raise CircleRetry('No tested Concentric ring spacing fits the source surface.')
