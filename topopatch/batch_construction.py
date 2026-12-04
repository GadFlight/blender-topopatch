"""Owned Grid and Concentric composition over acquired neighborhood connectivity."""
from dataclasses import dataclass, replace
from collections.abc import Callable
from itertools import islice
from types import MappingProxyType
from typing import Literal
import numpy as np
from mathutils import Vector
from . import fill_refinement
from .geometry_core import remaining_seconds
from .batch_arrays import frozen, integer_list
from .batch_data import MeshData
from .adaptive_topology import Patch, Point, template
from .candidate_symmetry import invariant
from .symmetry import MIRROR_DISTANCE
from . import adaptive_grid, batch_patch
from . import adaptive_input
from . import batch_layout as layouts
from . import batch_trials as trials
from . import batch_inner as inner
from . import batch_diffusion as diffusion
from . import clipped_grid
from . import grid_quality as quality
from . import geometry
from . import mesh_snapshot
from . import batch_concentric as concentric_layout
from .analysis_engine import NativeGoalProjection, current_engine, using_native

type Interior = Literal['GRID', 'CONCENTRIC', 'CONCENTRIC_GRID']
type Rate = Callable[[Patch],float | None]


@dataclass(frozen=True)
class GoalAdmission:
    """Equivalent admission checks for a working patch and a retained Rust candidate."""
    native: NativeGoalProjection
    check: Callable[[Patch], bool]
    deadline: float | None

    def __call__(self, patch: Patch) -> bool:
        if patch.owner is not None:
            with geometry.native_call('checking the projected grid',retry=True):
                return self.native.project(patch.owner,remaining_seconds(self.deadline)) is not None
        return self.check(patch)


def repair(graph: adaptive_input.Graph, ring: tuple[int, ...], normal: Vector, mode: Interior,
           deadline: float | None, *, allow_tris: bool = False, masks: tuple[int, ...] = (),
           accept: Callable[[Patch], bool] | None = None, metric: quality.Metric | None = None,
           rate: Rate | None = None, grid_exhausted: bool = False, reference: int | None = None,
           auto_grid_rings_exhausted: bool = False) -> tuple[Patch, bool]:
    """Choose a valid complete layout without installing failed candidates.

    Pure Concentric's central triangle fan is that layout's defined shape and is exempt from the
    Allow Tris limit; Grid layouts remain bound by it.
    A completed retained Grid search can omit its identical repair attempt;
    unsupported or interrupted searches must not set grid_exhausted.
    """
    attempts: list[Interior] = [mode, 'GRID'] if mode != 'GRID' else [mode]
    # If a single ring already consumes the whole source face budget, try that
    # ring before spending the search budget on a deeper automatic layout.
    single_ring_first = (mode=='CONCENTRIC_GRID' and len(ring)%2==0
                         and reference is not None and 0 < reference <= len(ring))
    if auto_grid_rings_exhausted or single_ring_first:
        attempts = ['GRID']
    if grid_exhausted:
        attempts = [choice for choice in attempts if choice != 'GRID']
    triangle_limit = len(ring) % 2 if allow_tris else 0
    for index, choice in enumerate(attempts):
        geometry.check_deadline(deadline, 'trying a replacement layout')
        if mode=='CONCENTRIC_GRID' and choice=='GRID' and len(ring)%2==0:
            try:
                one_ring = concentric(graph,ring,normal,True,deadline,masks=masks,accept=accept,
                                      metric=metric,rate=rate,loops=1,reference=reference)
                if invariant(one_ring,masks,MIRROR_DISTANCE,deadline) and (accept is None or accept(one_ring)):
                    return one_ring,False
            except geometry.CircleRetry:
                pass
        try:
            layout = patch(graph, ring, normal, choice, deadline, masks=masks,
                           accept=accept, metric=metric, rate=rate)
            if choice != 'CONCENTRIC' and layout.triangle_count > triangle_limit:
                continue
            if (not invariant(layout, masks, MIRROR_DISTANCE, deadline)
                    or accept is not None and not accept(layout)):
                continue
            engine = current_engine() if using_native() else None
            if engine is not None:
                candidate = layout.owner if layout.owner is not None else (layout.boundary,layout.points,layout.faces)
                with geometry.native_call('checking the repair faces'):
                    valid = engine.repair_faces_valid(candidate,(normal.x,normal.y,normal.z),remaining_seconds(deadline))
            else:
                points = [Vector(p) for p in layout.points]
                valid = bool(layout.faces) and all(trials.valid([points[i] for i in face],normal,deadline)
                                                   for face in layout.faces)
            if valid:
                return layout, index > 0 or grid_exhausted or auto_grid_rings_exhausted or single_ring_first
        except geometry.CircleRetry:
            pass
    raise geometry.PatchProblem.from_indices(
        'No tested layout met the required symmetry, face checks and triangle limit at '
        + 'the fixed border.',
        {graph.vertex_keys[i] for i in ring if graph.vertex_keys[i] >= 0})



def require_grid_parity(count: int, allow_tris: bool) -> None:
    if count % 2 and not allow_tris:
        raise geometry.CircleRetry('An odd boundary needs one triangle. Choose Tris in '
                                   + 'Allowances or select an even boundary.')



def combine(outer: Patch, core: tuple[int, ...], fill: Patch) -> Patch:
    rows = core+tuple(range(len(outer.points), len(outer.points)+len(fill.points)-len(core)))
    return Patch(outer.boundary, outer.points+fill.points[len(core):],
                 outer.faces+tuple(tuple(rows[v] for v in face) for face in fill.faces))


def circle(graph: adaptive_input.Graph, ring: tuple[int, ...], mode: Interior,
           deadline: float | None, hints: quality.GridHints | None = None, *,
           masks: tuple[int, ...] = (), accept: Callable[[Patch], bool] | None = None,
           metric: quality.Metric | None = None, rate: Rate | None = None,
           rim_normal: Vector | None = None) -> Patch:
    if mode == 'CONCENTRIC':
        normal = graph.rim_frame(ring)[1] if rim_normal is None else rim_normal
        return concentric_layout.fitted(graph.rim_points(ring),
                                        (normal.x,normal.y,normal.z),deadline,accept)
    if hints is None:
        hints = quality.graph_hints(graph,ring,deadline)
    if mode == 'GRID':
        return circle_grid(graph, ring, deadline, hints, masks=masks, accept=accept, metric=metric,
                           rate=rate)
    normal = graph.rim_frame(ring)[1] if rim_normal is None else rim_normal
    if (mode == 'CONCENTRIC_GRID' and accept is None and rate is None
            and (metric is None or metric.chart is not None)):
        supported,built = graph.concentric_grid(ring,(normal.x,normal.y,normal.z),masks,
            None if metric is None else metric.working_keys,hints.symmetric,
            None if metric is None else metric.chart,1. if metric is None else metric.strength,
            deadline)
        if supported:
            if built is None:
                raise geometry.CircleRetry('No tested Concentric Grid fits this fixed border.')
            return Patch.from_owned(len(ring),built)
    boundary = graph.rim_points(ring)
    layout, core = concentric_layout.layout(boundary,
                                            (normal.x, normal.y, normal.z),
                                            mode == 'CONCENTRIC_GRID', deadline)
    if mode == 'CONCENTRIC_GRID':
        outer = layout
        inner_accept: Callable[[Patch], bool] | None = (
            None if accept is None else lambda fill: accept(combine(outer, core, fill)))
        inner_rate: Rate | None = (
            None if rate is None else lambda fill: rate(combine(outer,core,fill)))
        built, rows = append(graph, ring, layout, deadline)
        layout = combine(layout, core,
            circle_grid(built, tuple(rows[i] for i in core), deadline, hints, masks=masks,
                        accept=inner_accept, metric=metric, rate=inner_rate))
    return layout


def patch(graph: adaptive_input.Graph, ring: tuple[int, ...], normal: Vector, mode: Interior,
          deadline: float | None, hints: quality.GridHints | None = None, *,
          masks: tuple[int, ...] = (), accept: Callable[[Patch], bool] | None = None,
          metric: quality.Metric | None = None, rate: Rate | None = None) -> Patch:
    if mode == 'GRID' and clipped_grid.available(graph.boundary(ring, deadline).fans, deadline):
        return grid(graph, ring, normal, deadline, hints, masks=masks, accept=accept,
                    metric=metric, rate=rate)
    circular,rim_normal = graph.rim_frame(ring)
    if circular:
        return circle(graph, ring, mode, deadline, hints, masks=masks, accept=accept,
                      metric=metric, rate=rate,rim_normal=rim_normal)
    if mode == 'GRID':
        return grid(graph, ring, normal, deadline, hints, masks=masks, accept=accept,
                    metric=metric, rate=rate)
    return concentric(graph, ring, normal, mode == 'CONCENTRIC_GRID', deadline, hints, masks=masks,
                      accept=accept, metric=metric, rate=rate)


def concentric(graph: adaptive_input.Graph, ring: tuple[int, ...], normal: Vector, mixed: bool,
               deadline: float | None, hints: quality.GridHints | None = None, *,
               masks: tuple[int, ...] = (), accept: Callable[[Patch], bool] | None = None,
               metric: quality.Metric | None = None, rate: Rate | None = None, loops: int = -1,
               reference: int | None = None, seam_axes: tuple[int, ...] = ()) -> Patch:
    """A Concentric or Concentric Grid fill, with exactly `loops` rings when not negative.

    `seam_axes` are mirror planes a chartless Rust search keeps faces off; the caller
    still applies `accept` to the result.
    """
    if hints is None:
        hints = quality.graph_hints(graph, ring, deadline)
    if loops >= 0:
        boundary = graph.rim_points(ring)
        def admitted(candidate: Patch) -> bool:
            return (invariant(candidate,masks,MIRROR_DISTANCE,deadline)
                    and (accept is None or accept(candidate)))
        def ranked() -> list[tuple[int,int]]:
            """Grids to try on the innermost ring, best first."""
            rim = quality.Rim.from_ring(graph,ring,metric)
            pairs = list(islice(quality.ranked_points(rim,deadline,hints,relax=bool(masks)),32))
            if reference is not None and 0 < reference <= len(ring):
                # An elongated physical rim may have been mapped onto a circular chart.
                # Include rectangles near the source resolution before the chart-ranked shapes.
                half = len(ring)//2
                cells = reference
                width = min(range(1,half),key=lambda w:abs(w*(half-w)-cells))
                preferred = [(i,width) for i in range(len(ring))
                             if all(quality.continues(pair,i,width,len(ring))
                                    for pair in hints.symmetric)]
                pairs = list(dict.fromkeys(preferred+list(pairs)))
            return pairs
        engine = current_engine() if using_native() else None
        chart = None if metric is None else metric.chart
        supported = engine is not None and (accept is None or chart is not None or seam_axes
                                            or isinstance(accept,GoalAdmission))
        queue = (quality.native_queue(quality.Rim.from_ring(graph,ring,metric),deadline,hints,
                                      relax=bool(masks)) if supported and mixed and len(ring)%2==0
                 else None)
        if engine is not None and supported and (not mixed or queue is not None):
            if (loops+1)*len(ring) > 65536:
                raise geometry.CircleRetry(
                    'Requested loop count exceeds the 65536-cell construction budget.')
            with geometry.native_call('fitting concentric grid rings',retry=True):
                found = engine.loops_layout(boundary,(normal.x,normal.y,normal.z),
                    loops,mixed,queue,reference,masks,
                    MIRROR_DISTANCE,chart,1. if metric is None else metric.strength,
                    () if chart is not None else seam_axes,remaining_seconds(deadline),
                    accept.native if isinstance(accept,GoalAdmission) else None)
            if found is not None:
                return Patch.from_owned(len(ring),found)
            if not mixed:
                raise geometry.CircleRetry(
                    'The requested fan rings did not fit at the tested spacings.')
        elif not mixed:
            for depth in (1.,.75,.5,.25,.125):
                layout,_ = concentric_layout.with_loops(boundary,(normal.x,normal.y,normal.z),loops,False,deadline,depth)
                if admitted(layout):
                    return layout
            raise geometry.CircleRetry('The requested fan rings did not fit at the tested spacings.')
        elif len(ring)%2==0:
            pairs = ranked()
            depths = (1.,.75,.5,.25,.125) if loops else (1.,)
            for depth in depths:
                if loops:
                    layout,core = concentric_layout.with_loops(boundary,(normal.x,normal.y,normal.z),loops,True,deadline,depth)
                else:
                    layout,core = Patch(len(ring),boundary,()),tuple(range(len(ring)))
                inner = [Vector(layout.points[v]) for v in core]
                for start,width in pairs:
                    geometry.check_deadline(deadline,'fitting concentric grid rings')
                    if width*(len(core)//2-width)+loops*len(core)>65536:
                        continue
                    fill = adaptive_grid.position_points(template(width,len(core)//2-width),inner,start)
                    if not invariant(fill,masks,MIRROR_DISTANCE,deadline):
                        continue
                    candidate = batch_patch.checked(combine(layout,core,fill),normal,deadline)
                    if candidate is not None and admitted(candidate):
                        return candidate
        if not loops:
            return grid(graph,ring,normal,deadline,hints,masks=masks,accept=accept,metric=metric,
                        rate=rate)
        layout,core = concentric_layout.with_loops(boundary,(normal.x,normal.y,normal.z),loops,True,deadline)
    elif not mixed:
        return concentric_layout.fitted(graph.rim_points(ring),
                                        (normal.x,normal.y,normal.z),deadline,accept)
    else:
        layout, core = concentric_layout.layout(graph.rim_points(ring),
                                            (normal.x, normal.y, normal.z), mixed, deadline)
    if mixed:
        outer = layout
        inner_accept: Callable[[Patch], bool] | None = (
            None if accept is None else lambda fill: accept(combine(outer, core, fill)))
        inner_rate: Rate | None = (
            None if rate is None else lambda fill: rate(combine(outer,core,fill)))
        built, rows = append(graph, ring, layout, deadline)
        composed = composed_grid(built, tuple(rows[i] for i in core), layout, tuple(core), normal,
                                 deadline, hints, masks, metric, accept=accept, rate=rate)
        if composed is not None:
            return composed
        layout = combine(layout, tuple(core),
            grid(built, tuple(rows[i] for i in core), normal, deadline, hints, masks=masks,
                 accept=inner_accept, metric=metric, rate=inner_rate))
    return layout


def composed_grid(built: adaptive_input.Graph, rim: tuple[int, ...], outer: Patch,
                  core: tuple[int, ...], normal: Vector, deadline: float | None,
                  hints: quality.GridHints, masks: tuple[int, ...],
                  metric: quality.Metric | None, *, accept: Callable[[Patch],bool] | None = None,
                  rate: Rate | None = None) -> Patch | None:
    """Rank and admit each complete grid inside fixed outer rings."""
    boundary = built.rim_points(rim)
    fans = built.boundary(rim,deadline).fans
    built,order,prefix,hints = grid_border(built,rim,normal,hints)
    if len(order)<4:
        return None
    ranked = quality.Rim.from_ring(built,tuple(rim[i] for i in order),metric)
    return native_grid(ranked,boundary,prefix,hints,fans,normal,masks,deadline,accept,rate,
                       outer=outer,core=core)


def grid_border(graph: adaptive_input.Graph, ring: tuple[int,...],
                normal: Vector, hints: quality.GridHints
                ) -> tuple[adaptive_input.Graph,list[int],list[tuple[int,...]],quality.GridHints]:
    order = list(range(len(ring)))
    if len(ring)%2==0:
        return graph,order,[],hints
    corner = graph.grid_corner(ring,normal)
    order = [(corner-1+i)%len(ring) for i in order]
    triangle = tuple(order[:3])
    graph = graph.with_face(tuple(ring[i] for i in triangle))
    del order[1]
    return graph,order,[triangle],hints.remap(order)


def native_grid(rim: quality.Rim, boundary: tuple[Point,...], prefix: list[tuple[int,...]],
                hints: quality.GridHints, fans: adaptive_input.Fans, normal: Vector,
                masks: tuple[int,...], deadline: float | None, accept: Callable[[Patch],bool] | None,
                rate: Rate | None, *, outer: Patch | None = None, core: tuple[int,...] = ()
                ) -> Patch | None:
    if ((rim.metric is None or rim.metric.chart is None) and
            (rate is not None or accept is not None and not isinstance(accept,GoalAdmission))):
        return None
    queue = quality.native_queue(rim,deadline,hints)
    if queue is None:
        return None
    with geometry.native_call('building the grid',failure=True):
        if isinstance(accept,GoalAdmission):
            queue.set_goal(accept.native)
        if prefix:
            queue.set_triangle(boundary,prefix[0][1])
        if outer is not None:
            queue.compose(outer.boundary,outer.points,outer.faces,core)
        # A closed walk on the unit square lattice always has even length.
        evidence = None if prefix else (fans.counts,fans.eligible,fans.open_rim,
                                         [(min(pair),max(pair)) for pair in fans.chords])
        supported,selected = queue.best_grid((normal.x,normal.y,normal.z),masks,
                                              MIRROR_DISTANCE,evidence)
    if not supported:
        return None
    if selected is None:
        raise geometry.CircleRetry('The grid layouts tried here overlap or collapse near the '
            + 'fixed border. Topopatch needs a different interior layout to fill this outline.')
    return Patch.from_owned(len(boundary) if outer is None else outer.boundary,selected[0])


def append(graph: adaptive_input.Graph, ring: tuple[int, ...],
           layout: Patch, deadline: float | None = None
           ) -> tuple[adaptive_input.Graph, tuple[int, ...]]:
    """Install a local layout in owned connectivity; return its local-to-graph rows."""
    native = graph.native_append(ring,layout,deadline)
    if native is not None:
        return native
    rows = ring+tuple(range(len(graph.points), len(graph.points)+len(layout.points)-len(ring)))
    points = graph.points+layout.points[len(ring):]
    edges = list(graph.edges)
    edge_keys = list(graph.edge_keys)
    existing = {frozenset(edge) for edge in edges}
    disk = [list(row) for row in graph.disk]+[[] for _ in layout.points[len(ring):]]
    faces: list[tuple[int, ...]] = []
    for face in layout.faces:
        corners = tuple(rows[v] for v in face)
        faces.append(corners)
        for a, b in zip(corners[-1:]+corners[:-1], corners):
            key = frozenset((a, b))
            if key not in existing:
                existing.add(key)
                edges.append((a, b))
                edge_keys.append(-1)
                disk[a].append(b)
                disk[b].append(a)
    result = adaptive_input.Graph(
        points, graph.faces+tuple(faces), graph.hidden+(False,)*len(faces),
        graph.face_keys+(-1,)*len(faces), tuple(edges), tuple(edge_keys),
        tuple(tuple(row) for row in disk), graph.vertex_keys+(-1,)*(len(points)-len(graph.points)))
    return result, rows


def snapshot(graph: adaptive_input.Graph) -> MeshData:
    offsets = np.zeros(len(graph.faces)+1, dtype=np.int32)
    offsets[1:] = np.cumsum([len(f) for f in graph.faces], dtype=np.int32)
    edges = {frozenset(edge): i for i, edge in enumerate(graph.edges)}
    corners = np.array([v for face in graph.faces for v in face], dtype=np.int32)
    corner_edges = np.array(
        [edges[frozenset((a, b))] for face in graph.faces for a, b in zip(face, face[1:]+face[:1])],
        dtype=np.int32)
    flags = {prefix+name: frozen(np.zeros(size, dtype=np.bool_))
             for prefix in ('.hide_', '.select_')
             for name, size in (('vert', len(graph.points)), ('edge', len(graph.edges)),
                                ('poly', len(graph.faces)))}
    flags['.hide_poly'] = frozen(np.array(graph.hidden, dtype=np.bool_))
    return MeshData(mesh_snapshot.Snapshot(
        0, frozen(np.array(graph.points, dtype=np.float32).reshape(-1, 3)),
        frozen(np.array(graph.edges, dtype=np.int32).reshape(-1, 2)), frozen(offsets),
        frozen(corners), MappingProxyType(flags), (), (), frozen(corner_edges)))


def circularize(graph: adaptive_input.Graph, ring: tuple[int, ...], layout: Patch,
                deadline: float | None) -> Patch:
    engine = current_engine() if using_native() else None
    if engine is not None:
        with geometry.native_call('distributing circular-grid points', failure=True):
            seconds = remaining_seconds(deadline)
            points = graph.native_circularize(ring,layout,seconds)
            if points is None:
                points = engine.circularize(graph.exported,ring,layout.points,layout.faces,seconds)
        return Patch(layout.boundary,tuple((p[0],p[1],p[2]) for p in points),layout.faces)
    built, rows = append(graph, ring, layout)
    data = snapshot(built)
    contraction = inner.Contraction.capture(data, list(range(len(graph.faces), len(built.faces))))
    selected = integer_list(
        np.unique( data.source.corner_vertices[ contraction.faces[data.corner_faces]]))
    positions = {i: Vector(built.points[i]) for i in selected}
    neighbors = {i: list(built.disk[i]) for i in selected}
    targets = {v: Vector(built.points[v]) for v in ring}
    layers = contraction.layers(list(ring),
                                lambda: geometry.check_deadline(deadline, 'finding inner rings'))
    try:
        radius = inner.space(positions, neighbors, list(ring), targets, layers,
                             lambda: geometry.check_deadline(deadline, 'spacing inner rings'))
    except inner.Disconnected as error:
        raise geometry.CircleRetry(str(error)) from error
    movable = sorted(set(selected)-targets.keys())
    if movable:
        context = diffusion.Context()
        context.extend(list(built.points), [(v, neighbors[v]) for v in movable])
        targets.update(context.solve_positions(movable, targets, radius*1e-7, deadline))
    points = tuple(
        (co.x, co.y, co.z) for v in rows for co in (targets.get(v, Vector(built.points[v])),))
    return Patch(layout.boundary, points, layout.faces)


def grid(graph: adaptive_input.Graph, ring: tuple[int, ...], normal: Vector,
         deadline: float | None, hints: quality.GridHints | None = None, *,
         masks: tuple[int, ...] = (), accept: Callable[[Patch], bool] | None = None,
         metric: quality.Metric | None = None, rate: Rate | None = None) -> Patch:
    if hints is None:
        hints = quality.graph_hints(graph, ring, deadline)
    fans = graph.boundary(ring, deadline).fans
    boundary = graph.rim_points(ring)
    graph,order,prefix,hints = grid_border(graph,ring,normal,hints)
    if len(order) < 4:
        return Patch(len(ring), boundary, tuple(prefix))
    rim = quality.Rim.from_ring(graph,tuple(ring[i] for i in order),metric)
    selected = native_grid(rim,boundary,prefix,hints,fans,normal,masks,deadline,accept,rate)
    if selected is not None:
        return selected
    points = [Vector(p) for p in boundary]
    clipped = clipped_grid.infer_fans(fans, deadline)
    best: tuple[float, int, int] | None = None
    winner: trials.Layout | None = None
    # False records an early refusal that skipped attempt accounting; replay that control flow.
    visited: dict[tuple[int,int],bool] = {}
    cache = accept is None and rate is None
    for repair in (False, True):
        attempted = 0
        for start, width in quality.ranked_points(rim, deadline, hints, relax=repair):
            geometry.check_deadline(deadline, 'building the grid')
            key = start,width
            if key not in visited:
                if cache:
                    visited[key] = False
                layout = layouts.grid(points, order[start:]+order[:start], width,
                                      lambda: geometry.check_deadline(deadline, 'building the grid'))
                proposal = replace(layout, faces=tuple(prefix)+layout.faces)
                if not invariant(proposal, masks, MIRROR_DISTANCE, deadline):
                    continue
                trial = trials.Layout(len(ring), [Vector(p) for p in layout.points],
                                      prefix+list(layout.faces))
                trial.relax(normal, deadline)
                fitted = Patch(len(ring), tuple((p.x, p.y, p.z) for p in trial.points),
                               tuple(trial.faces))
                if (invariant(fitted, masks, MIRROR_DISTANCE, deadline)
                        and trial.valid(normal, deadline)
                        and (rate is not None or accept is None or accept(fitted))):
                    score = trial.score() if rate is None else rate(fitted)
                    if score is None:
                        continue
                    candidate = (score+quality.continuity_cost(hints, start, width, len(order)), start,
                                 width)
                    if best is None or candidate < best:
                        best, winner = candidate, trial
                if cache:
                    visited[key] = True
            elif not visited[key]:
                continue
            if winner is not None and fill_refinement.finished():
                return Patch(len(ring),tuple((p.x,p.y,p.z) for p in winner.points),tuple(winner.faces))
            if best is not None or repair:
                attempted += 1
            if attempted == (32 if repair else 8) or (best is not None and best[0] < 1e-5):
                break
        half = len(order)//2
        if best is not None and best[2]*(half-best[2]) >= .5*(half//2)*(half-half//2):
            break
    if clipped is not None:
        trial = clipped_grid.owned([points[i] for i in order], clipped, deadline)
        trial.relax(normal, deadline)
        fitted = Patch(len(ring), tuple((p.x, p.y, p.z) for p in trial.points), tuple(trial.faces))
        if (invariant(fitted,masks,MIRROR_DISTANCE,deadline) and trial.valid(normal,deadline)
                and (rate is not None or accept is None or accept(fitted))):
            score = trial.score() if rate is None else rate(fitted)
            if (score is not None
                    and (best is None or score+clipped.continuity_cost(hints)<=best[0])):
                winner = trial
    if winner is None:
        raise geometry.CircleRetry('The grid layouts tried here overlap or collapse near the '
            + 'fixed border. Topopatch needs a different interior layout to fill this outline.')
    return Patch(len(ring), tuple((p.x, p.y, p.z) for p in winner.points), tuple(winner.faces))


def circle_grid(graph: adaptive_input.Graph, ring: tuple[int, ...], deadline: float | None,
                hints: quality.GridHints | None = None, width: int | None = None, *,
                circular: bool = True, masks: tuple[int, ...] = (),
                accept: Callable[[Patch], bool] | None = None,
                metric: quality.Metric | None = None, rate: Rate | None = None) -> Patch:
    geometry.check_deadline(deadline, 'building grid layout')
    original = graph
    order = list(range(len(ring)))
    prefix: tuple[tuple[int, ...], ...] = ()
    if len(ring) % 2:
        prefix = ((0, 1, 2),)
        graph = graph.with_face(tuple(ring[:3]))
        order = [0, *range(2, len(ring))]
        if hints is not None:
            hints = hints.remap(order)
    if len(order) < 4:
        return Patch(len(ring), graph.rim_points(ring), prefix)
    ranked = quality.Rim.from_ring(graph,tuple(ring[i] for i in order),metric)
    ranked_hints = hints if hints is not None else quality.point_hints(ranked.points)
    # Prefix triangles were needed for ranking only; append the complete layout once.
    if prefix:
        graph = original
    if using_native() and (
        (accept is None or isinstance(accept,GoalAdmission)) and rate is None
        or metric is not None and metric.chart is not None):
        with geometry.native_call('building a circular grid', failure=True):
            queue = quality.native_queue(ranked,deadline,ranked_hints)
            if queue is not None:
                if isinstance(accept,GoalAdmission):
                    queue.set_goal(accept.native)
                supported,selected = graph.circle_grid(queue,ring,masks,circular,width)
                if supported:
                    if selected is None:
                        raise geometry.CircleRetry('No tested grid layout satisfied the required '
                            + 'mirror symmetry and fixed border. A different layout may fit '
                            + 'this outline.')
                    return Patch.from_owned(len(ring),selected)
    points = [Vector(p) for p in graph.rim_points(ring)]
    candidates = (quality.ranked_points(ranked,deadline,ranked_hints) if width is None else
                  iter(((0,width),)))
    for start, width in candidates:
        layout = layouts.grid(points, order[start:]+order[:start], width,
                              lambda: geometry.check_deadline(deadline, 'building grid layout'))
        layout = replace(layout, faces=prefix+layout.faces)
        if not invariant(layout, masks, MIRROR_DISTANCE, deadline):
            continue
        result = circularize(graph, ring, layout, deadline) if circular else layout
        if (invariant(result,masks,MIRROR_DISTANCE,deadline)
                and (rate(result) is not None if rate is not None else
                     accept is None or accept(result))):
            return result
    raise geometry.CircleRetry('No tested grid layout satisfied the required mirror symmetry '
                               + 'and fixed border. A different layout may fit this outline.')
