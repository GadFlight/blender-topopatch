# SPDX-License-Identifier: CC0-1.0
"""Owned Grid and Concentric composition over acquired neighborhood connectivity."""
from dataclasses import replace
from collections.abc import Callable
from itertools import islice
from types import MappingProxyType
from typing import Literal
import numpy as np
from mathutils import Vector
from . import candidate_audit, fill_score, fill_refinement, surface
from .batch_arrays import frozen, integer_list
from .batch_data import MeshData
from .adaptive_topology import Patch, template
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

type Interior = Literal['GRID', 'CONCENTRIC', 'CONCENTRIC_GRID']


def repair(graph: adaptive_input.Graph, ring: tuple[int, ...], normal: Vector, mode: Interior,
           deadline: float | None, *, allow_tris: bool = False, masks: tuple[int, ...] = (),
           accept: Callable[[Patch], bool] | None = None,
           grid_exhausted: bool = False, reference: int | None = None,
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
                                      loops=1,reference=reference)
                if invariant(one_ring,masks,MIRROR_DISTANCE,deadline) and (accept is None or accept(one_ring)):
                    return one_ring,False
            except geometry.CircleRetry:
                pass
        try:
            layout = patch(graph, ring, normal, choice, deadline, masks=masks, accept=accept)
            if choice != 'CONCENTRIC' and layout.triangle_count > triangle_limit:
                continue
            if (not invariant(layout, masks, MIRROR_DISTANCE, deadline)
                    or accept is not None and not accept(layout)):
                continue
            points = [Vector(p) for p in layout.points]
            if layout.faces and all(trials.valid([points[i] for i in face],normal,deadline)
                                    for face in layout.faces):
                return layout, index > 0 or grid_exhausted or auto_grid_rings_exhausted or single_ring_first
        except geometry.CircleRetry:
            pass
    raise geometry.PatchProblem.from_indices(
        'No tested layout met the required symmetry, face checks and triangle limit at '
        + 'the fixed border.',
        {graph.vertex_keys[i] for i in ring if graph.vertex_keys[i] >= 0})



def require_grid_parity(count: int, allow_tris: bool) -> None:
    if count % 2 and not allow_tris:
        raise geometry.CircleRetry(f'The border has {count} edges. An all-quad fill needs an even count. '
                                   + 'Enable Allow Tris or select an even border.')



def combine(outer: Patch, core: tuple[int, ...], fill: Patch) -> Patch:
    rows = core+tuple(range(len(outer.points), len(outer.points)+len(fill.points)-len(core)))
    return Patch(outer.boundary, outer.points+fill.points[len(core):],
                 outer.faces+tuple(tuple(rows[v] for v in face) for face in fill.faces))


def circle(graph: adaptive_input.Graph, ring: tuple[int, ...], mode: Interior,
           deadline: float | None, hints: quality.GridHints | None = None, *,
           masks: tuple[int, ...] = (), accept: Callable[[Patch], bool] | None = None,
           rim_normal: Vector | None = None) -> Patch:
    if mode == 'CONCENTRIC':
        normal = graph.rim_frame(ring)[1] if rim_normal is None else rim_normal
        return concentric_layout.fitted(graph.rim_points(ring),
                                        (normal.x,normal.y,normal.z),deadline,accept)
    if hints is None:
        hints = quality.graph_hints(graph,ring)
    if mode == 'GRID':
        return circle_grid(graph, ring, deadline, hints, masks=masks, accept=accept)
    normal = graph.rim_frame(ring)[1] if rim_normal is None else rim_normal
    boundary = graph.rim_points(ring)
    layout, core = concentric_layout.layout(boundary,
                                            (normal.x, normal.y, normal.z),
                                            mode == 'CONCENTRIC_GRID', deadline)
    if mode == 'CONCENTRIC_GRID':
        outer = layout
        inner_accept: Callable[[Patch], bool] | None = (
            None if accept is None else lambda fill: accept(combine(outer, core, fill)))
        built, rows = append(graph, ring, layout)
        layout = combine(layout, core,
            circle_grid(built, tuple(rows[i] for i in core), deadline, hints, masks=masks,
                        accept=inner_accept))
    return layout


def patch(graph: adaptive_input.Graph, ring: tuple[int, ...], normal: Vector, mode: Interior,
          deadline: float | None, hints: quality.GridHints | None = None, *,
          masks: tuple[int, ...] = (), accept: Callable[[Patch], bool] | None = None) -> Patch:
    if mode == 'GRID' and clipped_grid.infer_fans(
            graph.boundary(ring, deadline).fans, [Vector(p) for p in graph.rim_points(ring)], deadline) is not None:
        return grid(graph, ring, normal, deadline, hints, masks=masks, accept=accept)
    circular,rim_normal = graph.rim_frame(ring)
    if circular:
        return circle(graph, ring, mode, deadline, hints, masks=masks, accept=accept,
                      rim_normal=rim_normal)
    if mode == 'GRID':
        return grid(graph, ring, normal, deadline, hints, masks=masks, accept=accept)
    return concentric(graph, ring, normal, mode == 'CONCENTRIC_GRID', deadline, hints, masks=masks,
                      accept=accept)


def concentric(graph: adaptive_input.Graph, ring: tuple[int, ...], normal: Vector, mixed: bool,
               deadline: float | None, hints: quality.GridHints | None = None, *,
               masks: tuple[int, ...] = (), accept: Callable[[Patch], bool] | None = None,
               loops: int = -1, reference: int | None = None) -> Patch:
    """A Concentric or Concentric Grid fill, with exactly `loops` rings when not negative."""
    if hints is None:
        hints = quality.graph_hints(graph, ring)
    if loops >= 0:
        boundary = graph.rim_points(ring)
        def admitted(candidate: Patch) -> bool:
            return (invariant(candidate,masks,MIRROR_DISTANCE,deadline)
                    and (accept is None or accept(candidate)))
        def ranked() -> list[tuple[int,int]]:
            """Grids to try on the innermost ring, best first."""
            rim = quality.Rim.from_ring(graph,ring)
            pairs = list(islice(quality.ranked_points(rim,deadline,hints,relax=bool(masks)),32))
            if reference is not None and 0 < reference <= len(ring):
                # Include rectangles near the source resolution before the ranked shapes.
                half = len(ring)//2
                cells = reference
                width = min(range(1,half),key=lambda w:abs(w*(half-w)-cells))
                preferred = [(i,width) for i in range(len(ring))
                             if all(quality.continues(pair,i,width,len(ring))
                                    for pair in hints.symmetric)]
                pairs = list(dict.fromkeys(preferred+list(pairs)))
            return pairs
        if not mixed:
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
            return grid(graph,ring,normal,deadline,hints,masks=masks,accept=accept)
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
        built, rows = append(graph, ring, layout)
        layout = combine(layout, tuple(core),
            grid(built, tuple(rows[i] for i in core), normal, deadline, hints, masks=masks,
                 accept=inner_accept))
    return layout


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


def append(graph: adaptive_input.Graph, ring: tuple[int, ...],
           layout: Patch) -> tuple[adaptive_input.Graph, tuple[int, ...]]:
    """Install a local layout in owned connectivity; return its local-to-graph rows."""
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
         masks: tuple[int, ...] = (), accept: Callable[[Patch], bool] | None = None) -> Patch:
    if hints is None:
        hints = quality.graph_hints(graph, ring)
    fans = graph.boundary(ring, deadline).fans
    boundary = graph.rim_points(ring)
    graph,order,prefix,hints = grid_border(graph,ring,normal,hints)
    if len(order) < 4:
        return Patch(len(ring), boundary, tuple(prefix))
    rim = quality.Rim.from_ring(graph,tuple(ring[i] for i in order))
    points = [Vector(p) for p in boundary]
    clipped = clipped_grid.infer_fans(fans, [points[i] for i in order], deadline)
    best: tuple[float, int, int] | None = None
    winner: Patch | None = None

    def rated(layout: Patch, base: float, continuity: float, start: int=0, width: int=0
              ) -> tuple[tuple[float,int,int],Patch]:
        order=(base+continuity,start,width)
        parameters=candidate_audit.Parameters(surface.surface_tolerance.get(),
                                                fill_score.surface_fit_weight.get(),None)
        item=candidate_audit.assess("simple grid",layout.boundary,layout.points,layout.faces,
            parameters,(("base",base),("extra",continuity),("total",order[0])),order)
        return order,layout.assessed(item)

    # False records an early refusal that skipped attempt accounting; replay that control flow.
    visited: dict[tuple[int,int],bool] = {}
    cache = accept is None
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
                        and (accept is None or accept(fitted))):
                    candidate,proposal=rated(fitted,trial.score(),
                        quality.continuity_cost(hints,start,width,len(order)),start,width)
                    if best is None or candidate < best:
                        best,winner=candidate,proposal
                if cache:
                    visited[key] = True
            elif not visited[key]:
                continue
            if winner is not None and fill_refinement.finished():
                return winner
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
                and (accept is None or accept(fitted))):
            candidate,proposal=rated(fitted,trial.score(),clipped.continuity_cost(hints))
            if best is None or candidate[0]<=best[0]:
                winner=proposal
    if winner is None:
        raise geometry.CircleRetry('The grid layouts tried here overlap or collapse near the '
            + 'fixed border. Topopatch needs a different interior layout to fill this outline.')
    return winner


def circle_grid(graph: adaptive_input.Graph, ring: tuple[int, ...], deadline: float | None,
                hints: quality.GridHints | None = None, width: int | None = None, *,
                circular: bool = True, masks: tuple[int, ...] = (),
                accept: Callable[[Patch], bool] | None = None) -> Patch:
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
    ranked = quality.Rim.from_ring(graph,tuple(ring[i] for i in order))
    ranked_hints = hints if hints is not None else quality.point_hints(ranked.points)
    # Prefix triangles were needed for ranking only; append the complete layout once.
    if prefix:
        graph = original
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
        if invariant(result,masks,MIRROR_DISTANCE,deadline) and (accept is None or accept(result)):
            return result
    raise geometry.CircleRetry('No tested grid layout satisfied the required mirror symmetry '
                               + 'and fixed border. A different layout may fit this outline.')
