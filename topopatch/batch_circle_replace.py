# SPDX-License-Identifier: CC0-1.0
"""Concentric Circle replacement plans from owned geometry and captured donor attributes."""
from dataclasses import dataclass, replace
import numpy as np
from mathutils import Vector
from .batch_data import MeshData, integer_list
from .analysis_engine import (failure_details, NativeCircleFinished, NativeExpansion,
                              NativeFinish, current_engine, using_native)
from .batch_constraints import Constraints, PhaseConstraints
from .batch_diffusion import Context as Diffusion
from .attributes import FacePhase
from .exact_patch import (ExactPatch, Resolution, circle_request, native_circle, selected_patch,
                          take_patch, verify_area)
from .patch_application import Region
from .adaptive_topology import Patch
from .surface import DomeGuide, GoalShape, ProjectionStatus, SurfaceGuide
from . import batch_boundary as boundary
from . import batch_region_input as regions
from . import adaptive_input
from . import batch_construction as construction
from . import batch_circle_fill as circle_fill
from . import batch_circle_repair as circle_repair
from . import batch_adapt as adapt
from . import batch_splice as splice
from . import batch_border as border
from . import physical_relax
from . import batch_clone as clone
from . import geometry
from . import batch_area as area


@dataclass
class Plan:
    records: list[Region]
    selected: list[bool]
    positions: dict[int, Vector]
    seed: tuple[int, int, int]  # Local canonical vertex, adjacent vertex and face for history.
    phase: splice.Phase | None = None
    # The Rust helper's finishing stage of the replaced circle (`region_finish.rs`).
    finish: NativeFinish | None = None

    def free(self) -> None:
        for record in self.records:
            record.free()
        self.phase = None


def bind_finished(data: MeshData, attributes: FacePhase, records: list[Region], selected: list[bool],
                  finished: NativeCircleFinished, relaxed: bool, status: ProjectionStatus
                  ) -> Plan:
    """Materialize accepted layouts solely for attribute binding and publication."""
    result = records[0]
    def exported(native: NativeExpansion) -> Patch:
        points,faces = native.geometry()
        return Patch.from_geometry(len(result.ring), points, faces)
    result.layout = exported(finished.base())
    if relaxed:
        result.relaxed = exported(finished.layout())
    initial = {v:Vector(p) for v,p in finished.initial()}
    for ring,layout,faces,edges,vertices,counts,donors,donor_vertices,chosen in finished.copies():
        copied = exported(layout)
        captured = attributes.donor(tuple(donors))
        record = Region(tuple(ring),tuple(faces),tuple(edges),tuple(vertices),tuple(counts),{},
                        layout=copied,donor=captured)
        records.append(record)
        selected.append(chosen)
        if initial:
            captured.reposition(donor_vertices,initial)
    engine = current_engine()
    assert engine is not None
    phase = splice.bind_native(data,finished.phase(),engine)
    status.triangles = finished.triangles
    return Plan(records,selected,initial,finished.seed,phase)


def retained(data: MeshData, mode: construction.Interior,
             attributes: FacePhase, surrounding_layers: int, goal: GoalShape,
             status: ProjectionStatus, constraints: Constraints | None, relax: bool,
             allow_tris: bool, deadline: float | None, resolution: Resolution | None,
             finish: dict[str, object] | None) -> Plan:
    """Finish a Concentric Circle in one Rust helper call, resolving the patch from the
    selection; `resolution` receives the patch it resolved. `finish` asks the call to
    finish the published circle as well."""
    engine = current_engine()
    context = data.native_regions(deadline)
    assert engine is not None and context is not None
    circled = native_circle(context, circle_request(
        mode, goal, constrained=constraints is not None, replacement=True,
        relax=relax, layers=surrounding_layers, allow_tris=allow_tris, finish=finish),
        () if constraints is None else constraints.native_maps(), deadline)
    patch = take_patch(circled, resolution)
    try:
        if circled.failure is not None:
            raise circled.failure
        finished = circled.finished
        assert finished is not None
    except TimeoutError as error:
        raise geometry.CalculationLimit('finishing the circle') from error
    except (engine.ReflectionError,engine.SolveError) as error:
        details = failure_details(error)
        diagnostic = details.repair_phase
        planner = adapt.Planner(data,Diffusion(),source_constraints=constraints)
        if diagnostic is not None:
            phase,excluded = diagnostic
            captured = splice.bind_native(data,phase,engine)
            rim = {captured.vertex_rows.item(v) for v in patch.ring_indices}
            reflected = (None if constraints is None or not constraints.maps else
                         PhaseConstraints(constraints,captured,excluded,rim,deadline))
            planner = adapt.Planner(captured.data,Diffusion(),phase_constraints=reflected)
        previous = details.projection_status
        if previous is not None:
            status.missed,status.outside = previous
            status.projection_started |= details.projection_started
        circle_repair.failure(error,planner,details)
    metadata = finished.source_record()
    assert metadata is not None
    ring,faces,edges,vertices,counts = metadata
    record = Region(tuple(ring),tuple(faces),tuple(edges),tuple(vertices),tuple(counts),{},
                    donor=attributes.donor(tuple(faces)))
    records = [record]
    try:
        result = bind_finished(data,attributes,records,[True],finished,relax,status)
    except BaseException:
        for item in records:
            item.free()
        raise
    status.missed,status.outside = finished.missed,finished.outside
    status.projection_started |= finished.started
    result.finish = circled.finish
    return result


def plan(data: MeshData, patch: ExactPatch | None, mode: construction.Interior,
         attributes: FacePhase, surrounding_layers: int, goal: GoalShape,
         status: ProjectionStatus, constraints: Constraints | None, relax_interior: bool,
         deadline: float | None, *, allow_tris: bool = False,
         resolution: Resolution | None = None, finish: dict[str, object] | None = None) -> Plan:
    """Complete geometry, repair, reflected layouts and finishing before publication.

    Only pure Concentric's central fan is exempt from the Allow Tris limit; a grid core on an
    odd ring needs one triangle and is refused unless Allow Tris permits it. With the Rust
    helper `patch` is always None and is resolved in the same call (`resolution` receives it), and
    `finish` finishes the published circle there (`Plan.finish`).
    """
    geometry.check_deadline(deadline, 'preparing the circle replacement')
    if using_native():
        assert patch is None, 'With the Rust helper the circle call resolves its own patch'
        return retained(data,mode,attributes,surrounding_layers,goal,
                        status,constraints,relax_interior,allow_tris,deadline,resolution,finish)
    if patch is None:
        patch = selected_patch(data, () if constraints is None else constraints.maps,
                               deadline=deadline, replacement=True)
        if resolution is not None:
            resolution.patch = patch
    data.index()
    source = data.source
    ring, faces = list(patch.ring_indices), set(patch.face_indices)
    facts = boundary.Facts.capture(data, faces)
    edges = boundary.ring_edges(data, ring, facts.boundary)
    interior = facts.vertices-set(ring)
    if (any(source.flags['.hide_vert'].item(v) for v in facts.vertices)
            or any(source.flags['.hide_poly'].item(f) for f in faces)
            or any(source.flags['.hide_edge'].item(e) for e in facts.edges)):
        raise geometry.CircleRetry('The replacement would change hidden geometry. Reveal it '
            + 'with Alt+H if those faces should be included; the hidden state was preserved.')
    attached = {
        v for v in interior if any( f not in faces for f in integer_list(data.vertex_faces.at(v)))}
    if attached:
        raise geometry.PatchProblem.from_indices('Vertices inside the circle also belong to '
            + 'faces outside it. Replacing those vertices would tear the other surface.', attached)
    if any(f not in faces for e in facts.edges-edges for f in integer_list(data.edge_faces.at(e))):
        raise geometry.CircleRetry('Edges inside the circle also belong to faces outside it. '
            + 'Replacing them would remove part of the other surface.')
    wires = {v for v in interior if any(
        len(data.edge_faces.at(e)) == 0 for e in integer_list(data.vertex_edges.at(v)))}
    if wires:
        raise geometry.PatchProblem.from_indices('Loose edges with no faces attach inside the '
            + 'circle. Replacing their attachment vertices would delete those edges too.', wires)
    first = next(e for e in edges if set(boundary.ends(data, e)) == set(ring[:2]))
    if not boundary.winds_with(data, ring, faces, first):
        ring = [ring[0], *ring[:0:-1]]
    maps = () if constraints is None else constraints.maps
    images = regions.images(data, ((tuple(ring), frozenset(faces)),), maps, deadline, replacement=True)
    masks = tuple(image.mask for image in images if image.mask and set(image.ring) == set(ring))
    targets = {v: patch.targets[v].copy() for v in ring}
    center = sum(targets.values(), Vector())/len(targets)
    seed = data.point(patch.seed)
    guide = ((DomeGuide.capture(targets, seed) if goal == 'DOME' else
              SurfaceGuide.from_source(
                  source, tuple(faces), list(targets.values()), 1.)) if goal != 'FLAT'
             else None)
    result = Region(tuple(ring), tuple(sorted(faces)), tuple(sorted(facts.edges-edges)),
                    tuple(sorted(interior)), tuple((e, len(data.edge_faces.at(e))) for e in edges),
                    {}, donor=attributes.donor(tuple(sorted(faces))))
    records, selected = [result], [True]
    if mode == 'CONCENTRIC_GRID':
        construction.require_grid_parity(len(ring), allow_tris)
    try:
        graph = adaptive_input.Graph.from_data(data, tuple(ring), deadline).prepared(
            len(ring), faces, set(result.edges), set(result.vertices),
            {v: (p.x, p.y, p.z) for v, p in targets.items()})
        flat = construction.circle(graph,tuple(range(len(ring))),mode,deadline,None)
        triangles = sum(len(face)==3 for face in flat.faces)
        if mode != 'CONCENTRIC' and triangles > (
            len(ring) % 2 if allow_tris else 0):
            raise geometry.CircleRetry(
                f'This circle has {len(ring)} boundary vertices. An odd boundary needs one '
                + 'triangle in the grid core. Choose Tris in Allowances, use Replace Concentric, '
                + 'or select an even boundary.')
        shaped = circle_fill.project(flat,guide,1.,status,masks,deadline,
                                     (patch.center,patch.area))
        phase = splice.compose(data,(splice.Edit(result.ring,result.faces,result.edges,
                                                 result.vertices,flat),))
        rim = tuple(phase.vertex_rows.item(v) for v in ring)
        phase = replace(phase,data=circle_fill.positioned(phase.data,
            {row:data.point(v) for row,v
             in zip(rim,ring,strict=True)}))
        rows = rim+phase.created_vertices[0]
        diffusion = Diffusion(positions=phase.data.source.positions,
                              source_edges=phase.data.source.edges)
        excluded = {v for image in images for f in image.faces
                    for v in integer_list(data.corners(f)) if v not in image.ring}
        reflected = (None if constraints is None or not constraints.maps else
                     PhaseConstraints(constraints, phase, excluded, set(rim), deadline))
        planner = adapt.Planner(phase.data, diffusion,
                                projection=None if reflected is None else reflected.capture,
                                phase_constraints=reflected)
        repaired = circle_fill.repair(planner,rim,phase.created_faces[0],flat,shaped,rows,phase.originals,
                                      deadline)
        polygons = flat.faces
        positions = repaired.positions
        if surrounding_layers > 0:
            phase = replace(phase, data=circle_fill.positioned(phase.data, positions))
            captured = border.capture(phase.data, phase.created_faces[0],
                                      surrounding_layers+repaired.surrounding_layers, False,
                                      deadline, unchanged_invalid=frozenset())
            if reflected is not None:
                reflected.phase = phase
                captured.phase(reflected,set(rows),deadline)
            positions.update(captured.plan(deadline, guide is not None))
        completed = Patch(len(ring),
                          tuple( (positions[v].x, positions[v].y, positions[v].z) for v in rows),
                          polygons)
        normal = (guide.normal if guide is not None else
                  (Vector(completed.points[1])-Vector(completed.points[0])).cross(
                      Vector(completed.points[2])-Vector(completed.points[1])).normalized())
        result.layout = circle_fill.diagonals(completed, normal)
        if relax_interior:
            result.relaxed = physical_relax.smooth(result.layout, masks, deadline)
        initial = {old: p for row, p in positions.items()
            if (old := phase.originals.item(row)) >= 0 and old not in excluded
            and (data.point(old)-p).length > 1e-10}
        if constraints is not None:
            constraints.project(initial, strict=True)
            layout = result.relaxed if result.relaxed is not None else result.layout
            updated = tuple((p.x, p.y, p.z) for v in ring for p in
                (initial[v] if v in initial else data.point(v),))
            layout = replace(layout, points=updated+layout.points[len(ring):])
            if result.relaxed is not None:
                result.relaxed = layout
            else:
                result.layout = layout
            copies = clone.regions(data, layout, images, attributes.donor, deadline, initial)
            records.extend(record for record, _ in copies)
            selected.extend(chosen for _, chosen in copies)
            edits = tuple(splice.Edit(
                r.ring, r.faces, r.edges, r.vertices,
                r.relaxed if r.relaxed is not None else r.layout) for r in records
                if r.layout is not None)
            final = splice.compose(data, edits, {v: (p.x, p.y, p.z) for v, p in initial.items()})
            changed = [final.vertex_rows.item(v) for v in initial]
            changed.extend(v for row in final.created_vertices for v in row)
            final.data.index()
            affected = integer_list(final.data.affected(np.array(changed, dtype=np.int32)))
            if border.folded(final.data, affected, final.data.source.positions):
                raise geometry.CircleRetry('The attempted mirrored circle folds a face. '
                                          + 'The attempted result was discarded.')
        layout = result.relaxed if result.relaxed is not None else result.layout
        if not relax_interior:
            offsets = np.zeros(len(layout.faces)+1, dtype=np.int32)
            offsets[1:] = np.cumsum([len(f) for f in layout.faces], dtype=np.int32)
            points = np.array(layout.points, dtype=np.float32)
            measured = area.Area(
                points, offsets,
                np.array([v for face in layout.faces for v in face], dtype=np.int32))
            verify_area(measured.measure(points), patch.area)
        status.triangles = sum(len(face) == 3 for record in records
            for current in (record.relaxed if record.relaxed is not None else record.layout,)
            if current is not None for face in current.faces)
        candidates = {v for face in layout.faces for v in face}
        def distance(vertex: int) -> tuple[float, int]:
            offset = Vector(layout.points[vertex])-center
            return ((offset.cross(guide.normal).length_squared if guide is not None else
                     offset.length_squared), vertex)
        seed = min(candidates, key=distance)
        face_row = next(i for i, face in enumerate(layout.faces) if seed in face)
        face = layout.faces[face_row]
        neighbor = face[(face.index(seed)+1) % len(face)]
        return Plan(records, selected, initial, (seed, neighbor, face_row))
    except BaseException:
        for record in records:
            record.free()
        raise
