"""Compare completed results independently of the heuristic ordering used to explore states."""
from dataclasses import dataclass, replace
from math import isfinite
from types import MappingProxyType
import numpy as np
from mathutils import Vector
from .batch_trials import Layout
from . import adaptive_grid as grid
from . import batch_region_input as region_input
from . import adaptive_input
from . import mesh_snapshot
from .batch_arrays import Floats, frozen
from .batch_data import MeshData, integer_list
from .batch_regions import Selection
from . import adaptive_topology as topology
from .quad_search import Shape, shape, layout_rank
from .analysis_engine import current_engine, using_native
from . import batch_boundary as boundary
from . import geometry
from .publication import Publication


@dataclass(frozen=True)
class ResultQuality:
    worst_cell: float
    worst_bend: float
    considered: int
    exits: int
    poles: int
    mean_cell: float
    mean_bend: float
    mean_winding: float
    worst_winding: float
    path_cost: float

    grid_cost: float | None = None

    def rank(self) -> tuple[float, ...]:
        if self.grid_cost is not None:
            return (self.grid_cost,)
        return layout_rank(Shape(self.mean_cell, self.worst_cell, 0.),
                           topology.FlowScore(self.considered, self.exits, self.worst_bend,
                                              self.mean_bend, self.mean_winding,
                                              self.worst_winding, self.poles, self.path_cost))

    def improves(self, previous: 'ResultQuality') -> bool:
        """Require a meaningful balanced gain rather than dominance in every metric."""
        if (self.grid_cost is None) != (previous.grid_cost is None):
            return False
        current, old = self.rank()[0], previous.rank()[0]
        return isfinite(current) and current < old-1e-5*max(1., abs(old))


def measure_plan(data: MeshData, positions: Floats, faces: tuple[int, ...]) -> ResultQuality:
    """Score only the planned patches and their incident neighborhood before publication."""
    source = data.source
    chosen = set(faces)
    if not chosen or any(not 0 <= row < len(source.face_offsets)-1 for row in chosen):
        raise ValueError('No valid completed patch is available for quality comparison')
    native = native_quality(data,positions,sorted(chosen))
    if native is not None:
        return native
    data.index()
    patch_vertices = {v for face in chosen for v in integer_list(data.corners(face))}
    nearby_faces = sorted(
        { f for v in patch_vertices for f in integer_list(data.vertex_faces.at(v))})
    nearby_edges = sorted({e for v in patch_vertices for e in integer_list(data.vertex_edges.at(v))}
                          | {e for f in nearby_faces for e in integer_list(data.face_edges(f))})
    vertices = sorted({source.edges.item(e, axis) for e in nearby_edges for axis in range(2)}
                      | {v for f in nearby_faces for v in integer_list(data.corners(f))})
    rows = {v: i for i, v in enumerate(vertices)}
    edge_rows = {e: i for i, e in enumerate(nearby_edges)}
    offsets = np.zeros(len(nearby_faces)+1, dtype=np.int32)
    offsets[1:] = np.cumsum([len(data.corners(f)) for f in nearby_faces])
    flags = {name: frozen(values[vertices if name.endswith('_vert') else nearby_edges
                                 if name.endswith('_edge') else nearby_faces])
             for name, values in source.flags.items()}
    flags['.select_poly'] = frozen(np.array([f in chosen for f in nearby_faces], dtype=np.bool_))
    snapshot = mesh_snapshot.Snapshot(source.source_uid, frozen(positions[vertices]),
        frozen(np.array(
            [[rows[source.edges.item(e, axis)] for axis in range(2)] for e in nearby_edges],
            dtype=np.int32).reshape(-1, 2)), frozen(offsets),
        frozen(np.array([rows[v] for f in nearby_faces for v in integer_list(data.corners(f))],
                        dtype=np.int32)), MappingProxyType(flags), (), (),
        frozen(np.array(
            [edge_rows[e] for f in nearby_faces for e in integer_list(data.face_edges(f))],
            dtype=np.int32)))
    return measure_data(MeshData(snapshot))


def native_quality(data: MeshData, positions: Floats, faces: list[int]) -> ResultQuality | None:
    """Score retained components; complex local source domains remain entirely native."""
    engine = current_engine() if using_native() else None
    if engine is None or not faces:
        return None
    if positions.shape != data.source.positions.shape:
        raise ValueError('Planned quality coordinates do not match the source topology')
    if (positions is not data.source.positions
            and not np.array_equal(positions,data.source.positions)):
        data = data.positioned(positions)
    with geometry.native_call('measuring the completed result', refusal=boundary.native_refusal):
        context = data.native_regions()
        assert context is not None
        return ResultQuality(*context.quality(faces,None))


def measure_data(data: MeshData) -> ResultQuality:
    native = native_quality(data, data.source.positions,
                            mesh_snapshot.selected_rows(data.source,'poly'))
    if native is not None:
        return native
    data.index()
    cells: list[float] = []
    bends: list[float] = []
    windings: list[float] = []
    mean_cells: list[float] = []
    mean_bends: list[float] = []
    mean_windings: list[float] = []
    path_costs: list[tuple[int, float]] = []
    considered = exits = poles = 0
    selection = Selection(data)
    bands = region_input.bands(selection, None)
    regions = (tuple((tuple(v for rim in rings for v in rim), faces) for rings, faces in bands)
               if bands is not None else region_input.regions(selection, None, allow_holes=True))
    for component, (ring, faces) in enumerate(regions):
        vertices = [*ring,
                    *sorted( {v for f in faces for v in integer_list(data.corners(f))} -set(ring))]
        indices = {v: i for i, v in enumerate(vertices)}
        positions = data.source.positions
        candidate = topology.Patch(len(ring), tuple((
            positions.item(v, 0), positions.item(v, 1),
            positions.item(v, 2)) for v in vertices), tuple(
                tuple( indices[v] for v in integer_list(data.corners(f))) for f in sorted(faces)))
        removed = {e for f in faces for e in integer_list(data.face_edges(f))
                   if all(other in faces for other in integer_list(data.edge_faces.at(e)))}
        graph = adaptive_input.Graph.from_data(data, ring, None).prepared(len(ring), set(faces),
                                                                          removed, set(), {})
        if bands is None:
            outside = graph.boundary(tuple(range(len(ring))), None).outside
        else:
            # A band has independent cyclic borders. Concatenating them into one ring
            # invents two edges and misclassifies real seam-adjacent exterior ports.
            rims = bands[component][0]
            barriers = {frozenset((indices[a], indices[b])) for rim in rims
                        for a, b in zip(rim, rim[1:]+rim[:1])}
            count = len(ring)
            def local(v: int) -> int:
                return v if v < count else count-v-1
            edge_keys = {frozenset(edge): key for edge, key in zip(
                graph.edges, graph.edge_keys, strict=True)}
            starts = [(v, other, edge_keys[frozenset((v, other))]) for v in range(count)
                      for other in graph.disk[v] if frozenset((v, other)) not in barriers]
            starts.sort(key=lambda row: (row[0], row[2]))
            outside = topology.Outside(
                {local(v): point for v, point in enumerate(graph.points) if v >= count},
                tuple(tuple(local(v) for v in face) for face in graph.faces
                      if any(v < count for v in face)),
                tuple(topology.Port(local(v), local(other)) for v, other, _ in starts))
        if all(len(face) == 4 for face in candidate.faces):
            flow, _, corners = grid.guided_scores([candidate], outside, None)[0]
        else:
            flow, corners = topology.evaluate(candidate, outside), shape(candidate)
        cells.append(corners.worst)
        bends.append(flow.worst_bend)
        windings.append(flow.worst_winding)
        mean_cells.append(corners.mean)
        mean_bends.append(flow.mean_bend)
        mean_windings.append(flow.mean_winding)
        path_costs.append((flow.considered, flow.path_cost))
        considered += flow.considered
        exits += flow.exits
        poles += flow.poles
    if len(cells) == 0:
        raise ValueError('No completed patch is available for quality comparison')
    return ResultQuality(max(cells), max(bends), considered, exits, poles,
                         sum(mean_cells)/len(mean_cells), sum(mean_bends)/len(mean_bends),
                         sum(mean_windings)/len(mean_windings), max(windings),
                         sum(count*cost for count, cost in path_costs)/max(1, considered))


def grid_quality(quality: ResultQuality, data: MeshData, positions: Floats,
                 faces: tuple[int, ...]) -> ResultQuality:
    """Use Grid construction's physical score for same-settings Grid acceptance.

    Score components independently so disconnected patches do not invent a shared
    rim or density target. Other operation families retain their existing policy.
    """
    selected = set(faces)
    flags = dict(data.source.flags)
    selected_flags = np.zeros(len(data.source.face_offsets)-1,dtype=np.bool_)
    selected_flags[np.asarray(faces,dtype=np.intp)] = True
    flags['.select_poly'] = frozen(selected_flags)
    data = MeshData(replace(data.source, flags=MappingProxyType(flags)))
    data.index()
    selection = Selection(data)
    bands = region_input.bands(selection, None)
    if bands is not None:
        return quality  # Grid has one rim; preserve the existing annular policy.
    regions = region_input.regions(selection, None, allow_holes=True)
    components = [(list(ring), sorted(set(chosen) & selected)) for ring, chosen in regions]
    return _grid_quality(quality, data, positions, components)


def publication_grid_quality(quality: ResultQuality, publication: Publication) -> ResultQuality:
    phase = publication.phase
    components = [
        ([phase.vertex_rows.item(v) for v in record.ring], list(faces))
        for record, faces, chosen in zip(publication.records, phase.created_faces,
                                         publication.selected, strict=True) if chosen]
    return _grid_quality(quality, phase.data, publication.snapshot.positions, components)


def _grid_quality(quality: ResultQuality, data: MeshData, positions: Floats,
                  components: list[tuple[list[int], list[int]]]) -> ResultQuality:
    components = [(ring, faces) for ring, faces in components if faces]
    if not components:
        raise ValueError('No completed Grid patch is available for quality comparison')
    native = data.native_regions() if positions is data.source.positions else None
    if native is not None:
        return replace(quality, grid_cost=native.grid_quality(components)+quality.path_cost)
    scores: list[float] = []
    for ring, chosen in components:
        vertices = [*ring, *sorted({v for face in chosen
                                  for v in integer_list(data.corners(face))}-set(ring))]
        rows = {v: i for i, v in enumerate(vertices)}
        layout = Layout(len(ring), [Vector((positions.item(v, 0), positions.item(v, 1),
                                          positions.item(v, 2))) for v in vertices],
                        [tuple(rows[v] for v in integer_list(data.corners(face))) for face in chosen])
        scores.append(layout.score())
    return replace(quality, grid_cost=sum(scores)/len(scores)+quality.path_cost)
