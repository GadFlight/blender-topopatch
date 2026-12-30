# SPDX-License-Identifier: CC0-1.0
"""Compare completed results independently of the heuristic ordering used to explore states."""
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
import numpy as np
from . import fill_score
from . import batch_region_input as region_input
from . import adaptive_input
from . import mesh_snapshot
from .batch_arrays import Floats, frozen
from .batch_data import MeshData, Surroundings, integer_list
from .batch_regions import Region, Selection
from . import adaptive_topology as topology
from .quad_search import shape


@dataclass(frozen=True)
class ResultQuality:
    worst_cell: float
    considered: int
    exits: int
    helical: int
    """`fill_score.Routing.helical`."""
    poles: int
    mean_cell: float
    path_cost: float
    shape_cost: float
    faces: int
    spread: float
    """`fill_score.Cells.spread`, averaged over the regions by their face counts."""
    score: float | None = None
    """The finished fill's cost against its request (`fill_score.Rank`)."""
    excess: float = 0.
    """How far it misses the Surface Fit Target (`fill_score.Fit.excess`)."""

    def cost(self) -> float:
        """What the edge flow, poles, triangles and face shapes cost."""
        return fill_score.cost(self.path_cost,fill_score.Routing(
            self.considered,self.exits,self.helical,self.poles),self.shape_cost)

    def measures(self, fit: fill_score.Fit, gap: float | None, allowances: int=0) -> fill_score.Measures:
        """The measurements of a completed fill. Its layout search already chose between seam
        crossings and cell depths; completed fills of one request differ in other ways (native
        `Quality::measures`)."""
        return fill_score.Measures(fit=fit,faces=self.faces,quality=self.cost(),spread=self.spread,
                                   shallow=0.,seam=0.,allowances=allowances,gap=gap)

    def improves(self, previous: 'ResultQuality') -> bool:
        """Prefer the smaller miss of the Surface Fit Target, then require a meaningful balanced
        gain rather than dominance in every metric."""
        if self.score is None or previous.score is None:
            return False
        if abs(gained:=previous.excess-self.excess)>1e-6:
            return gained>0.
        return isfinite(self.score) and self.score < previous.score-1e-5*max(1., abs(previous.score))


def measure_plan(data: MeshData, positions: Floats, faces: tuple[int, ...]) -> ResultQuality:
    """Score only the planned patches and their incident neighborhood before publication."""
    source = data.source
    chosen = set(faces)
    if not chosen or any(not 0 <= row < len(source.face_offsets)-1 for row in chosen):
        raise ValueError('No valid completed patch is available for quality comparison')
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
    # A mirrored patch can have no selected source edges. Resolve the entire scored set.
    patch_edges = {e for f in chosen for e in integer_list(data.face_edges(f))}
    flags['.select_edge'] = frozen(np.array([e in patch_edges for e in nearby_edges], dtype=np.bool_))
    flags['.select_poly'] = frozen(np.array([f in chosen for f in nearby_faces], dtype=np.bool_))
    snapshot = mesh_snapshot.Snapshot(source.source_uid, frozen(positions[vertices]),
        frozen(np.array(
            [[rows[source.edges.item(e, axis)] for axis in range(2)] for e in nearby_edges],
            dtype=np.int32).reshape(-1, 2)), frozen(offsets),
        frozen(np.array([rows[v] for f in nearby_faces for v in integer_list(data.corners(f))],
                        dtype=np.int32)), MappingProxyType(flags),
        frozen(np.array(
            [edge_rows[e] for f in nearby_faces for e in integer_list(data.face_edges(f))],
            dtype=np.int32)))
    cutout = MeshData(snapshot)
    cutout.surroundings = Surroundings(data,tuple(vertices))
    return measure_data(cutout)


def band_exterior(data: MeshData, rims: tuple[tuple[int,...],...], faces: set[int],
                  deadline: float | None) -> topology.Outside:
    """Gather ports across the retained borders of a candidate band."""
    ring = tuple(v for rim in rims for v in rim)
    indices = {v:i for i,v in enumerate(ring)}
    removed = {e for f in faces for e in integer_list(data.face_edges(f))
               if all(other in faces for other in integer_list(data.edge_faces.at(e)))}
    graph = adaptive_input.Graph.from_data(data, ring, deadline).prepared(len(ring), set(faces),
                                                                      removed, set(), {})
    # A band has independent cyclic borders. Concatenating them into one ring
    # invents two edges and misclassifies real seam-adjacent exterior ports.
    barriers = {frozenset((indices[a], indices[b])) for rim in rims
                for a, b in zip(rim, rim[1:]+rim[:1])}
    count = len(ring)
    local: list[topology.FlowVertex] = [
        v if v < count else topology.Beyond(point) for v, point in enumerate(graph.points)]
    edge_keys = {frozenset(edge): key for edge, key in zip(
        graph.edges, graph.edge_keys, strict=True)}
    # By border vertex, then in the order of the edges' keys.
    ports = tuple(topology.Port(v, local[other]) for v in range(count)
                  for other in sorted((other for other in graph.disk[v] if frozenset((v, other)) not in barriers),
                                      key=lambda other: edge_keys[frozenset((v, other))]))
    return topology.Outside(
        tuple(tuple(local[v] for v in face) for face in graph.faces
              if any(v < count for v in face)), ports)


def measure_data(data: MeshData) -> ResultQuality:
    data.index()
    cells: list[float] = []
    mean_cells: list[float] = []
    path_costs: list[tuple[int, float]] = []
    shape_cost = spread = 0.
    made = 0
    considered = exits = helical = poles = triangles = 0
    selection = Selection(data)
    bands = region_input.bands(selection, None)
    regions = (tuple(Region(tuple(v for rim in band.rims for v in rim), band.faces) for band in bands)
                if bands is not None else region_input.regions(selection,None,allow_holes=True,
                                                                allow_hidden_border=True,expand=False))
    for component, region in enumerate(regions):
        ring, faces = region.ring, region.faces
        vertices = [*ring,
                    *sorted( {v for f in faces for v in integer_list(data.corners(f))} -set(ring))]
        indices = {v: i for i, v in enumerate(vertices)}
        positions = data.source.positions
        candidate = topology.Patch(len(ring), tuple((
            positions.item(v, 0), positions.item(v, 1),
            positions.item(v, 2)) for v in vertices), tuple(
                tuple( indices[v] for v in integer_list(data.corners(f))) for f in sorted(faces)))
        if bands is None:
            removed = {e for f in faces for e in integer_list(data.face_edges(f))
                       if all(other in faces for other in integer_list(data.edge_faces.at(e)))}
            graph = adaptive_input.Graph.from_data(data, ring, None).prepared(len(ring), set(faces),
                                                                              removed, set(), {})
            outside = graph.outside(tuple(range(len(ring))), None)
        else:
            outside = band_exterior(data,bands[component].rims,set(faces),None)
        flow, corners = topology.evaluate(candidate, outside), shape(candidate)
        shape_costs = flow.cells if flow.cells is not None else fill_score.cells(candidate.points,candidate.faces)
        shape_cost += shape_costs.cost
        made += shape_costs.faces
        spread += shape_costs.faces*shape_costs.spread
        # Only a region with one border can end in a central fan.
        free = fill_score.free_triangles(len(ring)) if bands is None else 0
        triangles += max(0,shape_costs.triangles-free)
        cells.append(corners.worst)
        mean_cells.append(corners.mean)
        path_costs.append((flow.considered, flow.path_cost))
        considered += flow.considered
        exits += flow.exits
        helical += flow.helical
        poles += flow.poles
    if len(cells) == 0:
        raise ValueError('No completed patch is available for quality comparison')
    return ResultQuality(max(cells), considered, exits, helical, poles, sum(mean_cells)/len(mean_cells),
                         sum(count*cost for count, cost in path_costs)/max(1, considered),
                         shape_cost/len(cells)+fill_score.triangle_cost(triangles,0),made,spread/max(1,made))
