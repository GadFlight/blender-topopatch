"""Resolve face-stepped guides through existing edges without cutting source faces."""
from collections.abc import Callable
from dataclasses import dataclass
import numpy as np
from .geometry_core import remaining_seconds
from .batch_data import MeshData
from .batch_arrays import Integers,integer_list
from .batch_constraints import Constraints
from .analysis_engine import current_engine
from .batch_outward import Reflections
from .batch_regions import Region
from . import batch_region_input as region_input
from . import batch_boundary as boundary
from . import geometry


@dataclass(frozen=True)
class Plan:
    data: MeshData
    regions: tuple[Region, ...]


def plan(data: MeshData, deadline: float | None,
         images: Callable[[int], dict[int, int] | None] | None = None, *,
         maps: tuple[tuple[int,Integers],...] = (), constraints: Constraints | None = None) -> Plan:
    """Use the existing-edge route; a face step is never permission to divide a quad."""
    geometry.check_deadline(deadline, 'routing the face-stepped border')
    native=data.native_regions(deadline)
    if native is not None and images is None:
        engine=current_engine()
        assert engine is not None
        with geometry.native_call('routing the face-stepped border',
                                  refusal=boundary.native_refusal):
            resolved=native.stepped_regions(maps if constraints is None else constraints.native_maps(),
                remaining_seconds(deadline))
        return Plan(data,tuple((tuple(ring),frozenset(faces)) for ring,faces in resolved))
    data.index()
    source = data.source
    selected = np.flatnonzero(source.flags['.select_vert'] & ~source.flags['.hide_vert']).astype(
        np.int32)
    for face in integer_list(data.affected(selected)):
        geometry.check_deadline(deadline, 'checking the face-stepped border')
        vertices, edges = data.corners(face), data.face_edges(face)
        if (source.flags['.hide_poly'].item(face)
                or np.any(source.flags['.hide_vert'][vertices])
                or np.any(source.flags['.hide_edge'][edges])):
            raise geometry.CircleRetry('Hidden geometry touches the face-stepped border. Reveal it first.')
        if any(len(data.edge_faces.at(edge)) > 2 for edge in integer_list(edges)):
            raise geometry.CircleRetry('The face-stepped border touches nonmanifold geometry.')
    if maps:
        reflections=Reflections(maps)
        for vertex in integer_list(selected):
            _=reflections.orbit(vertex)
    if images is not None:
        for vertex in integer_list(selected):
            geometry.check_deadline(deadline, 'checking mirrored face-step corners')
            if images(vertex) is None:
                raise geometry.CircleRetry('A face-step corner has no mirrored counterpart.')
    resolved = tuple((
        tuple( boundary.region_boundary(data, set(faces), allow_holes=True, deadline=deadline)),
        faces)
                     for _, faces in region_input.circle_regions(data, deadline))
    return Plan(data, resolved)
