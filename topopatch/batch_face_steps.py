# SPDX-License-Identifier: CC0-1.0
"""Resolve face-stepped guides through existing edges without cutting source faces."""
from collections.abc import Callable
from dataclasses import dataclass
import numpy as np
from .batch_data import MeshData
from .batch_arrays import Integers,integer_list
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
         maps: tuple[tuple[int,Integers],...] = ()) -> Plan:
    """Use the existing-edge route; a face step is never permission to divide a quad.

    Python Code Only; the Rust helper routes face steps inside its fill call."""
    geometry.check_deadline(deadline, 'routing the face-stepped border')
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
            raise geometry.CircleRetry('Hidden geometry touches the selected path. Reveal the neighboring faces with Alt+H.')
        junctions={v for edge in integer_list(edges) if len(data.edge_faces.at(edge))>2
                   for v in boundary.ends(data,edge)}
        if junctions:
            raise geometry.PatchProblem.from_indices('More than two faces meet at an edge next to the '
                + 'selected path. Show Problem Vertices selects its ends.',junctions)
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
