# SPDX-License-Identifier: CC0-1.0
"""Private replacement plans for grid, concentric and concentric/grid interiors."""
from typing import Literal, final
import bpy
from . import batch_data
from .batch_arrays import integer_list
from bmesh.types import BMFace, BMesh, BMVert
from mathutils import Vector
from .attributes import FacePhase
from . import recovery_mesh
from .geometry import CircleRetry, check_deadline
from .mesh_utils import add_history
from .exact_patch import ExactPatch, Resolution, selected_patch
from .batch_constraints import Constraints
from . import batch_circle_replace as circle_replace
from . import mesh_snapshot as snapshots
from .publication import Publication
from .analysis_engine import NativeFinish, using_native
from .surface import GoalShape, ProjectionStatus

type Interior = Literal['GRID', 'CONCENTRIC', 'CONCENTRIC_GRID']  # The constructed layouts.


def publish(source: BMesh, live: BMesh) -> None:
    """Replace the live mesh's complete state with the private mesh, including its history.

    Blender's custom-data conversion carries every layer; material slots and object state
    stay in place.
    """
    temporary = bpy.data.meshes.new('Topopatch commit')
    history = [(type(element), element.index) for element in source.select_history]
    try:
        source.to_mesh(temporary)
        live.clear()
        live.from_mesh(temporary)
        live.select_mode = source.select_mode
        for elements in (live.verts, live.edges, live.faces):
            elements.index_update()
            elements.ensure_lookup_table()
        add_history(live, history)
        live.normal_update()
    finally:
        bpy.data.meshes.remove(temporary)


@final
class Replacement:
    """A completed native replacement or an owned coordinate-only publication plan.

    The source binding of a coordinate result is execution-local, never retained. Direct
    callers requesting `mesh` materialize a final native result; operators apply coordinate
    arrays directly and never request that compatibility view.
    """
    _mesh: BMesh | None
    _source: BMesh | None
    new_vertices: list[BMVert]
    _new_faces: list[BMFace]
    _face_indices: tuple[int, ...] | None
    seed_index: int | None
    coordinates: batch_data.CoordinatePlan | None
    selection: tuple[batch_data.Flags, batch_data.Flags, batch_data.Flags] | None
    publication: Publication | None
    # The Rust helper's finishing stage of the published fill (`region_finish.rs`).
    finish: NativeFinish | None
    applied: bool

    def __init__(self, source: BMesh | None) -> None:
        self._mesh = None
        self._source = source
        self.new_vertices = []
        self._new_faces = []
        self._face_indices = None
        self.seed_index = None
        self.coordinates = None
        self.selection = None
        self.publication = None
        self.finish = None
        self.applied = False

    @classmethod
    def topology_plan(cls, source: BMesh | None, publication: Publication) -> 'Replacement':
        result = cls(source)
        result.publication = publication
        return result

    @classmethod
    def coordinate_plan(cls, source: BMesh, positions: dict[int, Vector], *,
                        faces: tuple[int, ...] | None = None,
                        selection: tuple[batch_data.Flags, batch_data.Flags,
                                         batch_data.Flags] | None = None) -> 'Replacement':
        result = cls(source)
        result._face_indices = faces
        result.selection = selection
        result.coordinates = batch_data.CoordinatePlan.from_positions(positions)
        return result

    @property
    def mesh(self) -> BMesh:
        if self._mesh is None:
            if self._source is None:
                assert self.publication is not None
                result = self.publication.source.copy()
            else:
                result = self._source.copy()
            try:
                _ = self.apply(result)
            except BaseException:
                result.free()
                raise
            self._mesh = result
            if self.publication is None:
                result.faces.ensure_lookup_table()
                self._new_faces = ([f for f in result.faces if f.select] if self._face_indices is None
                                   else [result.faces[i] for i in self._face_indices])
        return self._mesh

    @property
    def new_faces(self) -> list[BMFace]:
        if self._mesh is None and not self.applied:
            _ = self.mesh
        return self._new_faces

    def free(self) -> None:
        if self._mesh is not None:
            self._mesh.free()
            self._mesh = None
        self._source = None
        if self.publication is not None:
            self.publication.free()
            self.publication = None

    def apply(self, live: BMesh) -> int | None:
        if self.publication is not None:
            result = self.publication.apply(live)
            self.new_vertices = result.vertices
            self._new_faces = result.faces
            self.seed_index = result.seed
            self.applied = True
        else:
            assert self.coordinates is not None
            live.verts.ensure_lookup_table()
            for index, row in zip(integer_list(self.coordinates.indices),
                                  self.coordinates.positions.tolist(), strict=True):
                live.verts[index].co = Vector(row)
            if self.selection is not None:
                for elements, flags in zip((live.verts, live.edges, live.faces),
                                            self.selection, strict=True):
                    for row, element in enumerate(elements):
                        element.select = flags.item(row)
            live.select_history.validate()
            live.normal_update()
        return self.seed_index


def replacement(bm: BMesh, mode: Interior, surrounding_layers: int = 0,
                goal_shape: GoalShape = 'FLAT',
                *, projection_status: ProjectionStatus,
                patch: ExactPatch | None = None,
                relax_interior: bool = False,
                deadline: float | None = None,
                donor_source: recovery_mesh.MeshState | None = None,
                data: batch_data.MeshData | None = None,
                constraints: Constraints | None = None, allow_tris: bool = False,
                resolution: Resolution | None = None,
                finish: dict[str, object] | None = None) -> Replacement:
    """Complete circular construction and both surrounding passes before native publication.

    With the Rust helper a missing `patch` is resolved in the replacement's own call;
    `resolution` receives it. `finish` asks that call to finish the published circle
    (`Replacement.finish`).
    """
    check_deadline(deadline, 'preparing the circle replacement')
    data = data or (constraints.data if constraints is not None else
                    batch_data.MeshData(snapshots.capture_prepared(bm, 0)))
    if constraints is not None and constraints.data is not data:
        raise ValueError('TopoCircle symmetry does not belong to this input phase')
    if patch is None and not using_native():
        patch = selected_patch(data, () if constraints is None else constraints.maps,
                               deadline=deadline, replacement=True)
        if resolution is not None:
            resolution.patch = patch
    captured = recovery_mesh.MeshState.capture(bm) if donor_source is None else donor_source
    attributes = FacePhase.unchanged(captured, data.source)
    planned: circle_replace.Plan | None = None
    try:
        if captured.shapes:
            raise CircleRetry('This mesh has shape keys, which depend on the existing vertices. '
                + 'Replacing those vertices would lose their alternate shapes. '
                + 'Circularize keeps the vertices and preserves the shape keys.')
        planned = circle_replace.plan(data, patch, mode, attributes, surrounding_layers,
            goal_shape, projection_status, constraints,
            relax_interior, deadline, allow_tris=allow_tris, resolution=resolution, finish=finish)
        check_deadline(deadline, 'publishing the completed circle')
        publication = Publication.create(captured, data, tuple(planned.records), tuple(planned.selected),
            initial=planned.positions, phase=planned.phase, keep_history=True, canonical_only=True)
        vertex, neighbor, face = planned.seed
        record = planned.records[0]
        def mapped(row: int) -> int:
            return (publication.phase.vertex_rows.item(record.ring[row]) if row < len(record.ring)
                    else publication.phase.created_vertices[0][row-len(record.ring)])
        publication.seed = (mapped(vertex), mapped(neighbor),
                            publication.phase.created_faces[0][face])
        finished = planned.finish
        planned = None  # Publication owns the prepared records.
        plan = Replacement.topology_plan(bm, publication)
        plan.finish = finished
        return plan
    finally:
        if planned is not None:
            planned.free()
        attributes.free()
        if donor_source is None:
            captured.free()
