# SPDX-License-Identifier: CC0-1.0
"""A short-lived Blender acquisition window over a retained, owned operation baseline."""
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import uuid4
import bmesh
from bpy.types import Context, Object
from .batch_data import CoordinatePlan, Flags, Floats, Integers, MeshData, integer_list
from .batch_outward import Patch
from .mesh_utils import edit_mesh
from .geometry import check_deadline
from . import mesh_snapshot
from . import recovery_mesh
from . import symmetry
from . import batch_region_input
from . import batch_selection
from . import batch_regions

from . import batch_path
from . import batch_diffusion
from . import batch_symmetry
from . import batch_manifold
from .batch_repair import Context as RepairContext

if TYPE_CHECKING:
    from .diagnostics import DiagnosticOperator


def capture_core(_obj: Object, context: Context) -> mesh_snapshot.Snapshot:
    """Use bulk Mesh capture when safe; ambiguous intrinsic names need direct extraction."""
    mesh = edit_mesh(context)
    bm = bmesh.from_edit_mesh(mesh)
    return mesh_snapshot.capture_prepared(bm, mesh.session_uid)


@dataclass
class InputState:
    key: tuple[str, bytes]
    mesh: MeshData
    manifold: Flags | None = None
    reflections: tuple[tuple[int, Integers], ...] | None = None
    symmetry_settings: tuple[bool, bool, bool, bool] | None = None
    donors: recovery_mesh.MeshState | None = None
    donors_supported: bool = True
    patch: Patch | None = None
    path_guide: tuple[tuple[int, ...], bool] | None = None
    routing: batch_path.Context | None = None
    diffusion: batch_diffusion.Context | None = None
    regions: batch_regions.Selection | None = None



_retained: InputState | None = None


def retained() -> InputState | None:
    """The input phase kept for reuse by the next adjustment, if any."""
    return _retained


def clear() -> None:
    global _retained
    _retained = None


def discard_other(token: str) -> None:
    if _retained is not None and _retained.key[0] != token:
        clear()


def retained_flags(token: str, baseline: bytes) -> Mapping[str, Flags] | None:
    """The retained input's selection flags for this exact key; the live selection matches
    them while that input phase is current."""
    if _retained is None or _retained.key != (token, baseline):
        return None
    return _retained.mesh.source.flags


def acquire(operator: 'DiagnosticOperator', context: Context) -> 'Acquisition':
    """Consume recovery's capture, or acquire fresh input when identity is unavailable."""
    baseline = operator.input_baseline
    if baseline is None:
        # Unsupported recovery schemas cannot establish reuse across executions.
        baseline = uuid4().bytes
    source = operator.planning_input
    operator.planning_input = None
    attributes = operator.planning_attributes
    operator.planning_attributes = None
    return Acquisition(context, operator.recovery_token, baseline, source, attributes,
                       ignore_symmetry=operator.ignoring_symmetry)


def retained_positions(token: str, baseline: bytes) -> Floats | None:
    if _retained is None or _retained.key != (token, baseline):
        return None
    return _retained.mesh.source.positions


class Acquisition:
    """Lazy reads are legal until close/apply; only InputState survives an execution.

    `baseline` is supplied by recovery after validating the original or recognizing
    Blender's undo-before-ALO replay. It is not an arbitrary caller-assigned revision.
    """
    context: Context | None
    object_uid: int
    mesh_uid: int
    state: InputState

    def __init__(self, context: Context, token: str, baseline: bytes,
                 source: mesh_snapshot.Snapshot | None = None,
                 attributes: recovery_mesh.MeshState | None = None, *,
                 ignore_symmetry: bool = False) -> None:
        global _retained
        self.context = context
        obj = context.object
        assert obj is not None
        self.object_uid = obj.session_uid
        self.mesh_uid = edit_mesh(context).session_uid
        key = (token, baseline)
        if _retained is None or _retained.key != key:
            _retained = InputState(key, MeshData(capture_core(obj, context)
                                                if source is None else source))
            _retained.donors = attributes
        elif attributes is not None:
            attributes.free()
        self.state = _retained
        # Every planner takes its mirror maps from here, so ignoring the settings at this
        # point plans, constrains and publishes as though no axis were enabled.
        settings = ((False, False, False, False) if ignore_symmetry else
                    (obj.use_mesh_mirror_x, obj.use_mesh_mirror_y, obj.use_mesh_mirror_z,
                     edit_mesh(context).use_mirror_topology))
        if self.state.symmetry_settings != settings:
            self.state.reflections = None
            self.state.patch = None
            self.state.regions = None
            self.state.symmetry_settings = settings

    def source_context(self) -> Context:
        if self.context is None:
            raise RuntimeError('The input acquisition window is closed')
        return self.context

    def manifold(self) -> Flags:
        _ = self.source_context()
        if self.state.manifold is None:
            self.state.manifold = batch_manifold.flags(self.state.mesh)
        return self.state.manifold

    def reflection_input(self, deadline: float | None) -> tuple[tuple[int, Integers], ...]:
        """Retain owned correspondence for planners, including geometric matching in Rust."""
        check_deadline(deadline, 'matching mirrored topology')
        context = self.source_context()
        settings = self.state.symmetry_settings
        assert settings is not None
        axes = tuple(axis for axis in range(3) if settings[axis])
        if self.state.reflections is None:
            self.state.reflections = (symmetry.topology_rows(
                context, self.state.mesh, axes, deadline) if settings[3] or not axes else
                batch_symmetry.geometric_maps(self.state.mesh, axes,
                                              symmetry.MIRROR_DISTANCE, deadline))
        return self.state.reflections

    def path_guide(self, deadline: float | None) -> tuple[tuple[int, ...], bool]:
        """Retain source-row guide selection across retries and verified ALO replay
        (Python Code Only; the Rust helper finds it in `open_path.native_smooth`)."""
        _ = self.source_context()
        check_deadline(deadline, 'finding selected paths')
        if self.state.path_guide is None:
            self.state.path_guide = batch_selection.path_input(self.state.mesh, deadline)
        return self.state.path_guide

    def retained_path_guide(self) -> tuple[tuple[int, ...], bool] | None:
        """The guide an earlier request on this source found, which the Rust helper's
        Smooth Path call then reuses instead of finding the selected path again."""
        _ = self.source_context()
        return self.state.path_guide

    def retain_path_guide(self, guide: tuple[tuple[int, ...], bool]) -> None:
        self.state.path_guide = guide

    def path_routing(self) -> batch_path.Context:
        """One owned corridor and completed curve route per verified operation baseline."""
        _ = self.source_context()
        if self.state.routing is None:
            self.state.routing = batch_path.Context(self.state.mesh)
        return self.state.routing

    def diffusion_input(self) -> batch_diffusion.Context:
        """Retain numeric diffusion only for this verified, unchanged source phase."""
        _ = self.source_context()
        if self.state.diffusion is None:
            source = self.state.mesh.source
            self.state.diffusion = batch_diffusion.Context(
                positions=source.positions, source_edges=source.edges,
                repair=RepairContext(self.state.mesh))
        return self.state.diffusion

    def region_input(self) -> batch_regions.Selection:
        """Owned source topology/selection; parameter-independent rows survive ALO."""
        _ = self.source_context()
        if self.state.regions is None:
            self.state.regions = batch_regions.Selection(self.state.mesh)
        return self.state.regions

    def outward(self, deadline: float | None) -> Patch:
        """Capture correspondence, then resolve ownership directly from retained BTR regions."""
        _ = self.source_context()
        check_deadline(deadline, 'preparing outward relaxation')
        if self.state.patch is None:
            self.state.patch = batch_region_input.outward(
                self.region_input(), self.reflection_input(deadline), deadline)
        return self.state.patch

    def donor_input(self) -> recovery_mesh.MeshState | None:
        """Acquire all custom domains once; retain no exceptional native fallback.

        The capture borrows the retained source Snapshot's geometry and stays uncompressed:
        it lives only with this input state and its subsets are read per region.
        """
        context = self.source_context()
        if self.state.donors is None and self.state.donors_supported:
            state = recovery_mesh.MeshState.capture(bmesh.from_edit_mesh(edit_mesh(context)),
                                                    geometry=self.state.mesh.source, compress=False)
            if state.fallback is not None:
                state.free()
                self.state.donors_supported = False
            else:
                self.state.donors = state
        return self.state.donors

    def close(self) -> None:
        self.context = None

    def apply(self, plan: CoordinatePlan) -> None:
        """Close acquisition before the first write; retain no live handles afterward."""
        context = self.source_context()
        self.close()
        mesh = edit_mesh(context)
        obj = context.object
        if obj is None or obj.session_uid != self.object_uid or mesh.session_uid != self.mesh_uid:
            raise ValueError('The publication object no longer matches the operation input')
        live = bmesh.from_edit_mesh(mesh)
        live.verts.ensure_lookup_table()
        source = self.state.mesh.source
        if (len(live.verts), len(live.edges), len(live.faces)) != (
                len(source.positions), len(source.edges), len(source.face_offsets) - 1):
            raise ValueError('The publication mesh no longer matches the operation input')
        indices = integer_list(plan.indices)
        if indices and (min(indices) < 0 or max(indices) >= len(live.verts)):
            raise ValueError('Coordinate plan names a vertex outside the publication mesh')
        for row, index in enumerate(indices):
            live.verts[index].co = tuple(plan.positions.item(row, axis) for axis in range(3))
        live.normal_update()
        bmesh.update_edit_mesh(mesh, loop_triangles=True, destructive=False)
