# SPDX-License-Identifier: CC0-1.0
"""A short-lived Blender acquisition window over a retained, owned operation baseline."""
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from uuid import uuid4
import bmesh
from bpy.types import Context, Object
from .analysis_engine import using_native
from .batch_arrays import Integers, Maps, kept_maps
from .batch_data import CoordinatePlan, Flags, Floats, MeshData, integer_list
from .batch_outward import Patch
from . import batch_outward
from .mesh_utils import RefusedInput, edit_mesh
from .geometry import check_deadline
from . import hole_cover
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

type HoleSearch = Callable[[batch_regions.Selection, Maps, float | None], recovery_mesh.Rims]
type StraySearch = Callable[[batch_regions.Selection, Maps, float | None], tuple[int, ...]]
type Choice = Callable[[batch_regions.Selection], batch_regions.Selection]

if TYPE_CHECKING:
    from .diagnostics import DiagnosticOperator


def capture_core(_obj: Object, context: Context) -> mesh_snapshot.Snapshot:
    """Use bulk Mesh capture when safe; ambiguous intrinsic names need direct extraction."""
    mesh = edit_mesh(context)
    bm = bmesh.from_edit_mesh(mesh)
    return mesh_snapshot.capture_prepared(bm, mesh.session_uid)


@dataclass(frozen=True, slots=True)
class SymmetrySettings:
    """The object's mirror settings an input was planned under: X, Y and Z mirroring, and
    whether mirrored vertices are matched by topology."""
    axes: tuple[bool, bool, bool]
    topology: bool

    def enabled_axes(self) -> tuple[int, ...]:
        return tuple(axis for axis, enabled in enumerate(self.axes) if enabled)


@dataclass(frozen=True, slots=True)
class InputKey:
    """Which captured input a retained phase belongs to: the operation's recovery token
    and the input baseline recovery verified."""
    token: str
    baseline: bytes


@dataclass
class Damaged:
    """The input as captured, while the planned mesh has the damage inside the patch put right."""
    source: MeshData
    damage: recovery_mesh.Damage
    points: Integers
    """The input's row of each planned vertex."""
    trimmed: MeshData
    """The input without the stray faces, but with its holes."""
    reflections: Maps | None = None
    """The mirror pairs of `source`."""


@dataclass
class InputState:
    key: InputKey
    mesh: MeshData
    manifold: Flags | None = None
    reflections: Maps | None = None
    restore_symmetry: bool = False
    restored_symmetry: bool = False
    symmetry_settings: 'SymmetrySettings | None' = None
    donors: recovery_mesh.MeshState | None = None
    donors_supported: bool = True
    patch: Patch | None = None
    path_guide: batch_selection.PathGuide | None = None
    routing: batch_path.Context | None = None
    diffusion: batch_diffusion.Context | None = None
    regions: batch_regions.Selection | None = None
    # What `mesh` puts right inside the patch, if anything.
    damage: 'Damaged | None' = None

    def replace_mesh(self, mesh: MeshData, donors: recovery_mesh.MeshState | None) -> None:
        """Plan from another capture of the input."""
        if self.donors is not None:
            self.donors.free()
        self.mesh,self.donors = mesh,donors
        self.manifold = self.patch = self.path_guide = self.routing = None
        self.diffusion = self.regions = None



_retained: InputState | None = None


def retained() -> InputState | None:
    """The input phase kept for reuse by the next adjustment, if any."""
    return _retained


def clear() -> None:
    global _retained
    _retained = None


def discard_other(token: str) -> None:
    if _retained is not None and _retained.key.token != token:
        clear()


def retained_flags(token: str, baseline: bytes) -> Mapping[str, Flags] | None:
    """The retained input's selection flags for this exact key; the live selection matches
    them while that input phase is current."""
    if _retained is None or _retained.key != InputKey(token, baseline):
        return None
    return _retained.mesh.source.flags


def acquire(operator: 'DiagnosticOperator', context: Context, *, restore_symmetry: bool = False) -> 'Acquisition':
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
                       ignore_symmetry=operator.ignoring_symmetry,restore_symmetry=restore_symmetry)


def retained_positions(token: str, baseline: bytes) -> Floats | None:
    if _retained is None or _retained.key != InputKey(token, baseline):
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
                 ignore_symmetry: bool = False, restore_symmetry: bool = False) -> None:
        global _retained
        self.context = context
        obj = context.object
        assert obj is not None
        self.object_uid = obj.session_uid
        self.mesh_uid = edit_mesh(context).session_uid
        key = InputKey(token, baseline)
        if _retained is None or _retained.key != key:
            captured = capture_core(obj, context) if source is None else source
            try:
                batch_symmetry.refuse_unplaced(captured.positions,'. Move or delete the marked vertices.')
            except RefusedInput:
                if attributes is not None:
                    attributes.free()
                raise
            _retained = InputState(key, MeshData(captured))
            _retained.donors = attributes
        elif attributes is not None:
            attributes.free()
        self.state = _retained
        # Every planner takes its mirror maps from here, so ignoring the settings at this
        # point plans, constrains and publishes as though no axis were enabled.
        settings = (SymmetrySettings((False, False, False), False) if ignore_symmetry else
                    SymmetrySettings((obj.use_mesh_mirror_x, obj.use_mesh_mirror_y,
                                      obj.use_mesh_mirror_z), edit_mesh(context).use_mirror_topology))
        if self.state.symmetry_settings != settings or self.state.restore_symmetry != restore_symmetry:
            self.state.restore_symmetry = restore_symmetry
            self.state.restored_symmetry = False
            self.state.reflections = None
            if self.state.damage is not None:
                self.state.damage.reflections = None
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

    def reflection_input(self, deadline: float | None) -> Maps:
        """Retain owned correspondence for planners, including geometric matching in Rust."""
        check_deadline(deadline, 'matching mirrored topology')
        context = self.source_context()
        settings = self.state.symmetry_settings
        assert settings is not None
        axes = settings.enabled_axes()
        if self.state.reflections is None:
            damaged = self.state.damage
            if not settings.topology or not axes:
                captured = batch_symmetry.geometric_maps(self.state.mesh, axes,
                                                         symmetry.MIRROR_DISTANCE, deadline)
            elif damaged is None or not damaged.damage.strays:
                captured = symmetry.topology_rows(context, self.state.mesh, axes, deadline)
            else:
                # Blender matches the mesh as it is.
                captured = kept_maps(self.source_reflections(deadline),damaged.points,
                                     len(damaged.source.source.positions))
            self.state.reflections = (batch_outward.restore_symmetry(self.state.mesh,captured,deadline)
                                      if self.state.restore_symmetry else captured)
            self.state.restored_symmetry = self.state.reflections is not captured
        return self.state.reflections

    def source_reflections(self, deadline: float | None) -> Maps:
        """The mirror pairs of the mesh as it is, with any stray faces."""
        damaged,settings = self.state.damage,self.state.symmetry_settings
        if damaged is None or not damaged.damage.strays:
            return self.reflection_input(deadline)
        assert settings is not None
        axes = settings.enabled_axes()
        if damaged.reflections is None:
            damaged.reflections = (
                symmetry.topology_rows(self.source_context(), damaged.source, axes, deadline)
                if settings.topology and axes else
                batch_symmetry.geometric_maps(damaged.source, axes, symmetry.MIRROR_DISTANCE, deadline))
        return damaged.reflections

    def path_guide(self, deadline: float | None) -> batch_selection.PathGuide:
        """Retain source-row guide selection across retries and verified ALO replay
        (Python Code Only; the Rust helper finds it in `open_path.native_smooth`)."""
        _ = self.source_context()
        check_deadline(deadline, 'finding selected paths')
        if self.state.path_guide is None:
            self.state.path_guide = batch_selection.path_input(self.state.mesh, deadline)
        return self.state.path_guide

    def retained_path_guide(self) -> batch_selection.PathGuide | None:
        """The guide an earlier request on this source found, which the Rust helper's
        Smooth Path call then reuses instead of finding the selected path again."""
        _ = self.source_context()
        return self.state.path_guide

    def retain_path_guide(self, guide: batch_selection.PathGuide) -> None:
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

    def undo_damage(self, choose: Choice, strays: StraySearch, holes: HoleSearch,
                    deadline: float | None) -> batch_regions.Selection:
        """The selection that `choose` makes, in an input without the stray faces and holes that
        the searches find in it."""
        state = self.state
        selection = choose(self.region_input() if state.damage is None else
                           batch_regions.Selection(state.damage.source))
        found = strays(selection,self.source_reflections(deadline),deadline)
        if found != self.strays():
            _ = self.put_right(found,())
        # Attributes that cannot be captured leave the input as it is.
        if self.strays() and state.damage is not None:
            selection = choose(batch_regions.Selection(state.damage.trimmed))
        rims = holes(selection,self.reflection_input(deadline),deadline)
        if self.put_right(self.strays(),rims) or state.damage is not None:
            selection = choose(self.region_input())
        return selection

    def strays(self) -> tuple[int, ...]:
        """The stray faces the planned input leaves out."""
        return () if self.state.damage is None else self.state.damage.damage.strays

    def put_right(self, strays: tuple[int, ...], rims: recovery_mesh.Rims) -> bool:
        """Plan as if `strays` were gone and a face filled each of `rims`. True when the input
        changed."""
        state = self.state
        source = state.mesh if state.damage is None else state.damage.source
        damage = (recovery_mesh.Damage(recovery_mesh.ElementCounts.of_snapshot(source.source),
                                       strays,rims) if strays or rims else None)
        prior = state.damage
        if damage == (None if prior is None else prior.damage):
            return False
        covered = None
        if damage is not None:
            live = bmesh.from_edit_mesh(edit_mesh(self.source_context()))
            covered = hole_cover.capture(live,damage,self.mesh_uid)
        if covered is None and prior is None:
            return False
        if strays != self.strays():
            state.reflections = None
        if damage is None or covered is None:
            state.replace_mesh(source,None)
            state.damage = None
            return True
        mesh = MeshData(covered.snapshot)
        mesh.covers = len(rims)
        if rims and not using_native():
            mesh.fine = hole_cover.lids(covered.snapshot,mesh.covers)
        trimmed = (source if not strays else mesh if not rims else
                   prior.trimmed if prior is not None and prior.damage.strays==strays else None)
        if trimmed is None:
            bare = hole_cover.capture(bmesh.from_edit_mesh(edit_mesh(self.source_context())),
                                      replace(damage,rims=()),self.mesh_uid)
            assert bare is not None
            bare.attributes.free()
            trimmed = MeshData(bare.snapshot)
        state.replace_mesh(mesh,covered.attributes)
        state.damage = Damaged(source,damage,covered.points,trimmed,
                               None if prior is None else prior.reflections)
        return True

    def restore(self, damage: recovery_mesh.Damage | None) -> None:
        """Plan from the input a retained fill was planned from."""
        _ = self.put_right(*(((),()) if damage is None else (damage.strays,damage.rims)))

    def locate(self, error: RefusedInput) -> None:
        """Name the vertices of a refusal in the mesh as it is."""
        if self.state.damage is None or not self.strays():
            return
        points = self.state.damage.points
        def rows(vertices: tuple[int, ...]) -> tuple[int, ...]:
            return tuple(points.item(v) for v in vertices)
        error.vertices = rows(error.vertices)
        error.candidates = tuple(replace(row,vertices=rows(row.vertices)) for row in error.candidates)

    def note(self) -> str:
        """What the user should know about the input a fill was planned from."""
        count = len(self.strays())
        return ' '.join(part for part in (
            '' if not count else 'Removed 1 stray face inside the patch.' if count==1 else
            f'Removed {count} stray faces inside the patch.',
            'Restored missing mirror pairs from neighboring vertices.'
            if self.state.restored_symmetry else '') if part)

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
