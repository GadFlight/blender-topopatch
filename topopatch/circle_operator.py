# SPDX-License-Identifier: CC0-1.0
"""Reshape and replace selected circular patches without seed growth or guide cuts."""
from .budget import fill_search
from . import publication
from .geometry_core import native_call
from .recovery_identity import editable_schema_poll
from typing import TYPE_CHECKING, ClassVar
from time import monotonic
import bmesh
from bmesh.types import BMesh

from bpy.types import Context
from bpy.ops import OperatorResult
from .diagnostics import recorded
from .recovery import retain_relaxation
from mathutils import Vector
from .geometry import CalculationLimit, CircleRetry, check_deadline
from .mesh_utils import INTERNAL_ERROR, RefusedInput, edit_mesh

from .circle_options import CircleOptions
from .exact_patch import (ExactPatch, Resolution, circle_request, proposed_area, selected_patch,
                          take_patch)
from .batch_data import MeshData, Integers
from .batch_constraints import Constraints
from .analysis_engine import NativeCircled, using_native
from . import batch_rebuild
from . import batch_circle_shape as circle_shape
from . import batch_data
from . import mesh_snapshot
from .interiors import Replacement, replacement
from . import patch_plan
from .surface import GoalShape, ProjectionStatus
from . import batch_input
from . import batch_region_input, batch_regions
from .symmetry import SymmetryError, SymmetryMismatch
from . import batch_diffusion
from . import recovery_mesh



def reshape_circle(bm: BMesh, surrounding_layers: int = 0,
                 goal_shape: GoalShape = 'FLAT',
                 *, projection_status: ProjectionStatus,
                 patch: ExactPatch | None = None, smooth: bool = False,
                 relax_interior: bool = False,
                 deadline: float | None = None,
                 diffusion: batch_diffusion.Context | None = None,
                 data: MeshData | None = None,
                 constraints: Constraints | None = None,
                 exact: bool = False, resolution: Resolution | None = None) -> dict[int, Vector]:
    """Plan coordinate phases without installing them; preserve the source and seed selection.

    With the Rust helper the patch (when `patch` is None, into `resolution`), the shape and
    the diagnosis of a mirrored conflict come from one call (`region_circle.rs`).
    """
    check_deadline(deadline, 'preparing the circle')
    if data is None:
        data = (diffusion.repair.data if diffusion is not None and diffusion.repair is not None
                else constraints.data if constraints is not None else
                MeshData(mesh_snapshot.capture_prepared(bm, 0)))
    if constraints is not None and not constraints.maps:
        constraints = None
    if using_native():
        assert patch is None, 'With the Rust helper the circle call resolves its own patch'
        return circle_shape.plan(data, None, goal_shape, projection_status, smooth=smooth,
            constraints=constraints, diffusion=diffusion, deadline=deadline, relax=relax_interior,
            layers=surrounding_layers, exact=exact, resolution=resolution).positions
    patch = patch or selected_patch(data, () if constraints is None else constraints.maps,
                                     deadline=deadline)
    if resolution is not None:
        resolution.patch = patch
    try:
        owned = circle_shape.plan(data, patch, goal_shape,
            projection_status, smooth=smooth, constraints=constraints, diffusion=diffusion,
            deadline=deadline,relax=relax_interior,layers=surrounding_layers,exact=exact)
    except SymmetryMismatch as conflict:
        # Compatible coordinate edits can share vertices. Check the source footprints
        # only after the proposed positions actually conflict.
        if constraints is not None:
            region = tuple(patch.ring_indices),frozenset(patch.face_indices)
            try:
                _ = batch_region_input.images(data,(region,),constraints.maps,deadline)
            except SymmetryError as footprint:
                raise footprint from conflict
            except (CalculationLimit,CircleRetry):
                pass  # Keep the target conflict without a verified symmetry diagnosis.
        raise
    return owned.positions


def adaptive_circle(bm: BMesh, surrounding_layers: int,
                    goal_shape: GoalShape,
                    status: ProjectionStatus, *, patch: ExactPatch | None = None,
                    allow_tris: bool = False,
                    relax_interior: bool = False, deadline: float | None = None,
                    data: MeshData | None = None,
                    diffusion: batch_diffusion.Context | None = None,
                    donor_source: recovery_mesh.MeshState | None = None,
                    constraints: Constraints | None = None,
                    resolution: Resolution | None = None) -> Replacement:
    """Compose Smooth Circle and ordinary Topopatch without publishing the intermediate.

    With the Rust helper the patch (when `patch` is None, into `resolution`), the Smooth
    preparation, its area check and the fill are one call (`region_circle.rs`).
    """
    data = data or (constraints.data if constraints is not None else
                    MeshData(mesh_snapshot.capture_prepared(bm, 0)))
    if constraints is None:
        constraints = Constraints(data, (), deadline)
    prepared_status = ProjectionStatus()
    preparation: batch_data.Preparation | None = None
    circle: batch_rebuild.CircleFill | None = None
    if using_native():
        assert patch is None, 'With the Rust helper the circle call resolves its own patch'
        def take(circled: NativeCircled) -> None:
            _ = take_patch(circled, resolution)
            failure = circled.failure
            if failure is not None and circled.stage == 'shaping the circle':
                circle_shape.shape_failure(failure, data, constraints, diffusion,
                                           prepared_status)
            if failure is not None:
                with native_call(circled.stage, retry=True):
                    raise failure
            owned = circled.coordinates
            assert owned is not None
            prepared_status.missed, prepared_status.outside = owned.missed, owned.outside
            prepared_status.projection_started |= owned.started
        circle = batch_rebuild.CircleFill(circle_request(
            'FILL', goal_shape, constrained=bool(constraints.maps), replacement=True),
            take)
    else:
        patch = patch or selected_patch(data, constraints.maps, deadline=deadline,
                                        replacement=True)
        if resolution is not None:
            resolution.patch = patch
        positions = reshape_circle(bm, goal_shape=goal_shape,
            projection_status=prepared_status, patch=patch,
            smooth=True, deadline=deadline, diffusion=diffusion, data=data, constraints=constraints)
        positions = constraints.checked(positions)
        if abs(proposed_area(data, tuple(patch.face_indices), positions)/patch.area-1) > 5e-6:
            raise CircleRetry('The prepared circle does not preserve the requested area.')
        preparation=batch_data.Preparation.capture(positions,set(patch.face_indices),original=data.source.flags)
    token = batch_rebuild.circle_fill.set(circle)
    try:
        # The second operation sees the completed Smooth result as its source surface.
        plan, _ = patch_plan.rebuild(
            bm, 'GRID' if status.coarse_spacing == 0 else 'ADAPTIVE', deadline,
            status=status, goal_shape='FLAT' if goal_shape=='FLAT' else 'ORIGINAL',
            flat_for_holes=True, constraints=constraints,
            allow_tris=allow_tris, surrounding_layers=surrounding_layers,
            relax_interior=relax_interior, donor_source=donor_source,
            preparation=preparation,
            tangent_surroundings=goal_shape != 'FLAT',
            selection=batch_regions.Selection(data))
    finally:
        batch_rebuild.circle_fill.reset(token)
    status.missed += prepared_status.missed
    status.outside += prepared_status.outside
    status.projection_started |= prepared_status.projection_started
    return plan


class CircleOperation(CircleOptions):
    publication_started: bool = False
    result_publication: publication.Publication | None = None
    """Preparation, planning, publication and recovery for TopoCircle interiors."""
    capture_planning_input: ClassVar[bool] = True
    if TYPE_CHECKING:
        shape_note: str
        result_warning: str
        search_limited: bool
    @classmethod
    def poll(cls, context: Context) -> bool:
        return editable_schema_poll(cls, context)

    def circle_input(self, _data: MeshData, _reflections: tuple[tuple[int, Integers], ...],
                     _deadline: float | None
                     ) -> ExactPatch:
        raise NotImplementedError

    def note_circle(self, status: ProjectionStatus, patch: ExactPatch) -> None:
        self.result_warning = status.warning(triangle_fan=self.interior == 'CONCENTRIC',
                                             flat_label='Flat Circle')
        coordinate_only = self.interior in ('CIRCULARIZE', 'SMOOTH')
        count = len(patch.ring_indices)
        if coordinate_only:
            note = f'Circularized {count} boundary vertices.'
            if self.relax_interior:
                note += ' Relaxed the interior.'
            else:
                note += ' Preserved the patch area.'
        else:
            note = f'Rebuilt the interior inside a {count}-vertex circle.'
        self.shape_note = ' '.join(part for part in (note, status.message(flat_label='Flat Circle')) if part)

    def finishing(self, context: Context, status: ProjectionStatus) -> batch_rebuild.Finishing:
        """What this Circle asks the Rust helper to do with the interior it publishes: the
        mirror-plane check, the quality and the comparison with the previous result. The
        fill and the replacement relax the interior themselves."""
        compare, incumbent = self.publication_comparison or (False, None)
        return batch_rebuild.Finishing({
            'relax_interior': False,
            'original_surface': self.goal_shape == 'ORIGINAL',
            'fit_required': False,
            'concentrated': False,
            'plane_axes': self.plane_axes(context),
            'seam_axes': list(status.seam_axes),
            'measure': self.allow_publication is not None,
            'compare': compare,
            'incumbent': incumbent,
            'relax_boundary': False,
            'grid_quality': self.compares_grid_quality()})

    def replace_interior(self, bm: BMesh, status: ProjectionStatus, patch: ExactPatch | None,
                         deadline: float | None, acquisition: batch_input.Acquisition,
                         donor_source: recovery_mesh.MeshState | None, data: MeshData,
                         reflection_rows: tuple[tuple[int, Integers], ...],
                         resolution: Resolution,
                         settings: batch_rebuild.Finishing | None) -> Replacement:
        """The Concentric replacement or the fill of a rebuilt interior. With the Rust helper,
        `settings` finishes it in the same call; the fill reads them from `batch_rebuild`."""
        if self.interior in ('CONCENTRIC', 'CONCENTRIC_GRID'):
            return replacement(
                bm, self.interior, self.surrounding_layers, self.goal_shape,
                projection_status=status, patch=patch, relax_interior=self.relax_interior,
                allow_tris=self.allow_tris, deadline=deadline, donor_source=donor_source,
                data=data, constraints=(Constraints(data, reflection_rows, deadline)
                                        if reflection_rows else None),
                resolution=resolution, finish=None if settings is None else settings.request)
        return adaptive_circle(bm, self.surrounding_layers, self.goal_shape, status, patch=patch,
                               allow_tris=self.allow_tris, relax_interior=self.relax_interior,
                               deadline=deadline, data=data,
                               diffusion=acquisition.diffusion_input(), donor_source=donor_source,
                               constraints=Constraints(data, reflection_rows, deadline),
                               resolution=resolution)

    @recorded
    @retain_relaxation
    @fill_search
    def execute(self, context: Context) -> OperatorResult:
        start = monotonic()
        deadline = self.begin_attempt(context, start)
        self.shape_note = ''
        status = self.projection_status()
        mesh = edit_mesh(context)
        acquisition: batch_input.Acquisition | None = None
        try:
            acquisition = batch_input.acquire(self, context)
            if self.interior == 'INSET_DENSITY' and self.keeps_mirror_seam():
                symmetry = acquisition.state.symmetry_settings
                assert symmetry is not None
                status.seam_axes = tuple(axis for axis in range(3) if symmetry[axis])
            reflection_rows = acquisition.reflection_input(deadline)
            bm = bmesh.from_edit_mesh(mesh)
            check_deadline(deadline, 'preparing the circle input')
            coordinate_only = self.interior in ('CIRCULARIZE', 'SMOOTH')
            if not coordinate_only:
                patch_plan.refuse_shape_keys(bm)
            data = acquisition.state.mesh
            # With the Rust helper the request's one call resolves the patch itself.
            resolution = Resolution(None if using_native() else
                                    self.circle_input(data, reflection_rows, deadline))
            patch = resolution.patch
            if coordinate_only:
                positions = reshape_circle(bm, self.surrounding_layers,
                                         self.goal_shape, projection_status=status, patch=patch,
                                         smooth=self.interior == 'SMOOTH',
                                         relax_interior=self.relax_interior, deadline=deadline,
                                         diffusion=acquisition.diffusion_input(), data=data,
                                         constraints=(Constraints(data, reflection_rows, deadline)
                                                      if reflection_rows else None), exact=True,
                                         resolution=resolution)
                plan = Replacement.coordinate_plan(bm, positions)
            else:
                donor_source = acquisition.donor_input()
                settings = self.finishing(context, status) if using_native() else None
                finishing = batch_rebuild.finishing.set(settings)
                try:
                    plan = self.replace_interior(
                        bm, status, patch, deadline, acquisition, donor_source, data,
                        reflection_rows, resolution, settings)
                finally:
                    batch_rebuild.finishing.reset(finishing)
                if plan.publication is not None and using_native() and plan.finish is None:
                    raise ValueError('The Rust helper returned a circle without finishing it')
                if plan.finish is not None:
                    # Only the Relax Interior, Surface Fit and Density checks refuse a
                    # finished fill, and the Circle asks for none of them.
                    batch_rebuild.report_finish(plan.finish, status)
            patch = resolution.patch
            assert patch is not None
        except CalculationLimit as error:
            if self.publication_started:
                raise
            self.stop_at_limit(start, error)
            return {'FINISHED'}
        except RefusedInput as error:
            if self.publication_started:
                raise
            self.clear_density_scan()
            status.record_projection_evidence(error)
            self.show_failure(context,error,str(error))
            return {'FINISHED'}
        except ValueError as error:
            if self.publication_started:
                raise
            self.show_failure(context, error, INTERNAL_ERROR + str(error))
            return {'FINISHED'}
        finally:
            if acquisition is not None:
                acquisition.close()
            self.resolve_spacing(status)
        self.search_limited = status.search_limited
        try:
            if (plan.publication is not None
                    and not self.admits_publication(context, plan.publication, plan.finish)):
                return {'FINISHED'}
            self.publication_started = True
            _ = plan.apply(bm)
            if plan.coordinates is None:
                if plan.publication is not None:
                    self.result_publication = plan.publication.clone()
        finally:
            plan.free()
        self.finish_density(status)
        self.note_circle(status, patch)
        bmesh.update_edit_mesh(mesh, loop_triangles=True,
                               destructive=not coordinate_only)
        return {'FINISHED'}
