# SPDX-License-Identifier: CC0-1.0
"""Reshape and replace selected circular patches without seed growth or guide cuts."""
from .budget import fill_search
from . import publication, score_weights
from .geometry_core import native_call
from .recovery_identity import editable_schema_poll
from typing import TYPE_CHECKING, ClassVar
from time import monotonic
import bmesh
from bmesh.types import BMesh

from bpy.types import Context
from bpy.ops import OperatorResult
from .fill_settings import SIMPLE
from .diagnostics import PublicationComparison, recorded
from .recovery import retain_relaxation
from mathutils import Vector
from .geometry import CalculationLimit, CircleRetry, check_deadline
from .mesh_utils import INTERNAL_ERROR, RefusedInput, edit_mesh

from .circle_options import CircleOptions
from .exact_patch import (ExactPatch, Resolution, circle_request, selected_patch, take_patch)
from .batch_arrays import Maps
from .batch_data import MeshData
from .batch_constraints import Constraints
from .analysis_engine import NativeCircled, using_native
from . import batch_area, batch_rebuild, batch_surface_rows, preferences
from .batch_face_checks import FOLDED_FILL, folded_refusal
from . import batch_circle_shape as circle_shape
from . import batch_data
from . import mesh_snapshot
from .interiors import Replacement
from . import patch_plan
from .patch_plan import PatchInterior
from .surface import GoalShape, ProjectionStatus
from . import batch_input, stray_faces
from . import batch_region_input, batch_regions
from .symmetry import SymmetryError, SymmetryMismatch
from . import batch_diffusion
from . import recovery_mesh


# How far the area can be from the patch's, as a share of it, and count as preserved.
AREA_TOLERANCE = 5e-6


def reshape_circle(bm: BMesh, surrounding_layers: int = 0,
                 goal_shape: GoalShape = 'FLAT',
                 *, projection_status: ProjectionStatus,
                 patch: ExactPatch | None = None, smooth: bool = False,
                 relax_interior: bool = False,
                 deadline: float | None = None,
                 diffusion: batch_diffusion.Context | None = None,
                 data: MeshData | None = None,
                 constraints: Constraints | None = None,
                 resolution: Resolution | None = None,
                 movement: circle_shape.Movement | None = None) -> dict[int, Vector]:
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
            layers=surrounding_layers, resolution=resolution).positions
    patch = patch or selected_patch(data, () if constraints is None else constraints.maps,
                                     deadline=deadline)
    if resolution is not None:
        resolution.patch = patch
    try:
        owned = circle_shape.plan(data, patch, goal_shape,
            projection_status, smooth=smooth, constraints=constraints, diffusion=diffusion,
            deadline=deadline,relax=relax_interior,layers=surrounding_layers,movement=movement)
    except SymmetryMismatch as conflict:
        # Compatible coordinate edits can share vertices. Check the source footprints
        # only after the proposed positions actually conflict.
        if constraints is not None:
            region = batch_regions.Region(tuple(patch.ring_indices),frozenset(patch.face_indices))
            try:
                _ = batch_region_input.images(data,(region,),constraints.maps,deadline)
            except SymmetryError as footprint:
                raise footprint from conflict
            except (CalculationLimit,CircleRetry):
                pass  # Keep the target conflict without a verified symmetry diagnosis.
        raise
    return owned.positions


def filled_circle(bm: BMesh, mode: PatchInterior, surrounding_layers: int,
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

    Smooth Circle moves the patch's whole surface onto the circle, flat or domed when the
    goal asks for it. The fill, whatever its `mode`, then follows that surface as it would
    any source, so no goal needs a construction of its own.

    With the Rust helper the patch (when `patch` is None, into `resolution`), the Smooth
    preparation, the fill and its finishing, Relax Interior included, are one
    call (`region_circle.rs`). `relax_interior` applies to Python Code Only.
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
        movement = circle_shape.Movement()
        positions = reshape_circle(bm, goal_shape=goal_shape,
            projection_status=prepared_status, patch=patch,
            smooth=True, deadline=deadline, diffusion=diffusion, data=data, constraints=constraints,
            movement=movement)
        positions = constraints.checked(positions)
        preparation=batch_data.Preparation.capture(positions,set(patch.face_indices),
            original=data.source.flags,fine=movement.surface)
    token = batch_rebuild.circle_fill.set(circle)
    try:
        # The fill sees the moved surface as its source.
        plan = patch_plan.rebuild(
            bm, 'GRID' if status.coarseness is SIMPLE else mode, deadline,
            status=status, goal_shape='ORIGINAL',
            constraints=constraints,
            allow_tris=allow_tris, surrounding_layers=surrounding_layers,
            donor_source=donor_source,
            preparation=preparation,
            tangent_surroundings=goal_shape != 'FLAT',
            selection=(chosen := batch_regions.Selection(data)), density_source=chosen).plan
    finally:
        batch_rebuild.circle_fill.reset(token)
    if preparation is not None and plan.publication is not None:
        try:
            prepared = preparation.apply(data, vertex_mode='VERT' in bm.select_mode,
                                         edge_mode='EDGE' in bm.select_mode)
            plan.publication = batch_rebuild.settle_folds(plan.publication, prepared, status)
            if relax_interior:
                plan.publication = batch_rebuild.polish(plan.publication, prepared, status)
        except BaseException:
            plan.free()
            raise
    status.missed += prepared_status.missed
    status.outside += prepared_status.outside
    status.projection_started |= prepared_status.projection_started
    return plan


class CircleOperation(CircleOptions):
    """Preparation, planning, publication and recovery for TopoCircle interiors."""
    publication_started: bool = False
    result_publication: publication.Publication | None = None
    capture_planning_input: ClassVar[bool] = True
    if TYPE_CHECKING:
        shape_note: str
        result_warning: str
        search_limited: bool
    @classmethod
    def poll(cls, context: Context) -> bool:
        return editable_schema_poll(cls, context)

    def circle_input(self, _data: MeshData, _reflections: Maps,
                     _deadline: float | None
                     ) -> ExactPatch:
        raise NotImplementedError

    def note_circle(self, status: ProjectionStatus, patch: ExactPatch) -> None:
        self.result_warning = status.warning(triangle_fan=self.requests_fan())
        coordinate_only = self.interior in ('CIRCULARIZE', 'SMOOTH')
        count = len(patch.ring_indices)
        if coordinate_only:
            note = f'Circularized {count} boundary vertices.'
            if self.relax_interior:
                note += ' Relaxed the interior.'
        else:
            note = f'Rebuilt the interior inside a {count}-vertex circle.'
        if abs(change := status.area_change) > AREA_TOLERANCE:
            amount = 'under 0.1%' if abs(change) < .001 else f'{abs(change):.1%}'
            note += f' The circle has {amount} {"more" if change > 0 else "less"} area than the patch.'
        else:
            note += ' Preserved the patch area.'
        self.shape_note = ' '.join(part for part in (note, status.message()) if part)

    def finishing(self, context: Context, status: ProjectionStatus) -> batch_rebuild.Finishing:
        """What this Circle asks the Rust helper to do with the interior it publishes: the
        mirror-plane check, the quality, the comparison with the previous result and, for a
        filled interior, Relax Interior."""
        comparison = self.publication_comparison or PublicationComparison(False, None)
        return batch_rebuild.Finishing({
            'relax_interior': self.relax_interior,
            'concentrated': False,
            'plane_axes': self.plane_axes(context),
            'seam_axes': list(status.seam_axes),
            'measure': self.allow_publication is not None,
            'compare': comparison.compare,
            'incumbent': comparison.incumbent,
            'incumbent_excess': comparison.excess})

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
                status.seam_axes = symmetry.enabled_axes()
            bm = bmesh.from_edit_mesh(mesh)
            check_deadline(deadline, 'preparing the circle input')
            coordinate_only = self.interior in ('CIRCULARIZE', 'SMOOTH')
            if not coordinate_only:
                patch_plan.refuse_shape_keys(bm)
                _ = acquisition.undo_damage(lambda selection: selection,stray_faces.find,
                                            batch_region_input.hole_rims,deadline)
            else:
                acquisition.restore(None)
            reflection_rows = acquisition.reflection_input(deadline)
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
                                                      if reflection_rows else None),
                                         resolution=resolution)
                plan = Replacement.coordinate_plan(bm, positions)
            else:
                donor_source = acquisition.donor_input()
                settings = self.finishing(context, status) if using_native() else None
                finishing = batch_rebuild.finishing.set(settings)
                try:
                    with (score_weights.applied(self.score_weights),
                          batch_surface_rows.surface_fit(batch_surface_rows.surface_tolerance.get(),
                                                         score_weights.surface_weight(self.score_weights),
                                                         exact=preferences.improved_matching(context),
                                                         fan=self.requests_fan(),
                                                         stretch=preferences.stretch_relaxation(context))):
                        plan = filled_circle(
                            bm, self.interior if self.interior in ('CONCENTRIC', 'CONCENTRIC_GRID')
                            else 'ADAPTIVE', self.surrounding_layers, self.goal_shape, status,
                            patch=patch, allow_tris=self.allow_tris,
                            relax_interior=self.relax_interior, deadline=deadline, data=data,
                            diffusion=acquisition.diffusion_input(), donor_source=donor_source,
                            constraints=Constraints(data, reflection_rows, deadline),
                            resolution=resolution)
                finally:
                    batch_rebuild.finishing.reset(finishing)
                try:
                    if plan.finish is not None:
                        batch_rebuild.report_finish(plan.finish, status)
                        if plan.finish.refusal == FOLDED_FILL:
                            raise folded_refusal(plan.finish.fold_vertices)
                        if plan.finish.refusal is not None:
                            raise RefusedInput(plan.finish.refusal)
                    elif plan.publication is not None and using_native():
                        raise ValueError('The Rust helper returned a circle without finishing it')
                except BaseException:
                    plan.free()
                    raise
            patch = resolution.patch
            assert patch is not None
            if (made := plan.publication) is not None:
                # Flat faces across a curved circle lose area too, so measure the finished fill.
                status.area_change = batch_area.Region(
                    made.phase.data, made.phase.created_faces[0], []).evaluate({})/patch.area-1
            if coordinate_only:
                selected = data.source.flags['.select_poly']
                count = sum(bool(selected.item(f)) for f in patch.face_indices)
                if 0 < count < len(patch.face_indices):
                    status.repair_faces = len(patch.face_indices)
                    status.included_faces = status.repair_faces-count
        except CalculationLimit as error:
            if self.publication_started:
                raise
            if acquisition is not None:
                acquisition.locate(error)
            self.stop_at_limit(start, error)
            return {'FINISHED'}
        except RefusedInput as error:
            if self.publication_started:
                raise
            self.clear_density_scan()
            status.record_projection_evidence(error)
            if str(error).startswith(FOLDED_FILL):
                error = folded_refusal(error.vertices, 'The fill folds sharply where the surface is smooth. '
                                    + 'Try another Interior or a broader selection.')
            if acquisition is not None:
                acquisition.locate(error)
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
            plan.apply(bm)
            if plan.coordinates is None:
                if plan.publication is not None:
                    self.result_publication = plan.publication.clone()
        finally:
            plan.free()
        self.finish_density(status)
        self.note_circle(status, patch)
        if acquisition is not None and (note := acquisition.note()):
            self.shape_note += ' '+note
        bmesh.update_edit_mesh(mesh, loop_triangles=True,
                               destructive=not coordinate_only)
        return {'FINISHED'}
