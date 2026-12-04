"""Reshape and replace selected circular patches without seed growth or guide cuts."""
from .budget import fill_search
from . import publication
from .geometry_core import remaining_seconds, native_call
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
from .exact_patch import ExactPatch, selected_patch, proposed_area
from .batch_data import MeshData, Integers
from .batch_constraints import Constraints
from .analysis_engine import current_engine,using_native
from . import batch_circle_shape as circle_shape
from . import batch_data
from . import mesh_snapshot
from .interiors import Replacement, replacement
from . import patch_plan
from .surface import GoalShape, ProjectionStatus
from . import batch_input
from . import batch_regions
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
                 exact: bool = False) -> dict[int, Vector]:
    """Plan coordinate phases without installing them; preserve the source and seed selection."""
    check_deadline(deadline, 'preparing the circle')
    if data is None:
        data = (diffusion.repair.data if diffusion is not None and diffusion.repair is not None
                else constraints.data if constraints is not None else
                MeshData(mesh_snapshot.capture_prepared(bm, 0)))
    if constraints is not None and not constraints.maps:
        constraints = None
    patch = patch or selected_patch(data, () if constraints is None else constraints.maps,
                                     deadline=deadline)
    owned = circle_shape.plan(data, patch, goal_shape,
        projection_status, smooth=smooth, constraints=constraints, diffusion=diffusion,
        deadline=deadline,relax=relax_interior,layers=surrounding_layers,exact=exact)
    return owned.positions


def adaptive_circle(bm: BMesh, surrounding_layers: int,
                    goal_shape: GoalShape,
                    status: ProjectionStatus, *, patch: ExactPatch | None = None,
                    allow_tris: bool = False,
                    relax_interior: bool = False, deadline: float | None = None,
                    data: MeshData | None = None,
                    diffusion: batch_diffusion.Context | None = None,
                    donor_source: recovery_mesh.MeshState | None = None,
                    constraints: Constraints | None = None) -> Replacement:
    """Compose Smooth Circle and ordinary Topopatch without publishing the intermediate."""
    data = data or (constraints.data if constraints is not None else
                    MeshData(mesh_snapshot.capture_prepared(bm, 0)))
    if constraints is None:
        constraints = Constraints(data, (), deadline)
    patch = patch or selected_patch(data, constraints.maps, deadline=deadline, replacement=True)
    prepared_status = ProjectionStatus()
    if using_native() and patch.native is not None:
        owned=circle_shape.prepared(data,patch,goal_shape,
            prepared_status,True,constraints,diffusion,deadline,False,0)
        engine=current_engine()
        assert engine is not None
        with native_call('checking the prepared circle', retry=True):
            owned.verify_area(remaining_seconds(deadline))
        preparation = batch_data.Preparation.retained(owned, data.source.flags)
    else:
        positions = reshape_circle(bm, goal_shape=goal_shape,
            projection_status=prepared_status, patch=patch,
            smooth=True, deadline=deadline, diffusion=diffusion, data=data, constraints=constraints)
        positions = constraints.checked(positions)
        if abs(proposed_area(data, tuple(patch.face_indices), positions)/patch.area-1) > 5e-6:
            raise CircleRetry('The prepared circle does not preserve the requested area.')
        preparation=batch_data.Preparation.capture(positions,set(patch.face_indices),original=data.source.flags)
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
    status.missed += prepared_status.missed
    status.outside += prepared_status.outside
    status.projection_started |= prepared_status.projection_started
    return plan


class CircleOperation(CircleOptions):
    publication_started: bool = False
    result_publication: publication.Publication | None = None
    """Preparation, planning, publication and recovery for Exact Circle interiors."""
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
            patch = self.circle_input(data, reflection_rows, deadline)
            if coordinate_only:
                positions = reshape_circle(bm, self.surrounding_layers,
                                         self.goal_shape, projection_status=status, patch=patch,
                                         smooth=self.interior == 'SMOOTH',
                                         relax_interior=self.relax_interior, deadline=deadline,
                                         diffusion=acquisition.diffusion_input(), data=data,
                                         constraints=(Constraints(data, reflection_rows, deadline)
                                                      if reflection_rows else None), exact=True)
                plan = Replacement.coordinate_plan(bm, positions)
            else:
                donor_source = acquisition.donor_input()
                plan = (replacement(
                    bm, self.interior,
                    self.surrounding_layers, self.goal_shape, projection_status=status,
                    patch=patch,
                    relax_interior=self.relax_interior, allow_tris=self.allow_tris,
                    deadline=deadline, donor_source=donor_source, data=data,
                    constraints=(Constraints(data, reflection_rows, deadline)
                                 if reflection_rows else None))
                    if self.interior in ('CONCENTRIC', 'CONCENTRIC_GRID')
                    else adaptive_circle(bm, self.surrounding_layers,
                                         self.goal_shape, status, patch=patch,
                                         allow_tris=self.allow_tris,
                                         relax_interior=self.relax_interior, deadline=deadline,
                                         data=data,
                                         diffusion=acquisition.diffusion_input(),
                                         donor_source=donor_source,
                                         constraints=Constraints(data, reflection_rows, deadline)))
        except CalculationLimit as error:
            if self.publication_started:
                raise
            self.stop_at_limit(start, error)
            return {'FINISHED'}
        except RefusedInput as error:
            if self.publication_started:
                raise
            self.clear_density_scan()
            self.show_failure(context, error, status.failure_message(error, flat_label='Flat Circle'))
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
                    and not self.admits_publication(context, plan.publication)):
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
