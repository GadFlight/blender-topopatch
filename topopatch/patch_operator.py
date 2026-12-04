"""Patch operations with surface, boundary and surrounding relaxation controls."""
from . import publication
from .batch_data import CoordinatePlan
from .recovery_identity import editable_schema_poll
from time import monotonic
from collections.abc import Callable
from contextlib import nullcontext
from typing import TYPE_CHECKING, ClassVar, Literal, final, override
import bmesh
from bmesh.types import BMesh
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy.types import Context, UILayout
from bpy.ops import OperatorResult
from .diagnostics import recorded
from .density_controls import DensityOperation
from .recovery import retain_relaxation
from .geometry import CalculationLimit, CircleRetry, Reason
from .interiors import Replacement
from .mesh_utils import INTERNAL_ERROR, RefusedInput, RegistrationOption, edit_mesh
from .budget import BudgetOperation, fill_search, EXPANSION, TRIS, REPAIR_INTERSECTIONS
from .patch_plan import PatchInterior, rebuild, refuse_shape_keys, relax_base
from .patch_result import BasePatch
from .surface import AUTOMATIC_COARSE_START, GoalShape, ProjectionStatus
from .batch_constraints import Constraints
from . import batch_input, batch_rebuild, batch_surface_rows, density_policy, fill_refinement, source_repair
from .batch_regions import Selection, edges_close_selection, largest_selection
from . import batch_region_input
from mathutils import Vector
from . import operation_ui


def draw_patch_controls(operator: BudgetOperation, layout: UILayout,
                        draw_interior: Callable[[UILayout], None], *,
                        relax_boundary: bool = False, already_relaxed: bool = False,
                        extra: tuple[str, ...] = ()) -> None:
    """Keep operation, recovery and relaxation in the same order for every patch command."""
    operation = layout.column(align=True)
    for name in extra:
        operation.prop(operator, name)
    draw_interior(operation)
    operation_ui.field(operation, operator, 'goal_shape', 'Goal Shape')
    operator.draw_budget(layout)
    box = layout.column(align=True)
    controls = box.row(align=True)
    controls.label(text='Relax:')
    if already_relaxed:
        row = controls.row()
        row.enabled = False
        row.label(text='Interior', icon='CHECKBOX_HLT')
    else:
        controls.prop(operator, 'relax_interior', text='Interior')
    row = controls.row()
    row.enabled = relax_boundary
    # Blender layouts address properties by name; only some of these operators declare this one.
    if 'relax_boundary' in operator.as_keywords():
        row.prop(operator, 'relax_boundary', text='Boundary')
    else:
        row.label(text='Boundary', icon='CHECKBOX_DEHLT')
    operation_ui.field(box, operator, 'surrounding_layers', 'Relax Outward')

class PatchOperation(BudgetOperation):
    publication_started: bool = False
    result_coordinates: CoordinatePlan | None = None
    result_publication: publication.Publication | None = None
    """Shared surface settings, planning, diagnostics and native history publication."""
    base_patch: BasePatch | None = None
    capture_planning_input: ClassVar[bool] = True
    if TYPE_CHECKING:
        use_largest_patch: bool = False
        search_limited: bool
        shape_note: str = ''
        result_warning: str
        allow_repair_intersections: bool = False
        surface_tolerance: float = .5
        goal_shape: GoalShape = 'ORIGINAL'
        boundary_changed: bool = False
        density_station: float = 0.
        density_scan: int = 0
        density: float = 1.0
        relax_interior: bool = False
        surrounding_layers: int = 0
        relax_boundary: bool = False
    else:
        use_largest_patch: BoolProperty(name='Select Largest Patch', options={'SKIP_SAVE'},
            description='Retry this operation using the largest connected part of the original selection')
        allow_repair_intersections: BoolProperty(name='Repair Intersections',options={'SKIP_SAVE'},
            description='Separate crossing faces in local neighborhoods. The rim and adjoining vertices can move')
        surface_tolerance: FloatProperty(name='Surface Tolerance',default=.5,min=.01,soft_max=3.,
            precision=2,options={'SKIP_SAVE'},description='Maximum sampled surface gap in fitted face widths; '
            + '1 allows one width. Higher values allow a looser approximation')
        goal_shape: EnumProperty(
            options={'SKIP_SAVE'}, name='Goal Shape', default='ORIGINAL', items=[
                ('FLAT', 'Flat', 'Flat interior with the existing boundary fixed'),
                ('DOME', 'Dome', 'Parabolic cap using the original center height'),
                ('ORIGINAL', 'Original Surface', 'Project onto the captured original surface')])
        shape_note: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        boundary_changed: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
        density: FloatProperty(name='Density', default=1., min=2.**-126, precision=3,
            options={'SKIP_SAVE'}, description='Requested face count relative to the original patch')
        relax_interior: BoolProperty(name='Relax Interior', default=False, options={'SKIP_SAVE'},
            description='Apply Relax Patch to the finished interior, keeping its boundary and '
                        + 'connections')
        surrounding_layers: IntProperty(
            options={'SKIP_SAVE'}, name='Surrounding Relaxation', default=0, min=0,
            description='Outer edge layers to smooth; Flat goals allow full 3D movement; '
                                    + '0 keeps the surrounding vertices fixed')
        relax_boundary: BoolProperty(
            options={'SKIP_SAVE'}, name='Relax Boundary', default=False,
            description='Smooth boundary positions while preserving their ' + 'connections')

    @classmethod
    def poll(cls, context: Context) -> bool:
        return editable_schema_poll(cls, context)

    def draw(self, context: Context) -> None:
        if self.layout is None:
            return
        self.draw_status(self.layout, context)
        if self.use_largest_patch or self.result_status().select_largest:
            self.layout.prop(self, 'use_largest_patch', toggle=True)
        draw_patch_controls(self, self.layout, self.draw_interior, relax_boundary=True,
                            already_relaxed=self.mode() == 'RELAX')

    def mode(self) -> PatchInterior:
        return 'RELAX'

    @override
    def recovery_layers(self) -> int | None:
        return self.surrounding_layers

    @override
    def recovery_topology(self) -> bool:
        return self.mode() != 'RELAX' and self.result_coordinates is None

    @override
    def keeps_input_selection(self) -> bool:
        return self.mode() == 'RELAX'

    @override
    def note_result(self, note: str, _repair_note: str, /) -> None:
        self.shape_note = note

    @override
    def result_note(self) -> str:
        return self.shape_note

    def draw_interior(self, _layout: UILayout) -> None:
        pass

    @override
    def topology_allowances(self) -> int:
        return (REPAIR_INTERSECTIONS
                if self.allow_repair_intersections and self.goal_shape=='ORIGINAL' else 0)

    @override
    def apply_topology_allowances(self, mask: int) -> None:
        self.allow_repair_intersections = bool(mask & REPAIR_INTERSECTIONS)

    def replacement_options(self) -> tuple[bool, bool]:
        return False, False

    def adaptive_spacing(self) -> int:
        return 1

    def resolve_spacing(self, _status: ProjectionStatus) -> None:
        """Resolve automatic invocation controls after success or refusal."""

    def capture_base(self, base: BasePatch) -> None:
        self.base_patch = base

    def plan_patch(self, live: BMesh, mode: PatchInterior, status: ProjectionStatus,
                   deadline: float | None,
                   acquisition: batch_input.Acquisition) -> tuple[Replacement, int]:
        """Plan privately from `live`; the count is passed to `result_prefix`."""
        allow_tris, allow_boundary_adaptation = self.replacement_options()
        if mode != 'RELAX':
            refuse_shape_keys(live)  # Before the donor capture, which the refusal would waste.
        selection = acquisition.region_input()
        if self.use_largest_patch:
            domain = max(i for i, active in enumerate(
                acquisition.source_context().tool_settings.mesh_select_mode) if active)
            selection = largest_selection(selection, domain)
        constraints = Constraints(selection.data, acquisition.reflection_input(deadline), deadline)
        density_scale = 1.
        reference_area = 0.
        reference_count = 0
        density = status.density_factor
        if isinstance(self,Topopatch) and density is not None and self.goal_shape=='ORIGINAL':
            try:
                bands = batch_region_input.bands(selection,deadline)
                if bands is None:
                    resolved = batch_region_input.regions(selection,deadline,allow_holes=True)
                    images = batch_region_input.images(selection.data,resolved,constraints.maps,deadline,
                                                       replacement=True)
                    active = {f for image in images for f in image.faces}
                else:
                    matched,_,_ = batch_rebuild.resolve_reflected_bands(
                        selection.data,bands,constraints,deadline)
                    active = {f for _,faces in matched for f in faces}
            except CalculationLimit:
                raise
            except RefusedInput:
                pass  # Let the planner diagnose the input.
            else:
                measured = density_policy.reference(selection.data,active,deadline)
                if measured is not None:
                    source_area,reference_area = measured
                    reference_count = len(active)
                    density_scale = reference_area*reference_count/source_area
        moved: dict[int,Vector]={}
        note=''
        unrepaired: RefusedInput | None=None
        # Flat and Dome rebuild the interior from the border, so they need no repair.
        if self.topology_allowances() & REPAIR_INTERSECTIONS:
            try:
                members = None
                if edges_close_selection(selection.data):
                    # A selected closed edge loop owns the enclosed faces even when
                    # Blender flags only the faces whose own edges were all selected.
                    try:
                        bands = batch_region_input.bands(selection,deadline)
                        regions = (bands if bands is not None else
                                   batch_region_input.regions(selection,deadline,allow_holes=True))
                        members = {f for _,faces in regions for f in faces}
                    except CircleRetry:
                        pass  # The planner owns selection refusals.
                moved=constraints.checked(source_repair.repair(selection.data,deadline,members=members))
                if moved and constraints.maps:
                    source_repair.validate_reflection(selection.data,moved,deadline)
            except CalculationLimit:
                raise
            except RefusedInput as error:
                # The allowance permits a repair. Its refusal must not cost a fill that
                # planning can make from the selection as it is.
                moved,unrepaired={},error
            if moved:
                shift=max((p-selection.data.point(v)).length for v,p in moved.items())
                note=(f'Repaired intersecting source faces in a neighborhood of {len(moved)} vertices. '
                      + f'Maximum vertex movement {shift:.4g} mesh units.')
                kept=mode=='RELAX' and not self.surrounding_layers and not self.relax_boundary
                if (not kept and status.inset_density and density is not None and not status.density_scan
                        and density_policy.count_target(density,density_scale,reference_count,numeric=True)==1.
                        and not self.relax_interior and not self.surrounding_layers and not self.relax_boundary):
                    # Keeping connectivity requires every reflected face to match.
                    # A replacement can match by border alone and rebuild the interior.
                    try:
                        resolved=batch_region_input.regions(selection,deadline,allow_holes=True)
                        images=batch_region_input.images(selection.data,resolved,constraints.maps,deadline)
                    except CalculationLimit:
                        raise
                    except RefusedInput:
                        pass
                    else:
                        faces={f for image in images for f in image.faces}
                        if faces and all(len(selection.data.corners(f))==4 for f in images[0].faces):
                            count=len(faces)
                            status.density_counts=((count,count),)
                            if reference_area:
                                updated = selection.data.updated({v:(p.x,p.y,p.z) for v,p in moved.items()})
                                status.density_reference = (density_scale,density,reference_area)
                                status.density_match = density_policy.physical_fit(updated,faces,reference_area/density)
                            kept=True
                if kept:
                    plan=Replacement.coordinate_plan(live,moved)
                    self.result_coordinates=plan.coordinates
                    self.shape_note=note
                    return plan,1
                selection=Selection(selection.data.updated({v:(p.x,p.y,p.z) for v,p in moved.items()}))
                constraints=Constraints(selection.data,constraints.maps,deadline)
        known = density_policy.known_station.get()
        known_token = density_policy.known_station.set(None if known is None else
            density_policy.count_target(known,density_scale,reference_count))
        if density is not None:
            status.density_factor = density_policy.count_target(
                density,density_scale,reference_count,numeric=not status.density_scan)
            if reference_area:
                status.density_unit_area = reference_area/density_scale
        try:
            automatic = mode=='ADAPTIVE' and status.coarse_auto and density is None
            # Auto can spend its search budget comparing levels after its first valid fill.
            with fill_refinement.scope(False) if automatic else nullcontext():
                plan,count=rebuild(live, mode, deadline, status=status,
                               goal_shape=self.goal_shape, flat_for_holes=True,
                               allow_tris=allow_tris, allow_boundary_adaptation=allow_boundary_adaptation,
                               cleanse_border=self.allow_cleanse_border,
                               preserve_materials=isinstance(self,Topopatch) and not self.allow_material_changes,
                               surrounding_layers=self.surrounding_layers,
                               relax_boundary=self.relax_boundary, relax_interior=self.relax_interior,
                               capture_base=self.capture_base, selection=selection,
                               donor_source=acquisition.donor_input() if mode!='RELAX' else None, constraints=constraints)
        except CalculationLimit:
            raise
        except RefusedInput as error:
            if unrepaired is not None:
                # Neither the repair nor the unrepaired selection gave a fill: the
                # repair's refusal names the crossing faces.
                raise unrepaired from error
            raise
        finally:
            density_policy.known_station.reset(known_token)
        if density is not None and reference_area:
            fitted = status.fitted_density()
            target = fitted*density_scale if fitted is not None and status.density_scan else density
            status.density_reference = (density_scale,target,reference_area)
            if self.base_patch is not None:
                self.base_patch.status.density_reference = status.density_reference
        if unrepaired is not None:
            note=f'Continued without repairing the selection. {unrepaired}'
        self.shape_note=note
        if moved and plan.coordinates is not None:
            moved.update(plan.coordinates.vectors())
            plan.coordinates=CoordinatePlan.from_positions(moved)
        return plan,count

    def validate_settings(self) -> None:
        """Reject unsupported controls before either fresh planning or cached adjustment."""

    def result_prefix(self, count: int, mode: PatchInterior) -> str:
        if count <= 1:
            return ''
        return f"{count} patches {'relaxed' if mode == 'RELAX' else 'rebuilt'}. "

    @recorded
    @retain_relaxation
    @fill_search
    def execute(self, context: Context) -> OperatorResult:
        mode = self.mode()
        self.shape_note = ''
        self.boundary_changed = False
        mesh = edit_mesh(context)
        start = monotonic()
        deadline = self.begin_attempt(context, start)
        spacing = self.adaptive_spacing()
        status = ProjectionStatus(guided_search=True, coarse_auto=spacing < 0,
            coarse_spacing=AUTOMATIC_COARSE_START if spacing < 0 else spacing)
        if isinstance(self,AdaptivePatch):
            if self.interior in ('CONCENTRIC','CONCENTRIC_GRID'):
                status.loops = self.loops
            self.configure_density(status)
        acquisition: batch_input.Acquisition | None = None
        try:
            self.validate_settings()
            acquisition = batch_input.acquire(self, context)
            if not self.allow_cross_mirror and not self.ignoring_symmetry:
                settings = acquisition.state.symmetry_settings
                assert settings is not None
                status.seam_axes = tuple(i for i in range(3) if settings[i])
            live = bmesh.from_edit_mesh(mesh)
            if self.base_patch is not None:
                prior=self.prior_relax_publication
                trial=self.base_patch.copy() if prior is not None else self.base_patch
                try:
                    plan,count=relax_base(trial,self.surrounding_layers,self.relax_boundary,deadline,
                        constraints=Constraints(acquisition.state.mesh,acquisition.reflection_input(deadline),deadline),
                        smoothed_on=acquisition.state.mesh if self.relax_interior else None,
                        original_surface=self.goal_shape=='ORIGINAL' and not trial.status.original_disabled,
                        refresh_interior=prior is not None)
                except (CircleRetry,CalculationLimit) as error:
                    if prior is None:
                        raise
                    plan,count=Replacement.topology_plan(live,prior.clone()),self.base_patch.count
                    self.base_patch.status.relaxation_fraction=0.
                    self.shape_note=f'Interior vertices kept their previous positions. {error}'
                else:
                    if trial is not self.base_patch:
                        self.base_patch.free()
                        self.base_patch=trial
                finally:
                    if trial is not self.base_patch:
                        trial.free()
                status = self.base_patch.status
            else:
                with batch_surface_rows.tolerance(self.surface_tolerance if status.inset_density
                                                    else batch_surface_rows.STANDARD_TOLERANCE):
                    plan, count = self.plan_patch(live, mode, status, deadline, acquisition)
            try:
                if status.density_reference is not None and plan.publication is not None:
                    _,target,reference_area = status.density_reference
                    phase = plan.publication.phase
                    created = {f for rows in phase.created_faces for f in rows}
                    status.density_match = density_policy.physical_fit(phase.data,created,reference_area/target)
                    if status.inset_density and density_policy.concentrated_refinement(
                            status.density_match,status.density_counts,status.density_sizes):
                        raise RefusedInput(density_policy.CONCENTRATED_REFINEMENT)
                if plan.coordinates is not None:
                    if len(plan.coordinates.indices):
                        constraints = Constraints(acquisition.state.mesh,
                                                  acquisition.reflection_input(deadline), deadline)
                        plan.coordinates = constraints.checked_plan(plan.coordinates)
                    if status.source_retained:
                        self.result_coordinates = plan.coordinates
                    moved = plan.coordinates.moved_count(acquisition.state.mesh.source.positions)
                    unit = 'vertex' if moved == 1 else 'vertices'
                    self.shape_note = (self.shape_note+' ' if self.shape_note else '') + ('Kept the original topology at the requested face count.'
                        if status.source_retained and not status.source_comparisons and status.density_factor==1. else
                        'A generated layout reproduced the original exactly. No distinct replacement was scored.'
                        if status.source_retained and not status.source_comparisons else
                        f'Kept original topology after scoring {status.source_comparisons} distinct ' +
                        ('replacement.' if status.source_comparisons==1 else 'replacements.') if status.source_retained else
                        f'Moved {moved} {unit}.' if moved else 'No vertices moved with these settings.')
                elif mode == 'RELAX':
                    raise ValueError('Relax planning must return a coordinate publication plan')
            except BaseException:
                plan.free()
                raise
        except CalculationLimit as error:
            self.stop_at_limit(start, error)
            return {'FINISHED'}
        except RefusedInput as error:
            if isinstance(self,AdaptivePatch):
                self.clear_density_scan()
            message = status.failure_message(error)
            if isinstance(error,CircleRetry) and error.reasons & Reason.LISTS_LAYOUTS:
                message = message.replace(batch_rebuild.NO_LAYOUT,
                    'Topopatch rejected the generated fills it tried. ',1)
            self.show_failure(context, error, message)
            return {'FINISHED'}
        except ValueError as error:
            self.show_failure(context, error, INTERNAL_ERROR + str(error))
            return {'FINISHED'}
        finally:
            if acquisition is not None:
                acquisition.close()
            self.resolve_spacing(status)
        if status.original_disabled:
            self.goal_shape = 'FLAT'
        self.boundary_changed = status.adapted_faces > 0 or status.preserved_faces > 0
        self.search_limited = status.search_limited
        publication = plan.publication
        try:
            if (plan.publication is not None
                    and not self.admits_publication(context, plan.publication)):
                return {'FINISHED'}
            self.publication_started = True
            _ = plan.apply(live)
            if plan.coordinates is None:
                if plan.publication is not None:
                    self.result_publication = plan.publication.clone()
        finally:
            plan.free()
        bmesh.update_edit_mesh(mesh, loop_triangles=True, destructive=mode != 'RELAX')
        if isinstance(self, AdaptivePatch):
            self.finish_density(status)
        self.shape_note = ' '.join(part for part in (self.shape_note, status.message()) if part)
        self.result_warning = status.warning(triangle_fan=mode == 'CONCENTRIC')
        self.shape_note = (self.result_prefix(count, mode) + self.shape_note).strip()
        if not self.shape_note and publication is not None:
            faces = sum(len(rows) for rows, selected in zip(
                publication.phase.created_faces, publication.selected, strict=True) if selected)
            self.shape_note = f'Rebuilt {faces} ' + ('face.' if faces == 1 else 'faces.')
        return {'FINISHED'}


class AdaptivePatch(PatchOperation, DensityOperation):
    """Interior selection shared by the operators offering Adaptive Fill and Adaptive Density."""
    def get_coarse_auto(self) -> bool:
        return self.coarse_spacing < 0

    def set_coarse_auto(self, value: bool) -> None:
        self.coarse_spacing = -1 if value else max(1, self.coarse_spacing)

    if TYPE_CHECKING:
        interior: PatchInterior | Literal['DENSITY','INSET_DENSITY'] = 'ADAPTIVE'
        allow_tris: bool = False
        coarse_spacing: int = -1
        coarse_auto: bool = True
        loops: int = -1
    else:
        loops: IntProperty(name='Loops',default=-1,min=-1,soft_max=16,options={'SKIP_SAVE'},
            description='Number of concentric quad rings; -1 chooses automatically')
        coarse_auto: BoolProperty(name='Auto', options={'SKIP_SAVE'},
            description='Choose coarseness automatically',
            get=get_coarse_auto, set=set_coarse_auto)
        coarse_spacing: IntProperty(options={'SKIP_SAVE'}, name='Coarseness', default=-1,
            min=-1, soft_min=0, description='Initially chosen automatically; -1 repeats '
                                            + 'automatic choice; '
            + '0 uses Simple Fill; boundary edges grouped for coarse layout search; '
            + '1 uses full-resolution Adaptive. Larger values can change flow; the boundary '
              + 'stays fixed')
        allow_tris: BoolProperty(
            options={'SKIP_SAVE'}, name='Allow Tris', default=False,
            description='Permit one triangle per odd-boundary patch; keep an even rim quad-only')

    @override
    def apply_topology_allowances(self, mask: int) -> None:
        super().apply_topology_allowances(mask)
        self.allow_tris = bool(mask & TRIS)

    @override
    def topology_allowances(self) -> int:
        return super().topology_allowances() | (TRIS if self.allow_tris else 0)

    @override
    def mode(self) -> PatchInterior:
        if self.interior in ('DENSITY','INSET_DENSITY'):
            return 'ADAPTIVE'
        return 'GRID' if self.interior == 'ADAPTIVE' and self.coarse_spacing == 0 else self.interior

    @override
    def compares_grid_quality(self) -> bool:
        return self.interior == 'ADAPTIVE' and self.coarse_spacing == 0

    @override
    def density_interior(self) -> str:
        return self.interior

    @override
    def adaptive_spacing(self) -> int:
        return self.coarse_spacing if self.interior == 'ADAPTIVE' else 1

    @override
    def resolve_spacing(self, status: ProjectionStatus) -> None:
        if status.coarse_auto and len(status.coarse_used) > 0 and self.failure_reason == '':
            self.coarse_spacing = status.coarse_used[0]
        elif status.coarse_auto and status.material_coarse_retained and status.coarse_start is not None and not self.failure_reason:
            self.coarse_spacing = status.coarse_start

    @override
    def draw_interior(self, layout: UILayout) -> None:
        layout.prop(self, 'interior')
        self.draw_density(layout)
        if self.interior=='INSET_DENSITY' and self.goal_shape=='ORIGINAL':
            layout.prop(self,'surface_tolerance')
        if self.interior in ('CONCENTRIC','CONCENTRIC_GRID'):
            layout.prop(self,'loops')
        if self.interior == 'ADAPTIVE':
            operation_ui.coarseness(layout, self, self.coarse_auto)


@final
class Topopatch(AdaptivePatch):
    bl_idname: ClassVar[str] = 'mesh.topopatch'
    bl_label: ClassVar[str] = 'Topopatch'
    bl_description: ClassVar[str | None] = ('Rebuild selected patch connectivity while preserving '
                                            + 'its boundary and fitting the requested surface')
    bl_options: ClassVar[set[RegistrationOption]] = {'REGISTER', 'UNDO'}

    @override
    def apply_topology_allowances(self, mask: int) -> None:
        super().apply_topology_allowances(mask)
        self.allow_boundary_adaptation = bool(mask & EXPANSION)

    @override
    def topology_allowances(self) -> int:
        return super().topology_allowances() | (
            EXPANSION if self.allow_boundary_adaptation else 0)

    if TYPE_CHECKING:
        allow_boundary_adaptation: bool = False
    else:
        interior: EnumProperty(options={'SKIP_SAVE'}, name='Interior', default='ADAPTIVE', items=[
            ('ADAPTIVE', 'Adaptive Fill', 'Search pure-quad transitions and outside loop connections', 0),
            ('INSET_DENSITY', 'Adaptive Density', 'Fit surface density with whole-region inset rows', 4),
            ('CONCENTRIC', 'Inset', 'Nested rings ending at one central point', 2),
            ('CONCENTRIC_GRID', 'Inset Grid', 'Parallel inset rings with a grid core', 3),
            ('DENSITY', 'Alt Density', 'Target an original-patch face-count multiplier', 1)])
        allow_boundary_adaptation: BoolProperty(
            options={'SKIP_SAVE'}, name='Allow Boundary Adaptation', default=False,
            description='For an odd rim, include adjacent triangles in the repair when possible')

    @override
    def replacement_options(self) -> tuple[bool, bool]:
        return self.allow_tris, self.allow_boundary_adaptation


@final
class RelaxPatch(PatchOperation):
    bl_idname: ClassVar[str] = 'mesh.topopatch_relax_patch'
    bl_label: ClassVar[str] = 'Relax Patch'
    bl_description: ClassVar[str | None] = (
        'Redistribute selected patch vertices while preserving their connections, with '
        + 'optional boundary and surrounding relaxation')
    bl_options: ClassVar[set[RegistrationOption]] = {'REGISTER', 'UNDO'}
