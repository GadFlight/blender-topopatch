# SPDX-License-Identifier: CC0-1.0
"""Patch operations with surface, boundary and surrounding relaxation controls."""
from . import candidate_audit, fill_score, preferences, publication
from .batch_data import CoordinatePlan, MeshData
from .recovery_identity import editable_schema_poll
from time import monotonic
from collections.abc import Callable
from contextvars import Token
from typing import TYPE_CHECKING, ClassVar, Literal, final, override
import bmesh
from bmesh.types import BMesh
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy.types import Context, UILayout
from bpy.ops import OperatorResult
from .diagnostics import DensityFit, recorded
from .density_controls import DensityOperation
from .recovery import fit_changed, retain_relaxation
from .geometry import CalculationLimit, CircleRetry, Reason
from .interiors import Replacement
from .analysis_engine import using_native
from .mesh_utils import INTERNAL_ERROR, RefusedInput, RegistrationOption, edit_mesh
from .budget import BudgetOperation, fill_search, EXPANSION, TRIS, REPAIR_INTERSECTIONS
from .patch_plan import PatchInterior, rebuild, refuse_shape_keys, relax_base
from .patch_result import BasePatch
from .surface import AUTOMATIC_COARSE_START, GoalShape, ProjectionStatus
from .batch_constraints import Constraints
from . import batch_input, batch_rebuild, batch_surface_rows, density_policy, source_repair
from .batch_regions import Selection, edges_close_selection, largest_selection
from . import batch_region_input, batch_region_plan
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
    if isinstance(operator, AdaptivePatch):
        operation_ui.field(operation, operator, 'search_effort', 'Search Effort')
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
    if isinstance(operator, AdaptivePatch):
        operation_ui.field(box, operator, 'surface_tolerance', 'Surface Fit Target')
        operation_ui.field(box, operator, 'surface_fit_weight', 'Surface Fit Weight')

def repair_note(source: MeshData, moved: dict[int,Vector]) -> str:
    """The shape note of a Repair Intersections pass that moved `moved` on `source`."""
    shift=max((p-source.point(v)).length for v,p in moved.items())
    return (f'Repaired intersecting source faces in a neighborhood of {len(moved)} vertices. '
            + f'Maximum vertex movement {shift:.4g} mesh units.')

class PatchOperation(BudgetOperation):
    """Shared surface settings, planning, diagnostics and native history publication."""

    def density_edited(self, _context: Context) -> None:
        self.density_walk = 0.

    publication_started: bool = False
    result_coordinates: CoordinatePlan | None = None
    result_publication: publication.Publication | None = None
    base_patch: BasePatch | None = None
    capture_planning_input: ClassVar[bool] = True
    if TYPE_CHECKING:
        search_effort: Literal['FIRST', 'EXHAUST', 'SINCERE'] = 'SINCERE'
        use_largest_patch: bool = False
        search_limited: bool
        shape_note: str = ''
        result_warning: str
        allow_repair_intersections: bool = False
        surface_tolerance: float = batch_surface_rows.STANDARD_TOLERANCE
        goal_shape: GoalShape = 'ORIGINAL'
        boundary_changed: bool = False
        density_station: float = 0.
        density_walk: float = 0.
        density_scan: int = 0
        density: float = 1.0
        relax_interior: bool = False
        surrounding_layers: int = 0
        relax_boundary: bool = False
    else:
        search_effort: EnumProperty(name='Search Effort', default='SINCERE', options={'SKIP_SAVE'},
            items=[
                ('FIRST', 'Accept First Found', 'Use the first valid fill'),
                ('EXHAUST', 'Exhaust Candidates or Budget', 'Compare eligible fills until the queue or time runs out, and require the surface fit target'),
                ('SINCERE', 'Sincere Effort', 'Search for a fill that meets the surface fit target and compare permitted border edits'),
            ])
        use_largest_patch: BoolProperty(name='Select Largest Patch', options={'SKIP_SAVE'},
            description='Retry this operation using the largest connected part of the original selection')
        allow_repair_intersections: BoolProperty(name='Repair Intersections',options={'SKIP_SAVE'},
            description='Separate crossing faces in local neighborhoods. The rim and adjoining vertices can move')
        surface_tolerance: FloatProperty(name='Surface Fit Target',default=batch_surface_rows.STANDARD_TOLERANCE,min=.01,soft_max=3.,
            precision=2,options={'SKIP_SAVE'},description='Maximum sampled surface gap relative to the fitted face width. Accept First Found can exceed it')
        goal_shape: EnumProperty(
            options={'SKIP_SAVE'}, name='Goal Shape', default='ORIGINAL', items=[
                ('FLAT', 'Flat', 'Flat interior with the existing boundary fixed'),
                ('DOME', 'Dome', 'Parabolic cap using the original center height'),
                ('ORIGINAL', 'Original Surface', 'Project onto the captured original surface')])
        shape_note: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        boundary_changed: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
        # Signed origin of the walk producing the displayed number. Zero means typed.
        density_walk: FloatProperty(default=0., options={'HIDDEN','SKIP_SAVE'})
        density: FloatProperty(name='Density', update=density_edited, default=1., min=2.**-126, precision=3,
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
    def effort_policy(self) -> tuple[bool, bool]:
        if not isinstance(self, AdaptivePatch):
            return super().effort_policy()
        return self.search_effort != 'EXHAUST', self.search_effort == 'FIRST'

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
        # The Rust helper measures the Density reference in the request's call (`region_fill.rs`).
        if (isinstance(self,Topopatch) and density is not None and self.goal_shape=='ORIGINAL'
                and not using_native()):
            try:
                # Use the same recovered borders as the fill, measuring the unrepaired source.
                request=batch_region_plan.Request(mode,flat_fallback=True,allow_tris=allow_tris,
                    surrounding_layers=self.surrounding_layers,relax_boundary=self.relax_boundary,
                    allow_boundary_adaptation=allow_boundary_adaptation,cleanse_border=self.allow_cleanse_border,
                    allow_hidden_border=self.allow_whatever_works)
                route=batch_rebuild.python_route(live,selection,request,constraints,None,status.snapshot(),deadline)
                active=({f for _,faces in route.bands for f in faces} if route.kind=='BAND' else
                        {f for image in route.images for f in image.faces})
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
        repaired: batch_rebuild.Repair | None = None
        repair_token: Token[batch_rebuild.Repair | None] | None = None
        unrepaired_data = selection.data
        # Flat and Dome rebuild the interior from the border, so they need no repair.
        if self.topology_allowances() & REPAIR_INTERSECTIONS and using_native():
            # The Rust helper repairs in the request's call (`region_fill.rs`).
            repaired = batch_rebuild.Repair()
            repair_token = batch_rebuild.repair.set(repaired)
        elif self.topology_allowances() & REPAIR_INTERSECTIONS:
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
                note=repair_note(selection.data,moved)
                if mode=='RELAX' and not self.surrounding_layers and not self.relax_boundary:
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
                status.density_scale = density_scale
        try:
            plan,count=rebuild(live, mode, deadline, status=status,
                           goal_shape=self.goal_shape, flat_for_holes=True,
                           allow_tris=allow_tris, allow_boundary_adaptation=allow_boundary_adaptation,
                           cleanse_border=self.allow_cleanse_border,
                           allow_hidden_border=isinstance(self,Topopatch) and self.allow_whatever_works,
                           preserve_materials=isinstance(self,Topopatch),
                           allow_material_changes=isinstance(self,Topopatch) and self.allow_material_changes,
                           surrounding_layers=self.surrounding_layers,
                           relax_boundary=self.relax_boundary, relax_interior=False,
                           capture_base=self.capture_base, selection=selection,
                           donor_source=acquisition.donor_input() if mode!='RELAX' else None, constraints=constraints)
        except CalculationLimit:
            raise
        except RefusedInput as error:
            if repaired is not None:
                moved,unrepaired = repaired.moved,repaired.unrepaired
            if unrepaired is not None:
                error.diagnostic = '\n'.join(filter(None,(error.diagnostic,str(unrepaired),
                                                            unrepaired.diagnostic)))
                error.candidates += unrepaired.candidates
                if not error.vertices:
                    error.vertices = unrepaired.vertices
            if moved and isinstance(error,CircleRetry):
                error.args=(f'After intersection repair on the trial mesh, {str(error)}',)
            raise
        finally:
            density_policy.known_station.reset(known_token)
            if repair_token is not None:
                batch_rebuild.repair.reset(repair_token)
        if repaired is not None:
            moved,unrepaired = repaired.moved,repaired.unrepaired
            if moved:
                note=repair_note(unrepaired_data,moved)
                assert repaired.data is not None
                selection=Selection(repaired.data)
            if repaired.only:
                self.result_coordinates=plan.coordinates
                self.shape_note=note
                return plan,count
        if density is not None and reference_area:
            fitted = status.fitted_density()
            target = fitted*density_scale if fitted is not None and status.density_scan else density
            status.density_reference = (density_scale,target,reference_area)
            if self.base_patch is not None:
                self.base_patch.status.density_reference = status.density_reference
        if moved and self.base_patch is not None:
            self.base_patch.repaired_source=selection.data
        if unrepaired is not None:
            note=f'Continued without repairing the selection. {unrepaired}'
        self.shape_note=note
        if moved and plan.coordinates is not None:
            moved.update(plan.coordinates.vectors())
            plan.coordinates=CoordinatePlan.from_positions(moved)
        return plan,count

    def finishing(self, context: Context, status: ProjectionStatus) -> batch_rebuild.Finishing:
        """What this operation asks the Rust helper to do with the fill it publishes."""
        adaptive = isinstance(self, AdaptivePatch)
        compare, incumbent = self.publication_comparison or (False, None)
        return batch_rebuild.Finishing({
            'relax_interior': self.relax_interior,
            'original_surface': self.goal_shape == 'ORIGINAL',
            'fit_required': adaptive and self.search_effort != 'FIRST',
            'concentrated': adaptive and bool(self.density_scan) and status.inset_density,
            'plane_axes': self.plane_axes(context),
            'seam_axes': list(status.seam_axes),
            'measure': self.allow_publication is not None,
            'compare': compare,
            'incumbent': incumbent,
            'relax_boundary': self.relax_boundary,
            'grid_quality': self.compares_grid_quality()},
            density_reference=isinstance(self, Topopatch))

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
        weight = self.surface_fit_weight if isinstance(self, AdaptivePatch) else fill_score.DEFAULT_SURFACE_FIT_WEIGHT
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
            settings = self.finishing(context, status) if using_native() else None
            finishing = batch_rebuild.finishing.set(settings)
            try:
                with batch_surface_rows.surface_fit(self.surface_tolerance, weight):
                    if self.base_patch is not None:
                        prior=self.prior_relax_publication
                        base=self.base_patch
                        fit_source=base.repaired_source or acquisition.state.mesh
                        if prior is not None and settings is not None:
                            published,finish=batch_rebuild.finish_retained(prior,
                                base.fill_source or fit_source,base.status,settings.request,deadline)
                            plan,count=Replacement.topology_plan(live,published),base.count
                            plan.finish=finish
                        elif prior is not None:
                            plan,count=Replacement.topology_plan(live,prior.clone()),base.count
                        else:
                            plan,count=relax_base(base,self.surrounding_layers,self.relax_boundary,deadline,
                                constraints=Constraints(fit_source,acquisition.reflection_input(deadline),deadline),
                                original_surface=self.goal_shape=='ORIGINAL' and not base.status.original_disabled)
                        status = self.base_patch.status
                    else:
                        plan, count = self.plan_patch(live, mode, status, deadline, acquisition)
            finally:
                batch_rebuild.finishing.reset(finishing)
            try:
                finish = plan.finish
                if finish is not None:
                    # The Rust helper finished the fill in the request's call (`region_finish.rs`).
                    batch_rebuild.report_finish(finish,status)
                    if self.base_patch is not None and finish.density_reference is not None:
                        self.base_patch.status.density_reference = finish.density_reference
                    if isinstance(self, AdaptivePatch) and self.search_effort != 'FIRST':
                        self.search_limited = status.search_limited
                    if finish.refusal is not None:
                        raise RefusedInput(finish.refusal)
                elif plan.publication is not None and using_native():
                    raise ValueError('The Rust helper returned a fill without finishing it')
                elif self.relax_interior and plan.publication is not None:
                    # Python Code Only smooths the fill here.
                    raw=plan.publication
                    source=(self.base_patch.repaired_source if self.base_patch else None) or acquisition.state.mesh
                    try:
                        with batch_surface_rows.surface_fit(self.surface_tolerance, weight):
                            plan.publication=batch_rebuild.smooth_publication(raw,source,status,deadline,
                                self.goal_shape=='ORIGINAL' and not status.original_disabled,self.relax_boundary)
                    except (CircleRetry,CalculationLimit) as error:
                        status.relaxation_fraction=0.
                        if isinstance(error,CalculationLimit):
                            status.search_limited=True
                        else:
                            status.relaxation_refusal=str(error)
                    else:
                        raw.free()
                if (finish is None and plan.publication is not None and self.relax_boundary
                        and self.goal_shape=='ORIGINAL' and not status.original_disabled):
                    source=(self.base_patch.fill_source if self.base_patch else None) or acquisition.state.mesh
                    with batch_surface_rows.surface_fit(self.surface_tolerance,weight):
                        batch_rebuild.measure_publication_fit(plan.publication,source)
                elif finish is None and plan.publication is not None:
                    # A fixed rim still receives a publication score, without a gap term.
                    plan.publication.fit=(None,candidate_audit.Parameters(self.surface_tolerance,weight,None))
                # Python Code Only checks the finished fill here.
                if finish is None and isinstance(self, AdaptivePatch) and self.search_effort != 'FIRST':
                    self.search_limited = status.search_limited
                    if status.surface_unmeasured:
                        raise RefusedInput('The search could not confirm the Surface Fit Target. '
                                           + 'Extend the search or choose Accept First Found.')
                    if status.surface_gap is not None:
                        gap, target = status.surface_gap
                        raise RefusedInput(f'Best sampled surface gap {gap:.4g} exceeds the target '
                                           + f'{target:.4g} mesh units ({gap/target:.2g}×). '
                                           + 'Raise Surface Fit Target or choose Accept First Found.')
                if finish is None and status.density_reference is not None and plan.publication is not None:
                    _,target,reference_area = status.density_reference
                    phase = plan.publication.phase
                    created = {f for rows in phase.created_faces for f in rows}
                    status.density_match = density_policy.physical_fit(phase.data,created,reference_area/target)
                    if self.density_scan and status.inset_density and density_policy.concentrated_refinement(
                            status.density_match,status.density_counts,status.density_sizes):
                        raise RefusedInput(density_policy.CONCENTRATED_REFINEMENT)
                if plan.coordinates is not None:
                    if len(plan.coordinates.indices):
                        constraints = Constraints(acquisition.state.mesh,
                                                  acquisition.reflection_input(deadline), deadline)
                        plan.coordinates = constraints.checked_plan(plan.coordinates)
                    moved = plan.coordinates.moved_count(acquisition.state.mesh.source.positions)
                    unit = 'vertex' if moved == 1 else 'vertices'
                    self.shape_note = (self.shape_note+' ' if self.shape_note else '') + (f'Moved {moved} {unit}.' if moved else 'No vertices moved with these settings.')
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
            status.record_projection_evidence(error)
            message = str(error)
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
                    and not self.admits_publication(context, plan.publication, plan.finish)):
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
    if TYPE_CHECKING:
        density_station: float
        density_scan: int
        density_walk: float

    @override
    def prepare_attempt(self, context: Context) -> None:
        super().prepare_attempt(context)
        if not self.properties.is_property_set('surface_fit_weight'):
            settings = preferences.sidebar_settings(context)
            if settings is not None:
                self.surface_fit_weight = settings.topopatch_surface_fit_weight

        if self.adjusting_last and fit_changed(self.recovery_token,self.surface_tolerance,self.surface_fit_weight):
            if self.interior=='INSET_DENSITY' and not self.density_scan and self.density_walk:
                self.density_station = abs(self.density_walk)
                self.density_scan = 1 if self.density_walk>0 else -1
            elif self.interior=='ADAPTIVE' and self.coarse_from_auto:
                self.coarse_spacing = -1

    @override
    def finish_density(self, status: ProjectionStatus) -> None:
        walk = status.density_scan*(self.density_station or self.density)
        super().finish_density(status)
        if status.density_scan:
            self.density_walk = walk

    @override
    def restore_density_step(self, fit: DensityFit) -> None:
        walk = self.density_scan*(self.density_station or self.density)
        super().restore_density_step(fit)
        self.density_walk = walk

    def spacing_edited(self, _context: Context) -> None:
        self.coarse_from_auto = False

    def get_coarse_auto(self) -> bool:
        return self.coarse_spacing < 0

    def set_coarse_auto(self, value: bool) -> None:
        self.coarse_spacing = -1 if value else max(1, self.coarse_spacing)

    if TYPE_CHECKING:
        interior: PatchInterior | Literal['DENSITY','INSET_DENSITY'] = 'ADAPTIVE'
        allow_tris: bool = False
        coarse_spacing: int = -1
        coarse_auto: bool = True
        coarse_from_auto: bool = False
        surface_fit_weight: float = fill_score.DEFAULT_SURFACE_FIT_WEIGHT
        loops: int = -1
    else:
        surface_fit_weight: FloatProperty(name='Surface Fit Weight', default=fill_score.DEFAULT_SURFACE_FIT_WEIGHT,
            min=0., soft_max=20., precision=2, options={'SKIP_SAVE'},
            description='Favor a closer surface match over more regular topology. '
                        + 'Zero removes this preference while keeping the Surface Fit Target')
        loops: IntProperty(name='Loops',default=-1,min=-1,soft_max=16,options={'SKIP_SAVE'},
            description='Number of concentric quad rings; -1 chooses automatically')
        coarse_auto: BoolProperty(name='Auto', options={'SKIP_SAVE'},
            description='Choose coarseness automatically',
            get=get_coarse_auto, set=set_coarse_auto)
        coarse_from_auto: BoolProperty(default=False, options={'HIDDEN','SKIP_SAVE'})
        coarse_spacing: IntProperty(update=spacing_edited, options={'SKIP_SAVE'}, name='Coarseness', default=-1,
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
            self.coarse_from_auto = True

    @override
    def draw_interior(self, layout: UILayout) -> None:
        layout.prop(self, 'interior')
        self.draw_density(layout)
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
            options={'HIDDEN', 'SKIP_SAVE'}, name='Allow Boundary Adaptation', default=False,
            description='For an odd rim, include adjacent triangles in the repair when possible')

    @override
    def replacement_options(self) -> tuple[bool, bool]:
        return self.allow_tris, self.allow_boundary_adaptation or self.allow_cleanse_border


@final
class RelaxPatch(PatchOperation):
    bl_idname: ClassVar[str] = 'mesh.topopatch_relax_patch'
    bl_label: ClassVar[str] = 'Relax Patch'
    bl_description: ClassVar[str | None] = (
        'Redistribute selected patch vertices while preserving their connections, with '
        + 'optional boundary and surrounding relaxation')
    bl_options: ClassVar[set[RegistrationOption]] = {'REGISTER', 'UNDO'}
