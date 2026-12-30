# SPDX-License-Identifier: CC0-1.0
"""Shared adjustment controls for circular patch operations."""
from typing import TYPE_CHECKING, Literal, override
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy.types import Context, UILayout
from .budget import TRIS
from .density_controls import DensityOperation
from .patch_operator import draw_patch_controls
from . import operation_ui
from .fill_settings import (AUTOMATIC_COARSE_START, STORED_AUTOMATIC, Automatic, read_coarseness,
                            stored_level)
from .surface import GoalShape, ProjectionStatus

type CircleInterior = Literal['CIRCULARIZE', 'SMOOTH', 'ADAPTIVE', 'DENSITY', 'CONCENTRIC',
                              'CONCENTRIC_GRID', 'INSET_DENSITY']


class CircleOptions(DensityOperation):
    @override
    def apply_topology_allowances(self, mask: int) -> None:
        self.allow_tris = bool(mask & TRIS)

    @override
    def topology_allowances(self) -> int:
        return TRIS if self.allow_tris else 0

    def get_coarse_auto(self) -> bool:
        return isinstance(read_coarseness(self.coarse_spacing), Automatic)

    def set_coarse_auto(self, value: bool) -> None:
        self.coarse_spacing = STORED_AUTOMATIC if value else max(1, self.coarse_spacing)

    if TYPE_CHECKING:
        interior: CircleInterior = 'SMOOTH'
        density: float = 1.
        relax_interior: bool = False
        surrounding_layers: int = 0
        goal_shape: GoalShape = 'FLAT'
        shape_note: str = ''
        allow_tris: bool = False
        coarse_spacing: int = -1
        coarse_auto: bool = True
    else:
        density: FloatProperty(name='Density', default=1., min=2.**-126, precision=3,
            options={'SKIP_SAVE'}, description='Face density relative to the faces around the patch; '
            + '1 matches their typical size, 2 asks for twice as many faces; fixed boundaries constrain the result')
        coarse_auto: BoolProperty(name='Auto', options={'SKIP_SAVE'},
            description='Choose coarseness automatically',
            get=get_coarse_auto, set=set_coarse_auto)
        coarse_spacing: IntProperty(options={'SKIP_SAVE'}, name='Coarseness', default=-1,
            min=-1, soft_min=0, description='-1 chooses automatically; 0 uses Simple Fill; '
                                            + 'boundary edges grouped for coarse layout search; '
            + '1 uses full-resolution Adaptive. Larger values can change flow; the boundary '
              + 'stays fixed')
        goal_shape: EnumProperty(options={'SKIP_SAVE'}, name='Goal Shape', default='FLAT', items=[
            ('FLAT', 'Flat Circle', 'Keep the circle and its interior flat'),
            ('ORIGINAL', 'Original Surface', 'Project onto the captured original surface'),
            ('DOME', 'Dome', 'Smooth parabolic dome using the original center vertex height')])
        shape_note: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        allow_tris: BoolProperty(
            options={'SKIP_SAVE'}, name='Allow Tris', default=False,
            description='Permit one triangle per odd-boundary patch; keep an even rim quad-only')
        relax_interior: BoolProperty(name='Relax Interior', default=False, options={'SKIP_SAVE'},
            description='Apply Relax Patch to the finished interior, keeping its boundary and '
                        + 'connections')
        surrounding_layers: IntProperty(
            options={'SKIP_SAVE'}, name='Surrounding Relaxation', default=0, min=0,
            description='Extra outer layers to smooth beyond the required repair; Flat permits '
            + 'full 3D movement, surface goals use tangent directions; '
            + '0 disables optional relaxation, keeping the circle fixed')
        interior: EnumProperty(
            options={'SKIP_SAVE'}, name='Interior', default='SMOOTH', items=[
                ('CIRCULARIZE', 'Circularize', 'Circularize existing interior vertices', 0),
                ('SMOOTH', 'Smooth',
                 'Smooth the existing interior while preserving its connections', 1),
                ('ADAPTIVE', 'Adaptive Fill',
                 'Search pure-quad transitions and outside loop connections', 2),
                ('INSET_DENSITY', 'Adaptive Density',
                 'Fit surface density with whole-region inset rows', 6),
                ('CONCENTRIC', 'Replace Concentric', 'Nested rings ending at one central point', 4),
                ('CONCENTRIC_GRID', 'Replace Concentric Grid',
                 'Concentric rings with an automatic grid core before points become crowded', 5),
                ('DENSITY', 'Alt Density', 'Fit the requested density with the Adaptive Fill layouts', 3)])

    @override
    def density_interior(self) -> str:
        return self.interior

    def projection_status(self) -> ProjectionStatus:
        spacing = self.coarse_spacing if self.interior == 'ADAPTIVE' else 1
        status = ProjectionStatus(coarseness=read_coarseness(spacing))
        self.configure_density(status)
        return status

    def resolve_spacing(self, status: ProjectionStatus) -> None:
        # A refused or interrupted attempt keeps Auto, so later adjustments search again.
        if isinstance(status.coarseness, Automatic) and self.failure_reason == '':
            self.coarse_spacing = (stored_level(status.coarse_used[0]) if status.coarse_used else
                status.coarse_start if status.coarse_start is not None else AUTOMATIC_COARSE_START)

    @override
    def recovery_layers(self) -> int | None:
        return self.surrounding_layers

    @override
    def recovery_topology(self) -> bool:
        return self.interior not in ('CIRCULARIZE', 'SMOOTH')

    @override
    def keeps_input_selection(self) -> bool:
        return not self.recovery_topology()

    @override
    def note_result(self, note: str, _repair_note: str, /) -> None:
        self.shape_note = note

    @override
    def result_note(self) -> str:
        return self.shape_note

    @override
    def requests_fan(self) -> bool:
        return self.interior == 'CONCENTRIC'

    def draw_options(self, layout: UILayout, context: Context) -> None:
        self.draw_status(layout, context)
        draw_patch_controls(self, layout, self.draw_interior,
                            already_relaxed=self.interior == 'SMOOTH')

    def draw_interior(self, layout: UILayout) -> None:
        layout.prop(self, 'interior')
        self.draw_density(layout)
        if self.interior == 'ADAPTIVE':
            operation_ui.coarseness(layout, self, self.coarse_auto)
