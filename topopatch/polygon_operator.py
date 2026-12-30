# SPDX-License-Identifier: CC0-1.0
"""Adjustable corner-defined polygon filling using the shared patch controls and recovery."""
from functools import partial
from typing import TYPE_CHECKING, ClassVar, final, override
from bpy.props import EnumProperty, FloatProperty
from bmesh.types import BMesh
from bpy.types import Context
from . import batch_input, stray_faces
from .batch_rebuild import Planned
from .batch_constraints import Constraints
from .geometry import CircleRetry
from .mesh_utils import RegistrationOption
from .patch_operator import AdaptivePatch, draw_patch_controls
from .patch_plan import PatchInterior, refuse_shape_keys
from .surface import GoalShape, ProjectionStatus
from .polygon import hole_rims, rebuild_polygon


@final
class PolygonPatch(AdaptivePatch):
    bl_idname: ClassVar[str] = 'mesh.topopatch_polygon'
    bl_label: ClassVar[str] = 'Polygon from Corners'
    bl_description: ClassVar[str | None] = (
        'Build a straight-sided patch through at least three selected corners, then fill with '
        + 'Topopatch')
    bl_options: ClassVar[set[RegistrationOption]] = {'REGISTER', 'UNDO'}
    if TYPE_CHECKING:
        angle_regularity: float = 1.
        equal_sides: float = 0.
        goal_shape: GoalShape = 'ORIGINAL'
    else:
        angle_regularity: FloatProperty(name='Angle Regularity', default=1., min=0., max=1.,
            subtype='FACTOR', options={'SKIP_SAVE'},
            description='0 adds no equal-angle constraint; 1 fits equal angles (right angles for '
                        + 'four corners)')
        equal_sides: FloatProperty(name='Equal Sides', default=0., min=0., max=1.,
            subtype='FACTOR', options={'SKIP_SAVE'},
            description='0 adds no equal-length constraint; 1 fits equal sides; both controls at '
                        + '0 pin the corners')
        interior: EnumProperty(name='Interior', default='ADAPTIVE', options={'SKIP_SAVE'}, items=[
            ('ADAPTIVE', 'Adaptive Fill', 'Use ordinary Topopatch adaptive filling', 0),
            ('INSET_DENSITY', 'Adaptive Density', 'Fit surface density with whole-region inset rows', 5),
            ('RELAX', 'Relax', 'Relax the existing interior without changing its connections', 2),
            ('CONCENTRIC', 'Replace Concentric', 'Nested rings ending at one central point', 3),
            ('CONCENTRIC_GRID', 'Replace Concentric Grid', 'Concentric rings with a grid core', 4),
            ('DENSITY', 'Alt Density', 'Fit the requested density with the Adaptive Fill layouts', 1)])
        goal_shape: EnumProperty(
            name='Goal Shape', default='ORIGINAL', options={'SKIP_SAVE'}, items=[
            ('FLAT', 'Flat', 'Fit a planar polygon and interior'),
            ('ORIGINAL', 'Original Surface', 'Remap the straight sides and fill onto the source '
                                             + 'surface')])

    @override
    def draw(self, context: Context) -> None:
        if self.layout is None:
            return
        self.draw_status(self.layout, context)
        draw_patch_controls(self, self.layout, self.draw_interior,
                            already_relaxed=self.mode() == 'RELAX',
                            extra=('angle_regularity', 'equal_sides'))

    @override
    def validate_settings(self) -> None:
        if self.relax_boundary:
            raise CircleRetry('Polygon keeps its straight sides fixed. Relax Boundary is not '
                              + 'available; use Relax Outward to adjust nearby vertices.')

    @override
    def plan_patch(self, live: BMesh, mode: PatchInterior, status: ProjectionStatus,
                   deadline: float | None,
                   acquisition: batch_input.Acquisition) -> Planned:
        if mode != 'RELAX':
            refuse_shape_keys(live)  # Before the donor capture, which the refusal would waste.
        if mode == 'RELAX':
            acquisition.restore(None)
            selection = acquisition.region_input()
        else:
            selection = acquisition.undo_damage(lambda chosen: chosen,
                partial(stray_faces.find,corners=True),hole_rims,deadline)
        constraints = Constraints(selection.data, acquisition.reflection_input(deadline), deadline)
        donor_source = acquisition.donor_input() if mode != 'RELAX' else None
        return rebuild_polygon(live, self.angle_regularity, self.equal_sides, status, deadline,
                               goal_shape=self.goal_shape,
                               surrounding_layers=self.surrounding_layers,
                               allow_tris=self.allow_tris, constraints=constraints, mode=mode,
                               capture_base=self.capture_base,
                               selection=selection, donor_source=donor_source)

    @override
    def result_prefix(self, count: int, mode: PatchInterior) -> str:
        action = 'relaxed' if mode == 'RELAX' else 'rebuilt'
        return f'{count} corners. Interior {action}. '
