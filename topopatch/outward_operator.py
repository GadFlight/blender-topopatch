# SPDX-License-Identifier: CC0-1.0
"""A separate, undoable outward relaxation preserving the selected patch topology."""
from .recovery_identity import editable_schema_poll
from time import monotonic
from typing import TYPE_CHECKING, ClassVar, final, override
from bpy.props import BoolProperty, IntProperty, StringProperty
from bpy.types import Context
from bpy.ops import OperatorResult
from .diagnostics import recorded
from .recovery import retain_relaxation
from . import batch_input
from . import batch_outward
from . import operation_ui
from .geometry import CalculationLimit
from .analysis_engine import using_native
from .mesh_utils import INTERNAL_ERROR, RefusedInput, RegistrationOption
from .budget import BudgetOperation




@final
class RelaxOutward(BudgetOperation):
    capture_planning_input: ClassVar[bool] = True
    bl_idname: ClassVar[str] = 'mesh.topopatch_relax_outward'
    bl_label: ClassVar[str] = 'Relax Outward'
    bl_description: ClassVar[str | None] = ('Relax the surroundings along local tangent planes '
                                            + 'without changing '
                                           + 'connectivity; surface shape may drift')
    bl_options: ClassVar[set[RegistrationOption]] = {'REGISTER', 'UNDO'}
    if TYPE_CHECKING:
        layers: int = 2
        relax_boundary: bool = False
        shape_note: str = ''
    else:
        shape_note: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        layers: IntProperty(
            options={'SKIP_SAVE'}, name='Outer Layers', default=2, min=1,
            description='Relax this many surrounding edge layers; vertices beyond them stay fixed')
        relax_boundary: BoolProperty(options={'SKIP_SAVE'}, name='Relax Boundary', default=False,
            description='Allow boundary vertices to move while keeping their connections; '
                        + 'the selected interior stays fixed')

    @classmethod
    def poll(cls, context: Context) -> bool:
        return editable_schema_poll(cls, context)

    def draw(self, context: Context) -> None:
        if self.layout is None:
            return
        self.draw_status(self.layout, context)
        self.draw_budget(self.layout)
        box = self.layout.column(align=True)
        controls = box.row(align=True)
        controls.label(text='Relax:')
        row = controls.row()
        row.enabled = False
        row.label(text='Interior', icon='CHECKBOX_DEHLT')
        controls.prop(self, 'relax_boundary', text='Boundary')
        operation_ui.field(box, self, 'layers', 'Relax Outward')

    @override
    def result_note(self) -> str:
        return self.shape_note

    @override
    def note_result(self, note: str, _repair_note: str, /) -> None:
        self.shape_note = note

    @override
    def recovery_layers(self) -> int:
        return self.layers

    @override
    def keeps_input_selection(self) -> bool:
        return True

    @recorded
    @retain_relaxation
    def execute(self, context: Context) -> OperatorResult:
        self.shape_note = ''
        start = monotonic()
        deadline = self.begin_attempt(context, start)
        acquisition: batch_input.Acquisition | None = None
        try:
            acquisition = batch_input.acquire(self, context)
            maps = acquisition.reflection_input(deadline)
            patch = None if using_native() else acquisition.outward(deadline)
            manifold = acquisition.manifold() if self.relax_boundary and patch is not None else None
            positions = batch_outward.plan(acquisition.state.mesh, patch, self.layers,
                                           self.relax_boundary, maps, manifold, deadline)
            moved = positions.moved_count(acquisition.state.mesh.source.positions)
            unit = 'vertex' if moved == 1 else 'vertices'
            self.shape_note = (f'Moved {moved} {unit}. The selected interior stayed fixed.'
                               if moved else 'No vertices moved with these settings.')
        except CalculationLimit as error:
            self.stop_at_limit(start, error)
            return {'FINISHED'}
        except RefusedInput as error:
            self.show_failure(context, error, str(error))
            return {'FINISHED'}
        except ValueError as error:
            self.show_failure(context, error, INTERNAL_ERROR + str(error))
            return {'FINISHED'}
        else:
            self.result_coordinates = positions
            if len(positions.indices):
                self.publication_started = True
                acquisition.apply(positions)
        finally:
            if acquisition is not None:
                acquisition.close()
        return {'FINISHED'}
