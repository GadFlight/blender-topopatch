# SPDX-License-Identifier: CC0-1.0
"""Sidebar controls for automatic captures and intentional checkpoints."""
from typing import TYPE_CHECKING, ClassVar, Protocol, TypeIs, final
from bpy.props import BoolProperty
from bpy.types import Context, Event, Operator, OperatorProperties, Panel
from bpy.ops import OperatorResult
from .analysis_engine import installed, load_error
from .development import clear
from .capture_storage import invalidate, label as size_label
from .preferences import addon_preferences, sidebar_settings
from . import operation_ui
from .mesh_utils import RegistrationOption

# Sibling add-ons share this tab by registering panels with the same category name; no code
# is shared. The name is the user's personal workflow label; a public release would rename it.
SIDEBAR_CATEGORY = 'GadTools'


class ClearProperties(Protocol):
    """The `everything` property of ClearCheckpoints, set on a panel button's properties."""
    everything: bool


def _is_clear_properties(value: object) -> TypeIs[ClearProperties]:
    # `UILayout.operator` returns generic properties; the registered RNA type identifies them.
    return (isinstance(value, OperatorProperties)
            and value.bl_rna.identifier == 'MESH_OT_topopatch_clear_checkpoints')


class ClearCheckpoints(Operator):
    bl_idname: ClassVar[str] = 'mesh.topopatch_clear_checkpoints'
    bl_label: ClassVar[str] = 'Clear Topopatch Checkpoints'
    bl_description: ClassVar[str | None] = (
        'Delete recorded attempts under development-captures after confirmation')
    bl_options: ClassVar[set[RegistrationOption]] = {'INTERNAL'}
    if TYPE_CHECKING:
        everything: bool = False
    else:
        everything: BoolProperty(
            default=False, options={'HIDDEN', 'SKIP_SAVE'},
            description='Also delete intentional checkpoints and every source archive')

    def invoke(self, context: Context, event: Event) -> OperatorResult:
        manager = context.window_manager
        if manager is None:
            return {'CANCELLED'}
        scope = ('every checkpoint and source archive' if self.everything
                 else 'automatic captures and the archives no checkpoint references')
        return manager.invoke_confirm(
            self, event, title='Clear Topopatch Checkpoints',
            message=f'Delete {scope} under development-captures? This cannot be undone.',
            confirm_text='Delete', icon='ERROR')

    def execute(self, _context: Context) -> OperatorResult:
        try:
            removal = clear(everything=self.everything)
        except OSError as error:
            self.report({'ERROR'}, f'Clearing checkpoints stopped: {error}')
            return {'CANCELLED'}
        invalidate()
        self.report({'INFO'}, f'Deleted {removal.directories} folders and {removal.archives} '
                    + f'archives, freeing {removal.size / 2**20:.0f} MB.')
        return {'FINISHED'}


@final
class TopopatchPanel(Panel):
    bl_idname: ClassVar[str] = 'VIEW3D_PT_topopatch_gadtools'
    bl_label: ClassVar[str] = 'Topopatch'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category: ClassVar[str] = SIDEBAR_CATEGORY
    bl_ui_units_x: ClassVar[int] = 16

    def draw(self, context: Context) -> None:
        layout = self.layout
        if layout is None:
            return
        preferences = addon_preferences(context)
        if preferences is None:
            layout.label(text='Topopatch preferences are unavailable', icon='ERROR')
            return
        if operation_ui.last.operation:
            header = layout.row(align=True)
            header.label(text=operation_ui.last.operation)
            if operation_ui.last_details:
                header.operator_context = 'INVOKE_DEFAULT'
                action = header.operator('mesh.topopatch_explain', text='', icon='INFO')
                if operation_ui.explanation_action(action):
                    action.message = operation_ui.last_details
        box = operation_ui.result(layout, context, operation_ui.last)
        if operation_ui.last_elapsed is not None:
            box.label(text=f'Time: {operation_ui.last_elapsed:.2f}s')
        if context.scene is not None:
            _ = sidebar_settings(context)
            row = layout.split(factor=.58)
            row.label(text='Max Search Time (s)')
            row.prop(context.scene, 'topopatch_search_seconds', text='')
            row = layout.split(factor=.58)
            row.label(text='Surface Fit Weight')
            row.prop(context.scene, 'topopatch_surface_fit_weight', text='')
        layout.separator()
        layout.prop(preferences, 'development_capture', text='Auto Checkpoints')
        row = layout.row()
        row.enabled = installed()
        row.prop(preferences, 'python_only', text='Python Code Only')
        if load_error:
            layout.label(text='Rust load failed. Using Python.',icon='ERROR')
        layout.label(text=size_label())
        column = layout.column(align=True)
        for label, everything in (('Clear Auto Checkpoints', False),
                                  ('Clear All Checkpoints', True)):
            button = column.operator(ClearCheckpoints.bl_idname, text=label)
            if not _is_clear_properties(button):
                raise TypeError('Expected Clear Topopatch Checkpoints operator properties')
            button.everything = everything
