# SPDX-License-Identifier: CC0-1.0
"""Edit-to-Object publication for commands whose data lives outside the edit mesh.

One command starts in Edit Mode, publishes in Object Mode and returns. Adjust Last Operation
replays from the input.

Blender saves the whole scene in a hidden record ahead of the operator's own Edit Mode
record whenever datablocks changed, so no explicit input record is needed. When Blender exposes
native undo grouping, the operator records the baseline before publishing edits.
"""
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, final
from time import perf_counter
from traceback import print_exc
from uuid import uuid4
import bpy
from bpy.ops import OperatorResult
from bpy.props import BoolProperty, StringProperty
from bpy.types import Context, Object, Operator
from .mesh_utils import INTERNAL_ERROR
from . import operation_ui

if TYPE_CHECKING:
    from bpy.types import UndoStack

class ModelessError(RuntimeError):
    """A precondition or transition failed; report it in the status bar."""


class ModelessRetry(Exception):
    """An unchanged, parameter-correctable refusal keeps Adjust Last Operation available."""


class ModelessOperator(Operator):
    """Own the refusal contract; subclasses implement the work and draw their controls."""
    publication_started: bool = False
    if TYPE_CHECKING:
        failure_reason: str = ''
        internal_error: bool = False
    else:
        failure_reason: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        internal_error: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    @final
    def execute(self, context: Context) -> OperatorResult:
        started = perf_counter()
        self.failure_reason = ''
        self.internal_error = False
        self.publication_started = False
        try:
            return self.modeless_execute(context)
        except BaseException as error:
            if not isinstance(error, Exception) and type(error).__name__ != 'PanicException':
                raise
            if isinstance(error, ModelessRetry) and not self.publication_started:
                return self.decline(str(error))
            if isinstance(error, ModelessError) and not self.publication_started:
                self.failure_reason = str(error)
                self.report({'INFO'}, str(error))
                return {'CANCELLED'}
            print_exc()
            self.internal_error = True
            state = ('Mesh or materials may have changed. Use Undo to restore them.'
                     if self.publication_started else 'Mesh and materials are unchanged.')
            self.failure_reason = (INTERNAL_ERROR + f'{type(error).__name__}: {error}. '
                                   + state + ' Please report this message with a small reproducible example.')
            self.report({'INFO'}, self.failure_reason)
            return {'FINISHED'}
        finally:
            operation_ui.remember(self.result_status(), elapsed=perf_counter()-started)

    def result_status(self) -> operation_ui.Status:
        if self.failure_reason:
            internal = self.internal_error
            return operation_ui.Status('Internal error' if internal else 'Not applied',
                self.failure_reason.removeprefix(INTERNAL_ERROR) if internal else self.failure_reason,
                'ERROR' if internal else 'WARNING', self.bl_label)
        return operation_ui.Status('Applied', 'Requested settings applied.', 'SUCCESS', self.bl_label)

    def decline(self, reason: str) -> OperatorResult:
        """Finish without publishing anything, retaining adjustment controls and the reason."""
        self.failure_reason = reason
        self.report({'INFO'}, reason)
        return {'FINISHED'}

    def modeless_execute(self, _context: Context, /) -> OperatorResult:
        raise NotImplementedError


def stack(context: Context) -> 'UndoStack | None':
    """The inspectable undo stack, or None where this Blender does not expose one."""
    manager = context.window_manager
    return (manager.undo_stack if manager is not None
            and manager.bl_rna.properties.get('undo_stack') is not None else None)


def native_grouping(context: Context) -> bool:
    """Capability check only; the dispatcher can still decline a nested grouping request."""
    functions = Operator.bl_rna.functions
    return (stack(context) is not None and functions.get('undo_group_begin') is not None
            and functions.get('undo_group_baseline') is not None)


def _switch(mode: Literal['OBJECT', 'EDIT']) -> None:
    if 'FINISHED' not in bpy.ops.object.mode_set(mode=mode):
        raise ModelessError(f'Could not switch to {mode} mode')


def _push(label: str) -> None:
    if 'FINISHED' not in bpy.ops.ed.undo_push(message=label):
        raise ModelessError(f'Could not save undo state: {label}')


def _select_only(context: Context, active: Object, others: tuple[Object, ...]) -> None:
    layer = context.view_layer
    if layer is None:
        raise ModelessError('No active view layer')
    for obj in context.selected_objects:
        obj.select_set(False)
    for obj in others:
        obj.select_set(True)
    active.select_set(True)
    layer.objects.active = active


def publish_from_edit_mode(context: Context, operator: ModelessOperator,
                           callback: Callable[[], None]) -> None:
    """Publish in Object Mode, then return to Edit Mode.

    The caller returns FINISHED immediately afterwards; its UNDO flag adds the operation's
    history entry and the native dispatcher closes any group. The callback must not push
    undo records itself. On any escaping error, close the undo group and stop; the caller
    reports unexpected defects without automatically restoring or repairing the scene.
    """
    source = context.active_object
    if source is None or not source.select_get():
        raise ModelessError('No object selected')
    if source.mode != 'EDIT':
        raise ModelessError('This command publishes from Edit Mode')
    if 'UNDO' not in operator.bl_options:
        raise ModelessError('Modeless operations require an UNDO operator')
    if not context.preferences.edit.use_global_undo or context.preferences.edit.undo_steps < 4:
        raise ModelessError('Modeless operations require Global Undo and at least four undo steps')
    selected = tuple(context.selected_objects)
    grouped = native_grouping(context) and operator.undo_group_begin()
    operator.publication_started = True
    # Adjustment has already restored the complete input. Saving it again would leave
    # another baseline behind each time Blender replaces the result.
    try:
        if not operator.options.is_repeat:
            if grouped:
                token = uuid4().hex[:8]
                # Edit snapshots omit material slots: save the full scene first.
                _switch('OBJECT')
                _push(f'<<EDIT MODE DATA GUARD {token}>>')
                _switch('EDIT')
                _push(f'<<EDIT MODE UNDO GUARD {token}>>')
                if not operator.undo_group_baseline():
                    raise ModelessError('Could not finish saving the modeless input')
        _switch('OBJECT')
        if grouped:
            _push('<<OBJECT MODE TRANSITION>>')
        callback()
        if context.active_object is not source:
            raise ModelessError('The operation changed the active object')
        if grouped:
            _push('<<OBJECT MODE RESULT>>')
        _select_only(context, source, selected)
        _switch('EDIT')
        if grouped:
            _push('<<EDIT MODE TRANSITION>>')
    except BaseException:
        # Metadata cleanup closes the transaction; never attempt to repair partial writes.
        if grouped:
            _ = operator.undo_group_end()
        raise
