# SPDX-License-Identifier: CC0-1.0
"""Readable repair reports and undoable selection of source geometry that blocks an operation."""
from . import analysis_engine, candidate_audit
from .recovery_identity import editable_schema_poll
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from contextlib import nullcontext
import json
import re
from pathlib import Path
from time import perf_counter
from traceback import format_exc
from typing import TYPE_CHECKING, ClassVar, Final
import blf
import bmesh
import bpy
from .operator_api import mesh_ops
from bpy.props import BoolProperty, IntProperty, StringProperty
from bpy.types import Context, Event, Mesh, Object, Operator, UILayout, UIPopupMenu
from bpy.ops import OperatorResult
# PatchProblem is defined with the planners in geometry and re-exported here for the
# operators and tests that always imported it from this module.
from .geometry import CircleRetry, Reason, PatchProblem as PatchProblem
from .mesh_utils import (INTERNAL_ERROR, RefusedInput, RegistrationOption, SavedSelectionState, deselect_all,
                         edit_mesh, effective_material_slot)
from .development import (capture, checkpoint, decoded_list, event, keywords, read_json, rejection,
                          refused_candidates)
from .preferences import configure
from . import operation_ui

from .batch_data import CoordinatePlan
from .analysis_engine import NativeFinish
from . import mesh_snapshot
from . import patch_result
from . import recovery_mesh
from . import symmetry
from . import publication
from . import capture_storage


UNCAPTURED_SYMMETRY: Final = -1
"""The `input_symmetry` property before a call records the mesh's symmetry flags."""

REPORT_DEFECT = 'Please report this message with a small reproducible example.'


@dataclass(frozen=True)
class DensityFit:
    station: float


@dataclass(frozen=True, slots=True)
class PublicationComparison:
    """Whether a new result competes with the previous one, and that result's score when it was
    measured with how far it missed the Surface Fit Target."""
    compare: bool
    incumbent: float | None
    excess: float = 0.


def named_materials(message: str, obj: Object | None) -> str:
    """Resolve planner indices against the active object's effective material slots."""
    if obj is None or 'slot' not in message:
        return message
    def label(index: int) -> str:
        if obj.material_slots:
            index = effective_material_slot(index,len(obj.material_slots))
            material = obj.material_slots[index].material
            if material is not None:
                return f'“{material.name}”'
        return f'unassigned material (slot {index+1})'
    def replace(match: re.Match[str]) -> str:
        if match[1] is not None:
            return f'Material {label(int(match[1]))}'
        if match[2] is not None:
            return f'materials {label(int(match[2]))} and {label(int(match[3]))}'
        # The band report already uses one-based slot numbers.
        return label(int(match[4])-1)
    return re.sub(r'Material slot (\d+)|material slots (\d+) and (\d+)|\bslot (\d+)(?= \(\d+ faces?\))',
                  replace,message)


def refusal_diagnostic(error: RefusedInput) -> str:
    if not error.candidates:
        return error.diagnostic
    misses: dict[str,int] = {}
    reported = set(error.diagnostic.splitlines())
    for row in error.candidates:
        measured = '' if row.measured is None else (
            f' Measured {row.measured.reached:.3g}× against {row.measured.requested:.3g}×.')
        message = f'{row.border.capitalize()} border while {row.stage}, {row.message.rstrip(".")}.'
        detail = ' '.join(part for part in row.diagnostic.splitlines() if part not in reported)
        line = ' '.join(filter(None,(message+measured,detail)))
        misses[line] = misses.get(line,0)+1
    heading = f'Candidate rejections ({len(error.candidates)}).'
    lines = (line if count==1 else f'{line} ({count} trials)'
             for line,count in misses.items())
    return '\n'.join(filter(None,(error.diagnostic,heading,*lines)))


def paragraph_lines(text: str, width: float) -> list[str]:
    lines: list[str] = []
    line = ''
    for word in text.split():
        candidate = f'{line} {word}' if line != '' else word
        if line != '' and blf.dimensions(0, candidate)[0] > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line != '':
        lines.append(line)
    return lines


def draw_paragraph(layout: UILayout, context: Context, text: str, *, width: float = 0) -> None:
    scale = context.preferences.system.ui_scale
    blf.size(0, context.preferences.ui_styles[0].widget.points * scale)
    if width == 0:
        region = context.region
        width = (region.width / scale - 40) if region is not None else 280
    column = layout.column(align=True)
    for paragraph in text.splitlines():
        if not paragraph.strip():
            column.separator()
        for line in paragraph_lines(paragraph, max(20, width) * scale):
            column.label(text=line)


class DiagnosticOperator(Operator):
    capture_planning_input: ClassVar[bool] = False
    # Recovery owns this only until the planner consumes it or the invocation returns.
    planning_input: mesh_snapshot.Snapshot | None = None
    planning_attributes: recovery_mesh.MeshState | None = None
    result_publication: publication.Publication | None = None
    publication_started: bool = False
    internal_error: bool = False
    allow_publication: Callable[[publication.Publication, NativeFinish | None], bool] | None = None
    # Whether the result competes with the operator's previous result, and that result's
    # score and Surface Fit miss (`RecoverySession.comparison`).
    publication_comparison: PublicationComparison | None = None
    input_baseline: bytes | None = None
    # Recovery lends an owned copy only for a surrounding-layer-only adjustment.
    base_patch: patch_result.BasePatch | None = None
    prior_relax_publication: publication.Publication | None = None
    # A coordinate result's final selection when the operator knows it without a scan.
    result_selection: SavedSelectionState | None = None
    result_coordinates: CoordinatePlan | None = None
    # Set while planning an operation with the Ignore Symmetry allowance.
    ignoring_symmetry: bool = False
    if TYPE_CHECKING:
        failure_reason: str = ''
        failure_diagnostic: str = ''
        failure_candidates: str = ''
        selection_refusal: bool = False
        show_problem_vertices: bool = False
        problem_selected: bool = False
        capture_path: str = ''
        checkpoint_path: str = ''
        recovery_token: str = ''
        retained_note: str = ''
        problem_reference: str = ''
        reused_result: bool = False
        adjusting_last: bool = False
        result_warning: str = ''
        retry_note: str = ''
        adjustment_note: str = ''
        input_symmetry: int = UNCAPTURED_SYMMETRY
    else:
        failure_reason: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        failure_diagnostic: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        failure_candidates: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        selection_refusal: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
        show_problem_vertices: BoolProperty(default=False, options={'SKIP_SAVE'},
            name='Show Problem Vertices',
            description='Inspect the identified vertices on the original input. Turn off to return '
                        + 'to the operation result')
        problem_selected: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
        capture_path: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        checkpoint_path: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        recovery_token: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        retained_note: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        problem_reference: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        reused_result: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
        adjusting_last: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
        result_warning: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        retry_note: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        adjustment_note: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        input_symmetry: IntProperty(default=UNCAPTURED_SYMMETRY, min=UNCAPTURED_SYMMETRY, max=15, options={'HIDDEN', 'SKIP_SAVE'})

    def preserve_input_symmetry(self, context: Context) -> None:
        """Edit-mesh undo can restore older mesh settings than its selected input.

        ALO replays retain this operation's actual input flags. Fresh calls, including
        Repeat Last, capture the current settings instead of inheriting an old value.
        """
        obj = context.object
        if obj is None or not isinstance(obj.data, Mesh):
            return
        mesh = obj.data
        if self.adjusting_last and self.input_symmetry!=UNCAPTURED_SYMMETRY:
            flags = self.input_symmetry
            obj.use_mesh_mirror_x = bool(flags & 1)
            obj.use_mesh_mirror_y = bool(flags & 2)
            obj.use_mesh_mirror_z = bool(flags & 4)
            mesh.use_mirror_topology = bool(flags & 8)
        else:
            self.input_symmetry = sum(1 << i for i,flag in enumerate((obj.use_mesh_mirror_x,
                obj.use_mesh_mirror_y,obj.use_mesh_mirror_z,mesh.use_mirror_topology)) if flag)

    def check(self, _context: Context) -> bool:
        """Mark the next execution as an Adjust Last Operation replay.

        Blender's `ED_undo_operator_repeat` calls `check` after undoing to this instance's
        input and immediately before the replay. Repeat Last and Repeat History call
        neither, and run the instance on whatever the mesh now holds, so only this mark
        lets `recovery.baseline` trust the token's earlier fingerprint.
        """
        self.adjusting_last = True
        return False

    def recovery_layers(self) -> int | None:
        return None

    def search_seconds(self) -> float | None:
        return None

    def recovery_topology(self) -> bool:
        return False

    def disables_symmetry(self) -> bool:
        return False

    def keeps_input_selection(self) -> bool:
        """Whether a successful coordinate result leaves the input selection flags as they were."""
        return False

    def density_fit(self) -> DensityFit | None:
        return None

    def restore_density_fit(self, _fit: DensityFit) -> None:
        """Restore the controls for a retained density result when applicable."""

    def restore_density_step(self,fit: DensityFit) -> None:
        self.restore_density_fit(fit)

    def cached_result(self, _context: Context, *, search_limited: bool = False, note: str = '',
                      repair_note: str = '') -> None:
        self.failure_reason = ''
        self.failure_diagnostic = ''
        self.failure_candidates = ''
        self.selection_refusal = False
        self.problem_selected = False
        self.retained_note = 'Search remains budget-limited.' if search_limited else ''
        self.reused_result = True
        self.note_result(note, repair_note)

    def note_result(self, _note: str, _repair_note: str, /) -> None:
        """Carry a reused result's descriptions onto whichever note fields this operator owns."""

    # Operator classes declare different RNA properties. Recovery asks through these
    # methods, and each class answers from the properties it actually owns.
    def result_note(self) -> str:
        """The description this operator records for its result."""
        return ''

    def repair_result_note(self) -> str:
        """The description of a repair this operator made to reach its result."""
        return ''

    def search_timed_out(self) -> bool:
        return False

    def search_was_limited(self) -> bool:
        return False

    def admits_publication(self, context: Context, result: publication.Publication,
                           finish: NativeFinish | None = None) -> bool:
        """Whether `result` is published. The Rust helper's `finish` decided the mirror
        plane check and the comparison with the previous result; without it Python does."""
        if finish is not None:
            if finish.plane is not None:
                error = symmetry.SymmetryMismatch(finish.plane)
                self.show_failure(context,error,str(error))
                return False
            return self.allow_publication is None or self.allow_publication(result, finish)
        obj = context.active_object
        if obj is not None and self.keeps_mirror_seam():
            axes = (obj.use_mesh_mirror_x, obj.use_mesh_mirror_y, obj.use_mesh_mirror_z)
            if any(axes) and result.crosses_plane(axes,symmetry.MIRROR_DISTANCE):
                error = symmetry.SymmetryMismatch(
                    'A face in the generated layout spans an enabled mirror plane. '
                    + 'Faces Across Mirror Plane in Allowances permits faces to span it.')
                self.show_failure(context,error,str(error))
                return False
        return self.allow_publication is None or self.allow_publication(result, None)

    def plane_axes(self, context: Context) -> list[int]:
        """The enabled mirror axes no published face may span."""
        obj = context.active_object
        if obj is None or not self.keeps_mirror_seam():
            return []
        return [axis for axis, enabled in enumerate(
            (obj.use_mesh_mirror_x, obj.use_mesh_mirror_y, obj.use_mesh_mirror_z)) if enabled]

    def keeps_mirror_seam(self) -> bool:
        """Whether a published face may not cross an enabled mirror plane."""
        return False

    def requests_fan(self) -> bool:
        """Whether the user asked for an Inset, which ends in a central triangle fan."""
        return False

    def scoring_weights(self) -> str:
        """The record of the scoring weights this operator compares fills with (`score_weights`)."""
        return ''

    def mark_timed_out(self) -> None:
        """Restore the timed-out status when a repeated request reuses its retained result."""

    def show_failure(self, context: Context, error: ValueError, message: str) -> None:
        rejection(error)
        self.internal_error = not isinstance(error, RefusedInput)
        self.failure_reason = message if self.internal_error else named_materials(message,context.object)
        if isinstance(error, RefusedInput):
            self.set_failure_evidence(context, error)
        else:
            self.failure_diagnostic = self.failure_candidates = self.problem_reference = ''
        self.selection_refusal = (isinstance(error, CircleRetry)
                                  and Reason.SEPARATE_PATCHES in error.reasons)
        self.problem_selected = False

    def set_failure_evidence(self, context: Context, error: RefusedInput) -> None:
        self.failure_diagnostic = named_materials(refusal_diagnostic(error), context.object)
        self.failure_candidates = (json.dumps(refused_candidates(error.candidates))
                                   if error.candidates else '')
        self.problem_reference = json.dumps(error.vertices) if error.vertices else ''

    def prepare_attempt(self, _context: Context) -> None:
        """Resolve invocation defaults before cache identity and execution."""

    def draw_status(self, layout: UILayout, context: Context) -> None:
        box = operation_ui.result(layout, context, self.result_status(), actions=operation_ui.Actions(
            details=bool(self.failure_reason or self.retained_note or self.result_warning
                         or self.adjustment_note or self.search_was_limited()
                         or '\n' in self.result_note()),
            checkpoint=bool(self.capture_path or self.retained_note and not self.reused_result)))
        if self.problem_reference:
            box.prop(self, 'show_problem_vertices')

    def result_details(self) -> str:
        status = self.result_status()
        parts = [status.title + '.', status.detail, self.retry_note]
        if self.failure_reason:
            parts.append('The mesh may have changed. Use Undo to restore it.'
                         if self.publication_started else 'Mesh geometry is unchanged.')
            if self.internal_error:
                parts.append(REPORT_DEFECT)
        else:
            parts.extend((self.result_warning, self.adjustment_note, self.repair_result_note(), self.result_note()))
        if self.problem_selected:
            parts.append('Turn off Show Problem Vertices to return to the operation result.'
                         if self.show_problem_vertices else 'Use Undo to restore the selection.')
        # A retained note can include a refusal, and a shape note can include a recovery
        # warning. Keep each sentence at its first, highest-priority position.
        sentences = (sentence for part in parts if part.strip()
                     for sentence in re.split(r'(?<=[.!?])\s+', part.strip()))
        summary = ' '.join(dict.fromkeys(s if s.endswith(('.', '!', '?')) else s + '.'
                                         for s in sentences))
        return '\n\n'.join(filter(None,(summary,self.failure_diagnostic)))

    def result_status(self) -> operation_ui.Status:
        if self.internal_error:
            cause = self.failure_reason.removeprefix(INTERNAL_ERROR).removesuffix(REPORT_DEFECT).strip()
            if self.publication_started:
                cause = 'The mesh may have changed. Use Undo to restore it. ' + cause
            return operation_ui.Status('Internal error', cause, 'ERROR', self.bl_label)
        if self.retained_note and not self.reused_result:
            return operation_ui.Status('Previous result retained',
                                       self.retained_note, 'WARNING', self.bl_label)
        if self.failure_reason:
            title = 'Inspecting refused input' if self.problem_selected else 'Not applied'
            detail = self.failure_reason
            if self.show_problem_vertices and self.problem_reference and not self.problem_selected:
                detail += ' No problem vertices could be selected on the visible mesh.'
            return operation_ui.Status(title, detail, 'WARNING', self.bl_label,
                select_largest=self.selection_refusal and not self.problem_selected)
        detail = (self.repair_result_note() or self.result_note()).partition('\n')[0]
        extra = (part for part in (self.result_warning, self.adjustment_note) if part and part not in detail)
        summary = ' '.join(filter(None, (detail, *extra)))
        if self.search_was_limited() or self.search_timed_out():
            return operation_ui.Status('Applied — search limited',
                summary or 'Kept the best layout found within the search budget.',
                'WARNING', self.bl_label)
        if self.result_warning or self.adjustment_note:
            return operation_ui.Status('Applied with recovery', summary,
                                       'WARNING', self.bl_label)
        return operation_ui.Status('Applied' + (' — result reused' if self.reused_result else ''),
                                   detail, 'SUCCESS', self.bl_label)


def is_native_panic(error: BaseException) -> bool:
    """pyo3 raises a `BaseException` named PanicException for a Rust panic."""
    return not isinstance(error, Exception) and type(error).__name__ == 'PanicException'


def panic_message(error: BaseException) -> str:
    return INTERNAL_ERROR + 'native panic: ' + str(error)


checkpoint_updated: Callable[[str, str, str], None] | None = None
cached_capture: Callable[[DiagnosticOperator, Context], str | None] | None = None
checkpoint_retained: Callable[[DiagnosticOperator, Context], Path] | None = None


def recorded[T: DiagnosticOperator](
        execute: Callable[[T, Context], OperatorResult]) -> Callable[[T, Context], OperatorResult]:
    @wraps(execute)
    def run(operator: T, context: Context) -> OperatorResult:
        started = perf_counter()
        previous = operation_ui.last if operator.adjusting_last else None
        operator.preserve_input_symmetry(context)
        operator.prepare_attempt(context)
        configure(context)
        retained = cached_capture(operator, context) if cached_capture is not None else None
        with (nullcontext(retained) if retained is not None else capture(context, operator)) as directory:
            operator.capture_path = directory
            operator.checkpoint_path = ''
            # Only this execution's refusal may name problem vertices; a timeout or a
            # retained result must not show or select an earlier refusal's vertices.
            operator.problem_reference = ''
            operator.problem_selected = False
            operator.selection_refusal = False
            operator.failure_diagnostic = ''
            operator.failure_candidates = ''
            operator.internal_error = False
            operator.result_warning = ''
            operator.adjustment_note = ''
            operator.retry_note = ''
            result: OperatorResult
            try:
                with candidate_audit.recording(
                        analysis_engine.current_engine() if analysis_engine.using_native() else None,
                        directory if retained is None else '',
                        lambda message: operator.report({'WARNING'},message)):
                    result = execute(operator, context)
            except BaseException as error:
                # Unexpected defects stop immediately; interrupts still propagate.
                if not isinstance(error, Exception) and not is_native_panic(error):
                    raise
                event('internal_error', reason=str(error), traceback=format_exc(),
                      publication_started=operator.publication_started)
                phase = 'during publication' if operator.publication_started else 'before publication'
                message = INTERNAL_ERROR + f'{type(error).__name__} {phase}: {error}. ' + REPORT_DEFECT
                operator.show_failure(context, ValueError(str(error)), message)
                result = {'FINISHED'}
            if (operator.show_problem_vertices and operator.failure_reason != ''
                    and operator.problem_reference != ''):
                operator.problem_selected = select_problem_vertices(context,
                                                                    operator.problem_reference)
            if operator.capture_path != '':
                capture_storage.invalidate()
            event('finished', result=', '.join(sorted(result)), failure=operator.failure_reason,
                  options=keywords(operator))
            status = operator.result_status()
            if status != previous and (operator.failure_reason or not operator.reused_result
                                       and (operator.retained_note or operator.result_warning or operator.adjustment_note)):
                operator.report({'INFO'}, (INTERNAL_ERROR if operator.internal_error else '') + status.detail)
            details = operator.result_details()
        operation_ui.remember(status, details, elapsed=perf_counter()-started)
        return result
    return run


NO_AREA = 'Run this from the Topopatch sidebar or Adjust Last Operation panel.'


def after_redo(context: Context, action: Callable[[], None]) -> bool:
    """Redo-panel buttons share Blender's repeat callback; open actions after it finishes.

    False when the context has no window area to run the action in; nothing is scheduled.
    """
    window, area = context.window, context.area
    if window is None or area is None:
        return False
    def run() -> None:
        region = next((r for r in area.regions if r.type == 'WINDOW'), None)
        with bpy.context.temp_override(window=window, area=area, region=region):
            action()
    bpy.app.timers.register(run, first_interval=.01)
    return True


def save_retained_checkpoint(context: Context, token: str) -> None:
    """Run outside the button callback so native adjustment replay can own the undo step."""
    manager = context.window_manager
    target = manager.operators[-1] if manager is not None and manager.operators else None
    try:
        if (not isinstance(target, DiagnosticOperator) or target.recovery_token != token
                or checkpoint_retained is None):
            raise RuntimeError('The operation to checkpoint is no longer available')
        directory = checkpoint_retained(target, context)
        assert manager is not None
        restored = manager.operators[-1] if manager.operators else None
        if not isinstance(restored, DiagnosticOperator) or restored.recovery_token != token:
            raise RuntimeError('The checkpoint was saved, but its operation is no longer available')
        restored.checkpoint_path = str(directory)
        restored.capture_path = str(directory)
        manager.clipboard = str(directory)
        capture_storage.invalidate()
        restored.report({'INFO'}, 'Checkpoint path copied: ' + str(directory))
    except (OSError, RuntimeError, TypeError) as error:
        operation_ui.remember(operation_ui.Status('Checkpoint failed', str(error), 'ERROR',
                                                 'Checkpoint Topopatch Attempt'))


class ExplainProblem(Operator):
    bl_idname: ClassVar[str] = 'mesh.topopatch_explain'
    bl_label: ClassVar[str] = 'Topopatch Result Details'
    bl_options: ClassVar[set[RegistrationOption]] = {'INTERNAL'}
    if TYPE_CHECKING:
        message: str = ''
        defer: bool = False
    else:
        message: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        defer: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context: Context, _event: Event) -> OperatorResult:
        manager = context.window_manager
        if manager is None:
            return {'CANCELLED'}
        supplied = bool(self.message)
        if not supplied:
            target = manager.operators[-1] if manager.operators else None
            if not isinstance(target, DiagnosticOperator):
                return {'CANCELLED'}
            self.message = target.result_details()
        if supplied or self.defer:
            message = self.message
            def draw(menu: UIPopupMenu, popup_context: Context) -> None:
                draw_paragraph(menu.layout, popup_context, message, width=580)
            def explain() -> None:
                manager.popup_menu(draw, title='Topopatch Details', icon='INFO')
            if not self.defer:
                explain()
            elif not after_redo(context, explain):
                self.report({'WARNING'}, NO_AREA)
                return {'CANCELLED'}
            return {'FINISHED'}
        return manager.invoke_popup(self, width=620)

    def draw(self, context: Context) -> None:
        if self.layout is not None:
            draw_paragraph(self.layout, context, self.message, width=580)
            _ = self.layout.operator('mesh.topopatch_checkpoint', text='Checkpoint')
            self.layout.label(text='Click outside this explanation or press Esc to close.')

    def execute(self, _context: Context) -> OperatorResult:
        return {'FINISHED'}


def problem_indices(reference: str) -> list[int] | None:
    """The vertex indices a refusal recorded for Show Problem Vertices; None when malformed."""
    try:
        values = read_json(reference)
    except ValueError:
        return None
    if not decoded_list(values):
        return None
    indices: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        indices.append(value)
    return indices


def showing_problem(context: Context, reference: str) -> bool:
    """Whether the edit mesh's visible selection is exactly the refusal's problem vertices."""
    indices = problem_indices(reference) if reference != '' else None
    obj = context.active_object
    if indices is None or context.mode != 'EDIT_MESH' or obj is None:
        return False
    live = bmesh.from_edit_mesh(edit_mesh(context))
    visible = [not v.hide for v in live.verts]
    # Show Problem Vertices skips hidden ones, as here.
    shown = {i for i in indices if 0 <= i < len(visible) and visible[i]}
    return len(shown) > 0 and {i for i,
                               v in enumerate(live.verts) if v.select and visible[i]} == shown


class Checkpoint(Operator):
    """Keep the last attempt once; every press copies the same folder path."""
    bl_idname: ClassVar[str] = 'mesh.topopatch_checkpoint'
    bl_label: ClassVar[str] = 'Checkpoint Topopatch Attempt'
    bl_description: ClassVar[str | None] = (
        'Keep the last attempt\'s input and settings for replay and copy its folder path')
    bl_options: ClassVar[set[RegistrationOption]] = {'INTERNAL'}
    if TYPE_CHECKING:
        defer: bool = False
    else:
        defer: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context: Context) -> OperatorResult:
        if self.defer:
            def save() -> None:
                _ = mesh_ops.topopatch_checkpoint('EXEC_DEFAULT')
            if not after_redo(context, save):
                self.report({'ERROR'}, 'Checkpoint failed: ' + NO_AREA)
                return {'CANCELLED'}
            return {'FINISHED'}
        manager = context.window_manager
        if manager is None or len(manager.operators) == 0:
            return {'CANCELLED'}
        target = manager.operators[-1]
        if not isinstance(target, DiagnosticOperator):
            self.report({'WARNING'}, 'The last operation is not a Topopatch operation.')
            return {'CANCELLED'}
        if target.checkpoint_path != '' and Path(target.checkpoint_path).is_dir():
            manager.clipboard = target.checkpoint_path
            self.report({'INFO'}, 'Checkpoint path copied: ' + target.checkpoint_path)
            return {'FINISHED'}
        promotable = (
            target.capture_path != '' and (Path(target.capture_path) / 'input.blend').is_file())
        if not promotable and target.retained_note and not target.reused_result:
            token = target.recovery_token
            # The operator's context expires with this call; the timer runs under its own override.
            if not after_redo(context, lambda: save_retained_checkpoint(bpy.context, token)):
                self.report({'ERROR'}, 'Checkpoint failed: ' + NO_AREA)
                return {'CANCELLED'}
            return {'FINISHED'}
        if not promotable and target.failure_reason == '':
            self.report({'WARNING'}, 'The mesh already holds this result and its automatic '
                        + 'capture was cleared.' if target.capture_path != '' else
                        'The mesh already holds this result. Enable Auto Checkpoints before an '
                        + 'operation to keep a completed attempt.')
            return {'CANCELLED'}
        if (not promotable and target.problem_selected
                and showing_problem(context, target.problem_reference)):
            # Saving now would record Show Problem Vertices' selection as the attempt's input.
            self.report({'WARNING'}, 'The problem vertices replaced the selection this attempt '
                        + 'used. Undo Show Problem Vertices, then press Checkpoint.')
            return {'CANCELLED'}
        try:
            directory = checkpoint(context, target.bl_idname, keywords(target),
                                   capture_path=target.capture_path if promotable else '',
                                   evidence=candidate_audit.latest,
                                   warn=lambda message: self.report({'WARNING'},message),
                                   failure=target.failure_reason,
                                   problem_selected=(target.problem_selected and showing_problem(
                                       context, target.problem_reference)))
        except (OSError, RuntimeError, TypeError) as error:
            self.report({'ERROR'}, f'Checkpoint failed: {error}')
            return {'CANCELLED'}
        capture_storage.invalidate()
        if checkpoint_updated is not None:
            checkpoint_updated(target.recovery_token, target.capture_path, str(directory))
        target.checkpoint_path = str(directory)
        if promotable:
            target.capture_path = str(directory)
        manager.clipboard = str(directory)
        self.report({'INFO'}, 'Checkpoint saved and its path copied: ' + str(directory))
        return {'FINISHED'}


def select_problem_vertices(context: Context, reference: str) -> bool:
    """Replace the input selection after planning/recovery have finished."""
    indices = problem_indices(reference)
    mesh = edit_mesh(context)
    live = bmesh.from_edit_mesh(mesh)
    live.verts.ensure_lookup_table()
    if not indices or any(i < 0 or i >= len(live.verts) for i in indices):
        return False
    visible = [live.verts[index] for index in indices if not live.verts[index].hide]
    if not visible:
        return False
    context.tool_settings.mesh_select_mode = (True, False, False)
    live.select_mode = {'VERT'}
    deselect_all(live)
    for vertex in visible:
        vertex.select_set(True)
    live.select_history.clear()
    live.select_flush_mode()
    bmesh.update_edit_mesh(mesh, destructive=False)
    return True


class SelectProblem(Operator):
    bl_idname: ClassVar[str] = 'mesh.topopatch_select_problem'
    bl_label: ClassVar[str] = 'Show Topopatch Problem Vertices'
    bl_options: ClassVar[set[RegistrationOption]] = {'INTERNAL', 'UNDO'}
    if TYPE_CHECKING:
        reference: str = ''
    else:
        reference: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context: Context) -> bool:
        return editable_schema_poll(cls, context)

    def execute(self, context: Context) -> OperatorResult:
        indices = problem_indices(self.reference)
        mesh = edit_mesh(context)
        live = bmesh.from_edit_mesh(mesh)
        live.verts.ensure_lookup_table()
        if (indices is None or len(indices) == 0
                or any(i < 0 or i >= len(live.verts) for i in indices)):
            self.report({'WARNING'}, 'The problem vertices no longer match this mesh.')
            return {'CANCELLED'}
        manager = context.window_manager
        target = (
            manager.operators[-1] if manager is not None and len(manager.operators) > 0 else None)
        changed = not showing_problem(context, self.reference)
        if not select_problem_vertices(context, self.reference):
            self.report({'WARNING'}, 'The problem vertices are hidden.')
            return {'CANCELLED'}
        if changed and isinstance(target, DiagnosticOperator) and target.problem_reference == self.reference:
            # This command is not registered, so the refused attempt stays the last operation;
            # Checkpoint reads this to avoid saving the replaced selection as that attempt's input.
            target.problem_selected = True
        return {'FINISHED'}
