# SPDX-License-Identifier: CC0-1.0
"""Shared result presentation for adjustable operations and the GadTools sidebar."""
from dataclasses import dataclass
from typing import Literal, Protocol, TypeIs
from bpy.types import Context, OperatorProperties, UILayout, bpy_struct
from bpy.app.handlers import persistent
import blf

type Tone = Literal['SUCCESS', 'WARNING', 'ERROR', 'READY']


@dataclass(frozen=True)
class Status:
    title: str = 'Ready'
    detail: str = 'Run a Topopatch operation to see its result here.'
    tone: Tone = 'READY'
    operation: str = ''
    select_largest: bool = False


last = Status()
last_details = ''
last_elapsed: float | None = None


class DeferredAction(Protocol):
    defer: bool


class Explanation(Protocol):
    message: str


def explanation_action(value: object) -> TypeIs[Explanation]:
    return (isinstance(value, OperatorProperties)
            and value.bl_rna.identifier == 'MESH_OT_topopatch_explain')


def deferred_action(value: object) -> TypeIs[DeferredAction]:
    """Only the two registered diagnostic actions expose this RNA property."""
    return (isinstance(value, OperatorProperties) and value.bl_rna.identifier in
            ('MESH_OT_topopatch_explain', 'MESH_OT_topopatch_checkpoint'))


def paragraph(layout: UILayout, context: Context, text: str) -> None:
    scale = context.preferences.system.ui_scale
    blf.size(0, context.preferences.ui_styles[0].widget.points * scale)
    width = min(240, max(100, context.region.width/scale-60 if context.region else 240))*scale
    line = ''
    column = layout.column(align=True)
    for word in text.split():
        candidate = f'{line} {word}' if line else word
        if line and blf.dimensions(0, candidate)[0] > width:
            column.label(text=line)
            line = word
        else:
            line = candidate
    if line:
        column.label(text=line)


@dataclass(frozen=True, slots=True)
class Actions:
    """Which result buttons are available: Explain (details) and Save Checkpoint."""
    details: bool
    checkpoint: bool


def result(layout: UILayout, context: Context, status: Status, *,
           actions: Actions | None = None) -> UILayout:
    box = layout.box()
    header = box.split(factor=.75) if actions is not None else box
    row = header.row()
    row.alert = status.tone == 'ERROR'
    icons: dict[Tone, Literal['COLLECTION_COLOR_04', 'COLLECTION_COLOR_03', 'COLLECTION_COLOR_01',
                              'INFO']] = {'SUCCESS': 'COLLECTION_COLOR_04',
                                          'WARNING': 'COLLECTION_COLOR_03',
                                          'ERROR': 'COLLECTION_COLOR_01', 'READY': 'INFO'}
    row.label(text=status.title, icon=icons[status.tone])
    if actions is not None:
        buttons = header.row(align=True)
        buttons.operator_context = 'INVOKE_DEFAULT'
        details = buttons.row(align=True)
        details.enabled = actions.details
        action = details.operator('mesh.topopatch_explain', text='', icon='INFO')
        if deferred_action(action):
            action.defer = True
        saved = buttons.row(align=True)
        saved.enabled = actions.checkpoint
        action = saved.operator('mesh.topopatch_checkpoint', text='', icon='BOOKMARKS')
        if deferred_action(action):
            action.defer = True
    if status.detail:
        paragraph(box, context, status.detail)
    if status.select_largest and actions is None:
        _ = box.operator('mesh.topopatch_select_largest_patch')
    return box


def field(layout: UILayout, operator: bpy_struct, name: str, label: str) -> None:
    """Explicit labels keep numeric controls compact and leave shape names readable."""
    row = layout.split(factor=.42)
    row.label(text=label)
    row.prop(operator, name, text='')


def coarseness(layout: UILayout, operator: bpy_struct, automatic: bool) -> None:
    row = layout.split(factor=.42)
    row.label(text='Coarseness')
    controls = row.split(factor=.78)
    value = controls.row(align=True)
    value.enabled = not automatic
    if automatic:
        value.label(text='Auto')
    else:
        value.prop(operator, 'coarse_spacing', text='')
    action = controls.row(align=True)
    action.prop(operator, 'coarse_auto', text='Auto', toggle=True)


def remember(status: Status, details: str = '', *, elapsed: float | None = None) -> None:
    global last, last_details, last_elapsed
    last_elapsed = elapsed
    last = status
    last_details = details if details != f'{status.title}. {status.detail}'.strip() else ''


@persistent
def clear(_unused: object = None) -> None:
    remember(Status())
