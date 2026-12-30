# SPDX-License-Identifier: CC0-1.0
"""The sidebar's scoring weights: scene settings, their record in each operation and the search
that uses them (`candidate_audit.Weights`)."""
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from json import dumps, loads
from typing import ClassVar, Final, Protocol, TypeIs, final
from bpy.ops import OperatorResult
from bpy.props import FloatProperty
from bpy.types import Context, Operator, PropertyGroup, Scene, UILayout
from . import fill_score
from .analysis_engine import current_engine, using_native
from .candidate_audit import Weights, weights
from .development import decoded_object
from .mesh_utils import RegistrationOption

PANEL = 'topopatch_scoring_weights'
DEFAULTS: Final[dict[str, float]] = asdict(Weights())
# Circles have no Surface Fit Weight of their own, so their record carries the scene's.
SURFACE = 'surface'


@dataclass(frozen=True, slots=True)
class Entry:
    """How the sidebar presents one weight."""
    name: str
    label: str
    description: str


@dataclass(frozen=True, slots=True)
class Section:
    label: str
    entries: tuple[Entry, ...]


SECTIONS: Final = (
    Section('Edge Flow', (
        Entry('bends', 'Row Bends', 'Rows of faces that turn, including where they cross the patch border'),
        Entry('poles', 'Poles', 'Each vertex without four edges'),
        Entry('stopped', 'Stopped Rows', 'Each row that enters the patch and never leaves it'),
        Entry('stopped_first', 'First Stopped Rows',
              'The square root of the number of stopped rows, so the first few cost the most'),
        Entry('stopped_share', 'Share of Stopped Rows', 'The fraction of entering rows that stop'),
        Entry('winding', 'Winding Rows', 'Each row that winds like a screw thread instead of closing into a loop'),
        Entry('crossings', 'Material Crossings', 'Rows that bend or stop where they cross a material border'))),
    Section('Face Shape', (
        Entry('shear', 'Skewed Corners', 'How far corners are from square. Scales every face shape cost below'),
        Entry('stretch', 'Stretched Faces',
              'How much longer than wide faces are. Scales every face shape cost below'),
        Entry('typical_face', 'Typical Face', 'The shape of the median face'),
        Entry('average_face', 'Average Face', 'The mean shape of all faces'),
        Entry('worst_tenth', 'Worst Tenth', 'The shape that the worst tenth of the faces all reach or exceed'),
        Entry('worst_twentieth', 'Worst Twentieth', 'The mean shape of the worst twentieth of the faces'),
        Entry('bad_faces', 'Bad Faces', 'Every badly skewed, stretched, closed or inverted face'),
        Entry('size_jumps', 'Size Jumps', 'Neighboring faces of very different sizes'),
        Entry('triangles', 'Triangles', 'The square root of the number of triangles'))),
    Section('Request', (
        Entry('density', 'Face Count', 'Missing the face count that Density asks for'),
        Entry('uneven', 'Uneven Density', 'Uneven face sizes in a Density fill'),
        Entry('shallow', 'Shallow Coarse Faces', 'Faces shorter than Coarseness asks for'),
        Entry('allowances', 'Allowances', 'Each border face added or kept through an allowance'))))


class WeightSettings(PropertyGroup):
    """One number for each of `Weights`' fields, under the same name."""


# `register_class` turns these into Blender properties.
WeightSettings.__annotations__ = {
    entry.name: FloatProperty(name=entry.label, default=DEFAULTS[entry.name], min=0.,
        soft_max=max(10., 5.*DEFAULTS[entry.name]), precision=3, step=10,
        description=f'{entry.description}. Higher avoids it more; zero ignores it. Default {DEFAULTS[entry.name]:g}')
    for section in SECTIONS for entry in section.entries}


class WeightedScene(Protocol):
    topopatch_weights: WeightSettings
    topopatch_surface_fit_weight: float


def weighted(value: object) -> TypeIs[WeightedScene]:
    return isinstance(value, Scene) and value.bl_rna.properties.get('topopatch_weights') is not None


def _exact(value: object) -> float:
    """A stored setting without the noise of Blender's 32-bit numbers, so defaults stay exact."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f'Expected a number, not {value!r}')
    return float(f'{value:.7g}')


def _setting(settings: WeightSettings, name: str) -> float:
    return _exact(settings.path_resolve(name))


def recorded(context: Context, *, surface: bool) -> str:
    """The scene's weights that differ from the defaults, as the operation records them.
    `surface` includes the Surface Fit Weight."""
    scene = context.scene
    if not weighted(scene):
        return ''
    changed = {name: value for name, default in DEFAULTS.items()
               if (value := _setting(scene.topopatch_weights, name)) != default}
    if surface and (value := _exact(scene.topopatch_surface_fit_weight)) != fill_score.DEFAULT_SURFACE_FIT_WEIGHT:
        changed[SURFACE] = value
    return dumps(changed, sort_keys=True, separators=(',', ':')) if changed else ''


def _changed(record: str) -> dict[str, float]:
    loaded: object = loads(record) if record else {}
    if not decoded_object(loaded):
        raise ValueError('Scoring weights must be named numbers')
    changed = {name: _exact(value) for name, value in loaded.items()}
    unknown = changed.keys()-DEFAULTS.keys()-{SURFACE}
    if unknown or not all(0. <= value < float('inf') for value in changed.values()):
        raise ValueError(f'Invalid scoring weights {record}')
    return changed


def surface_weight(record: str) -> float:
    """The Surface Fit Weight an operation without its own setting recorded."""
    return _changed(record).get(SURFACE, fill_score.DEFAULT_SURFACE_FIT_WEIGHT)


@contextmanager
def applied(record: str) -> Generator[None]:
    """Score fills with an operation's recorded weights, in Python and the Rust helper alike."""
    changed = _changed(record)
    _ = changed.pop(SURFACE, None)
    engine = current_engine() if using_native() else None
    previous = None if engine is None else engine.set_score_weights(changed)
    token = weights.set(replace(Weights(), **changed))
    try:
        yield
    finally:
        weights.reset(token)
        if engine is not None and previous is not None:
            _ = engine.set_score_weights(previous)


@final
class ResetWeights(Operator):
    bl_idname: ClassVar[str] = 'mesh.topopatch_reset_weights'
    bl_label: ClassVar[str] = 'Reset to Defaults'
    bl_description: ClassVar[str | None] = "Restore every scoring weight, including Surface Fit Weight, in this scene"
    bl_options: ClassVar[set[RegistrationOption]] = {'INTERNAL', 'UNDO'}

    def execute(self, context: Context) -> OperatorResult:
        scene = context.scene
        if not weighted(scene):
            return {'CANCELLED'}
        for name in DEFAULTS:
            scene.topopatch_weights.property_unset(name)
        scene.topopatch_surface_fit_weight = fill_score.DEFAULT_SURFACE_FIT_WEIGHT
        return {'FINISHED'}


def draw(layout: UILayout, context: Context) -> None:
    """The sidebar's collapsed section of weights for new fills."""
    scene = context.scene
    if not isinstance(scene, Scene) or not weighted(scene):
        return
    header, body = layout.panel(PANEL, default_closed=True)
    header.label(text='Scoring Weights')
    if body is None:
        return
    column = body.column(align=True)
    _row(column, scene, 'topopatch_surface_fit_weight', 'Surface Fit')
    for section in SECTIONS:
        column.separator()
        column.label(text=section.label)
        for entry in section.entries:
            _row(column, scene.topopatch_weights, entry.name, entry.label)
    column.separator()
    _ = column.operator(ResetWeights.bl_idname, icon='LOOP_BACK')


def _row(layout: UILayout, data: Scene | WeightSettings, name: str, label: str) -> None:
    row = layout.split(factor=.62, align=True)
    row.label(text=label)
    row.prop(data, name, text='')
