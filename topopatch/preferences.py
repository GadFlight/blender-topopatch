# SPDX-License-Identifier: CC0-1.0
"""Topopatch add-on preferences and their typed lookup.

Budget, development, diagnostics and the sidebar all read these settings, and budget imports
development and diagnostics, so this module depends only on `analysis_engine`.
"""
from typing import TYPE_CHECKING, ClassVar, Protocol, TypeIs
import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, FloatProperty
from bpy.types import AddonPreferences, Context, Scene
from .analysis_engine import allow_native, installed, load_error

# Fresh-operation search budget when the preference is unavailable (also its default).
DEFAULT_TIMEOUT = 5.0


class SearchSettings(Protocol):
    topopatch_search_initialized: bool
    topopatch_search_seconds: float
    topopatch_surface_fit_weight: float


def search_settings(value: object) -> TypeIs[SearchSettings]:
    """Narrow only scenes carrying the registered search settings."""
    if not isinstance(value, Scene):
        return False
    initialized = value.bl_rna.properties.get('topopatch_search_initialized')
    seconds = value.bl_rna.properties.get('topopatch_search_seconds')
    weight = value.bl_rna.properties.get('topopatch_surface_fit_weight')
    return (initialized is not None and initialized.bl_rna.identifier == 'BoolProperty'
            and seconds is not None and seconds.bl_rna.identifier == 'FloatProperty'
            and weight is not None and weight.bl_rna.identifier == 'FloatProperty')


def sidebar_settings(context: Context) -> SearchSettings | None:
    scene = context.scene
    if not search_settings(scene):
        return None
    settings = scene
    if (not settings.topopatch_search_initialized
            and not bpy.app.timers.is_registered(initialize_search)):
        bpy.app.timers.register(initialize_search, first_interval=0)
    return settings


@persistent
def initialize_search(_unused: object = None) -> None:
    """Initialize project values outside draw, also covering newly created scenes."""
    preferences = addon_preferences(bpy.context)
    value = preferences.trial_seconds if preferences is not None else DEFAULT_TIMEOUT
    for scene in bpy.data.scenes:
        if not search_settings(scene):
            continue
        settings = scene
        if not settings.topopatch_search_initialized:
            settings.topopatch_search_seconds = value
            settings.topopatch_search_initialized = True


class PathPreferences(AddonPreferences):
    bl_idname: ClassVar[str] = __package__ or 'topopatch'
    if TYPE_CHECKING:
        show_allowances: bool = False
        trial_seconds: float = DEFAULT_TIMEOUT
        development_capture: bool = False
        python_only: bool = False
    else:
        # Off by default: every execution would otherwise write a whole-scene .blend copy,
        # including each adjustment replay and every automated test run.
        show_allowances: BoolProperty(name='Show Allowances', default=False,
            description='Expand allowance controls in Adjust Last Operation')
        development_capture: BoolProperty(name='Auto checkpoints', default=False,
            description='Save every operation input, settings and trace locally for replay; '
                        + 'the Checkpoint button keeps one attempt deliberately')
        python_only: BoolProperty(name='Python code only', default=False,
            description='Stop using the installed Rust helper so the pure Python '
                        + 'performance can be compared; off uses the Rust helper when installed')
        trial_seconds: FloatProperty(
            name='Default Max Search Time (seconds)', default=DEFAULT_TIMEOUT, min=0.01,
            description='Initialize the sidebar search time in projects without a saved value')

    def draw(self, _context: Context) -> None:
        if self.layout is not None:
            self.layout.prop(self, 'trial_seconds')
            self.layout.prop(self, 'development_capture')
            self.layout.prop(self, 'python_only')
            if load_error:
                self.layout.label(text='Rust helper failed to load. Using Python.',icon='ERROR')
                self.layout.label(text=load_error)
            else:
                self.layout.label(text='Rust helper installed' if installed()
                                  else 'Python code only (Rust helper not installed)')


def addon_preferences(context: Context) -> PathPreferences | None:
    """The registered preferences; None when the add-on is not enabled, as during replay."""
    addon = context.preferences.addons.get(PathPreferences.bl_idname)
    preferences = addon.preferences if addon is not None else None
    return preferences if isinstance(preferences, PathPreferences) else None


def trial_seconds(context: Context) -> float:
    initialize_search()
    settings = sidebar_settings(context)
    if settings is not None:
        return settings.topopatch_search_seconds
    preferences = addon_preferences(context)
    return preferences.trial_seconds if preferences is not None else DEFAULT_TIMEOUT


def configure(context: Context) -> None:
    """Apply the Python Code Only toggle; without preferences the previous choice stands."""
    preferences = addon_preferences(context)
    if preferences is not None:
        allow_native(not preferences.python_only)
