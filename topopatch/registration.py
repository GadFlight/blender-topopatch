# SPDX-License-Identifier: CC0-1.0
"""Registration of Topopatch's operators, panel, handlers, keymap and scene settings."""
from typing import TYPE_CHECKING, Protocol, TypeIs, final
import bpy
from bpy.types import Context, KeyMap, KeyMapItem, Menu, OperatorProperties
from . import (operation_ui, preferences, fill_score, development, recovery, diagnostics, capture_storage,
               mirror_selection, checkpoints, open_path, exact_circle, polygon_operator,
               patch_operator, outward_operator, patch_material, score_weights)


if TYPE_CHECKING:
    from bpy.props import PropertyDeferred

    class SceneType(Protocol):
        topopatch_search_initialized: PropertyDeferred[bool]
        topopatch_search_seconds: PropertyDeferred[float]
        topopatch_surface_fit_weight: PropertyDeferred[float]
        topopatch_weights: PropertyDeferred

    scene_type: type[SceneType]
else:
    scene_type = bpy.types.Scene


_menu_binding: tuple[KeyMap, KeyMapItem] | None = None


@final
class TopopatchMenu(Menu):
    bl_idname = 'VIEW3D_MT_topopatch'
    bl_label = 'Topopatch'

    def draw(self, _context: Context) -> None:
        layout = self.layout
        if layout is None:
            return
        layout.operator_context = 'INVOKE_DEFAULT'
        for operation in (patch_operator.Topopatch, open_path.SmoothPath, exact_circle.ExactCircle,
                          polygon_operator.PolygonPatch, patch_material.PatchToMaterial,
                          patch_operator.RelaxPatch, outward_operator.RelaxOutward,
                          mirror_selection.MirrorSelection, mirror_selection.SelectLargestPatch):
            _ = layout.operator(operation.bl_idname)


class CallMenuProperties(Protocol):
    name: str


def _is_call_menu_properties(value: object) -> TypeIs[CallMenuProperties]:
    return (isinstance(value, OperatorProperties)
            and value.bl_rna.identifier == 'WM_OT_call_menu')


def vertex_menu(self: Menu, _context: Context) -> None:
    if self.layout is not None:
        self.layout.separator()
        self.layout.menu(TopopatchMenu.bl_idname)


def register() -> None:
    diagnostics.checkpoint_updated = recovery.checkpoint_saved
    diagnostics.cached_capture = recovery.cached_capture
    diagnostics.checkpoint_retained = recovery.checkpoint_retained
    # Reads every source file; a failure here must precede any registration, because
    # Blender does not call unregister() after a failed register().
    development.initialize()
    scene_type.topopatch_search_initialized = bpy.props.BoolProperty(default=False, options={'HIDDEN'})
    scene_type.topopatch_search_seconds = bpy.props.FloatProperty(
        name='Max Search Time (seconds)', default=preferences.DEFAULT_TIMEOUT, min=0.01)
    scene_type.topopatch_surface_fit_weight = bpy.props.FloatProperty(
        name='Default Surface Fit Weight', default=fill_score.DEFAULT_SURFACE_FIT_WEIGHT,
        min=0., soft_max=100., precision=2,
        description='Starting Surface Fit Weight for new fills in this scene')
    bpy.utils.register_class(score_weights.WeightSettings)
    scene_type.topopatch_weights = bpy.props.PointerProperty(type=score_weights.WeightSettings)
    bpy.utils.register_class(score_weights.ResetWeights)
    bpy.utils.register_class(preferences.PathPreferences)
    bpy.utils.register_class(open_path.SmoothPath)
    bpy.utils.register_class(mirror_selection.MirrorSelection)
    bpy.utils.register_class(mirror_selection.SelectLargestPatch)
    bpy.utils.register_class(exact_circle.ExactCircle)
    bpy.utils.register_class(polygon_operator.PolygonPatch)
    bpy.utils.register_class(patch_operator.Topopatch)
    bpy.utils.register_class(patch_operator.RelaxPatch)
    bpy.utils.register_class(outward_operator.RelaxOutward)
    bpy.utils.register_class(patch_material.PatchToMaterial)
    bpy.utils.register_class(diagnostics.ExplainProblem)
    bpy.utils.register_class(diagnostics.Checkpoint)
    bpy.utils.register_class(diagnostics.SelectProblem)
    bpy.utils.register_class(checkpoints.ClearCheckpoints)
    bpy.utils.register_class(checkpoints.TopopatchPanel)
    bpy.utils.register_class(TopopatchMenu)
    bpy.types.VIEW3D_MT_edit_mesh_vertices.append(vertex_menu)
    recovery.install()
    bpy.app.handlers.load_pre.append(mirror_selection.clear)
    bpy.app.handlers.load_post.append(operation_ui.clear)
    bpy.app.handlers.load_post.append(preferences.initialize_search)
    bpy.app.timers.register(preferences.initialize_search, first_interval=0)
    mirror_selection.install_binding()
    global _menu_binding
    manager = bpy.context.window_manager
    config = manager.keyconfigs.addon if manager is not None else None
    if config is not None:
        keymap = config.keymaps.new('Mesh', space_type='EMPTY')
        item = keymap.keymap_items.new('wm.call_menu', 'T', 'PRESS', alt=True)
        _menu_binding = keymap, item
        properties = item.properties
        assert _is_call_menu_properties(properties)
        properties.name = TopopatchMenu.bl_idname


def unregister() -> None:
    operation_ui.clear()
    bpy.app.handlers.load_pre.remove(mirror_selection.clear)
    bpy.app.handlers.load_post.remove(operation_ui.clear)
    bpy.app.handlers.load_post.remove(preferences.initialize_search)
    if bpy.app.timers.is_registered(preferences.initialize_search):
        bpy.app.timers.unregister(preferences.initialize_search)
    capture_storage.cancel()
    global _menu_binding
    if _menu_binding is not None:
        keymap, item = _menu_binding
        keymap.keymap_items.remove(item)
        _menu_binding = None
    mirror_selection.remove_binding()
    bpy.utils.unregister_class(checkpoints.TopopatchPanel)
    bpy.utils.unregister_class(checkpoints.ClearCheckpoints)
    bpy.utils.unregister_class(diagnostics.SelectProblem)
    bpy.utils.unregister_class(diagnostics.Checkpoint)
    recovery.uninstall()
    recovery.clear()
    mirror_selection.clear()
    bpy.types.VIEW3D_MT_edit_mesh_vertices.remove(vertex_menu)
    bpy.utils.unregister_class(TopopatchMenu)
    bpy.utils.unregister_class(diagnostics.ExplainProblem)
    bpy.utils.unregister_class(patch_operator.Topopatch)
    bpy.utils.unregister_class(patch_operator.RelaxPatch)
    bpy.utils.unregister_class(outward_operator.RelaxOutward)
    bpy.utils.unregister_class(patch_material.PatchToMaterial)
    bpy.utils.unregister_class(mirror_selection.MirrorSelection)
    bpy.utils.unregister_class(mirror_selection.SelectLargestPatch)
    bpy.utils.unregister_class(open_path.SmoothPath)
    bpy.utils.unregister_class(preferences.PathPreferences)
    del scene_type.topopatch_search_initialized
    del scene_type.topopatch_search_seconds
    del scene_type.topopatch_surface_fit_weight
    del scene_type.topopatch_weights
    bpy.utils.unregister_class(score_weights.ResetWeights)
    bpy.utils.unregister_class(score_weights.WeightSettings)
    bpy.utils.unregister_class(exact_circle.ExactCircle)
    bpy.utils.unregister_class(polygon_operator.PolygonPatch)
