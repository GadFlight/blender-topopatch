# SPDX-License-Identifier: CC0-1.0
"""Capture mirror selection input once per baseline and publish an atomic multi-object plan."""
from .recovery_identity import editable_schema_poll
from time import perf_counter
from dataclasses import dataclass, replace
from typing import ClassVar, TYPE_CHECKING
import bmesh
import bpy
from bpy.app.handlers import persistent
import numpy as np
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy.ops import OperatorResult
from bpy.types import Context, Event, KeyMap, KeyMapItem, Mesh, Operator
from . import batch_input
from . import batch_mirror
from . import batch_symmetry
from . import mesh_snapshot
from . import symmetry
from . import preferences
from . import analysis_engine
from .analysis_engine import using_native
from .batch_region_input import largest_selection
from .batch_regions import Selection
from . import operation_ui
from collections.abc import Mapping
from .batch_arrays import MirrorRows, axis_maps
from .batch_data import Domain, Flags, MeshData, SelectMode, integer_list
from .diagnostics import is_native_panic, panic_message
from .mesh_utils import (INTERNAL_ERROR, RefusedInput, RegistrationOption, SELECTION_FLAGS, deselect_all,
                         deselect_rows, edit_mesh)


@dataclass(frozen=True)
class Settings:
    """What a retained plan was made for: the mirror axes, whether Topology Mirror is on,
    the select mode and whether the Rust helper planned it."""
    axes: tuple[int, ...]
    topology: bool
    mode: SelectMode
    native: bool


@dataclass
class Retained:
    source: mesh_snapshot.Snapshot
    settings: Settings
    plan: batch_mirror.Plan
    maps: dict[int, MirrorRows]


_retained: dict[int, Retained] = {}


@persistent
def clear(_unused: object = None) -> None:
    _retained.clear()


_binding: tuple[KeyMap, KeyMapItem] | None = None


def remove_binding() -> None:
    global _binding
    if _binding is not None:
        keymap, item = _binding
        keymap.keymap_items.remove(item)
        _binding = None


def install_binding() -> None:
    """Own an add-on override, leaving Blender's default and saved preferences intact."""
    global _binding
    remove_binding()
    manager = bpy.context.window_manager
    config = manager.keyconfigs.addon if manager is not None else None
    if config is not None:
        keymap = config.keymaps.new('Mesh', space_type='EMPTY')
        item = keymap.keymap_items.new(MirrorSelection.bl_idname, 'M', 'PRESS',
                                       ctrl=True, shift=True, head=True)
        _binding = keymap, item


def same_geometry(a: mesh_snapshot.Snapshot, b: mesh_snapshot.Snapshot) -> bool:
    return same_topology(a, b) and all(
        np.array_equal(a.flags[name], b.flags[name]) for name in a.flags
        if name.startswith('.hide_'))


def same_topology(a: mesh_snapshot.Snapshot, b: mesh_snapshot.Snapshot) -> bool:
    return all(np.array_equal(x, y) for x, y in (
        (a.positions, b.positions), (a.edges, b.edges), (a.face_offsets, b.face_offsets),
        (a.corner_vertices, b.corner_vertices), (a.corner_edges, b.corner_edges)))


def same(a: mesh_snapshot.Snapshot, b: mesh_snapshot.Snapshot) -> bool:
    return same_geometry(a, b) and all(
        np.array_equal(a.flags[name], b.flags[name]) for name in SELECTION_FLAGS)


def acquire(context: Context, source: mesh_snapshot.Snapshot) -> Retained:
    obj = context.object
    assert obj is not None and isinstance(obj.data, Mesh)
    axes = tuple(axis for axis, enabled in enumerate(
        (obj.use_mesh_mirror_x, obj.use_mesh_mirror_y, obj.use_mesh_mirror_z)) if enabled)
    if not axes:
        raise symmetry.SymmetryError('Enable a mesh symmetry axis to mirror the selection.')
    settings = Settings(axes, obj.data.use_mirror_topology,
                        SelectMode.from_tool(context.tool_settings.mesh_select_mode), using_native())
    retained = _retained.get(obj.session_uid)
    reuse_maps = (retained is not None and retained.settings == settings
                  and same_topology(retained.source, source)
                  and np.array_equal(retained.source.flags['.hide_vert'],
                                     source.flags['.hide_vert']))
    if reuse_maps and retained is not None:
        if settings.topology:
            reuse_maps = same_geometry(retained.source, source)
        relevant = [name for domain in Domain if settings.mode.enabled(domain)
                    for name in ('.select_' + domain.suffix, '.hide_' + domain.suffix)]
        if reuse_maps and all(np.array_equal(retained.source.flags[name], source.flags[name])
                              for name in relevant):
            return replace(retained, source=source)
    data = MeshData(source)
    if reuse_maps and retained is not None and not settings.topology:
        maps = retained.maps
    elif settings.topology:
        # Blender owns distorted Topology Mirror correspondence; only unresolved axes reach
        # its decoder, and no BMesh or callback into Blender survives acquisition.
        maps = axis_maps(symmetry.topology_rows(context, data, axes, None))
    else:
        captured = batch_symmetry.exact_maps(data, axes, symmetry.MIRROR_DISTANCE, None)
        maps = {axis: mapping for axis, mapping in captured.items() if mapping is not None}
        missing = tuple(axis for axis in axes if axis not in maps)
        if missing:
            maps.update(axis_maps(batch_symmetry.geometric_maps(
                data, missing, symmetry.MIRROR_DISTANCE, None)))
    result = batch_mirror.plan(data, {axis: maps[axis] for axis in axes}, settings.mode)
    return Retained(source, settings, result, maps)


def apply(mesh: Mesh, selected: batch_mirror.Selection,
          current: Mapping[str, Flags] | None = None) -> bool:
    """Publish the planned selection; `current` is the captured selection the mesh still has."""
    bm = bmesh.from_edit_mesh(mesh)
    domains = ((bm.verts, selected.vertices, '.select_vert'),
               (bm.edges, selected.edges, '.select_edge'),
               (bm.faces, selected.faces, '.select_poly'))
    can_be_unchanged = False
    if current is not None:
        can_be_unchanged = all(all(current[name].item(row) for row in rows)
                               for _, rows, name in domains)
        if can_be_unchanged and all(np.count_nonzero(current[name]) == len(rows)
                                   for _, rows, name in domains):
            return False
    if current is None:
        deselect_all(bm)
    else:
        deselect_rows(bm, current)
    for elements, indices, _ in domains:
        elements.ensure_lookup_table()
        for index in indices:
            elements[index].select_set(True)
    bm.select_flush_mode()
    if current is not None and can_be_unchanged and all(
            all(element.select == current[name].item(row) for row, element in enumerate(elements))
            for elements, _, name in domains):
        return False
    bm.select_history.clear()
    bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
    return True


class SelectLargestPatch(Operator):
    bl_idname: ClassVar[str] = 'mesh.topopatch_select_largest_patch'
    bl_label: ClassVar[str] = 'Select Largest Patch'
    bl_description: ClassVar[str | None] = 'Keep the largest connected selection on the active mesh'
    bl_options: ClassVar[set[RegistrationOption]] = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context: Context) -> bool:
        return editable_schema_poll(cls, context)

    def execute(self, context: Context) -> OperatorResult:
        mesh = edit_mesh(context)
        source = mesh_snapshot.capture_prepared(bmesh.from_edit_mesh(mesh), mesh.session_uid)
        domain = SelectMode.from_tool(context.tool_settings.mesh_select_mode).highest
        settings = preferences.addon_preferences(context)
        previous = analysis_engine.enabled
        try:
            if settings is not None:
                analysis_engine.allow_native(not settings.python_only)
            flags = largest_selection(Selection(MeshData(source)), domain).data.source.flags
        finally:
            analysis_engine.allow_native(previous)
        rows = integer_list(np.flatnonzero(flags['.select_'+domain.suffix]
                                           & ~flags['.hide_'+domain.suffix]).astype(np.int32))
        if not rows:
            self.report({'INFO'}, 'No selected patch on the active mesh.')
            return {'CANCELLED'}
        selection = batch_mirror.Selection()
        selection.of(domain).update(rows)
        return {'FINISHED'} if apply(mesh, selection, source.flags) else {'CANCELLED'}


class MirrorSelection(Operator):
    bl_idname: ClassVar[str] = 'mesh.topopatch_mirror_selection'
    bl_label: ClassVar[str] = 'Topopatch Mirror / Unmirror Selection'
    bl_description: ClassVar[str | None] = 'Complete mirrored selection, or keep one preferred side'
    bl_options: ClassVar[set[RegistrationOption]] = {'REGISTER', 'UNDO'}
    if TYPE_CHECKING:
        reverse: bool = False
        action: str = ''
        outcome: str = 'REFUSED'
    else:
        reverse: BoolProperty(name='Reverse Direction', default=False, options={'SKIP_SAVE'})
        action: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
        outcome: EnumProperty(items=[('REFUSED', 'Not applied', ''),
            ('INTERNAL', 'Operation stopped', ''), ('MIRRORED', 'Mirrored', ''),
            ('UNMIRRORED', 'Unmirrored', '')], default='REFUSED', options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context: Context) -> bool:
        return editable_schema_poll(cls, context)

    def invoke(self, context: Context, _event: Event) -> OperatorResult:
        self.reverse = False
        return self.execute(context)

    def draw(self, context: Context) -> None:
        if self.layout is not None:
            _ = operation_ui.result(self.layout, context, self.result_status())
            row = self.layout.row()
            row.enabled = self.outcome == 'UNMIRRORED'
            row.prop(self, 'reverse')

    def result_status(self) -> operation_ui.Status:
        if self.outcome == 'INTERNAL':
            return operation_ui.Status('Internal error', self.action.removeprefix(INTERNAL_ERROR),
                                       'ERROR', self.bl_label)
        if self.outcome == 'REFUSED':
            return operation_ui.Status('Not applied', self.action, 'WARNING', self.bl_label)
        return operation_ui.Status('Applied', self.action, 'SUCCESS', self.bl_label)

    def execute(self, context: Context) -> OperatorResult:
        started = perf_counter()
        self.outcome = 'REFUSED'
        preferences.configure(context)
        plans: list[tuple[Mesh, Retained]] = []
        retained: dict[int, Retained] = {}
        try:
            for obj in context.objects_in_mode_unique_data:
                if not isinstance(obj.data, Mesh):
                    continue
                with context.temp_override(object=obj, active_object=obj):
                    source = batch_input.capture_core(obj, context)
                    if not np.any(source.flags['.select_vert'] & ~source.flags['.hide_vert']):
                        continue
                    item = acquire(context, source)
                plans.append((obj.data, item))
                retained[obj.session_uid] = item
            if not plans or not any(item.plan.complete.any() for _, item in plans):
                raise symmetry.SymmetryError('Select mesh elements to mirror or unmirror.')
        except RefusedInput as error:
            self.action = str(error)
            operation_ui.remember(self.result_status(), elapsed=perf_counter()-started)
            self.report({'WARNING'}, self.action)
            return {'CANCELLED'}
        except ValueError as error:
            self.outcome = 'INTERNAL'
            self.action = INTERNAL_ERROR + str(error)
            operation_ui.remember(self.result_status(), elapsed=perf_counter()-started)
            self.report({'ERROR'}, self.action)
            return {'CANCELLED'}
        except BaseException as error:
            if not is_native_panic(error):
                raise
            self.outcome = 'INTERNAL'
            self.action = panic_message(error)
            operation_ui.remember(self.result_status(), elapsed=perf_counter()-started)
            self.report({'ERROR'}, self.action)
            return {'CANCELLED'}
        unmirror = all(item.plan.symmetric for _, item in plans)
        changed = False
        for mesh, item in plans:
            result = item.plan
            changed |= apply(mesh, (result.negative if self.reverse else result.positive)
                             if unmirror else result.complete, item.source.flags)
        clear()
        _retained.update(retained)
        self.outcome = 'UNMIRRORED' if unmirror else 'MIRRORED'
        self.action = ('Unmirrored selection: kept the '
                       + ('negative' if self.reverse else 'positive') + ' side.' if unmirror
                       else 'Mirrored selection: added matching counterparts.')
        if not changed:
            self.action = 'The selection is unchanged.'
        operation_ui.remember(self.result_status(), elapsed=perf_counter()-started)
        return {'FINISHED'}
