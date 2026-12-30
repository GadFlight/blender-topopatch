# SPDX-License-Identifier: CC0-1.0
"""Tag a resolved patch and its reflected faces without changing geometry or selection."""
from .recovery_identity import editable_schema_poll
from collections import Counter
from .preferences import configure
from .mesh_snapshot import material_indices
from colorsys import hsv_to_rgb
from dataclasses import asdict, dataclass
import json
from typing import TYPE_CHECKING, ClassVar, Protocol, final, override, TypeGuard
import bmesh
import bpy
import numpy as np
from numpy.typing import NDArray
from bpy.props import BoolProperty, IntProperty, StringProperty
from bpy.types import (Collection, Context, ID, IntAttribute, Material, Mesh, NodeSocketColor,
                       Object, Scene)
from bpy.ops import OperatorResult
from .modeless import ModelessOperator, ModelessRetry, publish_from_edit_mode
from .geometry import CircleRetry
from . import operation_ui
from .development import decoded_object, read_json
from .mesh_utils import RefusedInput, RegistrationOption, edit_mesh, effective_material_slot
from .batch_arrays import Maps, map_buffers, BlenderInt, blender_ints
from .batch_data import MeshData, Integers, integer_list, matching_faces
from .batch_regions import Selection
from .batch_region_input import bands, regions
from .batch_outward import Reflections
from .batch_boundary import Facts, native_refusal, require_visible
from .geometry_core import native_call
from .analysis_engine import NativeMaterialPatch, current_engine, using_native
from .batch_input import capture_core
from .batch_symmetry import geometric_maps
from .symmetry import MIRROR_DISTANCE, MissingSourceMirror, topology_rows


class _IDUser(Protocol):
    def user_of_id(self, other: ID, /) -> int: ...


def _counts_users(holder: ID) -> TypeGuard[_IDUser]:
    return holder.bl_rna.functions.get('user_of_id') is not None


def has_other_material_use(holder: ID, material: Material, slot_count: int) -> bool:
    # Blender exposes this method dynamically, outside the generated RNA stubs.
    return slot_count == 0 or not _counts_users(holder) or holder.user_of_id(material) > slot_count


@dataclass(frozen=True, slots=True)
class FaceSlots:
    """Every face's material index and the mesh's material slot count."""
    indices: Integers
    count: int


@dataclass(frozen=True, slots=True)
class FaceSetPlan:
    """The face-set attribute to write (None to create it), its current values and the new
    face-set identifier."""
    attribute: IntAttribute | None
    values: Integers
    identifier: int


@dataclass(frozen=True, slots=True)
class SlotUse:
    """A datablock's slot holding a material."""
    holder: ID
    material: Material | None


def native_material_patch(data: MeshData, maps: Maps,
                          slots: FaceSlots | None) -> NativeMaterialPatch | None:
    """A Patch to Material request's one Rust helper call, or None under Python Code Only.

    It makes the decisions of `patch_faces` and, given the mesh's face slots and slot
    count, of `border_material_slot`; its refusal is raised here.
    """
    native = data.native_regions() if using_native() else None
    if native is None:
        return None
    with native_call('matching material faces', refusal=native_refusal):
        found = native.material_patch(map_buffers(maps), None if slots is None else slots.indices,
                                      0 if slots is None else slots.count, None)
        if found.failure is not None:
            raise found.failure
    return found


def patch_faces(data: MeshData, maps: Maps, *,
                unmatched: list[int] | None = None) -> set[int]:
    """Resolve faces or rims; reflect face connectivity, never incident outside faces.

    Each unique visible counterpart is assigned. Record a source in `unmatched`
    when one or more of its face images cannot be resolved uniquely. With the Rust helper,
    `native_material_patch` decides this in one call.
    """
    found = native_material_patch(data, maps, None)
    if found is not None:
        if unmatched is not None:
            unmatched.extend(found.unmatched)
        return set(found.faces)
    source = data.source
    faces = set(integer_list(np.flatnonzero(source.flags['.select_poly']
                                            & ~source.flags['.hide_poly']).astype(np.int32)))
    # Edit-mode selection flushing already marks complete faces in edge and vertex modes.
    if not faces:
        selection = Selection(data)
        selected_bands = bands(selection, None)
        selected = ([band.faces for band in selected_bands]
                    if selected_bands is not None else [region.faces for region in regions(
                        selection, None, allow_holes=True)])
        faces = {face for region in selected for face in region}
    if maps:
        data.index()
        reflections = Reflections(maps)
        axes = sum(1 << entry.axis for entry in maps)
        images_by_mask = {mask: Reflections(tuple(pair for pair in maps if mask & (1 << pair.axis)))
                          for mask in range(1, axes+1) if mask & axes == mask}
        cached_images: dict[int, dict[int, int]] = {}

        def vertex_images(vertex: int) -> dict[int, int]:
            if (cached := cached_images.get(vertex)) is not None:
                return cached
            try:
                result = {mask: row for mask, row in reflections.orbit(vertex).by_mask().items()
                          if mask}
            except MissingSourceMirror:
                result = {}
                for mask, subset in images_by_mask.items():
                    # `subset` holds exactly the axes in `mask`, so this is its all-axes image.
                    try:
                        result[mask] = subset.orbit(vertex).image(mask)
                    except MissingSourceMirror:
                        continue
            cached_images[vertex] = result
            return result

        for face in sorted(faces):
            images = [vertex_images(vertex) for vertex in integer_list(data.corners(face))]
            matches: list[int | None] = []
            for mask in images_by_mask:
                if not all(mask in image for image in images):
                    matches.append(None)
                    continue
                corners = tuple(image[mask] for image in images)
                candidates = matching_faces(data, corners)
                matches.append(candidates[0] if len(candidates) == 1 else None)
            if unmatched is not None and any(match is None for match in matches):
                unmatched.append(face)
            faces.update(match for match in matches if match is not None)
    hidden = source.flags['.hide_poly']
    if np.any(source.flags['.hide_vert']):
        hidden = hidden.copy()
        np.logical_or.at(hidden, data.face_rows(),
                         source.flags['.hide_vert'][source.corner_vertices])
    faces = {face for face in faces if not hidden.item(face)}
    if len(faces) == 0:
        raise CircleRetry('The patch contains no visible faces to assign a material to.')
    require_visible(data, (v for face in faces for v in integer_list(data.corners(face))))
    return faces


def unused_color() -> tuple[float, float, float, float]:
    """Choose the palette candidate furthest from existing material viewport colors."""
    colors = [material.diffuse_color[:3] for material in bpy.data.materials]
    candidates = [hsv_to_rgb((i * .61803398875) % 1, saturation, value)
                  for i in range(64) for saturation in (.5, .8) for value in (.55, .9)]
    def distance(color: tuple[float, float, float]) -> float:
        return min((sum((a-b)**2 for a, b in zip(color, used)) for used in colors), default=1)
    return (*max(candidates, key=distance), 1)


def face_set_values(mesh: Mesh) -> Integers:
    """Read current face sets, including unsynchronized Edit Mode values."""
    attribute = mesh.attributes.get('.sculpt_face_set')
    if attribute is None:
        return np.ones(len(mesh.polygons), dtype=np.int32)
    assert isinstance(attribute, IntAttribute) and attribute.domain == 'FACE'
    if mesh.is_editmode:
        bm = bmesh.from_edit_mesh(mesh)
        layer = bm.faces.layers.int.get('.sculpt_face_set')
        assert layer is not None
        return np.fromiter((face[layer] for face in bm.faces), dtype=np.int32, count=len(bm.faces))
    values = np.empty(len(attribute.data), dtype=BlenderInt)
    attribute.data.foreach_get('value', values)
    return values.view(np.int32)


def next_face_set(values: Integers) -> int:
    # Convert the extrema to Python integers before negating INT32_MIN.
    minimum: NDArray[np.int32] = np.asarray(np.min(values, initial=0), dtype=np.int32)
    maximum: NDArray[np.int32] = np.asarray(np.max(values, initial=0), dtype=np.int32)
    largest = max(-minimum.item(), maximum.item())
    limit = 2147483647
    if largest < limit:
        return largest+1
    engine = current_engine() if using_native() else None
    if engine is not None:
        available = engine.free_face_set(values)
    else:
        upper = min(len(values)+1, limit)
        used = {abs(value) for value in integer_list(values) if 0 < abs(value) <= upper}
        available = next((candidate for candidate in range(1, upper+1)
                          if candidate not in used), None)
    if available is None:
        raise ModelessRetry('Every positive sculpt face-set identifier is already in use.')
    return available


def border_material_slot(data: MeshData, faces: set[int], materials: dict[int, int],
                         slots: int) -> int:
    """Return the one-based slot on the selected side of the patch border (Python Code Only;
    the Rust helper decides it in `native_material_patch`)."""
    boundary = Facts.capture(data, faces).boundary
    border_faces = {face for edge in boundary for face in integer_list(data.edge_faces.at(edge))
                    if face in faces}
    candidates = {effective_material_slot(materials[face], slots)
                  for face in (border_faces or faces)}
    if len(candidates)==1:
        return next(iter(candidates))+1
    if not border_faces:
        raise ModelessRetry('This patch has no border to identify its main material. '
                            + 'Select a patch with a border or turn off Preserve Other Materials.')
    raise ModelessRetry('More than one material touches the patch border. '
                        + 'Select a patch bounded by one material or turn off Preserve Other Materials.')


def validate_assignment(mesh: Mesh, materials: dict[int, int], create_face_set: bool, *,
                        preserve_specialized: bool, base_slot: int) -> FaceSetPlan | None:
    if preserve_specialized:
        slots = len(mesh.materials)
        if not 1 <= base_slot <= max(1, slots):
            raise ModelessRetry('The chosen base material slot does not exist.')
        if all(effective_material_slot(index, slots) != base_slot - 1
               for index in materials.values()):
            raise ModelessRetry(
                'No patch faces use the chosen base material; existing materials were kept.')
    if not create_face_set:
        return None
    attribute = mesh.attributes.get('.sculpt_face_set')
    if attribute is not None and (not isinstance(attribute, IntAttribute)
                                  or attribute.domain != 'FACE'):
        raise ModelessRetry('The existing sculpt face-set attribute has an incompatible type.')
    values = face_set_values(mesh)
    return FaceSetPlan(attribute, values, next_face_set(values))


def refusal(mesh: Mesh, materials: dict[int, int], create_face_set: bool, *,
            preserve_specialized: bool, base_slot: int) -> str | None:
    """Preflight in Edit Mode so settings can be corrected in Adjust Last Operation."""
    try:
        _ = validate_assignment(mesh, materials, create_face_set,
                                preserve_specialized=preserve_specialized, base_slot=base_slot)
    except ModelessRetry as error:
        return str(error)
    return None


def assign(mesh: Mesh, indices: set[int], create_face_set: bool, *,
           preserve_specialized: bool = False, base_slot: int = 1, material_name: str = "Patch") -> int:
    """Publish in Object Mode so materials and mesh attributes share the undo snapshot."""
    materials = {i: mesh.polygons[i].material_index for i in indices}
    face_set = validate_assignment(mesh, materials, create_face_set,
                                   preserve_specialized=preserve_specialized, base_slot=base_slot)
    slots = len(mesh.materials)
    if preserve_specialized:
        indices = {i for i, index in materials.items()
                   if effective_material_slot(index, slots) == base_slot - 1}
    # A new last slot would otherwise capture faces whose old index clamped to the last slot.
    outliers: list[int] = []
    if mesh.attributes.get('material_index') is not None:
        outliers = integer_list(np.flatnonzero(
            material_indices(mesh) >= max(1, slots)).astype(np.int32))
    color = unused_color()
    # Without a base slot, every untouched face would also refer to the new slot zero.
    if len(mesh.materials) == 0:
        mesh.materials.append(bpy.data.materials.new('Patch Base'))
    material = bpy.data.materials.new(material_name or 'Patch')
    material.diffuse_color = color
    material.use_nodes = True
    tree = material.node_tree
    node = tree.nodes.get('Principled BSDF') if tree is not None else None
    socket = node.inputs.get('Base Color') if node is not None else None
    if not isinstance(socket, NodeSocketColor):
        raise RuntimeError('The new material has no Principled BSDF Base Color input')
    socket.default_value = color
    index = len(mesh.materials)
    mesh.materials.append(material)
    polygons = mesh.polygons
    old_last = effective_material_slot(slots, slots)
    for face_index in outliers:
        if face_index not in indices:
            polygons[face_index].material_index = old_last
    for face_index in indices:
        polygons[face_index].material_index = index
    if face_set is not None:
        attribute = face_set.attribute
        if attribute is None:
            attribute = mesh.attributes.new('.sculpt_face_set', 'INT', 'FACE')
        values = face_set.values
        values[np.fromiter(indices, dtype=np.int32, count=len(indices))] = face_set.identifier
        attribute.data.foreach_set('value', blender_ints(values))
    mesh.update()
    return len(indices)


def face_slots(mesh: Mesh) -> set[int]:
    """Material slot indices used by at least one face, hidden faces included.

    Blender draws an out-of-range index with the nearest slot, so such a face uses the
    first or last slot. Slot removal keeps that relationship: it decrements every
    positive index at or above the removed slot.
    """
    count = len(mesh.materials)
    if count == 0:
        return set()
    return set(integer_list(np.unique(np.clip(material_indices(mesh), 0, count-1))))


def read_by_others() -> set[Object]:
    """Objects whose geometry another datablock may evaluate with its own material slots.

    A Boolean or Geometry Nodes modifier, or a node tree, can read an object directly or
    through one of its collections and map its face indices onto other slots. Parenting,
    constraints and plain collection instancing keep the object's own slots, so collections,
    scenes and holding objects without modifiers do not count. A holding object with
    modifiers counts even when it only parents or constrains: keeping slots is the safe error.
    """
    objects, collections = list(bpy.data.objects), list(bpy.data.collections)
    holders = bpy.data.user_map(subset=[*objects, *collections])
    def external(target: ID) -> bool:
        return any(not isinstance(holder, (Collection, Scene))
                   and not (isinstance(holder, Object) and len(holder.modifiers) == 0)
                   for holder in holders.get(target, ()))
    shared = {collection for collection in collections if external(collection)}
    shared.update(child for collection in tuple(shared)
                  for child in collection.children_recursive)
    return {obj for obj in objects
            if external(obj) or any(collection in shared for collection in obj.users_collection)}


def clean_unused_materials() -> int:
    """Delete unused materials and compact unused mesh material slots across the file.

    A material is unused when no face's effective slot holds it and nothing other than
    mesh slot storage references it: other object types, node trees, scenes, a fake user
    a library or a library override keep it. A slot is removed only when no face uses it;
    removing a used empty slot would move its faces onto a neighbouring slot's material.
    Meshes whose slot indices this cannot see or must not renumber (Edit Mode, linked or
    overridden data, objects with modifiers that may assign further indices, objects that
    another object's modifier or a node tree evaluates) keep every slot and slot material.
    """
    users: dict[Mesh, list[Object]] = {}
    for obj in bpy.data.objects:
        if isinstance(obj.data, Mesh):
            users.setdefault(obj.data, []).append(obj)
    evaluated = read_by_others()
    used: set[Material] = set()
    compact: list[tuple[Mesh, set[int]]] = []
    for mesh in bpy.data.meshes:
        objects = users.get(mesh, [])
        opaque = (mesh.is_editmode or mesh.library is not None
                  or mesh.override_library is not None
                  or any(len(obj.modifiers) > 0 or obj.library is not None
                         or obj.override_library is not None or obj in evaluated
                         for obj in objects))
        count = len(mesh.materials)
        indices = set(range(count)) if opaque else face_slots(mesh)
        # Objects show their effective slot material; an object-less mesh shows its own.
        if opaque or not objects:
            used.update(material for index in indices
                        for material in (mesh.materials[index],) if material is not None)
        used.update(material for obj in objects for index in indices
                    if index < len(obj.material_slots)
                    for material in (obj.material_slots[index].material,) if material is not None)
        if not opaque and len(indices) < count:
            compact.append((mesh, indices))
    candidates = set(bpy.data.materials) - used
    slot_uses: Counter[SlotUse] = Counter(
        SlotUse(mesh, material) for mesh in bpy.data.meshes
        for material in mesh.materials if material in candidates)
    slot_uses.update(SlotUse(obj, slot.material) for objects in users.values() for obj in objects
                     for slot in obj.material_slots
                     if slot.link == 'OBJECT' and slot.material in candidates)
    references = bpy.data.user_map(subset=list(candidates))
    for material, holders in references.items():
        if not isinstance(material, Material):
            continue
        if (material.use_fake_user or material.library is not None
                or material.override_library is not None
                or any(has_other_material_use(holder, material, slot_uses[SlotUse(holder, material)])
                       for holder in holders)):
            used.add(material)
    unused = [material for material in bpy.data.materials if material not in used]
    for material in unused:
        bpy.data.materials.remove(material, do_unlink=True)
    for mesh, keep in compact:
        objects = users.get(mesh, [])
        retained = sorted(keep)
        overrides = [(obj, [(obj.material_slots[index].link == 'OBJECT',
                            obj.material_slots[index].material) for index in retained])
                     for obj in objects]
        # Mesh slot removal remaps faces, but does not shift object-linked overrides.
        # Capture those explicitly before shrinking the shared mesh's slot array.
        for index in range(len(mesh.materials)-1, -1, -1):
            if index not in keep:
                _ = mesh.materials.pop(index=index)
        for obj, slots in overrides:
            for slot, (object_linked, material) in zip(obj.material_slots, slots, strict=True):
                slot.link = 'OBJECT' if object_linked else 'DATA'
                if object_linked:
                    slot.material = material
    return len(unused)


@dataclass(frozen=True, slots=True)
class Choices:
    """What Patch to New Material was asked to do with the patch."""
    material_name: str
    create_face_set: bool
    clean_up_unused: bool
    preserve_specialized: bool
    base_slot: int


@final
class PatchToMaterial(ModelessOperator):
    bl_idname: ClassVar[str] = 'mesh.topopatch_to_material'
    bl_label: ClassVar[str] = 'Patch to New Material'
    bl_description: ClassVar[str | None] = (
        'Give the patch and its visible symmetric twins one distinct material')
    bl_options: ClassVar[set[RegistrationOption]] = {'REGISTER', 'UNDO'}
    if TYPE_CHECKING:
        create_face_set: bool = False
        clean_up_unused: bool = False
        preserve_specialized: bool = False
        base_slot: int = 0
        material_name: str = 'Patch'
        name_warning: str = ''
        assignment_note: str = ''
        unmatched_mirrors: bool = False
        applied: str = ''
        retained_note: str = ''
    else:
        applied: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'},
            description='The last choices this call applied, which a refused adjustment returns to')
        retained_note: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        material_name: StringProperty(name='Material Name',default='Patch',options={'SKIP_SAVE'})
        name_warning: StringProperty(default='',options={'HIDDEN','SKIP_SAVE'})
        assignment_note: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        unmatched_mirrors: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
        create_face_set: BoolProperty(name='Create Face Set', default=False,
            description='Also give these faces one new sculpt face set, preserving other face sets')
        clean_up_unused: BoolProperty(name='Clean Up Unused', default=False,
            description='Delete unused materials and mesh material slots no face uses, throughout this file')
        preserve_specialized: BoolProperty(
            options={'SKIP_SAVE'}, name='Preserve Other Materials', default=False,
            description='Assign the new material to patch faces using the material at its border')
        base_slot: IntProperty(options={'HIDDEN', 'SKIP_SAVE'}, default=0, min=0,
            description='Legacy one-based slot override for scripted calls. Zero uses the patch border')

    @classmethod
    def poll(cls, context: Context) -> bool:
        return editable_schema_poll(cls, context)


    def draw(self, context: Context) -> None:
        layout = self.layout
        if layout is None:
            return
        layout.prop(self, 'material_name')
        _ = operation_ui.result(layout, context, self.result_status())
        layout = layout.column(align=True)
        layout.prop(self, 'create_face_set')
        layout.prop(self, 'clean_up_unused')
        layout.prop(self, 'preserve_specialized')

    @override
    def result_status(self) -> operation_ui.Status:
        if self.failure_reason or not self.assignment_note:
            return super().result_status()
        if self.retained_note:
            return operation_ui.Status('Previous result retained', self.retained_note, 'WARNING',
                                       self.bl_label)
        warning = self.unmatched_mirrors or bool(self.name_warning)
        return operation_ui.Status('Applied', self.assignment_note,
                                   'WARNING' if warning else 'SUCCESS', self.bl_label)

    @override
    def modeless_execute(self, context: Context) -> OperatorResult:
        configure(context)
        self.retained_note = ''
        requested = Choices(self.material_name,self.create_face_set,self.clean_up_unused,
                            self.preserve_specialized,self.base_slot)
        try:
            self.publish(context, requested)
        except ModelessRetry as error:
            # Adjusting starts from the input, so the last result has to be made again.
            stored = read_json(self.applied) if self.applied else None
            if self.publication_started or not decoded_object(stored) or stored == asdict(requested):
                raise
            name,slot = stored['material_name'],stored['base_slot']
            assert isinstance(name,str) and isinstance(slot,int)
            self.publish(context, Choices(name,stored['create_face_set'] is True,
                stored['clean_up_unused'] is True,stored['preserve_specialized'] is True,slot))
            self.retained_note = f'{error} Kept the previous result. {self.assignment_note}'
            self.report({'INFO'}, self.retained_note)
        else:
            self.applied = json.dumps(asdict(requested))
            self.report({'INFO'}, self.assignment_note)
        return {'FINISHED'}

    def publish(self, context: Context, choices: Choices) -> None:
        self.name_warning = ''
        try:
            obj = context.object
            assert obj is not None
            data = MeshData(capture_core(obj, context))
            axes = tuple(axis for axis, enabled in enumerate((obj.use_mesh_mirror_x,
                obj.use_mesh_mirror_y, obj.use_mesh_mirror_z)) if enabled)
            maps = (topology_rows(context, data, axes, None)
                    if edit_mesh(context).use_mirror_topology else
                    geometric_maps(data, axes, MIRROR_DISTANCE, None))
            unmatched: list[int] = []
            # Correspondence capture can replace live wrappers; bind only for attributes.
            bm = bmesh.from_edit_mesh(edit_mesh(context))
            bm.faces.index_update()
            bm.faces.ensure_lookup_table()
            border = choices.preserve_specialized and choices.base_slot==0
            slot_count = len(edit_mesh(context).materials)
            # The border slot is decided with the faces, so the whole mesh's slots go along.
            slots = (FaceSlots(np.fromiter((face.material_index for face in bm.faces), dtype=np.int32,
                                           count=len(bm.faces)), slot_count)
                     if border and using_native() else None)
            found = native_material_patch(data, maps, slots)
            if found is None:
                indices = patch_faces(data, maps, unmatched=unmatched)
            else:
                indices = set(found.faces)
                unmatched.extend(found.unmatched)
            materials = {index: bm.faces[index].material_index for index in indices}
        except RefusedInput as error:
            raise ModelessRetry(str(error)) from error
        base_slot = choices.base_slot
        if border and found is not None:
            if found.slot_refusal is not None:
                raise ModelessRetry(found.slot_refusal)
            assert found.slot is not None
            base_slot = found.slot
        elif border:
            try:
                base_slot = border_material_slot(data, indices, materials, slot_count)
            except RefusedInput as error:
                raise ModelessRetry(str(error)) from error
        reason = refusal(edit_mesh(context), materials,
                         choices.create_face_set, preserve_specialized=choices.preserve_specialized,
                         base_slot=base_slot)
        if reason is not None:
            raise ModelessRetry(reason)
        def publish() -> None:
            mesh = edit_mesh(context)
            requested = choices.material_name or 'Patch'
            assigned = assign(mesh, indices, choices.create_face_set,
                              preserve_specialized=choices.preserve_specialized,
                              base_slot=base_slot,material_name=requested)
            created = mesh.materials[-1]
            assert created is not None
            if created.name!=requested:
                self.name_warning = f'Created “{created.name}” instead of “{requested}”.'
                if bpy.data.materials.get(requested) is not None:
                    self.name_warning = f'“{requested}” is in use. Created “{created.name}”.'
            unit = 'face' if assigned == 1 else 'faces'
            notes = [f'Assigned “{created.name}” to {assigned} {unit}.']
            self.unmatched_mirrors = bool(unmatched)
            if unmatched:
                unit = 'face has' if len(unmatched) == 1 else 'faces have'
                notes.append(f'{len(unmatched)} selected {unit} a missing or ambiguous mirror match.')
            if self.name_warning:
                notes.append(self.name_warning)
            if choices.create_face_set:
                notes.append('Created a face set.')
            if choices.clean_up_unused:
                removed = clean_unused_materials()
                unit = 'material' if removed == 1 else 'materials'
                notes.append(f'Removed {removed} unused {unit}.')
            self.assignment_note = ' '.join(notes)
        publish_from_edit_mode(context, self, publish)
