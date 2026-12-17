# SPDX-License-Identifier: CC0-1.0
"""Circularize the selected boundary about its surface centroid, conserving mesh area."""
from typing import ClassVar, final, override
from bpy.types import Context
from .mesh_utils import RegistrationOption
from .exact_patch import ExactPatch, selected_patch
from .circle_operator import CircleOperation
from .batch_data import MeshData, Integers


@final
class ExactCircle(CircleOperation):
    bl_idname: ClassVar[str] = 'mesh.topopatch_exact_circle'
    bl_label: ClassVar[str] = 'TopoCircle'
    bl_description: ClassVar[str | None] = (
        'Shape a patch boundary into a circle. Keep the existing connections or rebuild the interior')
    bl_options: ClassVar[set[RegistrationOption]] = {'REGISTER', 'UNDO'}

    def draw(self, context: Context) -> None:
        if self.layout is not None:
            self.draw_options(self.layout, context)

    @override
    def circle_input(self, data: MeshData, reflections: tuple[tuple[int, Integers], ...],
                     deadline: float | None) -> ExactPatch:
        return selected_patch(data, reflections, deadline=deadline,
                              replacement=self.interior not in ('CIRCULARIZE', 'SMOOTH'))
