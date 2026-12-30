# SPDX-License-Identifier: CC0-1.0
"""Blender RNA call signatures for Topopatch operators."""
from typing import Literal, Protocol, overload
from bpy.ops import ExecutionContext, OperatorFunction, OperatorResult

class _TopopatchExplain(OperatorFunction, Protocol):
    @overload
    def __call__(self, context: ExecutionContext = ..., undo: int = ..., /, *,
                 message: str = ..., defer: bool = ...) -> OperatorResult: ...
    @overload
    def __call__(self, undo: int, /, *, message: str = ..., defer: bool = ...) -> OperatorResult: ...

class _TopopatchPatch(OperatorFunction, Protocol):
    def __call__(self, context: ExecutionContext = ..., undo: int = ..., /, *,
                 loops: int = ..., density_scan: int = ..., density_station: float = ...,
                 interior: Literal['ADAPTIVE', 'DENSITY', 'INSET_DENSITY', 'CONCENTRIC', 'CONCENTRIC_GRID'] = ...,
                 goal_shape: Literal['FLAT', 'DOME', 'ORIGINAL'] = ...,
                 density: float = ..., relax_interior: bool = ..., allowances: str = ..., time_limit: float = ..., coarse_spacing: int = ..., allow_tris: bool = ...,
                 allow_partial_projection: bool = ..., allow_cleanse_border: bool = ...,
                 allow_whatever_works: bool = ..., use_largest_patch: bool = ...,
                 allow_boundary_adaptation: bool = ..., surrounding_layers: int = ...,
                 allow_repair_intersections: bool = ..., surface_tolerance: float = ..., surface_fit_weight: float = ...,
                 allow_ignore_symmetry: bool = ..., allow_cross_mirror: bool = ...,
                 coarse_auto: bool = ..., allow_material_changes: bool = ...,
                 search_effort: Literal['FIRST', 'EXHAUST', 'SINCERE'] = ...,
                 search_longer: bool = ..., relax_boundary: bool = ...) -> OperatorResult: ...

class _TopopatchRelax(OperatorFunction, Protocol):
    def __call__(self, context: ExecutionContext = ..., undo: int = ..., /, *,
                 goal_shape: Literal['FLAT', 'DOME', 'ORIGINAL'] = ...,
                 relax_interior: bool = ..., allowances: str = ..., time_limit: float = ..., surrounding_layers: int = ...,
                 allow_repair_intersections: bool = ..., surface_tolerance: float = ...,
                 relax_boundary: bool = ...) -> OperatorResult: ...

class _TopopatchOutward(OperatorFunction, Protocol):
    def __call__(self, context: ExecutionContext = ..., undo: int = ..., /, *,
                 layers: int = ..., relax_boundary: bool = ...,
                 allowances: str = ..., time_limit: float = ...) -> OperatorResult: ...

class _TopopatchPath(OperatorFunction, Protocol):
    def __call__(self, context: ExecutionContext = ..., undo: int = ..., /, *,
                 controls: int = ..., even_spacing: bool = ..., surrounding_layers: int = ...,
                 allowances: str = ..., time_limit: float = ...) -> OperatorResult: ...

class _TopopatchToMaterial(OperatorFunction, Protocol):
    def __call__(self, context: ExecutionContext = ..., undo: int = ..., /, *,
                 create_face_set: bool = ..., clean_up_unused: bool = ..., preserve_specialized: bool = ...,
                 base_slot: int = ..., material_name: str = ...) -> OperatorResult: ...

class _TopopatchReference(OperatorFunction, Protocol):
    def __call__(self, context: ExecutionContext = ..., undo: int = ..., /, *,
                 reference: str = ...) -> OperatorResult: ...

class _TopopatchClear(OperatorFunction, Protocol):
    def __call__(self, context: ExecutionContext = ..., undo: int = ..., /, *,
                 everything: bool = ...) -> OperatorResult: ...

class _TopopatchPolygon(OperatorFunction, Protocol):
    def __call__(self, context: ExecutionContext = ..., undo: int = ..., /, *,
                 angle_regularity: float = ..., equal_sides: float = ...,
                 surface_tolerance: float = ..., surface_fit_weight: float = ...,
                 interior: Literal['ADAPTIVE', 'DENSITY', 'INSET_DENSITY', 'RELAX', 'CONCENTRIC',
                                   'CONCENTRIC_GRID'] = ..., coarse_spacing: int = ...,
                 goal_shape: Literal['FLAT', 'ORIGINAL'] = ...,
                 surrounding_layers: int = ..., density_scan: int = ..., density_station: float = ...,
                 search_effort: Literal['FIRST', 'EXHAUST', 'SINCERE'] = ...,
                 density: float = ..., relax_interior: bool = ..., allowances: str = ..., time_limit: float = ..., allow_tris: bool = ...) -> OperatorResult: ...

class _TopopatchExact(OperatorFunction, Protocol):
    def __call__(self, context: ExecutionContext = ..., undo: int = ..., /, *,
                 density: float = ..., relax_interior: bool = ..., allowances: str = ..., time_limit: float = ...,
                 surrounding_layers: int = ..., goal_shape: Literal['FLAT', 'ORIGINAL', 'DOME'] = ...,
                 allow_ignore_symmetry: bool = ..., allow_partial_projection: bool = ...,
                 allow_cross_mirror: bool = ..., coarse_spacing: int = ..., allow_tris: bool = ...,
                 interior: Literal['CIRCULARIZE', 'SMOOTH', 'ADAPTIVE', 'DENSITY', 'INSET_DENSITY', 'CONCENTRIC',
                                   'CONCENTRIC_GRID'] = ...) -> OperatorResult: ...

class _TopopatchMirrorSelection(OperatorFunction, Protocol):
    def __call__(self, context: ExecutionContext = ..., undo: int = ..., /, *,
                 reverse: bool = ...) -> OperatorResult: ...

class _NoProperties(OperatorFunction, Protocol):
    @overload
    def __call__(self, context: ExecutionContext = ..., undo: int = ..., /) -> OperatorResult: ...
    @overload
    def __call__(self, undo: int, /) -> OperatorResult: ...

class TopopatchMeshOperators(Protocol):
    topopatch: _TopopatchPatch
    topopatch_relax_patch: _TopopatchRelax
    topopatch_relax_outward: _TopopatchOutward
    topopatch_explain: _TopopatchExplain
    topopatch_checkpoint: _NoProperties
    topopatch_reset_weights: _NoProperties
    topopatch_clear_checkpoints: _TopopatchClear
    topopatch_select_problem: _TopopatchReference
    topopatch_to_material: _TopopatchToMaterial
    topopatch_select_largest_patch: _NoProperties
    topopatch_exact_circle: _TopopatchExact
    topopatch_polygon: _TopopatchPolygon
    topopatch_smooth_path: _TopopatchPath
    topopatch_mirror_selection: _TopopatchMirrorSelection

mesh_ops: TopopatchMeshOperators
