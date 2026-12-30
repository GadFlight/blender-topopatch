# SPDX-License-Identifier: CC0-1.0
"""Calculation budgets owned by the adjustable operation."""
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from time import monotonic
from bpy.ops import OperatorResult
from . import fill_refinement
from typing import TYPE_CHECKING, Protocol, override
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty
from bpy.types import Context, OperatorProperties
from .diagnostics import DiagnosticOperator, named_materials
from .fill_settings import PREFERRED, read_search_time
from .geometry import CalculationLimit, CircleRetry, Reason
from .development import rejection
from .preferences import addon_preferences, trial_seconds

MAX_SEARCH_SECONDS = 1e9  # Finite RNA bound below the native budget's maximum.
TRIS, EXPANSION, LONGER, PARTIAL, CLEANSE, SYMMETRY, CROSS_MIRROR = 1, 2, 4, 8, 16, 32, 64
# Cumulative: each identifier's mask includes every allowance listed above it.
ALLOWANCE_ITEMS = [
    ('OPTIONS_0', 'None', 'Permit no allowances'),
    ('OPTIONS_2', 'Limited Border Expansion',
     'Allow supported odd-rim boundary repair'),
    ('OPTIONS_3', 'Tris',
     'Allow triangle faces and any earlier applicable allowances'),
    ('OPTIONS_67', 'Faces Across Mirror Plane',
     'Allow symmetric faces to straddle the mirror plane instead of keeping a center seam'),
    ('OPTIONS_83', 'Cleanse Border',
     'Allow local expansion or contraction by one face step, plus earlier applicable allowances'),
    ('OPTIONS_91', 'Cleanse Border (legacy)', 'Older saved Cleanse Border preset'),
    ('OPTIONS_123', 'Ignore Symmetry',
     'Plan without mesh symmetry, plus earlier applicable allowances'),
    ('OPTIONS_127', 'More Time',
     'Allow four times the normal search budget and all applicable allowances, including Ignore Symmetry')]


MATERIAL = 128
REPAIR_INTERSECTIONS = 256
WHATEVER_WORKS = 512
ALLOWANCE_CONTROLS = (
    (REPAIR_INTERSECTIONS, 'allow_repair_intersections', 'Repair Intersections'),
    (CLEANSE, 'allow_cleanse_border', 'Cleanse Border'),
    (MATERIAL, 'allow_material_changes', 'Allow Material Boundary Changes'),
    (WHATEVER_WORKS, 'allow_whatever_works', 'Whatever Works'),
    (TRIS, 'allow_tris', 'Allow Tris'),
    (CROSS_MIRROR, 'allow_cross_mirror', 'Faces Across Mirror Plane'),
    (SYMMETRY, 'allow_ignore_symmetry', 'Ignore Symmetry'),
)


class BudgetLayout(Protocol):
    enabled: bool
    def column(self, *, align: bool) -> 'BudgetLayout': ...
    def prop(self, data: bpy.types.bpy_struct, name: str, /, *, text: str = '', toggle: bool = False) -> None: ...


def _interior(properties: OperatorProperties) -> object:
    return properties.path_resolve('interior') if properties.bl_rna.properties.get('interior') is not None else None


def supported_allowances(properties: OperatorProperties) -> int:
    # Blender passes the operator's RNA properties to enum callbacks.
    operation = properties.bl_rna.identifier
    interior: object = _interior(properties)
    mask = SYMMETRY
    if (operation in ('MESH_OT_topopatch','MESH_OT_topopatch_relax_patch')
            and properties.path_resolve('goal_shape')=='ORIGINAL'):
        mask |= REPAIR_INTERSECTIONS
    if operation in ('MESH_OT_topopatch', 'MESH_OT_topopatch_polygon'):
        mask |= CROSS_MIRROR
        if operation == 'MESH_OT_topopatch':
            mask |= MATERIAL
            if interior != 'DENSITY':
                mask |= CLEANSE
            mask |= WHATEVER_WORKS
    elif operation == 'MESH_OT_topopatch_exact_circle':
        if interior not in ('CIRCULARIZE', 'SMOOTH'):
            mask |= CROSS_MIRROR
    if mask & CROSS_MIRROR and interior in (
            'ADAPTIVE', 'CONCENTRIC', 'CONCENTRIC_GRID', 'INSET_DENSITY', 'DENSITY'):
        mask |= TRIS
    return mask


if TYPE_CHECKING:
    class AllowanceProperties(OperatorProperties):
        allowances: str = 'INDIVIDUAL'
        allow_repair_intersections: bool = False
        search_longer: bool = False
        allow_cleanse_border: bool = False
        allow_material_changes: bool = False
        allow_whatever_works: bool = False
        allow_boundary_adaptation: bool = False
        allow_tris: bool = False
        allow_cross_mirror: bool = False
        allow_ignore_symmetry: bool = False


# Blender calls these with the operator's generated RNA properties. The operator and
# interior mask identifies the applicable fields, including those declared only by
# individual operators.
def all_enabled(values: 'AllowanceProperties') -> bool:
    supported = supported_allowances(values)
    return (values.search_longer and (not supported & REPAIR_INTERSECTIONS or values.allow_repair_intersections)
            and (not supported & CLEANSE or values.allow_cleanse_border)
            and (not supported & MATERIAL or values.allow_material_changes)
            and (not supported & WHATEVER_WORKS or values.allow_whatever_works)
            and (not supported & TRIS or values.allow_tris)
            and (not supported & CROSS_MIRROR or values.allow_cross_mirror)
            and (not supported & SYMMETRY or values.allow_ignore_symmetry))


def set_all(values: 'AllowanceProperties', enabled: bool) -> None:
    supported = supported_allowances(values)
    values.allowances = 'INDIVIDUAL'
    if supported & REPAIR_INTERSECTIONS:
        values.allow_repair_intersections = enabled
    if supported & CLEANSE:
        values.allow_cleanse_border = enabled
    if values.bl_rna.properties.get('allow_boundary_adaptation') is not None:
        values.allow_boundary_adaptation = False
    if supported & MATERIAL:
        values.allow_material_changes = enabled
    if supported & WHATEVER_WORKS:
        values.allow_whatever_works = enabled
    if supported & TRIS:
        values.allow_tris = enabled
    if supported & CROSS_MIRROR:
        values.allow_cross_mirror = enabled
    if supported & SYMMETRY:
        values.allow_ignore_symmetry = enabled
    values.search_longer = enabled


def fill_search[T: BudgetOperation](execute: Callable[[T, Context], OperatorResult]
                                    ) -> Callable[[T, Context], OperatorResult]:
    @wraps(execute)
    def run(operator: T, context: Context) -> OperatorResult:
        policy = operator.effort_policy()
        with fill_refinement.scope(policy.responsive, first_valid=policy.first_valid):
            return execute(operator, context)
    return run


@dataclass(frozen=True, slots=True)
class EffortPolicy:
    """How a fill search spends its budget: whether it stops refining once a result is
    good enough (`responsive`), and whether it takes the first valid fill."""
    responsive: bool
    first_valid: bool


class BudgetOperation(DiagnosticOperator):
    """Persistent search budget for privately planned adjustable operations."""

    def effort_policy(self) -> EffortPolicy:
        return EffortPolicy(True, self.longer_search())
    if TYPE_CHECKING:
        all_allowances: bool = False
        failure_reason: str
        failure_diagnostic: str
        selection_refusal: bool
        problem_selected: bool
        # A negative limit means the preference default has not been resolved yet.
        time_limit: float = -1.0
        timed_out: bool = False
        search_limited: bool = False
        search_longer: bool = False
        allowances: str = 'INDIVIDUAL'
        allow_material_changes: bool = False
        allow_cleanse_border: bool = False
        allow_whatever_works: bool = False
        allow_partial_projection: bool = False
        allow_ignore_symmetry: bool = False
        allow_cross_mirror: bool = False
    else:
        time_limit: FloatProperty(name='Max Search Time (seconds)', default=-1.0, min=-1.0,
                                  max=MAX_SEARCH_SECONDS,
                                  soft_min=0.0, options={'HIDDEN', 'SKIP_SAVE'},
            description='Search deadline; requested finishing and final checks may take longer. '
                        + '0 allows unlimited time')
        timed_out: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
        search_limited: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
        search_longer: BoolProperty(name='Search Longer', default=False, options={'SKIP_SAVE'},
            description='Allow up to four times the search budget to find a valid result')
        all_allowances: BoolProperty(name="All Allowances", get=all_enabled, set=set_all, options={"SKIP_SAVE"})
        # Older captures supply one cumulative preset. Consume it once before planning.
        allowances: EnumProperty(name='Legacy allowance preset',
            items=[*ALLOWANCE_ITEMS, ('INDIVIDUAL', 'Individual', 'Use individual permissions')],
            default='INDIVIDUAL', options={'HIDDEN', 'SKIP_SAVE'})
        allow_material_changes: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'},
            description='Permit rebuilding across material boundaries and transferring material by proximity')
        allow_cleanse_border: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'},
            description='Allow a nearby border to compete with the selected border')
        allow_whatever_works: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'},
            description='Keep joins against hidden faces fixed. Restore missing mirror pairs where neighbors '
                        + 'identify a unique match. Alignment may move shared border vertices')
        allow_partial_projection: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
        allow_ignore_symmetry: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})
        allow_cross_mirror: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    @override
    def prepare_attempt(self, context: Context) -> None:
        self.allow_partial_projection = False  # Discard the retired flag in saved operator calls.
        if read_search_time(self.time_limit) is PREFERRED:
            self.time_limit = trial_seconds(context)
        if self.allowances != 'INDIVIDUAL':
            mask = int(self.allowances.rsplit('_', 1)[1])
            self.allow_material_changes = bool(mask & MATERIAL)
            self.allow_cleanse_border = bool(mask & CLEANSE)
            self.allow_ignore_symmetry = bool(mask & SYMMETRY)
            self.allow_cross_mirror = bool(mask & CROSS_MIRROR)
            self.apply_topology_allowances(mask)
            self.search_longer = bool(mask & LONGER) or self.search_longer
            self.allowances = 'INDIVIDUAL'

    def apply_topology_allowances(self, _mask: int) -> None:
        """Subclasses apply only the topology allowances their operators support."""

    def topology_allowances(self) -> int:
        """The Tris and Expansion bits of the allowances this operator supports and has set."""
        return 0

    def allowance_mask(self) -> int:
        if self.allowances != 'INDIVIDUAL':
            return int(self.allowances.rsplit('_', 1)[1]) & ~PARTIAL
        return (self.topology_allowances() | (MATERIAL if self.allow_material_changes else 0) | (LONGER if self.search_longer else 0)
                | (CLEANSE if self.allow_cleanse_border else 0)
                | (WHATEVER_WORKS if self.allow_whatever_works else 0)
                | (SYMMETRY if self.allow_ignore_symmetry else 0)
                | (CROSS_MIRROR if self.allow_cross_mirror else 0))

    @override
    def show_failure(self, context: Context, error: ValueError, message: str) -> None:
        # The repair reshapes invalid starting faces (Rust `disk_relax`, Python `physical_relax`).
        if isinstance(error, CircleRetry) and Reason.INVALID_START in error.reasons:
            message += ' Show Problem Vertices highlights its corners.'
            if (supported_allowances(self.properties) & REPAIR_INTERSECTIONS
                    and not self.properties.path_resolve('allow_repair_intersections')):
                message += ' Enable Repair Intersections to let Topopatch adjust the starting surface.'
            elif _interior(self.properties) == 'RELAX':
                # Polygon shaping can invert a face that was valid in the source.
                message += (' Interior Relax keeps the existing faces; a rebuilt Interior such as '
                            + 'Adaptive Fill replaces them.')
        super().show_failure(context, error, message)

    @override
    def disables_symmetry(self) -> bool:
        return self.allow_ignore_symmetry

    def longer_search(self) -> bool:
        return self.search_longer or bool(self.allowance_mask() & LONGER)

    @override
    def search_seconds(self) -> float:
        return min(MAX_SEARCH_SECONDS, self.time_limit*(4 if self.longer_search() else 1))

    def draw_budget(self, layout: BudgetLayout) -> None:
        preferences = addon_preferences(bpy.context)
        box = layout.column(align=True)
        if preferences is not None:
            box.prop(preferences, 'show_allowances', text='Show Allowances')
            if not preferences.show_allowances:
                return
        supported = supported_allowances(self.properties)
        box.prop(self, 'all_allowances')
        for flag, name, label in ALLOWANCE_CONTROLS:
            if supported & flag:
                box.prop(self, name, text=label)
        box.prop(self, 'search_longer')

    def begin_attempt(self, context: Context, start: float) -> float | None:
        """Clear the previous attempt's report and return the selected absolute deadline."""
        self.failure_reason = ''
        self.timed_out = False
        self.search_limited = False
        seconds = self.search_seconds() if read_search_time(self.time_limit) is not PREFERRED else trial_seconds(context)
        return start + seconds if seconds > 0 else None

    @override
    def cached_result(self, context: Context, *, search_limited: bool = False, note: str = '',
                      repair_note: str = '') -> None:
        super().cached_result(context, search_limited=search_limited, note=note,
                              repair_note=repair_note)
        self.timed_out = False
        self.search_limited = search_limited

    @override
    def mark_timed_out(self) -> None:
        self.timed_out = True

    @override
    def search_timed_out(self) -> bool:
        return self.timed_out

    @override
    def search_was_limited(self) -> bool:
        return self.search_limited

    @override
    def keeps_mirror_seam(self) -> bool:
        return not self.allow_cross_mirror and not self.ignoring_symmetry

    def stop_at_limit(self, start: float, error: CalculationLimit) -> None:
        """Report an expired budget as a retained, retryable state rather than a failure."""
        rejection(error)
        self.timed_out = True
        self.problem_selected = False
        elapsed = monotonic() - start
        duration = f'{elapsed:.1f} s' if elapsed >= .1 else 'under 0.1 s'
        self.failure_reason = f'Search timed out ({duration}): {error.stage}.'
        self.set_failure_evidence(bpy.context,error)
        self.selection_refusal = False
        if error.detail:
            self.failure_reason += ' '+named_materials(error.detail,bpy.context.object)
        if not self.longer_search():
            self.failure_reason += ' Enable Search Longer to extend the deadline.'
