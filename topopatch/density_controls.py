# SPDX-License-Identifier: CC0-1.0
"""Shared Density settings, stepping and result recovery for the fill operators."""
from typing import TYPE_CHECKING, override
from bpy.props import BoolProperty, FloatProperty, IntProperty
from bpy.types import Context, UILayout
from .budget import BudgetOperation
from .diagnostics import DensityFit
from .surface import ProjectionStatus


class DensityOperation(BudgetOperation):
    """The same target and fitted station for every operator exposing Adaptive Density."""

    def scan_idle(self) -> bool:
        return False

    def scan_looser(self, pressed: bool) -> None:
        if pressed:
            self.density_scan = -1

    def scan_denser(self, pressed: bool) -> None:
        if pressed:
            self.density_scan = 1

    if TYPE_CHECKING:
        density: float = 1.
        density_station: float = 0.
        density_scan: int = 0
        looser: bool = False
        denser: bool = False
    else:
        looser: BoolProperty(name='Looser', get=scan_idle, set=scan_looser,
            description='Browse the next lower fitted density, including previously visited fills', options={'SKIP_SAVE'})
        denser: BoolProperty(name='Denser', get=scan_idle, set=scan_denser,
            description='Browse the next higher fitted density, including previously visited fills', options={'SKIP_SAVE'})
        density_station: FloatProperty(default=0., options={'HIDDEN', 'SKIP_SAVE'})
        density_scan: IntProperty(name='Scan', default=0, min=-1, max=1, options={'SKIP_SAVE'},
            description='Step to a lower or higher attainable density')

    def density_interior(self) -> str:
        raise NotImplementedError

    @override
    def prepare_attempt(self, context: Context) -> None:
        super().prepare_attempt(context)
        if self.density_interior() == 'INSET_DENSITY':
            if not self.properties.is_property_set('density') or self.density <= 0:
                self.density = 1.

    def configure_density(self, status: ProjectionStatus) -> None:
        interior = self.density_interior()
        if interior not in ('DENSITY', 'INSET_DENSITY'):
            return
        status.density_factor = self.density
        status.inset_density = interior == 'INSET_DENSITY'
        if status.inset_density:
            status.density_scan = self.density_scan
            if status.density_scan and self.density_station > 0:
                status.density_factor = self.density_station

    def clear_density_scan(self) -> None:
        self.density_scan = 0

    def finish_density(self, status: ProjectionStatus) -> None:
        fitted = status.fitted_density()
        if fitted is not None:
            self.density_station = fitted
            if status.density_scan:
                self.density = fitted
            self.density_scan = 0

    @override
    def density_fit(self) -> DensityFit | None:
        if self.density_interior() == 'INSET_DENSITY':
            return DensityFit(self.density_station)
        return None

    @override
    def restore_density_fit(self, fit: DensityFit) -> None:
        if self.density_interior() == 'INSET_DENSITY':
            self.density_station = fit.station
            self.density_scan = 0

    @override
    def restore_density_step(self,fit: DensityFit) -> None:
        self.density = fit.station
        self.restore_density_fit(fit)

    def draw_density(self, layout: UILayout) -> None:
        interior = self.density_interior()
        if interior in ('DENSITY', 'INSET_DENSITY'):
            layout.prop(self, 'density', text='Target density' if interior == 'INSET_DENSITY' else 'Density')
        if interior == 'INSET_DENSITY':
            row = layout.row(align=True)
            row.prop(self, 'looser', toggle=True)
            row.prop(self, 'denser', toggle=True)
