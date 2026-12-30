# SPDX-License-Identifier: CC0-1.0
"""Measure a finished layout and score it (native `RowSource::rated`)."""
from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt
from . import candidate_audit, fill_score, seam_crossings
from .adaptive_topology import FlowScore, Outside, Patch, evaluate
from .batch_data import Surface
from .surface import surface_gap, surface_tolerance
from .surface_folds import ON_SOURCE, reversals


@dataclass(frozen=True, slots=True)
class SurfaceCheck:
    """A layout's greatest distance from its source in scene units, and whether it folds where
    the source is smooth (native `SurfaceCheck`)."""
    gap: float
    folded: bool


@dataclass(frozen=True, slots=True)
class RankedPatch:
    """A layout and its rank."""
    rank: fill_score.Rank
    patch: Patch


@dataclass(frozen=True, slots=True)
class Rated:
    """A finished layout's rank and what it was measured from (native `Rated`)."""
    rank: fill_score.Rank
    flow: FlowScore
    gap: float
    """The gap in scene units."""
    width: float
    """The mean face width the gap is judged by."""
    free_triangles: int

    def score(self) -> candidate_audit.Score:
        score = self.rank.score()
        return candidate_audit.Score(score.parameters,(*score.terms,*self.flow.terms(self.free_triangles),
            *candidate_audit.terms(raw_gap=self.gap,width=self.width)),score.key)

    def assessed(self, layout: Patch, stage: str, parents: tuple[candidate_audit.Candidate | None,...]=(),
                 labels: Sequence[int]=(), terms: candidate_audit.Terms=(),
                 key: candidate_audit.Key | None=None) -> Patch:
        """The layout with this rating recorded. `key` replaces the rank's own order."""
        score = self.score()
        return layout.assessed(candidate_audit.assess(stage,layout.boundary,layout.points,layout.faces,
            score.parameters,(*score.terms,*terms),score.key if key is None else key,
            (layout.evidence,*parents),labels))


def folded(layout: Patch, source: Surface, deadline: float | None) -> bool:
    """Whether a finished fill folds anywhere its source is smooth."""
    return bool(reversals(layout,source,deadline,limit=0.,boundary=len(layout.points),on_source=ON_SOURCE))


def surface_check(layout: Patch, source: Surface, deadline: float | None) -> SurfaceCheck:
    return SurfaceCheck(surface_gap(layout,source,deadline),
                        folded(layout,source,deadline))


def rated(source: Surface | None, layout: Patch, outside: Outside, request: fill_score.Request,
          deadline: float | None, *, labels: Sequence[int]=(), flow: FlowScore | None=None,
          surface: SurfaceCheck | None=None) -> Rated:
    """Score a finished layout against its source, or without a surface fit where it has none.
    `flow` and `surface` are measured unless they already were."""
    if flow is None:
        flow = evaluate(layout,outside)
    assert flow.cells is not None
    free = fill_score.free_triangles(layout.boundary)
    fit,gap,distance,width = fill_score.Fit(),None,0.,0.
    if source is not None:
        if surface is None:
            surface = surface_check(layout,source,deadline)
        distance,width = surface.gap,sqrt(source.area/len(layout.faces))
        fit = fill_score.Fit(max(0.,distance/(surface_tolerance.get()*width)-1.),surface.folded)
        gap = distance/source.unit
    rank = fill_score.Rank.measured(request,fill_score.Measures(fit=fit,faces=len(layout.faces),
        quality=flow.cost(free),spread=flow.cells.spread,shallow=request.shallow(layout.points,layout.faces),
        seam=seam_crossings.cost(layout.points,layout.faces,labels,layout.boundary,deadline) if labels else 0.,
        allowances=0,gap=gap),surface_tolerance.get())
    return Rated(rank,flow,distance,width,free)
