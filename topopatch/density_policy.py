# SPDX-License-Identifier: CC0-1.0
"""Source-relative browsing intervals and comparisons at displayed station precision."""
from collections.abc import Callable, Iterator
from . import candidate_audit
from contextvars import ContextVar
from dataclasses import dataclass, field
from math import exp, floor, log, log10, sqrt
import numpy as np
from .analysis_engine import Engine, NativeDensityBrowser
from .batch_area import Region
from .geometry_core import CalculationLimit
from .geometry_core import check_deadline
from .batch_data import MeshData
from .mesh_utils import CandidateRefusal

# The next explicit or previously browsed mesh is a bound during this redo only.
known_station: ContextVar[float | None] = ContextVar("known_density_station",default=None)
CONCENTRATED_REFINEMENT = ('The fill would concentrate the extra faces in too little of the patch '
                            + 'to achieve the requested density across it.')


def count_target(station: float, scale: float, count: int, *, numeric: bool = False) -> float:
    target = station/scale
    if count:
        snapped = max(1,round(target*count))/count
        # Blender stores the displayed station in float32. Recover the exact realized
        # count when it maps to that same value, so a step cannot pick its own stop.
        if numeric or np.float32(snapped*scale)==np.float32(station):
            return snapped
    return target


def reference(data: MeshData, selected: set[int], deadline: float | None
              ) -> tuple[float,float] | None:
    """Source area and the reference face area from the first two visible exterior rings.

    Python Code Only's measurement; the Rust helper measures in the request's call
    (`RegionContext.surrounding_density`).
    """
    def face_areas(rows: set[int]) -> list[float]:
        check_deadline(deadline,'measuring surrounding Density')
        if not rows:
            return []
        # Match the Rust helper's ordered float32 Newell sum. Even a one-step
        # difference in the scale can make Denser revisit the current count.
        table = Region(data,tuple(rows),[]).area
        return [float(a) for a in table.face_areas(table.positions)]

    source_area = sum(face_areas(selected))
    data.index_neighbors()
    hidden = data.source.flags['.hide_poly']
    hidden_edges = data.source.flags['.hide_edge']
    seen, frontier = set(selected), selected
    total = weight = 0.
    for ring_weight in (2., 1.):
        frontier = {neighbor for f in frontier for neighbor in data.adjacent_faces(f,hidden_edges)
                    if neighbor not in seen and not hidden.item(neighbor)}
        seen.update(frontier)
        areas = [a for a in face_areas(frontier) if a>0.]
        if areas:
            total += ring_weight * sum(a*log(a) for a in areas)/sum(areas)
            weight += ring_weight
    return (source_area, exp(total/weight)) if source_area>0. and weight else None


def physical_fit(data: MeshData, faces: set[int], target_area: float, deadline: float | None = None
                 ) -> tuple[float,float] | None:
    """Measured density relative to the target and the area-weighted multiplicative error.

    Python Code Only's measurement; the Rust helper measures in the request's call
    (`density_inset::physical_fit`).
    """
    if not faces:
        return None
    check_deadline(deadline,'measuring fitted Density')
    polygons = Region(data,tuple(faces),[]).area
    sizes = polygons.face_areas(polygons.positions).astype(np.float64)
    sizes = sizes[sizes>0.]
    check_deadline(deadline,'measuring fitted Density')
    if not len(sizes):
        return None
    delta = np.log(target_area/sizes)
    return (exp(float(np.average(delta,weights=sizes))),
            exp(float(np.average(np.abs(delta),weights=sizes))))


class ReachedKnownStation(Exception):
    """Stop planning before publication so redo can restore the nearer retained mesh."""


def distance(station: float, factor: float, scan: int) -> float | None:
    if scan and scan*(float(np.float32(station))-float(np.float32(factor)))<=0:
        return None
    return abs(log(station/factor))


def reversed_spacing(factor: float,before: tuple[float,float],after: tuple[float,float]) -> bool:
    """Both measured face-area percentiles moved opposite the requested density."""
    if min(*before,*after)<=0:
        return False
    return (factor>1. and all(a>b*1.00001 for b,a in zip(before,after,strict=True))
            or factor<1. and all(a<b/1.00001 for b,a in zip(before,after,strict=True)))


def concentrated_refinement(match: tuple[float,float] | None,
                             counts: tuple[tuple[int,int],...],
                             sizes: tuple[tuple[tuple[float,float],tuple[float,float]],...]) -> bool:
    """Reject large refinements whose area statistics show much less change than the count."""
    before_count = sum(before for before,_ in counts)
    made_count = sum(after for _,after in counts)
    if match is None or not before_count or made_count < 1.5*before_count:
        return False
    # A small area with many tiny faces can meet the count while leaving the median
    # almost unchanged. Use log scale so a 4× count increase requires at least 2×
    # change at the area-weighted median. Also catch broad but badly undersized gains.
    return match[0]<.5 or (match[1]>2. and any(
        after[0]>0. and before[0]>0. and before[0]/after[0]<sqrt(made_count/before_count)
        for before,after in sizes))


def neighborhoods(station: float, scan: int) -> Iterator[tuple[float,float,float]]:
    """Stable target intervals in source-relative density, including fine choices near 1x."""
    if not 0<station<float('inf') or scan not in (-1,1):
        raise ValueError('Invalid density station or direction')
    decade = floor(log10(station))
    anchors = sorted({m*10.**e for e in range(decade-2,decade+3)
                      for m in (1.,1.25,1.6,2.,2.5,3.2,4.,5.,6.4,8.)} | {.9,.96,.98})
    i = next((j for j in range(1,len(anchors)-1) if station<sqrt(anchors[j]*anchors[j+1])),len(anchors)-2)
    while 0<i<len(anchors)-1:
        yield sqrt(anchors[i-1]*anchors[i]),anchors[i],sqrt(anchors[i]*anchors[i+1])
        i += scan


type Stop = tuple[float,float,int,int,int]
# A scored trial, whether its search finished, and the fixed-border bound it learned.
type Trial = tuple[Stop | None,bool,float]
# Whether the target at an index is still needed once the first target's trial is known.
type Needed = Callable[[int,Trial | CalculationLimit],bool]
# Runs one interval's targets, given in preference order, and returns their trials in that
# order. The first target always runs; a target `Needed` rejects has no result.
type Trials = Callable[[list[float],float,float,Needed],list[Trial | CalculationLimit | None]]
type Interval = tuple[float,float,float]


# Keep scored interval representatives only for the undo-verified browser request.
# No publication or disposable plan lives in this cache.
@dataclass
class Intervals:
    scores: dict[tuple[Interval,tuple[float,int] | None],
                 list[tuple[Stop,float]]] = field(default_factory=dict)
    inset: object | None = None
    browser: NativeDensityBrowser | None = None
    # The fixed-border bound the Python walk has learned, and the report of each walk that
    # found nothing. A repeated press then costs no trial and says the same thing.
    minimum: float = 0.
    reports: dict[tuple[float,int],tuple[str,str,tuple[CandidateRefusal,...]]] = field(default_factory=dict)

visited_intervals: ContextVar[Intervals | None] = ContextVar('density_intervals',default=None)


def choose(rows: list[Stop],origin: float,scan: int,next_count: bool = False) -> int | None:
    """Retain a comparably shaped alternative if substantially more rows exit cleanly
    or it removes a quarter of the poles while preserving the winner's clean exits.

    Only directional rows compete (`density_inset.rs` `ranked_stop`).
    """
    choices = [i for i in range(len(rows)) if distance(rows[i][0],origin,scan) is not None]
    if not choices:
        return None
    winner = min(choices,key=lambda i:rows[i][1])
    station,cost,exits,_,poles = rows[winner]
    eligible: list[int] = []
    for i in choices:
        fit,score,clean,considered,count = rows[i]
        more_exits = clean-exits>=max(2,(considered+9)//10)
        fewer_poles = clean>=exits and poles-count>=max(2,(poles+3)//4)
        allowance = .35*(int(more_exits)+int(fewer_poles))
        cleaner_step = next_count and clean>=exits and count<poles and score<=1.1*cost
        if (i==winner or cleaner_step
                or np.float32(fit)!=np.float32(station) and allowance>0 and score<=cost+allowance):
            eligible.append(i)
    return min(eligible,key=lambda i:abs(rows[i][0]-origin),default=None)

def native_browser(engine: Engine) -> NativeDensityBrowser:
    history = visited_intervals.get()
    if history is None:
        return engine.DensityBrowser()
    if history.browser is None:
        history.browser = engine.DensityBrowser()
    return history.browser


def sequential(fit: Callable[[float,float,float],Trial]) -> Trials:
    """Run an interval's needed targets one after another (`region_recovery.rs`
    `concurrent_trials` runs them together). Python Code Only has no refinement window
    cutting a target short, so every time limit a trial meets is a timeout."""
    def trials(targets: list[float],lo: float,hi: float,needed: Needed) -> list[Trial | CalculationLimit | None]:
        results: list[Trial | CalculationLimit | None] = []
        for index,target in enumerate(targets):
            first = results[0] if results else None
            if index and (first is None or not needed(index,first)):
                results.append(None)
                continue
            try:
                token=candidate_audit.probe.set(target)
                try:
                    results.append(fit(target,lo,hi))
                finally:
                    candidate_audit.probe.reset(token)
            except CalculationLimit as error:
                results.append(error)
        return results
    return trials


def walk(station: float,scan: int,known: float | None,movable_interfaces: bool,adjacent: float | None,
         trial: Trials, carried: Callable[[],tuple[Stop,float] | None] = lambda: None) -> tuple[float | None,bool,bool]:
    """Walk the density intervals from `station` (`density_inset.rs` `walk_owned`).

    Returns the target of the chosen stop, whether the walk reached a station already
    known, and whether a result was retained when another target in its interval timed out.
    `movable_interfaces` marks a selection of several material slots; `adjacent` is the
    next all-quad count's target an odd material domain loop asks for.
    """
    history = visited_intervals.get()
    visited = None if history is None else history.scores
    learned = [0. if history is None else history.minimum]
    def bound(value: float) -> None:
        learned[0] = max(learned[0],value)
        if history is not None:
            history.minimum = learned[0]
    def bounded(fitted: float) -> bool:
        return known is not None and distance(known,fitted,scan) is None
    def chosen(rows: list[tuple[Stop,float]]) -> int | None:
        return choose([row for row,_ in rows],station,scan,adjacent is not None)
    def fits(row: Stop) -> bool:
        return distance(row[0],station,scan) is not None
    for interval in neighborhoods(station,scan):
        lo,anchor,hi = interval
        if scan<0 and hi<=learned[0]:
            break
        wide = hi/lo>1.12
        directional = lo<station<hi
        directional_probe = not wide and directional
        # Compare a mixed-material fill's directional probe with the ordinary interval
        # offers, even when the latter reproduce the current stop.
        compare_material_probes = not wide and movable_interfaces
        cache_key = interval,(station,scan) if directional or movable_interfaces else None
        def record(stage: str,target: float,result: Trial | CalculationLimit | None) -> None:
            details=dict(target=target,origin=station,scan=float(scan),lower=lo,upper=hi)
            if isinstance(result,CalculationLimit):
                stage='probe timeout'
            elif result is None:
                stage='probe skipped'
            else:
                row,done,_=result
                details.update(complete=float(done))
                if row is not None:
                    details.update(density=row[0],cost=row[1],exits=row[2],considered=row[3],poles=row[4])
            candidate_audit.decision(stage,**details)
        prior = None if visited is None else visited.get(cache_key)
        saved = carried()
        if prior is not None and visited is not None and not (saved and lo<=saved[0][0]<hi):
            index = chosen(prior)
            if index is not None:
                old,target = prior[index]
                if bounded(old[0]):
                    return None,True,False
                result = trial([target],lo,hi,lambda _,__: False)[0]
                record('cached probe',target,result)
                if isinstance(result,CalculationLimit):
                    raise result
                assert result is not None, 'the first target is always run'
                row,complete,least = result
                bound(least)
                if complete and row==old:
                    candidate_audit.decision('chosen stop',target=target,density=old[0],cost=old[1])
                    return target,False,False
            elif adjacent is None:
                continue
            del visited[cache_key]
        # A wide interval compares the anchor with a second target; in a narrow one the
        # second is needed only when the anchor cannot move in the requested direction.
        # Inside the current interval, probe on the requested side of the station.
        side = hi if directional and scan>0 and station>=sqrt(lo*anchor) else lo
        second = sqrt(side*anchor) if wide else lo*sqrt(sqrt(anchor/lo))
        targets = [anchor,second]
        if directional:
            edge = lo if scan<0 else anchor if station<anchor else hi
            targets.append(sqrt(station*edge))
        ordinary = len(targets)
        if movable_interfaces and hi/lo<1.12:
            # Changing a material interface can make the realized count lag behind the
            # requested count. Keep the interval fixed.
            targets.extend((hi,hi*1.04,hi*1.08,hi*1.12,hi*1.16))
        near = adjacent if adjacent is not None and lo<=adjacent<hi else None
        if near is not None:
            targets = [near,*(other for other in targets if other!=near)]
        def unfinished(first: Trial | CalculationLimit) -> bool:
            return isinstance(first,CalculationLimit) or first[0] is None and not first[1]
        def needed(index: int, first: Trial | CalculationLimit) -> bool:
            if (scan<0 and not isinstance(first,CalculationLimit) and first[2]>0
                    and distance(first[2],station,scan) is None):
                return False
            row = None if isinstance(first,CalculationLimit) else first[0]
            # An exact fit at the adjacent count is not special: every target competes and
            # the ranking keeps the best close-enough stop.
            if near is not None or compare_material_probes:
                return True
            if directional_probe and 0<index<ordinary:
                return index==2 and (row is None or not fits(row))
            if index==1:
                if unfinished(first):
                    return not directional
                return not isinstance(first,CalculationLimit) and (wide or row is None)
            if index<ordinary:
                # A completed anchor can still round back to the current station.
                return row is None or not fits(row)
            return not isinstance(first,CalculationLimit) and row is None
        rows: list[tuple[Stop,float]] = []
        complete = True
        timed_out = False
        expired: CalculationLimit | None = None
        for target,result in zip(targets,trial(targets,lo,hi,needed),strict=True):
            record('probe',target,result)
            if result is None:
                continue
            if isinstance(result,CalculationLimit):
                # A timed-out target leaves the interval unfinished; another target's fit stands.
                complete = False
                expired = expired or result
                continue
            row,done,least = result
            bound(least)
            # An unfinished interval is never cached.
            complete &= done
            if row is not None:
                if directional_probe and not compare_material_probes and not fits(row):
                    continue
                rows.append((row,target))
                if not wide and not compare_material_probes and (near is None or fits(row)):
                    break
        # Include a prior probe when the walk reaches its achieved count.
        saved = carried()
        if saved and lo<=saved[0][0]<hi:
            rows.append(saved)
            complete = False
        if expired is not None:
            if chosen(rows) is None:
                raise expired
            timed_out = True
        index = chosen(rows)
        # An interval whose every target finished is remembered even when none fitted.
        if visited is not None and complete:
            if len(visited)>=128:
                del visited[next(iter(visited))]
            visited[cache_key] = rows
        if index is None:
            continue
        winner,target = rows[index]
        candidate_audit.decision("chosen stop",target=target,density=winner[0],cost=winner[1])
        return (None,True,timed_out) if bounded(winner[0]) else (target,False,timed_out)
    return None,False,False
