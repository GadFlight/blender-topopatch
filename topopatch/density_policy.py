"""Source-relative browsing intervals and comparisons at displayed station precision."""
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import islice
from math import exp, floor, log, log10, sqrt
import numpy as np
from .analysis_engine import Engine, NativeDensityBrowser, current_engine, using_native
from .geometry_core import CalculationLimit
from .geometry_core import area, check_deadline, native_call, remaining_seconds
from .batch_data import MeshData, integer_list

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
    """Source area and the reference face area from the first two visible exterior rings."""
    with native_call('measuring surrounding Density'):
        engine = data.native_regions(deadline)
        if engine is not None:
            return engine.density_reference(selected, remaining_seconds(deadline))
    def face_area(row: int) -> float:
        check_deadline(deadline, 'measuring surrounding Density')
        return area([data.point(v) for v in integer_list(data.corners(row))])

    source_area = sum(face_area(f) for f in sorted(selected))
    data.index_neighbors()
    hidden = data.source.flags['.hide_poly']
    hidden_edges = data.source.flags['.hide_edge']
    seen, frontier = set(selected), selected
    total = weight = 0.
    for ring_weight in (2., 1.):
        frontier = {neighbor for f in frontier for neighbor in data.adjacent_faces(f,hidden_edges)
                    if neighbor not in seen and not hidden.item(neighbor)}
        seen.update(frontier)
        areas = [a for f in sorted(frontier) if (a:=face_area(f))>0.]
        if areas:
            total += ring_weight * sum(a*log(a) for a in areas)/sum(areas)
            weight += ring_weight
    return (source_area, exp(total/weight)) if source_area>0. and weight else None


def physical_fit(data: MeshData, faces: set[int], target_area: float, deadline: float | None = None
                 ) -> tuple[float,float] | None:
    """Measured density relative to the target and the area-weighted multiplicative error."""
    with native_call('measuring fitted Density'):
        engine = data.native_regions(deadline)
        if engine is not None:
            return engine.density_fit_error(faces,target_area,remaining_seconds(deadline))
    total = signed = error = 0.
    for f in sorted(faces):
        check_deadline(deadline,'measuring fitted Density')
        a = area([data.point(v) for v in integer_list(data.corners(f))])
        if a>0.:
            delta = log(target_area/a)
            total += a
            signed += a*delta
            error += a*abs(delta)
    return (exp(signed/total),exp(error/total)) if total>0. else None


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
    engine = current_engine() if using_native() else None
    if engine is not None:
        yield from engine.density_neighborhoods(station,scan)
        return
    if not 0<station<float('inf') or scan not in (-1,1):
        raise ValueError('Invalid density station or direction')
    decade = floor(log10(station))
    anchors = sorted({m*10.**e for e in range(decade-2,decade+3)
                      for m in (1.,1.25,1.6,2.,2.5,3.2,4.,5.,6.4,8.)} | {.9,.96,.98})
    i = next((j for j in range(1,len(anchors)-1) if station<sqrt(anchors[j]*anchors[j+1])),len(anchors)-2)
    while 0<i<len(anchors)-1:
        yield sqrt(anchors[i-1]*anchors[i]),anchors[i],sqrt(anchors[i]*anchors[i+1])
        i += scan


def lower_template_targets(factor: float) -> Iterator[float]:
    """Denser templates to try when the requested fit fails on the real surface."""
    if factor<=1.:
        return
    yield from islice((anchor for _,anchor,_ in neighborhoods(factor,-1)
                       if 1.<anchor<factor),5)


type Stop = tuple[float,float,int,int,int]


# Keep scored interval representatives only for the undo-verified browser request.
# No publication or disposable plan lives in this cache.
@dataclass
class Intervals:
    scores: dict[tuple[float,float,float],tuple[list[Stop],list[float]]] = field(default_factory=dict)
    inset: object | None = None
    browser: NativeDensityBrowser | None = None
    # The fixed-border bound the Python walk has learned, and the report of each walk that
    # found nothing. A repeated press then costs no trial and says the same thing.
    minimum: float = 0.
    reports: dict[tuple[float,int],str] = field(default_factory=dict)

visited_intervals: ContextVar[Intervals | None] = ContextVar('density_intervals',default=None)


def choose(rows: list[Stop],origin: float,scan: int) -> int | None:
    engine = current_engine() if using_native() else None
    if engine is not None:
        return engine.density_stop(rows,origin,scan)
    if not rows:
        return None
    winner = min(range(len(rows)),key=lambda i:rows[i][1])
    station,cost,exits,_,poles = rows[winner]
    eligible: list[int] = []
    for i,(fit,score,clean,considered,count) in enumerate(rows):
        more_exits = clean-exits>=max(2,(considered+9)//10)
        fewer_poles = clean>=exits and poles-count>=max(2,(poles+3)//4)
        allowance = .35*(int(more_exits)+int(fewer_poles))
        if (i==winner or np.float32(fit)!=np.float32(station) and allowance>0 and score<=cost+allowance):
            if distance(fit,origin,scan) is not None:
                eligible.append(i)
    return min(eligible,key=lambda i:abs(rows[i][0]-origin),default=None)

def native_browser(engine: Engine) -> NativeDensityBrowser:
    history = visited_intervals.get()
    if history is None:
        return engine.DensityBrowser()
    if history.browser is None:
        history.browser = engine.DensityBrowser()
    return history.browser


def walk(station: float,scan: int,
         fit: Callable[[float,float,float],tuple[Stop | None,bool,float]]) -> float | None:
    history = visited_intervals.get()
    known = known_station.get()
    engine = current_engine() if using_native() else None
    if engine is not None:
        browser = native_browser(engine)
        def trial(target: float,lo: float,hi: float) -> tuple[Stop | None,bool,float]:
            try:
                return fit(target,lo,hi)
            except CalculationLimit as error:
                raise TimeoutError(str(error)) from error
        try:
            target,bounded = browser.walk(station,scan,known,trial)
        except TimeoutError as error:
            if isinstance(error.__cause__,CalculationLimit):
                raise error.__cause__
            raise
        if bounded:
            raise ReachedKnownStation
        return target
    visited = None if history is None else history.scores
    minimum = 0. if history is None else history.minimum
    def bound(value: float) -> float:
        if history is not None:
            history.minimum = max(history.minimum,value)
            return history.minimum
        return value
    for interval in neighborhoods(station,scan):
        lo,anchor,hi = interval
        if scan<0 and hi<=minimum:
            break
        prior = None if visited is None else visited.get(interval)
        if prior is not None and visited is not None:
            old_scores,old_targets = prior
            index = choose(old_scores,station,scan)
            if index is None:
                continue
            if known is not None and distance(known,old_scores[index][0],scan) is None:
                raise ReachedKnownStation
            target = old_targets[index]
            score,done,minimum = fit(target,lo,hi)
            minimum = bound(minimum)
            if done and score==old_scores[index]:
                return target
            del visited[interval]
        wide = hi/lo>1.12
        secondary = sqrt(lo*anchor) if wide else lo*sqrt(sqrt(anchor/lo))
        scores: list[Stop] = []
        targets: list[float] = []
        complete = True
        for first in (True,False):
            target = anchor if first else secondary
            try:
                score,done,minimum = fit(target,lo,hi)
            except CalculationLimit:
                if choose(scores,station,scan) is None:
                    raise
                complete = False
                break
            minimum = bound(minimum)
            complete &= done
            # After an unfinished anchor, try the requested side of the station instead.
            if first and not done and score is None and lo<station<hi:
                edge = lo if scan<0 else anchor if station<anchor else hi
                secondary = sqrt(station*edge)
            if score is not None:
                scores.append(score)
                targets.append(target)
                if not wide:
                    break
        index = choose(scores,station,scan)
        # An interval whose every target finished is remembered even when none fitted.
        if visited is not None and complete:
            if len(visited)>=128:
                del visited[next(iter(visited))]
            visited[interval] = scores,targets
        if index is None:
            continue
        if known is not None and distance(known,scores[index][0],scan) is None:
            raise ReachedKnownStation
        return targets[index]
    return None
