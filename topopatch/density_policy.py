# SPDX-License-Identifier: CC0-1.0
"""Source-relative browsing intervals and comparisons at displayed station precision."""
from collections.abc import Callable, Collection, Iterator, Sequence
from . import candidate_audit
from contextvars import ContextVar
from dataclasses import dataclass, field
from math import exp, floor, log, log10, sqrt
import numpy as np
from .analysis_engine import Engine, NativeDensityBrowser
from .batch_area import Region
from .geometry_core import CalculationLimit, check_deadline
from .batch_data import MeshData
from .fill_settings import Direction, Scan, passes
from .fill_measures import FaceCounts, PhysicalFit, SizeChange, total_counts
from .fill_score import FaceRange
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


@dataclass(frozen=True, slots=True)
class Surroundings:
    """The area a fill covers and the reference face area of the faces around it."""
    source_area: float
    face_area: float


def enclosed_area(data: MeshData, rim: Sequence[int]) -> float:
    """The area of the flat patch inside `rim`, seen along its normal."""
    points = data.source.positions
    origin = [points.item(rim[0],k) for k in range(3)]
    corners = [[points.item(v,k)-origin[k] for k in range(3)] for v in rim]
    x = y = z = 0.
    for a,b in zip(corners,corners[1:]+corners[:1]):
        x += a[1]*b[2]-a[2]*b[1]
        y += a[2]*b[0]-a[0]*b[2]
        z += a[0]*b[1]-a[1]*b[0]
    return .5*sqrt(x*x+y*y+z*z)


def reference(data: MeshData, selected: set[int], deadline: float | None, *,
              rims: Sequence[Sequence[int]] = (), flat: bool = False) -> Surroundings | None:
    """The area a fill of `selected` covers and the reference face area of the first two visible
    rings of faces around it. With nothing around it, the edges of its border `rims` give the
    size. A `flat` fill covers the area inside its rims.

    Python Code Only's measurement; the Rust helper measures in the request's call
    (`RegionContext.surrounding_density`).
    """
    def face_areas(rows: Collection[int], data: MeshData = data) -> list[float]:
        check_deadline(deadline,'measuring surrounding Density')
        if not rows:
            return []
        # Match the Rust helper's ordered float32 Newell sum. Even a one-step
        # difference in the scale can make Denser revisit the current count.
        table = Region(data,tuple(rows),[]).area
        return [float(a) for a in table.face_areas(table.positions)]

    surface = data.surface(selected)
    source_area = sum(face_areas(surface.faces,surface.data))
    if flat and (inside := sum(enclosed_area(data,rim) for rim in rims))>0.:
        source_area = inside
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
    if not weight:
        points = data.source.positions
        for rim in rims:
            for a,b in zip(rim,(*rim[1:],rim[0])):
                offsets = [points.item(b,k)-points.item(a,k) for k in range(3)]
                square = sum(d*d for d in offsets)
                if square>0.:
                    total += sqrt(square)*log(square)
                    weight += sqrt(square)
    return Surroundings(source_area, exp(total/weight)) if source_area>0. and weight else None


def physical_fit(data: MeshData, faces: set[int], target_area: float) -> PhysicalFit | None:
    """Measured density relative to the target and the area-weighted multiplicative error.

    Python Code Only's measurement; the Rust helper measures in the request's call
    (`density_inset::physical_fit`).
    """
    if not faces:
        return None
    polygons = Region(data,tuple(faces),[]).area
    sizes = polygons.face_areas(polygons.positions).astype(np.float64)
    sizes = sizes[sizes>0.]
    if not len(sizes):
        return None
    delta = np.log(target_area/sizes)
    return PhysicalFit(exp(float(np.average(delta,weights=sizes))),
                       exp(float(np.average(np.abs(delta),weights=sizes))))


class ReachedKnownStation(Exception):
    """Stop planning before publication so redo can restore the nearer retained mesh."""


def distance(station: float, factor: float, scan: Scan) -> float | None:
    if scan is not Scan.EXACT and not passes(scan,factor,station):
        return None
    return abs(log(station/factor))


def concentrated_refinement(match: PhysicalFit | None, counts: tuple[FaceCounts,...],
                            sizes: tuple[SizeChange,...]) -> bool:
    """Reject large refinements whose area statistics show much less change than the count."""
    total = total_counts(counts)
    if match is None or not total.original or total.made < 1.5*total.original:
        return False
    # A small area with many tiny faces can meet the count while leaving the median
    # almost unchanged. Use log scale so a 4× count increase requires at least 2×
    # change at the area-weighted median. Also catch broad but badly undersized gains.
    return match.ratio<.5 or (match.error>2. and any(
        size.after.median>0. and size.before.median>0.
        and size.before.median/size.after.median<sqrt(total.made/total.original)
        for size in sizes))


@dataclass(frozen=True, slots=True)
class Interval:
    """A target interval of source-relative density around its anchor."""
    lower: float
    anchor: float
    upper: float


def neighborhoods(station: float, direction: Direction) -> Iterator[Interval]:
    """Stable target intervals in source-relative density, including fine choices near 1x."""
    if not 0<station<float('inf'):
        raise ValueError('Invalid density station')
    decade = floor(log10(station))
    anchors = sorted({m*10.**e for e in range(decade-2,decade+3)
                      for m in (1.,1.25,1.6,2.,2.5,3.2,4.,5.,6.4,8.)} | {.9,.96,.98})
    i = next((j for j in range(1,len(anchors)-1) if station<sqrt(anchors[j]*anchors[j+1])),len(anchors)-2)
    while 0<i<len(anchors)-1:
        yield Interval(sqrt(anchors[i-1]*anchors[i]),anchors[i],sqrt(anchors[i]*anchors[i+1]))
        i += 1 if direction is Scan.DENSER else -1


@dataclass(frozen=True, slots=True)
class Stop:
    """A scored density stop (`density_inset.rs` `Stop`): its fitted density, cost, clean
    exits among the paths considered, and pole count."""
    density: float
    cost: float
    exits: int
    considered: int
    poles: int


@dataclass(frozen=True, slots=True)
class Probe:
    """One target's trial (`density_inset.rs` `Probe`): its scored stop, whether its search
    finished, and the fixed-border density bound it learned."""
    stop: Stop | None
    finished: bool
    minimum: float


@dataclass(frozen=True, slots=True)
class Offer:
    """A scored stop and the target that produced it."""
    stop: Stop
    target: float


@dataclass(frozen=True, slots=True)
class WalkOrigin:
    """The station a walk starts from and its direction."""
    station: float
    direction: Direction


@dataclass(frozen=True, slots=True)
class IntervalKey:
    """A cached interval, with the walk origin when the interval's offers depend on it."""
    interval: Interval
    origin: WalkOrigin | None


@dataclass(frozen=True, slots=True)
class DensityRequest:
    """A Density request (`density_inset.rs` `DensityRequest`): the face-count factor and
    what the search does with it."""
    factor: float
    scan: Scan


@dataclass(frozen=True, slots=True)
class WalkRequest:
    """A Denser or Looser step (`density_inset.rs` `WalkRequest`): the station it starts
    from, its direction and the station already known in that direction."""
    station: float
    direction: Direction
    known: float | None


@dataclass(frozen=True, slots=True)
class DensityBounds:
    """The face-count factors a walk's interval accepts, from `lower` up to `upper`."""
    lower: float
    upper: float

    def counts(self, original: int) -> FaceRange:
        """The face counts for `original` replaced faces."""
        return FaceRange(self.lower*original,self.upper*original)


@dataclass(frozen=True, slots=True)
class WalkInterval:
    """A Python Code Only walk's target: the walk origin and the interval being searched."""
    origin: WalkOrigin
    bounds: DensityBounds


@dataclass(frozen=True, slots=True)
class WalkEnd:
    """How a walk ended (`density_inset.rs` `WalkEnd`): the chosen stop's target, whether
    the walk reached a station already known, and whether a result was retained when
    another target in its interval timed out."""
    target: float | None
    bounded: bool
    timed_out: bool


@dataclass(frozen=True, slots=True)
class WalkReport:
    """The refusal a walk that found nothing reported, with its search refusals."""
    message: str
    diagnostic: str
    candidates: tuple[CandidateRefusal,...]


# Whether the target at an index is still needed once the first target's trial is known.
type Needed = Callable[[int,Probe | CalculationLimit],bool]
# Runs one interval's targets, given in preference order, and returns their trials in that
# order. The first target always runs; a target `Needed` rejects has no result.
type Trials = Callable[[list[float],float,float,Needed],list[Probe | CalculationLimit | None]]


# Keep scored interval representatives only for the undo-verified browser request.
# No publication or disposable plan lives in this cache.
@dataclass
class Intervals:
    scores: dict[IntervalKey,list[Offer]] = field(default_factory=dict[IntervalKey,list[Offer]])
    inset: object | None = None
    browser: NativeDensityBrowser | None = None
    # The fixed-border bound the Python walk has learned, and the report of each walk that
    # found nothing. A repeated press then costs no trial and says the same thing.
    minimum: float = 0.
    reports: dict[WalkOrigin,WalkReport] = field(default_factory=dict[WalkOrigin,WalkReport])

visited_intervals: ContextVar[Intervals | None] = ContextVar('density_intervals',default=None)


def choose(rows: list[Stop],origin: float,direction: Direction) -> int | None:
    """The stop that scores best among those beyond `origin`, the nearer of equals (native
    `density_stop`)."""
    choices = [i for i in range(len(rows)) if distance(rows[i].density,origin,direction) is not None]
    return min(choices,key=lambda i:(rows[i].cost,abs(rows[i].density-origin)),default=None)


def native_browser(engine: Engine) -> NativeDensityBrowser:
    history = visited_intervals.get()
    if history is None:
        return engine.DensityBrowser()
    if history.browser is None:
        history.browser = engine.DensityBrowser()
    return history.browser


def sequential(fit: Callable[[float,float,float],Probe]) -> Trials:
    """Run an interval's needed targets one after another (`region_recovery.rs`
    `concurrent_trials` runs them together). Python Code Only has no refinement window
    cutting a target short, so every time limit a trial meets is a timeout."""
    def trials(targets: list[float],lo: float,hi: float,needed: Needed) -> list[Probe | CalculationLimit | None]:
        results: list[Probe | CalculationLimit | None] = []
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


def walk(station: float,direction: Direction,known: float | None,movable_interfaces: bool,
         adjacent: float | None, trial: Trials, carried: Callable[[],Offer | None] = lambda: None) -> WalkEnd:
    """Walk the density intervals from `station` (`density_inset.rs` `walk_owned`).

    `movable_interfaces` marks a selection of several material slots; `adjacent` is the
    next all-quad count's target an odd material domain loop asks for.
    """
    looser = direction is Scan.LOOSER
    history = visited_intervals.get()
    visited = None if history is None else history.scores
    learned = [0. if history is None else history.minimum]
    def bound(value: float) -> None:
        learned[0] = max(learned[0],value)
        if history is not None:
            history.minimum = learned[0]
    def bounded(fitted: float) -> bool:
        return known is not None and distance(known,fitted,direction) is None
    def chosen(rows: list[Offer]) -> int | None:
        return choose([row.stop for row in rows],station,direction)
    def fits(row: Stop) -> bool:
        return distance(row.density,station,direction) is not None
    def carried_in(lo: float, hi: float) -> Offer | None:
        saved = carried()
        return saved if saved is not None and lo<=saved.stop.density<hi else None
    for interval in neighborhoods(station,direction):
        lo,anchor,hi = interval.lower,interval.anchor,interval.upper
        if looser and hi<=learned[0]:
            break
        wide = hi/lo>1.12
        directional = lo<station<hi
        directional_probe = not wide and directional
        # Compare a mixed-material fill's directional probe with the ordinary interval
        # offers, even when the latter reproduce the current stop.
        compare_material_probes = not wide and movable_interfaces
        cache_key = IntervalKey(interval,WalkOrigin(station,direction)
                                if directional or movable_interfaces else None)
        def record(stage: str,target: float,result: Probe | CalculationLimit | None) -> None:
            details=dict(target=target,origin=station,denser=float(not looser),lower=lo,upper=hi)
            if isinstance(result,CalculationLimit):
                stage='probe timeout'
            elif result is None:
                stage='probe skipped'
            else:
                details.update(complete=float(result.finished))
                row = result.stop
                if row is not None:
                    details.update(density=row.density,cost=row.cost,exits=row.exits,
                                   considered=row.considered,poles=row.poles)
            candidate_audit.decision(stage,**details)
        prior = None if visited is None else visited.get(cache_key)
        if prior is not None and visited is not None and carried_in(lo,hi) is None:
            index = chosen(prior)
            if index is not None:
                old = prior[index]
                if bounded(old.stop.density):
                    return WalkEnd(None,True,False)
                result = trial([old.target],lo,hi,lambda _,__: False)[0]
                record('cached probe',old.target,result)
                if isinstance(result,CalculationLimit):
                    raise result
                assert result is not None, 'the first target is always run'
                bound(result.minimum)
                if result.finished and result.stop==old.stop:
                    candidate_audit.decision('chosen stop',target=old.target,
                                             density=old.stop.density,cost=old.stop.cost)
                    return WalkEnd(old.target,False,False)
            elif adjacent is None:
                continue
            del visited[cache_key]
        # A wide interval compares the anchor with a second target; in a narrow one the
        # second is needed only when the anchor cannot move in the requested direction.
        # Inside the current interval, probe on the requested side of the station.
        side = hi if directional and not looser and station>=sqrt(lo*anchor) else lo
        second = sqrt(side*anchor) if wide else lo*sqrt(sqrt(anchor/lo))
        targets = [anchor,second]
        if directional:
            edge = lo if looser else anchor if station<anchor else hi
            targets.append(sqrt(station*edge))
        ordinary = len(targets)
        if movable_interfaces and hi/lo<1.12:
            # Changing a material interface can make the realized count lag behind the
            # requested count. Keep the interval fixed.
            targets.extend((hi,hi*1.04,hi*1.08,hi*1.12,hi*1.16))
        near = adjacent if adjacent is not None and lo<=adjacent<hi else None
        if near is not None:
            targets = [near,*(other for other in targets if other!=near)]
        def unfinished(first: Probe | CalculationLimit) -> bool:
            return isinstance(first,CalculationLimit) or first.stop is None and not first.finished
        def needed(index: int, first: Probe | CalculationLimit) -> bool:
            if (looser and not isinstance(first,CalculationLimit) and first.minimum>0
                    and distance(first.minimum,station,direction) is None):
                return False
            row = None if isinstance(first,CalculationLimit) else first.stop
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
        rows: list[Offer] = []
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
            bound(result.minimum)
            # An unfinished interval is never cached.
            complete &= result.finished
            row = result.stop
            if row is not None:
                if directional_probe and not compare_material_probes and not fits(row):
                    continue
                rows.append(Offer(row,target))
                if not wide and not compare_material_probes and (near is None or fits(row)):
                    break
        # Include a prior probe when the walk reaches its achieved count.
        saved = carried_in(lo,hi)
        if saved is not None:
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
        winner = rows[index]
        candidate_audit.decision("chosen stop",target=winner.target,density=winner.stop.density,
                                 cost=winner.stop.cost)
        return (WalkEnd(None,True,timed_out) if bounded(winner.stop.density)
                else WalkEnd(winner.target,False,timed_out))
    return WalkEnd(None,False,False)
