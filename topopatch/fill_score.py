# SPDX-License-Identifier: CC0-1.0
"""Physical fill comparison shared by the generators. See native/src/fill_score.rs."""
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from . import candidate_audit
from math import acos, ceil, log, sqrt

type Point = tuple[float,float,float]

DENSITY_BAND = candidate_audit.DENSITY_BAND
DEFAULT_SURFACE_FIT_WEIGHT = 8.
surface_fit_weight: ContextVar[float] = ContextVar('surface_fit_weight',default=DEFAULT_SURFACE_FIT_WEIGHT)


def density_miss(median: float, target: float) -> float:
    return max(0.,abs(log(median/target))-log(DENSITY_BAND))


def max_error(miss: float) -> float:
    return log(DENSITY_BAND)+miss+1e-12


@dataclass(frozen=True, order=True, slots=True)
class Rank:
    excess: float
    cost: float
    density: float
    parameters: candidate_audit.Parameters = field(compare=False)
    base: float = field(compare=False)
    gap: float = field(compare=False)
    extra: float = field(default=0.,compare=False)

    def adjusted(self, extra: float) -> 'Rank':
        return replace(self,cost=self.cost+extra,extra=self.extra+extra)

    def with_spacing(self, ratio: float, deviation: float) -> 'Rank':
        miss = density_miss(ratio,1.)
        cost = self.base+self.parameters.weight*self.gap+self.extra+density_cost(miss)
        return replace(self,density=miss,cost=cost).adjusted(log(deviation))

    def score(self) -> candidate_audit.Score:
        return candidate_audit.Score(self.parameters,(('base',self.base),('gap',self.gap),
            ('surface',self.gap*self.parameters.weight),('extra',self.extra),('miss',self.density),
            ('density_cost',density_cost(self.density)),('total',self.cost)),(self.excess,self.cost,self.density))

    @classmethod
    def measured(cls, excess: float, target: float | None, faces: int,
                 quality: float, source_gap: float, tolerance: float) -> 'Rank':
        miss = 0. if target is None else density_miss(faces,target)
        parameters=candidate_audit.Parameters(tolerance,surface_fit_weight.get(),target)
        return cls(excess,quality+parameters.weight*source_gap+density_cost(miss),miss,parameters,quality,source_gap)


def density_cost(miss: float) -> float:
    """Two points per further factor of 1.08 beyond the free band."""
    return candidate_audit.DENSITY_SCALE*miss/log(DENSITY_BAND)


@dataclass(frozen=True, slots=True)
class Goal:
    expected_triangles: int = 0
    source_gap: float = 0.
    allowances: int = 0
    weight: float = field(default_factory=surface_fit_weight.get)

    def penalty(self, triangles: int) -> float:
        return (candidate_audit.TRIANGLE_SCALE*sqrt(abs(triangles-self.expected_triangles))
                +self.weight*self.source_gap+self.allowances)


def surface_cost(source_gap: float) -> float:
    return surface_fit_weight.get()*source_gap


def cost(path: float, considered: int, exits: int, poles: int, shape: float) -> float:
    stops = considered-exits
    return (path+candidate_audit.STOP_FRACTION*stops/max(1,considered)+candidate_audit.STOP*stops
            +candidate_audit.STOP_ROOT*sqrt(stops)+candidate_audit.POLE*poles+shape)


def delta(a: Point,b: Point) -> Point:
    return a[0]-b[0],a[1]-b[1],a[2]-b[2]


def cross(a: Point,b: Point) -> Point:
    return a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]


def dot(a: Point,b: Point) -> float:
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


def cell(points: tuple[Point,...], f: tuple[int,...]) -> tuple[float,float]:
    n = len(f)
    normal = (cross(delta(points[f[2]],points[f[0]]),delta(points[f[3]],points[f[1]]))
              if n==4 else (0.,0.,0.))
    norm = sqrt(dot(normal,normal))
    worst = exceptional = 0.
    for i,index in enumerate(f):
        a = points[index]
        u,v = delta(points[f[(i+1)%n]],a),delta(points[f[i-1]],a)
        uu,vv = dot(u,u),dot(v,v)
        if min(uu,vv)<=0.:
            return 20.,4.
        scale = sqrt(uu*vv)
        cosine = min(1.,max(-1.,dot(u,v)/scale))
        sine = sqrt(max(0.,1.-cosine*cosine))
        aspect = .5*abs(log(uu/vv))
        skew = -log(max(.1,sine)) if n==4 else 0.
        worst = max(worst,skew+.18*aspect+.55*max(0.,aspect-log(3.)))
        if n==4:
            turn = dot(cross(u,v),normal)
            if turn < -1e-6*scale*norm or (turn<=1e-6*scale*norm and cosine<0.):
                worst = max(worst,-log(.1)+.18*aspect+.55*max(0.,aspect-log(3.)))
                exceptional += 2.+(3.*acos(-cosine) if turn < -1e-6*scale*norm else 0.)
    return worst,exceptional


def cells(points: tuple[Point,...], faces: tuple[tuple[int,...],...]) -> float:
    values: list[float] = []
    defects = 0.
    for face in faces:
        value,extra = cell(points,face)
        values.append(value)
        defects += extra
    if not values:
        return 0.
    values.sort()
    n = len(values)
    tail = ceil(n/20)
    # A seam can improve a few cells without crossing any percentile.
    return (2*values[(n-1)//2]+.5*values[n-n//10-1]+.35*sum(values[-tail:])/tail
            +.1*sum(values)/n+sqrt(defects))
