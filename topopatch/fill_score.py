# SPDX-License-Identifier: CC0-1.0
"""Physical fill comparison shared by the generators. See native/crates/base/src/fill_score.rs."""
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from math import acos, asin, ceil, exp, inf, log, pi, sqrt
from . import candidate_audit

type Point = tuple[float,float,float]

DENSITY_BAND = candidate_audit.DENSITY_BAND
# What a quad corner `d` radians from square costs: `SHEAR*(exp(d/SHEAR_STEP)-1)`. That is .01 at
# 10°, .15 at 30°, .7 at 45°, 3 at 60°, 13 at 75° and 57 where the corner closes (native `SHEAR`,
# `SHEAR_STEP`).
SHEAR = .00833
SHEAR_STEP = .17785
# A face that costs more than this is a defect of its own, however large the fill is (native
# `DART`).
DART = 1.
# What a face `a` times as long as wide costs: `STRETCH*(exp((a-1)/STRETCH_STEP)-1)`. That is .2 at
# 2:1, .5 at 3:1, 1.2 at 4:1, 2.5 at 5:1 and 20 at 8:1 (native `STRETCH`, `STRETCH_STEP`).
STRETCH = 0.1725
STRETCH_STEP = 1.4702
# The most one face's stretch can cost, which keeps totals finite (native `LONGEST`).
LONGEST = 1e4
# How far off the requested face count First Found may publish without looking further.
NEAR_COUNT = 1.3
DEFAULT_SURFACE_FIT_WEIGHT = 50.
surface_fit_weight: ContextVar[float] = ContextVar('surface_fit_weight',default=DEFAULT_SURFACE_FIT_WEIGHT)


# The user asked for an Inset, whose central fan's triangles cost nothing (`free_triangles`).
fan_requested: ContextVar[bool] = ContextVar('fan_requested',default=False)


def beyond_band(error: float) -> float:
    """How far a log count error exceeds the free band around the target."""
    return max(0.,error-log(DENSITY_BAND))


def density_miss(median: float, target: float) -> float:
    return beyond_band(abs(log(median/target)))


def max_error(miss: float) -> float:
    return log(DENSITY_BAND)+miss+1e-12


def affordable_error(cost: float) -> float:
    """The most a face count may miss its target by and still cost no more than `cost` in all."""
    weight = candidate_audit.weights.get().density
    return max_error(cost*log(DENSITY_BAND)/weight) if weight>0. else inf


@dataclass(frozen=True, slots=True)
class FaceRange:
    """The face counts a Denser or Looser step is searching."""
    lower: float
    upper: float

    def outside(self, faces: int) -> float:
        """How many faces a count is outside the range."""
        return max(0.,self.lower-faces,faces-self.upper)


@dataclass(frozen=True, slots=True)
class Request:
    """What the user asked for, as far as it decides between finished fills. Every candidate of
    one search is scored against the same request (native `Request`)."""
    faces: float | None = None
    """The face count a Density request asks for. Only Density has one."""
    depth: float | None = None
    """How long a Coarseness request wants the cells, in scene units."""
    range: FaceRange | None = None
    """A fill outside it is no step, so it ranks after every one inside whatever it costs."""

    @classmethod
    def density(cls, faces: float | None) -> 'Request':
        return cls(faces=faces)

    @classmethod
    def coarseness(cls, spacing: int, unit: float) -> 'Request':
        """A Coarseness request for cells `spacing` border edges of length `unit` long."""
        return cls(depth=spacing*unit if spacing>1 else None)

    def shallow(self, points: Sequence[Point], faces: Sequence[Sequence[int]]) -> float:
        """What cells shorter than the requested depth cost: the cells beside a rim keep its
        edges, so a coarser cell is longer, not always larger. A longer cell costs nothing here;
        its shape already does. Each cell counts, never how many there are."""
        if self.depth is None:
            return 0.
        misses = 0.
        for f in faces:
            sides = [sqrt(dot(d,d)) for i,v in enumerate(f) for d in (sub(points[v],points[f[(i+1)%len(f)]]),)]
            long = .5*max(sides[0]+sides[2],sides[1]+sides[3]) if len(f)==4 else max(sides)
            misses += max(0.,log(self.depth/max(long,1e-30)))
        return candidate_audit.weights.get().shallow*misses/max(1,len(faces))/log(DENSITY_BAND)


@dataclass(frozen=True, order=True, slots=True)
class Fit:
    """How a fill meets the Surface Fit Target. Finishing refuses a fold its
    repair cannot clear and publishes a miss, so a fill that does not fold ranks first, then
    the smaller relative miss, infinite when unmeasured (native `fill_score::Fit`)."""
    folded: bool
    excess: float

    def __init__(self, excess: float=0., folded: bool=False) -> None:
        object.__setattr__(self,'folded',folded)
        object.__setattr__(self,'excess',excess)

    @property
    def clean(self) -> bool:
        """Within the target and unfolded."""
        return self.excess==0. and not self.folded

    def parts(self) -> candidate_audit.Terms:
        """The ranking parts, in comparison order."""
        return candidate_audit.terms(folded=float(self.folded),excess=self.excess)


@dataclass(frozen=True, slots=True)
class Measures:
    """Everything about a finished fill that its cost reads. There is no default: whoever scores
    a fill states each measurement (native `Measures`)."""
    fit: Fit
    faces: int
    quality: float
    """Edge flow, poles, triangles and the shapes and size jumps of the faces."""
    spread: float
    """How far face sizes stray from their mean (`Cells.spread`)."""
    shallow: float
    """What missing the requested cell depth costs (`Request.shallow`)."""
    seam: float
    """How far rows bend or stop where they cross a material border."""
    allowances: int
    """Border faces added or kept through an allowance."""
    gap: float | None
    """The gap in border edge lengths. An unmeasured gap costs nothing, because `fit` already
    ranks the fill after every measured one that meets the target."""


@dataclass(frozen=True, order=True, slots=True)
class Rank:
    """A finished fill's place: its surface fit, whether it is in the requested range, then its
    cost (native `Rank`)."""
    fit: Fit
    outside_interval: float
    """How many faces the count is outside `Request.range`."""
    cost: float
    density: float
    """How far the face count misses the requested one."""
    measures: Measures = field(compare=False)
    request: Request = field(compare=False)
    parameters: candidate_audit.Parameters = field(compare=False)

    @classmethod
    def measured(cls, request: Request, measures: Measures, tolerance: float) -> 'Rank':
        """The one cost of a finished fill: its measurements against the request."""
        miss = 0. if request.faces is None else density_miss(measures.faces,request.faces)
        parameters = candidate_audit.Parameters(tolerance,surface_fit_weight.get(),request.faces)
        cost = (measures.quality+parameters.weight*(measures.gap or 0.)+density_cost(miss)
                +spread_cost(request,measures)+measures.shallow+crossing_cost(measures)+allowance_cost(measures))
        outside = 0. if request.range is None else request.range.outside(measures.faces)
        return cls(measures.fit,outside,cost,miss,measures,request,parameters)

    @property
    def clean(self) -> bool:
        """Within the surface target and the requested range, and unfolded."""
        return self.fit.clean and self.outside_interval==0.

    @property
    def near_count(self) -> bool:
        """Whether the face count is close enough to the requested one, if any, to look no further."""
        wanted = self.request.faces
        return wanted is None or abs(log(self.measures.faces/wanted))<=log(NEAR_COUNT)

    def surface_cost(self) -> float:
        """What the measured gap costs."""
        return self.parameters.weight*(self.measures.gap or 0.)

    def level(self) -> 'LevelCost':
        """The cost beside fills made for another Coarseness, which each tried a depth of their own."""
        return LevelCost(self.fit,self.cost-self.measures.shallow)

    def affordable_error(self) -> float:
        """The most another fill's face count may miss the target by and still cost no more. A
        fill that misses the surface target or folds rules nothing out."""
        return affordable_error(self.cost) if self.clean else inf

    def score(self) -> candidate_audit.Score:
        m = self.measures
        terms = candidate_audit.terms(base=m.quality,faces=m.faces,miss=self.density,
            density_cost=density_cost(self.density),spread=m.spread,
            spread_cost=spread_cost(self.request,m),shallow=m.shallow,crossing=crossing_cost(m),
            allowances=allowance_cost(m),total=self.cost)
        if m.gap is not None:
            # An unmeasured gap has no term: a recorded gap is always a measured one.
            terms += candidate_audit.terms(gap=m.gap,surface=self.surface_cost())
        if self.request.range is not None:
            terms += candidate_audit.terms(lower=self.request.range.lower,upper=self.request.range.upper)
        return candidate_audit.Score(self.parameters,terms,self.key())

    def key(self) -> candidate_audit.Key:
        """The audit key, in comparison order (native `Rank::key`)."""
        return candidate_audit.Key.of(*self.fit.parts(),outside_interval=self.outside_interval,total=self.cost,density_miss=self.density)

    def material_key(self, admission: candidate_audit.Part) -> candidate_audit.Key:
        """A key with `admission` in place of the requested range: another limit on the count that
        a search must keep to, whatever a layout outside it would cost (native `Rank::material_key`)."""
        return candidate_audit.Key.of(*self.fit.parts(),admission,total=self.cost,density_miss=self.density)


def spread_cost(request: Request, measures: Measures) -> float:
    """What uneven face sizes cost a Density request, which asks for one size everywhere."""
    return 0. if request.faces is None else candidate_audit.weights.get().uneven*measures.spread


def crossing_cost(measures: Measures) -> float:
    """What rows bending or stopping at material borders cost."""
    return candidate_audit.weights.get().crossings*measures.seam


def allowance_cost(measures: Measures) -> float:
    """What the border faces added or kept through an allowance cost."""
    return candidate_audit.weights.get().allowances*measures.allowances


@dataclass(frozen=True, order=True, slots=True)
class LevelCost:
    """The order Automatic coarseness chooses its levels in: the surface fit, then the
    layout cost (native `LevelCost`)."""
    fit: Fit
    cost: float


def density_cost(miss: float) -> float:
    """`Weights.density` for each further factor of 1.08 beyond the free band. A fill with fewer
    faces than its rim's own rows needs poles to join them, and has to be worth those."""
    return candidate_audit.weights.get().density*miss/log(DENSITY_BAND)


def nearby_counts(shape: float, miss: float) -> list[float]:
    """The face counts worth trying beside the requested one, as multiples of it and nearest first,
    when the best fill misses the request by `miss` and its face shapes cost `shape`. Rows fixed by
    the border can make every fill at the requested count stretched. A count is listed while missing
    the request by that much costs less than those shapes do (native `nearby_counts`)."""
    errors = [step*.5*log(2.) for step in range(1,5)]
    return [exp(sign*error) for error in errors
            if density_cost(beyond_band(error))-density_cost(miss)<shape for sign in (-1.,1.)]


def free_triangles(rim: int) -> int:
    """Triangles that cost nothing inside `rim` border vertices. An Inset ends in a central fan,
    which needs one triangle for each of them; only triangles beyond those cost anything."""
    return rim if fan_requested.get() else 0


def triangle_cost(triangles: int, free: int) -> float:
    return candidate_audit.weights.get().triangles*sqrt(max(0,triangles-free))


# The least share of a fill's cost its gap to the source must make up for another search to look
# for a closer fill. A flat fill's gap is only rounding.
GAP_WORTH_CLOSING = .001


@dataclass(frozen=True, slots=True)
class Routing:
    """How a fill's flows run (native `Routing`)."""
    considered: int
    """Flows that enter the patch, counted at each border edge they enter by."""
    exits: int
    """Those that leave it again."""
    helical: int
    """Those that leave, run around the mesh and come back beside themselves in the same
    direction, so they wind like a screw thread instead of closing into a loop."""
    poles: int
    """Patch vertices that are not regular."""


def cost(path: float, routing: Routing, shape: float) -> float:
    stops = routing.considered-routing.exits
    weights = candidate_audit.weights.get()
    return (weights.bends*path+weights.stopped_share*stops/max(1,routing.considered)+weights.stopped*stops
            +weights.stopped_first*sqrt(stops)+weights.poles*routing.poles
            +weights.winding*routing.helical+shape)


def sub(a: Point,b: Point) -> Point:
    return a[0]-b[0],a[1]-b[1],a[2]-b[2]


def cross(a: Point,b: Point) -> Point:
    return a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]


def dot(a: Point,b: Point) -> float:
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


@dataclass(frozen=True,slots=True)
class CellCost:
    """One face's shape cost and its fold or collapse penalty (native `fill_score::cell`)."""
    worst: float
    exceptional: float
    area: float


@dataclass(frozen=True,slots=True)
class Cells:
    """What the shapes and sizes of a fill's faces cost (native `Cells`)."""
    cost: float
    triangles: int
    faces: int
    spread: float
    """The area-weighted mean log ratio between a face's area and the mean face area."""


# The sine of the smallest angle a quad corner may keep from flat or closed for its fill to be
# taken without comparing it: 15 degrees.
OPEN = .258819


def open_corners(points: Sequence[Point], faces: Sequence[Sequence[int]]) -> bool:
    """Whether every quad corner is well open: neither nearly flat, nearly closed nor reflex
    (native `open_corners`)."""
    for f in faces:
        if len(f)!=4:
            continue
        normal = cross(sub(points[f[2]],points[f[0]]),sub(points[f[3]],points[f[1]]))
        norm = sqrt(dot(normal,normal))
        for i in range(4):
            u = sub(points[f[(i+1)%4]],points[f[i]])
            v = sub(points[f[i-1]],points[f[i]])
            if dot(cross(u,v),normal)<=OPEN*norm*sqrt(dot(u,u)*dot(v,v)):
                return False
    return True


def area(points: Sequence[Point], f: Sequence[int]) -> float:
    origin = points[f[0]]
    x = y = z = 0.
    for b,c in zip(f[1:],f[2:]):
        part = cross(sub(points[b],origin),sub(points[c],origin))
        x,y,z = x+part[0],y+part[1],z+part[2]
    return .5*sqrt(x*x+y*y+z*z)


def shear(angle: float) -> float:
    """What a quad corner `angle` radians from square costs."""
    return candidate_audit.weights.get().shear*SHEAR*(exp(angle/SHEAR_STEP)-1.)


def stretch(aspect: float) -> float:
    """What a face `aspect` times as long as wide costs."""
    # Far past the cap, the exponential would overflow.
    return candidate_audit.weights.get().stretch*min(LONGEST,STRETCH*(exp(min(aspect-1.,50.*STRETCH_STEP)/STRETCH_STEP)-1.))


def quad_aspect(a: float, b: float, c: float, d: float) -> float:
    """How many times as long as wide a quad is, from its edge lengths in order. A tapering quad
    is as wide as the geometric mean of its two ends (native `quad_aspect`)."""
    return max(1.,.5*(a+c)/max(sqrt(b*d),1e-300),.5*(b+d)/max(sqrt(a*c),1e-300))


def closed_corner() -> float:
    """What a corner squeezed shut, or bent past straight, costs."""
    return shear(pi/2)


def cell(points: tuple[Point,...], f: tuple[int,...]) -> CellCost:
    n = len(f)
    normal = (cross(sub(points[f[2]],points[f[0]]),sub(points[f[3]],points[f[1]]))
              if n==4 else (0.,0.,0.))
    norm = sqrt(dot(normal,normal))
    quad = 0.
    if n==4:
        a,b,c,d = (sub(points[f[(i+1)%4]],points[f[i]]) for i in range(4))
        quad = stretch(quad_aspect(sqrt(dot(a,a)),sqrt(dot(b,b)),sqrt(dot(c,c)),sqrt(dot(d,d))))
    worst = exceptional = 0.
    for i,index in enumerate(f):
        a = points[index]
        u,v = sub(points[f[(i+1)%n]],a),sub(points[f[i-1]],a)
        uu,vv = dot(u,u),dot(v,v)
        if min(uu,vv)<=0.:
            return CellCost(closed_corner(),max(0.,closed_corner()-DART)+4.,area(points,f))
        scale = sqrt(uu*vv)
        cosine = min(1.,max(-1.,dot(u,v)/scale))
        skew = shear(asin(abs(cosine))) if n==4 else 0.
        long = quad if n==4 else stretch(sqrt(max(uu,vv)/min(uu,vv)))
        if n==4:
            turn = dot(cross(u,v),normal)
            if turn < -1e-6*scale*norm or (turn<=1e-6*scale*norm and cosine<0.):
                skew = closed_corner()
                exceptional += 2.+(3.*acos(-cosine) if turn < -1e-6*scale*norm else 0.)
        worst = max(worst,skew+long)
    return CellCost(worst,exceptional+max(0.,worst-DART),area(points,f))


def neighbors(faces: Sequence[Sequence[int]]) -> list[tuple[int,int]]:
    """The pairs of faces that share an edge."""
    seen: dict[tuple[int,int],int] = {}
    pairs: list[tuple[int,int]] = []
    for row,f in enumerate(faces):
        for i,a in enumerate(f):
            b = f[(i+1)%len(f)]
            edge = (a,b) if a<b else (b,a)
            if (old:=seen.get(edge)) is not None:
                pairs.append((old,row))
            seen[edge] = row
    return pairs


def cells(points: tuple[Point,...], faces: tuple[tuple[int,...],...]) -> Cells:
    """The shape and size cost of a fill's faces. Shape counts through the typical face and the
    worst ones; size through the jumps between neighbors, so a gradual change from a fine border
    to a coarse one stays cheap (native `cells`, `distribution`)."""
    if not faces:
        return Cells(0.,0,0,0.)
    measured = [cell(points,f) for f in faces]
    n = len(measured)
    values = [m.worst for m in measured]
    defects = sum(m.exceptional for m in measured)
    total = sum(m.area for m in measured)
    mean = max(total/n,1e-300)
    # A collapsed face costs its shape; its size counts as a millionth of the mean.
    sizes = [log(max(m.area/mean,1e-6)) for m in measured]
    pairs = neighbors(faces)
    jump = sum((sizes[a]-sizes[b])**2 for a,b in pairs)/max(1,len(pairs))
    spread = sum(m.area*abs(size) for m,size in zip(measured,sizes))/max(total,1e-300)
    values.sort()
    tail = ceil(n/20)
    weights = candidate_audit.weights.get()
    # The average counts because a seam can improve a few cells without crossing any percentile.
    cost = (weights.typical_face*values[(n-1)//2]+weights.worst_tenth*values[n-n//10-1]
            +weights.worst_twentieth*sum(values[-tail:])/tail+weights.average_face*sum(values)/n
            +weights.bad_faces*sqrt(defects)+weights.size_jumps*sqrt(jump))
    return Cells(cost,sum(len(f)==3 for f in faces),n,spread)
