# SPDX-License-Identifier: CC0-1.0
"""Optional Rust diffusion, topology and screening over captured numerical inputs."""
from collections.abc import Buffer, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Protocol, TypeIs, runtime_checkable
from .candidate_audit import Archive


type Edge = tuple[int, int]
type Coordinates = tuple[float, float, float]
type RelaxSurface = tuple[tuple[Coordinates,...],tuple[tuple[int,...],...]]
type NativeSourceMaps = tuple[tuple[int,Buffer],...] | NativeSourceConstraints
type Summary = tuple[Edge, Edge, tuple[float, float, float], str, int]
type CandidateGeometry = tuple[tuple[tuple[float, float, float], ...], tuple[tuple[int, ...], ...]]
type NativeEdit = tuple[tuple[int,...], tuple[int,...], tuple[int,...], tuple[int,...],
                        tuple[int,tuple[Coordinates,...],tuple[tuple[int,...],...]] | 'NativeExpansion', bool]
type NativeComposition = tuple['NativeMesh',list[Buffer],list[Buffer],list[Buffer],
                               list[list[int]],list[list[int]],'NativeRegionContext']
type NativeCircleCopy = tuple[list[int],'NativeExpansion',list[int],list[int],list[int],
                              list[tuple[int,int]],list[int],list[int],bool]
# considered, exits, worst bend, mean bend, mean winding, worst winding, poles,
# edge-length quality, bounded path loss
type FlowMetrics = tuple[int, int, float, float, float, float, int, float, float]
type NativePort = tuple[int, int]
class NativeExpansion(Protocol):
    @property
    def valid(self) -> bool: ...
    @property
    def triangle_count(self) -> int: ...
    @property
    def all_quads(self) -> bool: ...
    def geometry(self, index: int = 0) -> tuple[list[list[float]], list[list[int]]]: ...


type CoordinateRows = Sequence[Sequence[float]]
type Moved = list[tuple[int, Coordinates]]


class NativeRepairPlan(Protocol):
    def reflection_failure(self) -> tuple[int, list[int], float] | None: ...
    def geometry(self) -> Moved: ...
    def failed_face(self) -> str | None:
        """Why the face a failed repair left invalid fails its check, worded by Rust."""
        ...


# Failure code, rows and distance; the codes match `orbits.rs`.
type ProjectionFailure = tuple[int, list[int], float]
PROJECTION_MISMATCH = 1
PROJECTION_HIDDEN_MOVED = 2
PROJECTION_OPEN_RIM_MOVED = 3
class NativeCircleCoordinates(Protocol):
    layers: int
    worst: float
    missed: int
    outside: int
    started: bool
    relaxation_notes: list[str]
    relaxation_limited: bool
    def positions(self) -> list[tuple[int,Coordinates]]: ...


class NativeCirclePatch(Protocol):
    center: Coordinates
    area: float
    seed: int
    def rows(self) -> tuple[list[int],list[int]]: ...
    def targets(self) -> list[Coordinates]: ...


class NativeCircled(Protocol):
    """A Circle request's patch and the outcome of its stage (`region_circle.rs`).

    `failure` ended the stage `stage` names; Python raises it where it reports that stage.
    A coordinate Circle's shape is `coordinates` and a Concentric replacement `finished`,
    with `finish` its finishing stage when the request carried one.
    A fill request's `coordinates` prepared the circle, `prepared` is the prepared phase
    (context, mesh, positions and flags) and `filled` the fill planned on it.
    """
    @property
    def patch(self) -> NativeCirclePatch | None: ...
    @property
    def stage(self) -> str: ...
    @property
    def failure(self) -> BaseException | None: ...
    @property
    def coordinates(self) -> NativeCircleCoordinates | None: ...
    @property
    def finished(self) -> 'NativeCircleFinished | None': ...
    @property
    def finish(self) -> 'NativeFinish | None': ...
    @property
    def prepared(self) -> 'tuple[NativeRegionContext,NativeMesh,Buffer,list[Buffer]] | None': ...
    @property
    def prepared_maps(self) -> 'NativeSourceConstraints | None': ...
    @property
    def filled(self) -> 'NativeFilled | None': ...


class NativeMaterialPatch(Protocol):
    """What Patch to Material assigns (`selection_mirror::material_patch`): the faces, the
    selected faces with a missing or ambiguous mirror image, the one-based slot at the
    patch border or why there is no single one, and the refusal that ended the request."""
    @property
    def faces(self) -> list[int]: ...
    @property
    def unmatched(self) -> list[int]: ...
    @property
    def slot(self) -> int | None: ...
    @property
    def slot_refusal(self) -> str | None: ...
    @property
    def failure(self) -> BaseException | None: ...


# A band relaxation step and the reason, worded by Rust, of the face that refused it.
type NativeBandStep = tuple[float,str | None]


# A band fill's interior mode, explicit Concentric loop count and, when it keeps material
# borders, the mesh's face slots (the Rust helper joins the domains of mixed bands).
type BandStyle = tuple[str,int | None,Buffer | None]
# A finished band: composition, moved surroundings, records, Density sizes, search limit,
# goal shaping fraction, and the fitted Concentric row count and joined face slots.
type NativeBandFill = tuple[NativeComposition,Moved,list['NativeRecoveryRecord'],
                            tuple[tuple[float,float],tuple[float,float]] | None,bool,float,
                            tuple[int | None,list[int] | None]]


class NativeBandRelaxed(Protocol):
    faces: list[int]
    rim: list[int]
    missed: int
    fraction: float
    shape_fraction: float
    started: bool
    steps: list[NativeBandStep]
    def positions(self) -> list[tuple[int,Coordinates]]: ...


class NativeRimPhase(Protocol):
    count:int
    def positions(self)->list[tuple[int,Coordinates]]: ...


class NativeSourceConstraints(Protocol):
    def maps_view(self) -> list[tuple[int,Buffer]]: ...
    def project(self, positions: list[tuple[int,Coordinates]], strict: bool, checked: bool,
                seconds: float | None) -> list[tuple[int,Coordinates]]: ...


type NativeSelection = tuple[list[int], list[int], list[int]]


class NativeRegionContext(Protocol):
    def largest_patch(self, domain: int) -> list[int]: ...
    def mirror_selection(self, maps: tuple[tuple[int, Buffer], ...], mode: tuple[bool, ...]
                         ) -> tuple[NativeSelection, NativeSelection, NativeSelection, bool]: ...
    def material_patch(self, maps: 'NativeSourceMaps', slots: Buffer | None, slot_count: int,
                       seconds: float | None) -> NativeMaterialPatch:
        """A Patch to Material request in one call; `slots` are the mesh's face slots when
        the border slot is wanted. Python Code Only decides the same in `patch_material`."""
        ...
    def relax_outward(self, layers: int, move_boundary: bool,
                      maps: NativeSourceConstraints | tuple[tuple[int, Buffer], ...],
                      seconds: float | None) -> tuple[Buffer, Buffer]: ...
    def polygon(self, request: dict[str,object], select_mode: tuple[bool,bool,bool],
                maps: NativeSourceMaps, material_slots: Buffer | None,
                browser: 'NativeDensityBrowser | None', seconds: float | None
                ) -> 'NativePolygoned':
        """A Polygon request in one call (`polygon.polygon_request`): its outline, shape and
        the fill of the prepared phase."""
        ...
    def smooth_path(self, guide: tuple[tuple[int, ...], bool] | None, controls: int | None,
                    even: bool, maps: NativeSourceMaps | None, surrounding: int,
                    seconds: float | None) -> 'NativeSmoothedPath':
        """A Smooth Path request in one call (`open_path.native_smooth`): the selected path
        unless `guide` retains it, its Control Points and the fitted, repaired path."""
        ...
    def source_constraints(self, maps: NativeSourceMaps, seconds: float | None
                           ) -> NativeSourceConstraints: ...
    def geometric_constraints(self, axes: tuple[int,...], tolerance: float, seconds: float | None
                              ) -> NativeSourceConstraints: ...
    def refinish_fill(self, source: 'NativeRegionContext', layers: int, move_boundary: bool,
                      maps: NativeSourceMaps, tangent: bool, original_surface: bool,
                      refresh: bool, settle: bool, seconds: float | None,
                      retained: dict[str,object] | None
                      ) -> tuple[tuple[Moved,list[Coordinates] | None],'NativeFinish | None'] | None:
        """Relax the surroundings of this retained fill again, then, with `retained`
        (`batch_rebuild.retained_finish`), finish it as they now place it."""
        ...
    def finish_fill(self, source: 'NativeRegionContext', retained: dict[str,object],
                    seconds: float | None) -> 'NativeFinish':
        """Finish the retained fill this phase holds at its final positions."""
        ...
    def circle(self, request: dict[str,object], select_mode: tuple[bool,bool,bool],
               maps: NativeSourceMaps, material_slots: Buffer | None,
               browser: 'NativeDensityBrowser | None', seconds: float | None) -> NativeCircled:
        """A Circle request in one call (`exact_patch.circle_request`): its patch, then its
        coordinate shape, Concentric replacement, or Smooth preparation and fill."""
        ...
    def repositioned(self, mesh: 'NativeMesh') -> 'NativeRegionContext': ...
    def prepared(self, updates: list[tuple[int,Coordinates]], faces: Buffer,
                 vertex_mode: bool, edge_mode: bool
                 ) -> tuple['NativeRegionContext','NativeMesh',Buffer,list[Buffer]]: ...
    def fill(self, request: dict[str,object], select_mode: tuple[bool,bool,bool],
             maps: NativeSourceMaps, material_slots: Buffer | None,
             browser: 'NativeDensityBrowser | None', seconds: float | None) -> 'NativeFilled':
        """A fill request in one call: its route, then the stage it resolves to. `request`
        is the operator's request and status (`batch_rebuild.fill_request`). Python Code
        Only makes the same decisions in `batch_rebuild.rebuild`."""
        ...

# The stage outcomes of `NativeRegionContext.fill`, by route kind: a band fill, a band
# Density step, a band relaxation, a region relaxation and a disk fill. Each relaxation
# also returns the surrounding vertices that moved, a projection failure of the
# surroundings and any other refusal of the surroundings.
type NativeBandBrowsed = tuple[tuple[float,NativeBandFill] | None,bool,list[float],
                               list[tuple[str,int,str | None]],bool,float,bool,list['NativeCandidateRefusal']]
type NativeSurroundings = tuple[Moved,tuple[int,list[int],float] | None,BaseException | None]
type NativeBandRelaxation = tuple['NativeBandRelaxed',Moved,tuple[int,list[int],float] | None,BaseException | None]
type NativeRegionsRelaxation = tuple['NativeRegionsRelaxed',Moved,tuple[int,list[int],float] | None,
                                     BaseException | None]


class NativeFilled(Protocol):
    """A request's route and the outcome of its stage, or the exception that ended it.

    Without a route, `failure` ended route resolution. `unconstrained` is the plan of a
    refused request without its material borders, under Allow Material Boundary Changes.
    `density` is the Density factor the fill searched for and its unit face area when the
    request was measured against its surroundings; `finish` the finishing stage of the
    published fill. `repaired` holds the source vertices Repair Intersections moved and
    `unrepaired` the refusal that left the source as it was.
    """
    @property
    def route(self) -> 'NativeRoute | None': ...
    @property
    def band_relaxation(self) -> 'NativeBandRelaxation | None': ...
    @property
    def regions_relaxation(self) -> 'NativeRegionsRelaxation | None': ...
    @property
    def band_fill(self) -> 'NativeBandFill | None': ...
    @property
    def band_browsed(self) -> 'NativeBandBrowsed | None': ...
    @property
    def disk_fill(self) -> 'NativeDiskFilled | None': ...
    @property
    def failure(self) -> BaseException | None: ...
    @property
    def unconstrained(self) -> 'NativeFilled | None': ...
    @property
    def density(self) -> tuple[float,float,float] | None: ...
    @property
    def finish(self) -> 'NativeFinish | None': ...
    @property
    def repaired(self) -> list[tuple[int,tuple[float,float,float]]]: ...
    @property
    def unrepaired(self) -> BaseException | None: ...


type QualityRows = tuple[float,float,int,int,int,float,float,float,float,float,float]


class NativeEvidence(Protocol):
    """Scored candidate links retained by the Rust helper."""
    def include(self) -> None: ...


class NativeFinish(Protocol):
    """The finishing stage of a published fill (`region_finish.rs`).

    `moved` holds the positions Relax Interior gave it, already published with the fill;
    `relaxation` why Relax Interior was skipped and `relax_limited` whether it ran out of
    time. The surface fit measured after it, Density's reference and match, a refusal of
    the finished fill, a face spanning a protected mirror plane, and the result's quality
    with whether it replaces the operator's previous result follow.
    """
    @property
    def generation(self) -> NativeEvidence: ...
    @property
    def review(self) -> NativeEvidence: ...
    @property
    def moved(self) -> Moved: ...
    @property
    def relaxation(self) -> str | None: ...
    @property
    def relax_limited(self) -> bool: ...
    @property
    def surface_measured(self) -> bool: ...
    @property
    def surface_gap(self) -> tuple[float,float] | None: ...
    @property
    def density_reference(self) -> tuple[float,float,float] | None: ...
    @property
    def density_match(self) -> tuple[float,float] | None: ...
    @property
    def refusal(self) -> str | None: ...
    @property
    def plane(self) -> str | None: ...
    @property
    def surface_cost(self) -> float: ...
    @property
    def quality(self) -> tuple[QualityRows,float | None] | None: ...
    @property
    def improves(self) -> bool: ...


class NativeRoute(Protocol):
    """The resolved route: `kind` is BAND, DISK, RELAX or ROUTED.

    `goal` is a decided surface goal with its status (goal, empty hole, included and
    repaired face counts, Original Surface disabled, folded source, Dome disabled), and
    `refusal` the goal's refusal, raised once that status is reported.
    """
    @property
    def kind(self) -> str: ...
    @property
    def bands(self) -> list[tuple[list[list[int]],list[int]]]: ...
    @property
    def reflected(self) -> list[tuple[int,list[tuple[int,int]]]]: ...
    @property
    def selected_bands(self) -> list[list[int]]: ...
    @property
    def regions(self) -> list[tuple[list[int],list[int]]]: ...
    @property
    def images(self) -> list[tuple[list[int],list[int],int,bool]]: ...
    @property
    def hidden_join(self) -> bool: ...
    @property
    def cleansed(self) -> tuple[int,int] | None: ...
    @property
    def count(self) -> int: ...
    @property
    def drop_materials(self) -> bool: ...
    @property
    def goal(self) -> tuple[str,bool,int,int,bool,bool,bool] | None: ...
    @property
    def refusal(self) -> ValueError | None: ...


class NativeRegionsRelaxed(Protocol):
    missed: int
    outside: int
    started: bool
    conformed: int
    def positions(self) -> list[tuple[int,Coordinates]]: ...


class NativePolygonInput(Protocol):
    """A Polygon's routed outline, retained across Adjust Last Operation."""
    def corners(self) -> list[int]: ...


class NativePolygonShape(Protocol):
    """A Polygon's shaped sides and exterior repair; a Relax publishes its positions."""
    def faces_view(self) -> Buffer: ...
    missed: int
    outside: int
    started: bool
    def positions(self) -> list[tuple[int,Coordinates]]: ...


class NativePolygoned(Protocol):
    """A Polygon request's outline, shape and fill (`region_polygon.rs`).

    `failure` ended the stage `stage` names. The fill is `filled`, planned on the prepared
    phase `prepared` (context, mesh, positions and flags) with `prepared_maps` bound to it.
    """
    @property
    def outline(self) -> NativePolygonInput | None: ...
    @property
    def shape(self) -> NativePolygonShape | None: ...
    @property
    def stage(self) -> str: ...
    @property
    def failure(self) -> BaseException | None: ...
    @property
    def prepared(self) -> 'tuple[NativeRegionContext,NativeMesh,Buffer,list[Buffer]] | None': ...
    @property
    def prepared_maps(self) -> 'NativeSourceConstraints | None': ...
    @property
    def filled(self) -> 'NativeFilled | None': ...


class NativeSmoothedPath(Protocol):
    """A Smooth Path request's path and fit (`region_path.rs`). `chain` is the guide and
    `boundary` whether it borders selected faces; `controls` the Control Points the fit
    started from and `limit` the note when the request was clamped. The fit is `finished`,
    with `used` the Control Points a retry settled on; `failure` ended the stage `stage`."""
    @property
    def chain(self) -> list[int]: ...
    @property
    def boundary(self) -> bool: ...
    @property
    def controls(self) -> int: ...
    @property
    def limit(self) -> str: ...
    @property
    def finished(self) -> 'NativePathFinished | None': ...
    @property
    def used(self) -> int | None: ...
    @property
    def stage(self) -> str: ...
    @property
    def failure(self) -> BaseException | None: ...


class NativePathFinished(Protocol):
    def checked(self, seconds: float | None
                ) -> tuple[list[tuple[int,Coordinates]], list[int]]: ...
    chain: list[int]
    damaged: bool
    worst: float
    smoothing_folded: bool
    def positions(self) -> list[tuple[int,Coordinates]]: ...
    def smoothing_error(self) -> ValueError | TimeoutError | None: ...


class NativeCircleFinished(Protocol):
    missed: int
    outside: int
    started: bool
    def source_record(self) -> tuple[list[int],list[int],list[int],list[int],
                                      list[tuple[int,int]]] | None: ...
    def base(self) -> NativeExpansion: ...
    def layout(self) -> NativeExpansion: ...
    def copies(self) -> list[NativeCircleCopy]: ...
    def initial(self) -> Moved: ...
    def phase(self) -> NativeComposition: ...
    @property
    def seed(self) -> tuple[int,int,int]: ...
    @property
    def triangles(self) -> int: ...


type NativeRegionImage = tuple[list[int], list[int], int, bool]
type NativeRecoveryCandidate = tuple[list[int], list[int], int, int, list[NativeRegionImage]]


type NativeConformedRim = tuple[tuple[tuple[NativeRegionContext,NativeMesh,Buffer,list[Buffer]],
                                      NativeSourceConstraints] | None, NativeRimPhase]
type NativeRecoveryRecord = tuple[list[int],list[int],list[int],list[int],list[tuple[int,int]],
                                  NativeExpansion,NativeExpansion | None,bool]
# The rim, the composed phase, moved surroundings, the records, the footprint (added,
# preserved, included, repaired, original disabled, folded), the fit (missed, outside,
# projection fraction, started, coarseness, limited, alternate, flat, unrelaxed, inset rings) and the
# Density sizes and counts.
type NativeRecoveryWinner = tuple[NativeConformedRim,NativeComposition,Moved,list[NativeRecoveryRecord],
    tuple[int,int,int,int,bool,bool],tuple[int,int,float,bool,int | None,bool,bool,bool,bool,int | None,tuple[float,float] | None,bool],
    tuple[tuple[float,float],tuple[float,float],int,int,int] | None]


# One finished fill search: the winner, whether it was time-limited, the trials assessed,
# the selected border's refusal, each layout family tried with the face count of the ones
# that fitted, a mixed-material fill's face slots and coarseness levels, and the refusals.
type NativeCandidateRefusal = tuple[str,str,BaseException,tuple[float,float] | None]
type NativeSolved = tuple[NativeRecoveryWinner | None,bool,int,BaseException | None,
                          list[tuple[str,int | None]],tuple[list[int],list[int]] | None,
                          list[NativeCandidateRefusal]]
# One Denser or Looser step: the chosen target with its finished search, whether the walk
# reached a known station, the targets tried, the refusals met, whether a trial was
# time-limited, the density bound the trials established, whether the budget expired
# before a stop was found, and the candidates refused.
type NativeBrowsed = tuple[tuple[float,NativeSolved] | None,bool,list[float],
                           list[tuple[str,int,str | None]],bool,float,bool,list[NativeCandidateRefusal]]
# A disk fill: the images it was planned from, the whole-region selection it was planned
# on when that differs from the user's, the unselected faces its regions took in with
# their count, whether border changes were searched, and its outcome: the search, the
# Density step, or the stage and exception that ended it.
type NativeDiskFilled = tuple[list[NativeRegionImage],
                              tuple['NativeRegionContext','NativeMesh',Buffer,list[Buffer]] | None,
                              tuple[int,int] | None,bool,NativeSolved | None,NativeBrowsed | None,
                              tuple[str,BaseException] | None]

class NativeMesh(Protocol):
    """Owned input buffers and lazily constructed incidence in source edge order."""
    def local_mirror_pairs(self, mapping: Buffer, candidates: list[int],
                           seconds: float | None) -> list[int]: ...
    def __init__(self, positions: Buffer, edges: Buffer, offsets: Buffer, corners: Buffer,
                 corner_edges: Buffer) -> None: ...
    def with_updates(self, updates: list[tuple[int,Coordinates]]) -> tuple['NativeMesh',Buffer]: ...
    def region_context(self, flags: list[Buffer], seconds: float | None) -> NativeRegionContext: ...


@dataclass(frozen=True)
class NativeRepairFailure:
    layers: int
    worst: float
    kind: str
    junctions: tuple[int, ...]
    limit: float
    owner: NativeRepairPlan


@dataclass(frozen=True)
class NativeFailure:
    symmetry: bool
    vertices: tuple[int, ...] | None
    source_reflection_vertex: int | None
    constraint_rows: tuple[int, ...] | None
    projection_failure: tuple[int, tuple[int, ...], float] | None
    projection_status: tuple[int, int] | None
    projection_started: bool
    symmetry_mismatch: bool
    reflection_source: int | None
    path_fit: bool
    spline_fit: bool
    conformed: int
    region_number: int | None
    reasons: int  # `geometry_core.Reason` bits
    repair: NativeRepairFailure | None
    # Why a face the constraints damage fails its check, worded by Rust.
    constraint_face: str | None
    # Whether an invalid fixed face is inside the patch, and why it fails.
    pinned_face: tuple[bool, str] | None
    band_steps: tuple[NativeBandStep, ...] | None
    repair_phase: tuple[NativeComposition, set[int]] | None
    diagnostic: str | None = None


class NativeFailureDetails(Protocol):
    """The engine's `Failure` payload (native/src/errors.rs), whose setters fix every shape."""
    @property
    def symmetry(self) -> bool: ...
    @property
    def symmetry_mismatch(self) -> bool: ...
    @property
    def projection_started(self) -> bool: ...
    @property
    def path_fit(self) -> bool: ...
    @property
    def spline_fit(self) -> bool: ...
    @property
    def conformed(self) -> int: ...
    @property
    def source_reflection_vertex(self) -> int | None: ...
    @property
    def reflection_source(self) -> int | None: ...
    @property
    def region_number(self) -> int | None: ...
    @property
    def projection_status(self) -> tuple[int, int] | None: ...
    @property
    def reasons(self) -> int: ...
    @property
    def diagnostic(self) -> str | None: ...
    @property
    def vertices(self) -> Sequence[int] | None: ...
    @property
    def constraint_rows(self) -> Sequence[int] | None: ...
    @property
    def projection_failure(self) -> tuple[int, Sequence[int], float] | None: ...
    @property
    def repair_outcome(self) -> tuple[int, float, str, Sequence[int], float] | None: ...
    @property
    def repair_owner(self) -> NativeRepairPlan | None: ...
    @property
    def constraint_face(self) -> str | None: ...
    @property
    def pinned_face(self) -> tuple[bool, str] | None: ...
    @property
    def band_steps(self) -> Sequence[tuple[float, str | None]] | None: ...
    @property
    def repair_phase(self) -> tuple[NativeComposition, set[int]] | None: ...


NO_FAILURE = NativeFailure(False, None, None, None, None, None, False, False, None, False,
                           False, 0, None, 0, None, None, None, None, None)


def failure_details(error: BaseException) -> NativeFailure:
    """What the engine recorded about a failure it raised; defaults for any other exception."""
    details = None if engine is None else engine.failure_details(error)
    if details is None:
        return NO_FAILURE

    outcome, owner = details.repair_outcome, details.repair_owner
    repair = (None if outcome is None or owner is None else NativeRepairFailure(
        outcome[0], outcome[1], outcome[2], tuple(outcome[3]), outcome[4], owner))
    projection = details.projection_failure
    pinned, steps = details.pinned_face, details.band_steps
    return NativeFailure(
        symmetry=details.symmetry,
        vertices=None if details.vertices is None else tuple(details.vertices),
        source_reflection_vertex=details.source_reflection_vertex,
        constraint_rows=(None if details.constraint_rows is None
                         else tuple(details.constraint_rows)),
        projection_failure=(None if projection is None
                            else (projection[0], tuple(projection[1]), projection[2])),
        projection_status=details.projection_status,
        projection_started=details.projection_started,
        symmetry_mismatch=details.symmetry_mismatch,
        reflection_source=details.reflection_source, path_fit=details.path_fit,
        spline_fit=details.spline_fit, conformed=details.conformed,
        region_number=details.region_number, reasons=details.reasons, repair=repair,
        constraint_face=details.constraint_face,
        pinned_face=None if pinned is None else (pinned[0], pinned[1]),
        band_steps=None if steps is None else tuple((step, failed) for step, failed in steps),
        repair_phase=details.repair_phase, diagnostic=details.diagnostic)

class NativeSolveError(ValueError):
    """The extension's numerical failure; only the extension raises it."""
    job_id: int | None = None  # The failed queue admission; None outside a queue.


# The exported interface this code expects. Raise it here and in `native/src/lib.rs`
# whenever an exported function, class method or their arguments change, so a deployed
# engine built from older source is refused at load instead of failing inside an operation.
INTERFACE = 149


class NativeDigest(Protocol):
    def update(self, data: bytes, /) -> None: ...
    def digest(self) -> bytes: ...


class NativeDensityBrowser(Protocol):
    """Density history a fill request carries between its Denser and Looser steps."""


@runtime_checkable
class Engine(Protocol):
    """The functions the native `_analysis` extension exports; see `provides_engine`."""
    __file__: str
    INTERFACE: int
    def set_fill_elapsed(self, elapsed: float | None, first_valid: bool = False) -> None: ...
    def fill_origins(self, layouts: list['NativeExpansion']) -> list[str]: ...
    def Digest(self, data: bytes = b'', /) -> NativeDigest: ...
    def failure_details(self, error: BaseException) -> NativeFailureDetails | None: ...
    def allocation_snapshot(self, reset_peak: bool = False
                            ) -> tuple[int,int,int,int,int,int] | None: ...
    SolveError: type[NativeSolveError]
    EngineError: type[ValueError]
    IndexBuffer: type[Buffer]
    MeshBuffer: type[Buffer]
    # Rust's mirror-match tolerance; reflection_checks requires symmetry.MIRROR_DISTANCE to equal it.
    MIRROR_DISTANCE: float
    ReflectionError: type[ValueError]
    def DensityBrowser(self) -> NativeDensityBrowser: ...
    def mesh_reflection_maps(self, mesh: NativeMesh, masks: tuple[int,...], tolerance: float,
                            seconds: float | None) -> list[bytes | None]: ...
    MeshInput: type[NativeMesh]
    RegionContext: type[NativeRegionContext]
    RepairPlan: type[NativeRepairPlan]
    def nearest_rows(self, source: Buffer, queries: Buffer) -> list[int]: ...
    def attribute_samples(self, points: Buffer, offsets: Buffer, corners: Buffer, queries: Buffer,
                          preferred: Buffer, selected: list[int] | None
                          ) -> tuple[list[int], list[Coordinates]]: ...
    def matching_faces(self, donors: Buffer, donor_offsets: Buffer, points: Buffer,
                       offsets: Buffer, rows: Buffer) -> list[bool]: ...


    def start_candidates(self) -> None: ...
    def discard_candidates(self) -> None: ...
    def finish_candidates(self,first: str,first_decisions: str,offset: int) -> Archive: ...
    def set_surface_fit(self,target: float,weight: float) -> tuple[float,float]: ...
    def free_face_set(self, values: Buffer) -> int | None: ...


def is_class(value: object) -> TypeIs[type[object]]:
    return isinstance(value, type)


def exception_type(value: object) -> TypeIs[type[ValueError]]:
    return isinstance(value, type) and issubclass(value, ValueError)


def provides_engine(module: object) -> TypeIs[Engine]:
    """Whether a loaded extension module is the engine this code was written against.

    The versioned import path is chosen at run time, so no static stub can describe the
    module. The runtime-checkable protocol requires every member `Engine` declares, so
    the check cannot drift from the declarations; `INTERFACE` covers what presence
    cannot show, such as signatures and the methods of the exported classes.
    """
    return (isinstance(module, Engine) and module.INTERFACE == INTERFACE
            and exception_type(module.SolveError) and exception_type(module.EngineError)
            and exception_type(module.ReflectionError)
            and not issubclass(module.EngineError, module.SolveError)
            and is_class(module.IndexBuffer) and is_class(module.MeshBuffer)
            and isinstance(module.MIRROR_DISTANCE, float))

def load(root: Path | None = None) -> Engine | None:
    root = Path(__file__).parent / 'native' if root is None else root
    active = root / 'active.txt'
    try:
        version = active.read_text(encoding='ascii').strip(' \t\r\n\v\f')
    except FileNotFoundError:
        return None
    if len(version) != 64 or any(c not in '0123456789abcdef' for c in version):
        raise ValueError('Invalid Topopatch native build identifier')
    path = root / 'deployed' / version
    loaded = import_module(f'.native.deployed.{version}._analysis', __package__)
    if not provides_engine(loaded):
        raise ImportError(f'Incomplete Topopatch native interface: {path}')
    return loaded


def startup(root: Path | None = None) -> tuple[Engine | None,str]:
    """Keep Blender registration available when an optional Rust deployment is broken."""
    try:
        return load(root),''
    except (ImportError,OSError,ValueError) as error:
        return None,str(error) or type(error).__name__


engine, load_error = startup()

# Verification can force the reference without replacing the implementation;
# `preferences.configure` applies the Python Code Only toggle here before each operation.
enabled = True


def allow_native(allowed: bool) -> None:
    global enabled
    enabled = allowed


def installed() -> bool:
    return engine is not None


def using_native() -> bool:
    return enabled and installed()


def current_engine() -> Engine | None:
    return engine


def deployed_binary() -> Path | None:
    """The binary loaded by this process, even after another process deploys a build."""
    return None if engine is None else Path(engine.__file__)
