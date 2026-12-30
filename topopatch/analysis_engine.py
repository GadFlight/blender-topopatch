# SPDX-License-Identifier: CC0-1.0
"""Optional Rust diffusion, topology and screening over captured numerical inputs."""
from collections.abc import Buffer, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from importlib import import_module
from pathlib import Path
from typing import Protocol, TypeIs, runtime_checkable
from .candidate_audit import Archive


type Edge = tuple[int, int]
type Coordinates = tuple[float, float, float]
type NativeSourceMaps = Sequence[NativeAxisRows] | NativeSourceConstraints

class NativeComposition(Protocol):
    """A composed phase: its mesh as named buffers, its visibility and selection columns by
    attribute name, the row maps to its source (-1 where a row has none) and the rows each
    edit created."""
    @property
    def context(self) -> 'NativeRegionContext': ...
    @property
    def mesh(self) -> 'NativeMesh': ...
    @property
    def positions(self) -> Buffer: ...
    @property
    def edges(self) -> Buffer: ...
    @property
    def face_offsets(self) -> Buffer: ...
    @property
    def corner_vertices(self) -> Buffer: ...
    @property
    def corner_edges(self) -> Buffer: ...
    @property
    def flags(self) -> dict[str, Buffer]: ...
    @property
    def originals(self) -> Buffer: ...
    @property
    def vertex_rows(self) -> Buffer: ...
    @property
    def face_rows(self) -> Buffer: ...
    @property
    def created_vertices(self) -> list[list[int]]: ...
    @property
    def created_faces(self) -> list[list[int]]: ...
class NativeAttributeSamples(Protocol):
    """Each query's donor face and the closest position on it."""
    @property
    def faces(self) -> list[int]: ...
    @property
    def points(self) -> list[Coordinates]: ...

class NativeExpansion(Protocol):
    @property
    def valid(self) -> bool: ...
    @property
    def triangle_count(self) -> int: ...
    def geometry(self, index: int = 0) -> 'NativeExpansionGeometry': ...
class NativeExpansionGeometry(Protocol):
    """A layout's points and faces (`work_queue.rs` `ExpansionGeometry`)."""
    @property
    def points(self) -> list[list[float]]: ...
    @property
    def faces(self) -> list[list[int]]: ...


type CoordinateRows = Sequence[Sequence[float]]
class NativePosition(Protocol):
    """A vertex and the position it has or should take."""
    @property
    def vertex(self) -> int: ...
    @property
    def point(self) -> Coordinates: ...


type Moved = list[NativePosition]


def position_map(positions: Iterable[NativePosition]) -> dict[int, Coordinates]:
    """Each vertex's point, the later of two entries winning."""
    return {p.vertex: p.point for p in positions}


class ProjectionKind(StrEnum):
    """Why an orbit projection failed (`orbits.rs` `FailureKind`)."""
    STRICT_MISMATCH = 'STRICT_MISMATCH'
    HIDDEN_MOVED = 'HIDDEN_MOVED'
    OPEN_RIM_MOVED = 'OPEN_RIM_MOVED'


class NativeProjectionFailure(Protocol):
    """A failed orbit projection (`orbits.rs` `Failure`)."""
    @property
    def kind(self) -> str: ...
    @property
    def rows(self) -> Sequence[int]: ...
    @property
    def distance(self) -> float: ...


@dataclass(frozen=True, slots=True)
class ProjectionFailure:
    """A failed orbit projection: why, the orbit's vertices and the distance behind it."""
    kind: ProjectionKind
    rows: tuple[int, ...]
    distance: float

    @classmethod
    def from_native(cls, native: NativeProjectionFailure) -> 'ProjectionFailure':
        return cls(ProjectionKind(native.kind), tuple(native.rows), native.distance)


class NativeRepairPlan(Protocol):
    def reflection_failure(self) -> NativeProjectionFailure | None: ...
    def geometry(self) -> Moved: ...
    def failed_face(self) -> str | None:
        """Why the face a failed repair left invalid fails its check, worded by Rust."""
        ...


class NativeCircleCoordinates(Protocol):
    layers: int
    worst: float
    missed: int
    outside: int
    started: bool
    relaxation_notes: list[str]
    relaxation_limited: bool
    area_change: float
    def positions(self) -> Moved: ...


class NativeCirclePatch(Protocol):
    center: Coordinates
    area: float
    seed: int
    ring: list[int]
    faces: list[int]
    def targets(self) -> list[Coordinates]: ...


class NativeCircled(Protocol):
    """A Circle request's patch and the outcome of its stage (`region_circle.rs`).

    `failure` ended the stage `stage` names; Python raises it where it reports that stage.
    A coordinate Circle's shape is `coordinates`. A fill request's `coordinates` moved the
    surface onto the circle, `prepared` is the prepared phase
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
    def prepared(self) -> 'NativeRegionContext | None': ...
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


class NativeBandStep(Protocol):
    """A band relaxation step and the reason, worded by Rust, of the face that refused it
    (`errors.rs` `BandStep`); no reason when the relaxed band folds."""
    @property
    def fraction(self) -> float: ...
    @property
    def refusal(self) -> str | None: ...


@dataclass(frozen=True, slots=True)
class BandStep:
    fraction: float
    refusal: str | None

    @classmethod
    def from_native(cls, native: NativeBandStep) -> 'BandStep':
        return cls(native.fraction, native.refusal)


class NativeProjectionMisses(Protocol):
    """Projected points that missed the source and that landed outside it."""
    @property
    def missed(self) -> int: ...
    @property
    def outside(self) -> int: ...


@dataclass(frozen=True, slots=True)
class ProjectionMisses:
    missed: int
    outside: int

    @classmethod
    def from_native(cls, native: NativeProjectionMisses) -> 'ProjectionMisses':
        return cls(native.missed, native.outside)


class NativePinnedFace(Protocol):
    """An invalid fixed face: whether it is inside the patch and why its check fails."""
    @property
    def inside(self) -> bool: ...
    @property
    def reason(self) -> str: ...


@dataclass(frozen=True, slots=True)
class PinnedFace:
    inside: bool
    reason: str

    @classmethod
    def from_native(cls, native: NativePinnedFace) -> 'PinnedFace':
        return cls(native.inside, native.reason)


class NativeFaceSizes(Protocol):
    @property
    def median(self) -> float: ...
    @property
    def tail(self) -> float: ...


class NativeSizeChange(Protocol):
    @property
    def before(self) -> NativeFaceSizes: ...
    @property
    def after(self) -> NativeFaceSizes: ...


class NativeFaceCounts(Protocol):
    @property
    def original(self) -> int: ...
    @property
    def made(self) -> int: ...


class NativePhysicalFit(Protocol):
    @property
    def ratio(self) -> float: ...
    @property
    def error(self) -> float: ...


class NativeDensityReference(Protocol):
    @property
    def scale(self) -> float: ...
    @property
    def target(self) -> float: ...
    @property
    def area(self) -> float: ...


class NativeComposedFit(Protocol):
    """A measured surface fit (`row_source.rs` `ComposedFit`)."""
    @property
    def gap(self) -> float: ...
    @property
    def target(self) -> float: ...
    @property
    def source_gap(self) -> float: ...
    @property
    def folded(self) -> bool: ...


class NativeSurfaceFit(Protocol):
    """What the Rust helper knows about a fill's surface fit (`disk_input.rs` `SurfaceFit`):
    its measurement, or none when it went unmeasured."""
    @property
    def measured(self) -> NativeComposedFit | None: ...



class NativeBandChoices(Protocol):
    """The fitted Concentric row count, joined face slots and row spacing of a band fill."""
    @property
    def rows(self) -> int | None: ...
    @property
    def slots(self) -> list[int] | None: ...
    @property
    def spacing(self) -> int: ...


class NativeBandFill(Protocol):
    """A finished band (`recovery_disk.rs` `BandFill`)."""
    @property
    def composition(self) -> NativeComposition: ...
    @property
    def moved(self) -> Moved: ...
    @property
    def records(self) -> list['NativeRecoveryRecord']: ...
    @property
    def sizes(self) -> NativeSizeChange | None: ...
    @property
    def limited(self) -> bool: ...
    @property
    def choices(self) -> NativeBandChoices: ...
    @property
    def surface(self) -> NativeSurfaceFit: ...


class NativeBandRelaxed(Protocol):
    faces: list[int]
    rim: list[int]
    missed: int
    fraction: float
    started: bool
    steps: list[NativeBandStep]
    def positions(self) -> Moved: ...


class NativeAxisRows(Protocol):
    """One mirror axis (0, 1 or 2) with each source vertex's int32 partner row."""
    @property
    def axis(self) -> int: ...
    @property
    def rows(self) -> Buffer: ...


class NativeSourceConstraints(Protocol):
    def maps_view(self) -> list[NativeAxisRows]: ...
    def project(self, positions: Sequence[NativePosition], strict: bool, checked: bool,
                seconds: float | None) -> Moved: ...


class NativeSelectMode(Protocol):
    """Which domains the user selects in (`batch_data.SelectMode`)."""
    @property
    def vertices(self) -> bool: ...
    @property
    def edges(self) -> bool: ...
    @property
    def faces(self) -> bool: ...


class NativeSelection(Protocol):
    @property
    def vertices(self) -> list[int]: ...
    @property
    def edges(self) -> list[int]: ...
    @property
    def faces(self) -> list[int]: ...


class NativeMirrorPlan(Protocol):
    @property
    def complete(self) -> NativeSelection: ...
    @property
    def positive(self) -> NativeSelection: ...
    @property
    def negative(self) -> NativeSelection: ...
    @property
    def symmetric(self) -> bool: ...


class NativeRegionContext(Protocol):
    """Source flags and incidence; a prepared phase also carries its moved mesh."""
    @property
    def mesh(self) -> 'NativeMesh': ...
    @property
    def positions(self) -> Buffer: ...
    @property
    def flags(self) -> dict[str, Buffer]: ...
    def largest_patch(self, domain: str) -> list[int]: ...
    def largest_region(self) -> list[int]: ...
    def hole_rims(self, maps: 'NativeSourceMaps', cleanse: bool, polygon: bool,
                  seconds: float | None) -> list[list[int]]: ...
    def stray_faces(self, maps: 'NativeSourceMaps', polygon: bool, seconds: float | None) -> list[int]: ...
    def mirror_selection(self, maps: Sequence[NativeAxisRows], mode: 'NativeSelectMode'
                         ) -> 'NativeMirrorPlan': ...
    def material_patch(self, maps: 'NativeSourceMaps', slots: Buffer | None, slot_count: int,
                       seconds: float | None) -> NativeMaterialPatch:
        """A Patch to Material request in one call; `slots` are the mesh's face slots when
        the border slot is wanted. Python Code Only decides the same in `patch_material`."""
        ...
    def relax_outward(self, layers: int, move_boundary: bool,
                      maps: NativeSourceMaps,
                      seconds: float | None) -> 'NativeOutwardMoves': ...
    def polygon(self, request: dict[str,object], select_mode: 'NativeSelectMode',
                maps: NativeSourceMaps, material_slots: Buffer | None,
                browser: 'NativeDensityBrowser | None', seconds: float | None
                ) -> 'NativePolygoned':
        """A Polygon request in one call (`polygon.polygon_request`): its outline, shape and
        the fill of the prepared phase."""
        ...
    def smooth_path(self, guide: 'NativePathGuide | None', controls: int | None,
                    even: bool, maps: NativeSourceMaps | None, surrounding: int,
                    seconds: float | None) -> 'NativeSmoothedPath':
        """A Smooth Path request in one call (`open_path.native_smooth`): the selected path
        unless `guide` retains it, its Control Points and the fitted, repaired path."""
        ...
    def source_constraints(self, maps: NativeSourceMaps, seconds: float | None
                           ) -> NativeSourceConstraints: ...
    def restore_symmetry(self, maps: NativeSourceMaps, seconds: float | None
                         ) -> NativeSourceConstraints | None: ...
    def geometric_constraints(self, axes: tuple[int,...], tolerance: float, seconds: float | None
                              ) -> NativeSourceConstraints: ...
    def refinish_fill(self, source: 'NativeRegionContext', layers: int, move_boundary: bool,
                      maps: NativeSourceMaps, tangent: bool,
                      seconds: float | None,
                      retained: dict[str,object] | None
                      ) -> 'NativeRefinish | None':
        """Relax the surroundings of this retained fill again, then, with `retained`
        (`batch_rebuild.retained_finish`), finish it as they now place it."""
        ...
    def finish_fill(self, source: 'NativeRegionContext', retained: dict[str,object],
                    seconds: float | None) -> 'NativeFinish':
        """Finish the retained fill this phase holds at its final positions."""
        ...
    def circle(self, request: dict[str,object], select_mode: 'NativeSelectMode',
               maps: NativeSourceMaps, material_slots: Buffer | None,
               browser: 'NativeDensityBrowser | None', seconds: float | None) -> NativeCircled:
        """A Circle request in one call (`exact_patch.circle_request`): its patch, then its
        coordinate shape, or its surface moved onto the circle and filled."""
        ...
    def repositioned(self, mesh: 'NativeMesh') -> 'NativeRegionContext': ...
    def prepared(self, updates: Sequence[NativePosition], faces: Buffer,
                 vertex_mode: bool, edge_mode: bool) -> 'NativeRegionContext': ...
    def fill(self, request: dict[str,object], select_mode: 'NativeSelectMode',
             maps: NativeSourceMaps, material_slots: Buffer | None,
             browser: 'NativeDensityBrowser | None', seconds: float | None) -> 'NativeFilled':
        """A fill request in one call: its route, then the stage it resolves to. `request`
        is the operator's request and status (`batch_rebuild.fill_request`). Python Code
        Only makes the same decisions in `batch_rebuild.rebuild`."""
        ...

class NativeRelaxation[R](Protocol):
    """A relaxation with its surroundings (`region_relax.rs` `Completed`): the surrounding
    vertices that moved, a projection failure of the surroundings and any other refusal
    of them."""
    @property
    def relaxed(self) -> R: ...
    @property
    def moved(self) -> Moved: ...
    @property
    def failure(self) -> NativeProjectionFailure | None: ...
    @property
    def refusal(self) -> BaseException | None: ...


class NativeSearchedDensity(Protocol):
    """The Density a measured request searched for: its face-count target, the unit face
    area and the conversion from count ratios to displayed Density."""
    @property
    def target(self) -> float: ...
    @property
    def unit_area(self) -> float: ...
    @property
    def scale(self) -> float: ...


class NativeFilled(Protocol):
    """A request's route and the outcome of its stage, or the exception that ended it.

    Without a route, `failure` ended route resolution. `unconstrained` is the plan of a
    refused request without its material borders, under Allow Material Boundary Changes.
    `density` is the Density factor the fill searched for and its unit face area when the
    request was measured against its surroundings; `finish` the finishing stage of the
    published fill. `shaped` holds where a Flat or Dome goal put source vertices and
    `shaped_source` the source it left, which the fill was planned on; `repaired` the crossing source vertices moved apart and
    `unrepaired` the refusal that left the source as it was.
    """
    @property
    def route(self) -> 'NativeRoute | None': ...
    @property
    def band_relaxation(self) -> 'NativeRelaxation[NativeBandRelaxed] | None': ...
    @property
    def regions_relaxation(self) -> 'NativeRelaxation[NativeRegionsRelaxed] | None': ...
    @property
    def band_fill(self) -> NativeBandFill | None: ...
    @property
    def band_browsed(self) -> 'NativeDensityStep[NativeBandFill] | None': ...
    @property
    def disk_fill(self) -> 'NativeDiskFill | None': ...
    @property
    def failure(self) -> BaseException | None: ...
    @property
    def unconstrained(self) -> 'NativeFilled | None': ...
    @property
    def density(self) -> NativeSearchedDensity | None: ...
    @property
    def finish(self) -> 'NativeFinish | None': ...
    @property
    def repaired(self) -> Moved: ...
    @property
    def shaped(self) -> Moved: ...
    @property
    def shaped_source(self) -> NativeRegionContext | None: ...
    @property
    def unrepaired(self) -> BaseException | None: ...


class NativeEvidence(Protocol):
    """Scored candidate links retained by the Rust helper."""
    def include(self) -> None: ...


class NativeRefinish(Protocol):
    """A retained fill's surroundings relaxed again: the moved vertices, and
    the new finish when it was finished again."""
    @property
    def moved(self) -> Moved: ...
    @property
    def finish(self) -> 'NativeFinish | None': ...
class NativeFinish(Protocol):
    """The finishing stage of a published fill (`region_finish.rs`).

    `moved` holds the positions Relax Interior and the fold repair gave it, already published
    with the fill; `relaxation` why Relax Interior moved nothing and `unfolded` how many
    vertices moved to remove a sharp fold. The surface fit of the published fill, Density's
    reference and match, a refusal of the finished fill (with `fold_vertices`, the source vertices nearest a refused fold), a face
    spanning a protected mirror plane, and the result's quality with whether it replaces the
    operator's previous result follow.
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
    def unfolded(self) -> int: ...
    @property
    def surface(self) -> NativeSurfaceFit: ...
    @property
    def density_reference(self) -> NativeDensityReference | None: ...
    @property
    def density_match(self) -> NativePhysicalFit | None: ...
    @property
    def refusal(self) -> str | None: ...
    @property
    def fold_vertices(self) -> list[int]: ...
    @property
    def plane(self) -> str | None: ...
    @property
    def quality(self) -> 'NativeQuality | None': ...
    @property
    def cost(self) -> float | None: ...
    @property
    def excess(self) -> float: ...
    @property
    def improves(self) -> bool: ...


class NativeOutwardMoves(Protocol):
    """The vertices Relax Outward moved: their rows and their new positions, as buffers."""
    @property
    def rows(self) -> Buffer: ...
    @property
    def positions(self) -> Buffer: ...


class NativeQuality(Protocol):
    """A completed fill's measured quality (`result_quality.rs` `Quality`)."""
    @property
    def worst_cell(self) -> float: ...
    @property
    def considered(self) -> int: ...
    @property
    def exits(self) -> int: ...
    @property
    def helical(self) -> int: ...
    @property
    def poles(self) -> int: ...
    @property
    def mean_cell(self) -> float: ...
    @property
    def path_cost(self) -> float: ...
    @property
    def shape_cost(self) -> float: ...
    @property
    def faces(self) -> int: ...
    @property
    def spread(self) -> float: ...


class NativeBand(Protocol):
    @property
    def rims(self) -> list[list[int]]: ...
    @property
    def faces(self) -> list[int]: ...


class NativeReflectedRim(Protocol):
    """A reflected copy of a band rim: its axes mask and each rim vertex's image."""
    @property
    def mask(self) -> int: ...
    @property
    def images(self) -> dict[int,int]: ...


class NativeRegion(Protocol):
    @property
    def ring(self) -> list[int]: ...
    @property
    def faces(self) -> list[int]: ...


class NativeCleansed(Protocol):
    @property
    def included(self) -> int: ...
    @property
    def repaired(self) -> int: ...


class NativeSourceFacts(Protocol):
    """The faces a relaxation takes in beside the selection, and those it relaxes."""
    @property
    def included(self) -> int: ...
    @property
    def repaired(self) -> int: ...


class NativeRoute(Protocol):
    """The resolved route: `kind` is BAND, DISK, RELAX or ROUTED.

    `source` counts the faces of a relaxation, and `refusal` is why it cannot follow them,
    raised once those are reported.
    """
    @property
    def kind(self) -> str: ...
    @property
    def bands(self) -> list['NativeBand']: ...
    @property
    def reflected(self) -> list['NativeReflectedRim']: ...
    @property
    def selected_bands(self) -> list[list[int]]: ...
    @property
    def regions(self) -> list['NativeRegion']: ...
    @property
    def images(self) -> list['NativeRegionImage']: ...
    @property
    def hidden_join(self) -> bool: ...
    @property
    def cleansed(self) -> 'NativeCleansed | None': ...
    @property
    def count(self) -> int: ...
    @property
    def source(self) -> 'NativeSourceFacts | None': ...
    @property
    def refusal(self) -> ValueError | None: ...


class NativeRegionsRelaxed(Protocol):
    conformed: int
    def positions(self) -> Moved: ...


class NativePolygonInput(Protocol):
    """A Polygon's routed outline, retained across Adjust Last Operation."""
    def corners(self) -> list[int]: ...


class NativePolygonShape(Protocol):
    """A Polygon's shaped sides and exterior repair; a Relax publishes its positions."""
    def faces_view(self) -> Buffer: ...
    missed: int
    outside: int
    started: bool
    def positions(self) -> Moved: ...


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
    def prepared(self) -> 'NativeRegionContext | None': ...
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


class NativeCheckedPath(Protocol):
    """A fitted path checked for publication: projected positions and its original edges."""
    @property
    def positions(self) -> Moved: ...
    @property
    def edges(self) -> list[int]: ...


class NativePathFinished(Protocol):
    def checked(self, seconds: float | None) -> NativeCheckedPath: ...
    chain: list[int]
    damaged: bool
    worst: float
    smoothing_folded: bool
    def positions(self) -> Moved: ...
    def smoothing_error(self) -> ValueError | TimeoutError | None: ...


class NativePathGuide(Protocol):
    """A selected path the Rust helper reads by attribute (`batch_selection.PathGuide`)."""
    @property
    def chain(self) -> Sequence[int]: ...
    @property
    def boundary(self) -> bool: ...
class NativeRegionImage(Protocol):
    """A disk's mirror image: rim, source faces, axes mask and whether it was selected."""
    @property
    def ring(self) -> list[int]: ...
    @property
    def faces(self) -> list[int]: ...
    @property
    def mask(self) -> int: ...
    @property
    def selected(self) -> bool: ...


class NativeRecoveryRecord(Protocol):
    """A fitted recovery region: its rim, the faces, edges and vertices it replaces, each
    rim edge's face count (rim edge -> count), the layout, and whether it was selected."""
    @property
    def ring(self) -> list[int]: ...
    @property
    def faces(self) -> list[int]: ...
    @property
    def edges(self) -> list[int]: ...
    @property
    def vertices(self) -> list[int]: ...
    @property
    def counts(self) -> dict[int,int]: ...
    @property
    def layout(self) -> NativeExpansion: ...
    @property
    def selected(self) -> bool: ...


class NativeFootprint(Protocol):
    """What a fill took beyond its border (`region_recovery.rs` `Footprint`)."""
    @property
    def added(self) -> int: ...
    @property
    def preserved(self) -> int: ...
    @property
    def included(self) -> int: ...
    @property
    def repaired(self) -> int: ...


class NativeFitStatus(Protocol):
    """What fitting reported (`recovery_disk.rs` `FitStatus`)."""
    @property
    def surface(self) -> NativeSurfaceFit: ...
    @property
    def level(self) -> int | str | None: ...
    @property
    def limited(self) -> bool: ...
    @property
    def loops(self) -> int | None: ...


class NativeDensityStats(Protocol):
    """A Density fill's face sizes, face counts and fixed-rim quad minimum."""
    @property
    def sizes(self) -> NativeSizeChange: ...
    @property
    def counts(self) -> NativeFaceCounts: ...
    @property
    def minimum(self) -> int: ...


class NativeRecoveryWinner(Protocol):
    """The fill a border search published (`region_recovery.rs` `Winner`): the phase its
    conformed rim prepared when the rim moved, how many rim vertices conforming aligned,
    the composed phase, the surroundings it moved, its records, its footprint, what
    fitting reported and its Density statistics."""
    @property
    def prepared(self) -> NativeRegionContext | None: ...
    @property
    def conformed(self) -> int: ...
    @property
    def composition(self) -> NativeComposition: ...
    @property
    def moved(self) -> Moved: ...
    @property
    def records(self) -> list[NativeRecoveryRecord]: ...
    @property
    def footprint(self) -> NativeFootprint: ...
    @property
    def status(self) -> NativeFitStatus: ...
    @property
    def density(self) -> NativeDensityStats | None: ...


class NativeDensityReached(Protocol):
    @property
    def reached(self) -> float: ...
    @property
    def requested(self) -> float: ...


class NativeCandidateRefusal(Protocol):
    """A candidate border the search refused: its kind, the stage, the exception and, for
    a Density miss, the density it reached against the request."""
    @property
    def border(self) -> str: ...
    @property
    def stage(self) -> str: ...
    @property
    def error(self) -> BaseException: ...
    @property
    def measured(self) -> NativeDensityReached | None: ...


class NativeFamilyTried(Protocol):
    @property
    def family(self) -> str: ...
    @property
    def faces(self) -> int | None: ...


class NativeMaterials(Protocol):
    """A mixed-material fill's face slots and coarseness levels."""
    @property
    def slots(self) -> list[int]: ...
    @property
    def levels(self) -> list[int | str]: ...


class NativeSolved(Protocol):
    """One finished fill search: the winner, whether it was time-limited, the trials
    assessed, the selected border's refusal, each layout family tried, a mixed-material
    fill's slots and levels, and the candidates refused."""
    @property
    def winner(self) -> NativeRecoveryWinner | None: ...
    @property
    def limited(self) -> bool: ...
    @property
    def assessed(self) -> int: ...
    @property
    def refusal(self) -> BaseException | None: ...
    @property
    def tried(self) -> list[NativeFamilyTried]: ...
    @property
    def materials(self) -> NativeMaterials | None: ...
    @property
    def rejected(self) -> list[NativeCandidateRefusal]: ...


class NativeStopRefusal(Protocol):
    """Why a walk passed a stop by: its message, `geometry_core.Reason` bits and details."""
    @property
    def message(self) -> str: ...
    @property
    def reasons(self) -> int: ...
    @property
    def diagnostic(self) -> str | None: ...


class NativeChosenStop[F](Protocol):
    @property
    def target(self) -> float: ...
    @property
    def fill(self) -> F: ...


class NativeDensityStep[F](Protocol):
    """One Denser or Looser step (`region_recovery.rs` `DensityWalk`): the chosen target
    with its fill, whether the walk reached a known station, the targets tried, the
    refusals met, whether a trial was time-limited, the density bound the trials
    established, whether the budget expired before a stop was found, and the candidates
    refused."""
    @property
    def chosen(self) -> NativeChosenStop[F] | None: ...
    @property
    def bounded(self) -> bool: ...
    @property
    def tried(self) -> list[float]: ...
    @property
    def refusals(self) -> list[NativeStopRefusal]: ...
    @property
    def limited(self) -> bool: ...
    @property
    def minimum(self) -> float: ...
    @property
    def expired(self) -> bool: ...
    @property
    def rejected(self) -> list[NativeCandidateRefusal]: ...


class NativeAbsorbed(Protocol):
    """Unselected faces a disk fill's regions took in, and the selected count."""
    @property
    def taken(self) -> int: ...
    @property
    def selected(self) -> int: ...


class NativeStageFailure(Protocol):
    @property
    def stage(self) -> str: ...
    @property
    def error(self) -> BaseException: ...


class NativeDiskFill(Protocol):
    """A disk fill (`region_disk.rs` `DiskFill`): the images it was planned from, the
    whole-region selection it was planned on when that differs from the user's, the
    unselected faces its regions took in, whether border changes were searched, and its
    outcome: the search, the Density step, or the stage failure that ended it."""
    @property
    def images(self) -> list[NativeRegionImage]: ...
    @property
    def selection(self) -> NativeRegionContext | None: ...
    @property
    def absorbed(self) -> NativeAbsorbed | None: ...
    @property
    def changes(self) -> bool: ...
    @property
    def solved(self) -> NativeSolved | None: ...
    @property
    def browsed(self) -> NativeDensityStep[NativeSolved] | None: ...
    @property
    def failure(self) -> NativeStageFailure | None: ...

class NativeMesh(Protocol):
    """Owned input buffers and lazily constructed incidence in source edge order."""
    def local_mirror_pairs(self, mapping: Buffer, candidates: list[int],
                           seconds: float | None) -> list[int]: ...
    def __init__(self, positions: Buffer, edges: Buffer, offsets: Buffer, corners: Buffer,
                 corner_edges: Buffer) -> None: ...
    def with_updates(self, updates: Sequence[NativePosition]) -> 'NativeUpdatedMesh': ...
    def region_context(self, flags: dict[str, Buffer], covers: int, seconds: float | None) -> NativeRegionContext: ...


class NativeUpdatedMesh(Protocol):
    """A mesh with updated coordinates and a read-only view of its flat positions."""
    @property
    def mesh(self) -> NativeMesh: ...
    @property
    def positions(self) -> Buffer: ...


class NativeRepairFailure(Protocol):
    """An incomplete repair (`errors.rs` `RepairFailure`): the layers it grew, its worst
    stretch, how it ended, the junctions a non-manifold end names, the stretch limit and
    the plan owning the partial result."""
    @property
    def layers(self) -> int: ...
    @property
    def worst(self) -> float: ...
    @property
    def kind(self) -> str: ...
    @property
    def junctions(self) -> Sequence[int]: ...
    @property
    def limit(self) -> float: ...
    @property
    def owner(self) -> NativeRepairPlan: ...


@dataclass(frozen=True)
class NativeFailure:
    symmetry: bool
    vertices: tuple[int, ...] | None
    source_reflection_vertex: int | None
    constraint_rows: tuple[int, ...] | None
    projection_failure: ProjectionFailure | None
    projection_status: ProjectionMisses | None
    projection_started: bool
    symmetry_mismatch: bool
    path_fit: bool
    spline_fit: bool
    conformed: int
    region_number: int | None
    reasons: int  # `geometry_core.Reason` bits
    repair: NativeRepairFailure | None
    # Why a face the constraints damage fails its check, worded by Rust.
    constraint_face: str | None
    # Whether an invalid fixed face is inside the patch, and why it fails.
    pinned_face: PinnedFace | None
    band_steps: tuple[BandStep, ...] | None
    diagnostic: str | None = None


class NativeFailureDetails(Protocol):
    """The engine's `Failure` payload (native/crates/base/src/errors.rs), whose setters fix every shape."""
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
    def region_number(self) -> int | None: ...
    @property
    def projection_status(self) -> NativeProjectionMisses | None: ...
    @property
    def reasons(self) -> int: ...
    @property
    def diagnostic(self) -> str | None: ...
    @property
    def vertices(self) -> Sequence[int] | None: ...
    @property
    def constraint_rows(self) -> Sequence[int] | None: ...
    @property
    def projection_failure(self) -> NativeProjectionFailure | None: ...
    @property
    def repair(self) -> NativeRepairFailure | None: ...
    @property
    def constraint_face(self) -> str | None: ...
    @property
    def pinned_face(self) -> NativePinnedFace | None: ...
    @property
    def band_steps(self) -> Sequence[NativeBandStep] | None: ...


NO_FAILURE = NativeFailure(False, None, None, None, None, None, False, False, False, False, 0, None, 0,
                           None, None, None, None)


def failure_details(error: BaseException) -> NativeFailure:
    """What the engine recorded about a failure it raised; defaults for any other exception."""
    details = None if engine is None else engine.failure_details(error)
    if details is None:
        return NO_FAILURE

    projection, misses = details.projection_failure, details.projection_status
    pinned, steps = details.pinned_face, details.band_steps
    return NativeFailure(
        symmetry=details.symmetry,
        vertices=None if details.vertices is None else tuple(details.vertices),
        source_reflection_vertex=details.source_reflection_vertex,
        constraint_rows=(None if details.constraint_rows is None
                         else tuple(details.constraint_rows)),
        projection_failure=None if projection is None else ProjectionFailure.from_native(projection),
        projection_status=None if misses is None else ProjectionMisses.from_native(misses),
        projection_started=details.projection_started,
        symmetry_mismatch=details.symmetry_mismatch,
        path_fit=details.path_fit,
        spline_fit=details.spline_fit, conformed=details.conformed,
        region_number=details.region_number, reasons=details.reasons, repair=details.repair,
        constraint_face=details.constraint_face,
        pinned_face=None if pinned is None else PinnedFace.from_native(pinned),
        band_steps=None if steps is None else tuple(map(BandStep.from_native, steps)),
        diagnostic=details.diagnostic)


class NativeSolveError(ValueError):
    """The extension's numerical failure; only the extension raises it."""


# The exported interface this code expects. Raise it here and in `native/src/lib.rs`
# whenever an exported function, class method or their arguments change, so a deployed
# engine built from older source is refused at load instead of failing inside an operation.
INTERFACE = 163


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
    def Position(self, vertex: int, point: Coordinates) -> NativePosition: ...
    SurfaceSettings: type['NativeSurfaceSettings']
    RegionContext: type[NativeRegionContext]
    RepairPlan: type[NativeRepairPlan]
    def nearest_rows(self, source: Buffer, queries: Buffer) -> list[int]: ...
    def attribute_samples(self, points: Buffer, offsets: Buffer, corners: Buffer, queries: Buffer,
                          preferred: Buffer, selected: list[int] | None
                          ) -> NativeAttributeSamples: ...
    def matching_faces(self, donors: Buffer, donor_offsets: Buffer, points: Buffer,
                       offsets: Buffer, rows: Buffer) -> list[bool]: ...


    def start_candidates(self) -> None: ...
    def discard_candidates(self) -> None: ...
    def finish_candidates(self,first: str,first_decisions: str,offset: int) -> Archive: ...
    def set_surface_fit(self,target: float,weight: float,
                        allow_folds: bool = False,
                        exact_gap: bool = False,
                        fan_requested: bool = False,
                        least_stretch: bool = False) -> 'NativeSurfaceSettings': ...
    def set_score_weights(self, changed: Mapping[str,float]) -> dict[str,float]: ...
    def free_face_set(self, values: Buffer) -> int | None: ...


class NativeSurfaceSettings(Protocol):
    """The Surface Fit Target, its scoring weight, the fold allowance and whether the gap
    is measured exactly, with whether an Inset's central fan was asked for and whether
    polishing minimizes stretch; equal when every setting is."""
    def __init__(self, *, target: float, weight: float, allow_folds: bool,
                 exact_gap: bool, fan_requested: bool, least_stretch: bool) -> None: ...
    @property
    def target(self) -> float: ...
    @property
    def weight(self) -> float: ...
    @property
    def allow_folds(self) -> bool: ...
    @property
    def exact_gap(self) -> bool: ...
    @property
    def fan_requested(self) -> bool: ...
    @property
    def least_stretch(self) -> bool: ...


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


@dataclass(frozen=True)
class Startup:
    """The loaded Rust helper, if any, and why loading failed ('' when it did not)."""
    engine: Engine | None
    error: str


def startup(root: Path | None = None) -> Startup:
    """Keep Blender registration available when an optional Rust deployment is broken."""
    try:
        return Startup(load(root),'')
    except (ImportError,OSError,ValueError) as error:
        return Startup(None,str(error) or type(error).__name__)


_started = startup()
engine, load_error = _started.engine, _started.error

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
