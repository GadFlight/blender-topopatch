"""Optional Rust diffusion, topology and screening over captured numerical inputs."""
from collections.abc import Buffer, Callable, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Protocol, TypeIs, runtime_checkable


type Edge = tuple[int, int]
type Coordinates = tuple[float, float, float]
type RelaxSurface = tuple[tuple[Coordinates,...],tuple[tuple[int,...],...]]
type NativeSourceMaps = tuple[tuple[int,Buffer],...] | NativeSourceConstraints
type Summary = tuple[Edge, Edge, tuple[float, float, float], str, int]
type NativeLayoutSpec = tuple[int, int, list[tuple[int, int, int, int]], int]
type AdaptiveBuilt = tuple[list[list[float]], list[list[int]], list[list[list[float]]]]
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
# A material domain's border in source indices, its points (border first) and its faces.
type NativeMaterialPiece = tuple[tuple[int,...],tuple[Coordinates,...],tuple[tuple[int,...],...]]
type NativeCloneRows = tuple[list[int],list[int],list[int],list[int],
                             list[tuple[int,int]],list[tuple[int,bool]]]
type NativeClone = tuple[NativeCloneRows,'NativeExpansion']
type NativeRimRows = tuple[
    list[Coordinates],list[list[tuple[Coordinates,bool]]],list[int],list[bool]]


class NativeGraphContext(Protocol):
    def simple_grid(self, ring: tuple[int,...], normal: Coordinates, masks: tuple[int,...],
                    working_keys: frozenset[int] | None, chart: 'NativeSurfaceCoordinates | None',
                    strength: float, seconds: float | None, seam_axes: tuple[int, ...] = ()
                    ) -> tuple[bool,'NativeExpansion | None']: ...
    def point_hints(self, ring: tuple[int,...], seconds: float | None) -> list[tuple[int,int]]: ...
    def concentric(self, ring: tuple[int,...], normal: Coordinates, masks: tuple[int,...],
                   chart: 'NativeSurfaceCoordinates | None', strength: float, seconds: float | None
                   ) -> 'NativeExpansion | None': ...
    def concentric_grid(self, ring: tuple[int,...], normal: Coordinates, masks: tuple[int,...],
                        tolerance: float, working_keys: frozenset[int] | None,
                        hints: tuple[tuple[int,int],...], chart: 'NativeSurfaceCoordinates | None',
                        strength: float, seconds: float | None,
                        seam_axes: tuple[int, ...] = ()
                        ) -> tuple[bool,'NativeExpansion | None']: ...
    def append(self, ring: tuple[int,...], points: tuple[Coordinates,...],
               faces: tuple[tuple[int,...],...], seconds: float | None
               ) -> tuple['NativeGraphContext',list[int]]: ...
    def circularize(self, ring: tuple[int,...], points: tuple[Coordinates,...],
                    faces: tuple[tuple[int,...],...], seconds: float | None
                    ) -> list[list[float]]: ...
    def grid_corner(self, ring: tuple[int,...], normal: Coordinates) -> int: ...
    def rim_frame(self, ring: tuple[int,...]) -> tuple[bool,Coordinates]: ...
    def rim_points(self, ring: tuple[int,...]) -> list[Coordinates]: ...
    def rim_queue(self, ring: tuple[int,...], working_keys: frozenset[int] | None,
                  hints: tuple[tuple[int,int],...], chart: 'NativeSurfaceCoordinates | None',
                  strength: float, seconds: float | None, relax: bool) -> 'NativeRimQueue': ...
    def rim_rows(self, ring: tuple[int,...], working_keys: frozenset[int] | None,
                 chart: 'NativeSurfaceCoordinates | None' = None
                 ) -> NativeRimRows: ...
    def reflected_owned(self, source: 'tuple[int,tuple[Coordinates,...],tuple[tuple[int,...],...]] | NativeExpansion',
                  region: frozenset[int], mask: int, tolerance: float, seconds: float | None
                  ) -> NativeClone: ...
    def changed(self, *, points: tuple[Coordinates,...] | None = None,
                faces: tuple[tuple[int,...],...] | None = None,
                hidden: tuple[bool,...] | None = None, face_keys: tuple[int,...] | None = None,
                edges: tuple[tuple[int,int],...] | None = None,
                edge_keys: tuple[int,...] | None = None,
                disk: tuple[tuple[int,...],...] | None = None,
                vertex_keys: tuple[int,...] | None = None) -> 'NativeGraphContext': ...
    def with_face(self, face: tuple[int,...], remove_face: int | None,
                  remove_edge: frozenset[int] | None) -> 'NativeGraphContext': ...
    def export(self) -> 'NativeGraph': ...
    def points(self) -> list[Coordinates]: ...
    def vertex_keys(self) -> list[int]: ...
    def prepared(self, count: int, removed: tuple[set[int],set[int],set[int]],
                 positions: dict[int,Coordinates], chart: 'NativeSurfaceCoordinates | None' = None
                 ) -> 'NativeGraphContext': ...
    def boundary(self, ring: tuple[int,...], seconds: float | None) -> 'NativeSearchBoundary': ...
    def boundary_rows(self, ring: tuple[int,...], seconds: float | None,
                      physical: dict[int,Coordinates] | None = None) -> 'NativeBoundary': ...
    def ears(self, ring: tuple[int,...], normal: Coordinates, masks: tuple[int,...],
             tolerance: float, seconds: float | None,
             physical: dict[int,Coordinates] | None = None) -> 'NativeEarPositions': ...


class NativeBorderRecoveries(Protocol):
    def take(self, minimal_only: bool) -> tuple[bool,list[int]] | None: ...


class NativeNeighborhood(Protocol):
    seconds: float
    workers_used: int
    def __len__(self) -> int: ...
    def summary(self) -> list[Summary]: ...
    # PyO3 converts Rust arrays and vectors to Python lists.
    def geometry(self, index: int) -> tuple[list[list[float]], list[list[int]]]: ...


class NativeRotationQueue(Protocol):
    capacity: int
    workers_used: int
    active_jobs: int
    def submit(self, index: int) -> int: ...
    def take_ready(self) -> tuple[int, NativeNeighborhood]: ...
    def close(self) -> None: ...


class NativeRotationPlan(Protocol):
    def __len__(self) -> int: ...
    def fit_source(self, steps: int = 3, seconds: float | None = None) -> list[list[float]]: ...
    def moves(self, index: int) -> list[tuple[tuple[int, int], tuple[int, int]]]: ...
    def evaluate(self, offset: int, count: int, steps: int = 3,
                 seconds: float | None = None) -> NativeNeighborhood: ...
    def queue(self, steps: int = 3, seconds: float | None = None,
              capacity: int = 64) -> NativeRotationQueue: ...
    def select(self, order: list[int]) -> list[int]: ...
    def compose(self, indices: list[int], steps: int = 3,
                seconds: float | None = None) -> NativeNeighborhood: ...

class NativeFitted(Protocol):
    trial_count: int
    def validated_geometry(self, normal: tuple[float, ...], masks: tuple[int, ...],
                            tolerance: float, seconds: float | None
                            ) -> tuple[bool, tuple[list[list[float]], list[list[int]]] | None]: ...
    def geometry(self) -> tuple[list[list[float]], list[list[int]]]: ...
    def trial(self, index: int) -> list[list[float]]: ...
    def quad_checks(self, index: int, normal: tuple[float, ...], masks: tuple[int, ...],
                    tolerance: float,
                    seconds: float | None) -> tuple[bool, list[tuple[int, float]]] | None: ...


class NativeExpansion(Protocol):
    def preserves_seam(self, axes: tuple[int, ...], tolerance: float) -> bool: ...
    def geometry_key(self) -> int: ...
    def check_reflections(self, masks: tuple[int,...], seconds: float | None) -> None: ...
    def finish_flat(self, boundary: tuple[Coordinates, ...], normal: Coordinates,
                    seconds: float | None) -> 'NativeExpansion | None': ...
    def relax_completed(self, masks: tuple[int, ...], tolerance: float, seconds: float | None
                        ) -> tuple[bool, 'NativeExpansion | None']: ...
    @property
    def valid(self) -> bool: ...
    @property
    def face_count(self) -> int: ...
    @property
    def triangle_count(self) -> int: ...
    @property
    def all_quads(self) -> bool: ...
    def geometry(self, index: int = 0) -> tuple[list[list[float]], list[list[int]]]: ...


class NativeRanker(Protocol):
    def rank(self,
             candidate: NativeExpansion) -> tuple[FlowMetrics, tuple[float, float, float]]: ...


class NativeCoarseQueue(NativeRanker, Protocol):
    spacing_independent: bool
    def take_goal_scored(self, goal: 'NativeGoalProjection'
                        ) -> tuple[int,int,NativeExpansion,
                                   tuple[FlowMetrics,tuple[float,float,float]],int] | None: ...
    def set_mapping(self,chart:'NativeSurfaceCoordinates',strength:float) -> None: ...
    def take_scored(self) -> tuple[int, int, NativeExpansion,
                                   tuple[FlowMetrics,tuple[float,float,float]]] | None: ...
    def for_levels(self, levels: tuple[int, ...], seconds: float | None, regular_only: bool,
                   spec_limit: int | None) -> 'NativeCoarseQueue': ...
    def for_constructive(self, spacing: int, seconds: float | None) -> 'NativeCoarseQueue': ...
    capacity: int
    workers_used: int
    active_jobs: int
    generated: int
    fitted: int
    completed: int
    def take_ready(self) -> tuple[int, int, NativeExpansion, bool] | None: ...
    def reject(self, candidate: NativeExpansion) -> None: ...
    def accept(self, source: int, rank: tuple[float, ...], finish_level: bool) -> None: ...
    def summary(self) -> list[tuple[int, int, str, int, list[float]]]: ...
    def close(self) -> None: ...


class NativeLayoutQueue(Protocol):
    capacity: int
    workers_used: int
    active_jobs: int
    generated: int
    fitted: int
    def add_context(self, ring: list[tuple[float, float, float]],
                    normal: tuple[float, ...]) -> int: ...
    def submit_layout(self, context: int, spec: NativeLayoutSpec) -> int: ...
    def add_coarse_context(self, full_context: int, starts: tuple[int, ...], spacing: int,
                           regular_only: bool = False, spec_limit: int | None = None) -> int: ...
    def submit_coarse(self, context: int) -> int | None: ...
    def expand(self, context: int, fitted: NativeFitted) -> NativeExpansion | None: ...
    def submit_expansion(self, context: int, expanded: NativeExpansion) -> int: ...
    def accepted_fit(self, context: int, fitted: NativeFitted) -> NativeExpansion | None: ...
    def set_ranking(self, context: int, flow: tuple[
            dict[int, Coordinates], tuple[tuple[int, ...], ...], list[NativePort]]) -> None: ...
    def rank(self, expanded: NativeExpansion) -> tuple[FlowMetrics, tuple[float, float, float]]: ...
    def submit_fit(self, context: int, points: tuple[tuple[float, float, float], ...],
                   faces: tuple[tuple[int, ...], ...]) -> int: ...
    def take_ready(self) -> tuple[int, NativeFitted]: ...
    def take_valid_batch(self) -> tuple[list[int], tuple[int, NativeFitted] | None]: ...
    def close(self) -> None: ...


class NativePreviewGeometry(Protocol):
    # PyO3 converts Rust arrays and vectors to Python lists.
    def geometry(self, index: int) -> tuple[list[list[float]], list[list[int]]]: ...


class NativeRankedPreview(NativePreviewGeometry, Protocol):
    score: tuple[FlowMetrics, tuple[float, float, float]]
    label: str
    promising: bool


class NativeFullResolutionQueue(NativeRanker, Protocol):
    def rank_mixed(self, candidate: NativeExpansion, working: NativeExpansion
                   ) -> tuple[FlowMetrics, tuple[float, float, float]]: ...
    def assemble_ear(self, core: NativeExpansion, index: int, added: Coordinates | None,
                     masks: tuple[int, ...], tolerance: float) -> NativeExpansion | None: ...
    def run_plan(self,plan:'NativeFullPlan') -> 'NativePreviewPortfolio': ...
    def prepare_plan(self, valences: tuple[int, ...]) -> 'NativeFullPlan': ...
    def submit_planned_preview(self, plan: 'NativeFullPlan', index: int) -> int: ...
    capacity: int
    workers_used: int
    active_jobs: int
    validates_quads: bool
    def set_mapping(self, chart: 'NativeSurfaceCoordinates', strength: float) -> None: ...
    def accepted_fit(self, fitted: NativeFitted) -> NativeExpansion | None: ...
    def submit_preview(self, spec: NativeLayoutSpec) -> int: ...
    def submit_fit(self, preview: NativeRankedPreview) -> int: ...
    def take_ready(self) -> tuple[int, NativeRankedPreview | None, NativeFitted | None]: ...
    def close(self) -> None: ...


class NativeEarPositions(Protocol):
    def search(self, chart: 'NativeSurfaceCoordinates | None' = None, strength: float = 1.,
               working_rows: Sequence[int] | None = None, goal: 'NativeGoalProjection | None' = None
               ) -> tuple[tuple['NativeExpansion',tuple[FlowMetrics,tuple[float,float,float]],
                                str,bool,int],int,int,int] | None: ...
    def capture_retained(self, index: int, reconstructed: bool,
                         added_physical: Coordinates | None,
                         seconds: float | None) -> 'NativeSearchBoundary': ...
    def capture(self, index: int, reconstructed: bool, added_physical: Coordinates | None,
                seconds: float | None) -> 'NativeBoundary': ...
    def next_reconstruction(self) -> tuple[int, list[float], int, int] | None: ...
    def next_ear(self) -> int | None: ...


class NativeSearchBoundary(Protocol):
    def three_sided(self, normal: Coordinates, masks: tuple[int,...], tolerance: float,
                    seconds: float | None, chart: 'NativeSurfaceCoordinates | None' = None,
                    strength: float = 1., goal: 'NativeGoalProjection | None' = None
                    ) -> tuple['NativeExpansion',tuple[FlowMetrics,tuple[float,float,float]],
                               str,bool,int] | None: ...
    def guided(self, source: NativeExpansion, normal: Coordinates, masks: tuple[int,...],
               chart: 'NativeSurfaceCoordinates | None', strength: float,
               goal: 'NativeGoalProjection | None', seconds: float | None
               ) -> tuple[tuple[NativeExpansion,tuple[FlowMetrics,tuple[float,float,float]],int] | None,
                          bool,bool,int,int,int,bool,int]: ...
    def coarse_queue(self, normal: Coordinates, levels: tuple[int, ...], masks: tuple[int, ...],
                     tolerance: float, seconds: float | None, regular_only: bool,
                     spec_limit: int | None) -> 'NativeCoarseQueue': ...
    def search(self, normal: Coordinates, masks: tuple[int, ...], tolerance: float,
               seconds: float | None, initial_only: bool,
               chart: 'NativeSurfaceCoordinates | None' = None, strength: float = 1.,
               goal: 'NativeGoalProjection | None' = None
               ) -> tuple['NativeExpansion',tuple[FlowMetrics,tuple[float,float,float]],str,bool,int
                          ] | None: ...
    @property
    def count(self) -> int: ...
    def export(self) -> 'NativeBoundary': ...
    def queue(self, normal: Coordinates, seconds: float | None, masks: tuple[int, ...],
              tolerance: float) -> 'NativeFullResolutionQueue': ...
    def plan(self, queue: 'NativeFullResolutionQueue') -> 'NativeFullPlan': ...
    def clipped(self, plan: 'NativeFullPlan', seconds: float | None
                ) -> 'NativePreviewPortfolio | None': ...
    def poles(self, plan: 'NativeFullPlan', seconds: float | None) -> 'NativePreviewPortfolio': ...
    def with_mapping(self, chart: 'NativeSurfaceCoordinates', strength: float,
                     seconds: float | None) -> 'NativeSurfaceCoordinates | None': ...


type CoordinateRows = Sequence[Sequence[float]]
type Moved = list[tuple[int, Coordinates]]



class NativeRegion(Protocol):
    """A growing repair region registered once; each query sends only moved positions."""
    def add_source_faces(self, mesh: 'NativeMesh', faces: list[int],
                         seconds: float | None) -> tuple[int,list[tuple[int,int]]]: ...
    def validate_pinned(self, rows: list[int], moved: Moved, inside: list[int],
                        normal: Coordinates, reference: Moved | None,
                        seconds: float | None) -> int | None: ...
    def references(self, rows: list[int]) -> list[tuple[Coordinates,float]]: ...
    def valid(self, rows: list[int], moved: Moved, fixed_rows: list[int], intrinsic: bool,
              seconds: float | None) -> bool: ...
    def repair(self, rows: list[int], moved: Moved, fixed_rows: list[int],
               seconds: float | None) -> tuple[bool,Moved]: ...
    def repair_projected(self, rows: list[int], moved: Moved, fixed_rows: list[int],
                         orbits: 'NativeOrbits', mapping: list[tuple[int, int]], tolerance: float,
                         seconds: float | None) -> tuple[bool, Moved, 'ProjectionFailure | None']: ...
    def add_mesh_faces(self, mesh: 'NativeMesh', faces: list[int], normals: list[Coordinates],
                       areas: list[float]) -> tuple[int, list[tuple[int, int]]]: ...
    def repair_candidates(self, rows: list[int], moved: Moved, fixed_rows: list[int],
                          screen_polygons: bool) -> tuple[list[int], list[int]]: ...
    def assess(self, rows: list[int], moved: Moved,
               fixed_rows: list[int]) -> tuple[float, list[int]]: ...


class NativeRepairPlan(Protocol):
    def __init__(self, mesh: 'NativeMesh') -> None: ...
    def reflection_source(self) -> int | None: ...
    def set_phase_reflection(self, maps: NativeSourceMaps, context: 'NativeRepair',
                             tolerance: float, active: Buffer, boundary: list[int]) -> None: ...
    def set_reflection(self, maps: NativeSourceMaps, context: 'NativeRepair',
                       tolerance: float) -> None: ...
    def reflection_failure(self) -> tuple[int, list[int], float] | None: ...
    def grow(self, diffusion: 'NativeDiffusion', context: 'NativeRepair', targets: Moved,
             frontier: list[int], protected: list[int], excluded: list[int], stretch_limit: float,
             validation: str, initial_layers: int, tolerate_stretch: bool,
             seconds: float | None) -> tuple[int, float, str, list[int]]: ...
    def geometry(self) -> Moved: ...
    def diagnostic(self) -> tuple[int,list[Coordinates],Coordinates,float] | None: ...


type OrbitMember = tuple[int, int]
# Failure code, rows and distance; the codes match `orbits.rs`.
type ProjectionFailure = tuple[int, list[int], float]
PROJECTION_MISMATCH = 1
PROJECTION_HIDDEN_MOVED = 2
PROJECTION_OPEN_RIM_MOVED = 3
type Projected = tuple[list[tuple[int, Coordinates]], list[int], ProjectionFailure | None]


class NativeOrbits(Protocol):
    """Registered reflection orbits over vertex rows with their blocking flags."""
    def add_mesh_vertices(self, mesh: 'NativeMesh', rows: list[int], hidden: list[bool],
                          open_rim: list[bool]) -> int: ...
    def add_orbits(self, groups: list[list[OrbitMember]]) -> None: ...
    def project(self, moved: Moved, order: list[int], strict: bool,
                mirror_distance: float) -> Projected: ...


class NativeDiffusion(Protocol):
    """Source-weighted rows, in the caller's owned edge order, for growing repair solves."""
    def add_source_rows(self, vertices: list[int]) -> None: ...
    def distribute(self, movable: list[int], fixed: list[tuple[int, Coordinates]],
                   seconds: float | None) -> list[Coordinates]: ...
    def add_rows(self, rows: list[int], edges: list[list[int]]) -> None: ...
    def solve(self, movable: list[int], fixed: Moved,
              seconds: float | None) -> list[list[float]]: ...
    def solve_reflected(self, movable: list[int], fixed: Moved,
                        groups: list[list[tuple[int, int]]],
                        seconds: float | None) -> list[list[float]]: ...


class NativeRepair(Protocol):
    def flags(self) -> tuple[Buffer,Buffer]: ...
    def edges(self, vertices: Buffer, seconds: float | None) -> Buffer: ...
    def faces(self, vertices: Buffer, pinned: bool, seconds: float | None) -> Buffer: ...
    def layer(self, frontier: Buffer, reached: Buffer, seconds: float | None) -> Buffer: ...
    def junctions(self, vertices: Buffer, seconds: float | None) -> Buffer: ...
    def movable(self, vertices: list[int], fixed: list[int], seconds: float | None) -> Buffer: ...


class NativeCircleCoordinates(Protocol):
    def faces_view(self) -> Buffer: ...
    def area(self, seconds: float | None) -> float: ...
    def verify_area(self, seconds: float | None) -> None: ...
    def prepared(self, source: 'NativeRegionContext', faces: Buffer, vertex_mode: bool, edge_mode: bool
                 ) -> 'tuple[NativeRegionContext,NativeMesh,Buffer,list[Buffer]]': ...
    layers: int
    worst: float
    missed: int
    outside: int
    started: bool
    def positions(self) -> list[tuple[int,Coordinates]]: ...


class NativeCirclePatch(Protocol):
    center: Coordinates
    area: float
    seed: int
    def rows(self) -> tuple[list[int],list[int]]: ...
    def targets(self) -> list[Coordinates]: ...


type NativeFaceFailure = tuple[tuple[Coordinates, ...], Coordinates, float]
type NativeBandStep = tuple[float,tuple[Sequence[Coordinates],Coordinates,float] | None]


class NativeBandPlan(Protocol):
    limited: bool
    def layout(self) -> NativeExpansion: ...
    def source_record(self) -> tuple[list[int],list[int],list[int],list[int],
                                      list[tuple[int,int]]]: ...


class NativeBandRelaxed(Protocol):
    faces: list[int]
    rim: list[int]
    missed: int
    fraction: float
    started: bool
    steps: list[NativeBandStep]
    def positions(self) -> list[tuple[int,Coordinates]]: ...


class NativeDiskInput(Protocol):
    def fit_odd_density(self, masks: tuple[int,...], axes: tuple[int,...], wanted: float,
                        relax: bool, seconds: float | None) -> tuple[NativeExpansion,bool]: ...

    def fit_surface_rows(self, slots: tuple[int,...], masks: tuple[int,...], axes: tuple[int,...],
                         options: tuple[float | None,int,bool], seconds: float | None) -> 'NativeDiskInput': ...

    def prepared_rows(self) -> tuple[NativeExpansion,list[int]] | None: ...
    def fitted_loops(self) -> int | None: ...
    def step_down_rows(self, slots: list[int], masks: tuple[int,...], axes: tuple[int,...],
                       wanted: float, relax: bool, seconds: float | None
                       ) -> tuple[NativeExpansion,list[int]] | None: ...
    def material_contest(self,slots: list[int],masks: tuple[int,...],maps: NativeSourceMaps,
                         selected: set[int] | None,axes: tuple[int,...],relax: bool,joint_relax: bool,
                         spacing: int,automatic: bool,guided: bool,density: tuple[float,float,int] | None,
                         seconds: float | None,allow_tris: bool
                         ) -> tuple[NativeExpansion,list[int],bool,
                                    tuple[list[int],bool,int | None]]:
        """Choose this disk's fill across its material domains (see `DiskInput::material_contest`)."""
        ...
    def projection(self, goal: 'NativeDiskGoal', strength: float, masks: tuple[int,...],
                   partial: bool) -> 'NativeGoalProjection': ...
    def construction_graph(self, goal: 'NativeDiskGoal | None', protected: set[int],
                           seconds: float | None) -> NativeGraphContext: ...
    def construction_density(self, goal: 'NativeDiskGoal | None', protected: set[int],
                             seconds: float | None) -> NativeExpansion: ...
    def density_source(self, flat: dict[int,Coordinates], seconds: float | None
                       ) -> NativeExpansion: ...
    def relax(self, surface: 'NativeSurfaceProjector | None', dome: 'NativeDomeProjector | None',
              masks: tuple[int,...], protected: set[int] | None,
              seconds: float | None) -> 'NativeDiskRelaxed': ...
    def goal(self, goal: str, factor: float, allow_flat: bool, seconds: float | None
             ) -> 'NativeDiskGoal': ...
    def frame(self) -> tuple[Coordinates,Coordinates]: ...
    def boundary(self) -> list[Coordinates]: ...
    def chart(self) -> 'NativeSurfaceCoordinates | None': ...
    def planar_concave(self) -> bool: ...
    def direct(self) -> NativeExpansion | None: ...
    def all_quads(self) -> bool: ...
    def source_record(self) -> tuple[tuple[list[int],list[int],list[int],list[int],
                                          list[tuple[int,int]]],list[int],list[int]]: ...
    def graph(self, positions: dict[int,Coordinates], seconds: float | None
              ) -> NativeGraphContext: ...


class NativeRimPhase(Protocol):
    count:int
    def positions(self)->list[tuple[int,Coordinates]]: ...


class NativeDiskRelaxed(Protocol):
    missed: int
    outside: int
    started: bool
    def positions(self) -> list[tuple[int,Coordinates]]: ...


class NativeDiskGoal(Protocol):
    folded: bool
    def changes_boundary(self, source: NativeDiskInput) -> bool: ...
    def flat(self) -> list[Coordinates]: ...
    def surface(self) -> 'NativeSurfaceProjector | None': ...
    def dome(self) -> 'NativeDomeProjector | None': ...
    def parameters(self) -> tuple[Coordinates,Coordinates,float,float,list[Coordinates]] | None: ...


class NativePathResult(Protocol):
    vertices: list[int]
    def stations(self, seconds: float | None) -> list[float]: ...


class NativePathContext(Protocol):
    def route(self, curve: list[Coordinates], seconds: float | None) -> NativePathResult: ...


class NativeSourceConstraints(Protocol):
    def conform_images(self, images: list[tuple[tuple[int,...],list[int],int]], ring: tuple[int,...],
                       masks: tuple[int,...], seconds: float | None
                       ) -> tuple[tuple[tuple['NativeRegionContext','NativeMesh',Buffer,list[Buffer]],
                                        'NativeSourceConstraints'] | None,'NativeRimPhase']: ...
    def adapt_boundary(self, ring: list[int], faces: set[int], masks: list[int],
                       cleanse: bool, seconds: float | None) -> tuple[list[int],set[int]]: ...
    def maps_view(self) -> list[tuple[int,Buffer]]: ...
    def phase(self, context: 'NativeRegionContext', originals: Buffer, vertices: Buffer,
              seconds: float | None
              ) -> 'NativeSourceConstraints | None': ...
    def orbit(self, row: int, seconds: float | None) -> list[tuple[int,int]]: ...
    def invariants(self, ring: tuple[int,...], faces: list[int], seconds: float | None
                   ) -> list[tuple[int,dict[int,int]]]: ...
    def protected(self, vertices: list[int], seconds: float | None) -> list[int]: ...
    def boundary_masks(self, ring: tuple[int,...], seconds: float | None) -> list[int]: ...
    def ring_positions(self, ring: tuple[int,...], initial: dict[int,Coordinates],
                       seconds: float | None) -> list[tuple[int,Coordinates]]: ...
    def check_ring(self, ring: tuple[int,...], masks: tuple[int,...],
                   initial: dict[int,Coordinates], seconds: float | None) -> None: ...
    def project(self, positions: list[tuple[int,Coordinates]], strict: bool, checked: bool,
                seconds: float | None) -> list[tuple[int,Coordinates]]: ...


type NativeSelection = tuple[list[int], list[int], list[int]]


class NativeDevelopedLayout(Protocol):
    def coordinates(self,seconds: float | None,mirrors: list[tuple[int,Buffer]] = ...
                    ) -> tuple[list[tuple[int,Coordinates]],bool]: ...
    def fit(self,points: tuple[Coordinates,...],faces: tuple[tuple[int,...],...],
            seconds: float | None,axes: list[int] = ...) -> NativeExpansion: ...


class NativeRegionContext(Protocol):
    def largest_patch(self, domain: int) -> list[int]: ...
    def density_reference(self, faces: set[int], seconds: float | None
                          ) -> tuple[float, float] | None: ...
    def density_fit_error(self, faces: set[int], target_area: float, seconds: float | None = None
                          ) -> tuple[float, float] | None: ...
    def reflected_band(self, rings: list[list[int]], empty: bool,
                       seconds: float | None) -> list[int] | None: ...
    def developed_layout(self,ring: tuple[int,...],faces: set[int],seconds: float | None) -> NativeDevelopedLayout: ...
    def mirror_selection(self, maps: tuple[tuple[int, Buffer], ...], mode: tuple[bool, ...]
                         ) -> tuple[NativeSelection, NativeSelection, NativeSelection, bool]: ...
    def density_sizes(self, faces: list[int], points: list[tuple[int, Coordinates]],
                      fine_end: bool) -> tuple[float, float]: ...
    def grid_quality(self, components: list[tuple[list[int], list[int]]]) -> float: ...
    def material_images(self, faces: list[int], maps: tuple[tuple[int, Buffer], ...]
                        ) -> tuple[list[int], list[int]]: ...
    def material_border_faces(self, faces: set[int]) -> list[int]: ...
    def material_outside(self, ring: list[int], faces: list[int], seconds: float | None
                         ) -> tuple[dict[int,Coordinates],list[list[int]],list[NativePort]]: ...
    def material_mirror(self, region: list[int], image: list[int], slots: Buffer,
                        maps: NativeSourceConstraints | tuple[tuple[int, Buffer], ...], mask: int,
                        seconds: float | None
                        ) -> tuple[int,list[int],int,int,list[tuple[list[int],int]],list[list[int]]]: ...
    def relax_outward(self, layers: int, move_boundary: bool,
                      maps: NativeSourceConstraints | tuple[tuple[int, Buffer], ...],
                      seconds: float | None) -> tuple[Buffer, Buffer]: ...
    def maps_source(self, owner:NativeSourceConstraints, original:bool) -> bool: ...
    def relax_routed(self, regions: list[tuple[tuple[int,...],set[int]]],
                     maps: NativeSourceMaps | None,
                     goal: str, seconds: float | None) -> 'NativeRegionsRelaxed': ...
    def relax_regions(self, regions: list[tuple[tuple[int,...],set[int]]],
                      initial: list[tuple[int,Coordinates]], maps: NativeSourceMaps | None,
                      goal: str,
                      surface: 'NativeSurfaceProjector | None', seconds: float | None
                      ) -> 'NativeRegionsRelaxed': ...
    def relax_complete(self, regions: list[tuple[tuple[int,...],set[int]]],
                       initial: list[tuple[int,Coordinates]], maps: NativeSourceMaps,
                       goal: str,
                       surface: 'NativeSurfaceProjector | None', layers: int, move_boundary: bool,
                       tangent: bool, seconds: float | None, routed: bool = False
                       ) -> tuple['NativeRegionsRelaxed',Moved,tuple[int,list[int],float] | None,
                                  BaseException | None]:
        """Relax regions inside their fixed rims, then their surroundings.

        Returns the interior relaxation, the surrounding vertices that moved, a projection
        failure of the surroundings and any other refusal of the surroundings.
        """
        ...
    def prepare_polygon(self, maps: NativeSourceMaps | None, seconds: float | None
                        ) -> 'NativePolygonInput': ...
    def fit_path(self, chain: list[int], controls: int, even: bool,
                 maps: NativeSourceConstraints | tuple[tuple[int, Buffer], ...] | None,
                 surrounding: int, seconds: float | None
                 ) -> 'tuple[NativePathFinished, int | None]': ...
    def prepare_path(self, chain: list[int], controls: int, even: bool,
                     maps: NativeSourceMaps | None, seconds: float | None
                     ) -> 'NativePathShape': ...
    def source_constraints(self, maps: NativeSourceMaps, seconds: float | None
                           ) -> NativeSourceConstraints: ...
    def selected_path(self, seconds: float | None) -> tuple[list[int], bool]: ...
    def circle_regions(self, seconds: float | None) -> list[tuple[list[int],list[int]]]: ...
    def stepped_regions(self, maps: NativeSourceMaps, seconds: float | None
                        ) -> list[tuple[list[int],list[int]]]: ...
    def prepare_disk(self, ring: tuple[int,...], faces: set[int],
                     positions: list[tuple[int,Coordinates]], masks: tuple[int,...],goal: str,
                     direct: bool, selected: set[int] | None, seconds: float | None,
                     concave_chart: bool = True, seam_axes: tuple[int, ...] = (),
                     rows: tuple[tuple[int,...],float | None,int,bool] | None = None, material_parent: bool = False,
                     inset: tuple[bool,int | None,bool,bool] | None = None, defer_rows: bool = False,
                     charted: bool | None = None) -> NativeDiskInput: ...
    def goal_facts(self, regions: list[tuple[tuple[int,...],set[int]]], seconds: float | None, inspect_area: bool = True
                   ) -> tuple[bool,set[int],int,int]: ...
    def geometric_constraints(self, axes: tuple[int,...], tolerance: float, seconds: float | None
                              ) -> NativeSourceConstraints: ...
    def validate_coordinates(self, positions: list[tuple[int,Coordinates]], seconds: float | None
                             ) -> tuple[set[int],bool]: ...
    def path_stepped(self, guide: list[int], seconds: float | None) -> bool: ...
    def path_context(self, guide: list[int], seconds: float | None) -> NativePathContext: ...
    def region_graph(self, ring: tuple[int,...], faces: list[int],
                     positions: dict[int,Coordinates], seconds: float | None) -> NativeGraphContext: ...
    def build_band(self, rings: tuple[tuple[int,...],...], faces: list[int],
                   initial: list[tuple[int,Coordinates]], masks: tuple[int,...],
                   density: float, allow_tris: bool, count_target: bool, scan: int, copy: tuple[int,tuple[int,tuple[Coordinates,...],tuple[tuple[int,...],...]]] | None,
                   seconds: float | None) -> NativeBandPlan: ...
    def fill_band(self, band: tuple[list[list[int]],list[int]],
                  copies: list[tuple[int,list[list[int]],list[int]]],
                  initial: list[tuple[int,Coordinates]], masks: list[int], density: float,
                  allow_tris: bool, count_target: bool, scan: int, relax: bool, layers: int,
                  tangent: bool, maps: NativeSourceMaps, measure: tuple[bool,float] | None,
                  seconds: float | None
                  ) -> tuple[NativeComposition,Moved,list['NativeRecoveryRecord'],
                             tuple[tuple[float,float],tuple[float,float]] | None,bool]:
        """Fill a two-rim strip and its mirrored copies as one finished result."""
        ...
    def browse_band(self, browser: 'NativeDensityBrowser', band: tuple[list[list[int]],list[int]],
                    copies: list[tuple[int,list[list[int]],list[int]]],
                    initial: list[tuple[int,Coordinates]], masks: list[int],
                    allow_tris: bool, relax: bool, layers: int, tangent: bool, maps: NativeSourceMaps,
                    walk: tuple[float,int,float | None], bound: tuple[bool,float],
                    images: tuple[int,int] | None, seconds: float | None
                    ) -> tuple[tuple[float,tuple[NativeComposition,Moved,list['NativeRecoveryRecord'],
                                                 tuple[tuple[float,float],tuple[float,float]] | None,bool]] | None,
                               bool,list[float],list[tuple[str,int]],bool,float,bool]:
        """One Denser or Looser step on a two-rim strip, searched wholly in the engine."""
        ...
    def relax_band(self, bands: list[tuple[tuple[tuple[int,...],...],list[int]]],
                   maps: NativeSourceMaps, initial: list[tuple[int,Coordinates]],
                   debug: bool, seconds: float | None
                   ) -> NativeBandRelaxed: ...
    def relax_band_complete(self, bands: list[tuple[tuple[tuple[int,...],...],list[int]]],
                            maps: NativeSourceMaps, initial: list[tuple[int,Coordinates]],
                            debug: bool, layers: int,
                            move_boundary: bool, tangent: bool, seconds: float | None
                            ) -> tuple[NativeBandRelaxed,Moved,tuple[int,list[int],float] | None,
                                       BaseException | None]:
        """Relax a two-rim band between its fixed rims, then its surroundings."""
        ...
    def finish_surroundings(self, source: 'NativeRegionContext', rims: tuple[int,...],
                            replaced: set[int], faces: tuple[int,...], layers: int,
                            move_boundary: bool, maps: NativeSourceMaps,
                            tangent: bool, replacement: bool, seconds: float | None,
                            original_surface: bool = False
                            ) -> tuple[list[tuple[int,Coordinates]],tuple[int,list[int],float] | None]: ...
    def refinish_fill(self, source: 'NativeRegionContext', layers: int, move_boundary: bool,
                      maps: NativeSourceMaps, tangent: bool, original_surface: bool,
                      refresh: bool, settle: bool, seconds: float | None
                      ) -> tuple[Moved,list[Coordinates] | None] | None: ...
    def circle_replace(self, patch: NativeCirclePatch, mode: str, goal: str,
                       maps: NativeSourceMaps, constrained: bool,
                       layers: int, relax: bool, allow_tris: bool, center: Coordinates,
                       target: float, seconds: float | None) -> 'NativeCircleFinished': ...
    def circle_coordinates(self, patch: NativeCirclePatch, goal: str,
                           smooth: bool,
                           maps: NativeSourceMaps, constrained: bool,
                           center: Coordinates, target: float,
                           relax: bool, surrounding_layers: int, tangent: bool,
                           seconds: float | None) -> NativeCircleCoordinates: ...
    def repair_context(self, seconds: float | None) -> NativeRepair: ...
    def border_ring(self, context: NativeRepair, ring: set[int], interior: set[int], layers: int,
                    move_boundary: bool, maps: NativeSourceMaps, originals: Buffer | None,
                    nearby: set[int] | None, preserved: set[int], seconds: float | None
                    ) -> tuple['NativeLocalRelaxation',list[int],list[int],list[int],set[int]]: ...
    def single_sheet(self, ring: tuple[int,...], faces: frozenset[int], seconds: float | None) -> bool: ...
    def fit_connectivity(self, ring: tuple[int,...], members: set[int], faces: tuple[tuple[int,...],...],
                         points: tuple[Coordinates,...], seconds: float | None) -> NativeExpansion: ...
    def valid_repair(self,moved: list[tuple[int,Coordinates]],seconds: float | None) -> bool: ...
    def exterior_contacts(self, faces: set[int],
                          seconds: float | None) -> dict[tuple[int,int],list[float]]: ...
    def repair_intersections(self,members: list[int],seconds: float | None) -> list[tuple[int,Coordinates]]: ...
    def crossing_vertices(self, members: list[int], seconds: float | None) -> list[int]: ...
    def eligible_source_quads(self, faces: list[int], seconds: float | None) -> bool: ...
    def quality(self, faces: list[int], seconds: float | None
                ) -> tuple[float,float,int,int,int,float,float,float,float,float]: ...
    def compose_owned(self, edits: list[NativeEdit], coordinates: list[tuple[int,Coordinates]]
                ) -> tuple['NativeMesh',list[Buffer],list[Buffer],list[Buffer],list[list[int]],
                           list[list[int]],'NativeRegionContext']: ...
    def repositioned(self, mesh: 'NativeMesh') -> 'NativeRegionContext': ...
    def prepared(self, updates: list[tuple[int,Coordinates]], faces: Buffer,
                 vertex_mode: bool, edge_mode: bool
                 ) -> tuple['NativeRegionContext','NativeMesh',Buffer,list[Buffer]]: ...
    def border(self, context: NativeRepair, faces: tuple[int,...], layers: int, move_boundary: bool,
               maps: NativeSourceMaps, originals: Buffer | None,
               preserved: frozenset[int] | None, seconds: float | None
               ) -> tuple['NativeLocalRelaxation',list[int],list[int],list[int],set[int]]: ...
    def smallest(self, edge: int, barriers: set[int], seconds: float | None
                 ) -> tuple[set[int],set[int]] | None: ...
    def recovery(self, faces: set[int], regions: list[tuple[tuple[int,...],list[int]]],
                 maps: NativeSourceMaps, seconds: float | None,
                 original: bool, material_slots: Buffer | None = None) -> 'NativeRecoverySearch': ...
    def browse_fill(self, browser: 'NativeDensityBrowser', faces: set[int],
                    regions: list[tuple[tuple[int,...],list[int]]], maps: NativeSourceMaps,
                    material_slots: Buffer | None, walk: tuple[float,int,float | None],
                    bound: tuple[bool,float], seconds: float | None, plan: 'NativeFillPlan',
                    finish: 'NativeFillFinish', compare_at_one: bool,
                    adapt: bool = False,
                    guide: 'NativeSurfaceProjector | None' = None,
                    density_area: float | None = None,
                    ) -> tuple[tuple[float,'NativeSolved'] | None,bool,list[float],list[tuple[str,int]],bool,float,bool]:
        """One Denser or Looser step searched wholly in the engine.

        `walk` is the station, the direction and a station already known; `bound` says
        whether every trial keeps the selected border and gives its quad bound. Returns
        the chosen target with its finished search, whether the walk reached the known
        station, the targets tried, the refusals met, whether a trial was time-limited
        the density bound the trials established, and whether the budget expired
        before a stop was found.
        """
        ...
    def open_band_rims(self, seconds: float | None) -> list[list[int]] | None: ...
    def bands(self, seconds: float | None) -> list[tuple[list[list[int]],list[int]]] | None: ...
    def manifold(self, vertices: list[int], seconds: float | None) -> bool: ...
    def images(self, regions: list[tuple[tuple[int,...],list[int]]],
               maps: NativeSourceMaps, seconds: float | None, replacement: bool = False
               ) -> list[tuple[list[int],list[int],int,bool]]: ...
    def selected(self, allow_holes: bool, allow_hidden_border: bool, seconds: float | None
                  ) -> list[tuple[list[int],list[int]]]: ...
    def boundary(self, faces: set[int], allow_holes: bool, expand: bool,
                 allow_hidden_border: bool, outer_edges: set[int] | None,
                 seconds: float | None) -> tuple[list[int],list[int]]: ...


class NativeRegionsRelaxed(Protocol):
    missed: int
    outside: int
    started: bool
    conformed: int
    def positions(self) -> list[tuple[int,Coordinates]]: ...


class NativePolygonInput(Protocol):
    def corners(self) -> list[int]: ...
    def sides(self) -> list[list[int]]: ...
    def faces(self) -> set[int]: ...
    def compatible(self, source: NativeRegionContext, maps: NativeSourceMaps | None) -> bool: ...
    def shape(self, angles: float, equal: float, goal: str,
              seconds: float | None) -> 'NativePolygonShape': ...


class NativePolygonShape(Protocol):
    def faces_view(self) -> Buffer: ...
    def prepared(self, source: NativeRegionContext, faces: Buffer, vertex_mode: bool, edge_mode: bool
                 ) -> tuple[NativeRegionContext,'NativeMesh',Buffer,list[Buffer]]: ...
    normal: Coordinates
    missed: int
    outside: int
    started: bool
    def positions(self) -> list[tuple[int,Coordinates]]: ...
    def surface(self) -> 'NativeSurfaceProjector | None': ...
    def boundary(self) -> list[Coordinates]: ...


class NativePathShape(Protocol):
    damaged: bool
    def complete(self, surrounding: int, seconds: float | None) -> 'NativePathFinished': ...


class NativePathFinished(Protocol):
    def checked(self, seconds: float | None
                ) -> tuple[list[tuple[int,Coordinates]], list[int]]: ...
    chain: list[int]
    damaged: bool
    worst: float
    smoothing_folded: bool
    def positions(self) -> list[tuple[int,Coordinates]]: ...
    def smoothing_error(self) -> ValueError | None: ...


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
    tuple[int,int,int,int,bool,bool],tuple[int,int,float,bool,int | None,bool,bool,bool,bool,int | None],
    tuple[tuple[float,float],tuple[float,float],int,int,int] | None]


# One finished fill search: the winner, whether it was time-limited, the trials assessed,
# the selected border's refusal, each layout family tried with the face count of the ones
# that fitted, and the source comparison's count and whether the source was retained.
# A mixed-material fill adds its face slots and what the chosen fill used (coarseness
# levels, whether any part was replaced, the first level settled on).
type NativeSolved = tuple[NativeRecoveryWinner | None,bool,int,BaseException | None,
                          list[tuple[str,int | None]],tuple[int,bool,int] | None,
                          tuple[list[int],tuple[list[int],bool,int | None]] | None,
                          tuple[Moved,int,int,bool,int,bool] | None]
# How each disk is planned (mode, loops, goal, Flat fallback, Relax Interior, coarseness,
# automatic coarseness, guided search) and how a fill is finished and searched (seam axes,
# surrounding layers, Relax Boundary, tangent surroundings, border
# changes, winner-only smoothing, Allow Tris).
type NativeFillPlan = tuple[str,int | None,str,bool,bool,int,bool,bool]
type NativeFillFinish = tuple[tuple[int,...],int,bool,bool | None,bool,bool,bool]


class NativeRecoverySearch(Protocol):
    def take(self, minimal_only: bool) -> NativeRecoveryCandidate | None: ...
    def solve(self, mode: str, loops: int | None, goal: str, flat_fallback: bool,
              partial: bool, relax: bool, spacing: int, automatic: bool, guided: bool,
              axes: tuple[int,...], layers: int, move_boundary: bool, tangent: bool | None,
              density: tuple[float,int] | None, guide: 'NativeSurfaceProjector | None',
              selected_first: bool = False, changes: bool = True, relax_winner: bool = False,
              compare_source: bool = False, allow_tris: bool = False, alt_density: bool = False,
              adapt: bool = False, density_area: float | None = None) -> NativeSolved:
        """Run the whole border search and return its finished winner.

        The engine owns the candidates, each disk's layout families, finishing, scoring,
        the refinement window and the deadline. With `selected_first` a filled selected
        border ends the search; without `changes` only that
        border is tried. Also returned: whether the search was time-limited, the trials
        assessed, the selected border's refusal and each layout family tried with its
        fitted face count, if any. With `compare_source` a replacement must beat the valid
        all-quad source. The comparison reports the number of distinct layouts, whether
        the source was retained, and its face count. `relax_winner` smooths only the winner.
        """
        ...


class NativeLocalRelaxation(Protocol):
    def phase_border(self, phase:NativeRegionContext, repair: NativeRepair, maps: NativeSourceMaps,
                     originals: Buffer, vertices: Buffer, excluded: set[int], protected: set[int],
                     boundary: list[int], seconds: float | None
                     ) -> tuple['NativeLocalRelaxation',list[int]]: ...
    def set_source_reflection(self, groups: list[list[tuple[int,int]]], hidden: list[int],
                              open_rim: list[int], active: set[int] | None, boundary: list[int],
                              tolerance: float, base: Moved) -> None: ...
    def set_source_reference(self, mesh: 'NativeMesh', complete: Moved,
                             seconds: float | None) -> None: ...
    def source_tolerance(self, ring: tuple[int,...], seconds: float | None) -> float: ...
    def run_source(self, tolerance: float, tangent: bool, nearby: tuple[int,...],
                   preserved: frozenset[int], seconds: float | None
                   ) -> tuple[Moved,tuple[int,list[int],float] | None]: ...


class NativeArea(Protocol):
    def fit_projected(self, positions: Buffer, targets: Moved, center: Coordinates,
                      normal: Coordinates, target: float, guide: 'NativeSurfaceProjector',
                      strength: float, maps: tuple[tuple[int,dict[int,int]],...],
                      order: list[tuple[int,Coordinates,int]], seconds: float | None
                      ) -> tuple[Moved,int,int]: ...
    def fit(self, positions: Buffer, targets: Moved, center: Coordinates, normal: Coordinates,
            target: float, seconds: float | None) -> Moved: ...
    def measure(self, positions: Buffer) -> float: ...


type NativeGraph = tuple[list[Coordinates], list[list[int]], list[bool], list[int],
                         list[tuple[int, int]], list[int], list[list[int]], list[int]]
type GraphInput = tuple[tuple[Coordinates, ...], tuple[tuple[int, ...], ...], tuple[bool, ...],
                        tuple[int, ...], tuple[tuple[int, int], ...], tuple[int, ...],
                        tuple[tuple[int, ...], ...], tuple[int, ...]]


type BoundaryInput = tuple[tuple[Coordinates, ...], tuple[tuple[int, ...], ...], tuple[bool, ...],
                           tuple[int, ...], tuple[tuple[int, int], ...], tuple[int, ...],
                           tuple[tuple[int, ...], ...]]
type NativeBoundary = tuple[list[Coordinates], list[int], list[int], bool, bool,
                            list[tuple[int, int]], list[tuple[int, Coordinates]], list[list[int]],
                            list[tuple[int, int]]]


class NativeDeferredQueue(NativeRanker, Protocol):
    def take_ready(self, admit: bool = True) -> NativeExpansion | None: ...
    def close(self) -> None: ...
    @property
    def generated(self) -> int: ...
    @property
    def active_jobs(self) -> int: ...


class NativeFullPlan(Protocol):
    def poles(self, counts: tuple[int, ...], eligible: bool, chords: list[tuple[int, int]],
              seconds: float | None) -> 'NativePreviewPortfolio': ...
    def sectors(self, seconds: float | None) -> 'NativePreviewPortfolio': ...
    def clipped(self, counts: tuple[int, ...], eligible: bool, open_rim: bool,
                chords: list[tuple[int, int]], seconds: float | None
                ) -> 'NativePreviewPortfolio | None': ...
    @property
    def initial_count(self) -> int: ...
    @property
    def deferred_partitions(self) -> int: ...
    def deferred_queue(self, seconds: float | None, masks: tuple[int, ...],
                       tolerance: float) -> NativeDeferredQueue: ...
    def grid_queue(self, seconds: float | None, masks: tuple[int, ...],
                   tolerance: float) -> NativeDeferredQueue: ...


class NativePreviewPortfolio(NativePreviewGeometry,Protocol):
    def fit_queue(self, indices:list[int], seconds:float | None, masks:tuple[int,...],
                  tolerance:float) -> 'NativePreviewFits': ...
    @property
    def limited(self) -> bool: ...
    def rows(self) -> list[tuple[
            int, tuple[FlowMetrics,tuple[float,float,float]], bool, bool,
            tuple[NativeExpansion,tuple[FlowMetrics,tuple[float,float,float]]] | None]]: ...


class NativePreviewFits(NativeRanker, Protocol):
    def take_ready(self) -> tuple[int, NativeExpansion,
                                  tuple[FlowMetrics, tuple[float,float,float]]] | None: ...
    def close(self) -> None: ...
    @property
    def active_jobs(self) -> int: ...


class NativeSurfaceProjector(Protocol):
    def polish_expansion(self, candidate: NativeExpansion,
                         outside: tuple[dict[int,Coordinates],tuple[tuple[int, ...], ...],
                                        list[NativePort]],
                         boundary: tuple[Coordinates, ...], strength: float,
                         masks: tuple[int, ...], tolerance: float,
                         seconds: float | None
                         ) -> tuple[NativeExpansion,tuple[FlowMetrics,tuple[float,float,float]],
                                    int,int] | None: ...
    def complete_expansion(self, candidate: NativeExpansion, boundary: tuple[Coordinates, ...],
                           strength: float, masks: tuple[int, ...], tolerance: float,
                           seconds: float | None) -> tuple[NativeExpansion,int,int] | None: ...
    def project_expansion(self, candidate: NativeExpansion, boundary: tuple[Coordinates, ...],
                          strength: float, masks: tuple[int, ...], tolerance: float, partial: bool,
                          seconds: float | None) -> tuple[NativeExpansion,int] | None: ...
    @property
    def distance(self) -> float: ...
    def project(self, points: list[Coordinates], strength: float,
                seconds: float | None) -> tuple[list[Coordinates], int, int]: ...


class NativeGoalProjection(Protocol):
    def complete(self, candidate: NativeExpansion, seconds: float | None
                 ) -> tuple[NativeExpansion,int,int,float] | None: ...
    def polish(self, candidate: NativeExpansion, boundary: NativeSearchBoundary,
               seconds: float | None
               ) -> tuple[NativeExpansion,tuple[FlowMetrics,tuple[float,float,float]],int,int
                          ] | None: ...
    def project(self, candidate: NativeExpansion,
                seconds: float | None) -> tuple[NativeExpansion,int] | None: ...
    def with_seam(self, axes: tuple[int, ...], tolerance: float) -> 'NativeGoalProjection':
        """The same goal, refusing results with a face across one of these mirror planes."""
        ...
    def seam_axes(self) -> list[int]: ...


class NativeDomeProjector(Protocol):
    def project(self, points: list[Coordinates], strength: float,
                seconds: float | None) -> list[Coordinates]: ...
    def project_expansion(self, candidate: NativeExpansion, boundary: tuple[Coordinates, ...],
                          strength: float, masks: tuple[int, ...], tolerance: float, partial: bool,
                          seconds: float | None) -> tuple[NativeExpansion,int] | None: ...


class NativeRimQueue(Protocol):
    def density_partitions(self,target: float,limit: int) -> list[tuple[int,int]]: ...
    def set_triangle(self, rim: tuple[Coordinates,...], corner: int) -> None: ...
    def set_goal(self, goal: NativeGoalProjection) -> None: ...
    def circle_grid_retained(self, graph: NativeGraphContext, ring: tuple[int,...],
                             masks: tuple[int,...], tolerance: float, circular: bool,
                             width: int | None) -> tuple[bool,NativeExpansion | None]: ...
    def circle_grid(self, graph: GraphInput, ring: tuple[int, ...], masks: tuple[int, ...],
                    tolerance: float, circular: bool,
                    width: int | None) -> tuple[bool,NativeExpansion | None]: ...
    def compose(self, boundary: int, points: tuple[Coordinates, ...],
                faces: tuple[tuple[int, ...], ...], core: tuple[int, ...]) -> None:
        """Join each grid to these outer rings before it is mapped, ranked and returned."""
        ...
    def best_grid(self, normal: Coordinates, masks: tuple[int, ...],
                  tolerance: float,
                  fans: tuple[tuple[int, ...],bool,bool,list[tuple[int,int]]] | None = None
                  ) -> tuple[bool,tuple[NativeExpansion,float,int,int] | None]: ...
    def density_plan(self, target: int, masks: tuple[int, ...],
                     tolerance: float) -> 'NativeDensityPlan': ...
    def next(self) -> list[tuple[int,int]]: ...
    def done(self) -> bool: ...


class NativeDensityQueue(Protocol):
    def limit_error(self, error: float) -> None: ...
    def take_ready(self) -> tuple[int,NativeExpansion] | None: ...
    def quality(self, candidate: NativeExpansion,
                target_area: float | None) -> tuple[float,float,float,float,float]: ...
    def close(self) -> None: ...


class NativeDensityQueues(Protocol):
    def queue(self,normal: Coordinates,masks: tuple[int, ...],tolerance: float,
              seconds: float | None,
              near: bool,source: tuple[int, tuple[Coordinates, ...],
                                       tuple[tuple[int, ...], ...]] | None,
              direction: tuple[int,float] | None = None
              ) -> NativeDensityQueue: ...


class NativeDensityPlan(NativeDensityQueues,Protocol):
    def search(self, normal: Coordinates, masks: tuple[int,...], tolerance: float,
               reference: int, factor: float, target: int,
               source: 'tuple[int,tuple[Coordinates,...],tuple[tuple[int,...],...]] | NativeExpansion | None',
               goal: 'NativeGoalProjection | None', chart: 'NativeSurfaceCoordinates | None',
               strength: float, seconds: float | None) -> tuple[NativeExpansion,bool]: ...


class NativeSurfaceCoordinates(Protocol):
    def keys(self) -> list[int]: ...
    def masks(self) -> list[int]: ...
    def rim(self) -> list[Coordinates]: ...
    def with_boundary(self, ring: tuple[Coordinates, ...], strength: float,
                      seconds: float | None) -> 'NativeSurfaceCoordinates | None': ...
    def with_seam(self, axes: tuple[int, ...], tolerance: float) -> 'NativeSurfaceCoordinates':
        """The same chart, refusing mappings with a face across one of these mirror planes."""
        ...
    def seam_axes(self) -> list[int]: ...
    def polish_expansion(self,candidate: NativeExpansion,
                         outside: tuple[dict[int,Coordinates], tuple[tuple[int, ...], ...],
                                        list[NativePort]],
                         strength: float,seconds: float | None
                         ) -> tuple[NativeExpansion, tuple[FlowMetrics,tuple[float,float,float]],
                                    int] | None: ...
    def polish_geometry(self,points: tuple[Coordinates, ...],faces: tuple[tuple[int, ...], ...],
                        outside: tuple[dict[int,Coordinates], tuple[tuple[int, ...], ...],
                                       list[NativePort]],
                        strength: float,seconds: float | None
                        ) -> tuple[NativeExpansion, tuple[FlowMetrics,tuple[float,float,float]],
                                   int] | None: ...
    def pullback_steps(self, points: tuple[Coordinates, ...], shifts: tuple[Coordinates, ...],
                       strength: float, seconds: float | None) -> list[Coordinates]: ...
    def layout_quality(self, points: tuple[Coordinates, ...], faces: tuple[tuple[int, ...], ...],
                       strength: float, seconds: float | None) -> float | None: ...
    def metric_samples(self, points: tuple[Coordinates, ...], strength: float,
                       seconds: float | None) -> list[tuple[Coordinates, Coordinates] | None]: ...
    def preview(self, points: tuple[Coordinates, ...], faces: tuple[tuple[int, ...], ...],
                strength: float,
                seconds: float | None) -> tuple[list[Coordinates],list[list[int]]] | None: ...
    def project_expansion(self, candidate: NativeExpansion, strength: float,
                          seconds: float | None) -> NativeExpansion | None: ...
    def smooth(self, faces: tuple[tuple[int, ...], ...], fixed: tuple[int, ...], strength: float,
               seconds: float | None) -> tuple[list[Coordinates], list[list[int]]] | None: ...
    def coordinates(self) -> tuple[list[int], list[Coordinates], list[int]]: ...
    def valid(self, points: tuple[Coordinates, ...], faces: tuple[tuple[int, ...], ...],
              strength: float, seconds: float | None) -> bool: ...
    def project(self, points: tuple[Coordinates, ...], faces: tuple[tuple[int, ...], ...],
                strength: float,
                seconds: float | None) -> tuple[list[Coordinates], list[list[int]]] | None: ...


class NativeMesh(Protocol):
    """Owned input buffers and lazily constructed incidence in source edge order."""
    def __init__(self, positions: Buffer, edges: Buffer, offsets: Buffer, corners: Buffer,
                 corner_edges: Buffer) -> None: ...
    def with_updates(self, updates: list[tuple[int,Coordinates]]) -> tuple['NativeMesh',Buffer]: ...
    def region_context(self, flags: list[Buffer], seconds: float | None) -> NativeRegionContext: ...
    def relax_outward(self, context: NativeRepair, ring: list[int], interior: set[int],
                      layers: int, move_boundary: bool, maps: NativeSourceMaps,
                      seconds: float | None) -> Moved: ...
    def local_relaxation(self, moving: list[int], extras: list[int],
                         neighbors: dict[int,list[int]] | None, seconds: float | None
                         ) -> NativeLocalRelaxation: ...
    def inner_targets(self, faces: list[int], ring: list[int], fixed: list[tuple[int,Coordinates]],
                      hidden_vertices: Buffer, hidden_edges: Buffer, hidden_faces: Buffer,
                      seconds: float | None) -> tuple[list[tuple[int,Coordinates]],int]: ...
    def surface_projector(self, hidden_vertices: Buffer, hidden_faces: Buffer, region: list[int],
                          boundary: list[Coordinates], normal: Coordinates, factor: float,
                          local_only: bool, seconds: float | None) -> 'NativeSurfaceProjector': ...
    def boundary_variants(self, faces: list[int], hidden: Buffer,
                          seconds: float | None) -> list[list[int]]: ...
    def border_recoveries(self, faces: list[int], hidden: Buffer, seconds: float | None,
                          singles_first: bool, original: bool) -> NativeBorderRecoveries: ...
    def surface_coordinates(self, ring: tuple[int, ...], faces: list[int], normal: Coordinates,
                            masks: tuple[int, ...], moved: dict[int, Coordinates],
                            seconds: float | None,
                            concave_chart: bool = True) -> 'NativeSurfaceCoordinates | None': ...
    def with_positions(self, positions: Buffer) -> 'NativeMesh': ...
    def adaptive_context(self, ring: tuple[int,...], hidden: Buffer,
                         seconds: float | None) -> NativeGraphContext: ...
    def manifold_flags(self) -> bytes: ...
    def incident_vertex_buffers(self) -> list[Buffer]: ...
    def incident_face_buffers(self) -> tuple[Buffer, Buffer]: ...
    def measure_surface(self, faces: list[int],
                        seconds: float | None) -> tuple[float, float, tuple[float, float, float]]: ...
    def circle_patch(self, ring: list[int], faces: list[int],
                     seconds: float | None) -> NativeCirclePatch: ...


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
    constraint_face: NativeFaceFailure | None
    pinned_face: tuple[bool, tuple[Coordinates, ...], Coordinates, float] | None
    conform_face: tuple[tuple[int, ...], tuple[Coordinates, ...], Coordinates, float] | None
    band_steps: tuple[NativeBandStep, ...] | None
    repair_phase: tuple[NativeComposition, set[int]] | None


type RawPoint = Sequence[float]
type RawFace = tuple[Sequence[RawPoint], RawPoint, float]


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
    def constraint_face(self) -> RawFace | None: ...
    @property
    def pinned_face(self) -> tuple[bool, Sequence[RawPoint], RawPoint, float] | None: ...
    @property
    def conform_face(self) -> tuple[Sequence[int], Sequence[RawPoint], RawPoint, float] | None: ...
    @property
    def band_steps(self) -> Sequence[tuple[float, RawFace | None]] | None: ...
    @property
    def repair_phase(self) -> tuple[NativeComposition, set[int]] | None: ...


NO_FAILURE = NativeFailure(False, None, None, None, None, None, False, False, None, False,
                           False, 0, None, 0, None, None, None, None, None, None)


def failure_details(error: BaseException) -> NativeFailure:
    """What the engine recorded about a failure it raised; defaults for any other exception."""
    details = None if engine is None else engine.failure_details(error)
    if details is None:
        return NO_FAILURE

    def coordinate(point: RawPoint) -> Coordinates:
        return point[0], point[1], point[2]

    def points(rows: Sequence[RawPoint]) -> tuple[Coordinates, ...]:
        return tuple(coordinate(point) for point in rows)

    def face(value: RawFace) -> NativeFaceFailure:
        return points(value[0]), coordinate(value[1]), value[2]

    outcome, owner = details.repair_outcome, details.repair_owner
    repair = (None if outcome is None or owner is None else NativeRepairFailure(
        outcome[0], outcome[1], outcome[2], tuple(outcome[3]), outcome[4], owner))
    projection = details.projection_failure
    pinned, conform, steps = details.pinned_face, details.conform_face, details.band_steps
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
        constraint_face=None if details.constraint_face is None else face(details.constraint_face),
        pinned_face=(None if pinned is None
                     else (pinned[0], points(pinned[1]), coordinate(pinned[2]), pinned[3])),
        conform_face=(None if conform is None else (
            tuple(conform[0]), points(conform[1]), coordinate(conform[2]), conform[3])),
        band_steps=(None if steps is None else tuple(
            (step, None if failed is None else face(failed)) for step, failed in steps)),
        repair_phase=details.repair_phase)

class NativeSolveError(ValueError):
    """The extension's numerical failure; only the extension raises it."""
    job_id: int | None = None  # The failed queue admission; None outside a queue.


# The exported interface this code expects. Raise it here and in `native/src/lib.rs`
# whenever an exported function, class method or their arguments change, so a deployed
# engine built from older source is refused at load instead of failing inside an operation.
INTERFACE = 108


class NativeDigest(Protocol):
    def update(self, data: bytes, /) -> None: ...
    def digest(self) -> bytes: ...


class NativeDensityBrowser(Protocol):
    def walk(self,station: float,scan: int,known: float | None,
             fit: Callable[[float,float,float],tuple[tuple[float,float,int,int,int] | None,bool,float]]
             ) -> tuple[float | None,bool]: ...


@runtime_checkable
class Engine(Protocol):
    """The functions the native `_analysis` extension exports; see `provides_engine`."""
    __file__: str
    INTERFACE: int
    def set_fill_elapsed(self, elapsed: float | None, first_valid: bool = False) -> None: ...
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
    def GoalProjection(self, boundary: tuple[Coordinates, ...], strength: float,
                       masks: tuple[int, ...], tolerance: float, partial: bool,
                       surface: NativeSurfaceProjector | None = None,
                       dome: NativeDomeProjector | None = None,
                       flat_normal: Coordinates | None = None) -> NativeGoalProjection: ...
    def DomeProjector(self, center: Coordinates, normal: Coordinates, radius_squared: float,
                      height: float, boundary: tuple[Coordinates, ...] = (),
                      seconds: float | None = None) -> NativeDomeProjector: ...
    def EarPositions(self, graph: GraphInput, ring: tuple[int, ...], normal: Coordinates,
                     masks: tuple[int, ...], tolerance: float,
                     seconds: float | None, physical: dict[int, Coordinates] | None = None
                     ) -> NativeEarPositions: ...
    def circularize(self, graph: GraphInput, ring: tuple[int, ...],
                    points: tuple[Coordinates, ...], faces: tuple[tuple[int, ...], ...],
                    seconds: float | None) -> list[Coordinates]: ...
    def score_layout(self, points: Buffer, faces: list[tuple[int, ...]], boundary: int,
                     seconds: float | None) -> float: ...
    def SurfaceProjector(self, positions: Buffer, offsets: Buffer, corners: Buffer,
                         hidden_vertices: Buffer, hidden_faces: Buffer, region: list[int],
                         boundary: list[Coordinates], normal: Coordinates, factor: float,
                         local_only: bool, seconds: float | None) -> 'NativeSurfaceProjector': ...
    def RimQueue(self, points: tuple[Coordinates, ...],
                 neighbors: tuple[tuple[tuple[Coordinates, bool], ...], ...], degrees: list[int],
                 open_edges: list[bool], hints: tuple[tuple[int,int], ...],
                 chart: NativeSurfaceCoordinates | None, strength: float, seconds: float | None,
                 relax: bool) -> 'NativeRimQueue': ...
    def CoarseQueue(
            self, boundary: tuple[Coordinates, ...], normal: tuple[float, ...],
            outside: tuple[dict[int, Coordinates], tuple[tuple[int, ...], ...], list[NativePort]],
            levels: tuple[int, ...], masks: tuple[int, ...] = (), tolerance: float = 1e-5,
            seconds: float | None = None, regular_only: bool = False,
            spec_limit: int | None = None) -> NativeCoarseQueue: ...
    def density_quality(self, points: tuple[Coordinates, ...], faces: tuple[tuple[int, ...], ...],
                        target_area: float | None) -> tuple[float, float, float, float, float]: ...
    def reflection_maps(self, points: tuple[Coordinates, ...], faces: tuple[tuple[int, ...], ...],
                        masks: tuple[int, ...], tolerance: float,
                        seconds: float | None) -> list[list[int]] | None: ...
    def repair_faces_valid(self, layout: NativeExpansion | tuple[int,tuple[Coordinates,...],tuple[tuple[int,...],...]],
                           normal: Coordinates, seconds: float | None) -> bool: ...
    def retains_reflection(self, layout: NativeExpansion, masks: tuple[int,...], tolerance: float,
                           seconds: float | None) -> bool: ...
    def DensityBrowser(self) -> NativeDensityBrowser: ...
    def InsetCache(self) -> object: ...
    def inset_search(self, queue: NativeRimQueue,
                     source: NativeExpansion | tuple[int,tuple[Coordinates,...],tuple[tuple[int,...],...]] | None,
                     normal: Coordinates, masks: tuple[int,...], tolerance: float,
                     chart: NativeSurfaceCoordinates | None, strength: float,
                     goal: NativeGoalProjection | None, fine_end: bool, reference: int,
                     factor: float, scan: int, relax: bool, baseline: tuple[float,float] | None,
                     seconds: float | None, source_surface: RelaxSurface | None = None, cache: object | None = None
                     ) -> tuple[NativeExpansion,tuple[NativeExpansion,NativeExpansion] | None] | None: ...
    def fan_center(self, ring: tuple[Coordinates, ...], normal: Coordinates) -> Coordinates: ...
    def fixed_rings(self, ring: tuple[Coordinates,...], normal: Coordinates, loops: int, mixed: bool,
                    depth: float, seconds: float | None) -> tuple[NativeExpansion,list[int]]: ...
    def loops_layout(self, ring: tuple[Coordinates, ...], normal: Coordinates,
                     loops: int, mixed: bool,
                     queue: NativeRimQueue | None, reference: int | None, masks: tuple[int, ...], tolerance: float,
                     chart: NativeSurfaceCoordinates | None, strength: float,
                     seam_axes: tuple[int, ...], seconds: float | None, goal: NativeGoalProjection | None = None
                     ) -> NativeExpansion | None:
        """The first admitted fill with exactly this many rings; see concentric_grid.rs."""
        ...
    def minimum_quads(self, ring: tuple[Coordinates, ...], normal: Coordinates,
                      seconds: float | None) -> list[list[int]] | None: ...
    def smooth_patch(self, boundary: int, points: tuple[Coordinates, ...],
                     faces: tuple[tuple[int, ...], ...], masks: tuple[int, ...], tolerance: float,
                     fixed: tuple[int, ...], seconds: float | None, source_surface: RelaxSurface | None = None
                     ) -> tuple[list[Coordinates] | None, str, int | None, int]:
        """Surface-preserving smoothing: points, or a refusal message, its invalid face and reasons."""
        ...
    def mesh_reflection_maps(self, mesh: NativeMesh, masks: tuple[int,...], tolerance: float,
                            seconds: float | None) -> list[bytes | None]: ...
    def selected_rows(self, selected: Buffer, hidden: Buffer) -> list[int]: ...
    MeshInput: type[NativeMesh]
    RegionContext: type[NativeRegionContext]
    def circle_fit(self, positions: Buffer, radius: float) -> list[Coordinates]: ...
    def has_clipped_grid(self, counts: tuple[int, ...], eligible: bool, open_rim: bool,
                         chords: list[tuple[int,int]], seconds: float | None) -> bool: ...
    def concentric_candidate(
            self, ring: tuple[Coordinates,...], normal: Coordinates, masks: tuple[int,...],
            tolerance: float, seconds: float | None, chart: NativeSurfaceCoordinates | None = None,
            strength: float = 1.) -> NativeExpansion | None: ...
    def concentric_layout(
            self, points: tuple[Coordinates, ...], normal: Coordinates, mixed: bool,
            seconds: float | None, max_layers: int | None = None
            ) -> tuple[list[list[float]], list[list[int]], list[int]]: ...
    def graph_prepared(self, graph: GraphInput, count: int,
                       removed: tuple[set[int], set[int], set[int]],
                       positions: dict[int, Coordinates]) -> NativeGraph: ...
    def graph_with_face(self, graph: GraphInput, face: tuple[int, ...], remove_face: int | None,
                        remove_edge: frozenset[int] | None) -> NativeGraph: ...
    def retained_boundary(self, graph: BoundaryInput, ring: tuple[int, ...],
                          seconds: float | None) -> NativeSearchBoundary: ...
    def adaptive_boundary(self, graph: BoundaryInput, ring: tuple[int, ...], seconds: float | None,
                          physical: dict[int,Coordinates] | None = None) -> NativeBoundary: ...
    def tessellate(self, positions: Buffer, offsets: Buffer,
                   corners: Buffer) -> tuple[bytes, bytes]: ...
    def PolygonArea(self, vertices: int, offsets: Buffer, corners: Buffer) -> NativeArea: ...
    def Diffusion(self, mesh: NativeMesh, tolerance: float) -> NativeDiffusion: ...
    def Region(self) -> NativeRegion: ...
    RepairPlan: type[NativeRepairPlan]
    def Orbits(self) -> NativeOrbits: ...
    def material_reflect(self, points: tuple[Coordinates,...], faces: tuple[tuple[int,...],...], mask: int) -> tuple[list[Coordinates],list[list[int]]]: ...
    def nearest_rows(self, source: Buffer, queries: Buffer) -> list[int]: ...
    def attribute_samples(self, points: Buffer, offsets: Buffer, corners: Buffer, queries: Buffer,
                          preferred: Buffer, selected: list[int] | None
                          ) -> tuple[list[int], list[Coordinates]]: ...
    def matching_faces(self, donors: Buffer, donor_offsets: Buffer, points: Buffer,
                       offsets: Buffer, rows: Buffer) -> list[bool]: ...
    def material_domains(self, faces: list[list[int]], labels: list[int],
                         seconds: float | None = None) -> list[tuple[list[int],list[int]]]: ...
    def density_stop(self, rows: list[tuple[float,float,int,int,int]], origin: float, scan: int) -> int | None: ...

    def density_neighborhoods(self, station: float, scan: int) -> list[tuple[float,float,float]]: ...

    def material_strips(self, rim: int,
                        source: tuple[tuple[Coordinates,...],tuple[tuple[int,...],...],tuple[int,...]],
                        masks: tuple[int,...],target: float,seconds: float | None
                        ) -> tuple[list[tuple[list[Coordinates],list[list[int]],list[int]]],bool]: ...
    def material_crossings(self, rim: int,
                           source: tuple[tuple[Coordinates,...],tuple[tuple[int,...],...],tuple[int,...]],
                           trial: tuple[tuple[Coordinates,...],tuple[tuple[int,...],...]],seconds: float | None
                          ) -> tuple[list[Coordinates],list[int]] | None: ...
    def material_repairs(self, groups: list[list[int]], failed: list[int]) -> list[list[int]]: ...
    def material_choices(self, families: list[list[int]], failed: list[int], parts: int, scan: bool,
                         density: bool) -> list[list[int]]: ...
    def material_assemble(self, ring: list[int], positions: dict[int,Coordinates],
                          pieces: list[tuple[NativeMaterialPiece,NativeMaterialPiece,int]],
                          choices: list[list[int]]
                          ) -> list[tuple[list[Coordinates],list[list[int]],list[int]]]: ...
    def material_diagonals(self, faces: list[tuple[list[int],int]], missing: list[tuple[list[int],int]],
                           points: dict[int,Coordinates]) -> int | None: ...
    def material_layout(self, boundary: int,
                        layouts: list[tuple[tuple[Coordinates,...],tuple[tuple[int,...],...],tuple[int,...]]],
                        outside: tuple[dict[int,Coordinates],tuple[tuple[int,...],...],list[NativePort]],
                        seconds: float | None, masks: tuple[int,...], tolerance: float, target: float | None,
                        guide: tuple[tuple[Coordinates,...],tuple[tuple[int,...],...]] | None, fitted: tuple[int,...] = ()) -> tuple[int,list[Coordinates],bool]: ...
    def rank_quad_candidates(self, inputs: list[CandidateGeometry],
                             outside: dict[int, tuple[float, float, float]],
                             faces: tuple[tuple[int, ...], ...], ports: list[NativePort],
                             seconds: float | None = None
                             ) -> list[tuple[FlowMetrics, tuple[float, float, float]]]: ...
    def LayoutQueue(self, seconds: float | None = None, capacity: int = 64, screen: bool = False,
                    validate_quads: bool = False, masks: tuple[int, ...] = (),
                    tolerance: float = 1e-5) -> NativeLayoutQueue: ...
    def FullResolutionQueue(self, ring: list[tuple[float, float, float]],
                            normal: tuple[float, ...],
                            flow: tuple[dict[int, tuple[float, float, float]],
                                        tuple[tuple[int, ...], ...], list[NativePort]],
                            seconds: float | None = None, capacity: int = 64, screen: bool = False,
                            validate_quads: bool = False, masks: tuple[int, ...] = (),
                            tolerance: float = 1e-5
                            ) -> NativeFullResolutionQueue: ...
    def score_candidates(self, inputs: list[
            tuple[tuple[tuple[float, float, float], ...], tuple[tuple[int, ...], ...]]],
                         outside: dict[int, tuple[float, float, float]],
                         faces: tuple[tuple[int, ...], ...], ports: list[NativePort],
                         seconds: float | None = None) -> list[FlowMetrics]: ...
    def solve_diffusion(self, diagonal: list[float], adjacent: list[list[tuple[int, float]]],
                        rhs: list[tuple[float, ...]], tolerance: float,
                        seconds: float | None) -> list[list[float]]: ...
    def candidate_possible(self, points: CoordinateRows, faces: tuple[tuple[int, ...], ...],
                           normal: tuple[float, ...], seconds: float | None) -> bool: ...
    def intrinsic_faces(self, points: Buffer, offsets: Buffer,
                        seconds: float | None) -> list[int]: ...
    def boundary_partitions(self, points: CoordinateRows, valences: list[int],
                            reductions: tuple[int, ...],
                            seconds: float | None) -> list[list[tuple[float, int, int, int]]]: ...
    def quad_checks(self, points: CoordinateRows, faces: tuple[tuple[int, ...], ...],
                    normal: tuple[float, ...],
                    seconds: float | None) -> tuple[bool, list[tuple[int, float]]] | None: ...
    def trial_checks(self, points: CoordinateRows, faces: tuple[tuple[int, ...], ...],
                     normal: tuple[float, ...], seconds: float | None) -> bool | None: ...
    def set_surface_tolerance(self,value: float) -> float: ...
    def band_valid(self, layout: tuple[int,tuple[Coordinates,...],tuple[tuple[int,...],...]],
                   seconds: float | None) -> bool: ...
    def flat_frame(self, points: tuple[Coordinates, ...], ids: tuple[int, ...],
                   seconds: float | None) -> tuple[Coordinates, Coordinates, bool]: ...
    def checked_faces(self, points: tuple[Coordinates, ...], faces: tuple[tuple[int, ...], ...],
                      normal: tuple[float, ...] | None,
                      seconds: float | None) -> tuple[bool, list[list[int]] | None]: ...
    def expand_coarse(self, points: tuple[Coordinates, ...], faces: tuple[tuple[int, ...], ...],
                      boundary: tuple[Coordinates, ...], starts: tuple[int, ...], spacing: int,
                      seconds: float | None
                      ) -> tuple[list[Coordinates], list[tuple[int, int, int, int]]] | None: ...
    def suspect_indexed(self, normal: tuple[float, ...], areas: list[float],
                        points: CoordinateRows,
                        faces: tuple[tuple[int, ...], ...]) -> list[int]: ...
    def free_face_set(self, values: Buffer) -> int | None: ...
    def face_cycle_keys(self, cycles: list[tuple[int, ...]]) -> list[list[int]]: ...
    def suspect_faces(self, normals: list[tuple[float, ...]], areas: list[float],
                      polygons: list[list[tuple[float, ...]]]) -> list[int]: ...
    def RotationPlan(self, boundary: int, points: tuple[tuple[float, float, float], ...],
                     faces: tuple[tuple[int, ...], ...], masks: tuple[int, ...],
                     seconds: float | None = None) -> NativeRotationPlan: ...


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
