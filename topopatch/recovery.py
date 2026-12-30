# SPDX-License-Identifier: CC0-1.0
"""Reuse completed configurations and preserve usable results during adjustment failures."""
from . import candidate_audit, preferences
from array import array
from pathlib import Path
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import wraps
import json
import numpy as np
from typing import TYPE_CHECKING
from uuid import uuid4
import bmesh
import bpy
from bmesh.types import BMesh
from bpy.app.handlers import persistent
from bpy.types import Context, Mesh, Object
from bpy.ops import OperatorResult
from .batch_arrays import Flags, Floats, Integers, integer_list
from .batch_data import CoordinatePlan
from .fill_settings import SIMPLE, Automatic, Scan, read_coarseness, read_scan, stored_level
from .analysis_engine import NativeFinish, using_native
from .development import Json, checkpoint, decoded_object, event, keywords, read_json
from .mesh_utils import HistoryRecord, SavedSelectionState, edit_mesh
from . import density_policy, fill_score, interiors, score_weights
from . import recovery_identity
from . import result_quality
from . import mesh_snapshot
from . import recovery_mesh
from . import patch_result
from . import batch_input
from .publication import Publication
from .adaptive_topology import boundary_topology
from .batch_rebuild import publication_quality
from .diagnostics import PublicationComparison

if TYPE_CHECKING:
    from .diagnostics import DensityFit, DiagnosticOperator


def same_fill_request(previous: str, current: str) -> bool:
    """More Time may compare its new mesh to the ordinary winner under identical geometry settings."""
    if '"extended_fill_search"' not in previous and '"extended_fill_search"' not in current:
        return False
    a = read_json(previous)
    b = read_json(current)
    assert decoded_object(a) and decoded_object(b)
    _ = a.pop('extended_fill_search',None)
    _ = b.pop('extended_fill_search',None)
    return a==b


def same_unpolished_fill(previous: str, current: str) -> bool:
    """Whether two results differ at most in how Relax Interior smoothed the published fill."""
    a,b = read_json(previous),read_json(current)
    assert decoded_object(a) and decoded_object(b)
    for name in ('relax_interior','least_stretch'):
        _ = a.pop(name,None)
        _ = b.pop(name,None)
    return a==b


class StaleCache(ValueError):
    """A cached state no longer matches the object; it is dropped before anything is written."""


@dataclass(frozen=True, slots=True)
class RecordTopology:
    """One published fill's connectivity, independent of vertex numbering: its ring,
    how many points it has, and its faces in boundary-relative form."""
    ring: tuple[int, ...]
    points: int
    faces: tuple[tuple[int, ...], ...]


type TopologySignature = tuple[RecordTopology, ...]


@dataclass(frozen=True, slots=True)
class CoordinateDelta:
    """A coordinate result stored as the rows it changed on an input of `vertices` rows."""
    vertices: int
    plan: CoordinatePlan


@dataclass
class CheckpointReplay:
    token: str
    options: dict[str, Json]
    reason: str
    directory: Path | None = None
    error: Exception | None = None
    restored: bool = False


checkpoint_replay: CheckpointReplay | None = None


def checkpoint_retained(operator: 'DiagnosticOperator', context: Context) -> Path:
    """Capture during native adjustment replay, then restore the retained result without search.

    Invoke outside an operator callback, after the redo popup has finished its own replay.
    """
    global checkpoint_replay
    if checkpoint_replay is not None:
        raise RuntimeError('Another retained-result checkpoint is already running')
    manager = context.window_manager
    if (manager is None or not manager.operators
            or manager.operators[-1] != operator):
        raise RuntimeError('The operation to checkpoint is no longer the last operation')
    completed = STORE.completed
    if completed is None or completed.token != operator.recovery_token:
        raise RuntimeError('The retained result is no longer available for checkpointing')
    # The replay compares the complete RNA property set of whichever operator class this is.
    options = keywords(operator)
    key = STORE.last_requested
    if key is not None and key.token == operator.recovery_token:
        refusal = STORE.last_refusal
        if refusal is not None:
            requested = read_json(refusal.capture_settings)
            assert decoded_object(requested)
            for name, value in requested.items():
                # Execution preferences are outside Blender RNA.
                assert value is None or isinstance(value, (str, int, float))
                if name not in ('native_analysis', 'exact_gap', 'least_stretch'):
                    options[name] = value
    request = CheckpointReplay(operator.recovery_token, options, operator.retained_note)
    checkpoint_replay = request
    try:
        result = bpy.ops.ed.undo_redo('EXEC_DEFAULT', True)
    finally:
        checkpoint_replay = None
    if result != {'FINISHED'} or not request.restored:
        raise RuntimeError('Blender could not replay and restore the retained result')
    if request.error is not None:
        raise request.error
    if request.directory is None:
        raise RuntimeError('The adjustment replay did not save a checkpoint')
    return request.directory


@dataclass
class Completed:
    """Own a successful state independently of the live edit mesh and undo storage."""
    token: str
    baseline: bytes
    settings: str
    layers: int
    capture_path: str
    coordinates: array[float]
    selection: SavedSelectionState | None  # Only coordinate results; `topology` carries its own.
    topology: recovery_mesh.MeshState | None = None
    search_limited: bool = False
    note: str = ''
    repair_note: str = ''
    quality: result_quality.ResultQuality | None = None
    retained_note: str = ''
    time_limit: float | None = None
    base_patch: patch_result.BasePatch | None = None
    # The input selection a coordinate restore starts from: every restore of this result
    # happens on the verified input phase, so only differing rows are written.
    input_flags: Mapping[str, Flags] | None = None
    coordinate_delta: CoordinateDelta | None = None
    publication: Publication | None = None
    result_warning: str = ''
    adjustment_note: str = ''
    retry_note: str = ''
    topology_signature: TopologySignature | None = None

    density_fit: 'DensityFit | None' = None
    # Element counts of the input an archived publication was planned on.
    input_counts: recovery_mesh.ElementCounts | None = None

    evidence: candidate_audit.Journal | None = field(default_factory=candidate_audit.active.get)

    @property
    def key(self) -> 'ResultKey':
        return ResultKey(self.token, self.baseline, self.settings, self.layers)

    def restore_density(self, operator: 'DiagnosticOperator') -> None:
        if self.density_fit is not None:
            operator.restore_density_fit(self.density_fit)

    def connectivity(self) -> TopologySignature | None:
        if self.topology_signature is not None:
            return self.topology_signature
        if self.publication is None:
            return None
        try:
            self.topology_signature = tuple(
                RecordTopology(record.ring, len(record.layout.points),
                               boundary_topology(record.layout.boundary, record.layout.faces))
                for record in self.publication.records if record.layout is not None)
        except ValueError:
            return None  # Unsupported connectivity cannot establish a match.
        return self.topology_signature

    def description(self, operator: 'DiagnosticOperator', requested_settings: str,
                    requested_layers: int) -> str:
        """Name the visible result using its own settings and the operator's UI labels."""
        settings, requested = read_json(self.settings), read_json(requested_settings)
        assert decoded_object(settings) and decoded_object(requested)

        def enum_name(key: str, fallback: str) -> str:
            value = settings.get(key)
            prop = operator.properties.bl_rna.properties.get(key)
            if isinstance(value, str) and isinstance(prop, bpy.types.EnumProperty):
                item = prop.enum_items.get(value)
                if item is not None:
                    return item.name
            return fallback

        name = enum_name('interior', operator.bl_label)
        interior = settings.get('interior')
        options: list[str] = []
        if interior == 'ADAPTIVE':
            coarse = settings.get('coarse_spacing', 1)
            coarseness = read_coarseness(coarse) if isinstance(coarse, int) else 1
            if coarseness is SIMPLE:
                name = 'Simple Fill'
            options.append('coarseness Auto' if isinstance(coarseness, Automatic) else
                           f'coarseness {stored_level(coarseness)}')
        elif interior == 'INSET_DENSITY' and self.density_fit is not None:
            options.append(f'fitted density {self.density_fit.station:.3f}x')
            target = requested.get('density')
            if (requested.get('interior') == interior and recorded_scan(requested) is Scan.EXACT
                    and isinstance(target, (int, float)) and target != settings.get('density')):
                options.append(f'requested {target:.4g}x')
        elif interior in ('DENSITY', 'INSET_DENSITY'):
            density = settings.get('density', 1)
            if isinstance(density, (int, float)):
                options.append(f'density {density:.4g}x')
        if settings.get('goal_shape') != requested.get('goal_shape'):
            options.append(enum_name('goal_shape', ''))
        for key, label in (('controls', 'Control Points'), ('loops', 'Loops'),
                           ('relax_interior', 'Relax Interior'), ('relax_boundary', 'Relax Boundary'),
                           ('even_spacing', 'Even Spacing'), ('angle_regularity', 'Angle Regularity'),
                           ('equal_sides', 'Equal Sides')):
            value = settings.get(key)
            if value != requested.get(key) and isinstance(value, (int, float)):
                if isinstance(value, bool):
                    options.append(f'{label} ' + ('on' if value else 'off'))
                else:
                    options.append(f'{label} {value:g}' if value >= 0 else f'{label} Auto')
        if self.layers != requested_layers:
            unit = 'layer' if self.layers == 1 else 'layers'
            options.append(f'{self.layers} surrounding {unit}')
        return f'{name} ({", ".join(options)})' if options else name

    def restore(self, context: Context) -> None:
        """Write the saved state; every mismatch check runs before the first write."""
        self.check(context)
        mesh = edit_mesh(context)
        live = bmesh.from_edit_mesh(mesh)
        if self.publication is not None:
            _ = self.publication.apply(live)
        elif self.topology is not None:
            restored = self.topology.copy()
            try:
                interiors.publish(restored, live)
            finally:
                restored.free()
        else:
            if self.coordinate_delta is None:
                for index, vertex in enumerate(live.verts):
                    vertex.co = tuple(self.coordinates[3*index:3*index+3])
            else:
                delta = self.coordinate_delta.plan
                live.verts.ensure_lookup_table()
                for i, row in enumerate(integer_list(delta.indices)):
                    live.verts[row].co = tuple(delta.positions.item(i, axis) for axis in range(3))
            assert self.selection is not None
            self.selection.restore(context, reference=self.input_flags)
            live.normal_update()
        bmesh.update_edit_mesh(mesh, loop_triangles=True, destructive=self.publication is not None or self.topology is not None)

    def check(self, context: Context) -> None:
        """The mismatch checks `restore` runs before writing, without writing."""
        live = bmesh.from_edit_mesh(edit_mesh(context))
        if self.publication is not None:
            # Callers drop a stale entry and replan; the publication's own refusal is untyped.
            if not self.publication.fits(live):
                raise StaleCache('Cached topology does not match the original mesh.')
        elif self.topology is not None:
            if self.input_counts is not None and not self.input_counts.fits(live):
                raise StaleCache('Archived topology does not match the original mesh.')
        else:
            actual = len(live.verts)
            matches = (len(self.coordinates) == 3*actual if self.coordinate_delta is None
                       else self.coordinate_delta.vertices == actual)
            if not matches:
                raise StaleCache('Cached coordinates do not match the original mesh.')

    def free(self) -> None:
        if self.publication is not None:
            self.publication.free()
            self.publication = None
        if self.topology is not None:
            self.topology.free()
        if self.base_patch is not None:
            self.base_patch.free()


@dataclass(frozen=True, slots=True)
class ResultKey:
    """What identifies a completed result: the operation's recovery token, the input
    baseline, the result-choosing settings as sorted JSON and the surrounding layers."""
    token: str
    baseline: bytes
    settings: str
    layers: int


@dataclass(frozen=True, slots=True)
class Signature:
    """Cheap facts about the edit mesh: an Adjust Last Operation replay whose facts still
    match reuses its token's fingerprint instead of hashing the whole mesh again."""
    vertices: int
    edges: int
    faces: int
    object_name: str
    mesh_name: str
    select_mode: tuple[bool, ...]
    history: tuple[HistoryRecord, ...]

    @classmethod
    def of(cls, context: Context, bm: BMesh, obj: Object, mesh: Mesh) -> 'Signature':
        return cls(len(bm.verts), len(bm.edges), len(bm.faces), obj.name, mesh.name,
                   tuple(context.tool_settings.mesh_select_mode),
                   tuple(HistoryRecord.of(element) for element in bm.select_history))


@dataclass(frozen=True, slots=True)
class Fingerprint:
    """A token's input digest, the signature it was taken under and the undo count then."""
    signature: Signature
    digest: bytes
    undo_count: int


@dataclass(frozen=True, slots=True)
class Traversed:
    """A Density span between two stations a directional walk has already crossed, for one
    family of otherwise identical requests."""
    family: ResultKey
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class SavedIntervals:
    """Density intervals visited under one request family and search budget."""
    key: ResultKey
    budget: float | None
    intervals: density_policy.Intervals
RESULT_LIMIT = 4
# Bytes of compressed search evidence kept for density stops outside the recent results.
EVIDENCE_LIMIT = 96*1024**2
# Operator properties that choose the result: together with the baseline they identify it.
SETTING_PROPERTIES = frozenset({
    'allow_boundary_adaptation', 'allow_cleanse_border', 'allow_ignore_symmetry', 'allow_whatever_works',
    'allow_tris', 'allow_cross_mirror', 'allow_repair_intersections', 'surface_tolerance', 'surface_fit_weight', 'score_weights', 'search_effort',
    'allow_material_changes', 'angle_regularity', 'coarse_spacing', 'controls', 'density', 'loops', 'density_scan',
    'density_station', 'walk_station', 'walk_scan', 'coarse_from_auto',
    'equal_sides', 'even_spacing',
    'goal_shape', 'interior', 'relax_boundary', 'relax_interior', 'use_largest_patch'})
# Reports, transient state and settings keyed separately (layers, budget, recovery choice).
# `coarse_auto` is a view of `coarse_spacing` < 0, which the settings key already holds.
# The settings key excludes exactly these, so an unclassified property only prevents reuse;
# recovery_identity_checks requires every operator property to appear in one of the two sets.
UNKEYED_PROPERTIES = frozenset({
    "all_allowances",
    'allow_partial_projection', 'surrounding_layers', 'layers', 'time_limit', 'allowances', 'search_longer', 'result_warning', 'retry_note', 'adjustment_note',
    'failure_reason', 'failure_diagnostic', 'failure_candidates', 'selection_refusal', 'shape_note',
    'show_problem_vertices', 'problem_selected',
    'problem_reference', 'capture_path', 'checkpoint_path', 'retained_note', 'recovery_token',
    'timed_out', 'search_limited', 'boundary_changed', 'repair_note', 'reused_result',
    'adjusting_last', 'looser', 'denser', 'coarse_auto', 'input_symmetry'})


@dataclass(frozen=True)
class Refusal:
    reason: str
    reference: str
    requested_settings: str
    timed_out: bool
    capture_path: str
    checkpoint_path: str
    retry_note: str = ''
    capture_settings: str = ''
    diagnostic: str = ''
    selection_refusal: bool = False
    candidates: str = ''


@dataclass
class RecoveryStore:
    """Own bounded completed results, refusal metadata and undo-verified input identities."""
    completed: Completed | None = None
    cache: dict[ResultKey, Completed] = field(default_factory=dict)
    density_history: dict[ResultKey,Completed] = field(default_factory=dict)
    traversed: set[Traversed] = field(default_factory=set[Traversed])
    last_requested: ResultKey | None = None
    last_budget: float | None = None
    density_intervals: SavedIntervals | None = None
    # A directional step displays its fitted station, even when the retained mesh
    # was originally built for a different numeric target. This alias owns no mesh.
    density_replay: ResultKey | None = None
    last_refusal: Refusal | None = None
    refusal_evidence: candidate_audit.Journal | None = None
    # Tokens are trusted only for a marked ALO replay after an undo, with matching counts/names.
    fingerprints: dict[str, Fingerprint] = field(default_factory=dict[str, Fingerprint])
    undo_count: int = 0

    @staticmethod
    def density_family(key: ResultKey) -> ResultKey:
        row = read_json(key.settings)
        assert decoded_object(row)
        for k in ('density','density_station','density_scan','walk_station','walk_scan','extended_fill_search'):
            _ = row.pop(k,None)
        return replace(key,settings=json.dumps(row,sort_keys=True))

    def density_step(self,key: ResultKey) -> Completed | None:
        request = read_json(key.settings)
        assert decoded_object(request)
        scan = recorded_scan(request)
        if request.get('interior')!='INSET_DENSITY' or scan is Scan.EXACT:
            return None
        origin = request.get('density_station') or request.get('density')
        if not isinstance(origin,(float,int)) or origin<=0:
            return None
        required = self.density_family(key)
        best: Completed | None = None
        distance = float('inf')
        for result in (*reversed(self.cache.values()),*reversed(self.density_history.values())):
            fit = result.density_fit
            if (fit is None or fit.station<=0 or result.token!=key.token
                    or result.baseline!=key.baseline or result.layers!=key.layers):
                continue
            cost = density_policy.distance(fit.station,origin,scan)
            if cost is None or cost>=distance:
                continue
            if self.density_family(result.key)==required:
                distance,best = cost,result
        return best

    def coarseness_note(self, completed: Completed) -> str:
        """Describe only observed matches under otherwise identical operation settings."""
        settings = read_json(completed.settings)
        if not decoded_object(settings) or settings.get('interior') != 'ADAPTIVE':
            return completed.note
        current = settings.pop('coarse_spacing', None)
        if not isinstance(current, int) or current < 1:
            return completed.note
        matches: list[int] = []
        for cached in self.cache.values():
            if (cached is completed or cached.token != completed.token
                    or cached.baseline != completed.baseline or cached.layers != completed.layers
                    or cached.time_limit != completed.time_limit):
                continue
            other = read_json(cached.settings)
            if not decoded_object(other):
                continue
            level = other.pop('coarse_spacing', None)
            if (not isinstance(level, int) or level < 1 or level == current or other != settings):
                continue
            topology = completed.connectivity()
            if topology and topology == cached.connectivity():
                matches.append(level)
        if not matches:
            return completed.note
        return ' '.join(part for part in (
            completed.note, f'Same topology as coarseness {min(matches)}.') if part)

    def drop_results(self) -> None:
        self.completed = None
        self.density_intervals = None
        for old in self.density_history.values():
            old.free()
        self.density_history.clear()
        self.traversed.clear()
        self.density_replay = None
        self.last_requested = None
        self.last_refusal = None
        self.refusal_evidence = None
        for completed in self.cache.values():
            completed.free()
        self.cache.clear()

    def remember(self, completed: Completed) -> None:
        """Retain four recent results and only the active result's optional unrelaxed fill.

        Older results remain restorable without their fill snapshot. Adjusting their
        surrounding layers may rebuild the fill instead of retaining another whole mesh.
        A fill serves every layer count of its settings and budget, polished or not, so it
        follows the active result among those; only a different configuration releases it.
        """
        key = completed.key
        self.density_replay = None
        archived = self.density_history.pop(key,None)
        if archived is not None and archived is not completed:
            archived.free()
        previous = self.cache.pop(key, None)
        if previous is not None and previous is not completed:
            previous.free()
        for cached in self.cache.values():
            base = cached.base_patch
            if base is None or cached is completed:
                continue
            cached.base_patch = None
            if (completed.base_patch is None and cached.token == completed.token
                    and cached.baseline == completed.baseline
                    and same_unpolished_fill(cached.settings,completed.settings)
                    and cached.time_limit == completed.time_limit):
                completed.base_patch = base
            else:
                base.free()
        self.cache[key] = completed
        self.completed = completed
        while len(self.cache) > RESULT_LIMIT:
            old_key = next(iter(self.cache))
            old = self.cache.pop(old_key)
            if old.density_fit is None:
                old.free()
                continue
            if old.publication is not None:
                old.input_counts = old.publication.source.counts
                old.topology = old.publication.state.clone()
                old.publication.free()
                old.publication = None
            self.density_history[old_key] = old
            while (len(self.density_history)>64 or sum(r.topology.stored_bytes
                   for r in self.density_history.values() if r.topology is not None)>96*1024**2):
                self.density_history.pop(next(iter(self.density_history))).free()
            # Older stops stay restorable without their search evidence, which can be
            # far larger than the result.
            remaining=EVIDENCE_LIMIT
            for result in reversed(self.density_history.values()):
                if result.evidence is None or result.evidence.saved is None:
                    continue
                size=result.evidence.saved.stored_bytes()
                # Zero means pending or failed. Never wait on an encoder during a walk.
                if not size or size>remaining:
                    result.evidence=None
                else:
                    remaining-=size

    def clear(self) -> None:
        batch_input.clear()
        self.drop_results()
        self.fingerprints.clear()

STORE = RecoveryStore()


def checkpoint_saved(token: str, previous: str, directory: str) -> None:
    """A promoted capture remains addressable when redo restores the recorded refusal."""
    key, refusal = STORE.last_requested, STORE.last_refusal
    if key is not None and key.token == token and refusal is not None and refusal.capture_path == previous:
        STORE.last_refusal = replace(refusal, capture_path=directory, checkpoint_path=directory)


def fit_changed(context: Context, token: str, target: float, weight: float) -> bool:
    previous = STORE.last_requested
    if previous is None or previous.token!=token:
        return False
    settings = read_json(previous.settings)
    return decoded_object(settings) and (settings.get('surface_tolerance')!=target
                                         or settings.get('surface_fit_weight')!=weight
                                         or settings.get('exact_gap', False)!=preferences.improved_matching(context))


def cached_capture(operator: 'DiagnosticOperator', context: Context) -> str | None:
    """A verified identical refusal replay reuses its capture instead of writing another mesh."""
    if not operator.adjusting_last:
        return None
    layers = operator.recovery_layers()
    if layers is None:
        return None
    session = RecoverySession(operator, context, layers, True, '', False)
    settings, budget = session.current_settings(), operator.search_seconds()
    key = STORE.last_requested
    if (key is None or key.token != operator.recovery_token or key.settings != settings
            or key.layers != layers or budget != STORE.last_budget):
        return None
    refusal = STORE.last_refusal
    if (refusal is None or refusal.capture_settings != session.current_settings(effective=False)
            or not refusal.capture_path
            or not (Path(refusal.capture_path) / 'input.blend').is_file()):
        return None
    try:
        original = baseline(context, operator.recovery_token, adjusting=True, remember=False)
    except recovery_identity.UnsupportedCacheData:
        return None
    return refusal.capture_path if original == key.baseline else None


def remember(completed: Completed) -> None:
    STORE.remember(completed)


def clear() -> None:
    STORE.clear()


@persistent
def count_undo(*_: object) -> None:
    STORE.undo_count += 1


@persistent
def before_load(*_: object) -> None:
    # A file load changes the operation/input identity; release the previous file's cache.
    clear()


def install() -> None:
    """Count undo steps for fingerprint trust."""
    uninstall()
    bpy.app.handlers.undo_post.append(count_undo)
    bpy.app.handlers.load_pre.append(before_load)


def uninstall() -> None:
    for handlers, handler in ((bpy.app.handlers.undo_post, count_undo),
                              (bpy.app.handlers.load_pre, before_load)):
        if handler in handlers:
            handlers.remove(handler)


def baseline(context: Context, token: str = '', *, adjusting: bool = False,
             capture: Callable[[Object, BMesh, Mesh], mesh_snapshot.Snapshot | None] | None = None,
             remember: bool = True) -> bytes:
    """Fingerprint the edit mesh; an Adjust Last Operation replay reuses its token's."""
    mesh = edit_mesh(context)
    bm = bmesh.from_edit_mesh(mesh)
    obj = context.object
    assert obj is not None
    signature = Signature.of(context, bm, obj, mesh)
    known = STORE.fingerprints.get(token) if token != '' and adjusting else None
    if known is not None and known.signature == signature and known.undo_count != STORE.undo_count:
        digest = known.digest
    else:
        digest = fingerprint(bm, obj, mesh, signature, capture=capture)
    if remember and token != '':
        STORE.fingerprints[token] = Fingerprint(signature, digest, STORE.undo_count)
        while len(STORE.fingerprints) > 32:
            del STORE.fingerprints[next(iter(STORE.fingerprints))]
    return digest


def fingerprint(bm: BMesh, obj: Object, mesh: Mesh, signature: Signature, *,
                capture: Callable[[Object, BMesh, Mesh], mesh_snapshot.Snapshot | None] | None = None) -> bytes:
    """Hash the whole input; the two geometry paths are not byte-compatible with each other.

    The bulk path exports the current BMesh once and reads its Mesh arrays; the
    per-element path handles intrinsic custom names that prevent safe conversion. A mesh
    hashed by different paths would
    miss its cache, which only costs the solve again.
    """
    if not recovery_identity.intrinsic_collision(bm):
        identity = recovery_identity.complete(
            mesh, bm, capture=None if capture is None else lambda owned: capture(obj, bm, owned))
        digest = recovery_identity.digest_of(b'bulk' + identity.geometry)
        attribute_identity = identity.attributes
    else:
        digest = recovery_identity.digest_of(b'elements' + _element_geometry(bm))
        attribute_identity = recovery_identity.attributes(bm)
    digest.update(repr(signature).encode())
    digest.update(str((obj.use_mesh_mirror_x, obj.use_mesh_mirror_y, obj.use_mesh_mirror_z,
                       mesh.use_mirror_topology)).encode())
    digest.update(str(
        [ (group.name, group.index, group.lock_weight) for group in obj.vertex_groups]).encode())
    digest.update(attribute_identity)
    return digest.digest()


def _element_geometry(bm: BMesh) -> bytes:
    """Per-element digest of coordinates, connectivity and flags, for an unsynced mesh."""
    bm.verts.index_update()
    digest = recovery_identity.digest_of(
        array('f', (value for v in bm.verts for value in v.co)).tobytes())
    digest.update(array('i', (v.index for e in bm.edges for v in e.verts)).tobytes())
    digest.update(array(
        'i', ( i for f in bm.faces for i in [len(f.verts), *(v.index for v in f.verts)])).tobytes())
    digest.update(bytes(int(e.select) | int(e.hide) << 1
                        for elements in (bm.verts, bm.edges, bm.faces) for e in elements))
    digest.update(array('i', (face.material_index for face in bm.faces)).tobytes())
    digest.update(bytes(int(face.smooth) for face in bm.faces))
    digest.update(bytes(int(edge.seam) | int(edge.smooth) << 1 for edge in bm.edges))
    return digest.digest()


def _coordinates(obj: Object | None, mesh: Mesh, bm: BMesh) -> array[float]:
    """The result's coordinates for later restoration, in bulk where the sync works."""
    if obj is not None and recovery_identity.sync_edit_mesh(obj, mesh, bm):
        return recovery_identity.coordinates(mesh)
    return array('f', (value for v in bm.verts for value in v.co))


def sparse_coordinates(original: Floats, points: Floats,
                       rows: Integers | None = None) -> CoordinatePlan | None:
    """Keep changed rows when their packed payload is smaller than the full result."""
    before = original if rows is None else original[rows]
    # Signed zero is part of the stored coordinate bits.
    changed = np.not_equal(before.view(np.uint32), points.view(np.uint32)).any(axis=1)
    count = int(np.count_nonzero(changed))
    if count * (np.dtype(np.int32).itemsize + 3*np.dtype(np.float32).itemsize) >= original.nbytes:
        return None
    indices = (np.flatnonzero(changed).astype(np.int32) if rows is None else rows[changed])
    return CoordinatePlan(indices, points[changed])


@dataclass
class RecoverySession[T: 'DiagnosticOperator']:
    """One invocation's identity, reuse, publication admission and result retention phases."""
    operator: T
    context: Context
    layers: int
    adjusting: bool
    prior_note: str
    prior_timeout: bool
    prior_reused: bool = False
    original: bytes = b''
    settings: str = ''
    budget: float | None = None
    incumbent: Completed | None = None
    reused_fill: Completed | None = None
    retained_topology: recovery_mesh.MeshState | None = None
    quality: result_quality.ResultQuality | None = None

    @property
    def key(self) -> ResultKey:
        return ResultKey(self.operator.recovery_token, self.original, self.settings, self.layers)

    def capture_input(self, obj: Object, _bm: BMesh, owned: Mesh) -> mesh_snapshot.Snapshot:
        assert isinstance(obj.data, Mesh)
        snapshot = mesh_snapshot.read_owned(owned, obj.data.session_uid)
        self.operator.planning_input = snapshot
        if self.operator.recovery_topology() and len(_bm.verts.layers.shape.keys()) == 0:
            self.operator.planning_attributes = recovery_mesh.MeshState.capture(
                _bm, geometry=snapshot, compress=False, captured_mesh=owned)
        return snapshot

    def identify(self) -> bool:
        try:
            self.original = baseline(
                self.context, self.operator.recovery_token, adjusting=self.adjusting,
                capture=self.capture_input if self.operator.capture_planning_input else None)
            self.operator.input_baseline = self.original
        except recovery_identity.UnsupportedCacheData as error:
            event('recovery_cache_unavailable', reason=str(error))
            return False
        if (STORE.completed is not None and
                (STORE.completed.token != self.operator.recovery_token
                 or STORE.completed.baseline != self.original)):
            # Keep the fingerprints: the entry just taken serves this token's replays.
            STORE.drop_results()
        self.settings = self.current_settings()
        self.budget = self.operator.search_seconds()
        return True

    def current_settings(self, *, effective: bool = True) -> str:
        """Serialize the planner settings for reuse, or the full request for capture identity."""
        properties = keywords(self.operator)
        settings = {k: v for k, v in properties.items()
                    if k not in UNKEYED_PROPERTIES}
        if effective:
            interior = settings.get('interior')
            if interior == 'DENSITY':
                _ = settings.pop('allow_cleanse_border', None)
            if interior in ('DENSITY', 'INSET_DENSITY'):
                _ = settings.pop('allow_boundary_adaptation', None)
            if interior == 'INSET_DENSITY' and recorded_scan(settings) is Scan.EXACT:
                _ = settings.pop('density_station', None)
            else:
                _ = settings.pop('walk_station', None)
                _ = settings.pop('walk_scan', None)
            if interior != 'ADAPTIVE':
                _ = settings.pop('coarse_from_auto', None)
        if not effective:
            longer = properties.get('search_longer')
            if isinstance(longer, bool):
                settings['search_longer'] = longer
        elif 'interior' in settings and (
                properties.get('search_longer') or properties.get('allowances') == 'OPTIONS_127'):
            settings['extended_fill_search'] = 'first_valid'
        settings['native_analysis'] = using_native()
        settings['exact_gap'] = preferences.improved_matching(self.context)
        settings['least_stretch'] = preferences.stretch_relaxation(self.context)
        return json.dumps(settings, sort_keys=True)

    def reuse_refusal(self) -> bool:
        key = self.key
        refusal = STORE.last_refusal
        if (self.adjusting and key == STORE.last_requested and self.budget == STORE.last_budget
                and refusal is not None):
            self.operator.planning_input = None
            self.operator.failure_reason = refusal.reason
            self.operator.failure_diagnostic = refusal.diagnostic
            self.operator.selection_refusal = refusal.selection_refusal
            self.operator.failure_candidates = refusal.candidates
            candidate_audit.restore(STORE.refusal_evidence)
            self.operator.retry_note = refusal.retry_note
            self.operator.problem_reference = refusal.reference
            capture_path = refusal.capture_path
            checkpoint_path = refusal.checkpoint_path
            capture_settings = self.current_settings(effective=False)
            if capture_settings != refusal.capture_settings:
                capture_path = self.operator.capture_path
                checkpoint_path = ''
            if checkpoint_path and not Path(checkpoint_path).is_dir():
                checkpoint_path = ''
            if capture_path and not (Path(capture_path) / 'input.blend').is_file():
                capture_path = ''
            if not capture_path and self.settings == refusal.requested_settings:
                capture_path = self.operator.capture_path
            refusal = replace(refusal, capture_path=capture_path, checkpoint_path=checkpoint_path,
                              capture_settings=capture_settings)
            STORE.last_refusal = refusal
            self.operator.capture_path = refusal.capture_path
            self.operator.checkpoint_path = refusal.checkpoint_path
            if refusal.timed_out:
                self.operator.mark_timed_out()
            self.operator.problem_selected = False
            if STORE.completed is not None and not (self.operator.show_problem_vertices and refusal.reference):
                _ = self.retain_refusal(STORE.completed, refusal.requested_settings)
                # This replay searched nothing: keep the original run, not a copy wrapping it.
                self.memoize_refusal(refusal,STORE.refusal_evidence)
            event('reused_refusal', problem_vertices=self.operator.show_problem_vertices)
            return True
        return False

    def restore_station(self,known: Completed) -> bool:
        self.operator.planning_input = None
        try:
            self.operator.publication_started = True
            known.restore(self.context)
            candidate_audit.restore(known.evidence)
        except StaleCache:
            self.operator.publication_started = False
            STORE.drop_results()
        else:
            assert known.density_fit is not None
            self.operator.failure_reason = ''
            self.operator.problem_reference = ''
            self.operator.problem_selected = False
            self.operator.restore_density_step(known.density_fit)
            self.operator.result_warning = known.result_warning
            self.operator.retry_note = known.retry_note
            self.operator.adjustment_note = ''
            self.operator.capture_path = known.capture_path
            self.operator.checkpoint_path = ''
            self.operator.cached_result(self.context,search_limited=known.search_limited,
                                        note=known.note,repair_note=known.repair_note)
            remember(known)
            STORE.last_refusal = None
            STORE.last_budget = self.budget
            STORE.last_requested = STORE.density_replay = replace(
                known.key,settings=self.current_settings())
            event('cached_density_step',station=known.density_fit.station)
            return True
        return False

    def reuse_result(self) -> bool:
        key = self.key
        repeated = key == STORE.last_requested and self.budget == STORE.last_budget
        STORE.last_budget = self.budget
        STORE.last_requested = key
        STORE.last_refusal = None
        replay = repeated and STORE.density_replay == key
        cached = STORE.completed if replay else STORE.cache.get(key)
        STORE.density_replay = None
        if cached is not None and (repeated or cached.time_limit == self.budget):
            self.operator.planning_input = None
            previously_started = self.operator.publication_started
            try:
                self.operator.publication_started = True
                cached.restore(self.context)
                candidate_audit.restore(cached.evidence)
            except StaleCache as error:
                self.operator.publication_started = previously_started
                # A stale entry (the object changed under its token) is dropped, not fatal.
                event('cached_result_unavailable', reason=str(error))
                _ = STORE.cache.pop(cached.key)
                cached.free()
                if STORE.completed is cached:
                    STORE.completed = None
                cached = None
        if cached is not None and (repeated or cached.time_limit == self.budget):
            cached.restore_density(self.operator)
            self.operator.result_warning = cached.result_warning
            # The old request was clamped. Explicitly choosing its valid fitted settings
            # restores the geometry without carrying that earlier adjustment forward.
            if not (cached is STORE.completed and repeated):
                cached.adjustment_note = ''
            self.operator.adjustment_note = cached.adjustment_note
            self.operator.retry_note = cached.retry_note
            self.operator.cached_result(self.context, search_limited=cached.search_limited,
                                        note=STORE.coarseness_note(cached), repair_note=cached.repair_note)
            if cached is STORE.completed and repeated:
                self.operator.retained_note = self.prior_note or cached.retained_note
                self.operator.reused_result = self.prior_reused
                if self.prior_timeout:
                    self.operator.mark_timed_out()
            else:
                self.operator.retained_note = (
                    f'Reused the completed result with {self.layers} surrounding layers. '
                    + self.operator.retained_note).rstrip(' \t\r\n\v\f')
            remember(cached)
            if replay:
                STORE.density_replay = key
            event('cached_result', layers=self.layers, completed_capture=cached.capture_path)
            return True
        return False

    def reuse_fill(self) -> None:
        incumbent = self.incumbent = STORE.completed
        self.reused_fill = None
        if incumbent is not None and incumbent.base_patch is not None and incumbent.layers==self.layers:
            # Relax Interior only smooths the published fill, so turning it on or off, or
            # changing how it relaxes, keeps the fill: on smooths the published one, the others
            # finish the retained one again.
            if (incumbent.settings!=self.settings and incumbent.publication is not None
                    and same_unpolished_fill(incumbent.settings,self.settings)):
                self.operator.base_patch=incumbent.base_patch.copy()
                before,after=read_json(incumbent.settings),read_json(self.settings)
                assert decoded_object(before) and decoded_object(after)
                if after.get('relax_interior') is True and before.get('relax_interior') is not True:
                    self.operator.prior_relax_publication=incumbent.publication
                return
        if (incumbent is not None and incumbent.settings == self.settings
                and incumbent.layers != self.layers
                and incumbent.time_limit == self.budget and incumbent.base_patch is not None
                # Moving the rim changes the density measurement and can invalidate the fit.
                and (incumbent.base_patch.status.density_factor is None
                     or self.operator.as_keywords().get('relax_boundary') is not True)):
            self.operator.base_patch = incumbent.base_patch.copy()
            self.reused_fill = incumbent
            event('reused_patch_fill', layers=self.layers, previous_layers=incumbent.layers)

    def comparison(self) -> PublicationComparison:
        """Whether a new result competes with the incumbent, and the incumbent's score."""
        incumbent = self.incumbent
        if (incumbent is None or (incumbent.publication is None and incumbent.topology is None)
                or incumbent.layers != self.layers):
            return PublicationComparison(False, None)
        if incumbent.settings != self.settings and not same_fill_request(incumbent.settings,self.settings):
            return PublicationComparison(False, None)
        previous = incumbent.quality
        return (PublicationComparison(True, None) if previous is None else
                PublicationComparison(True, previous.score, previous.excess))

    def allow_publication(self, publication: Publication, finish: NativeFinish | None) -> bool:
        """Publish `publication` unless it fails to improve on the incumbent. With the Rust
        helper, its finishing stage measured the result and compared it."""
        incumbent = self.incumbent
        previous = None if incumbent is None else incumbent.quality
        comparison = self.comparison()
        compared, prior = comparison.compare, comparison.incumbent
        if finish is not None:
            publication.native_evidence=finish.review
            base=self.operator.base_patch
            if base is not None and base.publication is not None and base.publication.native_evidence is None:
                base.publication.native_evidence=finish.generation
        if finish is not None and finish.quality is not None:
            m = finish.quality
            self.quality = result_quality.ResultQuality(
                m.worst_cell, m.considered, m.exits, m.helical, m.poles, m.mean_cell, m.path_cost,
                m.shape_cost, m.faces, m.spread, finish.cost, finish.excess)
            improves = finish.improves
        else:
            faces = tuple(row for created, chosen in zip(publication.phase.created_faces,
                                                         publication.selected,
                                                         strict=True) if chosen for row in created)
            searched = publication.searched
            data = publication.phase.data if searched is None else searched.data
            fan = fill_score.fan_requested.set(self.operator.requests_fan())
            try:
                # The candidates were scored with these weights, and so was the previous result.
                with score_weights.applied(self.operator.scoring_weights()):
                    self.quality = result_quality.measure_plan(data, data.source.positions, faces)
                    if publication.fit is not None:
                        gap=publication.fit.gap if searched is None else searched.gap
                        self.quality=publication_quality(publication,self.quality,gap,publication.fit)
            finally:
                fill_score.fan_requested.reset(fan)
            improves = not compared or previous is not None and self.quality.improves(previous)
        if compared:
            assert incumbent is not None
            if not improves and incumbent.publication is not None:
                incumbent.publication.include_evidence()
            details = {} if prior is None else {'previous':prior}
            if self.quality.score is not None:
                details['current'] = self.quality.score
            candidate_audit.decision('publication comparison',improves=float(improves),**details)
        if improves:
            return True
        assert incumbent is not None
        self.operator.publication_started = True
        incumbent.restore(self.context)
        incumbent.restore_density(self.operator)
        self.operator.result_warning = incumbent.result_warning
        self.operator.retry_note = incumbent.retry_note
        if self.operator.base_patch is not None:
            self.operator.base_patch.free()
        self.operator.base_patch = (None if incumbent.base_patch is None else
                                    incumbent.base_patch.copy())
        self.operator.result_publication = (
            None if incumbent.publication is None else incumbent.publication.clone())
        self.operator.cached_result(self.context,
                                    search_limited=self.operator.search_was_limited(),
                                    note=incumbent.note, repair_note=incumbent.repair_note)
        self.operator.reused_result = False
        self.operator.retained_note = (
            'Further search found no better balance of face shapes, edge bends and loop continuity.'
            if previous is not None else
            'Kept the previous result because the layouts could not be compared reliably.')
        self.quality = previous
        self.retained_topology = incumbent.topology
        return False

    def admit(self) -> None:
        mesh = edit_mesh(self.context)
        live = bmesh.from_edit_mesh(mesh)
        current_quality = self.quality
        # Accepted settings include any resolved automatic layout parameters.
        self.settings = self.current_settings()
        input_flags = batch_input.retained_flags(self.operator.recovery_token, self.original)
        selection: SavedSelectionState | None = None
        if not self.operator.recovery_topology():
            # Scanning every element for its flags costs about 50 ms per 400k vertices;
            # the operator knows its result selection, or kept the input's, far cheaper.
            if self.operator.result_selection is not None:
                selection = self.operator.result_selection
            elif self.operator.keeps_input_selection() and input_flags is not None:
                selection = SavedSelectionState.from_flags(self.context, input_flags, live)
            else:
                selection = SavedSelectionState.from_context(self.context)
        input_positions = batch_input.retained_positions(self.operator.recovery_token, self.original)
        coordinates = array('f')
        delta: CoordinatePlan | None = None
        if not self.operator.recovery_topology():
            plan = self.operator.result_coordinates
            if plan is not None and input_positions is not None:
                delta = sparse_coordinates(input_positions, plan.positions, plan.indices)
                if delta is None:
                    points = input_positions.copy()
                    points[plan.indices] = plan.positions
                    coordinates.frombytes(points.tobytes())
            else:
                coordinates = _coordinates(self.context.object, mesh, live)
                if input_positions is not None:
                    points = np.frombuffer(coordinates, dtype=np.float32).reshape(-1, 3)
                    delta = sparse_coordinates(input_positions, points)
                    if delta is not None:
                        coordinates = array('f')
        completed = Completed(
            self.operator.recovery_token, self.original, self.settings, self.layers,
            self.operator.capture_path,
            coordinates,
            selection,
            None, self.operator.search_was_limited(), self.operator.result_note(),
            self.operator.repair_result_note(), current_quality, self.operator.retained_note, self.budget,
            input_flags=input_flags,
            coordinate_delta=(CoordinateDelta(len(input_positions), delta)
                              if input_positions is not None and delta is not None else None),
            result_warning=self.operator.result_warning, retry_note=self.operator.retry_note,
            adjustment_note=self.operator.adjustment_note, density_fit=self.operator.density_fit())
        try:
            if self.operator.recovery_topology():
                if self.operator.result_publication is not None:
                    completed.publication = self.operator.result_publication.clone()
                elif self.retained_topology is not None:
                    completed.topology = self.retained_topology.clone()
                else:
                    raise ValueError('A topology operation did not retain its owned publication')
            if self.reused_fill is not None and self.reused_fill.base_patch is not None:
                # Relaxation worked on a copy, so the compressed fill is still exact.
                completed.base_patch = self.reused_fill.base_patch
                self.reused_fill.base_patch = None
            elif self.operator.base_patch is not None:
                completed.base_patch = self.operator.base_patch.copy()
        except BaseException:
            completed.free()
            raise
        STORE.completed = completed
        if self.operator.base_patch is not None:
            self.operator.base_patch.free()
        self.operator.base_patch = None
        STORE.last_requested = self.key
        STORE.last_refusal = None
        remember(STORE.completed)
        self.operator.note_result(STORE.coarseness_note(completed), completed.repair_note)

    def retain_refusal(self, completed: Completed, requested_settings: str) -> bool:
        reason = self.operator.failure_reason
        previously_started = self.operator.publication_started
        try:
            self.operator.publication_started = True
            completed.restore(self.context)
        except StaleCache as error:
            self.operator.publication_started = previously_started
            # The failure stands as reported; the stale entry is not offered again.
            event('cached_result_unavailable', reason=str(error))
            STORE.drop_results()
            return False
        completed.restore_density(self.operator)
        self.operator.note_result(completed.note, completed.repair_note)
        self.operator.result_warning = completed.result_warning
        self.operator.failure_reason = ''
        self.operator.problem_selected = False
        if completed.settings == requested_settings and completed.layers != self.layers:
            unit = 'layer' if completed.layers == 1 else 'layers'
            kept = f'Kept {completed.layers} surrounding {unit} (requested {self.layers}).'
        else:
            kept = f'Showing {completed.description(self.operator, requested_settings, self.layers)}.'
        prior, requested = read_json(completed.settings), read_json(requested_settings)
        if decoded_object(prior) and decoded_object(requested):
            interior = requested.get('interior')
            prop = self.operator.properties.bl_rna.properties.get('interior')
            if interior != prior.get('interior') and isinstance(interior, str) and isinstance(prop, bpy.types.EnumProperty):
                item = prop.enum_items.get(interior)
                if item is not None:
                    reason = f'{item.name} could not be applied. {reason}'
        reason = reason.rstrip()
        separator = ' ' if reason.endswith(('.', '!', '?')) else '. '
        self.operator.retained_note = reason + separator + kept
        event('retained_result', requested=self.layers, applied=completed.layers, reason=reason,
              completed_capture=completed.capture_path)
        return True

    def memoize_refusal(self, refusal: Refusal, evidence: candidate_audit.Journal | None = None) -> None:
        # A fitted density control can snap back when restoring the visible mesh. Redo
        # sees those displayed values, while the checkpoint needs the original request.
        resolved_settings = self.current_settings()
        STORE.last_refusal = refusal
        STORE.refusal_evidence = evidence or candidate_audit.active.get()
        STORE.last_requested = ResultKey(self.operator.recovery_token, self.original,
                                         resolved_settings, self.layers)
        STORE.last_budget = self.budget

    def run(self, execute: Callable[[T, Context], OperatorResult]) -> OperatorResult:
        request = checkpoint_replay
        if request is not None:
            completed = STORE.completed
            original = baseline(self.context, self.operator.recovery_token, adjusting=True)
            if (request.token != self.operator.recovery_token or completed is None
                    or completed.token != request.token or completed.baseline != original):
                raise RuntimeError('The retained checkpoint no longer matches the operation input')
            evidence=STORE.refusal_evidence if STORE.last_refusal is not None else completed.evidence
            candidate_audit.restore(evidence)
            try:
                request.directory = checkpoint(self.context, self.operator.bl_idname,
                    request.options, capture_path='', failure=request.reason, retained_result=True,
                    evidence=evidence.saved if evidence is not None else None,
                    warn=lambda message: self.operator.report({'WARNING'},message))
            except (OSError, RuntimeError, TypeError) as error:
                request.error = error
            finally:
                self.operator.publication_started = True
                completed.restore(self.context)
            self.operator.retained_note = self.prior_note
            self.operator.result_warning = completed.result_warning
            retry_note = request.options.get('retry_note')
            if isinstance(retry_note, str):
                self.operator.retry_note = retry_note
            problem_reference = request.options.get('problem_reference')
            if isinstance(problem_reference, str):
                self.operator.problem_reference = problem_reference
            self.operator.failure_reason = ''
            if self.prior_timeout:
                self.operator.mark_timed_out()
            request.restored = True
            return {'FINISHED'}
        if not self.identify():
            return execute(self.operator, self.context)
        known = STORE.density_step(self.key) if self.adjusting else None
        if known is not None:
            try:
                known.check(self.context)
            except StaleCache:
                # A retained stop that no longer fits the mesh cannot bound the step: the
                # step is planned once, without it.
                STORE.drop_results()
                known = None
        step = read_json(self.settings)
        origin = step.get('density_station') or step.get('density') if decoded_object(step) else None
        scan = recorded_scan(step) if decoded_object(step) else Scan.EXACT
        family = STORE.density_family(self.key) if scan is not Scan.EXACT else None
        if known is not None and known.density_fit is not None and isinstance(origin,(int,float)) and scan is not Scan.EXACT:
            station = known.density_fit.station
            lo,hi = sorted((station,origin))
            visited = any(span.family==family and span.lower<=lo and hi<=span.upper
                          for span in STORE.traversed)
            if visited:
                restored = self.restore_station(known)
                assert restored, 'A checked Density stop went stale before planning'
                return {'FINISHED'}
        if (known is None and self.reuse_refusal()) or self.reuse_result():
            return {'FINISHED'}
        self.reuse_fill()
        capture_settings = self.current_settings(effective=False)
        self.operator.allow_publication = self.allow_publication
        self.operator.publication_comparison = self.comparison()
        station_token = density_policy.known_station.set(
            known.density_fit.station if known is not None and known.density_fit is not None else None)
        intervals = None
        if family is not None and decoded_object(step):
            # Density and direction vary across clicks. Effort and budget affect
            # which fits actually complete and must distinguish retained evidence.
            configuration = step.copy()
            for name in ('density','density_scan','density_station','walk_station','walk_scan'):
                _ = configuration.pop(name,None)
            interval_key = replace(family,settings=json.dumps(configuration,sort_keys=True))
            saved_intervals = STORE.density_intervals
            if (saved_intervals is None or saved_intervals.key!=interval_key
                    or saved_intervals.budget!=self.budget or not self.adjusting):
                saved_intervals = STORE.density_intervals = SavedIntervals(
                    interval_key,self.budget,density_policy.Intervals())
            intervals = saved_intervals.intervals
        interval_token = density_policy.visited_intervals.set(intervals)
        try:
            try:
                result = execute(self.operator, self.context)
            except density_policy.ReachedKnownStation:
                # The step reached the retained stop, checked before planning: restore it.
                assert known is not None and known.density_fit is not None and isinstance(origin,(float,int))
                station = known.density_fit.station
                restored = self.restore_station(known)
                assert restored, 'A checked Density stop went stale during planning'
                if family is not None:
                    STORE.traversed.add(Traversed(family,min(origin,station),max(origin,station)))
                return {'FINISHED'}
        finally:
            density_policy.visited_intervals.reset(interval_token)
            density_policy.known_station.reset(station_token)
            self.operator.planning_input = None
            self.operator.allow_publication = None
            self.operator.publication_comparison = None
        if self.operator.failure_reason == '' and result == {'FINISHED'}:
            self.admit()
            fit = self.operator.density_fit()
            if family is not None and isinstance(origin,(int,float)) and fit is not None:
                STORE.traversed.add(Traversed(family,min(fit.station,origin),max(fit.station,origin)))
        elif self.operator.failure_reason and not self.operator.internal_error:
            inspecting = self.operator.show_problem_vertices and self.operator.problem_reference
            if known is not None and not inspecting and not self.operator.search_timed_out():
                # Planning failed before publication. A previous completed mesh
                # is evidence of an attainable step on this verified input.
                if self.restore_station(known):
                    return {'FINISHED'}
            refusal = Refusal(self.operator.failure_reason, self.operator.problem_reference,
                              self.settings, self.operator.search_timed_out(), self.operator.capture_path,
                              self.operator.checkpoint_path, self.operator.retry_note,
                              capture_settings, self.operator.failure_diagnostic,
                              self.operator.selection_refusal, self.operator.failure_candidates)
            completed = STORE.completed
            if (not inspecting and completed is not None
                    and completed.token == self.operator.recovery_token
                    and completed.baseline == self.original):
                _ = self.retain_refusal(completed, self.settings)
            self.memoize_refusal(refusal)
        return result


def recorded_scan(settings: Mapping[str,object]) -> Scan:
    """The Density step a recorded operator call asked for; other operators have none."""
    stored = settings.get('density_scan', 0)
    assert isinstance(stored, int)
    return read_scan(stored)


def retain_relaxation[T: 'DiagnosticOperator'](
        execute: Callable[[T, Context], OperatorResult]) -> Callable[[T, Context], OperatorResult]:
    def attempt(operator: T, context: Context) -> OperatorResult:
        obj = context.object
        operator.ignoring_symmetry = (
            operator.disables_symmetry() and obj is not None
            and (obj.use_mesh_mirror_x or obj.use_mesh_mirror_y or obj.use_mesh_mirror_z))
        try:
            if operator.ignoring_symmetry:
                event('symmetry_ignored')
            result = execute(operator, context)
            if (operator.ignoring_symmetry and result == {'FINISHED'}
                    and operator.failure_reason == '' and operator.publication_started
                    and not operator.result_warning.startswith('Symmetry was ignored.')):
                operator.result_warning = ' '.join(part for part in (
                    'Symmetry was ignored.', operator.result_warning) if part)
            return result
        finally:
            operator.ignoring_symmetry = False

    @wraps(execute)
    def run(operator: T, context: Context) -> OperatorResult:
        batch_input.discard_other(operator.recovery_token)
        operator.input_baseline = None
        operator.planning_input = None
        operator.planning_attributes = None
        operator.result_publication = None
        operator.publication_started = False
        operator.internal_error = False
        operator.allow_publication = None
        operator.publication_comparison = None
        operator.base_patch = None
        operator.prior_relax_publication = None
        operator.result_selection = None
        operator.result_coordinates = None
        try:
            prior_note = operator.retained_note
            prior_timeout = operator.search_timed_out()
            prior_reused = operator.reused_result
            operator.retained_note = ''
            operator.reused_result = False
            adjusting = operator.adjusting_last
            operator.adjusting_last = False
            layers = operator.recovery_layers()
            if layers is None:
                return attempt(operator, context)
            if operator.recovery_token == '':
                operator.recovery_token = uuid4().hex
            return RecoverySession(operator, context, layers, adjusting, prior_note,
                                   prior_timeout, prior_reused).run(attempt)
        finally:
            operator.input_baseline = None
            operator.planning_input = None
            if operator.planning_attributes is not None:
                operator.planning_attributes.free()
                operator.planning_attributes = None
            if operator.result_publication is not None:
                operator.result_publication.free()
                operator.result_publication = None
            operator.result_selection = None
            operator.result_coordinates = None
            if operator.base_patch is not None:
                operator.base_patch.free()
                operator.base_patch = None
            operator.prior_relax_publication = None
    return run
