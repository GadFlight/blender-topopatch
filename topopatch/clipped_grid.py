"""Reconstruct a cropped square lattice from the surviving quad fan at each rim vertex."""
from dataclasses import dataclass
from mathutils import Vector
from .geometry_core import remaining_seconds, native_call
from .geometry import check_deadline
from .analysis_engine import current_engine, using_native
from . import batch_trials
from .grid_quality import BoundaryFit, GridHints, Pair
from . import adaptive_input


@dataclass(frozen=True)
class ClippedGrid:
    boundary: tuple[Pair, ...]
    cells: tuple[Pair, ...]

    def continuity_cost(self, hints: GridHints) -> float:
        cells = set(self.cells)
        broken = 0
        for a, b in hints.symmetric:
            x, y = self.boundary[a]
            u, v = self.boundary[b]
            if x == u:
                connected = all((x-1, j) in cells and (x, j) in cells
                                for j in range(min(y, v), max(y, v)))
            elif y == v:
                connected = all((i, y-1) in cells and (i, y) in cells
                                for i in range(min(x, u), max(x, u)))
            else:
                connected = False
            broken += not connected
        return 2 * broken / max(1, len(hints.symmetric))


def available(fans: adaptive_input.Fans, deadline: float | None) -> bool:
    engine = current_engine() if using_native() else None
    if engine is None:
        return infer_fans(fans, deadline) is not None
    with native_call('checking the cropped grid boundary', failure=True):
        return engine.has_clipped_grid(fans.counts, fans.eligible, fans.open_rim,
            [(min(pair), max(pair)) for pair in fans.chords],
            remaining_seconds(deadline))


def infer_fans(fans: adaptive_input.Fans, deadline: float | None) -> ClippedGrid | None:
    """Use only outside connectivity; refuse incomplete fans or a non-simple lattice rim.

    Four quads meet at a regular vertex. With k surviving outside quads, the fill
    needs 4-k inside quads and the lattice boundary turns k-2 quarter turns.
    """
    count = len(fans.counts)
    if count < 4 or not fans.eligible or not fans.open_rim:
        return None
    turns = [n-2 for n in fans.counts]
    if sum(turns) != 4:
        return None
    points: list[Pair] = [(0, 0)]
    x = y = 0
    dx, dy = 1, 0
    for i in range(1, count + 1):
        check_deadline(deadline, 'tracing the cropped grid boundary')
        x, y = x + dx, y + dy
        turn = turns[i % count]
        if turn == 1:
            dx, dy = -dy, dx
        elif turn == -1:
            dx, dy = dy, -dx
        if i < count:
            points.append((x, y))
    if (x, y) != (0, 0) or len(set(points)) != len(points):
        return None
    # Unit orthogonal edges can intersect only at lattice vertices. Scan each
    # row's vertical crossings to enumerate cells without a bounding-box sweep.
    crossings: dict[int, list[int]] = {}
    for (x, y), (u, v) in zip(points, points[1:] + points[:1]):
        if x == u:
            crossings.setdefault(min(y, v), []).append(x)
    cells: list[Pair] = []
    for row, xs in sorted(crossings.items()):
        check_deadline(deadline, 'enumerating cropped grid cells')
        xs.sort()
        if len(xs) % 2 != 0:
            return None
        for left, right in zip(xs[::2], xs[1::2]):
            cells.extend((column, row) for column in range(left, right))
    boundary = dict(zip(points, range(count), strict=True))
    for x, y in cells:
        check_deadline(deadline, 'checking cropped grid attachments')
        corners = ((x, y), (x+1, y), (x+1, y+1), (x, y+1))
        for p, q in zip(corners, corners[1:] + corners[:1]):
            a, b = boundary.get(p), boundary.get(q)
            if a is not None and b is not None and frozenset((a, b)) in fans.chords:
                return None
    return ClippedGrid(tuple(points), tuple(cells)) if len(cells) > 0 else None


def owned(ring: list[Vector], layout: ClippedGrid,
          deadline: float | None) -> batch_trials.Layout:
    fitted = BoundaryFit.fit_points(layout.boundary, ring)
    points = [point.copy() for point in ring]
    vertices = dict(zip(layout.boundary, range(len(ring)), strict=True))
    faces: list[tuple[int, ...]] = []
    for x, y in layout.cells:
        check_deadline(deadline, 'building the cropped grid')
        corners = ((x, y), (x+1, y), (x+1, y+1), (x, y+1))
        for u, v in corners:
            if (u, v) not in vertices:
                vertices[u, v] = len(points)
                points.append(fitted.position(u, v))
        faces.append(tuple(vertices[p] for p in corners))
    return batch_trials.Layout(len(ring), points, faces)
