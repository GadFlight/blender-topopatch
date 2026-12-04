"""Coarse boundary grouping and exact-count refinement of shared quad cells."""
from math import ceil
from .geometry_core import remaining_seconds, native_call
from .analysis_engine import current_engine, using_native
from mathutils import Vector
from .adaptive_topology import Patch, Point
from .geometry import check_deadline
from .quad_search import edge_key


def anchors(count: int, spacing: int, phase: int) -> tuple[int, ...]:
    """Even coarse perimeter, balanced integer groups, no discarded fine boundary vertices."""
    if spacing < 1 or count < 4 or count % 2:
        raise ValueError('Coarsening requires positive spacing and an even quad boundary')
    coarse = max(4, ceil(count/spacing))
    coarse += coarse % 2
    coarse = min(count, coarse)
    return tuple((phase+i*count//coarse) % count for i in range(coarse))


def balanced_counts(faces: tuple[tuple[int, ...], ...], count: int, total: int,
                    seam: int | None, deadline: float | None = None) -> list[int] | None:
    """Positive strip spans summing to the fine rim, optionally paired about a seam."""
    strips = strip_counts(faces, tuple(range(count)), count, deadline)
    if strips is None:
        return None
    parents, fixed = strips
    if set(parents.values()) != set(fixed):
        return None
    parent = {group: group for group in fixed}
    def root(group: tuple[int, int]) -> tuple[int, int]:
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group
    groups = [parents[edge_key(i,(i+1)%count)] for i in range(count)]
    if seam is not None:
        for i in range(count):
            parent[root(groups[i])] = root(groups[(2*seam-i-1)%count])
    groups = [root(group) for group in groups]
    order = list(dict.fromkeys(groups))
    weights = [groups.count(group) for group in order]
    values: list[int]
    if seam is None and set(weights) == {2}:
        base, extra = divmod(total//2, len(weights))
        if total%2 or base<1:
            return None
        values = [base+int((i+1)*extra//len(weights)>i*extra//len(weights))
                  for i in range(len(weights))]
    else:
        target = total/count
        costs = [float('inf')]*(total+1);costs[0] = 0.
        choices: list[list[int]] = []
        for weight in weights:
            check_deadline(deadline,'constructing coarse boundary spans')
            next_cost = [float('inf')]*(total+1)
            chosen = [0]*(total+1)
            for used, old in enumerate(costs):
                if old == float('inf'):
                    continue
                for value in range(1,(total-used)//weight+1):
                    if value%256==1:
                        check_deadline(deadline,'constructing coarse boundary spans')
                    end = used+weight*value
                    cost = old+weight*(value-target)**2
                    if cost < next_cost[end]:
                        next_cost[end],chosen[end] = cost,value
            costs = next_cost;choices.append(chosen)
        if costs[total] == float('inf'):
            return None
        used = total;values = []
        for weight, chosen in zip(reversed(weights),reversed(choices),strict=True):
            value = chosen[used]
            values.append(value);used -= weight*value
        values.reverse()
    assigned = dict(zip(order,values,strict=True))
    return [assigned[group] for group in groups]


def expand(patch: Patch, boundary: tuple[Point, ...], starts: tuple[int, ...],
           spacing: int, deadline: float | None = None) -> Patch | None:
    check_deadline(deadline, 'expanding coarse layout')
    engine = current_engine() if using_native() else None
    if engine is None:
        return expand_reference(patch, boundary, starts, spacing, deadline)
    with native_call('expanding coarse layout in Rust'):
        result = engine.expand_coarse(patch.points, patch.faces, boundary, starts, spacing,
                                      remaining_seconds(deadline))
    if result is None:
        return None
    points, faces = result
    return Patch(len(boundary), tuple(points), tuple(faces))


def strip_counts(faces: tuple[tuple[int, ...], ...], starts: tuple[int, ...], count: int,
                 deadline: float | None = None) -> tuple[
                     dict[tuple[int, int], tuple[int, int]], dict[tuple[int, int], int]] | None:
    """Connectivity and fixed rim spans alone decide whether expansion is possible."""
    edges = {edge_key(a, b) for f in faces for a, b in zip(f, f[1:]+f[:1])}
    parent = {edge: edge for edge in edges}

    def root(edge: tuple[int, int]) -> tuple[int, int]:
        while parent[edge] != edge:
            parent[edge] = parent[parent[edge]]
            edge = parent[edge]
        return edge

    for face in faces:
        check_deadline(deadline, 'assigning coarse strip counts')
        assert len(face) == 4
        a, b, c, d = face
        for first, second in ((edge_key(a, b), edge_key(c, d)),
                              (edge_key(b, c), edge_key(d, a))):
            parent[root(first)] = root(second)
    counts: dict[tuple[int, int], int] = {}
    for i, start in enumerate(starts):
        j = (i+1) % len(starts)
        span = (starts[j]-start) % count
        group = root(edge_key(i, j))
        if group in counts and counts[group] != span:
            return None
        counts[group] = span
    return {edge: root(edge) for edge in edges}, counts


def expand_reference(patch: Patch, boundary: tuple[Point, ...], starts: tuple[int, ...],
           spacing: int, deadline: float | None = None) -> Patch | None:
    """Rectangularly refine each quad; opposite-edge strip classes share integer counts.

    Conflicting prescribed boundary counts mean this particular coarse topology cannot
    be refined by this family. They do not prove that the fine boundary is unfillable.
    """
    assert patch.boundary == len(starts)
    assert patch.points[:patch.boundary] == tuple(boundary[i] for i in starts)
    strips = strip_counts(patch.faces, starts, len(boundary), deadline)
    if strips is None:
        return None
    parent, counts = strips
    edges = set(parent)
    rows: dict[tuple[int, int], tuple[int, ...]] = {}
    for i, start in enumerate(starts):
        j = (i+1) % len(starts)
        count = (starts[j]-start) % len(boundary)
        row = tuple((start+k) % len(boundary) for k in range(count+1))
        rows[i, j], rows[j, i] = row, row[::-1]
    points = list(boundary)+list(patch.points[patch.boundary:])
    mapping = list(starts)+list(range(len(boundary), len(points)))
    for a, b in sorted(edges):
        check_deadline(deadline, 'expanding coarse edges')
        if (a, b) in rows:
            continue
        count = counts.get(parent[a, b], spacing)
        row = [mapping[a]]
        for k in range(1, count):
            p = Vector(patch.points[a])*(1-k/count)+Vector(patch.points[b])*(k/count)
            row.append(len(points))
            points.append((p.x, p.y, p.z))
        row.append(mapping[b])
        rows[a, b], rows[b, a] = tuple(row), tuple(reversed(row))
    faces: list[tuple[int, ...]] = []
    for a, b, c, d in patch.faces:
        check_deadline(deadline, 'filling coarse cells')
        bottom, right, top, left = rows[a, b], rows[b, c], rows[d, c], rows[a, d]
        width, height = len(bottom)-1, len(left)-1
        assert len(top) == width+1 and len(right) == height+1
        mesh_rows = [list(bottom)]
        pa, pb, pc, pd = (Vector(patch.points[i]) for i in (a, b, c, d))
        for y in range(1, height):
            check_deadline(deadline, 'filling coarse rows')
            row = [left[y]]
            v = y/height
            for x in range(1, width):
                if x % 256 == 1:
                    check_deadline(deadline, 'filling coarse rows')
                u = x/width
                corners = pa*((1-u)*(1-v))+pb*(u*(1-v))+pc*(u*v)+pd*((1-u)*v)
                p = (Vector(points[bottom[x]])*(1-v)+Vector(points[top[x]])*v
                     +Vector(points[left[y]])*(1-u)+Vector(points[right[y]])*u-corners)
                row.append(len(points))
                points.append((p.x, p.y, p.z))
            row.append(right[y])
            mesh_rows.append(row)
        mesh_rows.append(list(top))
        for low, high in zip(mesh_rows, mesh_rows[1:]):
            check_deadline(deadline, 'building coarse faces')
            faces.extend((low[x], low[x+1], high[x+1], high[x]) for x in range(width))
    return Patch(len(boundary), tuple(points), tuple(faces))
