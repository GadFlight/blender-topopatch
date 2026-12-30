# SPDX-License-Identifier: CC0-1.0
"""Where flows that leave a patch come back to it (native `flow_returns.rs`)."""
from collections.abc import Iterable, Sequence
from .batch_arrays import integer_list
from .batch_data import FlowEdge, MeshData, replaced_with


def returned(data: MeshData, border: frozenset[int], replaced: Iterable[int],
             starts: Sequence[FlowEdge]) -> dict[FlowEdge,FlowEdge]:
    """Follow each flow that leaves a patch along one of `starts` straight through regular vertices
    until it reaches a `border` vertex. Each returning flow maps to the edge it arrives by, named
    from the patch like its start. A flow that ends outside is left out: at a pole, a rim, or a
    face that is hidden or replaced together with the patch.

    A regular vertex has one way on and the same way back, so the walk cannot enter a cycle that
    misses the border it started from.
    """
    view = data.surroundings
    if view is not None:
        # This mesh is a cutout, so the flow continues in the mesh it was cut from.
        rows = view.rows
        back = {row:v for v,row in enumerate(rows)}
        found = returned(view.data,frozenset(rows[v] for v in border),(),
                         [FlowEdge(rows[e.vertex],rows[e.neighbor]) for e in starts])
        return {FlowEdge(back[a.vertex],back[a.neighbor]):FlowEdge(back[b.vertex],back[b.neighbor])
                for a,b in found.items() if b.neighbor in back}
    data.index()
    blocked = frozenset(replaced_with(data,replaced))
    known = data.flow_returns.setdefault((border,blocked),{})
    for start in starts:
        if start not in known:
            known[start] = _walk(data,border,blocked,start)
    return {start:end for start in starts if (end:=known[start]) is not None}


def _walk(data: MeshData, border: frozenset[int], blocked: frozenset[int],
          start: FlowEdge) -> FlowEdge | None:
    previous, current = start.vertex, start.neighbor
    while current not in border:
        following = _straight_on(data,blocked,previous,current)
        if following is None:
            return None
        previous, current = current, following
    return FlowEdge(current,previous)


def _straight_on(data: MeshData, blocked: frozenset[int], previous: int, current: int) -> int | None:
    """The neighbor of `current` opposite `previous`, when four retained quads close around it."""
    faces = integer_list(data.vertex_faces.at(current))
    if len(faces) != 4:
        return None
    corners: list[tuple[int,int]] = []
    hidden = data.source.flags['.hide_poly']
    for face in faces:
        polygon = integer_list(data.corners(face))
        if len(polygon) != 4 or face in blocked or hidden.item(face):
            return None
        at = polygon.index(current)
        corners.append((polygon[at-1],polygon[(at+1)%4]))
    sides = [b if a==previous else a for a,b in corners if previous in (a,b)]
    ahead = [c for c in corners if previous not in c]
    if len(sides) != 2 or sides[0] == sides[1]:
        return None
    onward = {v for c in ahead for v in c}-set(sides)
    # The faces ahead share the edge that goes on, and each closes on one side.
    if len(onward) != 1 or {v for c in ahead for v in c} != onward|set(sides):
        return None
    following = onward.pop()
    return following if all(following in c for c in ahead) else None
