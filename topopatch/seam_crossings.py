# SPDX-License-Identifier: CC0-1.0
"""How well a fill's rows continue across the borders between its materials (native
`seam_crossings`)."""
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt
from .adaptive_topology import Point
from .geometry_core import check_deadline
from .fill_score import dot, sub
from .material_plan import face_edges
from .row_mesh import Edge, edge


def unit(v: Point) -> Point:
    length = max(sqrt(dot(v,v)),1e-30)
    return v[0]/length,v[1]/length,v[2]/length


@dataclass(frozen=True, slots=True)
class Station:
    """An interior vertex where one interface crosses a row: the interface neighbors along it
    and the row neighbors across it (native `Station`)."""
    vertex: int
    along: tuple[int,int]
    across: tuple[int,int]

    def skew(self, points: Sequence[Point], t: Point) -> float:
        return sum(dot(t,unit(sub(points[u],points[self.vertex]))) for u in self.across)


@dataclass(frozen=True, slots=True)
class Stations:
    """The crossings of a labeled layout, regular and interrupted (native `Stations`)."""
    incident: dict[int,set[int]]
    shared: set[int]
    regular: list[Station]
    interrupted: int

    def cost(self, points: Sequence[Point]) -> float:
        """Mean disagreement of signed tangent components. A missing continuation costs one full
        component, so deleting a difficult crossing isn't free."""
        total = float(self.interrupted)
        for station in self.regular:
            a,b = station.along
            total += abs(station.skew(points,unit(sub(points[b],points[a]))))
        return total/max(1,len(self.regular)+self.interrupted)


def stations(vertices: int, faces: Sequence[tuple[int,...]], labels: Sequence[int], rim: int,
             deadline: float | None) -> Stations:
    incident: dict[int,set[int]] = defaultdict(set)
    slots: dict[int,set[int]] = defaultdict(set)
    owners: dict[Edge,set[int]] = defaultdict(set)
    for face,slot in zip(faces,labels,strict=True):
        check_deadline(deadline,'aligning material crossings')
        for a,b in face_edges(face):
            incident[a].add(b)
            incident[b].add(a)
            slots[a].add(slot)
            owners[edge(a,b)].add(slot)
    regular: list[Station] = []
    interrupted = 0
    for v in range(rim,vertices):
        check_deadline(deadline,'finding material crossings')
        if len(slots[v])!=2:
            continue
        along = sorted(w for w in incident[v] if len(owners[edge(v,w)])==2)
        across = sorted(incident[v].difference(along))
        if (len(along)==len(across)==2 and
                owners[edge(v,across[0])]!=owners[edge(v,across[1])]):
            regular.append(Station(v,(along[0],along[1]),(across[0],across[1])))
        else:
            interrupted += 1
    return Stations(incident,{v for v,s in slots.items() if len(s)>1},regular,interrupted)


def cost(points: Sequence[Point], faces: Sequence[tuple[int,...]], labels: Sequence[int], rim: int,
         deadline: float | None) -> float:
    """What a finished fill pays for its rows bending or stopping at material borders; nothing
    with a single material. `rim` counts its fixed vertices."""
    if all(label==labels[0] for label in labels):
        return 0.
    return stations(len(points),faces,labels,rim,deadline).cost(points)
