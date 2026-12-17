# SPDX-License-Identifier: CC0-1.0
"""Bounded three-corner quad layouts with one interior degree-three vertex."""
from collections.abc import Iterator
from itertools import combinations
from math import atan2
from .adaptive_topology import Patch, Point
from .geometry import check_deadline


def widths(count: int, corners: tuple[int,int,int]) -> tuple[int,int,int] | None:
    """Quad counts along the three spokes, or None when the corners admit no layout."""
    a,b,c = corners[1]-corners[0],corners[2]-corners[1],count-corners[2]+corners[0]
    result = ((a+b-c)//2,(b+c-a)//2,(a+c-b)//2)
    return None if count%2 or min(result)<1 else result


def topology(count: int, corners: tuple[int,int,int]) -> tuple[list[tuple[int,...]],int] | None:
    spans = widths(count,corners)
    if spans is None:
        return None
    centre,total = count,count+1
    def spoke(start: int, edges: int) -> list[int]:
        nonlocal total
        inner = list(range(total,total+edges-1))
        total += edges-1
        return [start%count,*inner,centre]
    x,y,z = spans
    first,second,third = spoke(corners[0]+x,y),spoke(corners[1]+y,z),spoke(corners[2]+z,x)
    faces: list[tuple[int,...]] = []
    def region(corner: int, width: int, height: int, right: list[int], top: list[int]) -> None:
        nonlocal total
        rows = [[(corner+i)%count for i in range(width+1)]]
        for j in range(1,height):
            rows.append([(corner-j)%count,*range(total,total+width-1),right[j]])
            total += width-1
        rows.append(top)
        faces.extend((rows[j][i],rows[j][i+1],rows[j+1][i+1],rows[j+1][i])
                     for j in range(height) for i in range(width))
    region(corners[0],x,y,first,third)
    region(corners[1],y,z,second,first)
    region(corners[2],z,x,third,second)
    return faces,total


def candidates(boundary: tuple[Point,...], normal: Point,
               deadline: float | None) -> Iterator[Patch]:
    """At most 64 layouts/65536 generated faces; work does not depend on the time budget."""
    count = len(boundary)
    if count<12 or count%2:
        return
    turns: list[float] = []
    for i,p in enumerate(boundary):
        if i%256==0:
            check_deadline(deadline,'locating three-sided corners')
        u = tuple(p[k]-boundary[i-1][k] for k in range(3))
        v = tuple(boundary[(i+1)%count][k]-p[k] for k in range(3))
        cross = (u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])
        turns.append(atan2(sum(cross[k]*normal[k] for k in range(3)),
                           sum(u[k]*v[k] for k in range(3))))
    ranked = sorted(range(count),key=lambda i:(-sum(turns[(i+j)%count]
        for j in range(-3,4)),i))[:12]
    centre: Point = (sum(p[0] for p in boundary)/count,sum(p[1] for p in boundary)/count,
                     sum(p[2] for p in boundary)/count)
    generated = cells = 0
    for corners in combinations(sorted(ranked),3):
        check_deadline(deadline,'building three-sided layouts')
        spans = widths(count,corners)
        if spans is None:
            continue
        x,y,z = spans
        size = x*y+y*z+z*x
        if generated==64 or cells+size>65536:
            break
        built = topology(count,corners)
        assert built is not None
        faces,total = built
        generated += 1
        cells += size
        yield Patch(count,boundary+(centre,)*(total-count),tuple(faces))
