# SPDX-License-Identifier: CC0-1.0
"""Fixed-rim bands around a grid of finer or coarser cells than the rim's."""
from collections.abc import Iterator
from math import floor
from .adaptive_topology import Quad, Template, UV


def counts(width: int, height: int, x: int, y: int) -> Iterator[int]:
    """Successive finite constructions up to the per-layout fitting budget."""
    bands = 0
    while True:
        bands += 2*(width+height+x+y)
        width, height = width+2*x,height+2*y
        count = bands+width*height
        if count > 65536:
            return
        yield count
        x,y = width//2,height//2
        if x == y == 0:
            return


def perimeter(w: int, h: int) -> list[tuple[int,int]]:
    return ([(i,0) for i in range(w)]+[(w,j) for j in range(h)]
            +[(w-i,h) for i in range(w)]+[(0,h-j) for j in range(h)])


def merge_starts(length: int, count: int) -> set[int]:
    """Where `count` merges of three edges into one start along a side of `length` edges:
    evenly spread and the same from both ends."""
    starts = {floor((i+.5)*length/count-1.5) for i in range(count//2)}
    starts.update(length-3-i for i in tuple(starts))
    if count%2:
        starts.add((length-3)//2)
    return starts


def most_merges(length: int) -> int:
    """The most edges of a side that can merge, leaving at least one."""
    return length//3


def coarser_count(width: int, height: int, xmerges: int, ymerges: int, layers: int, *, uniform: bool) -> int:
    """How many faces `coarser` makes."""
    w,h,bands = width,height,0
    for _ in range(layers):
        bands += 2*(w+h+xmerges+ymerges)
        w,h = w-2*xmerges,h-2*ymerges
        xmerges,ymerges = (0,0) if uniform else (most_merges(w),most_merges(h))
    return bands+w*h


def coarser(width: int, height: int, xmerges: int, ymerges: int, layers: int, *, uniform: bool) -> Template:
    """Bands around a grid of larger cells than the rim's. In the first band `xmerges` and
    `ymerges` runs of three edges on each side meet one inner edge through four quads. Later
    bands keep their edges when `uniform`, and otherwise merge as many again."""
    w,h = width,height
    outer = list(range(2*(w+h)))
    uv: list[UV] = [(i/w,j/h) for i,j in perimeter(w,h)]
    faces: list[Quad] = []
    lo_x,lo_y,sx,sy = 0.,0.,1.,1.
    for layer in range(layers):
        nx,ny = w-2*xmerges,h-2*ymerges
        margins = 2*(layers-layer) if uniform else 2
        ux,uy = sx/(nx+margins),sy/(ny+margins)
        lo_x,lo_y,sx,sy = lo_x+ux,lo_y+uy,sx-2*ux,sy-2*uy
        first,ring = len(uv),2*(nx+ny)
        uv.extend((lo_x+sx*x/nx,lo_y+sy*y/ny) for x,y in perimeter(nx,ny))
        at = inner = 0
        for length,merges in ((w,xmerges),(h,ymerges),(w,xmerges),(h,ymerges)):
            starts = merge_starts(length,merges)
            i = 0
            while i < length:
                rim = [outer[(at+i+k)%len(outer)] for k in range(4)]
                a,b = first+inner,first+(inner+1)%ring
                if i in starts:
                    p,q = len(uv),len(uv)+1
                    (ax,ay),(bx,by) = uv[a],uv[b]
                    for t in (1,2):
                        x,y = uv[rim[t]]
                        uv.append((.5*(x+ax+t/3*(bx-ax)),.5*(y+ay+t/3*(by-ay))))
                    faces.extend(((rim[0],rim[1],p,a),(rim[1],rim[2],q,p),(rim[2],rim[3],b,q),(p,q,b,a)))
                    i += 3
                else:
                    faces.append((rim[0],rim[1],b,a))
                    i += 1
                inner += 1
            at += length
        outer = list(range(first,first+ring))
        w,h = nx,ny
        xmerges,ymerges = (0,0) if uniform else (most_merges(w),most_merges(h))
    vertices = dict(zip(perimeter(w,h),outer,strict=True))
    for y in range(1,h):
        for x in range(1,w):
            vertices[x,y] = len(uv)
            uv.append((lo_x+sx*x/w,lo_y+sy*y/h))
    faces.extend((vertices[x,y],vertices[x+1,y],vertices[x+1,y+1],vertices[x,y+1])
                 for y in range(h) for x in range(w))
    return Template(2*(width+height),tuple(uv),tuple(faces),width,height,width)


def template(width: int, height: int, xpairs: int, ypairs: int, layers: int, *,
             uniform: bool=False, inner_transition: bool=False) -> Template:
    w,h = width,height
    outer = list(range(2*(w+h)))
    uv: list[UV] = [(i/w,j/h) for i,j in perimeter(w,h)]
    faces: list[Quad] = []
    lo_x,lo_y,sx,sy = 0.,0.,1.,1.
    vertices: dict[tuple[int,int],int] = {}
    expansion=xpairs,ypairs
    for layer in range(layers):
        if inner_transition:
            xpairs,ypairs=expansion if layer==layers-1 else (0,0)
        nx,ny = w+2*xpairs,h+2*ypairs
        margins=2*(layers-layer) if uniform else 2
        ux,uy = sx/(nx+margins),sy/(ny+margins)
        lo_x,lo_y = lo_x+ux,lo_y+uy
        if uniform:
            sx,sy=sx-2*ux,sy-2*uy
            ux,uy=sx/nx,sy/ny
        else:
            sx,sy=ux*nx,uy*ny
        vertices = {}
        for x,y in perimeter(nx,ny):
            vertices[x,y] = len(uv)
            uv.append((lo_x+x*ux,lo_y+y*uy))
        start = 0
        for length,pairs,x,y,dx,dy in ((w,xpairs,0,0,1,0),(h,ypairs,nx,0,0,1),
                                        (w,xpairs,nx,ny,-1,0),(h,ypairs,0,ny,0,-1)):
            # Place pairs from both ends. This preserves a reflected side whenever
            # its parity permits; full mesh symmetry is validated after fitting.
            starts = {round((i+.5)*length/pairs)-1 for i in range(pairs//2)}
            starts.update(length-2-i for i in tuple(starts))
            if pairs%2:
                starts.add(length//2-1)
            i = inner = 0
            while i < length:
                a,b = outer[start+i],outer[(start+i+1)%len(outer)]
                j = vertices[x+inner*dx,y+inner*dy]
                k = vertices[x+(inner+1)*dx,y+(inner+1)*dy]
                if i in starts:
                    c = outer[(start+i+2)%len(outer)]
                    mid,last,end = (vertices[x+(inner+t)*dx,y+(inner+t)*dy] for t in (2,3,4))
                    u,v = uv[mid]
                    uv[mid] = (u-.4*dy*ux,v+.4*dx*uy)
                    faces.extend(((a,b,k,j),(b,last,mid,k),(b,c,end,last)))
                    i += 2
                    inner += 4
                else:
                    faces.append((a,b,k,j))
                    i += 1
                    inner += 1
            start += length
        outer = list(vertices.values())
        w,h,xpairs,ypairs = nx,ny,0 if uniform else nx//2,0 if uniform else ny//2
    for y in range(1,h):
        for x in range(1,w):
            vertices[x,y] = len(uv)
            uv.append((lo_x+sx*x/w,lo_y+sy*y/h))
    faces.extend((vertices[x,y],vertices[x+1,y],vertices[x+1,y+1],vertices[x,y+1])
                 for y in range(h) for x in range(w))
    return Template(2*(width+height),tuple(uv),tuple(faces),width,height,width)
