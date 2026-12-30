# SPDX-License-Identifier: CC0-1.0
"""Donor faces and surface samples for Blender's custom-data interpolation adapter."""
from dataclasses import dataclass
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .surface_nearest import SampleIndex, nearest_point, polygon_tree
from .analysis_engine import current_engine, using_native
from .batch_arrays import Floats, Integers, integer_list


def centers(positions: Floats, offsets: Integers, corners: Integers) -> Floats:
    counts = np.diff(offsets)
    owners = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    sums = np.zeros((len(counts), 3), dtype=np.float32)
    np.add.at(sums, owners, positions[corners])
    return sums*np.reciprocal(counts.astype(np.float32))[:, None]


@dataclass(frozen=True)
class Transfer:
    vertices: Integers
    faces: Integers
    corners: Integers
    vertex_samples: Floats
    corner_samples: Floats


def nearest(donors: Floats, points: Floats) -> Integers:
    engine = current_engine() if using_native() else None
    if engine is not None:
        return np.asarray(engine.nearest_rows(donors,points),dtype=np.int32)
    index = SampleIndex([Vector((row.item(0), row.item(1), row.item(2))) for row in donors])
    rows = [index.closest(Vector((p.item(0), p.item(1), p.item(2)))).row for p in points]
    return np.asarray(rows, dtype=np.int32)


@dataclass(frozen=True)
class SurfaceSamples:
    """The donor face owning each query's surface sample, and the sample's position."""
    faces: Integers
    points: Floats


def surface_samples(source: Floats, offsets: Integers, corners: Integers, queries: Floats,
                    preferred: Integers, selected: list[int] | None = None) -> SurfaceSamples:
    engine = current_engine() if using_native() else None
    if engine is not None:
        native = engine.attribute_samples(source,offsets,corners,queries,preferred,selected)
        return SurfaceSamples(np.asarray(native.faces,dtype=np.int32),
                              np.asarray(native.points,dtype=np.float32).reshape(-1,3))
    faces = list(range(len(offsets)-1)) if selected is None else selected
    rows = [integer_list(corners[offsets.item(f):offsets.item(f+1)]) for f in faces]
    coordinates = source.tolist()
    indexed = polygon_tree(coordinates, rows)
    tree, source_rows = indexed.tree, indexed.owners
    face_rows = dict(zip(faces,rows,strict=True))
    individual: dict[int,BVHTree] = {}
    owners: list[int] = []
    samples: list[tuple[float,float,float]] = []
    epsilon = float(8*np.finfo(np.float32).eps)
    for i,query in enumerate(queries):
        target = query.item(0),query.item(1),query.item(2)
        origin = Vector(target)
        hit = nearest_point(tree,origin)
        point,face,distance = hit.location,hit.index,hit.distance
        if point is None or face is None or distance is None:
            raise ValueError('Attribute transfer requires at least one donor face')
        owner = faces[source_rows[face]]
        chosen = preferred.item(i)
        tolerance = epsilon*max(map(abs,target))
        if chosen!=owner:
            cached = individual.get(chosen)
            if cached is None:
                polygon = face_rows[chosen]
                cached = polygon_tree([coordinates[v] for v in polygon],[range(len(polygon))]).tree
                individual[chosen] = cached
            hit,_,_,gap = cached.find_nearest(origin)
            if hit is not None and gap is not None and gap<=distance+tolerance:
                point,distance,owner = hit,gap,chosen
        owners.append(owner)
        samples.append(target if distance<=tolerance else (point.x,point.y,point.z))
    return SurfaceSamples(np.asarray(owners,dtype=np.int32),
                          np.asarray(samples,dtype=np.float32).reshape(-1,3))


def plan(source_positions: Floats, source_offsets: Integers, source_corners: Integers,
         positions: Floats, offsets: Integers, corners: Integers, *,
         source_slots: Integers, materials: tuple[int,...] | None = None) -> Transfer:
    """Where each output element samples the source. A face without a chosen material keeps that
    of its nearest source face, and its corners sample only faces of the face's own material."""
    # Keep the search and its distance tolerance local to the donor rather than
    # dependent on how far the mesh's coordinates sit from the origin.
    origin = source_positions[:1]
    local_source: Floats = source_positions-origin
    queries: Floats = positions-origin
    donors = centers(local_source,source_offsets,source_corners)
    target_faces = centers(queries,offsets,corners)
    nearest_rows = nearest(donors,np.concatenate((queries,target_faces)))
    preferred,faces = nearest_rows[:len(positions)],nearest_rows[len(positions):]
    sampled = surface_samples(local_source,source_offsets,source_corners,queries,preferred)
    vertices,vertex_samples = sampled.faces,sampled.points
    loops = vertices[corners]
    loop_samples = vertex_samples[corners]
    slots: Integers = source_slots[faces] if materials is None else np.asarray(materials,dtype=np.int32)
    if materials is not None or len(np.unique(source_slots))>1:
        loop_slots = np.repeat(slots,np.diff(offsets))
        # A seam vertex belongs to both islands. Blender interpolates a loop
        # from one source face, so choose it on the output polygon's side.
        wrong_faces = np.not_equal(source_slots[faces],slots)
        wrong_loops = np.not_equal(source_slots[loops],loop_slots)
        affected_slots = np.unique(np.concatenate((slots[wrong_faces],loop_slots[wrong_loops])))
        for index in range(len(affected_slots)):
            slot = int(affected_slots.item(index))
            sources = np.flatnonzero(np.equal(source_slots,slot))
            fs = np.flatnonzero(np.logical_and(wrong_faces,np.equal(slots,slot)))
            ls = np.flatnonzero(np.logical_and(wrong_loops,np.equal(loop_slots,slot)))
            verts,indices = np.unique(corners[ls],return_inverse=True)
            if len(fs):
                faces[fs] = sources[nearest(donors[sources],target_faces[fs])]
            if len(ls):
                preferred = sources[nearest(donors[sources],queries[verts])].astype(np.int32)
                resampled = surface_samples(local_source,source_offsets,source_corners,
                                            queries[verts],preferred,
                                            integer_list(sources.astype(np.int32)))
                loops[ls] = resampled.faces[indices]
                loop_samples[ls] = resampled.points[indices]
    donor_points = source_positions[source_corners]
    target_points = positions[corners]
    engine = current_engine() if using_native() else None
    if engine is not None:
        matched = engine.matching_faces(donor_points,source_offsets,target_points,offsets,faces)
    else:
        matched: list[bool] = []
        for i in range(len(faces)):
            row = faces.item(i)
            old = donor_points[source_offsets.item(row):source_offsets.item(row+1)]
            new = target_points[offsets.item(i):offsets.item(i+1)]
            matched.append(len(old)==len(new) and any(
                np.array_equal(new,np.roll(order,-start,axis=0))
                for order in (old,old[::-1]) for start in range(len(old))
                if np.array_equal(new[:1],order[start:start+1])))
    # A retained polygon has one unambiguous side of every UV seam at its corners.
    corner_counts = np.diff(offsets)
    retained = np.repeat(matched,corner_counts)
    loops[retained] = np.repeat(faces,corner_counts)[retained]
    vertex_samples += origin
    loop_samples += origin
    loop_samples[retained] = target_points[retained]
    return Transfer(vertices,faces,loops,vertex_samples,loop_samples)
