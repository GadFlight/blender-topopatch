"""Vertex manifold classification from owned edge endpoints and face-corner fans."""
import numpy as np
from .batch_data import Flags, Integers, MeshData, frozen


def flags(data: MeshData) -> Flags:
    """Boundary fans qualify; isolated, wire, overfull and disconnected fans do not."""
    native = data.native_input()
    if native is not None:
        return np.frombuffer(native.manifold_flags(), dtype=np.bool_)
    return fallback(data)


def fallback(data: MeshData) -> Flags:
    """Vectorized component relaxation on edge-endpoint nodes, with immutable output."""
    source = data.source
    edges: np.ndarray[tuple[int, int], np.dtype[np.int32]] = source.edges
    count = len(source.positions)
    endpoints = edges.reshape(-1)
    users = np.bincount(source.corner_edges, minlength=len(edges))
    present: Flags = np.bincount(endpoints, minlength=count) > 0
    valid: Flags = present.copy()
    np.logical_and.at(valid, endpoints, np.repeat((users > 0) & (users <= 2), 2))
    boundaries = np.bincount(edges[users == 1].reshape(-1), minlength=count)
    valid &= boundaries <= 2
    corners = source.corner_vertices
    outgoing = source.corner_edges
    previous = np.arange(len(corners), dtype=np.int32) - 1
    starts = source.face_offsets[:-1]
    previous[starts] = source.face_offsets[1:] - 1
    incoming = outgoing[previous]
    outgoing_end: Flags = np.not_equal(edges[:, 0][outgoing], corners)
    incoming_end: Flags = np.not_equal(edges[:, 0][incoming], corners)
    a: Integers = outgoing * 2 + outgoing_end.astype(np.int32)
    b: Integers = incoming * 2 + incoming_end.astype(np.int32)
    labels = np.arange(len(endpoints), dtype=np.int32)
    while len(labels) > 0:
        old = labels.copy()
        shared = np.minimum(labels[a], labels[b])
        np.minimum.at(labels, a, shared)
        np.minimum.at(labels, b, shared)
        labels = labels[labels]
        if np.array_equal(old, labels):
            break
    smallest = np.full(count, len(endpoints), dtype=np.int32)
    largest = np.full(count, -1, dtype=np.int32)
    np.minimum.at(smallest, endpoints, labels)
    np.maximum.at(largest, endpoints, labels)
    connected: Flags = np.equal(smallest, largest)
    return frozen(valid & connected)
