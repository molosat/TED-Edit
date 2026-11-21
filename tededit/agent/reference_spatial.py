"""Exact batched numpy KD distance queries; no optional spatial dependency."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LEAF_POINTS = 32
DISTANCE_BATCH_POINTS = 65536


@dataclass(frozen=True)
class DistanceTree:
    points: np.ndarray
    indices: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    children: tuple[DistanceTree, ...]


DistanceTargets = np.ndarray | DistanceTree


def build_distance_tree(points: np.ndarray, indices: np.ndarray | None = None) -> DistanceTree:
    if indices is None:
        indices = np.arange(len(points))
    lower: np.ndarray = points.min(axis=0)
    upper: np.ndarray = points.max(axis=0)
    children: tuple[DistanceTree, ...] = ()
    if len(points) > LEAF_POINTS:
        axis: int = int(np.argmax(upper - lower))
        order: np.ndarray = np.argsort(points[:, axis], kind="stable")
        middle: int = len(order) // 2
        children = tuple(build_distance_tree(points[part], indices[part])
                         for part in (order[:middle], order[middle:]))
    return DistanceTree(points, indices, lower, upper, children)


def _update_nearest_distances(tree: DistanceTree, points: np.ndarray, indices: np.ndarray,
                     best: np.ndarray, exclude_self: bool) -> None:
    bound: np.ndarray = np.maximum(np.maximum(tree.lower - points, points - tree.upper), 0)
    active: np.ndarray = np.flatnonzero(np.sum(bound * bound, axis=1) < best)
    if not active.size:
        return
    if tree.children:
        _update_distances_from_children(tree.children, points, indices, best, active, exclude_self)
        return
    distances: np.ndarray = np.sum((points[active, None] - tree.points[None]) ** 2, axis=-1)
    if exclude_self:
        distances[indices[active, None] == tree.indices[None]] = np.inf
    best[active] = np.minimum(best[active], distances.min(axis=1))


def _update_distances_from_children(children: tuple[DistanceTree, ...], points: np.ndarray, indices: np.ndarray,
                    best: np.ndarray, active: np.ndarray, exclude_self: bool) -> None:
    left: DistanceTree
    right: DistanceTree
    left, right = children
    left_bound: np.ndarray = np.maximum(np.maximum(left.lower - points[active], points[active] - left.upper), 0)
    right_bound: np.ndarray = np.maximum(np.maximum(right.lower - points[active], points[active] - right.upper), 0)
    nearer_left: np.ndarray = np.sum(left_bound ** 2, axis=1) <= np.sum(right_bound ** 2, axis=1)
    # Each query visits its nearer half first, including when the batch spans both halves.
    for near, far, mask in ((left, right, nearer_left), (right, left, ~nearer_left)):
        selected: np.ndarray = active[mask]
        if not selected.size:
            continue
        values: np.ndarray = best[selected].copy()
        _update_nearest_distances(near, points[selected], indices[selected], values, exclude_self)
        _update_nearest_distances(far, points[selected], indices[selected], values, exclude_self)
        best[selected] = values


def nearest_distances(points: np.ndarray, targets: DistanceTargets, *, exclude_self: bool = False) -> np.ndarray:
    if isinstance(targets, np.ndarray) and not len(targets):
        return np.full(len(points), np.inf)
    tree: DistanceTree = build_distance_tree(targets) if isinstance(targets, np.ndarray) else targets
    distances: np.ndarray = np.full(len(points), np.inf)
    for start in range(0, len(points), DISTANCE_BATCH_POINTS):
        stop: int = start + DISTANCE_BATCH_POINTS
        _update_nearest_distances(tree, points[start:stop], np.arange(start, min(stop, len(points))),
                         distances[start:stop], exclude_self)
    return np.sqrt(distances)
