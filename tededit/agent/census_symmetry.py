"""Measure map symmetry from planes and typed positions; never edit map data."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, asdict
from typing import TypedDict, cast

import numpy as np

from tededit.document import MapDocument
from .reference_spatial import nearest_distances

SYMMETRIES = ("x_axis", "y_axis", "diagonal", "anti_diagonal", "rotation_180")
REFLECTIONS = SYMMETRIES[:-1]
XY_DIMENSIONS = 2
EXACT_COORDINATE_DECIMALS = 9


@dataclass(frozen=True)
class SymmetryScore:
    heights: float | None
    textures: float | None
    objects: float | None
    score: float
    departure_ratio: float


class SymmetryComponents(TypedDict):
    heights: float | None
    textures: float | None
    objects: float | None
    score: float
    departure_ratio: float


class SymmetryResult(TypedDict):
    best: str
    score: float
    departure_ratio: float
    axes: dict[str, SymmetryComponents]


def transform_points(points: np.ndarray, symmetry: str) -> np.ndarray:
    transformed: np.ndarray = points.copy()
    if symmetry == "x_axis":
        transformed[:, 1] = 1 - points[:, 1]
    elif symmetry == "y_axis":
        transformed[:, 0] = 1 - points[:, 0]
    elif symmetry == "diagonal":
        transformed[:, :XY_DIMENSIONS] = points[:, [1, 0]]
    elif symmetry == "anti_diagonal":
        transformed[:, :XY_DIMENSIONS] = 1 - points[:, [1, 0]]
    else:
        transformed[:, :XY_DIMENSIONS] = 1 - points[:, :XY_DIMENSIONS]
    return transformed


def _plane_scores(plane: np.ndarray, symmetry: str, *, categorical: bool) -> tuple[float, float]:
    rows: np.ndarray
    columns: np.ndarray
    rows, columns = np.indices(plane.shape)
    points: np.ndarray = np.column_stack((columns.ravel() / max(1, plane.shape[1] - 1),
                                          rows.ravel() / max(1, plane.shape[0] - 1)))
    reflected: np.ndarray = transform_points(points, symmetry)
    sample_columns: np.ndarray = np.rint(reflected[:, 0] * (plane.shape[1] - 1)).astype(int)
    sample_rows: np.ndarray = np.rint(reflected[:, 1] * (plane.shape[0] - 1)).astype(int)
    differences: np.ndarray = np.abs(plane.astype(float).ravel() - plane[sample_rows, sample_columns])
    departure_ratio: float = float(np.mean(differences != 0))
    if categorical:
        return 1 - departure_ratio, departure_ratio
    height_range: float = float(np.ptp(plane.astype(float)))
    score: float = 1 - float(differences.mean()) / height_range if height_range else 1.0
    return score, departure_ratio


def _object_scores(document: MapDocument, symmetry: str) -> tuple[float | None, float]:
    if not document.objects:
        return None, 0.0
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    xmin, xmax, ymin, ymax = document.placement_bounds()
    dimensions: np.ndarray = np.array([xmax - xmin, ymax - ymin])
    groups: dict[int, list[tuple[float, float]]] = {}
    for placed in document.objects:
        groups.setdefault(placed.type_crc, []).append(placed.position[:XY_DIMENSIONS])
    error = 0.0
    exact_count = 0
    for positions in groups.values():
        points: np.ndarray = (np.asarray(positions) - [xmin, ymin]) / dimensions
        reflected: np.ndarray = transform_points(points, symmetry)
        # Multiset overlap catches duplicate placements that nearest distances alone miss.
        original_counts: Counter = Counter(map(tuple, points.round(EXACT_COORDINATE_DECIMALS)))
        reflected_counts: Counter = Counter(map(tuple, reflected.round(EXACT_COORDINATE_DECIMALS)))
        exact_count += sum((original_counts & reflected_counts).values())
        error += float(np.minimum(nearest_distances(reflected, points), 1).sum())
    count: int = len(document.objects)
    return 1 - error / count, 1 - exact_count / count


def compute_symmetry(document: MapDocument) -> SymmetryResult:
    scores: dict[str, SymmetryScore] = {}
    for symmetry in SYMMETRIES:
        heights: tuple[float, float] | None = (_plane_scores(document.heights, symmetry, categorical=False)
                                              if document.kind == "land" else None)
        textures: tuple[float, float] | None = (_plane_scores(document.layers, symmetry, categorical=True)
                                               if document.kind == "land" else None)
        objects: float | None
        object_departure: float
        objects, object_departure = _object_scores(document, symmetry)
        components: list[float] = [pair[0] for pair in (heights, textures) if pair is not None]
        departures: list[float] = [pair[1] for pair in (heights, textures) if pair is not None]
        if objects is not None:
            components.append(objects)
            departures.append(object_departure)
        scores[symmetry] = SymmetryScore(heights[0] if heights else None, textures[0] if textures else None,
                                        objects, float(np.mean(components)) if components else 1.0,
                                        float(np.mean(departures)) if departures else 0.0)
    best: str = max(scores, key=lambda name: scores[name].score)
    return {"best": best, "score": scores[best].score, "departure_ratio": scores[best].departure_ratio,
            "axes": {name: cast(SymmetryComponents, asdict(score)) for name, score in scores.items()}}
