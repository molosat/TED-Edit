"""Reproduce W2 scatter calibration from shipped maps; caches stay in pytest profiles."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tededit import gamedata, scatter
from tededit.agent import reference
from tededit.agent.tools_objects import classify_dressing_category
from tededit.agent.tools_space import DEFAULT_BELT_DENSITY_PER_HECTARE
from tededit.document import MapDocument
from tededit.templates import TemplateProvider

CALIBRATION_SEED = 17
LOCAL_DENSITY_NEAREST_FACTOR = 4.0
CALIBRATION_BELT_LENGTH_WORLD = 14000.
CALIBRATION_BELT_WIDTH_WORLD = 2000.


def record_belt_density(points: np.ndarray, ratio: float, densities: list[float]) -> None:
    if ratio >= 1.:
        return
    distances: np.ndarray = reference.nearest_distances(points, points, exclude_self=True)
    nearest_world: float = float(np.median(distances))
    if nearest_world <= 0:
        return
    density: float = scatter.AREA_UNIT / (LOCAL_DENSITY_NEAREST_FACTOR * nearest_world ** 2)
    densities.append(density)


def test_shipped_skirmish_clustering_and_belt_density() -> None:
    roots: list[Path] = gamedata.find_game_roots()
    if not roots:
        pytest.skip("No configured game data is readable for W2 calibration")
    game: gamedata.GameData = gamedata.GameData(roots[0])
    names: dict[int, str] = gamedata.type_names(game)
    stock_ratios: dict[str, list[float]] = {"trees": [], "rocks": []}
    generated_ratios: dict[str, list[float]] = {"trees": [], "rocks": []}
    belt_densities: list[float] = []
    land_paths: list[str] = game.list("DATA/ART/MAPS/_MP_LAND_*.TED")
    space_paths: list[str] = game.list("DATA/ART/MAPS/_MP_SPACE_*.TED")
    assert land_paths and space_paths, "Both land and space shipped maps are required"
    paths: list[str] = land_paths + space_paths
    for path in paths:
        document: MapDocument = MapDocument.from_bytes(game.read(path), persist_cache=False)
        provider: TemplateProvider = TemplateProvider(document, names)
        xmin, xmax, ymin, ymax = document.placement_bounds()
        area_world_squared: float = (xmax - xmin) * (ymax - ymin)
        groups: dict[str, list[tuple[float, float]]] = {}
        for placed in document.objects:
            name: str = provider.type_name(placed)
            category: str = classify_dressing_category(name)
            if document.kind == "space" and "ASTEROID" not in name.upper():
                continue
            if category in stock_ratios:
                groups.setdefault(category, []).append(placed.position[:2])
        for category, points in groups.items():
            if len(points) < reference.MIN_CLUSTERING_OBJECTS:
                continue
            xy: np.ndarray = np.asarray(points)
            ratio: float = reference.compute_clustering_ratio(xy, area_world_squared)
            if document.kind == "space":
                record_belt_density(xy, ratio, belt_densities)
                continue
            stock_ratios[category].append(ratio)
            side_world: float = math.sqrt(area_world_squared)
            shape: scatter.PolygonShape = scatter.PolygonShape(((0., 0.), (side_world, 0.), (side_world, side_world), (0., side_world)))
            density: float = len(points) * scatter.AREA_UNIT / area_world_squared
            count: int
            radius_world: float
            count, radius_world = scatter.calculate_cluster_defaults(area_world_squared, density)
            rng: np.random.Generator = np.random.default_rng(CALIBRATION_SEED)
            centres: np.ndarray = scatter.sample_cluster_centres(rng, shape, count)
            sample: scatter.Sample = scatter.sample_and_claim_clustered_points(rng, shape, density, scatter.SpacingIndex(),
                shape.contains, centres, radius_world, scatter.DEFAULT_CLUSTER_FALLOFF)
            assert len(sample.points) == len(points), path
            generated_ratios[category].append(reference.compute_clustering_ratio(sample.points, area_world_squared))
            even: scatter.Sample = scatter.area_points(np.random.default_rng(CALIBRATION_SEED), shape, density, 0., (), shape.contains)
            assert generated_ratios[category][-1] < reference.compute_clustering_ratio(even.points, area_world_squared), path
    # Generation tuning is checked against the full stock envelope, with no new map-validity gate.
    for category, values in generated_ratios.items():
        assert values
        assert min(values) >= min(stock_ratios[category])
        assert max(values) <= max(stock_ratios[category])
    assert min(belt_densities) <= DEFAULT_BELT_DENSITY_PER_HECTARE <= max(belt_densities)
    curve: np.ndarray = np.array(((0., 0.), (CALIBRATION_BELT_LENGTH_WORLD, 0.)))
    sample: scatter.Sample = scatter.sample_and_claim_belt_points(np.random.default_rng(CALIBRATION_SEED), curve, CALIBRATION_BELT_WIDTH_WORLD,
        DEFAULT_BELT_DENSITY_PER_HECTARE, (), scatter.SpacingIndex(), lambda points: np.ones(len(points), dtype=bool))
    assert len(sample.points) == round(CALIBRATION_BELT_LENGTH_WORLD * CALIBRATION_BELT_WIDTH_WORLD * DEFAULT_BELT_DENSITY_PER_HECTARE / scatter.AREA_UNIT)
    nearest_world = float(np.median(reference.nearest_distances(sample.points, sample.points, exclude_self=True)))
    assert min(belt_densities) <= scatter.AREA_UNIT / (LOCAL_DENSITY_NEAREST_FACTOR * nearest_world ** 2) <= max(belt_densities)
