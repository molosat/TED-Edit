"""Base-backing and separator-heap placement invariants and no-site compatibility; no game or saved layout is used."""
from __future__ import annotations

import hashlib
import math
from dataclasses import replace
from typing import Callable

import numpy as np
import pytest

from tededit import shaping, slope_map, slope_rule
from tededit.agent.authoring import relief_generator, relief_profile, relief_raster
from tededit.agent import base_separators, layer_profiles, playability
from tededit.agent import tools_relief
from tededit.document import MapDocument

SIDE_CELLS = 249
PLAYABLE_FIRST_CELL = 25
PLAYABLE_STOP_CELL = 224
SEEDS: tuple[int, ...] = (0, 1, 2)
FAMILIES: tuple[str, ...] = ("arid", "temperate")
BACK_BEARING_RADIANS = math.atan2(0.4, 0.5)
BASE_COORDINATES_CELLS: tuple[tuple[float, float], ...] = ((74.4, 62.0), (173.6, 186.0))
MAX_COUNT_CHANGE = 1
MAX_BACKING_OFFSET_DEGREES = 60.0
EDGE_SITE_INSET_WORLD = 450.0
MIDPOINT_RATIO = 0.5
# Fixed seeds whose seeded massifs cut no extra approach on these rings (seeds 0, 2 and 3 do, reaching four with the
# fixed plan below); replanning those is shape_reference_relief's job, tested in test_agent_sites_pockets.
SEPARATOR_SEEDS: tuple[int, ...] = (1, 4, 5)
# Two separators in front of a seated backing massif leave the shipped three approaches (Tatooine, Endor).
SEPARATED_APPROACH_COUNT = 3
SEPARATOR_HEAPS_PER_BASE = SEPARATED_APPROACH_COUNT - 1
# Recorded from the generator without base sites, on the synthetic region below. Re-recorded once the massif size cap
# reserved the measured fringe on every profile (it binds the measured outline): arid 0 and 2, temperate 1 and 2 changed.
# Re-recorded when layouts outside the learned evenness were redrawn: temperate 1 and 2 changed.
NO_SITE_LABEL_SHA256: dict[tuple[str, int], str] = {
    ("arid", 0): "ab69edf67b394fa2ccc4cbfe23595b7aa5efafff738501d16499433dee2ed71f",
    ("arid", 1): "a7c3d2b1598e7a5a649ccf1e1e7c85b65ee06a358434b99d8db97a6465ee2f0b",
    ("arid", 2): "b7857e207ea0b524005e2120cd33c285b6d825e88c9d61a7bb765a57a0154917",
    ("temperate", 0): "215102b477bceb6e43b613f5e3d34c848aa000d8c015881ac1d84ba1817f47c0",
    ("temperate", 1): "4693ca97d86f9b0db2ee461b9cf34afe47482af3ec6a08f70e1a9a4617c2f2a6",
    ("temperate", 2): "3e32aae23f8cb45517cf3835771f5f1e1143769f8abc813da612910b922e36b9",
}


@pytest.fixture
def region() -> np.ndarray:
    mask: np.ndarray = np.zeros((SIDE_CELLS, SIDE_CELLS), dtype=bool)
    mask[PLAYABLE_FIRST_CELL:PLAYABLE_STOP_CELL, PLAYABLE_FIRST_CELL:PLAYABLE_STOP_CELL] = True
    return mask


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", SEEDS)
def test_without_sites_keeps_original_labels(region: np.ndarray, family: str, seed: int) -> None:
    layout: relief_generator.MassifLayout = relief_generator.build_massifs(
        region, relief_profile.FAMILY_RELIEF_PROFILES[family], seed)
    assert hashlib.sha256(layout.labels.tobytes()).hexdigest() == NO_SITE_LABEL_SHA256[family, seed]
    assert layout.seated_base_labels == ()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", SEEDS)
def test_two_bases_have_clear_yards_and_separate_backing(region: np.ndarray, family: str, seed: int) -> None:
    sites: tuple[relief_generator.BaseSite, ...] = (
        relief_generator.BaseSite(*BASE_COORDINATES_CELLS[0], BACK_BEARING_RADIANS - math.pi),
        relief_generator.BaseSite(*BASE_COORDINATES_CELLS[1], BACK_BEARING_RADIANS))
    profile: relief_profile.ReliefProfile = relief_profile.FAMILY_RELIEF_PROFILES[family]
    plain: relief_generator.MassifLayout = relief_generator.build_massifs(region, profile, seed)
    layout: relief_generator.MassifLayout = relief_generator.build_massifs(region, profile, seed, sites)
    assert abs(layout.count - plain.count) <= MAX_COUNT_CHANGE
    rows: np.ndarray
    cols: np.ndarray
    rows, cols = np.indices(region.shape)
    for site, label in zip(sites, layout.seated_base_labels):
        distance_world: np.ndarray = np.hypot(rows - site.row_cell, cols - site.col_cell) * shaping.CELL
        assert not (layout.mask & (distance_world < relief_generator.BASE_YARD_RADIUS_WORLD)).any()
        assert label is not None
        cells: np.ndarray = layout.labels == label
        nearest_world: float = float(distance_world[cells].min())
        assert relief_generator.BASE_YARD_RADIUS_WORLD <= nearest_world
        assert nearest_world <= relief_generator.BASE_YARD_RADIUS_WORLD + relief_generator.BACKING_EDGE_TOLERANCE_WORLD
        bearing_radians: float = math.atan2(float(rows[cells].mean()) - site.row_cell,
                                           float(cols[cells].mean()) - site.col_cell)
        difference_radians: float = bearing_radians - site.back_bearing_radians
        difference_degrees: float = math.degrees(math.atan2(math.sin(difference_radians), math.cos(difference_radians)))
        assert abs(difference_degrees) <= MAX_BACKING_OFFSET_DEGREES
    gap_world: float = (relief_generator.MASSIF_GAP_CORRIDOR_RATIO * profile.corridor_width_p50_world
                        + relief_generator.MEASURED_FRINGE_WORLD + relief_generator.MEASURED_FRINGE_WORLD)
    for label in range(1, layout.count + 1):
        distance_world = relief_raster.measure_distance_cells(layout.labels == label) * shaping.CELL
        others: np.ndarray = layout.mask & (layout.labels != label)
        assert float(distance_world[others].min()) >= gap_world


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", SEEDS)
def test_bases_take_the_shapes_at_the_learned_area_percentile(region: np.ndarray, family: str, seed: int,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    sites: tuple[relief_generator.BaseSite, ...] = (
        relief_generator.BaseSite(*BASE_COORDINATES_CELLS[0], BACK_BEARING_RADIANS - math.pi),
        relief_generator.BaseSite(*BASE_COORDINATES_CELLS[1], BACK_BEARING_RADIANS))
    profile: relief_profile.ReliefProfile = relief_profile.FAMILY_RELIEF_PROFILES[family]
    region_km2: float = float(region.sum()) * shaping.CELL ** 2 / relief_generator.SQUARE_WORLD_PER_KM2
    drawn: list[relief_generator._MassifShape] = relief_generator._draw_massif_shapes(
        profile, round(profile.massifs_per_km2 * region_km2),
        np.random.default_rng(seed + relief_generator.SEED_LAYOUT), seed)
    tried: list[relief_generator._MassifShape] = []
    seat: Callable[..., int | None] = relief_generator.seat_massif

    def record_seat(available: np.ndarray, massif: relief_generator._MassifShape, *rest: object) -> int | None:
        tried.append(massif)
        return seat(available, massif, *rest)

    monkeypatch.setattr(relief_generator, "seat_massif", record_seat)
    relief_generator.build_massifs(region, profile, seed, sites)
    first_index: int = round((1.0 - relief_generator.BACKING_MASSIF_AREA_PERCENTILE_RATIO) * (len(drawn) - 1))
    assert tried == drawn[first_index:first_index + len(sites)]
    if first_index > 0:
        assert drawn[0] not in tried


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", SEEDS)
def test_edge_site_preserves_unseated_shapes(region: np.ndarray, family: str, seed: int) -> None:
    site: relief_generator.BaseSite = relief_generator.BaseSite((SIDE_CELLS - 1) * MIDPOINT_RATIO,
        PLAYABLE_FIRST_CELL + EDGE_SITE_INSET_WORLD / shaping.CELL, math.pi)
    profile: relief_profile.ReliefProfile = relief_profile.FAMILY_RELIEF_PROFILES[family]
    plain: relief_generator.MassifLayout = relief_generator.build_massifs(region, profile, seed)
    layout: relief_generator.MassifLayout = relief_generator.build_massifs(region, profile, seed, (site,))
    assert layout.count == plain.count
    assert len(layout.seated_base_labels) == 1


def test_reserved_yards_remain_clear_without_another_seating_attempt(region: np.ndarray) -> None:
    sites: tuple[relief_generator.BaseSite, ...] = tuple(
        relief_generator.BaseSite(row, col, BACK_BEARING_RADIANS) for row, col in BASE_COORDINATES_CELLS)
    layout: relief_generator.MassifLayout = relief_generator.build_massifs(
        region, relief_profile.FAMILY_RELIEF_PROFILES["arid"], SEEDS[0], yard_sites=sites)
    available: np.ndarray = relief_generator.exclude_base_yards(region, sites)
    assert not np.any(layout.mask & ~available)
    assert layout.seated_base_labels == ()


def test_campaign_broad_ground_reshapes_whole_map(monkeypatch: pytest.MonkeyPatch) -> None:
    profile: relief_profile.ReliefProfile = replace(
        relief_profile.FAMILY_RELIEF_PROFILES["temperate"], rock_fine_rms_world=1.0, massif_body_rise_world=1.0,
        ground_scale_world=relief_generator.MIN_GROUND_LATTICE_SCALE_WORLD)
    campaign: MapDocument = MapDocument.new("land", patches="8x8")
    learned: tools_relief.LearnedRelief = tools_relief.LearnedRelief(
        profile, "SYNTHETIC.TED", "mountain", None, None, None)
    monkeypatch.setattr(layer_profiles, "read_document_role", lambda _document: layer_profiles.ROLE_CAMPAIGN)
    scope, window = tools_relief._choose_window(campaign, {}, learned)
    assert scope == tools_relief.REGION_WHOLE_MAP
    assert window.weight.shape == campaign.heights.shape
    assert np.all(window.weight == tools_relief.FULL_WEIGHT_RATIO)


def _plan_front_heaps(site: relief_generator.BaseSite) -> relief_generator.BaseSeparators:
    """The shipped fallback's heaps, evenly spread about the front as base_separators plans them without jitter."""
    separation: base_separators.BaseSeparation = base_separators.SHIPPED_BASE_SEPARATION
    width_world: float = separation.separator_width_p50_world
    spacing_radians: float = (separation.opening_width_p50_world + width_world) / playability.BASE_APPROACH_RADIUS_WORLD
    front_radians: float = site.back_bearing_radians + math.pi
    heaps: tuple[relief_generator.SeparatorHeap, ...] = tuple(relief_generator.SeparatorHeap(
        front_radians + (index - (SEPARATOR_HEAPS_PER_BASE - 1) / 2) * spacing_radians,
        playability.BASE_APPROACH_RADIUS_WORLD, width_world) for index in range(SEPARATOR_HEAPS_PER_BASE))
    return relief_generator.BaseSeparators(site, heaps)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", SEPARATOR_SEEDS)
def test_separator_heaps_split_the_front_into_the_learned_approaches(region: np.ndarray, family: str,
                                                                    seed: int) -> None:
    sites: tuple[relief_generator.BaseSite, ...] = (
        relief_generator.BaseSite(*BASE_COORDINATES_CELLS[0], BACK_BEARING_RADIANS - math.pi),
        relief_generator.BaseSite(*BASE_COORDINATES_CELLS[1], BACK_BEARING_RADIANS))
    generated: relief_generator.GeneratedRelief = relief_generator.generate_relief(
        region, relief_profile.FAMILY_RELIEF_PROFILES[family], seed, base_sites=sites,
        separators=tuple(_plan_front_heaps(site) for site in sites))
    assert generated.seated_separator_count == SEPARATOR_HEAPS_PER_BASE * len(sites)
    crossable: np.ndarray = region & (slope_rule.slope_plane_world(generated.heights_world)
                                      < slope_map.threshold_degrees())
    for team, site in enumerate(sites):
        measured: playability.BaseApproach = playability.measure_base_approach(
            crossable, team, (site.col_cell * shaping.CELL, site.row_cell * shaping.CELL))
        assert measured.approach_count == SEPARATED_APPROACH_COUNT
        assert measured.approach_ring_open_share <= playability.MAX_APPROACH_RING_OPEN_SHARE_RATIO


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", SEPARATOR_SEEDS)
def test_seated_separator_heaps_count_toward_the_learned_massifs(region: np.ndarray, family: str, seed: int) -> None:
    sites: tuple[relief_generator.BaseSite, ...] = (
        relief_generator.BaseSite(*BASE_COORDINATES_CELLS[0], BACK_BEARING_RADIANS - math.pi),
        relief_generator.BaseSite(*BASE_COORDINATES_CELLS[1], BACK_BEARING_RADIANS))
    profile: relief_profile.ReliefProfile = relief_profile.FAMILY_RELIEF_PROFILES[family]
    region_km2: float = float(region.sum()) * shaping.CELL ** 2 / relief_generator.SQUARE_WORLD_PER_KM2
    layout: relief_generator.MassifLayout = relief_generator.build_massifs(
        region, profile, seed, sites, separators=tuple(_plan_front_heaps(site) for site in sites))
    assert layout.seated_separator_count > 0
    assert layout.count <= round(profile.massifs_per_km2 * region_km2)


@pytest.mark.parametrize("seed", SEPARATOR_SEEDS)
def test_a_reference_without_base_massifs_keeps_every_learned_massif(region: np.ndarray, seed: int) -> None:
    """Shipped Endor's massifs all stand clear of its bases' approach rings, so its separator heaps are added to the
    learned massifs instead of taking their place."""
    sites: tuple[relief_generator.BaseSite, ...] = (
        relief_generator.BaseSite(*BASE_COORDINATES_CELLS[0], BACK_BEARING_RADIANS - math.pi),
        relief_generator.BaseSite(*BASE_COORDINATES_CELLS[1], BACK_BEARING_RADIANS))
    profile: relief_profile.ReliefProfile = replace(relief_profile.FAMILY_RELIEF_PROFILES["temperate"],
                                                    base_massif_share=0.0)
    region_km2: float = float(region.sum()) * shaping.CELL ** 2 / relief_generator.SQUARE_WORLD_PER_KM2
    layout: relief_generator.MassifLayout = relief_generator.build_massifs(
        region, profile, seed, sites, separators=tuple(_plan_front_heaps(site) for site in sites))
    assert layout.seated_separator_count > 0
    assert layout.count == round(profile.massifs_per_km2 * region_km2) + layout.seated_separator_count
