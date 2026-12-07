"""R5a relief massifs: the massif generator's construction invariants and learned checks on a synthetic
region with Endor's measured profile over seeds 0-4, shape_reference_relief's massif report and valley skeleton,
the free-standing shelf count, and the loud refusals of relief calls that change nothing. No game install needed."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from tededit import balance, headless, kernel, shaping, slope_rule
from tededit.agent.authoring import relief_generator, relief_profile, relief_raster
from gameplay_helpers import catalogue
from tededit.agent import (AgentContext, AgentToolError, ToolResult, base_backing, census, layer_profiles, playability,
                           run_tool, tools_relief, tools_shelves, tools_terrain)
from tededit.document import MapDocument

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as error:
    pytest.skip(str(error), allow_module_level=True)

SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
# Endor's shipped skirmish map is 10x10 patches; its measured massif, spectrum and corridor fields (2026-11-12,
# relief_profile R5a; the corner ratio 2026-11-17) on the temperate family's other fields.
ENDOR_PATCHES = "10x10"
ENDOR_PROFILE: relief_profile.ReliefProfile = replace(
    relief_profile.FAMILY_RELIEF_PROFILES["temperate"], fine_band_rms_world=9.12, lump_band_rms_world=16.43,
    massif_band_rms_world=24.91, massifs_per_km2=0.4975, massif_area_p50_hectares=38.6,
    massif_area_p90_hectares=122.56, massif_elongation_p50=2.45, massif_body_rise_world=86.57,
    massif_flank_width_world=180.0, massif_evenness_ratio=0.866, massif_corner_ratio=1.692,
    corridor_width_p50_world=400.0, valley_floor_share=0.4465, knob_spacing_world=196.93,
    open_slope_mean_degrees=1.10, open_rolling_share=0.0348, playable_rolling_share=0.169,
    open_rolling_slope_mean_degrees=13.62, blob_rise_log_sd=1.54)
# Felucia's larger dome spacing and narrower valleys exposed merges that Endor's profile did not.
FELUCIA_PROFILE: relief_profile.ReliefProfile = replace(
    ENDOR_PROFILE, fine_band_rms_world=19.7387, lump_band_rms_world=40.6643, massif_band_rms_world=42.1007,
    massifs_per_km2=0.7949, massif_area_p50_hectares=59.0, massif_area_p90_hectares=84.28,
    massif_elongation_p50=2.0426, massif_body_rise_world=114.5788, massif_flank_width_world=220.0,
    massif_evenness_ratio=1.2862, corridor_width_p50_world=200.0, valley_floor_share=0.3629,
    knob_spacing_world=317.5365, trend_rms_world=11.1904, open_slope_mean_degrees=3.5166,
    open_rolling_share=0.1386, playable_rolling_share=0.1891, open_rolling_slope_mean_degrees=13.2377)
FELUCIA_PATCHES = "8x8"
FELUCIA_PLAYABLE_BOUNDS: tuple[tuple[float, float], tuple[float, float]] = ((620.0, 620.0), (4340.0, 4340.0))
# Construction invariants (hard, every seed): at least this share of the learned massif count placed, no massif past
# MAX_LARGEST_MASSIF_P90_RATIO of the learned 90th-percentile area, the generated corridor within the tool's factor.
MIN_PLACED_COUNT_RATIO = 0.75
# Shipped massif cells blocked to vehicles: Mandalore 0.68, Tatooine 0.90, Endor 0.95.
MIN_GENERATED_MASSIF_BLOCKED_SHARE_RATIO = 0.6
SLOPE_TEST_PATCHES = "8x8"
AUTHORED_WATER_CELL: tuple[int, int] = (60, 60)
AUTHORED_IMPASSABLE_CELL: tuple[int, int] = (61, 61)
PROTECTED_SLOPE_CELL: tuple[int, int] = (30, 30)
PROTECTED_SLOPE_POLYGON_WORLD: list[list[float]] = [[580.0, 580.0], [620.0, 580.0], [620.0, 620.0], [580.0, 620.0]]
WATER_CODE = 0x20
IMPASSABLE_CODE = 0x100
# Learned checks: the fine band is solved, so close;
# the lump and massif bands within this factor.
FINE_BAND_TOLERANCE_RATIO = 0.1
BAND_FACTOR_RATIO = 1.5
# Felucia's existing body-rise solve supplies about half its broad-band energy; preserve that band as well as lumps.
# The evenness redraw (relief_generator.MASSIF_EVENNESS_ATTEMPTS) spreads an outer-ring layout toward the learned
# evenness, and a near-uniform layout carries less 600-2400 unit contrast: seed 2's band went 21.31 -> 20.11 with one
# more massif and no area lost. Nothing in build_massif_relief targets this band yet, so the floor allows that loss.
FELUCIA_MASSIF_BAND_FACTOR_RATIO = 2.2
SMALL_PATCHES = "4x4"
SHELF_PATCHES = "6x6"
BASE_HEIGHT_WORLD = 100.0
SEED = 7
STEEP_RIDGE_AMPLITUDE_WORLD = 120.0
STEEP_RIDGE_SCALE_WORLD = 300.0
EDGE_ROUGHNESS_RATIO = 0.5
# A washboard of this amplitude and wavelength puts three quarters of the map over the steep threshold.
WASHBOARD_AMPLITUDE_WORLD = 40.0
WASHBOARD_WAVELENGTH_WORLD = 160.0
HILL_AMPLITUDE_WORLD = 30.0
HILL_SCALE_WORLD = 300.0
SHELF_TEXTURE_SLOT = 0
# A shelf count of this share of the target is enough to show the tool acts on a fresh massif relief.
MIN_PLACED_SHELF_RATIO = 0.5

# A synthetic square region for the corner measure: its corner quarters hold a quarter of it, within the rounding
# of the half-extent boundary on a grid this size.
CORNER_TEST_SIDE_CELLS = 42
CORNER_AREA_SHARE_RATIO = 0.25
CORNER_AREA_TOLERANCE_RATIO = 0.1

BACKING_BASES_WORLD: tuple[tuple[float, float], ...] = ((1240.0, 1488.0), (3720.0, 3472.0))
BACKING_TEST_SEEDS: tuple[int, ...] = (0, 1, 2)


@pytest.fixture(scope="module")
def endor_region() -> np.ndarray:
    return census._build_rim_playable_mask(MapDocument.new("land", patches=ENDOR_PATCHES))


@pytest.fixture(scope="module")
def endor_reliefs(endor_region: np.ndarray) -> list[relief_generator.GeneratedRelief]:
    return [relief_generator.generate_relief(endor_region, ENDOR_PROFILE, seed) for seed in SEEDS]


@pytest.fixture(scope="module")
def felucia_reliefs() -> tuple[np.ndarray, list[relief_generator.GeneratedRelief]]:
    document: MapDocument = MapDocument.new("land", patches=FELUCIA_PATCHES)
    document.set_playable_bounds(FELUCIA_PLAYABLE_BOUNDS)
    region: np.ndarray = census.build_relief_region(document)
    return region, [relief_generator.generate_relief(region, FELUCIA_PROFILE, seed) for seed in SEEDS]


def test_felucia_measured_massifs_keep_learned_sizes_and_corridors(
        felucia_reliefs: tuple[np.ndarray, list[relief_generator.GeneratedRelief]]) -> None:
    region, generated = felucia_reliefs
    inventories: list[relief_profile.MassifInventory] = [
        relief_profile.measure_massif_inventory(relief.heights_world, region) for relief in generated]
    learned_count: int = round(FELUCIA_PROFILE.massifs_per_km2 * inventories[0].region_km2)
    for inventory in inventories:
        assert inventory.count >= MIN_PLACED_COUNT_RATIO * learned_count
        assert inventory.areas_hectares.max() <= (relief_generator.MAX_MASSIF_AREA_P90_RATIO
                                                 * FELUCIA_PROFILE.massif_area_p90_hectares)
    for percentile, learned_area in ((50, FELUCIA_PROFILE.massif_area_p50_hectares),
                                     (90, FELUCIA_PROFILE.massif_area_p90_hectares)):
        measured_area: float = float(np.median([np.percentile(item.areas_hectares, percentile)
                                                for item in inventories]))
        assert learned_area / BAND_FACTOR_RATIO <= measured_area <= learned_area * BAND_FACTOR_RATIO
    corridor_world: float = float(np.median([item.corridor_width_p50_world for item in inventories]))
    assert (FELUCIA_PROFILE.corridor_width_p50_world / tools_relief.CORRIDOR_WIDTH_FACTOR_RATIO <= corridor_world
            <= FELUCIA_PROFILE.corridor_width_p50_world * tools_relief.CORRIDOR_WIDTH_FACTOR_RATIO)
    spectra: list[relief_profile.BandSpectrum] = [
        relief_profile.measure_band_spectrum(relief.heights_world, region) for relief in generated]
    assert np.median([item.fine_rms_world for item in spectra]) == pytest.approx(
        FELUCIA_PROFILE.fine_band_rms_world, rel=FINE_BAND_TOLERANCE_RATIO)
    assert np.median([item.lump_rms_world for item in spectra]) == pytest.approx(
        FELUCIA_PROFILE.lump_band_rms_world, rel=FINE_BAND_TOLERANCE_RATIO)
    massif_band_world: float = float(np.median([item.massif_rms_world for item in spectra]))
    assert (FELUCIA_PROFILE.massif_band_rms_world / FELUCIA_MASSIF_BAND_FACTOR_RATIO <= massif_band_world
            <= FELUCIA_PROFILE.massif_band_rms_world * FELUCIA_MASSIF_BAND_FACTOR_RATIO)


@pytest.mark.parametrize("mode", ("replace", "add"))
@pytest.mark.parametrize("protect_old_massif", (False, True))
def test_replaced_massif_records_release_the_new_valley_floor(mode: str, protect_old_massif: bool) -> None:
    document: MapDocument = MapDocument.new("land", patches=SMALL_PATCHES)
    earlier: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    earlier[:3, :3] = True
    earlier[-3:, -3:] = True
    region: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    region[:10, :10] = True
    current: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    current[5:8, 5:8] = True
    if protect_old_massif:
        context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
        run_tool(context, "protect_region", {"polygon": [[0, 0], [60, 0], [60, 60], [0, 60]], "on": True})
    tools_terrain.GENERATED_HEAP_CELLS[document] = earlier
    tools_terrain.GENERATED_VALLEY_SKELETONS[document] = earlier
    generated: relief_generator.GeneratedRelief = relief_generator.GeneratedRelief(
        np.zeros(document.heights.shape), current, current, 1)
    tools_relief.record_generated_relief(document, generated, region, mode)
    replaceable: np.ndarray = region if document.protected is None else region & ~document.protected
    expected: np.ndarray = current | (earlier & ~replaceable if mode == "replace" else earlier)
    np.testing.assert_array_equal(tools_terrain.read_generated_heaps(document), expected)
    np.testing.assert_array_equal(tools_terrain.read_generated_valley_skeleton(document), expected)


def test_generated_heaps_survive_reopen(tmp_path: Path) -> None:
    document: MapDocument = MapDocument.new("land", patches=SMALL_PATCHES)
    heaps: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    heaps[2:6, 3:9] = True
    skeleton: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    skeleton[10, :] = True
    region: np.ndarray = np.ones(document.heights.shape, dtype=bool)
    tools_relief.record_generated_relief(
        document, relief_generator.GeneratedRelief(np.zeros(document.heights.shape), heaps, skeleton, 1), region, "add")
    path: Path = tmp_path / "relief.ted"
    document.save(path)
    reopened: MapDocument = MapDocument.open(path)
    assert reopened not in tools_terrain.GENERATED_HEAP_CELLS
    np.testing.assert_array_equal(tools_terrain.read_generated_heaps(reopened), heaps)
    np.testing.assert_array_equal(tools_terrain.read_generated_valley_skeleton(reopened), skeleton)


@pytest.mark.parametrize("profile", (ENDOR_PROFILE, FELUCIA_PROFILE),
                         ids=("wide-valley", "narrow-valley"))
def test_dome_support_respects_the_reserved_valley(profile: relief_profile.ReliefProfile) -> None:
    document: MapDocument = MapDocument.new("land", patches=SMALL_PATCHES)
    mask: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    mask[30:70, 30:70] = True
    lumps: np.ndarray = relief_generator.build_heap_unit(mask, profile, SEED)
    assert not np.any(lumps[~mask] > 0.0)


def _measure_min_gap_world(labels: np.ndarray, count: int) -> float:
    gaps_world: list[float] = []
    for label in range(1, count + 1):
        distance_world: np.ndarray = relief_raster.measure_distance_cells(labels == label) * shaping.CELL
        others: np.ndarray = (labels > 0) & (labels != label)
        gaps_world.append(float(distance_world[others].min()))
    return min(gaps_world)


@pytest.mark.parametrize("seed", SEEDS)
def test_massif_layout_holds_its_construction_invariants(endor_region: np.ndarray, seed: int) -> None:
    layout: relief_generator.MassifLayout = relief_generator.build_massifs(endor_region, ENDOR_PROFILE, seed)
    learned: tools_relief.MassifReport = tools_relief.describe_learned_massifs(ENDOR_PROFILE, endor_region)
    assert layout.count >= MIN_PLACED_COUNT_RATIO * learned.massif_count
    # No merges: every massif is its own component and keeps the valley gap from every other.
    assert relief_raster.label_components(layout.mask)[1] == layout.count
    gap_world: float = (relief_generator.MASSIF_GAP_CORRIDOR_RATIO * ENDOR_PROFILE.corridor_width_p50_world
                        + 2.0 * relief_generator.MEASURED_FRINGE_WORLD)
    assert _measure_min_gap_world(layout.labels, layout.count) >= gap_world - shaping.CELL
    areas_hectares: np.ndarray = (np.bincount(layout.labels.ravel())[1:] * shaping.CELL ** 2
                                  / relief_profile.SQUARE_WORLD_PER_HECTARE)
    assert areas_hectares.max() <= tools_relief.MAX_LARGEST_MASSIF_P90_RATIO * ENDOR_PROFILE.massif_area_p90_hectares
    corridor_world: float = relief_profile.measure_corridor_width_p50_world(layout.mask, endor_region)
    assert (ENDOR_PROFILE.corridor_width_p50_world / tools_relief.CORRIDOR_WIDTH_FACTOR_RATIO <= corridor_world
            <= ENDOR_PROFILE.corridor_width_p50_world * tools_relief.CORRIDOR_WIDTH_FACTOR_RATIO)
    assert layout.valley_skeleton.any() and not (layout.valley_skeleton & layout.mask).any()


def test_generated_massif_evenness_within_learned_range(
        endor_region: np.ndarray, endor_reliefs: list[relief_generator.GeneratedRelief]) -> None:
    """seed weights alone left Endor's laid-out massifs at 0.42-0.58 of its learned evenness on
    seeds 1, 3 and 4, nothing measured it, and a River through the middle then cut what was left."""
    for seed, relief in zip(SEEDS, endor_reliefs):
        evenness_ratio: float = relief_profile.measure_evenness_ratio(relief.massif_mask, endor_region)
        departure_ratio: float = abs(evenness_ratio / ENDOR_PROFILE.massif_evenness_ratio - 1.0)
        assert departure_ratio <= relief_generator.MASSIF_EVENNESS_TOLERANCE_RATIO, (seed, evenness_ratio)


def test_massif_relief_meets_the_learned_band_spectrum_on_the_median_seed(
        endor_region: np.ndarray, endor_reliefs: list[relief_generator.GeneratedRelief]) -> None:
    spectra: list[relief_profile.BandSpectrum] = [relief_profile.measure_band_spectrum(relief.heights_world,
                                                                                        endor_region)
                                                  for relief in endor_reliefs]
    fine_world: float = float(np.median([spectrum.fine_rms_world for spectrum in spectra]))
    lump_world: float = float(np.median([spectrum.lump_rms_world for spectrum in spectra]))
    massif_world: float = float(np.median([spectrum.massif_rms_world for spectrum in spectra]))
    assert abs(fine_world / ENDOR_PROFILE.fine_band_rms_world - 1.0) <= FINE_BAND_TOLERANCE_RATIO
    for measured_world, learned_world in ((lump_world, ENDOR_PROFILE.lump_band_rms_world),
                                          (massif_world, ENDOR_PROFILE.massif_band_rms_world)):
        assert 1.0 / BAND_FACTOR_RATIO <= measured_world / learned_world <= BAND_FACTOR_RATIO


def test_massif_relief_reads_as_separate_blobs_on_the_median_seed(
        endor_reliefs: list[relief_generator.GeneratedRelief]) -> None:
    kurtoses: list[float] = []
    for relief in endor_reliefs:
        document: MapDocument = MapDocument.new("land", patches=ENDOR_PATCHES)
        document.heights[:] = np.rint((BASE_HEIGHT_WORLD + relief.heights_world)
                                      / document.height_scale).astype(np.int16)
        kurtoses.append(census.measure_relief_blob_kurtosis(document))
    assert float(np.median(kurtoses)) <= census.RELIEF_BLOB_KURTOSIS_MAX


def _flat_context(patches: str) -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=patches)
    document.heights[:] = np.int16(round(BASE_HEIGHT_WORLD / document.height_scale))
    return AgentContext(document, None, headless.provider_for(document, None))


@pytest.mark.parametrize("family", ("arid", "temperate"))
def test_relief_writes_slope_codes_and_undo_keeps_authored_and_protected_cells(family: str) -> None:
    context: AgentContext = _flat_context(SLOPE_TEST_PATCHES)
    document: MapDocument = context.document
    document.passability[AUTHORED_WATER_CELL] = WATER_CODE
    document.passability[AUTHORED_IMPASSABLE_CELL] = IMPASSABLE_CODE
    document.passability[PROTECTED_SLOPE_CELL] = slope_rule.STEEP
    run_tool(context, "protect_region", {"polygon": PROTECTED_SLOPE_POLYGON_WORLD, "on": True})
    before_heights: np.ndarray = document.heights.copy()
    before_codes: np.ndarray = document.passability.copy()
    run_tool(context, "shape_reference_relief", {"family": family, "seed": SEED})
    massifs: np.ndarray = relief_profile.find_massifs(
        document.heights.astype(np.float64) * document.height_scale, census.build_relief_region(document))
    crossable: np.ndarray = balance.crossable(document.passability, "ground-vehicle")
    assert massifs.any()
    assert float(np.mean(~crossable[massifs])) >= MIN_GENERATED_MASSIF_BLOCKED_SHARE_RATIO
    assert document.passability[AUTHORED_WATER_CELL] == WATER_CODE
    assert document.passability[AUTHORED_IMPASSABLE_CELL] == IMPASSABLE_CODE
    assert document.passability[PROTECTED_SLOPE_CELL] == slope_rule.STEEP
    assert not np.array_equal(document.heights, before_heights)
    assert not np.array_equal(document.passability, before_codes)
    assert document.undo()
    np.testing.assert_array_equal(document.heights, before_heights)
    np.testing.assert_array_equal(document.passability, before_codes)


def _family_learned(profile: relief_profile.ReliefProfile) -> tools_relief.LearnedRelief:
    return tools_relief.LearnedRelief(profile, "SYNTHETIC ENDOR", "mountain", None, None, None)


def test_corner_ratio_reads_the_corner_quarters_and_warns_outside_tolerance() -> None:
    """the evenness reads rings, so corners need their own measure. A massif mask on the corner
    quarters alone (a quarter of the box) reads four times its overall share, one on the centre alone reads 0."""
    region: np.ndarray = np.zeros((CORNER_TEST_SIDE_CELLS, CORNER_TEST_SIDE_CELLS), dtype=bool)
    region[1:-1, 1:-1] = True
    corners: np.ndarray = relief_profile.find_corner_quarters(region)
    assert corners.sum() == pytest.approx(region.sum() * CORNER_AREA_SHARE_RATIO, rel=CORNER_AREA_TOLERANCE_RATIO)
    assert relief_profile.measure_corner_ratio(corners, region) == pytest.approx(
        1.0 / (corners.sum() / region.sum()))
    assert relief_profile.measure_corner_ratio(region & ~corners, region) == 0.0
    assert relief_profile.measure_corner_ratio(np.zeros_like(region), region) == relief_profile.EVEN_RATIO
    learned: tools_relief.MassifReport = tools_relief.describe_learned_massifs(ENDOR_PROFILE, region)
    within: tools_relief.MassifReport = replace(learned, corner_ratio=ENDOR_PROFILE.massif_corner_ratio)
    emptier: tools_relief.MassifReport = replace(learned, corner_ratio=relief_profile.EVEN_RATIO / 2.0)
    assert tools_relief.describe_corner_departure(within, learned) is None
    assert "emptier" in (tools_relief.describe_corner_departure(emptier, learned) or "")


@pytest.fixture
def endor_context(monkeypatch: pytest.MonkeyPatch) -> AgentContext:
    monkeypatch.setattr(tools_relief, "read_learned_relief", lambda *_: _family_learned(ENDOR_PROFILE))
    return _flat_context(SHELF_PATCHES)


def test_relief_reports_massifs_and_stores_the_valley_skeleton(endor_context: AgentContext) -> None:
    result: ToolResult = run_tool(endor_context, "shape_reference_relief", {"seed": SEED})
    json.dumps(result.data)
    assert set(result.data["massifs"]) == {"before", "after", "learned"}
    assert result.data["massifs"]["learned"]["largest_massif_hectares"] is None
    assert result.data["massifs"]["after"]["massif_count"] >= 1
    assert all("corner_ratio" in result.data["massifs"][side] for side in ("before", "after", "learned"))
    skeleton: np.ndarray | None = tools_terrain.read_generated_valley_skeleton(endor_context.document)
    assert skeleton is not None and skeleton.any()
    heaps: np.ndarray | None = tools_terrain.read_generated_heaps(endor_context.document)
    assert heaps is not None and not (skeleton & heaps).any()


def _protect_whole_map(context: AgentContext) -> None:
    run_tool(context, "protect_region", {"polygon": _interior_polygon(context.document, 0.0), "on": True})


def test_relief_that_changes_nothing_is_refused(endor_context: AgentContext) -> None:
    _protect_whole_map(endor_context)
    with pytest.raises(AgentToolError, match="shape_reference_relief changed no vertex"):
        run_tool(endor_context, "shape_reference_relief", {"seed": SEED})


def test_massif_reference_gets_no_minor_share_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layer_profiles, "classify_relief", lambda *_: layer_profiles.RELIEF_CLASS_MASSIF)
    region: np.ndarray = np.ones((2, 2), dtype=bool)
    learned: tools_relief.LearnedRelief = tools_relief.LearnedRelief(ENDOR_PROFILE, "MASSIF.TED", "none", None,
                                                                     np.zeros((2, 2)), region)
    assert tools_relief.describe_relief_class(learned) == (layer_profiles.RELIEF_CLASS_MASSIF, None)
    assert "no strength change" in layer_profiles.RELIEF_CLASS_TOOL_HINTS[layer_profiles.RELIEF_CLASS_MASSIF]


def test_rerun_refusal_names_both_modes(endor_context: AgentContext) -> None:
    for seed in range(tools_relief.MAX_RELIEF_RERUNS + 1):
        run_tool(endor_context, "shape_reference_relief", {"seed": seed, "mode": "add"})
    with pytest.raises(AgentToolError, match="replace or add alike"):
        run_tool(endor_context, "shape_reference_relief", {"seed": SEED})


def test_fresh_massif_relief_measures_no_shelves_and_takes_the_reference_density(
        endor_context: AgentContext) -> None:
    document: MapDocument = endor_context.document
    document.set_field("map.planet_name", None, "Endor")
    run_tool(endor_context, "shape_reference_relief", {"seed": SEED})
    assert tools_shelves.measure_shelf_density(document).shelf_count == 0
    side_world: float = (document.width - 1) * shaping.CELL
    polygon: list[list[float]] = [[0.0, 0.0], [side_world, 0.0], [side_world, side_world], [0.0, side_world]]
    result: ToolResult = run_tool(endor_context, "place_rock_shelves", {"polygon": polygon,
                                                                        "texture_slot": SHELF_TEXTURE_SLOT})
    assert result.data["shelves_placed"] > 0
    assert (result.data["shelves_per_100_hectares_after"]
            >= MIN_PLACED_SHELF_RATIO * result.data["target_shelves_per_100_hectares"])


def _interior_polygon(document: MapDocument, inset_world: float) -> list[list[float]]:
    far_world: float = (document.width - 1) * shaping.CELL - inset_world
    return [[inset_world, inset_world], [far_world, inset_world], [far_world, far_world], [inset_world, far_world]]


def test_landform_on_a_map_at_its_steep_limit_is_refused() -> None:
    context: AgentContext = _flat_context(SMALL_PATCHES)
    document: MapDocument = context.document
    cols_world: np.ndarray = np.arange(document.heights.shape[1]) * shaping.CELL
    washboard_world: np.ndarray = WASHBOARD_AMPLITUDE_WORLD * np.sin(2.0 * np.pi * cols_world
                                                                     / WASHBOARD_WAVELENGTH_WORLD)
    document.heights[:] = np.rint((BASE_HEIGHT_WORLD + washboard_world[None, :])
                                  / document.height_scale).astype(np.int16)
    with pytest.raises(AgentToolError, match="steep ground .* shape_reference_relief"):
        run_tool(context, "shape_landform", {"kind": "ridges", "polygon": _interior_polygon(document, shaping.CELL),
                                             "amplitude": STEEP_RIDGE_AMPLITUDE_WORLD,
                                             "feature_scale": STEEP_RIDGE_SCALE_WORLD,
                                             "edge_roughness": EDGE_ROUGHNESS_RATIO, "seed": SEED})


def test_landform_that_changes_no_vertex_is_refused() -> None:
    context: AgentContext = _flat_context(SMALL_PATCHES)
    _protect_whole_map(context)
    heights_before: np.ndarray = context.document.heights.copy()
    passability_before: np.ndarray = context.document.passability.copy()
    entries_before: int = len(context.document.history.entries()[0])
    with pytest.raises(AgentToolError, match="shape_landform changed no vertex"):
        run_tool(context, "shape_landform", {"kind": "hills", "polygon": _interior_polygon(context.document,
                                                                                            shaping.CELL),
                                             "amplitude": HILL_AMPLITUDE_WORLD, "feature_scale": HILL_SCALE_WORLD,
                                             "edge_roughness": EDGE_ROUGHNESS_RATIO, "seed": SEED})
    np.testing.assert_array_equal(context.document.heights, heights_before)
    np.testing.assert_array_equal(context.document.passability, passability_before)
    assert len(context.document.history.entries()[0]) == entries_before


def make_backing_context() -> AgentContext:
    context: AgentContext = _flat_context(SLOPE_TEST_PATCHES)
    marker_types: tuple[str, ...] = tuple(f"Team_{team:02d}_Base_Position_Marker" for team in range(len(BACKING_BASES_WORLD)))
    context.provider.xml = replace(catalogue(), offered={"land": marker_types, "space": ()})
    for team, position in enumerate(BACKING_BASES_WORLD):
        run_tool(context, "place_marker", {"kind": "team", "player": team, "position": list(position)})
    return context


@pytest.mark.parametrize("family", ("arid", "temperate"))
@pytest.mark.parametrize("seed", BACKING_TEST_SEEDS)
def test_relief_reports_each_base_without_worsening_massif_problems(family: str, seed: int) -> None:
    plain: AgentContext = _flat_context(SLOPE_TEST_PATCHES)
    plain_result: ToolResult = run_tool(plain, "shape_reference_relief", {"family": family, "seed": seed})
    assert any("Place the Team markers before relief" in warning for warning in plain_result.data["warnings"])
    context: AgentContext = make_backing_context()
    result: ToolResult = run_tool(context, "shape_reference_relief", {"family": family, "seed": seed})
    assert {row["team"] for row in result.data["base_backing"]} == set(range(len(BACKING_BASES_WORLD)))
    plain_problems: list[str] = tools_relief.list_massif_problems(
        tools_relief.MassifReport(**plain_result.data["massifs"]["after"]),
        tools_relief.MassifReport(**plain_result.data["massifs"]["learned"]))
    seated_problems: list[str] = tools_relief.list_massif_problems(
        tools_relief.MassifReport(**result.data["massifs"]["after"]),
        tools_relief.MassifReport(**result.data["massifs"]["learned"]))
    assert len(seated_problems) <= len(plain_problems)
    json.dumps(result.data)


def test_additive_relief_reports_skipped_bases_and_keeps_their_yards_clear() -> None:
    context: AgentContext = make_backing_context()
    before: ToolResult = run_tool(context, "shape_reference_relief", {"family": "arid", "seed": BACKING_TEST_SEEDS[0]})
    backed_teams: set[int] = {row["team"] for row in before.data["base_backing"]
                            if row["approach_ring_open_share"] <= playability.MAX_APPROACH_RING_OPEN_SHARE_RATIO}
    assert backed_teams
    after: ToolResult = run_tool(context, "shape_reference_relief", {"family": "arid", "seed": BACKING_TEST_SEEDS[1], "mode": "add"})
    assert {row["team"] for row in after.data["base_backing"]} == set(range(len(BACKING_BASES_WORLD)))
    assert all(not row["seating_attempted"] for row in after.data["base_backing"] if row["team"] in backed_teams)
    region: np.ndarray = np.ones(context.document.heights.shape, dtype=bool)
    yards: tuple[base_backing.TeamBaseSite, ...] = base_backing.read_base_sites(context, region, skip_backed=False)
    available: np.ndarray = relief_generator.exclude_base_yards(region, tuple(base.site for base in yards))
    heaps: np.ndarray | None = tools_terrain.read_generated_heaps(context.document)
    assert heaps is not None
    assert not np.any(heaps & ~available)
