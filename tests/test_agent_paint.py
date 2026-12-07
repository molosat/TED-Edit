"""Agent painting changes document planes atomically; all fixtures stay inside pytest's temporary root."""
from dataclasses import replace
from pathlib import Path
from typing import Any

import json

import numpy as np
import pytest

from tededit import generators, headless, masking, paint_rules, shaping, terrain_noise
from tededit.agent.authoring import paint_profile
from tededit.progress import Progress
from tededit.agent import census, reference, tools_paint
from tededit.agent.tools_paint import DEFAULT_SEED, THIN_BAND_WIDTH_WORLD, compute_auto_paint
from tededit.agent import AgentContext, AgentToolError, TOOLS, ToolResult, run_tool
from tededit.document import MapDocument
from tededit.sidecar import ProtectRegion, Sidecar
from generator_helpers import SLOTS, generator_map

POLYGON: list[list[float]] = [[40., 40.], [180., 40.], [180., 180.], [40., 180.]]
CENTRE: list[float] = [100., 100.]
RADIUS_WORLD_UNITS = 80.
TEST_VERTEX = (5, 5)
SAND_SLOT = 2
IMPASSABLE_CODE = 0x100
JITTER_TEST_SEED = 17
JITTER_TEST_HEIGHT_MIN_WORLD = 5.0
JITTER_TEST_HEIGHT_MAX_WORLD = 35.0
JITTER_TEST_SLOPE_MIN_DEGREES = 4.0
JITTER_TEST_SLOPE_MAX_DEGREES = 23.0
BAND_TEST_SIDE_VERTICES = 101
BAND_TEST_PEAK_HEIGHT_COUNTS = 2000
BAND_TEST_RIDGE_STEP_COUNTS = 400
BAND_TEST_HEIGHT_MIN_WORLD = 50.0
BAND_TEST_HEIGHT_MAX_WORLD = 60.0
BAND_TEST_BLEND_WORLD = 6.0
BAND_TEST_ROCK_MIN_SLOPE_DEGREES = 30.0
MIDPOINT_DIVISOR = 2
SPECKLE_TEST_SIDE_VERTICES = 101
SPECKLE_TEST_OPACITY_RATIO = 0.6
SPECKLE_TEST_SEED = 23
MAX_COVERAGE_ERROR_RATIO = 0.02
SMALL_SQUARE_SIDE_WORLD = 300.
# Shipped land maps hold 0.7-9 % lone vertices; partial agent coverage must stay well below that.
MAX_LONE_VERTEX_SHARE_RATIO = 0.002
MOTTLE_SLOTS: list[int] = [0, 1, 2]
MOTTLE_STRENGTH_RATIO = 0.5
SNOW_STRIP_COLUMNS = 2
ROAD_SLOT = 3
ROAD_POINTS_WORLD: list[list[float]] = [[60., 300.], [320., 360.], [580., 300.]]
WHOLE_MAP_POLYGON: list[list[float]] = [[0., 0.], [640., 0.], [640., 640.], [0., 640.]]
# Endor's W_TempRockGrn02 band in an earlier run; every shipped rock slot is under THIN_BAND_WIDTH_WORLD.
THIN_BAND_TEST_WIDTH_WORLD = 38.0
# after paint_from_reference only small local repairs pass.
HALF_OPACITY_RATIO = 0.5
OVERPAINT_SLOPE_MAX_DEGREES = 89.0
GENERATED_SOURCE = "planet reference test"
BORDER_TEST_WIDTH_CELLS = 8
# Reference border rock per distance band: 0-40, 40-80, 80-120, 120-200, 200-400, 400+ units out.
BORDER_TEST_ROCK_RATIOS: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0, 1.0)


@pytest.fixture
def paint_context(tmp_path: Path) -> AgentContext:
    document: MapDocument = generator_map(tmp_path)
    return AgentContext(document, None, headless.provider_for(document, None))


@pytest.mark.parametrize(("name", "arguments", "plane", "expected"), [
    ("paint_texture", {"slot": SAND_SLOT, "polygon": POLYGON, "opacity": 1.}, "layers", SAND_SLOT),
    ("paint_texture", {"slot": SAND_SLOT, "centre": CENTRE, "radius": RADIUS_WORLD_UNITS}, "layers", SAND_SLOT),
    ("auto_paint", {"rules": [{"texture": "sand"}], "polygon": POLYGON}, "layers", SAND_SLOT),
    ("paint_passability", {"code": IMPASSABLE_CODE, "polygon": POLYGON}, "passability", IMPASSABLE_CODE),
])
def test_paint_changes_expected_vertices_in_one_undo_entry(
        paint_context: AgentContext, name: str, arguments: dict[str, Any], plane: str, expected: int) -> None:
    document: MapDocument = paint_context.document
    before: np.ndarray = getattr(document, plane).copy()
    result: ToolResult = run_tool(paint_context, name, arguments)
    assert result.data["changed"] > 0
    assert getattr(document, plane)[TEST_VERTEX] == expected
    np.testing.assert_array_equal(getattr(document, plane)[0], before[0])
    assert document.history.entries() == ((f"Agent: {TOOLS[name].title}",), ())
    assert document.undo()
    np.testing.assert_array_equal(getattr(document, plane), before)


@pytest.mark.parametrize(("name", "arguments", "reason"), [
    ("paint_texture", {"slot": 63, "polygon": POLYGON}, "no texture name"),
    ("paint_texture", {"slot": 1, "polygon": POLYGON, "opacity": 2.}, "opacity"),
    ("paint_texture", {"slot": 1, "centre": CENTRE}, "centre and radius"),
    ("paint_texture", {"slot": 1, "polygon": POLYGON, "centre": CENTRE, "radius": 1.}, "not both"),
    ("paint_texture", {"slot": 1, "polygon": [[0., 0.]] * 3}, "distinct"),
    ("auto_paint", {"rules": [{"texture": "missing"}]}, "missing.*no slot"),
    ("auto_paint", {"preset": "unknown"}, "must be one of"),
    ("auto_paint", {}, "Add a rule"),
    ("auto_paint", {"rules": [{"texture": "sand", "height_min": 5., "height_max": 1.}]}, "Height min"),
    ("paint_passability", {"code": -1, "polygon": POLYGON}, "KNOWN_CODES"),
    ("paint_passability", {"code": 1, "polygon": [[0., 0.]] * 3}, "distinct"),
])
def test_bad_paint_input_preserves_planes_and_history(
        paint_context: AgentContext, name: str, arguments: dict[str, Any], reason: str) -> None:
    document: MapDocument = paint_context.document
    before: tuple[np.ndarray, np.ndarray] = (document.layers.copy(), document.passability.copy())
    with pytest.raises(AgentToolError, match=reason):
        run_tool(paint_context, name, arguments)
    np.testing.assert_array_equal(document.layers, before[0])
    np.testing.assert_array_equal(document.passability, before[1])
    assert document.history.entries() == ((), ())


def test_auto_paint_compute_then_commit(paint_context: AgentContext) -> None:
    document: MapDocument = paint_context.document
    before: np.ndarray = document.layers.copy()
    computed: object = TOOLS["auto_paint"].compute(paint_context, {"rules": [{"texture": "sand"}]})
    assert isinstance(computed, generators.PaintPreview)
    assert not computed.layers.flags.writeable
    np.testing.assert_array_equal(document.layers, before)
    assert document.history.entries() == ((), ())
    TOOLS["auto_paint"].commit(paint_context, computed)
    assert np.all(document.layers == SAND_SLOT)
    assert document.history.entries() == (("Agent: Auto-paint",), ())
    assert document.undo()
    np.testing.assert_array_equal(document.layers, before)


def test_auto_paint_refuses_stale_commit(paint_context: AgentContext) -> None:
    document: MapDocument = paint_context.document
    computed: object = TOOLS["auto_paint"].compute(paint_context, {"rules": [{"texture": "sand"}]})
    run_tool(paint_context, "paint_texture", {"slot": 1, "polygon": POLYGON})
    before: np.ndarray = document.layers.copy()
    with pytest.raises(AgentToolError, match="The map changed while this ran; try again"):
        TOOLS["auto_paint"].commit(paint_context, computed)
    np.testing.assert_array_equal(document.layers, before)
    assert document.history.entries() == (("Agent: Paint texture",), ())


@pytest.mark.parametrize("name", ["paint_texture", "auto_paint", "paint_passability"])
def test_paint_preserves_protect_regions(paint_context: AgentContext, name: str) -> None:
    document: MapDocument = paint_context.document
    polygon: tuple[tuple[float, float], ...] = tuple(tuple(point) for point in POLYGON)
    document.set_sidecar(Sidecar((ProtectRegion("Keep", polygon),)), label="Protect region")
    before: tuple[np.ndarray, np.ndarray] = (document.layers.copy(), document.passability.copy())
    arguments: dict[str, object] = ({"slot": SAND_SLOT, "polygon": POLYGON} if name == "paint_texture" else
        {"rules": [{"texture": "sand"}], "polygon": POLYGON} if name == "auto_paint" else
        {"code": IMPASSABLE_CODE, "polygon": POLYGON})
    run_tool(paint_context, name, arguments)
    np.testing.assert_array_equal(document.layers, before[0])
    np.testing.assert_array_equal(document.passability, before[1])
    assert document.history.entries() == (("Protect region",), ())


def test_texture_rule_and_zero_opacity_keep_rejected_samples(paint_context: AgentContext) -> None:
    document: MapDocument = paint_context.document
    before: np.ndarray = document.layers.copy()
    run_tool(paint_context, "paint_texture", {"slot": SAND_SLOT, "polygon": POLYGON, "opacity": 0.})
    run_tool(paint_context, "paint_texture", {
        "slot": SAND_SLOT, "polygon": POLYGON, "rule": {"height_min": 1000.}})
    np.testing.assert_array_equal(document.layers, before)
    assert document.history.entries() == ((), ())


def test_auto_paint_respects_locked_slots(paint_context: AgentContext) -> None:
    document: MapDocument = paint_context.document
    document.set_field("terrain.layer_lock", {"slot": SAND_SLOT}, 1)
    with pytest.raises(AgentToolError, match="slot 2.*locked"):
        run_tool(paint_context, "auto_paint", {"rules": [{"texture": "sand"}]})
    assert np.all(document.layers == 0)


RULE_BLEND_WORLD = 400.
RULE_HEIGHT_WORLD = 20.
PAINT_OPACITY_RATIO = 0.75
PRESET_SEED = 17


def test_texture_rule_blend_changes_claims_before_scope_and_opacity(paint_context: AgentContext) -> None:
    document: MapDocument = paint_context.document
    before: np.ndarray = document.layers.copy()
    hard: np.ndarray = document.heights.astype(np.float64) * document.height_scale >= RULE_HEIGHT_WORLD
    area: np.ndarray = masking.polygon_plane(tuple(map(tuple, POLYGON)), document.heights.shape)
    results: list[np.ndarray] = []
    for blend_world in (0., RULE_BLEND_WORLD):
        coverage: np.ndarray = area * PAINT_OPACITY_RATIO * paint_rules.claim_ratio(hard, blend_world)
        draws: np.ndarray = terrain_noise.patch_draws(coverage > 0, DEFAULT_SEED)
        expected: np.ndarray = np.where(draws < coverage, SAND_SLOT, before)
        run_tool(paint_context, "paint_texture", {"slot": SAND_SLOT, "polygon": POLYGON,
            "edge_roughness": 0, "opacity": PAINT_OPACITY_RATIO, "rule": {"height_min": RULE_HEIGHT_WORLD, "blend": blend_world}})
        np.testing.assert_array_equal(document.layers, expected)
        results.append(document.layers.copy())
        assert document.undo()
    assert np.count_nonzero(results[0] != results[1]) > 0


@pytest.mark.parametrize("seed_override", [None, DEFAULT_SEED])
def test_auto_paint_preset_matches_explicit_rules_without_writing_library(
        paint_context: AgentContext, seed_override: int | None) -> None:
    rules: list[dict[str, object]] = [{"texture": "sand", "height_min": RULE_HEIGHT_WORLD,
                                       "blend": RULE_BLEND_WORLD}]
    path: Path = paint_rules.path_of()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format": paint_rules.FORMAT, "rule_sets": [
        {"name": "High sand", "rules": rules, "seed": PRESET_SEED}]}), encoding="utf-8")
    before: bytes = path.read_bytes()
    arguments: dict[str, object] = {"preset": "HIGH SAND", "polygon": POLYGON}
    if seed_override is not None:
        arguments["seed"] = seed_override
    preset: generators.PaintPreview = compute_auto_paint(paint_context, arguments)
    explicit: generators.PaintPreview = compute_auto_paint(paint_context, {
        "rules": rules, "polygon": POLYGON, "seed": PRESET_SEED if seed_override is None else seed_override})
    np.testing.assert_array_equal(preset.layers, explicit.layers)
    assert preset.counts == explicit.counts
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]
    assert paint_context.document.history.entries() == ((), ())


@pytest.mark.parametrize("scoped", [False, True])
def test_auto_paint_jitter_is_seeded_and_zero_matches_legacy(paint_context: AgentContext, scoped: bool) -> None:
    arguments: dict[str, object] = {"rules": [{"texture": "sand", "height_min": JITTER_TEST_HEIGHT_MIN_WORLD,
        "height_max": JITTER_TEST_HEIGHT_MAX_WORLD, "slope_min": JITTER_TEST_SLOPE_MIN_DEGREES,
        "slope_max": JITTER_TEST_SLOPE_MAX_DEGREES, "blend": BAND_TEST_BLEND_WORLD}], "seed": JITTER_TEST_SEED}
    if scoped:
        arguments["polygon"] = POLYGON
        paint_context.document.set_sidecar(Sidecar((ProtectRegion("Keep", tuple(map(tuple, POLYGON[:3]))),)),
            label="Protect region")
    first: generators.PaintPreview = compute_auto_paint(paint_context, arguments)
    repeated: generators.PaintPreview = compute_auto_paint(paint_context, arguments)
    other: generators.PaintPreview = compute_auto_paint(paint_context, {**arguments, "seed": JITTER_TEST_SEED + 1})
    exact: generators.PaintPreview = compute_auto_paint(paint_context, {**arguments, "band_jitter": 0})
    snapshot: generators.Snapshot = generators.take_snapshot(paint_context.document, frozenset())
    legacy: generators.PaintPreview = generators.paint_job(snapshot, exact.inputs, Progress(1))
    np.testing.assert_array_equal(first.layers, repeated.layers)
    assert not np.array_equal(first.layers, other.layers)
    assert not np.array_equal(first.layers, exact.layers)
    np.testing.assert_array_equal(exact.layers, legacy.layers)
    assert exact.counts == legacy.counts


@pytest.mark.parametrize("rule_kind", ["band", "base", "rock"])
def test_auto_paint_band_width_warning_on_ridge(tmp_path: Path, rule_kind: str) -> None:
    centre_column: int = BAND_TEST_SIDE_VERTICES // MIDPOINT_DIVISOR
    heights: np.ndarray = np.tile(np.maximum(0, BAND_TEST_PEAK_HEIGHT_COUNTS - BAND_TEST_RIDGE_STEP_COUNTS *
        np.abs(np.arange(BAND_TEST_SIDE_VERTICES) - centre_column)), (BAND_TEST_SIDE_VERTICES, 1)).astype(np.int16)
    document: MapDocument = generator_map(tmp_path, n=BAND_TEST_SIDE_VERTICES, heights=heights)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    rule: dict[str, object] = {"texture": "sand"} if rule_kind != "band" else {
        "texture": "sand", "height_min": BAND_TEST_HEIGHT_MIN_WORLD,
        "height_max": BAND_TEST_HEIGHT_MAX_WORLD, "blend": BAND_TEST_BLEND_WORLD}
    if rule_kind == "rock":
        rule["slope_min"] = BAND_TEST_ROCK_MIN_SLOPE_DEGREES
    result: ToolResult = run_tool(context, "auto_paint", {"rules": [rule], "band_jitter": 0})
    width_world: float = result.data["rule_widths_world"][0]
    if rule_kind != "band":
        assert width_world > THIN_BAND_WIDTH_WORLD
        assert "mean band width" not in result.warning
        assert "steep_non_rock_share" in result.warning
    else:
        assert 0 < width_world < THIN_BAND_WIDTH_WORLD
        assert "Rule 1 (sand)" in result.warning
        assert "paint_texture" in result.warning


def count_lone_vertex_share(layers: np.ndarray) -> float:
    centre: np.ndarray = layers[1:-1, 1:-1]
    is_lone: np.ndarray = ((centre != layers[:-2, 1:-1]) & (centre != layers[2:, 1:-1])
                           & (centre != layers[1:-1, :-2]) & (centre != layers[1:-1, 2:]))
    return float(np.mean(is_lone))


@pytest.fixture
def flat_context(tmp_path: Path) -> AgentContext:
    side: int = SPECKLE_TEST_SIDE_VERTICES
    document: MapDocument = generator_map(tmp_path, n=side, heights=np.zeros((side, side), dtype=np.int16))
    return AgentContext(document, None, headless.provider_for(document, None))


# A small square is narrower than one coarse noise feature, so it checks coverage is ranked locally.
@pytest.mark.parametrize("side_world", [(SPECKLE_TEST_SIDE_VERTICES - 1) * shaping.CELL, SMALL_SQUARE_SIDE_WORLD])
def test_partial_opacity_paints_soft_patches_not_vertex_speckle(flat_context: AgentContext,
                                                                side_world: float) -> None:
    document: MapDocument = flat_context.document
    square: list[list[float]] = [[0., 0.], [side_world, 0.], [side_world, side_world], [0., side_world]]
    area: np.ndarray = masking.polygon_plane(tuple(map(tuple, square)), document.heights.shape)
    arguments: dict[str, object] = {"slot": SAND_SLOT, "polygon": square, "edge_roughness": 0,
                                    "opacity": SPECKLE_TEST_OPACITY_RATIO, "seed": SPECKLE_TEST_SEED}
    run_tool(flat_context, "paint_texture", arguments)
    painted: np.ndarray = document.layers.copy()
    assert abs(np.mean(painted[area] == SAND_SLOT) - SPECKLE_TEST_OPACITY_RATIO) < MAX_COVERAGE_ERROR_RATIO
    assert count_lone_vertex_share(painted) < MAX_LONE_VERTEX_SHARE_RATIO
    assert document.undo()
    run_tool(flat_context, "paint_texture", arguments)
    np.testing.assert_array_equal(document.layers, painted)


def test_auto_paint_mottle_splits_the_family_in_one_undo_step(flat_context: AgentContext) -> None:
    document: MapDocument = flat_context.document
    snow_slot: int = SLOTS.index("snow")
    document.layers[:, :SNOW_STRIP_COLUMNS] = snow_slot
    before: np.ndarray = document.layers.copy()
    arguments: dict[str, object] = {"mottle": {"slots": MOTTLE_SLOTS, "strength": MOTTLE_STRENGTH_RATIO},
                                    "seed": SPECKLE_TEST_SEED}
    result: ToolResult = run_tool(flat_context, "auto_paint", arguments)
    mottled: np.ndarray = document.layers.copy()
    family: np.ndarray = before != snow_slot
    np.testing.assert_array_equal(mottled[~family], before[~family])
    assert set(np.unique(mottled[family]).tolist()) == set(MOTTLE_SLOTS)
    assert abs(np.mean(mottled[family] != MOTTLE_SLOTS[0]) - MOTTLE_STRENGTH_RATIO) < MAX_COVERAGE_ERROR_RATIO
    assert count_lone_vertex_share(mottled) < MAX_LONE_VERTEX_SHARE_RATIO
    assert result.data["mottled"] == np.count_nonzero(mottled != before)
    assert document.history.entries() == (("Agent: Auto-paint",), ())
    assert document.undo()
    np.testing.assert_array_equal(document.layers, before)
    run_tool(flat_context, "auto_paint", arguments)
    np.testing.assert_array_equal(document.layers, mottled)


@pytest.mark.parametrize(("mottle", "reason"), [
    ({"slots": [0, 0]}, "distinct"),
    ({"slots": [0, 9]}, "no texture name"),
    ({"slots": [0, 1], "fine_scale": 200, "coarse_scale": 100}, "coarse_scale"),
    ({"slots": [0, SAND_SLOT]}, "locked"),
])
def test_auto_paint_mottle_refusals_keep_the_map(paint_context: AgentContext, mottle: dict[str, object],
                                                 reason: str) -> None:
    document: MapDocument = paint_context.document
    document.set_field("terrain.layer_lock", {"slot": SAND_SLOT}, 1)
    before: np.ndarray = document.layers.copy()
    with pytest.raises(AgentToolError, match=reason):
        run_tool(paint_context, "auto_paint", {"mottle": mottle})
    np.testing.assert_array_equal(document.layers, before)


def carve_road(context: AgentContext) -> np.ndarray:
    """A stored Dirt road painted in ROAD_SLOT; returns the vertices it painted."""
    run_tool(context, "carve_path", {"recipe": "Dirt road", "points": ROAD_POINTS_WORLD, "texture_slot": ROAD_SLOT})
    road: np.ndarray = context.document.layers == ROAD_SLOT
    assert road.any()
    return road


def test_carved_road_records_its_slot_in_the_carve_undo_step(paint_context: AgentContext) -> None:
    document: MapDocument = paint_context.document
    carve_road(paint_context)
    assert reference.read_carved_trail_slots(document) == [ROAD_SLOT]
    document.undo()
    assert reference.read_carved_trail_slots(document) == []
    assert not document.sidecar.paths


@pytest.mark.parametrize("name", ["auto_paint", "paint_texture"])
def test_later_paint_skips_stored_road_paint_unless_included(paint_context: AgentContext, name: str) -> None:
    road: np.ndarray = carve_road(paint_context)
    arguments: dict[str, object] = ({"rules": [{"texture": "sand"}], "mottle": {"slots": [SAND_SLOT, 0]}}
                                    if name == "auto_paint" else {"slot": SAND_SLOT, "polygon": WHOLE_MAP_POLYGON})
    result: ToolResult = run_tool(paint_context, name, arguments)
    assert np.all(paint_context.document.layers[road] == ROAD_SLOT)
    assert result.data["protected_road_vertices_skipped"] == np.count_nonzero(road)
    run_tool(paint_context, name, {**arguments, "include_protected": True})
    assert not np.any(paint_context.document.layers[road] == ROAD_SLOT)


def test_thin_slope_rock_is_quiet_on_natural_planets_and_never_asks_for_blend(
        paint_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    rock_rule: paint_rules.PaintRule = paint_rules.PaintRule(texture="rock", slope_min=BAND_TEST_ROCK_MIN_SLOPE_DEGREES)
    band_rule: paint_rules.PaintRule = paint_rules.PaintRule(texture="sand", height_min=BAND_TEST_HEIGHT_MIN_WORLD,
                                                             height_max=BAND_TEST_HEIGHT_MAX_WORLD)
    widths_world: tuple[float, float] = (THIN_BAND_TEST_WIDTH_WORLD, THIN_BAND_TEST_WIDTH_WORLD)
    monkeypatch.setattr(tools_paint, "is_natural_planet", lambda _: True)
    natural: list[str] = tools_paint.warn_thin_bands(paint_context.document, (rock_rule, band_rule), widths_world)
    assert len(natural) == 1 and natural[0].startswith("Rule 2 (sand)")
    monkeypatch.setattr(tools_paint, "is_natural_planet", lambda _: False)
    unknown: list[str] = tools_paint.warn_thin_bands(paint_context.document, (rock_rule, band_rule), widths_world)
    assert len(unknown) == 2
    assert all("A wider blend does not help" in warning and "widen the band" not in warning for warning in unknown)


def _mark_generated(document: MapDocument) -> None:
    with document.agent_step("Agent: Paint from reference"):
        tools_paint.record_generated_paint(document, GENERATED_SOURCE, label="Paint from reference")


def test_paint_texture_reports_playable_share_changed(paint_context: AgentContext) -> None:
    result: ToolResult = run_tool(paint_context, "paint_texture", {"slot": SAND_SLOT, "polygon": POLYGON})
    assert result.data["playable_share_changed"] > 0
    assert result.data["playable_share_changed"] == pytest.approx(
        tools_paint.measure_playable_share(paint_context.document, result.data["changed"]), abs=1e-4)


@pytest.mark.parametrize("extra", [{"opacity": HALF_OPACITY_RATIO},
                                   {"rule": {"slope_max": OVERPAINT_SLOPE_MAX_DEGREES}}])
def test_wide_partial_or_rule_paint_after_generator_is_refused(paint_context: AgentContext,
                                                               extra: dict[str, object]) -> None:
    document: MapDocument = paint_context.document
    arguments: dict[str, object] = {"slot": SAND_SLOT, "polygon": WHOLE_MAP_POLYGON, **extra}
    _mark_generated(document)
    before: np.ndarray = document.layers.copy()
    with pytest.raises(AgentToolError, match=r"paint_texture would change \d+\.\d% of the playable area"):
        run_tool(paint_context, "paint_texture", arguments)
    np.testing.assert_array_equal(document.layers, before)
    # A full-opacity, rule-free repair is not a second generator pass.
    run_tool(paint_context, "paint_texture", {"slot": SAND_SLOT, "polygon": POLYGON})
    document.undo()
    # Undoing the generator's step lifts the limit.
    document.undo()
    assert not tools_paint.has_generated_paint(document)
    assert run_tool(paint_context, "paint_texture", arguments).data["changed"] > 0


def test_wide_auto_paint_after_generator_is_refused(paint_context: AgentContext) -> None:
    _mark_generated(paint_context.document)
    with pytest.raises(AgentToolError, match="auto_paint would change"):
        run_tool(paint_context, "auto_paint", {"rules": [{"texture": "sand"}]})


def _border_test_profile() -> paint_profile.PaintProfile:
    bands: list[tuple[float, float]] = paint_profile.list_border_distance_bands()
    return paint_profile.PaintProfile(
        slot_shares=(("grass", 1.0),), slot_luminance=(), slot_slope_bands=(),
        slot_carriers=(("grass", paint_profile.CARRIER_BASE), ("rock", paint_profile.CARRIER_ROCK)),
        edge_carrier_shares={}, patch_area_hectares=(0.0, 0.0), base_slot="grass", trail_slot=None, plate_slot=None,
        edge_raggedness_ratio=0.0,
        border_distance_shares=tuple(("rock", low, high, ratio)
                                     for (low, high), ratio in zip(bands, BORDER_TEST_ROCK_RATIOS)))


def test_border_rock_share_gate_weights_reference_bands_by_this_border(
        paint_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = paint_context.document
    side: int = document.layers.shape[0]
    playable: np.ndarray = np.zeros(document.layers.shape, dtype=bool)
    playable[BORDER_TEST_WIDTH_CELLS:-BORDER_TEST_WIDTH_CELLS, BORDER_TEST_WIDTH_CELLS:-BORDER_TEST_WIDTH_CELLS] = True
    monkeypatch.setattr(census, "_build_rim_playable_mask", lambda _document: playable)
    profile: paint_profile.PaintProfile = _border_test_profile()
    distance_bands: np.ndarray = paint_profile.find_border_distance_bands(
        paint_profile.measure_border_distance_world(playable))
    expected: float = float(np.mean(np.array(BORDER_TEST_ROCK_RATIOS)[distance_bands[~playable]]))
    grass_border: dict[str, object] = tools_paint.judge_border_rock_share(document, profile)[0]
    assert grass_border["reference"] == pytest.approx(expected, abs=1e-4)
    assert grass_border["value"] == 0.0 and not grass_border["passed"]
    rock_layers: np.ndarray = document.layers.copy()
    rock_layers[~playable] = SLOTS.index("rock")
    document._apply_plane("layers", slice(0, side), slice(0, side), rock_layers, label="Paint texture")
    rock_border: dict[str, object] = tools_paint.judge_border_rock_share(document, profile)[0]
    assert rock_border["value"] == 1.0
    assert rock_border["passed"] == (expected + tools_paint.BORDER_ROCK_SHARE_TOLERANCE_RATIO >= 1.0)
    assert tools_paint.judge_border_rock_share(document, replace(profile, border_distance_shares=())) == []
