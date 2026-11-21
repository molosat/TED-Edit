"""Exact reference statistics and read-only GameData integration; no user settings writes."""

from __future__ import annotations

import os
from dataclasses import replace
from math import sqrt
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast, get_args
from unittest.mock import Mock

import numpy as np
import pytest
from gameplay_helpers import space_provider_for

from tededit import headless, kernel
from tededit.agent import (
    TOOLS,
    AgentContext,
    AgentToolError,
    ToolResult,
    census,
    reference,
    run_tool,
)
from tededit.document import MapDocument
from tededit.features import TrackInfo
from tededit.gamedata import GameData
from tededit.model import ObjectInfo
from tededit.templates import TemplateChoice, TemplateProvider, XmlCatalogue
from test_agent_gameplay import marker_context as marker_context

GRID_SIDE_VERTICES = 4
HEIGHT_STEP_RAW_UNITS = 4096
HEIGHT_SCALE_WORLD_UNITS = 0.048828125
HEIGHT_STEP_WORLD_UNITS = 200.0
MAP_SIDE_WORLD_UNITS = 60.0
GRID_SPACING_WORLD_UNITS = 50.0
CLUSTER_SPACING_WORLD_UNITS = 1.0
LAND_PATH = "DATA/ART/MAPS/_MP_LAND_URBAN.TED"
SECOND_PATH = "DATA/ART/MAPS/_MP_LAND_CITY.TED"
SPACE_PATH = "DATA/ART/MAPS/_MP_SPACE_ORBIT.TED"
MOD_PATH = "DATA/ART/MAPS/_MP_LAND_CUSTOM.TED"
LAYOUT_PLAYERS = 4
BASE_SEPARATION_WORLD_UNITS = 500.0
CAPTURE_MEDIAN_DISTANCE_WORLD_UNITS = 350.0
LAYOUT_TEAM_COUNT = 2
LAYOUT_SPAWN_COUNT = 2
LARGER_LAYOUT_PLAYERS = 6
LARGER_LAYOUT_SPAWN_COUNT = 4
MEAN_LAYOUT_SPAWN_COUNT = 3.0
SECOND_BASE_WORLD_UNITS = [300., 400.]
CAPTURE_POSITION_WORLD_UNITS = [0., 400.]
SPAWN_OFFSET_WORLD_UNITS = 20.0
MAP_SIDE_1X1_WORLD_UNITS = 620.0
DEPARTED_SIDE_WORLD_UNITS = 60.0
PLAYABLE_RECT_WORLD_UNITS: tuple[tuple[float, float], tuple[float, float]] = ((40.0, 60.0), (600.0, 580.0))


def test_gameplay_layout_and_planet_aggregate_preserve_team_conventions(marker_context: AgentContext) -> None:
    document: MapDocument = marker_context.document
    document.set_field("map.num_players", None, LAYOUT_PLAYERS)
    for kind, player, position in (
        ("start", 0, [0., 0.]), ("start", 1, SECOND_BASE_WORLD_UNITS),
        ("reinforcement", 0, [0., 0.]), ("buildpad_position", 0, [0., 0.]),
        ("capture", 0, CAPTURE_POSITION_WORLD_UNITS),
    ):
        run_tool(marker_context, "place_marker", {"kind": kind, "player": player, "position": position})
    run_tool(marker_context, "place_objects", {"type": "Team_00_Spawn_Point_Marker",
                                               "positions": [[0., 0.], [0., SPAWN_OFFSET_WORLD_UNITS]]})
    metadata: reference.ReferenceMap = reference.ReferenceMap(
        LAND_PATH, "land", (MAP_SIDE_WORLD_UNITS, MAP_SIDE_WORLD_UNITS), "Urban", (), (), "shipped")
    profile: reference.ReferenceProfile = reference.compute_profile(document, marker_context.provider, metadata)
    summary: reference.GameplayProfile = profile.gameplay_layout
    layout: reference.GameplayLayout = summary.maps[0]
    assert layout.num_players == LAYOUT_PLAYERS
    assert layout.team_count == LAYOUT_TEAM_COUNT
    assert layout.teams[0].base_markers == ("TEAM_00_BASE_POSITION_MARKER",)
    assert layout.teams[0].spawn_marker_count == LAYOUT_SPAWN_COUNT
    assert layout.teams[0].reinforcement_point_count == 1
    assert layout.teams[0].build_pad_count == 1
    assert layout.teams[1].spawn_marker_count == 0
    assert layout.capture_point_count == 1
    assert layout.capture_type_names == ("GARRISON_BUNKER_CAPTURABLE",)
    assert summary.typical_base_distance_world_units == BASE_SEPARATION_WORLD_UNITS
    assert summary.typical_base_to_capture_distance_world_units == CAPTURE_MEDIAN_DISTANCE_WORLD_UNITS
    larger_layout: reference.GameplayLayout = replace(layout, map=SECOND_PATH, num_players=LARGER_LAYOUT_PLAYERS,
        teams=(replace(layout.teams[0], spawn_marker_count=LARGER_LAYOUT_SPAWN_COUNT), layout.teams[1]))
    larger_profile: reference.ReferenceProfile = replace(profile,
        maps=(replace(metadata, map=SECOND_PATH),), gameplay_layout=reference.summarize_gameplay((larger_layout,)))
    aggregate: reference.GameplayProfile = reference.aggregate_profiles((profile, larger_profile)).gameplay_layout
    assert len(aggregate.maps) == len((profile, larger_profile))
    assert aggregate.player_counts == (LAYOUT_PLAYERS, LARGER_LAYOUT_PLAYERS)
    assert aggregate.team_counts == (LAYOUT_TEAM_COUNT,)
    assert aggregate.teams[0].spawn_marker_count == MEAN_LAYOUT_SPAWN_COUNT
    assert aggregate.teams[1] == summary.teams[1]
    assert aggregate.capture_point_count == 1
    assert aggregate.typical_base_distance_world_units == BASE_SEPARATION_WORLD_UNITS


@pytest.fixture(autouse=True)
def require_kernel() -> None:
    try:
        kernel.locate_kernel()
    except kernel.KernelNotFound:
        pytest.skip("Format kernel unavailable at configured TEDEDIT_FORMAT_DIR")


def synthetic_land() -> tuple[MapDocument, TemplateProvider, reference.ReferenceMap]:
    heights: np.ndarray = np.zeros(
        (GRID_SIDE_VERTICES, GRID_SIDE_VERTICES), dtype=np.int16
    )
    heights[:, -1] = HEIGHT_STEP_RAW_UNITS
    layers: np.ndarray = np.zeros_like(heights, dtype=np.uint8)
    layers[:, GRID_SIDE_VERTICES // 2 :] = 1
    points: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (0.0, 30.0),
        (30.0, 0.0),
        (30.0, 30.0),
    )
    objects: tuple[ObjectInfo, ...] = tuple(
        ObjectInfo(index, 1, (*point, 0.0), (0.0, 0.0, 0.0), False)
        for index, point in enumerate(points)
    )
    document: MapDocument = cast(
        MapDocument,
        SimpleNamespace(
            kind="land",
            heights=heights,
            height_scale=HEIGHT_SCALE_WORLD_UNITS,
            layers=layers,
            layer_names=("paving.tga", "cliff.tga", "unused.tga"),
            passability=None,
            objects=objects,
            pad_ids=lambda: set(),
            tracks=(TrackInfo("road.tga", (), (), ()),),
            preview_bytes=MapDocument.new("land", patches="1x1", persist_cache=False).preview_bytes,
            playable_bounds=lambda: None,
            sidecar=SimpleNamespace(extra=()),
        ),
    )
    provider: TemplateProvider = cast(
        TemplateProvider,
        SimpleNamespace(
            type_name=lambda placed: "URBAN_ROAD_PROP",
            category=lambda choice: "Props",
            xml=None,
        ),
    )
    metadata: reference.ReferenceMap = reference.ReferenceMap(
        LAND_PATH,
        "land",
        (MAP_SIDE_WORLD_UNITS, MAP_SIDE_WORLD_UNITS),
        "Urban",
        ("Day",),
        ("Sky",),
        "shipped",
    )
    return document, provider, metadata


def test_land_texture_bands_height_roughness_density_and_grid_clustering() -> None:
    document, provider, metadata = synthetic_land()
    profile: reference.ReferenceProfile = reference.compute_profile(
        document, provider, metadata
    )
    terrain: reference.Terrain = profile.terrain
    assert [slot.share for slot in terrain.textures] == [0.5, 0.5, 0.0]
    assert terrain.textures[0].by_slope_band == {
        "flat": 1.0,
        "rolling": None,
        "steep": None,
        "cliff": 0.0,
    }
    assert terrain.textures[1].by_height_band == {
        "below_zero": None,
        "low": 1 / 3,
        "middle": None,
        "high": 1.0,
    }
    assert terrain.textures[0].by_height_band["low"] == 2 / 3
    assert [band.area_share for band in terrain.slope_bands] == [0.5, 0.0, 0.0, 0.5]
    assert [band.area_share for band in terrain.height_bands] == [0.0, 0.75, 0.0, 0.25]
    assert terrain.minimum_world_units == 0.0
    assert terrain.maximum_world_units == HEIGHT_STEP_WORLD_UNITS
    assert terrain.mean_world_units == 50.0
    assert terrain.standard_deviation_world_units == pytest.approx(sqrt(7500.0))
    assert terrain.neighbour_rms_delta_world_units == pytest.approx(
        sqrt(HEIGHT_STEP_WORLD_UNITS**2 / 6)
    )
    assert profile.area_hectares == 0.36
    assert profile.categories[0].count == GRID_SIDE_VERTICES
    assert (
        profile.categories[0].count_per_hectare
        == GRID_SIDE_VERTICES / profile.area_hectares
    )
    assert profile.categories[0].clustering_ratio == 2.0
    assert profile.road_path_types == ()
    assert profile.track_textures == ("road.tga",)


def test_known_cluster_is_less_than_uniform_grid() -> None:
    grid: np.ndarray = np.array([[0.0, 0.0], [0.0, 50.0], [50.0, 0.0], [50.0, 50.0]])
    cluster: np.ndarray = grid * (
        CLUSTER_SPACING_WORLD_UNITS / GRID_SPACING_WORLD_UNITS
    )
    assert (
        reference.compute_clustering_ratio(grid, reference.HECTARE_SQUARE_WORLD_UNITS)
        == 2.0
    )
    assert (
        reference.compute_clustering_ratio(
            cluster, reference.HECTARE_SQUARE_WORLD_UNITS
        )
        == 0.04
    )
    assert (
        reference.compute_clustering_ratio(
            grid[:1], reference.HECTARE_SQUARE_WORLD_UNITS
        )
        is None
    )
    assert (
        reference.compute_clustering_ratio(
            np.zeros_like(grid), reference.HECTARE_SQUARE_WORLD_UNITS
        )
        == 0.0
    )


def test_space_profile_fields_props_backdrop_and_planets() -> None:
    document: MapDocument = MapDocument.new("space", extent="1000x1000")
    provider: TemplateProvider = space_provider_for(document)
    names: tuple[str, ...] = (
        "Asteroid Field Small",
        "Asteroid Small",
        "Coruscant_Backdrop",
        "Nebula Small",
    )
    for index, name in enumerate(names):
        document.place_object(
            provider, TemplateChoice(name.upper(), "xml"), 0.0, float(index)
        )
    metadata: reference.ReferenceMap = reference.read_reference_map(
        document, SPACE_PATH, "shipped"
    )
    profile: reference.ReferenceProfile = reference.compute_profile(
        document, provider, metadata
    )
    assert profile.kind == "space"
    assert profile.terrain is None
    assert profile.area_hectares == 100.0
    assert profile.field_types == ("ASTEROID FIELD SMALL", "NEBULA SMALL")
    assert profile.backdrop_types == profile.planet_types == ("CORUSCANT_BACKDROP",)
    assert len(profile.prop_types) == len(names)
    assert all(item.count_per_hectare == 0.01 for item in profile.prop_types)


def test_aggregate_weights_area_and_conditional_bands() -> None:
    document, provider, metadata = synthetic_land()
    first: reference.ReferenceProfile = reference.compute_profile(
        document, provider, metadata
    )
    second: reference.ReferenceProfile = replace(
        first,
        maps=(replace(metadata, map=SECOND_PATH),),
        area_hectares=first.area_hectares * 3,
        terrain=replace(
            first.terrain,
            textures=tuple(
                replace(texture, name="other.tga") for texture in first.terrain.textures
            ),
        ),
    )
    aggregate: reference.ReferenceProfile = reference.aggregate_profiles(
        (first, second)
    )
    textures: tuple[reference.TextureShare, ...] = aggregate.terrain.textures
    paving: reference.TextureShare = next(item for item in textures if item.name == "paving.tga")
    other_materials: tuple[reference.TextureShare, ...] = tuple(
        item for item in textures if item.name == "other.tga"
    )
    assert paving.share == 0.125
    assert sum(item.share for item in other_materials) == pytest.approx(0.75)
    assert paving.by_slope_band["flat"] == 0.25
    assert sum(item.by_height_band["high"] for item in other_materials) == pytest.approx(0.75)
    assert sum(item.share for item in textures) == pytest.approx(1.0)
    assert aggregate.categories[0].count_per_hectare == 2 / first.area_hectares
    assert aggregate.categories[0].clustering_ratio == 2.0


def write_virtual(root: Path, path: str, contents: bytes) -> None:
    target: Path = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(contents)


@pytest.fixture
def reference_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches="1x1")
    document.set_field("map.planet_name", None, "Urban")
    document.set_field("map.num_players", None, 2)
    root: Path = tmp_path / "game"
    mod: Path = tmp_path / "mod"
    write_virtual(root, LAND_PATH, document.preview_bytes)
    write_virtual(root, SECOND_PATH, document.preview_bytes)
    document.set_field("map.num_players", None, 1)
    write_virtual(root, "DATA/ART/MAPS/NOT_SKIRMISH.TED", document.preview_bytes)
    document.set_field("map.num_players", None, 2)
    space: MapDocument = MapDocument.new("space", extent="1000x1000")
    space.set_field("map.planet_name", None, "Urban")
    space.set_field("map.num_players", None, 2)
    write_virtual(root, SPACE_PATH, space.preview_bytes)
    document.set_field("map.planet_name", None, "ModWorld")
    write_virtual(mod, LAND_PATH, document.preview_bytes)
    write_virtual(mod, MOD_PATH, document.preview_bytes)
    game: headless.Game = headless.Game(
        GameData(root, mods=(mod,), cache_root=tmp_path / "cache"),
        {},
        cast(XmlCatalogue, None),
        mod,
    )
    monkeypatch.setattr(reference, "build_xml_catalogue", lambda root: None)
    monkeypatch.setattr(reference, "_stock_type_names", lambda data: {})
    return AgentContext(document, game, headless.provider_for(document, game))


def test_tools_listing_layering_and_shipped_planet_aggregation(
    reference_context: AgentContext,
) -> None:
    result: ToolResult = run_tool(
        reference_context, "list_reference_maps", {"kind": "land"}
    )
    maps: dict[str, dict[str, Any]] = {
        item["map"]: item for item in result.data["maps"]
    }
    assert set(maps) == {LAND_PATH, SECOND_PATH, MOD_PATH}
    assert maps[LAND_PATH]["source"] == "mod"
    assert maps[LAND_PATH]["planet"] == "ModWorld"
    assert maps[LAND_PATH]["size_world_units"] == (620.0, 620.0)
    assert (
        len(
            run_tool(
                reference_context, "list_reference_maps", {"planet": "urban"}
            ).data["maps"]
        )
        == 2
    )
    aggregate: ToolResult = run_tool(
        reference_context, "reference_profile", {"planet": "uRbAn"}
    )
    assert len(aggregate.data["profiles"]) == 2
    assert aggregate.data["profiles"][1]["terrain"] is None
    profile: dict[str, Any] = aggregate.data["profiles"][0]
    assert profile["gameplay_layout"]["player_counts"] == (reference.MIN_SKIRMISH_PLAYERS,)
    assert {layout["map"] for layout in profile["gameplay_layout"]["maps"]} == {LAND_PATH, SECOND_PATH}
    assert {item["map"] for item in profile["maps"]} == {LAND_PATH, SECOND_PATH}
    assert all(
        item["planet"] == "Urban" and item["source"] == "shipped"
        for item in profile["maps"]
    )
    assert sum(slot["share"] for slot in profile["terrain"]["textures"]) == 1.0
    map_frame_types: list[str] = [item["frame_type"] for item in profile["maps"]]
    assert set(map_frame_types) <= set(get_args(census.FrameType))
    assert profile["terrain"]["frame_type"] in map_frame_types
    direct: ToolResult = run_tool(
        reference_context, "reference_profile", {"map": LAND_PATH}
    )
    assert direct.data["profiles"][0]["maps"][0]["planet"] == "ModWorld"
    for name in ("list_reference_maps", "reference_profile"):
        assert not TOOLS[name].mutates
    assert all(
        isinstance(description, str) and description
        for description in direct.data["field_descriptions"].values()
    )


def test_profile_map_rows_carry_the_playable_inset(reference_context: AgentContext) -> None:
    document: MapDocument = reference_context.document
    document.set_playable_bounds(PLAYABLE_RECT_WORLD_UNITS)
    write_virtual(reference_context.game.data.root, SECOND_PATH, document.preview_bytes)
    row: dict[str, Any] = run_tool(reference_context, "reference_profile",
                                   {"map": SECOND_PATH}).data["profiles"][0]["maps"][0]
    assert row["playable_inset_world"] == {"min_x": PLAYABLE_RECT_WORLD_UNITS[0][0],
                                           "min_y": PLAYABLE_RECT_WORLD_UNITS[0][1],
                                           "max_x": MAP_SIDE_1X1_WORLD_UNITS - PLAYABLE_RECT_WORLD_UNITS[1][0],
                                           "max_y": MAP_SIDE_1X1_WORLD_UNITS - PLAYABLE_RECT_WORLD_UNITS[1][1]}


def test_set_playable_bounds_reads_the_named_reference_inset_outside_its_undo_step(
        reference_context: AgentContext) -> None:
    document: MapDocument = reference_context.document
    document.set_playable_bounds(PLAYABLE_RECT_WORLD_UNITS)
    write_virtual(reference_context.game.data.root, SECOND_PATH, document.preview_bytes)
    (min_x, min_y), (max_x, max_y) = PLAYABLE_RECT_WORLD_UNITS
    moved_rect: list[list[float]] = [[min_x, min_y + DEPARTED_SIDE_WORLD_UNITS], [max_x, max_y]]
    result: ToolResult = run_tool(reference_context, "set_playable_bounds",
                                  {"rect": moved_rect, "reference_map": SECOND_PATH})
    assert result.data["changed"]
    assert "min_y 120 vs 60" in result.data["warnings"][0]
    assert document.history.entries()[0][-1] == "Agent: Set playable bounds"


def test_profile_read_only_and_second_call_uses_memory_cache(
    reference_context: AgentContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game: headless.Game = reference_context.game
    before: bytes = reference_context.document.preview_bytes
    history: tuple[tuple[str, ...], tuple[str, ...]] = (
        reference_context.document.history.entries()
    )
    read: Mock = Mock(wraps=game.data.read)
    opened: Mock = Mock(wraps=MapDocument.from_bytes)
    with monkeypatch.context() as guarded:
        guarded.setattr(game.data, "read", read)
        guarded.setattr(MapDocument, "from_bytes", opened)
        guarded.setattr(
            Path, "write_bytes", Mock(side_effect=AssertionError("profile wrote bytes"))
        )
        guarded.setattr(
            Path, "write_text", Mock(side_effect=AssertionError("profile wrote text"))
        )
        guarded.setattr(
            MapDocument, "save", Mock(side_effect=AssertionError("profile saved a map"))
        )
        first: ToolResult = run_tool(
            reference_context, "reference_profile", {"map": LAND_PATH}
        )
        read_count: int = read.call_count
        open_count: int = opened.call_count
        second: ToolResult = run_tool(
            reference_context, "reference_profile", {"map": LAND_PATH}
        )
        assert read.call_count == read_count
        assert opened.call_count == open_count
        assert first.data == second.data
        assert all(
            call.kwargs["persist_cache"] is False for call in opened.call_args_list
        )
    assert reference_context.document.preview_bytes == before
    assert reference_context.document.history.entries() == history


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"map": LAND_PATH, "planet": "Urban"},
        {"map": "missing.ted"},
        {"planet": "Missing"},
    ],
)
def test_reference_query_refusals(
    reference_context: AgentContext, arguments: dict[str, object]
) -> None:
    with pytest.raises(AgentToolError):
        run_tool(reference_context, "reference_profile", arguments)


def test_shipped_land_texture_shares_sum_to_one(tmp_path: Path) -> None:
    configured: str | None = os.environ.get("TEDEDIT_GAME_ROOT")
    root: Path | None = Path(configured) if configured else None
    if root is None or not (root / "Data").is_dir():
        pytest.skip(
            "No game folder configured; set TEDEDIT_GAME_ROOT to check a shipped land reference"
        )
    game: GameData = GameData(root, cache_root=tmp_path / "cache")
    paths: list[str] = game.list("DATA/ART/MAPS/_MP_LAND_*.TED")
    if not paths:
        pytest.skip("Configured game folder contains no shipped land skirmish maps")
    urban: list[str] = [path for path in paths if any(tag in path for tag in ("URBAN", "BESPIN"))]
    if not urban:
        pytest.skip("Configured game contains no urban/Bespin land reference")
    path: str = urban[0]
    document: MapDocument = MapDocument.from_bytes(game.read(path), persist_cache=False)
    terrain: reference.Terrain = reference.compute_terrain(document)
    assert sum(texture.share for texture in terrain.textures) == pytest.approx(1.0)


def test_planet_profile_cache_and_environment_tag(
    reference_context: AgentContext,
) -> None:
    game: headless.Game = reference_context.game
    first: tuple[reference.ReferenceProfile, ...] = reference.profile_planet(
        game, "Urban"
    )
    assert reference.profile_planet(game, "URBAN") is first
    environment: str = first[0].maps[0].environments[0]
    assert reference.list_reference_maps(game.data, planet=environment)
    assert reference.profile_planet(game, environment)


def test_reference_tools_need_configured_game(reference_context: AgentContext) -> None:
    context: AgentContext = replace(reference_context, game=None)
    with pytest.raises(AgentToolError, match="configured game folder"):
        run_tool(context, "list_reference_maps", {})


@pytest.mark.parametrize("path", (LAND_PATH, SECOND_PATH, SPACE_PATH, "DATA/ART/MAPS/NOT_SKIRMISH.TED"))
def test_lightweight_metadata_matches_document(
    reference_context: AgentContext, path: str,
) -> None:
    raw: bytes = reference_context.game.data.read(path)
    document: MapDocument = MapDocument.from_bytes(raw, persist_cache=False)
    expected: reference.ReferenceMap = reference.read_reference_map(document, path, "shipped")
    information: kernel.MapInformation = kernel.read_map_information(raw)
    assert information.num_players == document.num_players()
    assert reference.ReferenceMap(path, information.kind, information.size_world_units,
                                  information.planet, information.environments,
                                  information.skydomes, "shipped") == expected
    if (document.num_players() or 0) < reference.MIN_SKIRMISH_PLAYERS:
        assert kernel.read_map_information(raw, min_players=reference.MIN_SKIRMISH_PLAYERS) is None


def test_stock_and_full_discover_each_source_once_and_planet_reuses_discovery(
    reference_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    game: headless.Game = reference_context.game
    stock: headless.Game = reference.stock_context(game)
    reader: Mock = Mock(wraps=kernel.read_map_information)
    full_reader: Mock = Mock(wraps=game.data.read)
    stock_reader: Mock = Mock(wraps=stock.data.read)
    monkeypatch.setattr(kernel, "read_map_information", reader)
    monkeypatch.setattr(game.data, "read", full_reader)
    monkeypatch.setattr(stock.data, "read", stock_reader)
    # Discovery must never construct documents, including for non-skirmish maps.
    with monkeypatch.context() as discovery:
        discovery.setattr(MapDocument, "from_bytes", Mock(side_effect=AssertionError("discovery built a document")))
        reference.list_reference_maps(game.data)
        reference.list_reference_maps(stock.data)
    fingerprints: set[str] = {context.data.source_fingerprint(path)
        for context in (game, stock) for path in context.data.list("DATA/ART/MAPS/*.TED")}
    assert reader.call_count == len(fingerprints)
    assert full_reader.call_count + stock_reader.call_count == len(fingerprints)
    discovery_reads: int = reader.call_count
    assert reference.profile_planet(game, "Urban")
    assert reader.call_count == discovery_reads


def test_shared_discovery_invalidates_rewritten_map(
    reference_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    game: headless.Game = reference_context.game
    first: tuple[reference.ReferenceMap, ...] = reference.list_reference_maps(game.data)
    document: MapDocument = MapDocument.from_bytes(game.data.read(MOD_PATH), persist_cache=False)
    document.set_field("map.planet_name", None, "ChangedWorld")
    write_virtual(game.data.mods[0], MOD_PATH, document.preview_bytes)
    refreshed: GameData = GameData(game.data.root, mods=game.data.mods,
                                   cache_root=game.data.cache_root)
    reader: Mock = Mock(wraps=kernel.read_map_information)
    monkeypatch.setattr(kernel, "read_map_information", reader)
    second: tuple[reference.ReferenceMap, ...] = reference.list_reference_maps(refreshed)
    assert next(item.planet for item in first if item.map == MOD_PATH) == "ModWorld"
    assert next(item.planet for item in second if item.map == MOD_PATH) == "ChangedWorld"
    assert reader.call_count == 1


def test_non_skirmish_discovery_decodes_only_header(
    reference_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw: bytes = reference_context.game.data.read("DATA/ART/MAPS/NOT_SKIRMISH.TED")
    fmt: Any = kernel.import_kernel_module("ted_format")
    decoder: Mock = Mock(wraps=fmt.decode_chunk)
    monkeypatch.setattr(fmt, "decode_chunk", decoder)
    assert kernel.read_map_information(raw, min_players=reference.MIN_SKIRMISH_PLAYERS) is None
    assert [call.args[2] for call in decoder.call_args_list] == [(("c", 0),)]
