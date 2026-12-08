"""Reference regressions using analytic arrays and memory-only game doubles; no kernel required."""

from __future__ import annotations

from dataclasses import fields, replace
from math import atan, degrees, sqrt
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock
from xml.etree.ElementTree import Element

import numpy as np
import pytest

from tededit import headless, slope_rule
from tededit.agent import reference
from tededit.agent.reference_spatial import nearest_distances
from tededit.document import MapDocument
from tededit.gamedata import GameData
from tededit.templates import TemplateProvider, XmlCatalogue

HEIGHT_SCALE_WORLD_UNITS = 0.048828125
RAMP_STEP_RAW_UNITS = 128
GRID_SIDE_VERTICES = 8
MAP_SIDE_WORLD_UNITS = 140.0
RANDOM_POINTS = 257


@pytest.fixture(autouse=True)
def analytic_height_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(slope_rule, "_constants", lambda: (np.float32(HEIGHT_SCALE_WORLD_UNITS), 0.0, np.empty((0, 3))))


@pytest.fixture(autouse=True)
def dry_water_table(monkeypatch: pytest.MonkeyPatch) -> None:
    # The stand-in documents carry no map fields to read a water table from.
    monkeypatch.setattr(reference, "read_water_level_world", lambda document: None)


def land_document(layers: np.ndarray | None = None) -> MapDocument:
    heights: np.ndarray = np.zeros((GRID_SIDE_VERTICES, GRID_SIDE_VERTICES), dtype=np.int16)
    return cast(MapDocument, SimpleNamespace(kind="land", heights=heights,
        height_scale=HEIGHT_SCALE_WORLD_UNITS, layers=np.zeros_like(heights, dtype=np.uint8) if layers is None else layers,
        layer_names=("stone", ""), tracks=(), objects=(), playable_bounds=lambda: None,
        sidecar=SimpleNamespace(paths=(), extra={})))


def metadata(source: str = "shipped") -> reference.ReferenceMap:
    return reference.ReferenceMap("DATA/ART/MAPS/CUSTOM.TED", "land", (MAP_SIDE_WORLD_UNITS, MAP_SIDE_WORLD_UNITS), "NewWorld", (), (), source)


def test_analytic_ramp_has_exact_interior_slope_and_half_open_boundaries() -> None:
    document: MapDocument = land_document()
    document.heights[:] = np.arange(GRID_SIDE_VERTICES) * RAMP_STEP_RAW_UNITS
    expected: float = degrees(atan(RAMP_STEP_RAW_UNITS * HEIGHT_SCALE_WORLD_UNITS / reference.GRID_SPACING_WORLD_UNITS))
    np.testing.assert_allclose(slope_rule.slope_plane(document.heights)[1:-1, 1:-1], expected, atol=0.00002)
    edges: tuple[float, ...] = reference.SLOPE_BAND_EDGES_DEGREES[1:-1]
    bands: tuple[reference.Band, ...] = reference._compute_bands(np.array([0.0, *edges]), edges, ("flat", "rolling", "steep", "cliff"))
    assert [band.area_share for band in bands] == [0.25] * 4
    height_edges: tuple[float, ...] = reference.HEIGHT_BAND_EDGES_WORLD_UNITS
    bands = reference._compute_bands(np.array([-1.0, *height_edges]), height_edges, ("below_zero", "low", "middle", "high"))
    assert [band.area_share for band in bands] == [0.25] * 4


def test_material_hole_and_unnamed_visible_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    document: MapDocument = land_document()
    document.layers[:, GRID_SIDE_VERTICES // 2:] = 1
    flags: dict[str, object] = {"hole": True, "hard_edge": True, "texture_scale": 315.0,
        "z_angle": 30.0, "tilt_angle": 15.0, "normal": "normal.tga", "diffuse": (0.2, 0.3, 0.4)}

    def read_value(document: MapDocument, name: str, target: dict[str, int]) -> object:
        return flags.get(name.removeprefix("terrain.layer_")) if target["slot"] == 1 else None

    monkeypatch.setattr(reference.fields, "read_value", read_value)
    terrain: reference.Terrain = reference.compute_terrain(document)
    hole: reference.TextureShare = terrain.textures[1]
    assert hole.name == "" and hole.share == 0.5 and hole.visible_share == 0.0
    assert hole.material.hole and hole.material.hard_edge
    assert hole.material.texture_scale_world_units == 315.0
    assert hole.material.z_angle_degrees == 30.0 and hole.material.tilt_angle_degrees == 15.0
    assert hole.material.normal_texture == "normal.tga"
    assert terrain.textures[0].visible_share == 1.0
    flags["hole"] = False
    visible: reference.Terrain = reference.compute_terrain(document)
    assert visible.textures[1].visible_share == 0.5
    merged: reference.Terrain = reference._merge_terrain((make_profile(terrain), make_profile(visible)))
    assert len(merged.textures) == 3
    assert sum(texture.visible_share for texture in merged.textures) == pytest.approx(1.0)


def make_profile(terrain: reference.Terrain) -> reference.ReferenceProfile:
    return reference.ReferenceProfile((metadata(),), "land", 1.0, terrain, (), (), (), (), (), ())


def test_unequal_band_prevalence_and_pooled_variance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reference, "_read_material", lambda document, slot: reference.Material())
    terrain: reference.Terrain = reference.compute_terrain(land_document())
    first: reference.ReferenceProfile = make_profile(terrain)
    second_terrain: reference.Terrain = replace(terrain, mean_world_units=100.0,
        slope_bands=tuple(replace(band, area_share=0.25) for band in terrain.slope_bands),
        textures=tuple(replace(texture, name="other", by_slope_band={band.name: 1.0 if texture.slot == 0 else 0.0 for band in terrain.slope_bands}) for texture in terrain.textures))
    second: reference.ReferenceProfile = replace(first, area_hectares=3.0, terrain=second_terrain)
    merged: reference.ReferenceProfile = reference.aggregate_profiles((first, second))
    stone: reference.TextureShare = next(texture for texture in merged.terrain.textures if texture.name == "stone")
    assert stone.by_slope_band["flat"] == pytest.approx(4 / 7)
    assert stone.by_slope_band["rolling"] == 0.0
    assert merged.terrain.mean_world_units == 75.0
    assert merged.terrain.standard_deviation_world_units == pytest.approx(sqrt(1875.0))
    assert reference.calculate_conditional_share([], 0.0) is None


def test_checkerboard_transition_differs_from_equal_share_patches() -> None:
    checkerboard: np.ndarray = np.indices((GRID_SIDE_VERTICES, GRID_SIDE_VERTICES)).sum(axis=0) % 2
    patches: np.ndarray = np.zeros_like(checkerboard)
    patches[:, GRID_SIDE_VERTICES // 2:] = 1
    assert checkerboard.mean() == patches.mean()
    assert reference._texture_transitions(checkerboard) == 1.0
    assert reference._texture_transitions(patches) == pytest.approx(1 / 14)


def test_kd_distances_match_all_pairs_including_duplicates() -> None:
    points: np.ndarray = np.random.default_rng(42).normal(size=(RANDOM_POINTS, 2))
    points[0] = points[1]
    squared: np.ndarray = np.sum((points[:, None] - points[None]) ** 2, axis=-1)
    np.fill_diagonal(squared, np.inf)
    np.testing.assert_allclose(nearest_distances(points, points, exclude_self=True), np.sqrt(squared.min(axis=1)))
    np.testing.assert_allclose(nearest_distances(points[:1], points), [0.0])


def test_tracks_are_not_roads_and_dressing_uses_offsets(monkeypatch: pytest.MonkeyPatch) -> None:
    from tededit.features import TrackInfo
    from tededit.model import ObjectInfo
    from tededit.paths import Recipe, StoredPath

    document: MapDocument = land_document()
    document.tracks = tuple(TrackInfo(name, ((0.0, 0.0), (100.0, 0.0)), (), ()) for name in ("river.tga", "waterfall.tga", "waves.tga", "station_lights.tga"))
    document.sidecar = SimpleNamespace(paths=(StoredPath("Boulevard", ((0.0, 0.0), (100.0, 0.0)), Recipe(texture=True)),),
                                       extra={})
    document.objects = (ObjectInfo(1, 1, (0.0, 30.0, 0.0), (0.0, 0.0, 0.0), False),)
    provider: TemplateProvider = cast(TemplateProvider, SimpleNamespace(type_name=lambda placed: "LAMP", category=lambda choice: "Props", xml=None))
    monkeypatch.setattr(reference, "_read_material", lambda document, slot: reference.Material())
    # This analytic terrain double has no TED records; gameplay has kernel-backed coverage.
    monkeypatch.setattr(reference, "compute_gameplay_layout", lambda document, provider, path:
                        reference.GameplayLayout(path, None, 0, (), 0, (), (), ()))
    profile: reference.ReferenceProfile = reference.compute_profile(document, provider, metadata())
    assert profile.road_path_types == ("Boulevard",)
    assert len(profile.track_textures) == 4
    assert profile.nearby_dressing == (reference.Dressing("road", "LAMP", 1, 1 / profile.area_hectares, 30.0),)
    assert profile.prop_types[0].placement.road_distances[1].area_share == 1.0
    assert profile.categories[0].placement.by_slope_band["flat"] == 1.0
    document.sidecar = SimpleNamespace(paths=(), extra={})
    assert reference.compute_profile(document, provider, metadata()).road_path_types == ()


def test_stock_context_loads_names_and_catalogue_without_mod(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "Data").mkdir()
    (tmp_path / "mod" / "Data").mkdir(parents=True)
    stock: XmlCatalogue = cast(XmlCatalogue, SimpleNamespace(definitions={"STOCK": SimpleNamespace(tag="Prop")}))
    game: headless.Game = headless.Game(GameData(tmp_path, mods=(tmp_path / "mod",), cache_root=tmp_path / "cache"), {1: "MOD"}, cast(XmlCatalogue, object()), tmp_path / "mod")
    loader: Mock = Mock(return_value=stock)
    monkeypatch.setattr(reference, "build_xml_catalogue", loader)
    monkeypatch.setattr(reference, "_stock_type_names", lambda data: {1: "STOCK"} if not data.mods else {})
    context: headless.Game = reference.stock_context(game)
    assert context.names == {1: "STOCK"} and context.catalogue is stock
    assert not context.data.mods and context.mod is None
    assert reference.stock_context(game) is context
    loader.assert_called_once_with(game.data.root)
    monkeypatch.setattr(game.data, "read", lambda path: b"stock map")
    monkeypatch.setattr(game.data, "source_layer", lambda path: game.data.root)
    monkeypatch.setattr(MapDocument, "from_bytes", lambda raw, persist_cache: land_document())
    monkeypatch.setattr(reference, "read_reference_map", lambda document, path, source: metadata(source))

    def profile_with_stock_provider(document: MapDocument, provider: TemplateProvider,
                                    selected: reference.ReferenceMap) -> reference.ReferenceProfile:
        assert provider.xml is stock
        assert provider.names == {1: "STOCK"}
        return make_profile(cast(reference.Terrain, None))

    monkeypatch.setattr(reference, "compute_profile", profile_with_stock_provider)
    reference.profile_map(game, metadata().map)


def test_stock_names_keep_registered_priority_without_persistent_index(monkeypatch: pytest.MonkeyPatch) -> None:
    registered: str = "DATA/XML/REGISTERED.XML"
    unlisted: str = "DATA/XML/UNLISTED.XML"
    reader: Mock = Mock(return_value=b'<Objects><Object Name="UnlistedCollision"/></Objects>')
    data: GameData = cast(GameData, SimpleNamespace(list=lambda pattern: [registered, unlisted], read=reader))
    definitions: dict[str, Element] = {"REGISTERED": Element("Object", {"Name": "Registered"})}
    monkeypatch.setattr(reference, "parsed_xml", lambda game: SimpleNamespace(definitions=definitions, roots={registered: None}))
    monkeypatch.setattr(reference.gamedata, "type_crc", lambda name: 1)
    assert reference._stock_type_names(data) == {1: "Registered"}
    reader.assert_called_once_with(unlisted)


def test_metadata_discovery_and_mod_only_planet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "Data").mkdir()
    (tmp_path / "mod" / "Data").mkdir(parents=True)
    game: headless.Game = headless.Game(GameData(tmp_path, mods=(tmp_path / "mod",), cache_root=tmp_path / "cache"), {}, cast(XmlCatalogue, None))
    path: str = "DATA/ART/MAPS/ANY_NAME.TED"
    monkeypatch.setattr(game.data, "list", lambda glob: [path])
    monkeypatch.setattr(game.data, "read", lambda path: b"map")
    monkeypatch.setattr(game.data, "source_layer", lambda path: game.data.mods[0])
    monkeypatch.setattr(game.data, "source_fingerprint", lambda path: None)
    monkeypatch.setattr(reference.kernel, "read_map_information", lambda raw, min_players: reference.kernel.MapInformation(
        2, "land", metadata().size_world_units, "NewWorld", (), ()))
    assert reference.list_map_paths(game.data) == (path,)
    monkeypatch.setattr(reference, "_read_material", lambda document, slot: reference.Material())
    profile: reference.ReferenceProfile = replace(make_profile(reference.compute_terrain(land_document())), maps=(replace(metadata("mod"), map=path),), source="mod")
    monkeypatch.setattr(reference, "profile_map", lambda context, selected: profile)
    assert reference.profile_planet(game, "NewWorld", "mod")[0].maps[0].source == "mod"


def test_planet_both_keeps_stock_and_mod_profiles_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    stock: headless.Game = cast(headless.Game, SimpleNamespace(data=GameData.__new__(GameData)))
    mod: headless.Game = cast(headless.Game, SimpleNamespace(data=GameData.__new__(GameData)))
    monkeypatch.setattr(reference, "stock_context", lambda game: stock)
    monkeypatch.setattr(reference, "list_reference_maps", lambda data, planet: (metadata("shipped" if data is stock.data else "mod"),))
    monkeypatch.setattr(reference, "_read_material", lambda document, slot: reference.Material())
    terrain: reference.Terrain = reference.compute_terrain(land_document())
    monkeypatch.setattr(reference, "profile_map", lambda game, path: replace(make_profile(terrain), maps=(metadata("shipped" if game is stock else "mod"),), source="shipped" if game is stock else "mod"))
    profiles: tuple[reference.ReferenceProfile, ...] = reference.profile_planet(mod, "NewWorld", "both")
    assert len(profiles) == 2
    assert [profile.maps[0].source for profile in profiles] == ["shipped", "mod"]
    assert [profile.source for profile in profiles] == ["shipped", "mod"]
    assert all(len(profile.maps) == 1 for profile in profiles)


def test_every_output_field_has_a_description() -> None:
    from tededit.agent.tools_reference import FIELD_DESCRIPTIONS

    for record in (reference.ReferenceMap, reference.Band, reference.TextureShare, reference.Material,
                   reference.Population, reference.PlacementDistribution, reference.Terrain,
                   reference.ReferenceProfile, reference.Dressing):
        assert {field.name for field in fields(record)} <= FIELD_DESCRIPTIONS.keys()


def test_space_z_spread_pools_between_maps() -> None:
    document: MapDocument = cast(MapDocument, SimpleNamespace(kind="space"))
    empty: np.ndarray = np.empty((0, 2))
    first: reference.PlacementDistribution = reference._placement_distribution(np.array([[0.0, 0.0, -10.0], [0.0, 0.0, 10.0]]), document, None, empty, empty, None)
    second: reference.PlacementDistribution = replace(first, z_mean_world_units=100.0, z_minimum_world_units=90.0, z_maximum_world_units=110.0)
    merged: reference.PlacementDistribution = reference._merge_placements([reference.Population("rock", 2, 1.0, None, first), reference.Population("rock", 2, 1.0, None, second)])
    assert merged.z_mean_world_units == 50.0
    assert merged.z_standard_deviation_world_units == pytest.approx(sqrt(2600.0))
    assert merged.z_minimum_world_units == -10.0 and merged.z_maximum_world_units == 110.0
