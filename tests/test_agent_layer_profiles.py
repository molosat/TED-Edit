"""Layer profiles (layered map method, verification criteria): the measured relief class, family pooling and the source-labelled
fallback of read_layer_targets. Synthetic census rows for the fallbacks; the shipped relief classes need
TEDEDIT_GAME_ROOT."""
from __future__ import annotations

import json
from dataclasses import asdict, replace

import pytest

from tededit import headless
from tededit.agent.authoring import forest_ground, tier_profile, water_profile, woodland
from tededit.agent.authoring.route_profile import NO_ROUTE_PROFILE
from tededit.agent.layer_profiles import ROLE_SKIRMISH
from tededit.agent import AgentContext, census, layer_profiles, reference, tools_reference
from tededit.agent.layer_profiles import LayerProfiles, LayerTargets
from tededit.agent.tools_terrain import open_planet_reference
from tededit.document import MapDocument
from tededit.templates import TemplateProvider
from test_agent_compare_census import make_row
from test_agent_terrain_w7 import configured_game_root

MAP_PATCHES = "4x4"
SHIPPED_SIDE_WORLD = 6200.0
ARID_TATOOINE = "DATA/ART/MAPS/_MP_LAND_TATOOINE.TED"
ARID_RYLOTH = "DATA/ART/MAPS/_MP_LAND_RYLOTH.TED"
ARID_KESSEL = "DATA/ART/MAPS/_MP_LAND_KESSEL.TED"
TEMPERATE_ENDOR = "DATA/ART/MAPS/_MP_LAND_ENDOR.TED"
FROZEN_HOTH = "DATA/ART/MAPS/_MP_LAND_HOTH.TED"
WATER_BED_SHARES: tuple[float, ...] = (0.0, 0.02, 0.04, 0.10)
WATER_BED_MEDIAN = 0.03
WATER_BED_P25 = 0.015
WATER_BED_P75 = 0.055
FOREST_SHARE_RATIO = 0.13


def make_layer_row(map_path: str, planet: str, relief_class: str) -> census.CensusRow:
    return make_row(map=map_path, planet=planet, size_world_units=[SHIPPED_SIDE_WORLD, SHIPPED_SIDE_WORLD],
                    layers=asdict(LayerProfiles(relief_class)))


SHIPPED_ROWS: list[census.CensusRow] = [
    make_layer_row(ARID_TATOOINE, "Tatooine", layer_profiles.RELIEF_CLASS_HEAP),
    make_layer_row(ARID_RYLOTH, "Ryloth", layer_profiles.RELIEF_CLASS_TIER),
    make_layer_row(ARID_KESSEL, "Kessel", layer_profiles.RELIEF_CLASS_HEAP),
    make_layer_row(TEMPERATE_ENDOR, "Endor", layer_profiles.RELIEF_CLASS_HEAP),
    make_layer_row(FROZEN_HOTH, "Hoth", layer_profiles.RELIEF_CLASS_HEAP),
]


def make_context(planet: str | None = None) -> AgentContext:
    document: MapDocument = MapDocument.new("land", patches=MAP_PATCHES)
    if planet is not None:
        document.set_field("map.planet_name", None, planet)
    return AgentContext(document, None, headless.provider_for(document, None))


@pytest.fixture
def shipped_rows(monkeypatch: pytest.MonkeyPatch) -> list[census.CensusRow]:
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: SHIPPED_ROWS)
    return SHIPPED_ROWS


def test_relief_class_is_measured() -> None:
    """Relief classes of the 24 shipped land skirmish maps (census.measure_layer_profiles, 2026-11-11). Levels are
    the flat levels count_tiers counts (height: share of the playable area); "uncounted" is the strongest window it
    rejected; rise is outcrop_rise_p90_world and trend trend_rms_world of the map's ReliefProfile.

    | Planet    | Family    | Levels                         | Uncounted | Rise  | Trend | Class  |
    |-----------|-----------|--------------------------------|-----------|-------|-------|--------|
    | Alderaan  | temperate | 47:0.166 147:0.235             | 0.030     | 61.6  | 32.0  | tier   |
    | Bespin    | urban     | 131:0.151 231:0.341            | 0.059     | 63.2  | 3.4   | tier   |
    | Bothawui  | temperate | 5:0.240 95:0.155               | 0.000     | 47.7  | 13.0  | tier   |
    | Corellia  | temperate | -5:0.163                       | 0.073     | 82.4  | 24.4  | massif |
    | Dagobah   | swamp     | 15:0.235                       | 0.018     | 22.4  | 2.6   | heap   |
    | Dantooine | temperate | -54:0.143 16:0.144             | 0.043     | 59.7  | 18.4  | tier   |
    | Dathomir  | temperate | -5:0.408                       | 0.064     | 90.9  | 8.7   | massif |
    | Endor     | temperate | 5:0.421                        | 0.087     | 56.7  | 10.8  | heap   |
    | Felucia   | swamp     | -5:0.253                       | 0.044     | 98.5  | 11.2  | massif |
    | Geonosis  | arid      | -36:0.211                      | 0.035     | 67.7  | 17.6  | heap   |
    | Honoghr   | arid      | -8:0.274                       | 0.028     | 94.5  | 32.8  | massif |
    | Hoth      | frozen    | -4:0.213                       | 0.101     | 64.9  | 4.3   | heap   |
    | Hypori    | arid      | 55:0.365 115:0.274             | 0.033     | 59.3  | 27.2  | tier   |
    | Kamino    | urban     | 5:0.547 95:0.128 185:0.179     | 0.018     | 79.0  | 16.1  | tier   |
    | Kessel    | arid      | 10:0.182                       | 0.080     | 87.8  | 19.6  | massif |
    | Mandalore | urban     | 45:0.214 145:0.212             | 0.044     | 105.3 | 35.1  | tier   |
    | Naboo     | temperate | 35:0.309 95:0.131              | 0.034     | 88.7  | 34.6  | tier   |
    | Polus     | frozen    | 25:0.144 95:0.139              | 0.040     | 55.2  | 13.7  | tier   |
    | Ryloth    | arid      | 25:0.301 145:0.125             | 0.035     | 110.8 | 36.8  | tier   |
    | Saleucami | temperate | 305:0.428                      | 0.061     | 45.9  | 4.3   | heap   |
    | Shola     | volcanic  | 15:0.130 105:0.202             | 0.014     | 55.7  | 24.3  | tier   |
    | Tatooine  | arid      | 70:0.344                       | 0.033     | 47.6  | 5.3   | heap   |
    | Utapau    | arid      | -193:0.401 7:0.169             | 0.063     | 74.0  | 33.4  | tier   |
    | Yavin     | temperate | -32:0.174 28:0.314             | 0.082     | 38.7  | 14.9  | tier   |

    Family pools (landmarks.PLANET_FAMILIES): temperate 9 maps (tier), arid 7 (tier), urban 3 (tier), frozen 2
    (heap, a tie broken by RELIEF_CLASSES order), swamp 2 (heap, a tie), volcanic 1 (tier).
    """
    game: headless.Game = headless.load_game(configured_game_root())
    expected_classes: dict[str, tuple[str, ...]] = {
        "Tatooine": (layer_profiles.RELIEF_CLASS_HEAP,), "Endor": (layer_profiles.RELIEF_CLASS_HEAP,),
        "Mandalore": (layer_profiles.RELIEF_CLASS_TIER,),
        "Yavin": (layer_profiles.RELIEF_CLASS_TIER, layer_profiles.RELIEF_CLASS_MASSIF)}
    for planet, allowed in expected_classes.items():
        found: tuple[str, MapDocument] | None = open_planet_reference(
            game, planet, ROLE_SKIRMISH, side_world=SHIPPED_SIDE_WORLD)
        assert found is not None, planet
        assert census.measure_layer_profiles(found[1]).relief_class in allowed, planet
    mandalore: reference.ReferenceProfile = next(profile for profile in reference.profile_planet(game, "Mandalore")
                                                 if profile.kind == "land")
    described: dict[str, object] = tools_reference.describe_profile(game, mandalore)
    assert described["terrain"]["relief_class"] == layer_profiles.RELIEF_CLASS_TIER
    assert described["layers"]["relief_class"] == layer_profiles.RELIEF_CLASS_TIER


def test_flat_map_has_no_relief_class_and_its_row_carries_layers() -> None:
    document: MapDocument = MapDocument.new("land", patches=MAP_PATCHES)
    provider: TemplateProvider = headless.provider_for(document, None)
    row: census.CensusRow = census.describe_document(document, provider)
    stored: dict[str, object] = json.loads(json.dumps(row))
    assert layer_profiles.read_row_layers(stored) == LayerProfiles(
        layer_profiles.RELIEF_CLASS_NONE, water=water_profile.DRY_WATER_PROFILE, routes=NO_ROUTE_PROFILE,
        route_purpose=census.measure_route_purpose_layer(document, provider),
        forest=forest_ground.NO_FOREST_PROFILE, woodland=woodland.WoodlandProfile())
    assert census.read_layer_metrics(row)["pond_count_per_km2"] == 0


def test_forest_layer_round_trips_through_a_census_row() -> None:
    forest: forest_ground.ForestProfile = forest_ground.ForestProfile(
        forest_share=0.129, infantry_share_of_forest=0.093, shoulder_p10_world=17.5, shoulder_p50_world=95.3,
        shoulder_p90_world=178.2, patch_area_p50_hectares=3.08, patches_per_km2=1.95, closed_width_p90_world=144.2,
        trees_per_forest_hectare=0.92, has_trail_bands=True)
    row: census.CensusRow = make_row(map=TEMPERATE_ENDOR, planet="Endor",
                                     layers=asdict(LayerProfiles(layer_profiles.RELIEF_CLASS_HEAP, forest=forest)))
    stored: dict[str, object] = json.loads(json.dumps(row))
    layers: LayerProfiles | None = layer_profiles.read_row_layers(stored)
    assert layers is not None and layers.forest == forest
    metrics: dict[str, float] = census.read_layer_metrics(row)
    assert metrics["forest_shoulder_p50_world"] == forest.shoulder_p50_world
    assert metrics["forest_forest_share"] == forest.forest_share
    # The band flag is a flag, not a pooled metric.
    assert "forest_has_trail_bands" not in metrics


def test_planet_reference_labels_source(shipped_rows: list[census.CensusRow]) -> None:
    targets: LayerTargets
    source: str
    targets, source = layer_profiles.read_layer_targets(make_context("Ryloth"))
    assert source == f"{layer_profiles.SOURCE_PLANET_REFERENCE} {ARID_RYLOTH}"
    assert targets.pool is None
    assert targets.relief_class == layer_profiles.RELIEF_CLASS_TIER


def test_family_fallback_labels_source(shipped_rows: list[census.CensusRow]) -> None:
    targets: LayerTargets
    source: str
    targets, source = layer_profiles.read_layer_targets(make_context(), family="arid")
    assert source.startswith("family arid")
    assert source == "family arid (3 maps)"
    assert targets.reference is None
    assert targets.relief_class == layer_profiles.RELIEF_CLASS_HEAP
    _, planet_family_source = layer_profiles.read_layer_targets(make_context("Utapau"))
    assert planet_family_source == "family arid (3 maps)"


def test_family_without_maps_falls_back_to_the_cohort(shipped_rows: list[census.CensusRow]) -> None:
    targets: LayerTargets
    source: str
    targets, source = layer_profiles.read_layer_targets(make_context(), family="volcanic")
    assert source == f"{layer_profiles.SOURCE_COHORT} ({len(shipped_rows)} maps)"
    assert targets.pool is not None and len(targets.pool.profiles) == len(shipped_rows)


def test_missing_reference_never_raises(shipped_rows: list[census.CensusRow], monkeypatch: pytest.MonkeyPatch) -> None:
    _, mod_planet_source = layer_profiles.read_layer_targets(make_context("Ord Mantell"))
    assert mod_planet_source.startswith(layer_profiles.SOURCE_COHORT)
    monkeypatch.setattr(layer_profiles, "read_shipped_land_rows", lambda _game: [])
    targets: LayerTargets
    source: str
    targets, source = layer_profiles.read_layer_targets(make_context("Tatooine"))
    assert source == layer_profiles.SOURCE_NONE
    assert targets.relief_class == layer_profiles.DEFAULT_RELIEF_CLASS
    unmeasured_row: census.CensusRow = make_row(map=ARID_TATOOINE, planet="Tatooine")
    _, unmeasured_source = layer_profiles.choose_layer_targets([unmeasured_row], "Tatooine", SHIPPED_SIDE_WORLD)
    assert unmeasured_source == layer_profiles.SOURCE_NONE


def test_pool_reports_median_and_interquartile_range() -> None:
    profiles: list[LayerProfiles] = [
        LayerProfiles(layer_profiles.RELIEF_CLASS_TIER, water=replace(water_profile.DRY_WATER_PROFILE,
                                                                      pond_bed_share=share))
        for share in WATER_BED_SHARES]
    profiles.append(LayerProfiles(layer_profiles.RELIEF_CLASS_HEAP))
    pooled: layer_profiles.FamilyLayerTargets = layer_profiles.pool_family_profiles(profiles)
    assert pooled.relief_class == layer_profiles.RELIEF_CLASS_TIER
    target: layer_profiles.FieldTarget = pooled.fields["pond_bed_share"]
    assert target.median == pytest.approx(WATER_BED_MEDIAN)
    assert (target.p25, target.p75) == (pytest.approx(WATER_BED_P25), pytest.approx(WATER_BED_P75))
    tied: layer_profiles.FamilyLayerTargets = layer_profiles.pool_family_profiles(
        [LayerProfiles(layer_profiles.RELIEF_CLASS_TIER), LayerProfiles(layer_profiles.RELIEF_CLASS_HEAP)])
    assert tied.relief_class == layer_profiles.RELIEF_CLASS_HEAP
    assert layer_profiles.pool_family_profiles([]).relief_class == layer_profiles.DEFAULT_RELIEF_CLASS

def test_census_compares_maps_that_carry_a_forest_profile() -> None:
    """every compare_to_census raised "No comparison hint for metric 'forest_forest_share'" once maps had forest."""
    forest: forest_ground.ForestProfile = replace(forest_ground.NO_FOREST_PROFILE, forest_share=FOREST_SHARE_RATIO)
    rows: list[census.CensusRow] = [
        make_row(map=path, planet=planet, size_world_units=[SHIPPED_SIDE_WORLD, SHIPPED_SIDE_WORLD],
                 layers=asdict(LayerProfiles(layer_profiles.RELIEF_CLASS_HEAP, forest=forest)))
        for path, planet in ((TEMPERATE_ENDOR, "Endor"), (ARID_TATOOINE, "Tatooine"), (ARID_KESSEL, "Kessel"))]
    comparison: census.CensusComparison = census.compare_rows(rows[0], rows, {})
    forest_metrics: list[str] = [name for name in comparison["metrics"] if name.startswith(census.FOREST_METRIC_PREFIX)]
    assert forest_metrics
    assert all(comparison["metrics"][name]["verdict"] == "descriptive" for name in forest_metrics)


# A two-level tier map with no mesas: the values only need to be plausible, the census only describes them.
TWO_LEVEL_TIERS: tier_profile.TierProfile = tier_profile.TierProfile(
    tier_count=2, base_level_world=40.0, tier_spacing_world=(60.0,), level_area_shares=(0.6, 0.4),
    edge_falloff_world=30.0, mesa_count=0, mesa_area_hectares=tier_profile.NO_MESA_AREA_HECTARES, mesa_rise_world=0.0,
    edge_run_log_sd=0.3, edge_height_log_sd=0.2, edge_run_correlation_world=200.0, ramps_per_edge_km=1.5,
    surface_rms_world=2.0)


def test_census_compares_maps_that_carry_a_tier_profile() -> None:
    """every compare_to_census raised "No comparison hint for metric 'tier_base_level_world'" once the
    relief measured as tier class."""
    rows: list[census.CensusRow] = [
        make_row(map=path, planet=planet, size_world_units=[SHIPPED_SIDE_WORLD, SHIPPED_SIDE_WORLD],
                 layers=asdict(LayerProfiles(layer_profiles.RELIEF_CLASS_TIER, tiers=TWO_LEVEL_TIERS)))
        for path, planet in ((ARID_TATOOINE, "Tatooine"), (ARID_RYLOTH, "Ryloth"), (ARID_KESSEL, "Kessel"))]
    comparison: census.CensusComparison = census.compare_rows(rows[0], rows, {})
    tier_metrics: list[str] = [name for name in comparison["metrics"] if name.startswith(census.TIER_METRIC_PREFIX)]
    assert tier_metrics
    assert all(comparison["metrics"][name]["verdict"] == "descriptive" for name in tier_metrics)
