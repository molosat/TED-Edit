"""Check reference-planet departures and built frame inference with isolated census rows."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from typing import Any

import pytest

from tededit.agent.authoring import paint_profile
from tededit.agent import census, layer_profiles
from tededit.agent.layer_profiles import LayerProfiles, PaintProfile
from test_agent_compare_census import make_row

DEPARTURE_FACTOR_RATIO = 2.0
REFERENCE_PATH = "DATA/ART/MAPS/_MP_LAND_TATOOINE.TED"
REFERENCE_MEAN_SLOPE_DEGREES = 12.1
DESERT_MEAN_SLOPE_DEGREES = 17.2
REFERENCE_STANDARD_DEVIATION_WORLD_UNITS = 60.0
REFERENCE_FLAT_SHARE_RATIO = 0.6
REFERENCE_STEEP_SHARE_RATIO = 0.14
REFERENCE_ROCK_SHARE_RATIO = 0.2
ROCK_TEXTURE = "W_TatRock01"
SAND_TEXTURE = "W_Sand_Smth00.tga"
REFERENCE_FINE_RELIEF_WORLD_UNITS = 4.1
REFERENCE_PLAYABLE_DEVIATION_WORLD_UNITS = 55.0
# A reference with water beds; one without sets no water bound (tests/test_agent_urban_w15.py).
REFERENCE_WATER_BED_SHARE_RATIO = 0.05
# equal whole-map steep bands, but the play area held twice the steep ground.
R29_WHOLE_MAP_STEEP_SHARE_RATIO = 0.1207
TATOOINE_WHOLE_MAP_STEEP_SHARE_RATIO = 0.1208
R29_PLAYABLE_STEEP_SHARE_RATIO = 0.173
TATOOINE_PLAYABLE_STEEP_SHARE_RATIO = 0.087
WIDE_FLAT_SHARE_RATIO = 0.7


def planet_row(mean_slope_degrees: float = REFERENCE_MEAN_SLOPE_DEGREES,
               playable_steep_share: float = REFERENCE_STEEP_SHARE_RATIO) -> census.CensusRow:
    """A Tatooine-tagged row whose whole-map and playable mean slopes are both ``mean_slope_degrees``."""
    return make_row(map=REFERENCE_PATH, planet="Tatooine", straight_band_slope_count=0,
        terrain={"mean_slope_degrees": mean_slope_degrees, "playable_mean_slope_degrees": mean_slope_degrees,
            "playable_steep_share": playable_steep_share,
            "standard_deviation_world_units": REFERENCE_STANDARD_DEVIATION_WORLD_UNITS,
            "fine_relief_rms_world_units": REFERENCE_FINE_RELIEF_WORLD_UNITS,
            "playable_standard_deviation_world_units": REFERENCE_PLAYABLE_DEVIATION_WORLD_UNITS,
            "water_bed_share": REFERENCE_WATER_BED_SHARE_RATIO,
            "slope_bands": [{"name": "flat", "area_share": REFERENCE_FLAT_SHARE_RATIO},
                            {"name": "steep", "area_share": REFERENCE_STEEP_SHARE_RATIO}], "height_bands": []},
        texture_palette=[{"name": ROCK_TEXTURE, "share": REFERENCE_ROCK_SHARE_RATIO}],
        layers=make_rock_layers(REFERENCE_ROCK_SHARE_RATIO))


def make_rock_layers(rock_share: float) -> dict[str, Any]:
    """A row's layers whose paint holds ``rock_share`` of W_TatRock01 in the rock carrier role, the rest sand."""
    paint: PaintProfile = PaintProfile(
        slot_shares=((ROCK_TEXTURE, rock_share), (SAND_TEXTURE, 1 - rock_share)),
        slot_luminance=((ROCK_TEXTURE, 0.4), (SAND_TEXTURE, 0.6)),
        slot_slope_bands=((ROCK_TEXTURE, 20.0, 45.0), (SAND_TEXTURE, 0.0, 10.0)),
        slot_carriers=((ROCK_TEXTURE, paint_profile.CARRIER_ROCK), (SAND_TEXTURE, paint_profile.CARRIER_BASE)),
        edge_carrier_shares={carrier: 0.0 for carrier in paint_profile.EDGE_CARRIERS}, patch_area_hectares=(0.0, 0.0),
        base_slot=SAND_TEXTURE, trail_slot=None, plate_slot=None, edge_raggedness_ratio=1.0,
        slot_context_log_ratios=(), slot_context_correlations=())
    return json.loads(json.dumps(asdict(LayerProfiles(layer_profiles.RELIEF_CLASS_HEAP, paint=paint))))


def test_planet_reference_catches_review_desert_even_when_cohort_is_broad() -> None:
    peers: list[census.CensusRow] = [planet_row()]
    slope: float
    for slope in (10.0, 15.0, 20.0, 25.0):
        peer: census.CensusRow = planet_row(slope)
        peer.update(map=f"peer-{slope}", planet="Other")
        peers.append(peer)
    current: census.CensusRow = planet_row(DESERT_MEAN_SLOPE_DEGREES)
    current.update(source="document", map="unsaved")
    result: census.CensusComparison = census.compare_rows(current, peers, {})
    metric: census.MetricComparison = result["metrics"]["playable_mean_slope_degrees"]
    assert metric["reference_value"] == REFERENCE_MEAN_SLOPE_DEGREES
    assert metric["reference_map"] == REFERENCE_PATH
    departure: census.MetricDeparture = next(item for item in result["far_outside_iqr"]
                                             if item["metric"] == "playable_mean_slope_degrees")
    assert "12.1" in departure["hint"]
    assert all(result["metrics"][name]["reference_map"] == REFERENCE_PATH for name in census.REFERENCE_TERRAIN_METRICS)


@pytest.mark.parametrize("metric", census.REFERENCE_TERRAIN_METRICS)
def test_explicit_reference_and_factor_limit(metric: str) -> None:
    reference: census.CensusRow = planet_row()
    current: census.CensusRow = deepcopy(reference)
    current.update(planet="Custom", source="document")
    if metric == "straight_band_slope_count":
        current[metric] = 1
    elif metric == census.ROCK_TEXTURE_SHARE_METRIC:
        current["layers"] = make_rock_layers(REFERENCE_ROCK_SHARE_RATIO * DEPARTURE_FACTOR_RATIO)
    elif metric.startswith("slope_band_"):
        band_name: str = metric.removeprefix("slope_band_").removesuffix("_share")
        next(band for band in current["terrain"]["slope_bands"] if band["name"] == band_name)["area_share"] /= DEPARTURE_FACTOR_RATIO
    else:
        current["terrain"][metric] *= DEPARTURE_FACTOR_RATIO
    result: census.CensusComparison = census.compare_rows(current, [reference], {"reference_map": REFERENCE_PATH})
    assert metric in {item["metric"] for item in result["far_outside_iqr"]}


def test_missing_reference_does_not_guess_and_positive_cut_is_always_far() -> None:
    current: census.CensusRow = planet_row()
    current.update(planet="Unknown", straight_band_slope_count=1)
    result: census.CensusComparison = census.compare_rows(current, [], {})
    assert "reference_value" not in result["metrics"]["playable_mean_slope_degrees"]
    assert [item["metric"] for item in result["far_outside_iqr"]] == ["straight_band_slope_count"]
    with pytest.raises(ValueError, match="reference_map"):
        census.compare_rows(current, [], {"reference_map": "missing.ted"})


@pytest.mark.parametrize("built_metric,share", (("rim_built_texture_share", 0.21), ("rim_building_object_share", 0.51)))
def test_built_band_is_no_natural_frame(built_metric: str, share: float) -> None:
    terrain: dict[str, float] = {"rim_mean_width_world_units": 200.0, "rim_width_variation_ratio": 0.8,
                                "rim_area_share": 0.15}
    assert census.infer_frame_type(terrain) == "mountain"
    terrain[built_metric] = share
    assert census.infer_frame_type(terrain) == "none"


# a tighter cohort IQR no longer departs a value inside the reference's range.
def test_reference_range_outranks_tighter_iqr() -> None:
    current: census.CensusRow = planet_row()
    current["terrain"]["slope_bands"][0]["area_share"] = WIDE_FLAT_SHARE_RATIO
    peers: list[census.CensusRow] = [planet_row()]
    flat_share: float
    for flat_share in (0.600, 0.601, 0.602, 0.603):
        row: census.CensusRow = planet_row()
        row["terrain"]["slope_bands"][0]["area_share"] = flat_share
        row.update(map=f"peer-{flat_share}", planet="Other")
        peers.append(row)
    result: census.CensusComparison = census.compare_rows(current, peers, {})
    assert WIDE_FLAT_SHARE_RATIO < REFERENCE_FLAT_SHARE_RATIO * census.REFERENCE_DEPARTURE_FACTOR_RATIO
    assert result["metrics"]["slope_band_flat_share"]["verdict"] == "within"
    assert "slope_band_flat_share" not in {item["metric"]
                                           for item in result["far_outside_iqr"] + result["near_outside_iqr"]}


def test_reference_slope_uses_the_playable_area_not_the_border() -> None:
    reference: census.CensusRow = planet_row(playable_steep_share=TATOOINE_PLAYABLE_STEEP_SHARE_RATIO)
    reference["terrain"]["slope_bands"][1]["area_share"] = TATOOINE_WHOLE_MAP_STEEP_SHARE_RATIO
    current: census.CensusRow = planet_row(playable_steep_share=R29_PLAYABLE_STEEP_SHARE_RATIO)
    current["terrain"]["slope_bands"][1]["area_share"] = R29_WHOLE_MAP_STEEP_SHARE_RATIO
    current.update(source="document", map="unsaved")
    result: census.CensusComparison = census.compare_rows(current, [reference], {})
    far_metrics: set[str] = {item["metric"] for item in result["far_outside_iqr"]}
    assert "playable_steep_share" in far_metrics
    assert "slope_band_steep_share" not in far_metrics
    assert result["metrics"]["playable_steep_share"]["reference_value"] == TATOOINE_PLAYABLE_STEEP_SHARE_RATIO


def test_factor_boundary_is_inclusive_and_zero_cut_is_clean() -> None:
    reference: census.CensusRow = planet_row()
    current: census.CensusRow = planet_row(REFERENCE_MEAN_SLOPE_DEGREES * census.REFERENCE_DEPARTURE_FACTOR_RATIO)
    result: census.CensusComparison = census.compare_rows(current, [reference], {})
    assert not result["far_outside_iqr"]
    assert result["metrics"]["straight_band_slope_count"]["reference_value"] == 0
