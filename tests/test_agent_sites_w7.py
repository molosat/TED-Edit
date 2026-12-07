"""W7 urban plate and close-dressing regressions; isolated documents, no editor settings."""
from __future__ import annotations

from dataclasses import replace
import json
from typing import Any

import numpy as np
import pytest

from tededit import masking
from tededit.agent.authoring import district, landmarks, sites
from tededit.agent import AgentContext, AgentToolError, run_tool
from tededit.agent import regularity, tools_sites
from tededit.document import MapDocument
from test_agent_sites_city import contrast_context as contrast_context
from test_agent_sites import stock_game as stock_game

CENTRE_WORLD = (700.0, 700.0)
RADIUS_WORLD = 350.0
SEED = 17
MARKED_NAMES = ("W_Concrete01", "W_Concrete01_snow", "W_Landing", "W_Pad_concrete")
UNMARKED_NAME = "W_Concrete00"
DISTRICT_POLYGON = ((200.0, 200.0), (500.0, 200.0), (500.0, 500.0), (200.0, 500.0))
TEST_FOOTPRINT = (12.0, 12.0, -6.0, -6.0)


@pytest.mark.parametrize("marked", MARKED_NAMES)
def test_contrast_auto_pick_excludes_marked_textures(
    contrast_context: AgentContext, monkeypatch: pytest.MonkeyPatch, marked: str,
) -> None:
    document: MapDocument = contrast_context.document
    names: tuple[str, ...] = ("W_Grass00", UNMARKED_NAME, marked) + tuple(document.layer_names[3:])
    monkeypatch.setattr(document, "layer_names", names)
    colours: np.ndarray = np.zeros((len(names), sites.PLATE_RGB_CHANNEL_COUNT))
    colours[1] = 0.5
    colours[2] = 1.0
    monkeypatch.setattr(sites, "read_plate_colours", lambda *_: colours)
    outline: district.Polygon = sites.plan_base_plate_outline(CENTRE_WORLD, (), RADIUS_WORLD, SEED)
    materials: tools_sites.PlateMaterials = tools_sites._plan_plate_materials(
        contrast_context, {"pad_slot": 0, "family": "urban"}, outline)
    assert materials.pad_slot == 1


def test_urban_prefers_district_pavement_even_with_less_contrast(
    contrast_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    document: MapDocument = contrast_context.document
    document.sidecar = replace(document.sidecar, extra=(
        (regularity.DISTRICT_ROUTE_AREAS_KEY, json.dumps([DISTRICT_POLYGON])),))
    area: np.ndarray = masking.polygon_plane(DISTRICT_POLYGON, document.layers.shape)
    layers: np.ndarray = document.layers.copy()
    layers[area] = 1
    monkeypatch.setattr(document, "layers", layers)
    colours: np.ndarray = np.zeros((len(document.layer_names), sites.PLATE_RGB_CHANNEL_COUNT))
    colours[2] = 1.0
    monkeypatch.setattr(sites, "read_plate_colours", lambda *_: colours)
    outline: district.Polygon = sites.plan_base_plate_outline(CENTRE_WORLD, (), RADIUS_WORLD, SEED)
    materials: tools_sites.PlateMaterials = tools_sites._plan_plate_materials(
        contrast_context, {"pad_slot": 0, "family": "urban"}, outline)
    assert materials.pad_slot == 1
    assert "district pavement" in materials.selection_reason
    preserved: tools_sites.PlateMaterials = tools_sites._plan_plate_materials(
        contrast_context, {"pad_slot": 0, "family": "urban", "preserve_pad_slot": True}, outline)
    assert preserved.pad_slot == 0


@pytest.mark.parametrize("fitted_world", [0.0, 155.0, 200.0, 299.99])
def test_undersized_fitted_clearing_refuses_without_edits(
    contrast_context: AgentContext, monkeypatch: pytest.MonkeyPatch, fitted_world: float,
) -> None:
    monkeypatch.setattr(tools_sites, "_largest_fitting_radius", lambda *_: fitted_world)
    before: bytes = contrast_context.document.preview_bytes
    with pytest.raises(AgentToolError, match="below MIN_FITTED_CLEARING_RADIUS_WORLD=300.*base marker"):
        run_tool(contrast_context, "build_base_site", {"team": 0, "pad_slot": 1, "planet": "Tatooine"})
    assert contrast_context.document.preview_bytes == before


def test_minimum_fitted_clearing_is_inclusive(
    contrast_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tools_sites, "_largest_fitting_radius", lambda *_: tools_sites.MIN_FITTED_CLEARING_RADIUS_WORLD)
    result: Any = run_tool(contrast_context, "build_base_site", {
        "team": 0, "pad_slot": 2, "planet": "Tatooine", "dressing_count": 0,
        "radius": tools_sites.MIN_FITTED_CLEARING_RADIUS_WORLD})
    assert result.data["pad_slot_used"] == 2


def test_only_urban_close_dressing_reweights_damaged_city_props() -> None:
    names: tuple[str, ...] = ("PROP_RUBBLE", "PROP_DEBRIS_PILE", "PROP_URBAN_HALFWALL_B", "PROP_CRATE2", "PROP_URBAN_ANTENNA")
    palette: tuple[sites.DressingType, ...] = tuple(sites.DressingType(name, TEST_FOOTPRINT, 1.0) for name in names)
    weighted: tuple[sites.DressingType, ...] = sites.weight_close_dressing(palette, landmarks.FAMILY_URBAN)
    assert [entry.weight for entry in weighted] == [sites.URBAN_CLOSE_DRESSING_WEIGHT_MULTIPLIER] * 3 + [sites.URBAN_PORTABLE_DRESSING_WEIGHT_RATIO] * 2
    assert sites.weight_close_dressing(palette, landmarks.FAMILY_ARID) is palette
    assert all(entry.weight == 1.0 for entry in palette)


@pytest.mark.parametrize("planet", ["Mandalore", "Corellia"])
def test_stock_urban_palette_contains_small_damage_props(contrast_context: AgentContext, planet: str) -> None:
    choices: dict[str, Any] = {}
    palette: tuple[sites.DressingType, ...]
    source: str
    palette, source, _ = tools_sites._choose_base_dressing(
        contrast_context, {"planet": planet}, landmarks.FAMILY_URBAN, planet, choices)
    weighted: tuple[sites.DressingType, ...] = sites.weight_close_dressing(palette, landmarks.FAMILY_URBAN)
    small: list[sites.DressingType] = [entry for entry in weighted
        if max(entry.extent_world, entry.visual_extent_world or 0.0) <= sites.CLOSE_DRESSING_MAX_EXTENT_WORLD]
    assert any("DEBRIS" in entry.name for entry in small)
    assert any("HALFWALL" in entry.name for entry in small)
    assert source.startswith("shipped " + planet)
