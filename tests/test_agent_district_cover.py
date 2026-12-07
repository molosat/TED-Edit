"""District obstacle-cover preference and XML evidence; no claims about runtime projectile hits."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from test_agent_district import realistic_context  # noqa: F401
from tededit import gamedata, headless, kernel, placement_tools
from tededit.agent.authoring import district
from tededit.agent import AgentContext, ToolResult, run_tool
from tededit.agent.tools_district import MAX_REPORTED_FACADE_TYPES, _has_obstacle_cover
from tededit.document import MapDocument
from tededit.templates import TemplateProvider, XmlCatalogue

FACADE_COVER = "PROP_URBAN_BUILDFACADE_A"
FACADE_DECORATIVE = "PROP_URBAN_BUILDFACADE_C"
INTERIOR_COVER = "PROP_URBAN_BUILDFACADE_B"
FACADE_SIZE_WORLD = (120.0, 30.0)
INTERIOR_SIZE_WORLD = (40.0, 40.0)
BUILDING_HEIGHT_WORLD = 40.0
INTERIOR_HEIGHT_WORLD = 20.0
DECORATIVE_SELECTION_WEIGHT = 1_000_000.0
AREA: district.Polygon = ((100.0, 100.0), (1700.0, 100.0), (1700.0, 1700.0), (100.0, 1700.0))
SETTINGS: district.Settings = district.Settings(edge_raggedness=0.0, density=1.0, seed=17)
BUILD_ARGUMENTS: dict[str, Any] = {
    "area": [list(point) for point in AREA],
    "wall_types": [],
    "clutter_types": [],
    "landmark_types": [],
    "edge_raggedness": 0.0,
    "density": 1.0,
    "seed": SETTINGS.seed,
}
STOCK_BUILDING_NAMES = (
    "PROP_DESERT_CIVILIAN_HOUSE_C", "UM05_PROP_SANDHOUSE_C",
    "PROP_URBAN_BUILDFACADE_A", "PROP_URBAN_BUILDFACADE_B",
    "PROP_URBAN_BUILDFACADE_C", "PROP_URBAN_BUILDFACADE_D",
)


def parse_catalogue(xml: str) -> XmlCatalogue:
    parser: Any = kernel.import_kernel_module("xml_tolerant")
    root: Any
    root, _warnings = parser.parse_bytes(xml.encode("utf-8"))
    definitions: dict[str, Any] = {node.attrib["Name"].upper(): node for node in root.children}
    return XmlCatalogue(definitions, [], tuple(definitions), {"land": tuple(definitions)},
                        {name: "Prop" for name in definitions})


@pytest.fixture
def cover_context(realistic_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> AgentContext:
    catalogue: XmlCatalogue = parse_catalogue(f"""<Root>
      <Prop Name="COVER_BASE"><LandBehavior>LAND_OBSTACLE</LandBehavior></Prop>
      <Prop Name="{FACADE_COVER}"><Variant_Of_Existing_Type>COVER_BASE</Variant_Of_Existing_Type>
        <Is_Decoration>Yes</Is_Decoration></Prop>
      <Prop Name="{FACADE_DECORATIVE}"><LandBehavior>IDLE</LandBehavior><Is_Decoration>No</Is_Decoration></Prop>
      <Prop Name="{INTERIOR_COVER}"><Behavior>LAND_OBSTACLE, SPACE_OBSTACLE</Behavior></Prop>
    </Root>""")

    def measure(game: object, supplied_catalogue: XmlCatalogue, name: str) -> placement_tools.ModelExtent:
        if name not in catalogue.definitions:
            raise ValueError("Synthetic catalogue has no model for " + name)
        size_world: tuple[float, float] = INTERIOR_SIZE_WORLD if name == INTERIOR_COVER else FACADE_SIZE_WORLD
        height_world: float = INTERIOR_HEIGHT_WORLD if name == INTERIOR_COVER else BUILDING_HEIGHT_WORLD
        return placement_tools.ModelExtent(*size_world, 0.0, 0.0, height_world, height_world)

    monkeypatch.setattr(placement_tools, "measure_model_extent", measure)
    realistic_context.game = headless.Game(Mock(), {}, catalogue, Path("synthetic-mod"))
    return realistic_context


@pytest.mark.parametrize(("tags", "expected"), [
    ("<LandBehavior>LAND_OBSTACLE</LandBehavior><Is_Decoration>Yes</Is_Decoration>", True),
    ("<Behavior>SPACE_OBSTACLE, LAND_OBSTACLE</Behavior>", True),
    ("<LandBehavior>IDLE</LandBehavior><Is_Decoration>No</Is_Decoration>", False),
    ("<LandBehavior>NOT_LAND_OBSTACLE</LandBehavior>", False),
    ("", False),
])
def test_cover_classification_uses_exact_obstacle_token(tags: str, expected: bool) -> None:
    catalogue: XmlCatalogue = parse_catalogue(f'<Root><Prop Name="FACADE">{tags}</Prop></Root>')
    assert _has_obstacle_cover(catalogue, "facade") is expected


def test_cover_classification_inherits_and_honours_child_override() -> None:
    catalogue: XmlCatalogue = parse_catalogue("""<Root>
      <Prop Name="BASE"><Behavior>LAND_OBSTACLE</Behavior></Prop>
      <Prop Name="CHILD"><Variant_Of_Existing_Type>BASE</Variant_Of_Existing_Type></Prop>
      <Prop Name="OVERRIDE"><Variant_Of_Existing_Type>CHILD</Variant_Of_Existing_Type><Behavior>IDLE</Behavior></Prop>
      <Prop Name="BROKEN"><Variant_Of_Existing_Type>MISSING</Variant_Of_Existing_Type></Prop>
      <Prop Name="CYCLE"><Variant_Of_Existing_Type>CYCLE</Variant_Of_Existing_Type></Prop>
    </Root>""")
    assert _has_obstacle_cover(catalogue, "CHILD") is True
    assert _has_obstacle_cover(catalogue, "OVERRIDE") is False
    assert _has_obstacle_cover(catalogue, "BROKEN") is None
    assert _has_obstacle_cover(catalogue, "CYCLE") is None
    assert _has_obstacle_cover(catalogue, "UNKNOWN") is None


def test_pure_layout_prefers_cover_facades_and_keeps_interiors() -> None:
    cover: district.ObjectType = district.ObjectType(FACADE_COVER, (*FACADE_SIZE_WORLD, -60.0, -15.0), has_obstacle_cover=True)
    decorative: district.ObjectType = replace(cover, name=FACADE_DECORATIVE, weight=DECORATIVE_SELECTION_WEIGHT, has_obstacle_cover=False)
    interior: district.ObjectType = district.ObjectType(INTERIOR_COVER, (*INTERIOR_SIZE_WORLD, -20.0, -20.0), has_obstacle_cover=False)
    layout: district.Layout = district.generate(AREA, (cover, decorative, interior), SETTINGS)
    placed_names: set[str] = {placed.type_name for placed in layout.placements}
    assert placed_names == {FACADE_COVER, INTERIOR_COVER}
    assert {palette.facade for _index, palette in layout.block_palettes} == {cover}


@pytest.mark.parametrize("has_cover", [False, None])
def test_pure_layout_falls_back_without_cover_facades(has_cover: bool | None) -> None:
    facade: district.ObjectType = district.ObjectType(FACADE_DECORATIVE, (*FACADE_SIZE_WORLD, -60.0, -15.0), has_obstacle_cover=has_cover)
    assert district.prefer_cover_facades((facade,)) == (facade,)
    layout: district.Layout = district.generate(AREA, (facade,), SETTINGS)
    assert layout.placements
    assert {placed.type_name for placed in layout.placements} == {FACADE_DECORATIVE}


def test_supplied_mixed_catalogue_prefers_cover_despite_weight(cover_context: AgentContext) -> None:
    result: ToolResult = run_tool(cover_context, "build_district", {
        **BUILD_ARGUMENTS,
        "building_types": [{"type": FACADE_COVER}, {"type": FACADE_DECORATIVE, "weight": DECORATIVE_SELECTION_WEIGHT}, {"type": INTERIOR_COVER}],
    })
    counts: dict[str, Any] = result.data["counts"]
    classifications: dict[str, Any] = result.data["building_cover_by_type"]
    assert counts["facades"] > 0
    assert counts["cover_facades"] == counts["facades"]
    assert counts["facade_cover_share_ratio"] == 1.0
    assert counts["unknown_cover_facades"] == 0
    assert classifications[FACADE_COVER]["classification"] == "land_obstacle"
    assert classifications[FACADE_DECORATIVE] == {"classification": "no_land_obstacle", "is_facade": True, "placed_count": 0}
    assert classifications[INTERIOR_COVER]["is_facade"] is False
    assert not any("No obstacle-cover" in warning for warning in result.data["warnings"])


def test_default_catalogue_prefers_cover_facades(cover_context: AgentContext) -> None:
    result: ToolResult = run_tool(cover_context, "build_district", BUILD_ARGUMENTS)
    assert result.data["counts"]["facade_cover_share_ratio"] == 1.0
    assert FACADE_DECORATIVE not in result.data["per_type_counts"]


def test_supplied_decorative_facade_falls_back_and_names_cover_alternative(cover_context: AgentContext) -> None:
    result: ToolResult = run_tool(cover_context, "build_district", {
        **BUILD_ARGUMENTS, "building_types": [{"type": FACADE_DECORATIVE}],
    })
    assert result.data["counts"]["facades"] > 0
    assert result.data["counts"]["facade_cover_share_ratio"] == 0.0
    warning: str = next(warning for warning in result.data["warnings"] if "No obstacle-cover" in warning)
    assert "Retaining footprint-based selection" in warning
    assert FACADE_COVER in warning
    assert INTERIOR_COVER not in warning


@pytest.mark.parametrize("density", [0.0, 1.0])
def test_unknown_xml_reports_unknown_and_empty_build_reports_zero(realistic_context: AgentContext, density: float) -> None:
    result: ToolResult = run_tool(realistic_context, "build_district", {
        **BUILD_ARGUMENTS, "building_types": [{"type": FACADE_COVER}], "density": density,
    })
    assert result.data["building_cover_by_type"][FACADE_COVER]["classification"] == "unknown"
    assert result.data["counts"]["unknown_cover_facades"] == result.data["counts"]["facades"]
    assert bool(result.data["counts"]["facades"]) is bool(density)
    assert result.data["counts"]["facade_cover_share_ratio"] == 0.0
    assert any("cover is unknown" in warning for warning in result.data["warnings"])


def test_cover_warning_caps_catalogue_suggestions(cover_context: AgentContext, monkeypatch: pytest.MonkeyPatch) -> None:
    suggestions: tuple[district.ObjectType, ...] = tuple(
        district.ObjectType(f"COVER_FACADE_{index}", (*FACADE_SIZE_WORLD, -60.0, -15.0), has_obstacle_cover=True)
        for index in range(MAX_REPORTED_FACADE_TYPES + 1)
    )
    monkeypatch.setattr("tededit.agent.tools_district._find_catalogue_buildings", lambda context: suggestions)
    result: ToolResult = run_tool(cover_context, "build_district", {
        **BUILD_ARGUMENTS, "building_types": [{"type": FACADE_DECORATIVE}], "density": 0.0,
    })
    warning: str = next(warning for warning in result.data["warnings"] if "No obstacle-cover" in warning)
    assert suggestions[MAX_REPORTED_FACADE_TYPES - 1].name in warning
    assert suggestions[MAX_REPORTED_FACADE_TYPES].name not in warning


def test_shipped_land_facade_cover_census() -> None:
    roots: list[Path] = gamedata.find_game_roots()
    if not roots:
        pytest.skip("No configured game data is readable for W3-facades")
    game: headless.Game = headless.load_game(roots[0])
    candidates: dict[str, district.ObjectType] = {}
    for name in STOCK_BUILDING_NAMES:
        extent: placement_tools.ModelExtent = placement_tools.measure_model_extent(game.data, game.catalogue, name)
        candidates[name] = district.ObjectType(name, (extent.size_y_world, extent.size_x_world, 0.0, 0.0),
                                               height_world=extent.size_z_world,
                                               has_obstacle_cover=_has_obstacle_cover(game.catalogue, name))
    assert candidates["UM05_PROP_SANDHOUSE_C"].has_obstacle_cover is False
    assert all(entry.has_obstacle_cover is True for name, entry in candidates.items() if name != "UM05_PROP_SANDHOUSE_C")
    paths: list[str] = sorted(game.data.list("DATA/ART/MAPS/_MP_LAND_*.TED"))
    assert paths
    for path in paths:
        document: MapDocument = MapDocument.from_bytes(game.data.read(path), persist_cache=False)
        provider: TemplateProvider = TemplateProvider(document, game.names)
        counts: Counter[str] = Counter(provider.type_name(placed) for placed in document.objects)
        placed_facades: Counter[str] = Counter({name: counts[name] for name, entry in candidates.items() if district.is_facade(entry) and counts[name]})
        cover_count: int = sum(count for name, count in placed_facades.items() if candidates[name].has_obstacle_cover is True)
        print(Path(path).name, dict(placed_facades), "cover", cover_count, "/", placed_facades.total())
        assert cover_count == placed_facades.total(), path
