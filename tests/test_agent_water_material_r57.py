"""copy_environment carries the reference's water material (never its table or render mode), and a
River copies its planet reference's ribbon look and holds it at the table. Synthetic maps; the reference ribbon is
stubbed (no game data)."""
from __future__ import annotations

from pathlib import Path

import pytest
from test_agent_terrain_w10 import carve_river, make_context

from tededit import fields, headless
from tededit.agent import AgentContext, ToolResult, draped_streams, run_tool
from tededit.document import MapDocument

# Shipped Dantooine's water material and table.
DANTOOINE_WATER: dict[str, object] = {
    "terrain.water_opacity": 0.8, "terrain.water_fallback_opacity": 0.9,
    "terrain.water_bump_low": "w_water_fallback_blue.tga", "terrain.bump_scroll_size": 90.0}
DANTOOINE_TABLE_WORLD = -115.0
SESSION_TABLE_WORLD = -14.0
# Shipped Dantooine's main ribbon (its longest W_River_12 track, 2026-11-19).
DANTOOINE_RIBBON_STYLE = draped_streams.RibbonStyle(
    "W_River_12.tga", {"u_scroll": -0.3333333134651184, "u_stretch": 87.0, "z_adjust": 2.0, "opacity": 1.0,
                       "start_opacity": 0.0, "end_opacity": 0.0, "edge1_opacity": 0.0, "edge2_opacity": 0.0},
    "test planet reference", is_held_at_table=True)


def _write_reference(tmp_path: Path) -> Path:
    source: MapDocument = MapDocument.new("land")
    source.set_field("terrain.water_render_mode", None, "Water")
    source.set_field("terrain.water_table_height", None, DANTOOINE_TABLE_WORLD)
    for name, value in DANTOOINE_WATER.items():
        source.set_field(name, None, value)
    path: Path = tmp_path / "reference.ted"
    path.write_bytes(source.preview_bytes)
    return path


def test_copy_environment_copies_the_water_material_but_not_the_table(tmp_path: Path) -> None:
    reference_path: Path = _write_reference(tmp_path)
    document: MapDocument = MapDocument.new("land")
    document.set_field("terrain.water_render_mode", None, "None")
    document.set_field("terrain.water_table_height", None, SESSION_TABLE_WORLD)
    context: AgentContext = AgentContext(document, None, headless.provider_for(document, None))
    before: bytes = document.preview_bytes
    result: ToolResult = run_tool(context, "copy_environment", {"reference_map": str(reference_path)})
    for name, value in DANTOOINE_WATER.items():
        expected: object = pytest.approx(value) if isinstance(value, float) else value
        assert fields.read_value(document, name) == expected
    assert set(DANTOOINE_WATER) <= set(result.data["water_material_copied"])
    assert fields.read_value(document, "terrain.water_table_height") == SESSION_TABLE_WORLD
    assert fields.read_value(document, "terrain.water_render_mode") == "None"
    assert not run_tool(context, "copy_environment", {"reference_map": str(reference_path)}).data["changed"]
    assert document.undo() and document.preview_bytes == before


def test_river_copies_the_reference_ribbon_and_holds_it_at_the_table(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(draped_streams, "read_reference_ribbon_style", lambda _context: DANTOOINE_RIBBON_STYLE)
    context: AgentContext = make_context("Naboo")
    result: ToolResult = carve_river(context)
    track: object = context.document.tracks[result.data["track"]]
    properties: dict[str, object] = dict(track.properties)
    assert track.texture == DANTOOINE_RIBBON_STYLE.texture
    for name, value in DANTOOINE_RIBBON_STYLE.properties.items():
        assert properties[name] == pytest.approx(value)
    table_world: float = result.data["water_table_world"]
    assert min(point[2] for point in track.points) >= table_world
    assert result.data["ribbon_style"]["source"] == DANTOOINE_RIBBON_STYLE.source


def test_reference_ribbon_style_reads_the_longest_river_track() -> None:
    context: AgentContext = make_context("Naboo")
    carve_river(context)
    style: draped_streams.RibbonStyle | None = draped_streams._measure_main_ribbon_style(context.document, "test")
    assert style is not None and style.texture == "W_River_07.tga"
    assert style.properties["u_stretch"] == pytest.approx(84.0)
