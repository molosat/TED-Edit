"""W7 honest overview review gates; fake findings and captures never touch editor settings."""
from __future__ import annotations

from pathlib import Path
from itertools import product

import numpy as np
import pytest

from tededit import slope_rule, headless
from tededit.agent import AgentContext, AgentToolError, ToolResult, run_tool
from tededit.agent import regularity, tools_render, tools_review, views
from tededit.agent.views import CameraSpec
from tededit.d3d.camera import EditorCamera
from tededit.document import MapDocument
from test_agent_bridge import bridge_context as bridge_context, model_data as model_data
from test_agent_review import session as session, review_rows
from test_agent_sites import stock_game as stock_game
from tededit.agent.background import BackgroundSession

SIZE_PX = 64
CELL_WORLD = 20.0
OUTSIDE_SLOPE_DEGREES = 60.0
PLAYABLE_LOW_WORLD = 400.0
PLAYABLE_HIGH_WORLD = 1000.0
FINDING: regularity.Finding = {"kind": "straight_band", "layer": "slopes",
    "location": {"bounding_box_world_units": [[400.0, 400.0], [1000.0, 500.0]]},
    "size": {"length_world_units": 600.0}, "hint": "Bend the wall"}


@pytest.mark.parametrize("label", ["whole playable area", "whole playable area (game)", "whole playable area (top)"])
@pytest.mark.parametrize(("score", "defect"), [(4, "straight terrain band"), (5, "busy relief"), (3, "none")])
def test_open_findings_refuse_favorable_overview(
    session: BackgroundSession, monkeypatch: pytest.MonkeyPatch, label: str, score: int, defect: str,
) -> None:
    monkeypatch.setattr(regularity, "find_regular_shapes", lambda *_, **__: {"findings": [FINDING]})
    rows: list[dict[str, object]] = review_rows(score, defect)
    rows[0]["view_label"] = label
    with pytest.raises(AgentToolError, match="straight_band.*slopes"):
        session.call("record_review", {"rows": rows})
    assert not tools_review.ensure_review_state(session.context.document).records


@pytest.mark.parametrize("defect", ["straight terrain band", "busy relief", "rock-painted hills"])
def test_low_overview_records_new_defects(
    session: BackgroundSession, monkeypatch: pytest.MonkeyPatch, defect: str,
) -> None:
    monkeypatch.setattr(regularity, "find_regular_shapes", lambda *_, **__: {"findings": [FINDING]})
    rows: list[dict[str, object]] = review_rows(3, defect)
    rows[0]["view_label"] = tools_render.TOP_OVERVIEW_LABEL
    assert session.call("record_review", {"rows": rows}).data["rows"][0]["worst_defect"] == defect


def test_gate_recomputes_findings_after_repairs(session: BackgroundSession, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(regularity, "find_regular_shapes", lambda *_, **__: {"findings": []})
    rows: list[dict[str, object]] = review_rows()
    rows[0]["view_label"] = tools_render.TOP_OVERVIEW_LABEL
    session.call("record_review", {"rows": rows})


def test_comparison_top_requirement_reaches_live_commit(session: BackgroundSession) -> None:
    result: ToolResult = ToolResult("Compared", {"required_review_labels": [tools_render.TOP_OVERVIEW_LABEL]})
    assert tools_render.commit_review(session.context, result) is result
    with pytest.raises(AgentToolError, match="whole playable area \\(top\\)"):
        session.call("record_review", {"rows": review_rows()})
    rows: list[dict[str, object]] = review_rows(3, "busy relief")
    rows[0]["view_label"] = tools_render.TOP_OVERVIEW_LABEL
    session.call("record_review", {"rows": rows})


def test_overview_numbers_use_playable_ground_and_metric_hook(
    bridge_context: AgentContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    document: MapDocument = bridge_context.document
    monkeypatch.setattr(document, "playable_bounds", lambda: (
        (PLAYABLE_LOW_WORLD, PLAYABLE_LOW_WORLD), (PLAYABLE_HIGH_WORLD, PLAYABLE_HIGH_WORLD)))
    monkeypatch.setattr(document, "layers", np.zeros_like(document.layers))
    monkeypatch.setattr(document, "layer_names", ("W_Rock00",))
    slopes: np.ndarray = np.zeros(document.heights.shape)
    slopes[:round(PLAYABLE_LOW_WORLD / CELL_WORLD)] = OUTSIDE_SLOPE_DEGREES
    monkeypatch.setattr(slope_rule, "slope_plane", lambda *_: slopes)
    monkeypatch.setattr(regularity, "find_regular_shapes", lambda *_, **__: {"findings": [FINDING], "metrics": {}})
    numbers: views.OverviewMetrics = views.measure_overview(document)
    assert numbers.mean_slope_degrees == numbers.steep_share == 0.0
    assert numbers.rock_texture_share == 1.0
    assert numbers.open_regularity_count == 1
    assert numbers.straight_band_slope_count is None
    assert numbers.straight_band_slope_count_hook.endswith("metrics.straight_band_slope_count")
    monkeypatch.setattr(regularity, "find_regular_shapes", lambda *_, **__: {
        "findings": [], "metrics": {"straight_band_slope_count": 2}})
    assert views.measure_overview(document).straight_band_slope_count == 2


def test_comparison_has_top_pair_numbers_and_same_pose(
    bridge_context: AgentContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The fake game data has no texture store for texture_edge_contrast or the paint layer's rock carriers.
    monkeypatch.setattr("tededit.agent.census.measure_texture_edge_contrast", lambda *_: None)
    monkeypatch.setattr("tededit.agent.census.measure_paint_layer", lambda *_: None)
    reference: Path = tmp_path / "reference.ted"
    reference.write_bytes(MapDocument.new("land", patches="8x8", persist_cache=False).preview_bytes)
    poses: list[tuple[str, EditorCamera]] = []
    monkeypatch.setattr(tools_render, "_capture_comparison_views", lambda *_: {})

    def capture(context: AgentContext, camera: CameraSpec, size_px: int, overlays: list[str],
                captured: tools_render.CaptureResult | None = None) -> tuple[np.ndarray, tools_render.RenderMetadata]:
        poses.append((camera.kind, camera.resolve(context.document, None)))
        return np.zeros((size_px, size_px, tools_render.RGBA_CHANNELS), np.uint8), tools_render.RenderMetadata(
            "game-shader", camera.kind, size_px, [])

    monkeypatch.setattr(tools_render, "_render_camera", capture)
    result: ToolResult = tools_render.compare_views(bridge_context, {"reference_map": str(reference),
        "format": "png", "views": [{"view": "game", "size": SIZE_PX}]})
    assert result.data["views"][-1]["label"] == tools_render.TOP_OVERVIEW_LABEL
    assert result.data["required_review_labels"] == [tools_render.TOP_OVERVIEW_LABEL]
    for pair in result.data["views"][-2:]:
        assert pair["overview_numbers"]["session"]["mean_slope_degrees"] is not None
        assert pair["overview_numbers"]["reference"]["rock_texture_share"] is not None
        assert pair["world_units_per_pixel"] > 0
    current: EditorCamera = poses[-2][1]
    other: EditorCamera = poses[-1][1]
    assert current.pitch_deg == other.pitch_deg == views.TOP_PITCH_DEGREES
    assert current.distance == other.distance
    np.testing.assert_array_equal(current.target, other.target)
    assert tools_render.decode_png(result.images[-1].png).shape[0] > SIZE_PX
    assert "open_regularity_count" in result.images[-1].caption
    assert tools_review.ensure_review_state(bridge_context.document).required_view_labels == (tools_render.TOP_OVERVIEW_LABEL,)
    from PySide6.QtWidgets import QApplication

    # A GUI-only singleton here prevents later editor widgets from being constructed.
    assert isinstance(QApplication.instance(), QApplication)


def test_later_comparison_requires_top_row_even_after_passing_review(session: BackgroundSession) -> None:
    session.call("record_review", {"rows": review_rows()})
    tools_render.commit_review(session.context, ToolResult("Compared", {
        "required_review_labels": [tools_render.TOP_OVERVIEW_LABEL]}))
    with pytest.raises(AgentToolError, match=r"whole playable area \(top\)"):
        tools_review.require_save_review(session.context, {})


def test_all_shipped_top_overviews_contain_playable_relief(stock_game: headless.Game) -> None:
    paths: list[str] = stock_game.data.list("DATA/ART/MAPS/_MP_LAND_*.TED")
    assert paths
    for path in paths:
        document: MapDocument = MapDocument.from_bytes(stock_game.data.read(path), persist_cache=False)
        xmin, xmax, ymin, ymax = views.review_bounds(document)
        target: tuple[float, float] = ((xmin + xmax) * tools_render.HALF_RATIO, (ymin + ymax) * tools_render.HALF_RATIO)
        camera: EditorCamera = CameraSpec("top", target, whole_playable_area=True).resolve(document, stock_game.data)
        heights: np.ndarray = document.to_model().heights
        assert camera.pitch_deg == views.TOP_PITCH_DEGREES
        for corner in product((xmin, xmax), (ymin, ymax), (float(heights.min()), float(heights.max()))):
            assert views.project_point(camera, corner, SIZE_PX) is not None, (path, corner)
        del document
