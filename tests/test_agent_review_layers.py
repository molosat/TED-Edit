"""Layer-scoped, evidence-backed review: low scores need a failing gate or a second view, repeated
verified defects mark the layer not at G4, and saves write a per-layer scorecard. Background sessions in tmp_path."""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

from tededit.agent import AgentToolError, ToolResult, tools_review
from tededit.agent.background import BackgroundSession, GameFolders
from tededit.agent.server import call_tool
from tededit.agent.sessions import SessionTable
from tededit.agent.tools_review import GateResult, remember_gates
from test_agent_review import LOW_SCORE, PASS_SCORE, session as session

KURTOSIS_GATE = GateResult("relief_blob_kurtosis", 11.4, "relief", "compare_to_census", False)
PASSING_PAINT_GATE = GateResult("texture_edge_contrast", 0.12, "paint", "compare_to_census", True)
MOUND_CENTRE_WORLD = [300.0, 300.0]
MOUND_RADIUS_WORLD = 120.0
MOUND_STRENGTH_WORLD = 10.0


def layered_row(score: int, defect: str, layer: str, label: str = "base 1",
                **evidence: object) -> dict[str, object]:
    return {"view_label": label, "reference_shows": "A dressed base clearing", "mine_shows": "A bare plate",
            "worst_defect": defect, "score": score, "layer": layer, **evidence}


def raise_mound(session: BackgroundSession) -> None:
    session.call("sculpt", {"op": "raise", "centre": MOUND_CENTRE_WORLD, "radius": MOUND_RADIUS_WORLD,
                            "strength": MOUND_STRENGTH_WORLD})


def _table(session: BackgroundSession) -> SessionTable:
    table: SessionTable = SessionTable(GameFolders)
    table.sessions[session.session_id] = session
    return table


def _save_as(session: BackgroundSession, target: Path) -> ToolResult:
    return call_tool(_table(session), "save_map_as", {"session": session.session_id, "path": str(target)})


def test_unverified_low_score_does_not_block_save(session: BackgroundSession, tmp_path: Path) -> None:
    # a 3/5 "bare base plate" with no failing metric stopped the run.
    recorded: ToolResult = session.call("record_review", {"rows": [layered_row(LOW_SCORE, "bare base plate", "dressing")]})
    assert recorded.data["rows"][0]["evidence"] == tools_review.EVIDENCE_UNVERIFIED
    target: Path = tmp_path / "desert.ted"
    saved: ToolResult = _save_as(session, target)
    scorecard_path: Path = Path(cast(str, saved.data["scorecard_path"]))
    assert scorecard_path == target.with_name(target.name + tools_review.SCORECARD_SUFFIX)
    written: dict[str, object] = json.loads(scorecard_path.read_text(encoding="utf-8"))
    assert [layer["layer"] for layer in written["layers"]] == list(tools_review.LAYER_NAMES)
    assert written["layers"] == saved.data["scorecard"]
    dressing: dict[str, object] = next(layer for layer in written["layers"] if layer["layer"] == "dressing")
    assert dressing["status"] == tools_review.STATUS_UNMEASURED


def test_verified_defect_blocks_g4_claim(session: BackgroundSession, tmp_path: Path) -> None:
    remember_gates(session.context.document, "compare_to_census", (KURTOSIS_GATE, PASSING_PAINT_GATE))
    row: dict[str, object] = layered_row(LOW_SCORE, "busy relief", "relief", "whole playable area (top)",
                                         gate_metric=KURTOSIS_GATE.metric, gate_value=KURTOSIS_GATE.value)
    first: ToolResult = session.call("record_review", {"rows": [row]})
    assert first.data["rows"][0]["evidence"] == tools_review.EVIDENCE_GATE
    with pytest.raises(AgentToolError, match=f"below {tools_review.MIN_SAVE_SCORE}"):
        _save_as(session, tmp_path / "refused.ted")
    # Smoothing a flat map changes nothing and records no edit, so a mound gives smooth_relief work to do.
    raise_mound(session)
    session.call("smooth_relief", {})
    # The same verified defect after a fixing edit: the layer is reported, not the run stopped.
    second: ToolResult = session.call("record_review", {"rows": [row]})
    assert second.data["layers_not_at_g4"] == {"relief": "busy relief"}
    saved: ToolResult = _save_as(session, tmp_path / "reported.ted")
    statuses: dict[str, str] = {layer["layer"]: layer["status"] for layer in saved.data["scorecard"]}
    assert statuses["relief"] == tools_review.STATUS_NOT_AT_G4
    assert statuses["paint"] == tools_review.STATUS_PASSED
    assert saved.data["is_at_g4"] is False


def test_failing_gate_alone_blocks_g4(session: BackgroundSession, tmp_path: Path) -> None:
    remember_gates(session.context.document, "compare_to_census", (KURTOSIS_GATE,))
    session.call("record_review", {"rows": [layered_row(PASS_SCORE, "none", "relief")]})
    saved: ToolResult = _save_as(session, tmp_path / "gated.ted")
    statuses: dict[str, str] = {layer["layer"]: layer["status"] for layer in saved.data["scorecard"]}
    assert statuses["relief"] == tools_review.STATUS_GATE_FAILING
    assert saved.data["is_at_g4"] is False


@pytest.mark.parametrize("evidence", [
    {"gate_metric": KURTOSIS_GATE.metric},
    {"gate_metric": KURTOSIS_GATE.metric, "gate_value": 3.0},
    {"gate_metric": PASSING_PAINT_GATE.metric, "gate_value": PASSING_PAINT_GATE.value},
    {"gate_metric": "playable_steep_share", "gate_value": 0.2},
    {"second_view": "base 1"},
    {"second_view": "missing view"},
])
def test_unsupported_evidence_stays_unverified(session: BackgroundSession, evidence: dict[str, object]) -> None:
    remember_gates(session.context.document, "compare_to_census", (KURTOSIS_GATE, PASSING_PAINT_GATE))
    result: ToolResult = session.call("record_review", {"rows": [layered_row(LOW_SCORE, "busy relief", "relief",
                                                                                **evidence)]})
    assert result.data["rows"][0]["evidence"] == tools_review.EVIDENCE_UNVERIFIED
    assert result.data["unverified_rows"][0]["view_label"] == "base 1"


def test_gate_on_another_layer_stays_unverified(session: BackgroundSession) -> None:
    remember_gates(session.context.document, "compare_to_census", (KURTOSIS_GATE,))
    row: dict[str, object] = layered_row(LOW_SCORE, "busy relief", "paint", gate_metric=KURTOSIS_GATE.metric,
                                         gate_value=KURTOSIS_GATE.value)
    result: ToolResult = session.call("record_review", {"rows": [row]})
    assert result.data["rows"][0]["evidence"] == tools_review.EVIDENCE_UNVERIFIED
    assert "relief" in result.data["unverified_rows"][0]["reason"]


def test_second_view_showing_the_same_defect_verifies(session: BackgroundSession) -> None:
    rows: list[dict[str, object]] = [
        layered_row(LOW_SCORE, "bare base plate", "dressing", "base 1", second_view="base 1 (game)"),
        layered_row(LOW_SCORE, "bare base plate", "dressing", "base 1 (game)", second_view="base 1")]
    result: ToolResult = session.call("record_review", {"rows": rows})
    assert [row["evidence"] for row in result.data["rows"]] == [tools_review.EVIDENCE_SECOND_VIEW] * 2


def test_unverified_repeats_never_mark_a_layer(session: BackgroundSession, tmp_path: Path) -> None:
    session.call("record_review", {"rows": [layered_row(LOW_SCORE, "busy relief", "relief")]})
    raise_mound(session)
    session.call("smooth_relief", {})
    second: ToolResult = session.call("record_review", {"rows": [layered_row(LOW_SCORE, "busy relief", "relief")]})
    assert second.data["layers_not_at_g4"] == {}
    assert _save_as(session, tmp_path / "saved.ted").data["is_at_g4"] is True


def test_layer_is_required_and_named(session: BackgroundSession) -> None:
    row: dict[str, object] = layered_row(PASS_SCORE, "none", "relief")
    del row["layer"]
    with pytest.raises(AgentToolError, match="layer"):
        session.call("record_review", {"rows": [row]})
    with pytest.raises(AgentToolError):
        session.call("record_review", {"rows": [layered_row(PASS_SCORE, "none", "terrain")]})


@pytest.mark.parametrize(("metric", "layer"), [
    ("rim_perimeter_coverage", "frame"), ("relief_blob_kurtosis", "relief"), ("tier_mesa_count", "relief"),
    ("playable_steep_share", "relief"), ("pond_count_per_km2", "water"), ("water_bed_share", "water"),
    ("route_junctions_per_km", "routes"), ("texture_edge_contrast", "paint"), ("paint_slot_count", "paint"),
    ("object_clustering_ratio", "dressing"), ("landmark_count", "set_pieces"),
    ("urban_modules_per_district_hectare", "set_pieces"), ("gameplay_capture_point", "gameplay"),
])
def test_census_metrics_belong_to_layers(metric: str, layer: str) -> None:
    assert tools_review.classify_metric_layer(metric) == layer


def test_census_comparison_becomes_gates() -> None:
    comparison: dict[str, object] = {
        "metrics": {"relief_blob_kurtosis": {"value": 11.4}, "texture_edge_contrast": {"value": 0.12}},
        "far_outside_iqr": [{"metric": "relief_blob_kurtosis"}, {"metric": "gameplay_capture_point"}],
        "gameplay_completeness": {"requirements": [{"category": "capture_point", "count": 0}]}}
    gates: tuple[GateResult, ...] = tools_review.read_census_gates(comparison)
    assert set(gates) == {KURTOSIS_GATE, PASSING_PAINT_GATE,
                          GateResult("gameplay_capture_point", 0.0, "gameplay", "compare_to_census", False)}
