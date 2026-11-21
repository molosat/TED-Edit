"""check_map gates judged like the guidance: a rule the planet reference raises as often per object
passes, and the stale-lighting rule is read after the save's bake. Background sessions save into tmp_path."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from editing_helpers import object_map
from test_agent_review import session as session
from test_agent_review_layers import _table, raise_mound

from tededit.agent import ToolResult, tools_review
from tededit.agent.background import BackgroundSession
from tededit.agent.server import call_tool
from tededit.agent.tools_review import (CHECK_GATE_SOURCE, LIGHTING_STALE_RULE, GateResult, ReferenceCheckCounts,
                                        ensure_review_state, remember_gates)
from tededit.document import MapDocument

BURIED_RULE = "C2"
SEATS_RULE = "C5"
REFERENCE_MAP = "DATA/ART/MAPS/_MP_LAND_TEST.TED"
# object_map's 6 objects against a 12-object reference raising C2 four times: up to 2 allowed here.
MAP_OBJECT_COUNT = 6
REFERENCE_OBJECT_COUNT = 12
REFERENCE_BURIED_COUNT = 4
ALLOWED_BURIED_COUNT = 2
UNREVIEWED_REASON = "gate test"
REFERENCE_PERIMETER_WORLD = 20000.0


def _buried_gate(count: int) -> GateResult:
    return GateResult(BURIED_RULE, float(count), tools_review.CHECK_RULE_LAYERS[BURIED_RULE], CHECK_GATE_SOURCE,
                      count == 0)


def _remember_reference(document: MapDocument) -> None:
    state: tools_review.ReviewState = ensure_review_state(document)
    state.has_read_reference_checks = True
    state.reference_checks = ReferenceCheckCounts(REFERENCE_MAP, REFERENCE_OBJECT_COUNT,
                                                  {BURIED_RULE: REFERENCE_BURIED_COUNT}, REFERENCE_PERIMETER_WORLD, ())


def _dressing_status(document: MapDocument) -> str:
    return next(card.status for card in tools_review.build_scorecard(document) if card.layer == "dressing")


def test_check_gate_passes_warning_the_reference_raises() -> None:
    document: MapDocument = object_map(count=MAP_OBJECT_COUNT)
    remember_gates(document, CHECK_GATE_SOURCE, (_buried_gate(ALLOWED_BURIED_COUNT),))
    assert _dressing_status(document) == tools_review.STATUS_GATE_FAILING
    _remember_reference(document)
    [judged] = tools_review.list_judged_gates(document)
    assert judged.is_passing and judged.reference_limit == ALLOWED_BURIED_COUNT
    assert _dressing_status(document) == tools_review.STATUS_PASSED
    remember_gates(document, CHECK_GATE_SOURCE, (_buried_gate(ALLOWED_BURIED_COUNT + 1),))
    assert _dressing_status(document) == tools_review.STATUS_GATE_FAILING


def test_whole_map_rule_is_judged_by_raw_count() -> None:
    # Endor raises C5 once over 1,514 objects; a smaller map raising it once still matches it.
    references: ReferenceCheckCounts = ReferenceCheckCounts(REFERENCE_MAP, REFERENCE_OBJECT_COUNT, {SEATS_RULE: 1},
                                                            REFERENCE_PERIMETER_WORLD, ())
    seats_gate: GateResult = GateResult(SEATS_RULE, 1.0, tools_review.CHECK_RULE_LAYERS[SEATS_RULE],
                                        CHECK_GATE_SOURCE, False)
    document: MapDocument = object_map(count=MAP_OBJECT_COUNT)
    judged: GateResult = tools_review.judge_check_gate(seats_gate, references, document)
    assert judged.is_passing and judged.reference_limit == 1
    assert not tools_review.judge_check_gate(replace(seats_gate, value=2.0), references, document).is_passing


def test_reference_counts_are_read_once_without_a_game(session: BackgroundSession) -> None:
    session.call("record_review", {"rows": [{"view_label": "base 1", "reference_shows": "A clearing",
                                             "mine_shows": "A clearing", "worst_defect": "none", "score": 4,
                                             "layer": "dressing"}]})
    state: tools_review.ReviewState = ensure_review_state(session.context.document)
    assert state.has_read_reference_checks and state.reference_checks is None


def _saved_lighting_gate(saved: ToolResult) -> dict[str, object]:
    look: dict[str, object] = next(layer for layer in saved.data["scorecard"] if layer["layer"] == "look")
    return next(gate for gate in look["gates"] if gate["metric"] == LIGHTING_STALE_RULE)


def test_stale_lighting_gate_reads_after_bake(session: BackgroundSession, tmp_path: Path) -> None:
    raise_mound(session)
    session.call("check_map", {})
    assert not next(gate for gate in ensure_review_state(session.context.document).gates[CHECK_GATE_SOURCE]
                    if gate.metric == LIGHTING_STALE_RULE).is_passing
    session.context.save_options.recompute_lighting = True
    baked: ToolResult = _save_as_unreviewed(session, tmp_path / "baked.ted")
    assert _saved_lighting_gate(baked)["is_passing"] is True
    session.context.save_options.recompute_lighting = False
    raise_mound(session)
    unbaked: ToolResult = _save_as_unreviewed(session, tmp_path / "unbaked.ted")
    assert _saved_lighting_gate(unbaked)["is_passing"] is False


def _save_as_unreviewed(session: BackgroundSession, target: Path) -> ToolResult:
    return call_tool(_table(session), "save_map_as", {"session": session.session_id, "path": str(target),
                                                      "unreviewed_reason": UNREVIEWED_REASON})
