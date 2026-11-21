"""check_map's C2 on a bridge place_bridge recorded: judged by its deck against its abutments, not its object z against
the ground. Synthetic map from test_agent_bridge; no game."""
from __future__ import annotations

from test_agent_bridge import ARGUMENTS, bridge_context, model_data  # noqa: F401 (pytest fixtures)

from tededit import lint
from tededit.agent import AgentContext, run_tool
from tededit.document import MapDocument
from tededit.model import ObjectInfo

# Raising every vertex this far, more than C2's default tolerance, buries the deck in its abutments; lint only reads
# the plane, so the test edits it in place (an agent edit there would be refused for breaking the deck).
GROUND_RAISE_WORLD = 40


def _c2_findings(context: AgentContext) -> list[lint.Finding]:
    findings: list[lint.Finding] = lint.check_map(context.document, context.provider, rules=("C2",))
    assert not [finding for finding in findings if finding.message.startswith("Skipped")], findings
    return findings


def test_bridge_deck_is_not_buried(bridge_context: AgentContext) -> None:  # noqa: F811 (pytest fixture)
    document: MapDocument = bridge_context.document
    bridge_id: int = run_tool(bridge_context, "place_bridge", ARGUMENTS).data["bridge_id"]
    placed: ObjectInfo = document.object(bridge_id)
    assert placed.position[2] < lint.ground_heights(document, [placed.position[:2]])[0] - lint.BURIED_TOLERANCE
    assert not [finding for finding in _c2_findings(bridge_context) if bridge_id in finding.objectids]
    document.heights += GROUND_RAISE_WORLD
    buried: list[lint.Finding] = [finding for finding in _c2_findings(bridge_context)
                                  if bridge_id in finding.objectids]
    assert [finding.severity for finding in buried] == ["warning"]
    assert "below its abutments" in buried[0].message
