"""The space marker kinds in the Gameplay panel and Check map, both shells
(Phase 8 M9 verification criteria, X9 and E12), and the classifier's single ownership of
the marker names."""
import os
import re
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")

from tededit import gameplay
from editing_helpers import app, fake_3d, make_window  # noqa: F401
from gameplay_helpers import catalogue, gameplay_map, record, space_catalogue, space_gameplay_map
from test_ui_check import run_check
from test_ui_gameplay import OBJECTS as LAND_OBJECTS, groups, show_panel
from test_ui_interface_switch import switch

ROOT = Path(__file__).resolve().parents[1]

FOC = (
    lambda: record(1, "Team_00_Base_Position_Marker", (-1500, -1500, 0), owner=0),
    lambda: record(2, "Team_00_Space_Station", (-1500, -1400, 0), owner=0),
    lambda: record(3, "Team_00_Spawn_Point_Marker", (-1400, -1500, 0), owner=0),
    lambda: record(4, "Team_01_Base_Position_Marker", (1500, 1500, 0), owner=1),
    lambda: record(5, "Team_01_Spawn_Point_Marker", (1400, 1500, 0), owner=1),
)

# The Phase 7 summary of test_ui_gameplay's land map, pinned from 449cdc0.
LAND_SUMMARY = ("Players (num_players): 2 · consecutive Team base markers: 2\n"
                "Starts: 2, Team familys: 1, Reinforcement points: 0, Build pads: 1, Capture points: 1")


@pytest.fixture(params=["legacy", "modern"])
def shell(request):
    return request.param


def open_map(window, app, document, shell, xml):
    window.show_document(document)
    window.template_provider.xml = xml
    window._refresh_templates()
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern")[0]
    return show_panel(window, app)


def test_panel_lists_space_kinds(make_window, app, shell):
    window = make_window()
    panel = open_map(window, app, space_gameplay_map([make() for make in FOC], num_players=2), shell,
                     space_catalogue())
    shown = groups(panel)
    assert list(shown) == ["Team 00 (3)", "Team 01 (2)"]
    assert [row[:3] for row in shown["Team 00 (3)"]] == [
        ("Start", "TEAM_00_BASE_POSITION_MARKER", "1"), ("Team family", "TEAM_00_SPACE_STATION", "2"),
        ("Spawn or entry point", "TEAM_00_SPAWN_POINT_MARKER", "3")]
    assert [row[0] for row in shown["Team 01 (2)"]] == ["Start", "Spawn or entry point"]
    header = panel.header.text()
    first, counts = header.split("\n")
    assert first == "Players (num_players): 2 · consecutive Team base markers: 2"
    # proper plurals on space ("ies"); the land text keeps Phase 7's.
    assert counts == ("Starts: 2, Spawn or entry points: 2, Defender setups: 0, Planet structure slots: 0, "
                      "Mining facilities: 0, Team families: 1, Build pads: 0, Capture points: 0")
    assert "Starts: 2" in counts and "Spawn or entry points: 2" in counts and "Reinforcement" not in counts
    assert gameplay.SPACE_REINFORCEMENT_NOTE in panel.notes.text()
    assert any(t.startswith("Team_01 has a base marker but no Team_01_Space_Station") for t in panel.warning_texts())
    # A land map's summary is Phase 7's, word for word.
    window.show_document(gameplay_map([make() for make in LAND_OBJECTS], num_players=2, path="land.ted"))
    window.template_provider.xml = catalogue()
    window._refresh_templates()
    app.processEvents()
    panel = show_panel(window, app)
    assert panel.header.text() == LAND_SUMMARY
    assert panel.notes.text() == ""


def test_check_map_c5_lists_space_warnings(make_window, app, shell):
    window = make_window()
    open_map(window, app, space_gameplay_map([make() for make in FOC], num_players=2), shell, space_catalogue())
    findings = run_check(window)
    (station,) = [f for f in findings if "Space_Station" in f.message]
    assert station.rule == "C5" and station.severity == "warning"
    assert station.message == "Team_01 has a base marker but no Team_01_Space_Station"
    assert station.confidence == gameplay.WARNING_CONFIDENCE["team-station"] == "OBSERVED"
    assert station.objectids == (4,)
    panel = window.shell.right_panel.check if window.shell.name == "modern" else window.check_dock.panel
    assert any(row[1] == "C5" and "Team_01_Space_Station" in row[2] for row in panel.finding_rows())


MARKER_LITERALS = ("Spawn_Point_Marker", "Attacker Entry Position", "Star_Base_1")


def test_classifier_is_the_only_name_matcher():
    """The single-owner guard: no module but gameplay.py spells the space
    marker names (any case), so every reader goes through classify."""
    pattern = re.compile("|".join(re.escape(literal) for literal in MARKER_LITERALS), re.IGNORECASE)
    package = ROOT / "tededit"
    found = sorted(str(path.relative_to(ROOT)).replace("\\", "/") for path in package.rglob("*")
                   if path.is_file() and path.suffix in (".py", ".json", ".txt", ".xml", ".md")
                   and pattern.search(path.read_text(encoding="utf-8", errors="replace")))
    assert found == ["tededit/gameplay.py"]


MIXED = (
    lambda: record(1, "Team_00_Base_Position_Marker", (-1500, -1500, 0), owner=0),
    lambda: record(2, "Skirmish_Rebel_Star_Base_1", (1500, 1500, 0), owner=1),
)


def test_balance_on_a_mixed_space_map_refuses_with_its_reason(make_window, app, shell):
    """the panel's Balance run on a space map holding a Team_NN
    base marker and a starbase gives the space refusal, never a failure, and
    balance.prepare (reached by any later caller) does not raise."""
    from tededit import balance
    window = make_window()
    panel = open_map(window, app, space_gameplay_map([make() for make in MIXED], num_players=1), shell,
                     space_catalogue())
    controller = window.controllers.gameplay
    button = panel.balance_buttons["gameplay.balance"]
    assert not button.isEnabled()
    controller.run_balance()
    app.processEvents()
    assert controller.balance_message == "The balance report needs a land map's passability grid"
    assert "failed" not in controller.balance_message
    inputs = balance.prepare(window.document, controller.provider, balance.DEFAULT_CLASS,
                             marker=controller.marker_report())
    assert [start[:2] for start in inputs.starts] == [(0, 1)]
