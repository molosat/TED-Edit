# Exercises the GC evidence tools with synthetic markers and captures.
"""Unit tests for minimap projection, check recording and reporting."""

import importlib.util
import sys
from pathlib import Path

import pytest
from PIL import Image

MODULE_PATH = Path(__file__).resolve().parents[1] / "tools" / "gc_ingame_evidence.py"
spec = importlib.util.spec_from_file_location("gc_ingame_evidence", MODULE_PATH)
assert spec is not None and spec.loader is not None
evidence = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = evidence
spec.loader.exec_module(evidence)

PLAYABLE_WORLD = ((240, 240), (3495, 3495))
MINIMAP_RECT_PX = (5, 10, 55, 50)


@pytest.fixture
def run_state() -> evidence.RunState:
    return evidence.RunState(
        ted_path="desert_m2.ted",
        planet="Tatooine",
        mod_folder="gc_test_mod",
        memo_ini_created=False,
        folder_snapshot={},
        profile_snapshot={},
        checks=[],
        recording="battle.mp4",
        finished=False,
    )


def test_project_corners() -> None:
    assert evidence.project_to_minimap(240, 3495, PLAYABLE_WORLD, MINIMAP_RECT_PX) == (5, 10)
    assert evidence.project_to_minimap(3495, 240, PLAYABLE_WORLD, MINIMAP_RECT_PX) == (55, 50)


def test_project_interpolates_within_the_minimap() -> None:
    x_world = 240 + 0.4 * 3255
    y_world = 3495 - 0.75 * 3255
    projected_px = evidence.project_to_minimap(x_world, y_world, PLAYABLE_WORLD, MINIMAP_RECT_PX)
    assert projected_px == pytest.approx((25, 40))


def test_record_check_replaces_same_id(run_state: evidence.RunState) -> None:
    first: evidence.RunState = evidence.record_check(run_state, "attacker_at_entry", "fail", "first.png", "First wave")
    second: evidence.RunState = evidence.record_check(first, "attacker_at_entry", "pass", "second.png", "Second wave")
    assert second.checks == [
        {"id": "attacker_at_entry", "verdict": "pass", "capture": "second.png", "note": "Second wave"},
    ]


def test_record_check_refuses_unknown(run_state: evidence.RunState) -> None:
    with pytest.raises(ValueError):
        evidence.record_check(run_state, "landing", "pass", "capture.png", "")
    with pytest.raises(ValueError):
        evidence.record_check(run_state, "attacker_at_entry", "maybe", "capture.png", "")


def test_report_lists_all_checks_in_order(tmp_path: Path, run_state: evidence.RunState) -> None:
    Image.new("RGB", (1, 1)).save(tmp_path / "battle.png")
    state: evidence.RunState = evidence.record_check(run_state, "ai_defends", "pass", "battle.png", "AI fought")
    report: str = evidence.render_report(state, tmp_path)
    check_rows: str = report.split("<tbody>", 1)[1].split("</tbody>", 1)[0]
    assert check_rows.count("<tr>") == len(evidence.CHECK_IDS) == 5
    assert evidence.CHECK_IDS == (
        "defenders_at_positions", "structures_on_slots", "attacker_at_entry", "reinforcements_at_points", "ai_defends",
    )
    check_positions: list[int] = [check_rows.index(check_id) for check_id in evidence.CHECK_IDS]
    assert check_positions == sorted(check_positions)
    assert report.count("not run") == 4
    assert "data:image/png;base64," in report
    assert 'href="battle.mp4"' in report
    assert state.ted_path in report
    assert state.planet in report


def test_overlay_has_scaled_size() -> None:
    capture: Image.Image = Image.new("RGB", (80, 60))
    markers: list[evidence.Marker] = [
        evidence.Marker("entry", 500, 600),
        evidence.Marker("reinforcement_point", 1200, 1300),
    ]
    overlay: Image.Image = evidence.draw_minimap_overlay(capture, markers, PLAYABLE_WORLD, MINIMAP_RECT_PX)
    assert overlay.size == (50 * 3 + evidence.LEGEND_WIDTH_PX, 40 * 3)
