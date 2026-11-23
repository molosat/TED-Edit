"""Offscreen tests for the journeys run report (tests/journeys/report.py) and approval
(tests/journeys/approval.py). Run and baseline folders are tiny synthetic ones under tmp_path,
so the real %LOCALAPPDATA% baseline is never touched."""

from __future__ import annotations

import sys

import pytest

if sys.platform != "win32":
    pytest.skip("Windows only: real input, job objects and the registry", allow_module_level=True)

import json
import logging
import re
import subprocess
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtGui import QColor, QImage

from tests.journeys import __main__ as journeys_main
from tests.journeys import report, run_origin
from tests.journeys.approval import (
    APPROVED_FILE_NAME,
    ApprovalRefused,
    approve_pass,
    choose_pass_folder,
)
from tests.journeys.report import (
    NO_BASELINE_TEXT,
    NO_STEPS_TEXT,
    NOT_COMPARABLE_TEXT,
    RunComparison,
    build_report,
    compare_run,
)
from tests.journeys.run_origin import (
    COMMIT_SOURCE_APPROVE_TIME,
    COMMIT_SOURCE_RUN_START,
    RUN_ORIGIN_FILE_NAME,
    RunOrigin,
    find_run_origin,
    write_run_origin,
)
from tests.journeys.run_record import (
    VERDICT_FAILED,
    VERDICT_OK,
    JourneyRecord,
    StepRecord,
    write_journey_record,
)
from tests.journeys.stills import REGIONS_FILE_SUFFIX
from tests.journeys.video import VIDEO_FILE_NAME

STILL_INDEX_DIGITS = 3
STILL_WIDTH_PX = 64
STILL_HEIGHT_PX = 32
MENU_BAR_HEIGHT_PX = 8
# Two of the Modern regions are enough to tell where a change is.
TEST_REGIONS: dict[str, list[int]] = {
    "menu_bar": [0, 0, STILL_WIDTH_PX, MENU_BAR_HEIGHT_PX],
    "viewport": [0, MENU_BAR_HEIGHT_PX, STILL_WIDTH_PX, STILL_HEIGHT_PX - MENU_BAR_HEIGHT_PX],
}
BACKGROUND_COLOUR = QColor(40, 40, 40)
CHANGE_COLOUR = QColor(220, 30, 30)
# A changed square inside the viewport region, far over the tolerance.
CHANGE_RECT_PX: tuple[int, int, int, int] = (10, 12, 6, 6)
GAME_HASH = "game-a"
OTHER_GAME_HASH = "game-b"
STEP_DURATION_MS = 1000.0
SLOW_STEP_DURATION_MS = 1600.0
# 40% slower: under report.SLOWDOWN_FLAG_PERCENT, so not flagged.
UNFLAGGED_STEP_DURATION_MS = 1400.0
REPORT_COMMIT = "0123456789abcdef0123456789abcdef01234567"
REPORT_ORIGIN = RunOrigin(REPORT_COMMIT, is_dirty=False, started_utc="2026-11-23T12:00:00+00:00",
                          commit_source=COMMIT_SOURCE_RUN_START)
HEAD_AT_APPROVE_COMMIT = "fedcba9876543210fedcba9876543210fedcba98"
CHANGE_GROUP_MARKER = 'class="change-group"'


@dataclass
class StepSpec:
    name: str
    is_changed: bool = False
    duration_ms: float = STEP_DURATION_MS
    verdict: str = VERDICT_OK
    message: str = ""


def write_still(path: Path, is_changed: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = QImage(STILL_WIDTH_PX, STILL_HEIGHT_PX, QImage.Format.Format_ARGB32)
    image.fill(BACKGROUND_COLOUR)
    if is_changed:
        x, y, width, height = CHANGE_RECT_PX
        for pixel_y in range(y, y + height):
            for pixel_x in range(x, x + width):
                image.setPixelColor(pixel_x, pixel_y, CHANGE_COLOUR)
    assert image.save(str(path))
    path.with_suffix(REGIONS_FILE_SUFFIX).write_text(json.dumps(TEST_REGIONS), encoding="utf-8")


def write_journey(folder: Path, specs: list[StepSpec], verdict: str = VERDICT_OK, inputs_hash: str = GAME_HASH,
                  message: str = "") -> JourneyRecord:
    """A journey folder as the supervisor leaves it: stills, regions, a video and journey.json."""
    folder.mkdir(parents=True)
    steps: list[StepRecord] = []
    for index, spec in enumerate(specs):
        still: Path = folder / "stills" / f"{index:0{STILL_INDEX_DIGITS}d}.png"
        write_still(still, spec.is_changed)
        steps.append(StepRecord(index=index, name=spec.name, coverage_ids=(f"test.{index}",), still_png=still,
                                real_frame_png=None, state={}, duration_ms=spec.duration_ms, verdict=spec.verdict,
                                message=spec.message))
    video: Path = folder / VIDEO_FILE_NAME
    video.write_bytes(b"not really a video")
    record = JourneyRecord(journey_id="j01", steps=steps, video=video, verdict=verdict,
                           game_inputs_hash=inputs_hash, message=message)
    write_journey_record(record, folder)
    return record


def approve_baseline(tmp_path: Path, specs: list[StepSpec], inputs_hash: str = GAME_HASH) -> Path:
    """An approved baseline root holding j01 made from ``specs``."""
    approved_run: Path = tmp_path / "approved_run"
    write_journey(approved_run / "j01", specs, inputs_hash=inputs_hash)
    baseline_root: Path = tmp_path / "baseline"
    approve_pass(approved_run / "j01", baseline_root, REPORT_ORIGIN)
    return baseline_root


def read_report(report_path: Path) -> str:
    return report_path.read_text(encoding="utf-8")


def test_report_without_baseline(tmp_path: Path) -> None:
    run_folder: Path = tmp_path / "run"
    write_journey(run_folder / "j01", [StepSpec("New map"), StepSpec("Paint")])

    report_html: str = read_report(build_report(run_folder, tmp_path / "baseline"))

    assert NO_BASELINE_TEXT in report_html
    assert CHANGE_GROUP_MARKER not in report_html
    assert "Paint" in report_html
    assert 'src="j01/stills/000.png"' in report_html


def test_report_lists_hard_failures_first(tmp_path: Path) -> None:
    run_folder: Path = tmp_path / "run"
    write_journey(run_folder / "j01", [StepSpec("New map"), StepSpec("Paint", verdict=VERDICT_FAILED,
                                                                       message="brush did not paint")],
                  verdict=VERDICT_FAILED, message="step 1 (Paint): brush did not paint")

    report_html: str = read_report(build_report(run_folder, tmp_path / "baseline"))

    hard_failures_at: int = report_html.index('id="hard-failures"')
    assert hard_failures_at < report_html.index('id="change-groups"') < report_html.index('id="steps"')
    assert hard_failures_at < report_html.index("brush did not paint") < report_html.index('id="change-groups"')


def test_ok_journey_with_a_message_is_a_hard_failure(tmp_path: Path) -> None:
    run_folder: Path = tmp_path / "run"
    write_journey(run_folder / "j01", [StepSpec("New map")], verdict=VERDICT_OK,
                  message="the editor did not exit after the journey ended")

    report_html: str = read_report(build_report(run_folder, tmp_path / "baseline"))

    hard_failures_at: int = report_html.index('id="hard-failures"')
    message_at: int = report_html.index("did not exit after the journey ended")
    assert hard_failures_at < message_at < report_html.index('id="change-groups"')


def test_changed_steps_grouped_with_overlay(tmp_path: Path) -> None:
    baseline_root: Path = approve_baseline(tmp_path, [StepSpec("New map"), StepSpec("Paint"), StepSpec("Undo")])
    run_folder: Path = tmp_path / "run"
    write_journey(run_folder / "j01", [StepSpec("New map"), StepSpec("Paint", is_changed=True),
                                       StepSpec("Undo", is_changed=True)])

    run: RunComparison = compare_run(run_folder, baseline_root)
    report_html: str = read_report(build_report(run_folder, baseline_root))

    [journey] = run.journeys
    [group] = journey.change_groups
    assert (group.region, group.step_indices) == ("viewport", [1, 2])
    overlay: QImage = QImage(str(journey.overlays[1]))
    assert overlay.pixelColor(CHANGE_RECT_PX[0], CHANGE_RECT_PX[1]) != CHANGE_COLOUR
    assert overlay.pixelColor(0, 0) == BACKGROUND_COLOUR
    assert report_html.count(CHANGE_GROUP_MARKER) == 1
    assert 'src="overlays/j01-001.png"' in report_html
    assert 'src="../baseline/j01/stills/001.png"' in report_html


def test_structural_change_listed_not_diffed(tmp_path: Path) -> None:
    baseline_root: Path = approve_baseline(tmp_path, [StepSpec("New map"), StepSpec("Paint")])
    run_folder: Path = tmp_path / "run"
    write_journey(run_folder / "j01", [StepSpec("New map"), StepSpec("Erase", is_changed=True),
                                       StepSpec("Save", is_changed=True)])

    [journey] = compare_run(run_folder, baseline_root).journeys

    assert journey.change_groups == []
    assert journey.structural_changes == [
        "step 1 is 'Erase'; in the baseline it is 'Paint'",
        "step 2 (Save) is new: the baseline has no step 2",
    ]


def test_run_with_no_steps_says_so_once_instead_of_listing_every_baseline_step(tmp_path: Path) -> None:
    baseline_root: Path = approve_baseline(tmp_path, [StepSpec("New map"), StepSpec("Paint")])
    run_folder: Path = tmp_path / "run"
    write_journey(run_folder / "j01", [], verdict=VERDICT_FAILED, message="setup: the window was not ready")

    [journey] = compare_run(run_folder, baseline_root).journeys
    report_html: str = read_report(build_report(run_folder, baseline_root))

    assert journey.not_compared_reason == NO_STEPS_TEXT
    assert journey.structural_changes == []
    change_groups_html: str = report_html[report_html.index('id="change-groups"'):report_html.index('id="steps"')]
    assert change_groups_html.count(NO_STEPS_TEXT) == 1
    assert "is missing" not in report_html


def test_game_hash_change_not_comparable(tmp_path: Path) -> None:
    baseline_root: Path = approve_baseline(tmp_path, [StepSpec("New map")], inputs_hash=OTHER_GAME_HASH)
    run_folder: Path = tmp_path / "run"
    write_journey(run_folder / "j01", [StepSpec("New map", is_changed=True)])

    report_html: str = read_report(build_report(run_folder, baseline_root))

    assert NOT_COMPARABLE_TEXT in report_html
    assert CHANGE_GROUP_MARKER not in report_html
    assert 'src="j01/stills/000.png"' in report_html
    assert f'<video controls preload="metadata" src="j01/{VIDEO_FILE_NAME}">' in report_html
    assert f'src="../baseline/j01/{VIDEO_FILE_NAME}"' in report_html


def test_slow_step_flagged(tmp_path: Path) -> None:
    baseline_root: Path = approve_baseline(tmp_path, [StepSpec("New map"), StepSpec("Paint")])
    run_folder: Path = tmp_path / "run"
    write_journey(run_folder / "j01", [StepSpec("New map", duration_ms=UNFLAGGED_STEP_DURATION_MS),
                                       StepSpec("Paint", duration_ms=SLOW_STEP_DURATION_MS)])

    report_html: str = read_report(build_report(run_folder, baseline_root))

    durations_html: str = report_html[report_html.index('id="durations"'):]
    assert durations_html.count('class="slow"') == 1
    assert re.search(r"1\. Paint</td>.*?slower: \+60%", durations_html)


def test_approve_records_commit_and_replaces_baseline(tmp_path: Path) -> None:
    baseline_root: Path = approve_baseline(tmp_path, [StepSpec("New map"), StepSpec("Paint")])
    stale_file: Path = baseline_root / "j01" / "stills" / "001.png"
    run_folder: Path = tmp_path / "run"
    write_journey(run_folder / "j01-r01", [StepSpec("New map", verdict=VERDICT_FAILED)], verdict=VERDICT_FAILED)
    write_journey(run_folder / "j01-r02", [StepSpec("New map")])

    with pytest.raises(ApprovalRefused, match="verdict is failed"):
        choose_pass_folder(run_folder, "j01", pass_number=1)
    chosen: Path = choose_pass_folder(run_folder, "j01", pass_number=None)
    baseline_folder: Path = approve_pass(chosen, baseline_root, REPORT_ORIGIN)

    assert chosen.name == "j01-r02"
    approval: dict[str, object] = json.loads((baseline_folder / APPROVED_FILE_NAME).read_text(encoding="utf-8"))
    assert approval["commit"] == REPORT_COMMIT
    assert approval["run_folder"] == str(run_folder)
    assert approval["pass_folder"] == "j01-r02"
    assert not stale_file.exists()
    assert sorted(path.name for path in baseline_root.iterdir()) == ["j01"]
    assert (baseline_folder / "stills" / "000.png").is_file()
    assert (baseline_folder / "stills" / f"000{REGIONS_FILE_SUFFIX}").is_file()
    assert (baseline_folder / VIDEO_FILE_NAME).is_file()


def test_approve_takes_the_commit_the_run_started_at(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_origin, "read_git_commit", lambda repository: HEAD_AT_APPROVE_COMMIT)
    monkeypatch.setattr(run_origin, "is_work_tree_dirty", lambda repository: False)
    run_folder: Path = tmp_path / "run"
    write_journey(run_folder / "j01", [StepSpec("New map")])
    run_entry: dict[str, object] = {"commit": REPORT_COMMIT, "dirty": True, "started_utc": REPORT_ORIGIN.started_utc}
    (run_folder / RUN_ORIGIN_FILE_NAME).write_text(json.dumps(run_entry), encoding="utf-8")

    baseline_folder: Path = approve_pass(run_folder / "j01", tmp_path / "baseline", find_run_origin(run_folder))

    approval: dict[str, object] = json.loads((baseline_folder / APPROVED_FILE_NAME).read_text(encoding="utf-8"))
    assert approval["commit"] == REPORT_COMMIT, "the run's commit, not HEAD when approving"
    assert approval["dirty"] is True
    assert approval["commit_source"] == COMMIT_SOURCE_RUN_START


def test_approve_of_a_run_without_run_json_says_the_commit_is_approve_time_head(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_origin, "read_git_commit", lambda repository: HEAD_AT_APPROVE_COMMIT)
    monkeypatch.setattr(run_origin, "is_work_tree_dirty", lambda repository: False)
    run_folder: Path = tmp_path / "run"
    write_journey(run_folder / "j01", [StepSpec("New map")])

    baseline_folder: Path = approve_pass(run_folder / "j01", tmp_path / "baseline", find_run_origin(run_folder))

    approval: dict[str, object] = json.loads((baseline_folder / APPROVED_FILE_NAME).read_text(encoding="utf-8"))
    assert approval["commit"] == HEAD_AT_APPROVE_COMMIT
    assert approval["commit_source"] == COMMIT_SOURCE_APPROVE_TIME


def git_in(repository: Path, *git_arguments: str) -> str:
    identity: list[str] = ["-c", "user.name=journeys test", "-c", "user.email=journeys@test.invalid"]
    return subprocess.run(["git", "-C", str(repository), *identity, *git_arguments], capture_output=True, text=True,
                          check=True).stdout.strip()


def test_run_origin_records_head_and_the_dirty_flag(tmp_path: Path) -> None:
    repository: Path = tmp_path / "repository"
    repository.mkdir()
    git_in(repository, "init", "-q")
    (repository / "tracked.txt").write_text("one", encoding="utf-8")
    git_in(repository, "add", "tracked.txt")
    git_in(repository, "commit", "-q", "-m", "first")
    clean_run: Path = tmp_path / "clean_run"
    clean_run.mkdir()
    dirty_run: Path = tmp_path / "dirty_run"
    dirty_run.mkdir()

    write_run_origin(clean_run, repository)
    (repository / "tracked.txt").write_text("two", encoding="utf-8")
    write_run_origin(dirty_run, repository)

    clean_origin: RunOrigin = find_run_origin(clean_run, repository)
    assert clean_origin.commit == git_in(repository, "rev-parse", "HEAD")
    assert not clean_origin.is_dirty and clean_origin.started_utc
    assert find_run_origin(dirty_run, repository).is_dirty


def test_missing_regions_file_is_structural(tmp_path: Path) -> None:
    baseline_root: Path = approve_baseline(tmp_path, [StepSpec("New map")])
    run_folder: Path = tmp_path / "run"
    write_journey(run_folder / "j01", [StepSpec("New map", is_changed=True)])
    (run_folder / "j01" / "stills" / f"000{REGIONS_FILE_SUFFIX}").unlink()

    [journey] = compare_run(run_folder, baseline_root).journeys

    assert journey.change_groups == []
    assert journey.structural_changes == [f"step 0 (New map) has no {REGIONS_FILE_SUFFIX}, so no region compares"]


def test_zero_baseline_duration_has_no_percent(tmp_path: Path) -> None:
    baseline_root: Path = approve_baseline(tmp_path, [StepSpec("New map", duration_ms=0.0)])
    run_folder: Path = tmp_path / "run"
    write_journey(run_folder / "j01", [StepSpec("New map")])

    report_html: str = read_report(build_report(run_folder, baseline_root))

    assert "%</td>" not in report_html[report_html.index('id="durations"'):]


def test_baseline_without_approved_json_reads_as_none(tmp_path: Path) -> None:
    baseline_root: Path = approve_baseline(tmp_path, [StepSpec("New map")])
    (baseline_root / "j01" / APPROVED_FILE_NAME).unlink()
    run_folder: Path = tmp_path / "run"
    write_journey(run_folder / "j01", [StepSpec("New map", is_changed=True)])

    assert NO_BASELINE_TEXT in read_report(build_report(run_folder, baseline_root))


RUN_NAME = "20261123T120000Z"


@pytest.fixture
def journeys_run_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Points %LOCALAPPDATA% and %TEMP% into tmp_path; a recorded run folder in that runs root."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("TEMP", str(tmp_path / "temp"))
    run_folder: Path = journeys_main.runs_root() / RUN_NAME
    write_journey(run_folder / "j01", [StepSpec("New map")])
    return run_folder


def list_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file())


@pytest.mark.parametrize("argument", [".", "..", "drive root", "timestamp outside the runs root"])
@pytest.mark.parametrize("command", ["report", "approve"])
def test_non_run_folder_argument_exits_2(command: str, argument: str, journeys_run_folder: Path, tmp_path: Path,
                                         monkeypatch: pytest.MonkeyPatch,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    outside_run: Path = tmp_path / "elsewhere" / RUN_NAME
    write_journey(outside_run / "j01", [StepSpec("New map")])
    arguments: dict[str, str] = {".": ".", "..": "..", "drive root": tmp_path.anchor,
                                 "timestamp outside the runs root": str(outside_run)}
    # "." is the runs root and ".." the journeys folder: neither is a run folder.
    monkeypatch.chdir(journeys_run_folder.parent)
    files_before: list[Path] = list_files(tmp_path)

    exit_code: int = journeys_main.main([command, arguments[argument]])

    assert exit_code == journeys_main.EXIT_BAD_ARGUMENT
    assert "is not a run folder" in capsys.readouterr().err
    assert list_files(tmp_path) == files_before


def test_run_prints_folder_last_when_report_fails(journeys_run_folder: Path, monkeypatch: pytest.MonkeyPatch,
                                                  capsys: pytest.CaptureFixture[str],
                                                  caplog: pytest.LogCaptureFixture) -> None:
    def failing_report(run_folder: Path) -> int:
        raise RuntimeError("report broke")

    monkeypatch.setattr(journeys_main, "remove_stale_own_lock", lambda: None)
    monkeypatch.setattr(journeys_main, "check_preflight", list)
    monkeypatch.setattr(journeys_main, "held_machine_lock", nullcontext)
    monkeypatch.setattr(journeys_main, "display_kept_awake", nullcontext)
    monkeypatch.setattr(journeys_main, "run_journeys_under_lock",
                        lambda journey_ids, repeat: (journeys_run_folder, [VERDICT_OK]))
    monkeypatch.setattr(journeys_main, "report_run", failing_report)

    with caplog.at_level(logging.ERROR):
        exit_code: int = journeys_main.run_journeys(["j01"], repeat=1)

    assert exit_code == journeys_main.EXIT_OK
    assert capsys.readouterr().out.splitlines()[-1] == str(journeys_run_folder)
    assert "report broke" in caplog.text
