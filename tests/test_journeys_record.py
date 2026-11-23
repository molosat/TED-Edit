"""Offscreen unit tests for the journey data layer: run records and their JSON round trip,
per-region still comparison and grouping of identical changes (tests/journeys/run_record.py,
tests/journeys/compare_regions.py). No editor window, real input or game data."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRect
from PySide6.QtGui import QColor, QImage, QPainter

from tests.journeys.compare_regions import (
    compare_step_regions,
    difference_mask,
    find_changed_regions,
    group_changes,
)
from tests.journeys.run_record import (
    JOURNEY_FILE_NAME,
    VERDICT_ENVIRONMENT,
    VERDICT_FAILED,
    VERDICT_OK,
    JourneyRecord,
    StepRecord,
    read_journey_record,
    write_journey_record,
)

STILL_WIDTH_PX = 1600
STILL_HEIGHT_PX = 900
BACKGROUND_COLOR = QColor("#252d32")
CHANGE_COLOR = QColor("#e0e0e0")
# Modern at 1600x900, measured in the M0 spikes (docs/testing/journeys-spikes.md).
SPIKE_REGIONS: dict[str, QRect] = {
    "menu_bar": QRect(0, 0, 1600, 26),
    "context_bar": QRect(0, 26, 1600, 72),
    "left_rail": QRect(0, 98, 56, 582),
    "viewport": QRect(58, 100, 1237, 576),
    "right_panel": QRect(1304, 98, 296, 582),
    "bottom_panel": QRect(0, 680, 1600, 196),
    "status": QRect(0, 876, 1600, 24),
}
# A word-sized patch inside the context bar, and a larger one inside the viewport.
TOOLBAR_WORD_RECT = QRect(400, 40, 60, 14)
VIEWPORT_CHANGE_RECT = QRect(300, 200, 200, 120)
STATUS_WORD_RECT = QRect(20, 880, 60, 14)
MENU_WORD_RECT = QRect(700, 8, 40, 12)


def blank_still() -> QImage:
    image = QImage(STILL_WIDTH_PX, STILL_HEIGHT_PX, QImage.Format.Format_RGBA8888)
    image.fill(BACKGROUND_COLOR)
    return image


def still_with_patch(patch_rect: QRect) -> QImage:
    image = blank_still()
    painter = QPainter(image)
    painter.fillRect(patch_rect, CHANGE_COLOR)
    painter.end()
    return image


def save_still(image: QImage, path: Path) -> Path:
    assert image.save(str(path), "PNG"), f"could not save {path}"
    return path


def region_mask(actual: QImage, baseline: QImage, region_name: str) -> np.ndarray:
    rect = SPIKE_REGIONS[region_name]
    return difference_mask(actual.copy(rect), baseline.copy(rect))


def sample_record(folder: Path) -> JourneyRecord:
    steps: list[StepRecord] = [
        StepRecord(
            index=1,
            name="open the New Map dialog",
            coverage_ids=("file.new",),
            still_png=folder / "step_01.png",
            real_frame_png=folder / "step_01_frame.png",
            state={"document": None, "dialog_open": True, "sizes": [33, 65]},
            duration_ms=812.5,
            verdict=VERDICT_OK,
            message="",
        ),
        StepRecord(
            index=2,
            name="raise terrain",
            coverage_ids=("tool.height", "height.raise"),
            still_png=folder / "step_02.png",
            real_frame_png=None,
            state={"dirty": True, "peak_height": 12.0},
            duration_ms=2040.0,
            verdict=VERDICT_FAILED,
            message="no stroke landed",
        ),
        StepRecord(
            index=3,
            name="save",
            coverage_ids=(),
            still_png=folder / "step_03.png",
            real_frame_png=None,
            state={},
            duration_ms=0.0,
            verdict=VERDICT_ENVIRONMENT,
            message="window lost the foreground",
        ),
    ]
    return JourneyRecord(
        journey_id="j01_first_land_map",
        steps=steps,
        video=folder / "journey.mp4",
        verdict=VERDICT_FAILED,
        game_inputs_hash="abc123",
    )


def test_record_round_trip(tmp_path: Path) -> None:
    record = sample_record(tmp_path)
    written = write_journey_record(record, tmp_path)
    assert written == tmp_path / JOURNEY_FILE_NAME
    assert read_journey_record(tmp_path) == record
    # Paths are stored relative to the journey folder, never absolute.
    assert str(tmp_path) not in written.read_text(encoding="utf-8")
    assert json.loads(written.read_text(encoding="utf-8"))["steps"][0]["still_png"] == "step_01.png"


def test_record_written_before_message_and_timing_still_reads(tmp_path: Path) -> None:
    write_journey_record(sample_record(tmp_path), tmp_path)
    journey_path: Path = tmp_path / JOURNEY_FILE_NAME
    journey_entry: dict[str, object] = json.loads(journey_path.read_text(encoding="utf-8"))
    del journey_entry["message"]
    for step_entry in journey_entry["steps"]:
        del step_entry["started_unix_seconds"], step_entry["not_footage"]
    journey_path.write_text(json.dumps(journey_entry), encoding="utf-8")
    record: JourneyRecord = read_journey_record(tmp_path)
    assert record.message == ""
    assert all(step.started_unix_seconds == 0.0 and not step.not_footage for step in record.steps)


def test_record_follows_a_moved_folder(tmp_path: Path) -> None:
    run_folder = tmp_path / "run"
    run_folder.mkdir()
    write_journey_record(sample_record(run_folder), run_folder)
    baseline_folder = tmp_path / "baseline"
    shutil.copytree(run_folder, baseline_folder)
    assert read_journey_record(baseline_folder) == sample_record(baseline_folder)


def test_identical_stills_have_no_changed_regions(tmp_path: Path) -> None:
    actual = save_still(blank_still(), tmp_path / "actual.png")
    baseline = save_still(blank_still(), tmp_path / "baseline.png")
    fractions = compare_step_regions(actual, baseline, SPIKE_REGIONS)
    assert set(fractions) == set(SPIKE_REGIONS)
    assert all(fraction == 0.0 for fraction in fractions.values())
    assert find_changed_regions(fractions) == []


def test_changed_viewport_only_flags_viewport(tmp_path: Path) -> None:
    actual = save_still(still_with_patch(VIEWPORT_CHANGE_RECT), tmp_path / "actual.png")
    baseline = save_still(blank_still(), tmp_path / "baseline.png")
    fractions = compare_step_regions(actual, baseline, SPIKE_REGIONS)
    assert find_changed_regions(fractions) == ["viewport"]
    assert fractions["viewport"] > 0.0


def test_a_word_in_the_menu_bar_is_flagged(tmp_path: Path) -> None:
    # The spikes tightened max_fraction because one word is about 0.4% of the menu bar.
    actual = save_still(still_with_patch(MENU_WORD_RECT), tmp_path / "actual.png")
    baseline = save_still(blank_still(), tmp_path / "baseline.png")
    assert find_changed_regions(compare_step_regions(actual, baseline, SPIKE_REGIONS)) == ["menu_bar"]


def test_same_change_across_steps_is_one_group() -> None:
    baseline = blank_still()
    toolbar_changed = still_with_patch(TOOLBAR_WORD_RECT)
    status_changed = still_with_patch(STATUS_WORD_RECT)
    changes: list[tuple[int, str, np.ndarray]] = [
        (2, "context_bar", region_mask(toolbar_changed, baseline, "context_bar")),
        (3, "context_bar", region_mask(toolbar_changed, baseline, "context_bar")),
        (4, "status", region_mask(status_changed, baseline, "status")),
        (5, "context_bar", region_mask(toolbar_changed, baseline, "context_bar")),
    ]
    groups = group_changes(changes)
    assert [(group.region, group.step_indices) for group in groups] == [
        ("context_bar", [2, 3, 5]),
        ("status", [4]),
    ]
