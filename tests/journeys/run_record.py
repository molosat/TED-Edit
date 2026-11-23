"""Per-step and per-journey run records, their journey.json round trip, and the names of the
journey folder's record files and folders, which the runner, supervisor and approval share.

Owns the record shapes and the file format only. It does not capture stills, compare
them or decide verdicts; the runner fills the records and the supervisor judges them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

JOURNEY_FILE_NAME = "journey.json"
STILLS_FOLDER_NAME = "stills"
REAL_FRAMES_FOLDER_NAME = "real_frames"
JSON_INDENT_SPACES = 2
# StepRecord.duration_ms is in milliseconds; Qt timers take them too.
MS_PER_SECOND = 1000

VERDICT_OK = "ok"
VERDICT_FAILED = "failed"
# The machine, not the editor, broke the step (lost foreground, display asleep).
VERDICT_ENVIRONMENT = "environment"
VERDICTS: tuple[str, ...] = (VERDICT_OK, VERDICT_FAILED, VERDICT_ENVIRONMENT)


@dataclass
class StepRecord:
    index: int
    name: str
    coverage_ids: tuple[str, ...]
    still_png: Path
    real_frame_png: Path | None
    # Must hold JSON values only; tuples come back as lists.
    state: dict[str, object]
    duration_ms: float
    verdict: str
    message: str
    # Wall-clock time (time.time()) the step began; the supervisor cuts the step's real frame
    # from the video by it. 0.0 in records written before it was logged.
    started_unix_seconds: float = 0.0
    # The step shows a native file dialog, whose sidebar lists the owner's folders: its time
    # range is blanked in the video and it gets no real frame.
    not_footage: bool = False


@dataclass
class JourneyRecord:
    journey_id: str
    steps: list[StepRecord]
    video: Path | None
    verdict: str
    game_inputs_hash: str
    # Why the journey ended as it did, e.g. "editor crashed at step 4"; "" when it passed.
    message: str = ""


def write_journey_record(record: JourneyRecord, folder: Path) -> Path:
    """Write journey.json into ``folder``, beside the stills it names."""
    step_entries: list[dict[str, object]] = [_step_to_json(step, folder) for step in record.steps]
    journey_entry: dict[str, object] = {
        "journey_id": record.journey_id,
        "steps": step_entries,
        "video": _optional_relative_path(record.video, folder),
        "verdict": _checked_verdict(record.verdict),
        "game_inputs_hash": record.game_inputs_hash,
        "message": record.message,
    }
    path = folder / JOURNEY_FILE_NAME
    path.write_text(json.dumps(journey_entry, indent=JSON_INDENT_SPACES) + "\n", encoding="utf-8")
    return path


def read_journey_record(folder: Path) -> JourneyRecord:
    """Read ``folder``/journey.json; its paths resolve against ``folder`` wherever it now lives."""
    journey_entry: dict[str, Any] = json.loads((folder / JOURNEY_FILE_NAME).read_text(encoding="utf-8"))
    return JourneyRecord(
        journey_id=journey_entry["journey_id"],
        steps=[_step_from_json(step_entry, folder) for step_entry in journey_entry["steps"]],
        video=_optional_folder_path(journey_entry["video"], folder),
        verdict=_checked_verdict(journey_entry["verdict"]),
        game_inputs_hash=journey_entry["game_inputs_hash"],
        # Records written before these fields existed read with the dataclass defaults.
        message=journey_entry.get("message", ""),
    )


def _step_to_json(step: StepRecord, folder: Path) -> dict[str, object]:
    return {
        "index": step.index,
        "name": step.name,
        "coverage_ids": list(step.coverage_ids),
        "still_png": _relative_path(step.still_png, folder),
        "real_frame_png": _optional_relative_path(step.real_frame_png, folder),
        "state": step.state,
        "duration_ms": step.duration_ms,
        "verdict": _checked_verdict(step.verdict),
        "message": step.message,
        "started_unix_seconds": step.started_unix_seconds,
        "not_footage": step.not_footage,
    }


def _step_from_json(step_entry: dict[str, Any], folder: Path) -> StepRecord:
    return StepRecord(
        index=step_entry["index"],
        name=step_entry["name"],
        coverage_ids=tuple(step_entry["coverage_ids"]),
        still_png=folder / step_entry["still_png"],
        real_frame_png=_optional_folder_path(step_entry["real_frame_png"], folder),
        state=step_entry["state"],
        duration_ms=step_entry["duration_ms"],
        verdict=_checked_verdict(step_entry["verdict"]),
        message=step_entry["message"],
        started_unix_seconds=step_entry.get("started_unix_seconds", 0.0),
        not_footage=step_entry.get("not_footage", False),
    )


def _relative_path(path: Path, folder: Path) -> str:
    """Store paths relative to the journey folder, so a run folder can be moved or copied
    into the baseline. A path outside the folder raises ValueError."""
    relative = path.relative_to(folder) if path.is_absolute() else path
    return relative.as_posix()


def _optional_relative_path(path: Path | None, folder: Path) -> str | None:
    return None if path is None else _relative_path(path, folder)


def _optional_folder_path(stored: str | None, folder: Path) -> Path | None:
    return None if stored is None else folder / stored


def _checked_verdict(verdict: str) -> str:
    if verdict not in VERDICTS:
        raise ValueError(f"Unknown verdict {verdict!r}; expected one of {VERDICTS}")
    return verdict
