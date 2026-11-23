"""Approval: makes one journey pass of a run folder the journey's baseline, a copy of its
journey.json, stills (with their .regions.json), real frames and blanked video, plus
approved.json saying where it came from (the run's commit and dirty flag, run_origin.py). It
compares nothing (report.py does); it is run by ``py -3.12 -m tests.journeys approve <run folder>``."""

from __future__ import annotations

import json
import os
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

from .run_origin import RunOrigin
from .run_record import (
    JOURNEY_FILE_NAME,
    JSON_INDENT_SPACES,
    REAL_FRAMES_FOLDER_NAME,
    STILLS_FOLDER_NAME,
    VERDICT_OK,
    JourneyRecord,
    read_journey_record,
)

BASELINE_FOLDER_PARTS: tuple[str, ...] = ("TED-Edit", "journeys", "baseline")
APPROVED_FILE_NAME = "approved.json"
# Record folders copied whole; journey.json names files inside them by relative path.
COPIED_FOLDER_NAMES: tuple[str, ...] = (STILLS_FOLDER_NAME, REAL_FRAMES_FOLDER_NAME)
# A --repeat run names its pass folders <journey id>-r01, -r02, ...; a single pass is <journey id>.
PASS_SUFFIX_PATTERN = r"-r(\d+)"
SINGLE_PASS_NUMBER = 1
# The new baseline is assembled here first, so a failed copy leaves the old baseline whole.
INCOMING_FOLDER_SUFFIX = ".incoming"
# The replaced baseline is moved here, then deleted once the new one is in place.
OLD_FOLDER_SUFFIX = ".old"
# Commits are printed and shown in the report this short.
SHORT_COMMIT_LENGTH = 12


class ApprovalRefused(Exception):
    """The asked pass does not exist, or its verdict is not ok."""


def default_baseline_root() -> Path:
    return Path(os.environ["LOCALAPPDATA"]).joinpath(*BASELINE_FOLDER_PARTS)


def list_run_journey_ids(run_folder: Path) -> list[str]:
    """The ids of the journeys recorded in ``run_folder``, from their journey.json files."""
    journey_ids: set[str] = {read_journey_record(path.parent).journey_id
                             for path in run_folder.glob(f"*/{JOURNEY_FILE_NAME}")}
    return sorted(journey_ids)


def find_pass_folders(run_folder: Path, journey_id: str) -> dict[int, Path]:
    """{pass number: folder} of ``journey_id``'s recorded passes in ``run_folder``."""
    name_pattern: re.Pattern[str] = re.compile(re.escape(journey_id) + f"(?:{PASS_SUFFIX_PATTERN})?")
    passes: dict[int, Path] = {}
    for folder in run_folder.iterdir():
        name_match: re.Match[str] | None = name_pattern.fullmatch(folder.name)
        if name_match is None or not (folder / JOURNEY_FILE_NAME).is_file():
            continue
        pass_number: int = int(name_match.group(1)) if name_match.group(1) else SINGLE_PASS_NUMBER
        passes[pass_number] = folder
    return dict(sorted(passes.items()))


def choose_pass_folder(run_folder: Path, journey_id: str, pass_number: int | None) -> Path:
    """The asked pass, or the first ok pass when ``pass_number`` is None. Only an ok pass can
    become the baseline: a failed one would make the failure the expected result."""
    passes: dict[int, Path] = find_pass_folders(run_folder, journey_id)
    if not passes:
        raise ApprovalRefused(f"{journey_id}: no recorded pass in {run_folder.name}")
    if pass_number is None:
        ok_folders: list[Path] = [folder for folder in passes.values()
                                  if read_journey_record(folder).verdict == VERDICT_OK]
        if not ok_folders:
            raise ApprovalRefused(f"{journey_id}: no pass in {run_folder.name} is ok")
        return ok_folders[0]
    if pass_number not in passes:
        raise ApprovalRefused(f"{journey_id}: {run_folder.name} has no pass {pass_number}")
    record: JourneyRecord = read_journey_record(passes[pass_number])
    if record.verdict != VERDICT_OK:
        raise ApprovalRefused(f"{passes[pass_number].name}: verdict is {record.verdict}, not {VERDICT_OK}")
    return passes[pass_number]


def approve_pass(pass_folder: Path, baseline_root: Path, origin: RunOrigin) -> Path:
    """Replace the journey's baseline with ``pass_folder``'s records and media; return the
    baseline folder. The caller has checked the pass is ok (``choose_pass_folder``)."""
    record: JourneyRecord = read_journey_record(pass_folder)
    baseline_folder: Path = baseline_root / record.journey_id
    incoming_folder: Path = baseline_root / f"{record.journey_id}{INCOMING_FOLDER_SUFFIX}"
    old_folder: Path = baseline_root / f"{record.journey_id}{OLD_FOLDER_SUFFIX}"
    # Left over by an approval that was cut short.
    for leftover_folder in (incoming_folder, old_folder):
        if leftover_folder.exists():
            shutil.rmtree(leftover_folder)
    incoming_folder.mkdir(parents=True)
    copy_pass_media(pass_folder, record, incoming_folder)
    approval: dict[str, object] = {
        "run_folder": str(pass_folder.parent),
        "pass_folder": pass_folder.name,
        "commit": origin.commit,
        "dirty": origin.is_dirty,
        "commit_source": origin.commit_source,
        "run_started_utc": origin.started_utc,
        "approved_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (incoming_folder / APPROVED_FILE_NAME).write_text(json.dumps(approval, indent=JSON_INDENT_SPACES) + "\n",
                                                      encoding="utf-8")
    # Two renames swap the baselines, so no moment has neither a whole old nor a whole new one.
    if baseline_folder.exists():
        baseline_folder.rename(old_folder)
    incoming_folder.rename(baseline_folder)
    if old_folder.exists():
        shutil.rmtree(old_folder)
    return baseline_folder


def copy_pass_media(pass_folder: Path, record: JourneyRecord, target_folder: Path) -> None:
    shutil.copy2(pass_folder / JOURNEY_FILE_NAME, target_folder / JOURNEY_FILE_NAME)
    for folder_name in COPIED_FOLDER_NAMES:
        if (pass_folder / folder_name).is_dir():
            shutil.copytree(pass_folder / folder_name, target_folder / folder_name)
    if record.video is not None and record.video.is_file():
        shutil.copy2(record.video, target_folder / record.video.relative_to(pass_folder))


def read_approval(baseline_folder: Path) -> dict[str, object]:
    return json.loads((baseline_folder / APPROVED_FILE_NAME).read_text(encoding="utf-8"))
