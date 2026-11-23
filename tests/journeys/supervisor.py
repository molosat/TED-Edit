"""The supervisor of a journey run: launches the editor process (runner.py), records the
screen while it runs, kills it on a hang or the journey timeout, then judges the outcome, cuts
and checks each step's real frame, blanks the file-dialog steps in the video, runs the identity
scan and writes the final journey.json. It compares nothing with a baseline and writes no
report (verification criteria does); the machine lock and keep-awake are machine_lock.py's.

Handshake with the editor, through files in the journey folder (runner.py's docstring has the
editor's side): the runner writes runner.WINDOW_PLACED_FILE_NAME with the client rectangle
once its window is placed; the supervisor starts ffmpeg on that rectangle, waits for the first
recorded frame, then creates runner.GO_FILE_NAME, and the runner starts its first step. Once
the runner has written its final journey.json it creates runner.FINISHED_FILE_NAME; an editor
still running then gets EXIT_GRACE_SECONDS to exit before it is killed, and the runner's verdict
stands, with "the editor did not exit after the journey ended" added to its message.

The editor and ffmpeg join this process's kill-on-close job (job_object.py): a hard kill of
the supervisor takes both down.

File-dialog steps (StepRecord.not_footage) are blanked to black in the video, with a margin,
and get no real frame: the dialog's sidebar shows the owner's folders. If the editor died
mid-step, the step it had started (runner.STEP_STARTED_FILE_NAME) decides what else to blank."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .identity_scan import (
    collect_json_strings,
    identity_patterns,
    redact_identities,
    redact_json_values,
    scan_identity,
)
from .job_object import kill_with_this_process
from .run_origin import REPOSITORY_ROOT
from .run_record import (
    JOURNEY_FILE_NAME,
    MS_PER_SECOND,
    REAL_FRAMES_FOLDER_NAME,
    VERDICT_ENVIRONMENT,
    VERDICT_FAILED,
    VERDICT_OK,
    JourneyRecord,
    StepRecord,
    read_journey_record,
    write_journey_record,
)
from .runner import (
    EXIT_ENVIRONMENT,
    EXIT_FAILED,
    EXIT_OK,
    FINISHED_FILE_NAME,
    GO_FILE_NAME,
    IDLE_TIMEOUT_SECONDS,
    STEP_STARTED_FILE_NAME,
    WINDOW_PLACED_FILE_NAME,
)
from .steps import STEP_TIMEOUT_SECONDS
from .stills import REGIONS_FILE_SUFFIX
from .video import (
    VIDEO_FILE_NAME,
    WINDOW_NOT_VISIBLE,
    PixelRect,
    ScreenRecording,
    VideoCaptureFailed,
    blank_time_ranges,
    cut_frame,
    is_region_flat,
)

JOURNEY_TIMEOUT_SECONDS = 15 * 60
# A step may wait STEP_TIMEOUT_SECONDS on its own, then the runner's idle wait and still: a
# step count that has not moved for longer than both means the editor hangs.
STILL_AND_RECORD_ALLOWANCE_SECONDS = 60
STEP_HANG_MARGIN_SECONDS = IDLE_TIMEOUT_SECONDS + STILL_AND_RECORD_ALLOWANCE_SECONDS
# Opening the editor cold (type index, templates) before its window is placed.
WINDOW_PLACED_TIMEOUT_SECONDS = 180
POLL_INTERVAL_SECONDS = 0.25
KILL_WAIT_SECONDS = 10
# After the runner's finished marker: closing the window (prompts answered with Discard, the
# 3D view released) and leaving the process take a few seconds.
EXIT_GRACE_SECONDS = 15
EDITOR_NOT_EXITED_MESSAGE = "the editor did not exit after the journey ended"
# How far before and after a file-dialog step the video is blanked: the first-frame time is
# known only to ffmpeg's encoder delay (about 0.3 s measured).
NOT_FOOTAGE_MARGIN_SECONDS = 1.0
# The end of a blanked range that runs to the end of the video: past any recording, since a
# journey is killed after JOURNEY_TIMEOUT_SECONDS.
PAST_VIDEO_END_SECONDS = 24 * 60 * 60
# Records written before steps logged their start read 0.0 there: the time is unknown.
UNKNOWN_START_UNIX_SECONDS = 0.0
REAL_FRAME_INDEX_DIGITS = 3
EDITOR_LOG_FILE_NAME = "editor.log"
FFMPEG_LOG_FILE_NAME = "ffmpeg.log"
RUNNER_MODULE = "tests.journeys.runner"

# Makes the recording for a client rectangle, video path and ffmpeg log path.
RecorderFactory = Callable[[PixelRect, Path, Path], ScreenRecording]


@dataclass
class SupervisorTimeouts:
    """How long the supervisor waits; tests shorten them."""

    window_placed_seconds: float = WINDOW_PLACED_TIMEOUT_SECONDS
    step_stall_seconds: float = STEP_TIMEOUT_SECONDS + STEP_HANG_MARGIN_SECONDS
    journey_seconds: float = JOURNEY_TIMEOUT_SECONDS
    exit_grace_seconds: float = EXIT_GRACE_SECONDS


@dataclass
class EditorOutcome:
    """How the editor process ended: its exit code, or why the supervisor stopped it."""

    exit_code: int | None
    stopped_because: str = ""
    # The supervisor's stop was the machine's fault (no video), not the editor's.
    is_environment: bool = False
    # The runner had finished the journey (its marker was there): its verdict stands.
    has_journey_finished: bool = False


@dataclass
class LiveRecording:
    """The recording, held from the moment it exists, so cleanup reaches it even when an
    exception (KeyboardInterrupt included) lands while it starts."""

    recording: ScreenRecording | None = None


def runner_command(journey_id: str, journey_folder: Path) -> list[str]:
    return [sys.executable, "-m", RUNNER_MODULE, journey_id, str(journey_folder), "--wait-for-go"]


def supervise_journey(journey_id: str, journey_folder: Path, game_inputs_hash: str,
                      editor_command: list[str] | None = None,
                      start_recording: RecorderFactory | None = ScreenRecording,
                      timeouts: SupervisorTimeouts | None = None) -> JourneyRecord:
    """Run one journey in a fresh editor process and return its judged record, also written
    to ``journey_folder``/journey.json, with every identity redacted. Tests pass a stand-in
    ``editor_command`` and ``start_recording`` (None records no video)."""
    timeouts = timeouts or SupervisorTimeouts()
    journey_folder.mkdir(parents=True, exist_ok=True)
    # A reused folder's files must not be read as this run's.
    for stale_name in (WINDOW_PLACED_FILE_NAME, GO_FILE_NAME, JOURNEY_FILE_NAME, STEP_STARTED_FILE_NAME,
                       FINISHED_FILE_NAME):
        (journey_folder / stale_name).unlink(missing_ok=True)
    try:
        record: JourneyRecord = record_journey(journey_id, journey_folder, game_inputs_hash, editor_command,
                                               start_recording, timeouts)
    except BaseException:
        # Ctrl+C or a supervisor bug: the video was never blanked and may show a file dialog.
        delete_unfinished_video(journey_folder / VIDEO_FILE_NAME)
        raise
    fail_identity_hits(record, journey_folder)
    redact_record(record)
    write_journey_record(record, journey_folder)
    return record


def record_journey(journey_id: str, journey_folder: Path, game_inputs_hash: str, editor_command: list[str] | None,
                   start_recording: RecorderFactory | None, timeouts: SupervisorTimeouts) -> JourneyRecord:
    """Run the editor under the recording, then judge the outcome and finish the video."""
    live = LiveRecording()
    with (journey_folder / EDITOR_LOG_FILE_NAME).open("w", encoding="utf-8") as editor_log:
        editor = subprocess.Popen(editor_command or runner_command(journey_id, journey_folder), cwd=REPOSITORY_ROOT,
                                  stdout=editor_log, stderr=subprocess.STDOUT, env=editor_environment())
        try:
            outcome: EditorOutcome = run_editor(editor, journey_folder, timeouts, start_recording, live)
        finally:
            try:
                stop_editor(editor)
            finally:
                if live.recording is not None:
                    live.recording.stop()
    record: JourneyRecord = read_record_or_empty(journey_folder, journey_id)
    judge_outcome(record, outcome)
    record.game_inputs_hash = game_inputs_hash
    if live.recording is not None:
        finish_video(record, journey_folder, live.recording)
    return record


def delete_unfinished_video(video_path: Path) -> None:
    try:
        video_path.unlink(missing_ok=True)
    except OSError as exc:
        # Loud, not raised: the exception already on its way out says why the run stopped.
        print(f"could not delete the unblanked video {video_path.name}: {exc}", file=sys.stderr)


def run_editor(editor: subprocess.Popen, journey_folder: Path, timeouts: SupervisorTimeouts,
               start_recording: RecorderFactory | None, live: LiveRecording) -> EditorOutcome:
    """Tie the editor to this process, wait for its window, start the recording, give the go
    and watch the journey to its end."""
    launched_seconds: float = time.monotonic()
    try:
        kill_with_this_process(editor)
    except OSError as exc:
        return EditorOutcome(None, f"could not tie the editor to the supervisor: {exc}", is_environment=True)
    window_rect: PixelRect | None = wait_for_window_placed(editor, journey_folder, timeouts.window_placed_seconds)
    if window_rect is None:
        if (journey_folder / FINISHED_FILE_NAME).exists():
            return wait_for_exit_after_journey(editor, timeouts.exit_grace_seconds)  # setup failed
        if editor.poll() is not None:
            return EditorOutcome(editor.returncode)  # setup ended the run; journey.json says why
        return EditorOutcome(None, f"editor hung during setup: no window within {timeouts.window_placed_seconds} s")
    if start_recording is not None:
        try:
            live.recording = start_recording(window_rect, journey_folder / VIDEO_FILE_NAME,
                                             journey_folder / FFMPEG_LOG_FILE_NAME)
            live.recording.wait_for_first_frame()
        except VideoCaptureFailed as exc:
            live.recording = None  # a recording that did not start has stopped itself
            return EditorOutcome(None, f"video capture failed: {exc}", is_environment=True)
    (journey_folder / GO_FILE_NAME).touch()
    return watch_editor(editor, journey_folder, timeouts, launched_seconds)


def editor_environment() -> dict[str, str]:
    """The supervisor's environment, minus an offscreen Qt platform: the editor needs a screen."""
    environment: dict[str, str] = dict(os.environ)
    environment.pop("QT_QPA_PLATFORM", None)
    return environment


def wait_for_window_placed(editor: subprocess.Popen, journey_folder: Path, timeout_seconds: float) -> PixelRect | None:
    """The client rectangle from the runner's handshake file, or None if the editor exited,
    finished (a failed setup) or the timeout passed first."""
    placed_path: Path = journey_folder / WINDOW_PLACED_FILE_NAME
    deadline_seconds: float = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline_seconds and editor.poll() is None:
        if placed_path.exists():
            x, y, width, height = json.loads(placed_path.read_text(encoding="utf-8"))["client_rect"]
            return PixelRect(x, y, width, height)
        if (journey_folder / FINISHED_FILE_NAME).exists():
            return None
        time.sleep(POLL_INTERVAL_SECONDS)
    return None


def watch_editor(editor: subprocess.Popen, journey_folder: Path, timeouts: SupervisorTimeouts,
                 launched_seconds: float) -> EditorOutcome:
    """Wait for the editor to exit; stop it when no step finishes within the stall limit or the
    journey runs past its timeout. The step count comes from journey.json, which the runner
    rewrites after every step. Once the runner's finished marker appears, only the exit grace
    applies."""
    step_count: int = 0
    last_progress_seconds: float = time.monotonic()
    while editor.poll() is None:
        if (journey_folder / FINISHED_FILE_NAME).exists():
            return wait_for_exit_after_journey(editor, timeouts.exit_grace_seconds)
        now_seconds: float = time.monotonic()
        if now_seconds - launched_seconds > timeouts.journey_seconds:
            return EditorOutcome(None, f"journey timed out after {timeouts.journey_seconds:.0f} s at step {step_count}")
        if now_seconds - last_progress_seconds > timeouts.step_stall_seconds:
            return EditorOutcome(None, f"editor hung at step {step_count}: no step finished in "
                                       f"{timeouts.step_stall_seconds:.0f} s")
        current_count: int | None = read_step_count(journey_folder)
        if current_count is not None and current_count != step_count:
            step_count, last_progress_seconds = current_count, now_seconds
        time.sleep(POLL_INTERVAL_SECONDS)
    return EditorOutcome(editor.returncode)


def wait_for_exit_after_journey(editor: subprocess.Popen, grace_seconds: float) -> EditorOutcome:
    try:
        editor.wait(grace_seconds)
    except subprocess.TimeoutExpired:
        return EditorOutcome(None, EDITOR_NOT_EXITED_MESSAGE, has_journey_finished=True)
    return EditorOutcome(editor.returncode)


def read_step_count(journey_folder: Path) -> int | None:
    """Steps recorded so far, or None while journey.json is missing or half written."""
    try:
        return len(json.loads((journey_folder / JOURNEY_FILE_NAME).read_text(encoding="utf-8"))["steps"])
    except (OSError, ValueError, KeyError):
        return None  # the runner is between writes; the next poll reads it


def stop_editor(editor: subprocess.Popen) -> None:
    """Kill the editor and its children (the Save As driver) if it is still running."""
    if editor.poll() is not None:
        return
    # taskkill fails only if the process ended meanwhile; the wait below covers both.
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(editor.pid)], capture_output=True, check=False)
    editor.wait(KILL_WAIT_SECONDS)


def read_record_or_empty(journey_folder: Path, journey_id: str) -> JourneyRecord:
    """The runner's journey.json, or an empty failed record when it never wrote a readable one."""
    try:
        return read_journey_record(journey_folder)
    except (OSError, ValueError, KeyError):
        return JourneyRecord(journey_id, [], None, VERDICT_FAILED, "")


def judge_outcome(record: JourneyRecord, outcome: EditorOutcome) -> None:
    """Set the journey's verdict and message from how the editor process ended."""
    if outcome.has_journey_finished:
        is_runner_failure: bool = record.verdict != VERDICT_OK
        runner_message: str = record.message or (describe_failed_step(record) if is_runner_failure else "")
        record.message = join_messages(outcome.stopped_because, runner_message)
        return
    if outcome.stopped_because:
        record.verdict = VERDICT_ENVIRONMENT if outcome.is_environment else VERDICT_FAILED
        record.message = outcome.stopped_because
        return
    if outcome.exit_code == EXIT_OK:
        if record.verdict != VERDICT_OK:
            record.message = f"the editor exited 0 but journey.json says {record.verdict}"
            record.verdict = VERDICT_FAILED
        return
    if outcome.exit_code in (EXIT_FAILED, EXIT_ENVIRONMENT):
        record.verdict = VERDICT_FAILED if outcome.exit_code == EXIT_FAILED else VERDICT_ENVIRONMENT
        record.message = record.message or describe_failed_step(record)
        return
    # Any other exit code is a crash: the runner returns only its three codes.
    where: str = "after the last step" if record.verdict == VERDICT_OK else f"at step {len(record.steps)}"
    record.verdict = VERDICT_FAILED
    record.message = f"editor crashed {where} (exit code {outcome.exit_code})"


def describe_failed_step(record: JourneyRecord) -> str:
    failed: list[StepRecord] = [step for step in record.steps if step.verdict != VERDICT_OK]
    if not failed:
        return "no step failed, but the editor reported a failure (see editor.log)"
    return f"step {failed[0].index} ({failed[0].name}): {failed[0].message}"


def finish_video(record: JourneyRecord, journey_folder: Path, recording: ScreenRecording) -> None:
    """Check each step's real frame, then blank the file-dialog steps. On any failure the
    video is deleted, since it may still show the owner's folders."""
    record.video = recording.video_path
    first_frame_unix_seconds: float = recording.first_frame_unix_seconds
    try:
        check_real_frames(record, journey_folder, first_frame_unix_seconds)
        ranges: list[tuple[float, float]] = [*not_footage_ranges(record, first_frame_unix_seconds),
                                             *unfinished_step_ranges(record, journey_folder, first_frame_unix_seconds)]
        blank_time_ranges(recording.video_path, ranges)
    except BaseException as exc:
        recording.video_path.unlink(missing_ok=True)
        record.video = None
        if not isinstance(exc, Exception):
            raise  # KeyboardInterrupt and the like: the video is gone, the run stops
        if record.verdict == VERDICT_OK:
            record.verdict = VERDICT_ENVIRONMENT
        record.message = join_messages(record.message, f"video deleted: {type(exc).__name__}: {exc}")


def video_seconds(unix_seconds: float, first_frame_unix_seconds: float) -> float:
    return max(unix_seconds - first_frame_unix_seconds, 0.0)


def step_end_unix_seconds(step: StepRecord) -> float:
    return step.started_unix_seconds + step.duration_ms / MS_PER_SECOND


def check_real_frames(record: JourneyRecord, journey_folder: Path, first_frame_unix_seconds: float) -> None:
    """Cut each step's frame at the step's end (its result, as its still shows it) into
    real_frame_png; a frame whose viewport is one flat colour fails the step with
    WINDOW_NOT_VISIBLE. Steps with an unknown start get no frame."""
    assert record.video is not None, "check_real_frames needs the recorded video"
    frames_folder: Path = journey_folder / REAL_FRAMES_FOLDER_NAME
    frames_folder.mkdir(exist_ok=True)
    for step in record.steps:
        if step.not_footage or step.started_unix_seconds == UNKNOWN_START_UNIX_SECONDS:
            continue
        frame_path: Path = frames_folder / f"{step.index:0{REAL_FRAME_INDEX_DIGITS}d}.png"
        cut_frame(record.video, video_seconds(step_end_unix_seconds(step), first_frame_unix_seconds), frame_path)
        step.real_frame_png = frame_path
        regions_path: Path = step.still_png.with_suffix(REGIONS_FILE_SUFFIX)
        if not regions_path.is_file():
            continue  # a step that failed before its still has no regions to check against
        viewport: PixelRect = PixelRect(*json.loads(regions_path.read_text(encoding="utf-8"))["viewport"])
        if is_region_flat(frame_path, viewport):
            fail_step(record, step, WINDOW_NOT_VISIBLE)


def not_footage_ranges(record: JourneyRecord, first_frame_unix_seconds: float) -> list[tuple[float, float]]:
    """The recorded file-dialog steps' time ranges in the video, with the margin. A step with
    an unknown start blanks the whole video."""
    ranges: list[tuple[float, float]] = []
    for step in record.steps:
        if not step.not_footage:
            continue
        if step.started_unix_seconds == UNKNOWN_START_UNIX_SECONDS:
            return [(0.0, PAST_VIDEO_END_SECONDS)]
        start_seconds: float = video_seconds(step.started_unix_seconds, first_frame_unix_seconds)
        end_seconds: float = video_seconds(step_end_unix_seconds(step), first_frame_unix_seconds)
        ranges.append((max(start_seconds - NOT_FOOTAGE_MARGIN_SECONDS, 0.0), end_seconds + NOT_FOOTAGE_MARGIN_SECONDS))
    return ranges


def unfinished_step_ranges(record: JourneyRecord, journey_folder: Path,
                           first_frame_unix_seconds: float) -> list[tuple[float, float]]:
    """What to blank when the editor died or was killed mid-step, whatever its exit code (an
    uncaught exception exits 1, like the runner's own failure): from the start of a started
    but unrecorded file-dialog step to the end of the video. When the step marker cannot say,
    from the end of the last recorded step to the end of the video."""
    marker: dict[str, object] | None = read_step_started(journey_folder)
    if marker is not None and int(marker["index"]) < len(record.steps):
        return []  # the last started step was recorded: the run ended between steps
    is_known_start: bool = marker is not None and float(marker["started_unix_seconds"]) != UNKNOWN_START_UNIX_SECONDS
    if is_known_start and not marker["not_footage"]:
        return []
    if is_known_start:
        start_seconds: float = video_seconds(float(marker["started_unix_seconds"]), first_frame_unix_seconds)
    else:
        last_end_unix_seconds: float | None = step_end_unix_seconds(record.steps[-1]) if record.steps else None
        start_seconds = 0.0 if last_end_unix_seconds is None else video_seconds(last_end_unix_seconds,
                                                                                first_frame_unix_seconds)
    return [(max(start_seconds - NOT_FOOTAGE_MARGIN_SECONDS, 0.0), PAST_VIDEO_END_SECONDS)]


def read_step_started(journey_folder: Path) -> dict[str, object] | None:
    """The runner's marker of the step it last started, or None if it wrote none readable."""
    try:
        return json.loads((journey_folder / STEP_STARTED_FILE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None  # no step started, or the runner died while writing: the caller blanks wide


def fail_step(record: JourneyRecord, step: StepRecord, reason: str) -> None:
    """Fail ``step`` for ``reason`` and name it in the journey's message: as the cause if the
    journey had passed, added to the cause otherwise."""
    step.message = join_messages(step.message, reason)
    if step.verdict == VERDICT_OK:
        step.verdict = VERDICT_FAILED
    step_reason: str = f"step {step.index} ({step.name}): {reason}"
    if record.verdict == VERDICT_OK:
        record.verdict, record.message = VERDICT_FAILED, step_reason
    else:
        record.message = join_messages(record.message, step_reason)


def join_messages(first: str, second: str) -> str:
    return f"{first}; {second}" if first else second


def fail_identity_hits(record: JourneyRecord, journey_folder: Path) -> None:
    """Scan every string the record holds (names, messages, every state value) and its paths
    as journey.json stores them. Any hit fails the step it is in, or the journey, naming the
    text with the identity left out."""
    for step in record.steps:
        paths: list[str] = [relative_text(path, journey_folder) for path in (step.still_png, step.real_frame_png)
                            if path is not None]
        texts: list[str] = [step.name, step.message, *collect_json_strings(step.state)]
        for finding in scan_identity(texts, paths):
            fail_step(record, step, f"identity: {finding}")
    video_paths: list[str] = [relative_text(record.video, journey_folder)] if record.video is not None else []
    for finding in scan_identity([record.journey_id, record.message], video_paths):
        reason: str = f"journey: identity: {finding}"
        if record.verdict == VERDICT_OK:
            record.verdict, record.message = VERDICT_FAILED, reason
        else:
            record.message = join_messages(record.message, reason)


def redact_record(record: JourneyRecord) -> None:
    """Replace every identity in the record's strings, in place, before it is written or
    printed: reports and the terminal may be shared."""
    patterns: dict[str, re.Pattern[str]] = identity_patterns()
    record.message = redact_identities(record.message, patterns)
    for step in record.steps:
        step.name = redact_identities(step.name, patterns)
        step.message = redact_identities(step.message, patterns)
        step.state = redact_json_values(step.state, patterns)


def relative_text(path: Path, journey_folder: Path) -> str:
    """A record path as journey.json stores it: the run folder itself sits under the profile."""
    return path.relative_to(journey_folder).as_posix() if path.is_absolute() else path.as_posix()
