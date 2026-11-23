"""Offscreen tests for the journey supervisor (tests/journeys/supervisor.py) and what it uses:
preflight, the machine lock, the kill-on-close job, the identity scan, the real-frame check,
blanking and the game inputs hash. The editor is tests/journeys_fake_editor.py, which only does
the runner's handshake and writes journey.json; nothing is recorded from the screen (the video
tests encode ffmpeg's own test pattern)."""

from __future__ import annotations

import sys

import pytest

if sys.platform != "win32":
    pytest.skip("Windows only: real input, job objects and the registry", allow_module_level=True)

import ctypes
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PySide6.QtGui import QImage

from tests.journeys import machine_lock, preflight, supervisor, video
from tests.journeys.game_inputs import game_inputs_hash
from tests.journeys.identity_scan import (
    collect_json_strings,
    identity_patterns,
    redact_identities,
    redact_json_values,
)
from tests.journeys.run_record import (
    JOURNEY_FILE_NAME,
    VERDICT_ENVIRONMENT,
    VERDICT_FAILED,
    VERDICT_OK,
    JourneyRecord,
    StepRecord,
    read_journey_record,
)
from tests.journeys.stills import REGIONS_FILE_SUFFIX
from tests.journeys.supervisor import (
    SupervisorTimeouts,
    supervise_journey,
)
from tests.journeys.video import (
    VIDEO_FILE_NAME,
    WINDOW_NOT_VISIBLE,
    PixelRect,
    ScreenRecording,
    VideoCaptureFailed,
    cut_frame,
    is_region_flat,
)

FAKE_EDITOR = Path(__file__).with_name("journeys_fake_editor.py")
# Short enough for a test, long enough for the fake editor to import the runner's module. The stall
# limit must stay well above the fake's DIALOG_STEP_DELAY_SECONDS (3 s), or a loaded machine stalls
# a run that was about to exit (seen in a full offscreen run beside a game).
TEST_TIMEOUTS = SupervisorTimeouts(window_placed_seconds=60, step_stall_seconds=10, journey_seconds=120,
                                   exit_grace_seconds=1)
# A kill must come well before the fake editor's own HANG_SECONDS.
HANG_KILL_LIMIT_SECONDS = 90
FAKE_USER_NAME = "journeyfakeuser"
VIDEO_SIZE_PX: tuple[int, int] = (320, 180)
VIDEO_FRAMES_PER_SECOND = 30
VIDEO_DURATION_SECONDS = 2
# The viewport region in the test videos: [x, y, width, height].
VIEWPORT_RECT: list[int] = [40, 20, 200, 120]
FLAT_BACKGROUND_COLOUR = "0x151515"
STEP_AT_VIDEO_SECONDS = 0.5
DIALOG_STEP_DURATION_SECONDS = 2.0
FIRST_FRAME_UNIX_SECONDS = 1_000_000.0
ERROR_ACCESS_DENIED = 5
LONG_AGO_ISO = "2000-01-01T00:00:00+00:00"
# Matches the owner line's start-time pattern but is no date.
GARBLED_START_TIME = "2026-13-45T99:00:00"
# A machine name made only of hex digits, as content hashes are.
HEX_MACHINE_NAME = "deadbeef42"
# NTFS keeps modification times in 100 ns units: a smaller step can round away.
MTIME_STEP_NS = 1_000_000_000
# Frames this far inside the dialog-hang video's ends: one before the blanked range, one in it.
FRAME_BEFORE_DIALOG_SECONDS = 0.5
FRAME_BEFORE_VIDEO_END_SECONDS = 0.3
# A black frame's viewport, in the same 0-255 units: blanked frames read 16 after yuv420p.
BLACK_LEVEL_MAX = 24
JOB_PROCESS_EXIT_TIMEOUT_SECONDS = 10
STILL_NAME_FORMAT = "{index:03d}.png"


def run_fake_journey(folder: Path, ending: str, *visible_text: str) -> JourneyRecord:
    command: list[str] = [sys.executable, str(FAKE_EDITOR), str(folder), ending, *visible_text]
    return supervise_journey("j99", folder, "inputs-hash", editor_command=command, start_recording=None,
                             timeouts=TEST_TIMEOUTS)


def record_test_pattern(client_rect: PixelRect, video_path: Path, log_path: Path) -> ScreenRecording:
    """A recording of ffmpeg's moving test pattern at real time instead of the screen."""
    width_px, height_px = VIDEO_SIZE_PX
    pattern: list[str] = ["-re", "-f", "lavfi", "-i",
                          f"testsrc2=size={width_px}x{height_px}:rate={VIDEO_FRAMES_PER_SECOND}"]
    return ScreenRecording(client_rect, video_path, log_path, input_arguments=pattern)


def test_foreground_lost_is_environment(tmp_path: Path) -> None:
    record: JourneyRecord = run_fake_journey(tmp_path, "foreground_lost")
    assert record.verdict == VERDICT_ENVIRONMENT
    assert "lost the foreground" in record.message and "step 2" in record.message, record.message
    assert read_journey_record(tmp_path).verdict == VERDICT_ENVIRONMENT


def test_editor_crash_still_reports(tmp_path: Path) -> None:
    record: JourneyRecord = run_fake_journey(tmp_path, "crash")
    assert record.verdict == VERDICT_FAILED
    assert record.message.startswith("editor crashed at step 2"), record.message
    written: JourneyRecord = read_journey_record(tmp_path)
    assert [step.verdict for step in written.steps] == [VERDICT_OK, VERDICT_OK], "the steps that ran are kept"
    assert written.message == record.message and written.game_inputs_hash == "inputs-hash"


def test_editor_hang_is_killed_after_timeout(tmp_path: Path) -> None:
    started_seconds: float = time.monotonic()
    record: JourneyRecord = run_fake_journey(tmp_path, "hang")
    assert time.monotonic() - started_seconds < HANG_KILL_LIMIT_SECONDS
    assert record.verdict == VERDICT_FAILED
    assert record.message.startswith("editor hung at step 2"), record.message
    assert len(record.steps) == 2


def test_editor_that_finished_then_hangs_keeps_the_runners_verdict(tmp_path: Path) -> None:
    started_seconds: float = time.monotonic()
    record: JourneyRecord = run_fake_journey(tmp_path, "finish_then_hang")
    assert time.monotonic() - started_seconds < HANG_KILL_LIMIT_SECONDS
    assert record.verdict == VERDICT_FAILED
    assert record.message.startswith(supervisor.EDITOR_NOT_EXITED_MESSAGE), record.message
    assert "step 2 (step 2): ProofFailed" in record.message, "the runner's own failure stays in the message"
    assert "hung" not in record.message
    assert len(record.steps) == 3


def test_identity_hit_fails_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USERNAME", FAKE_USER_NAME)
    record: JourneyRecord = run_fake_journey(tmp_path, "ok", "Map", f"Saved to D:\\{FAKE_USER_NAME.upper()}\\a.ted")
    assert record.verdict == VERDICT_FAILED
    assert "step 0" in record.message and "user name" in record.message, record.message
    assert "Saved to D:\\<user name>\\a.ted" in record.message
    journey_text: str = (tmp_path / JOURNEY_FILE_NAME).read_text(encoding="utf-8")
    in_memory_texts: list[str] = [record.message, *(str(step.state) for step in record.steps)]
    for reported_text in (journey_text, *in_memory_texts):
        assert FAKE_USER_NAME not in reported_text.casefold(), "the identity is neither written nor printed"


def test_identity_is_noted_on_a_run_that_already_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USERNAME", FAKE_USER_NAME)
    record: JourneyRecord = run_fake_journey(tmp_path, "foreground_lost", f"C:/Users/{FAKE_USER_NAME}/x.ted")
    assert record.verdict == VERDICT_ENVIRONMENT, "an identity hit does not hide the machine's fault"
    assert "lost the foreground" in record.message and "identity" in record.message, record.message
    assert FAKE_USER_NAME not in record.message.casefold()


def test_home_path_matches_with_either_slash_and_short_names_match_whole_words() -> None:
    patterns: dict[str, re.Pattern[str]] = identity_patterns({"home path": r"C:\Users\ed", "user name": "ed"})
    assert redact_identities("open C:/Users/ed/maps", patterns) == "open <home path>/maps"
    assert redact_identities(r"edited D:\ed\x", patterns) == r"edited D:\<user name>\x"


def test_clean_run_passes(tmp_path: Path) -> None:
    record: JourneyRecord = run_fake_journey(tmp_path, "ok", "Map", "Saved to %PUBLIC%\\Documents\\TED-Edit\\journey-workspace\\j01\\a.ted")
    assert record.verdict == VERDICT_OK and record.message == ""


def test_preflight_lists_running_game(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(preflight, "list_process_names", lambda: ["explorer.exe", "StarWarsG.exe"])
    monkeypatch.setattr(machine_lock, "MACHINE_LOCK_PATH", tmp_path / "MACHINE_BUSY")
    problems: list[str] = preflight.check_preflight()
    assert "game running: StarWarsG.exe" in problems
    assert not any(problem.startswith("machine lock") for problem in problems)


def test_preflight_reports_checks_it_could_not_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_tasklist() -> list[str]:
        raise subprocess.CalledProcessError(1, ["tasklist"])

    def fail_dpi() -> int:
        raise OSError("GetDpiForMonitor failed (HRESULT 0x80070057)")

    monkeypatch.setattr(preflight, "list_process_names", fail_tasklist)
    monkeypatch.setattr(preflight, "read_primary_display_dpi", fail_dpi)
    assert preflight.check_no_game_running().startswith("could not list processes")
    assert preflight.check_dpi().startswith("could not read the display's DPI")


def test_preflight_names_lock_owner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lock_path: Path = tmp_path / "MACHINE_BUSY"
    lock_path.mkdir()
    (lock_path / machine_lock.LOCK_OWNER_FILE_NAME).write_text("TR PBR: staging\nETA 10:00\n", encoding="utf-8")
    monkeypatch.setattr(machine_lock, "MACHINE_LOCK_PATH", lock_path)
    assert preflight.check_machine_lock_free() == "machine lock held by TR PBR: staging"
    assert machine_lock.remove_stale_own_lock() is None and lock_path.exists(), "another owner's lock stays"


def test_stale_own_lock_is_reported_then_removed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lock_path: Path = tmp_path / "MACHINE_BUSY"
    lock_path.mkdir()
    dead_process = subprocess.Popen([sys.executable, "-c", "pass"])
    dead_process.wait()
    owner_line: str = machine_lock.our_owner_line().replace(f"pid {os.getpid()}", f"pid {dead_process.pid}")
    (lock_path / machine_lock.LOCK_OWNER_FILE_NAME).write_text(owner_line + "\n", encoding="utf-8")
    monkeypatch.setattr(machine_lock, "MACHINE_LOCK_PATH", lock_path)
    expected_problem: str = f"stale lock from a dead TED-Edit journeys run (pid {dead_process.pid})"
    assert preflight.check_machine_lock_free() == expected_problem
    assert machine_lock.remove_stale_own_lock() == (
        f"removed a stale lock from a dead TED-Edit journeys run (pid {dead_process.pid})")
    assert not lock_path.exists()


def test_machine_lock_names_this_process_and_is_removed_after_a_failure(monkeypatch: pytest.MonkeyPatch,
                                                                         tmp_path: Path) -> None:
    lock_path: Path = tmp_path / "MACHINE_BUSY"
    monkeypatch.setattr(machine_lock, "MACHINE_LOCK_PATH", lock_path)
    with pytest.raises(RuntimeError), machine_lock.held_machine_lock():
        owner: str = machine_lock.read_lock_owner(lock_path)
        assert f"pid {os.getpid()}" in owner and machine_lock.find_dead_owner_pid(owner) is None
        with pytest.raises(machine_lock.MachineLockHeld), machine_lock.held_machine_lock():
            pass
        raise RuntimeError("the run broke")
    assert not lock_path.exists()


def test_hard_killed_parent_takes_its_job_children_down() -> None:
    """A parent puts a sleeping child in its kill-on-close job, prints the child's pid, then
    ends with TerminateProcess (os._exit): Windows must end the child too."""
    parent_script: str = (
        "import os, subprocess, sys\n"
        "from tests.journeys.job_object import kill_with_this_process\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
        "kill_with_this_process(child)\n"
        "print(child.pid, flush=True)\n"
        "os._exit(1)\n")
    parent = subprocess.run([sys.executable, "-c", parent_script], capture_output=True, text=True,
                            cwd=supervisor.REPOSITORY_ROOT, timeout=JOB_PROCESS_EXIT_TIMEOUT_SECONDS, check=False)
    child_pid: int = int(parent.stdout.strip())
    deadline_seconds: float = time.monotonic() + JOB_PROCESS_EXIT_TIMEOUT_SECONDS
    while machine_lock.is_process_alive(child_pid) and time.monotonic() < deadline_seconds:
        time.sleep(supervisor.POLL_INTERVAL_SECONDS)
    assert not machine_lock.is_process_alive(child_pid), "the child outlived its job's last handle"


def make_test_video(path: Path, source: str) -> None:
    """``source`` is an ffmpeg source filter up to its size option, e.g. "testsrc2="."""
    width_px, height_px = VIDEO_SIZE_PX
    pattern: str = f"{source}size={width_px}x{height_px}:duration={VIDEO_DURATION_SECONDS}:rate={VIDEO_FRAMES_PER_SECOND}"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", pattern,
                    "-pix_fmt", "yuv420p", str(path)], check=True)


def record_with_one_step(folder: Path, video_path: Path) -> JourneyRecord:
    still_path: Path = folder / "stills" / STILL_NAME_FORMAT.format(index=0)
    still_path.parent.mkdir(parents=True)
    still_path.with_suffix(REGIONS_FILE_SUFFIX).write_text(json.dumps({"viewport": VIEWPORT_RECT}), encoding="utf-8")
    step = StepRecord(0, "New Land", ("files.new_land",), still_path, None, {}, 1.0, VERDICT_OK, "",
                      started_unix_seconds=FIRST_FRAME_UNIX_SECONDS + STEP_AT_VIDEO_SECONDS)
    return JourneyRecord("j99", [step], video_path, VERDICT_OK, "")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg on PATH")
@pytest.mark.parametrize(("source", "is_visible"), [(f"color=c={FLAT_BACKGROUND_COLOUR}:", False), ("testsrc2=", True)])
def test_flat_real_frame_fails(tmp_path: Path, source: str, is_visible: bool) -> None:
    video_path: Path = tmp_path / "video.mp4"
    make_test_video(video_path, source)
    record: JourneyRecord = record_with_one_step(tmp_path, video_path)
    supervisor.check_real_frames(record, tmp_path, FIRST_FRAME_UNIX_SECONDS)
    step: StepRecord = record.steps[0]
    assert step.real_frame_png is not None and step.real_frame_png.is_file()
    if is_visible:
        assert step.verdict == VERDICT_OK and record.verdict == VERDICT_OK
        return
    assert step.verdict == VERDICT_FAILED and step.message == WINDOW_NOT_VISIBLE
    assert record.verdict == VERDICT_FAILED and WINDOW_NOT_VISIBLE in record.message


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg on PATH")
def test_region_outside_the_frame_is_refused(tmp_path: Path) -> None:
    video_path: Path = tmp_path / "video.mp4"
    make_test_video(video_path, "testsrc2=")
    frame_path: Path = tmp_path / "frame.png"
    cut_frame(video_path, STEP_AT_VIDEO_SECONDS, frame_path)
    width_px, height_px = VIDEO_SIZE_PX
    with pytest.raises(AssertionError, match="not inside"):
        is_region_flat(frame_path, PixelRect(width_px, height_px, *VIEWPORT_RECT[2:]))


def test_not_footage_steps_are_blanked_with_a_margin(tmp_path: Path) -> None:
    record: JourneyRecord = record_with_one_step(tmp_path, tmp_path / "video.mp4")
    record.steps[0].not_footage = True
    record.steps[0].duration_ms = DIALOG_STEP_DURATION_SECONDS * supervisor.MS_PER_SECOND
    ranges: list[tuple[float, float]] = supervisor.not_footage_ranges(record, FIRST_FRAME_UNIX_SECONDS)
    margin_seconds: float = supervisor.NOT_FOOTAGE_MARGIN_SECONDS
    dialog_end_seconds: float = STEP_AT_VIDEO_SECONDS + DIALOG_STEP_DURATION_SECONDS
    assert ranges == [(max(STEP_AT_VIDEO_SECONDS - margin_seconds, 0.0), dialog_end_seconds + margin_seconds)]


def test_unknown_start_of_a_dialog_step_blanks_the_whole_video(tmp_path: Path) -> None:
    record: JourneyRecord = record_with_one_step(tmp_path, tmp_path / "video.mp4")
    record.steps[0].not_footage = True
    record.steps[0].started_unix_seconds = supervisor.UNKNOWN_START_UNIX_SECONDS
    assert supervisor.not_footage_ranges(record, FIRST_FRAME_UNIX_SECONDS) == [
        (0.0, supervisor.PAST_VIDEO_END_SECONDS)]
    # No step marker and no known step end: blank from the start.
    assert supervisor.unfinished_step_ranges(record, tmp_path, FIRST_FRAME_UNIX_SECONDS) == [
        (0.0, supervisor.PAST_VIDEO_END_SECONDS)]


def frame_mean_level(frame_path: Path) -> float:
    """The frame's mean grey level, 0-255."""
    image: QImage = QImage(str(frame_path)).convertToFormat(QImage.Format.Format_Grayscale8)
    rows: np.ndarray = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
    return float(rows[:, :image.width()].mean())


def video_duration_seconds(video_path: Path) -> float:
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                            str(video_path)], capture_output=True, text=True, check=True)
    return float(probe.stdout.strip())


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg on PATH")
@pytest.mark.parametrize(("ending", "message_start"), [("hang_in_dialog", "editor hung at step 2"),
                                                       ("exit_in_dialog", "no step failed")])
def test_dialog_footage_is_blanked_when_the_editor_dies_mid_dialog(tmp_path: Path, ending: str,
                                                                   message_start: str) -> None:
    """Killed after a hang, or exiting 1 as an uncaught exception does: either way the open
    dialog's time on screen is blanked."""
    command: list[str] = [sys.executable, str(FAKE_EDITOR), str(tmp_path), ending]
    record: JourneyRecord = supervise_journey("j99", tmp_path, "inputs-hash", editor_command=command,
                                              start_recording=record_test_pattern, timeouts=TEST_TIMEOUTS)
    assert record.verdict == VERDICT_FAILED and record.message.startswith(message_start), record.message
    assert record.video is not None and record.video.is_file()
    frame_path: Path = tmp_path / "check.png"
    cut_frame(record.video, video_duration_seconds(record.video) - FRAME_BEFORE_VIDEO_END_SECONDS, frame_path)
    assert frame_mean_level(frame_path) <= BLACK_LEVEL_MAX, "the dialog's time on screen is blanked to the end"
    cut_frame(record.video, FRAME_BEFORE_DIALOG_SECONDS, frame_path)
    assert frame_mean_level(frame_path) > BLACK_LEVEL_MAX, "footage before the dialog is kept"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg on PATH")
def test_ctrl_c_during_a_dialog_leaves_no_unblanked_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupt_once_the_dialog_shows(*_arguments: object) -> supervisor.EditorOutcome:
        deadline_seconds: float = time.monotonic() + TEST_TIMEOUTS.window_placed_seconds
        while time.monotonic() < deadline_seconds:
            marker: dict[str, object] | None = supervisor.read_step_started(tmp_path)
            if marker is not None and marker["not_footage"]:
                raise KeyboardInterrupt
            time.sleep(supervisor.POLL_INTERVAL_SECONDS)
        raise AssertionError("the fake editor never opened its dialog step")

    monkeypatch.setattr(supervisor, "watch_editor", interrupt_once_the_dialog_shows)
    command: list[str] = [sys.executable, str(FAKE_EDITOR), str(tmp_path), "hang_in_dialog"]
    with pytest.raises(KeyboardInterrupt):
        supervise_journey("j99", tmp_path, "inputs-hash", editor_command=command,
                          start_recording=record_test_pattern, timeouts=TEST_TIMEOUTS)
    assert not (tmp_path / VIDEO_FILE_NAME).exists()


def test_editor_outside_the_job_is_an_environment_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse_job(_process: subprocess.Popen) -> None:
        raise OSError("AssignProcessToJobObject failed (error 5)")

    monkeypatch.setattr(supervisor, "kill_with_this_process", refuse_job)
    record: JourneyRecord = run_fake_journey(tmp_path, "hang")
    assert record.verdict == VERDICT_ENVIRONMENT and "could not tie the editor" in record.message


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg on PATH")
def test_ffmpeg_outside_the_job_is_killed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    refused_processes: list[subprocess.Popen] = []

    def refuse_job(process: subprocess.Popen) -> None:
        refused_processes.append(process)
        raise OSError("AssignProcessToJobObject failed (error 5)")

    monkeypatch.setattr(video, "kill_with_this_process", refuse_job)
    with pytest.raises(VideoCaptureFailed, match="could not tie ffmpeg"):
        record_test_pattern(PixelRect(0, 0, *VIDEO_SIZE_PX), tmp_path / VIDEO_FILE_NAME, tmp_path / "ffmpeg.log")
    assert refused_processes[0].poll() is not None, "ffmpeg is not left running"


def test_access_denied_reads_alive_and_missing_reads_dead(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_open_process(error_code: int) -> Callable[..., None]:
        def open_process(*_arguments: object) -> None:
            ctypes.set_last_error(error_code)

        return open_process

    monkeypatch.setattr(machine_lock._kernel32, "OpenProcess", fail_open_process(ERROR_ACCESS_DENIED))
    assert machine_lock.is_process_alive(os.getpid())
    monkeypatch.setattr(machine_lock._kernel32, "OpenProcess", fail_open_process(machine_lock.ERROR_INVALID_PARAMETER))
    assert not machine_lock.is_process_alive(os.getpid())


def test_reused_pid_leaves_the_lock_stale() -> None:
    owner_line: str = machine_lock.our_owner_line()
    started_text: str = owner_line.rsplit("started ", 1)[1]
    reused_pid_line: str = owner_line.replace(started_text, LONG_AGO_ISO)
    assert machine_lock.find_dead_owner_pid(owner_line) is None, "this live process owns its own line"
    assert machine_lock.find_dead_owner_pid(reused_pid_line) == os.getpid(), "created after the lock: a reused pid"


def test_garbled_start_time_reads_as_not_ours() -> None:
    owner_line: str = machine_lock.our_owner_line()
    started_text: str = owner_line.rsplit("started ", 1)[1]
    garbled_line: str = owner_line.replace(started_text, GARBLED_START_TIME)
    assert machine_lock.OUR_OWNER_PATTERN.match(garbled_line), "the line still reads as ours"
    assert machine_lock.find_dead_owner_pid(garbled_line) is None


def test_content_hashes_are_neither_scanned_nor_redacted() -> None:
    hex_name_patterns: dict[str, re.Pattern[str]] = identity_patterns({"machine name": HEX_MACHINE_NAME})
    state: dict[str, object] = {"document_sha256": f"00{HEX_MACHINE_NAME}11", "window_title": HEX_MACHINE_NAME}
    assert collect_json_strings(state) == [HEX_MACHINE_NAME]
    assert redact_json_values(state, hex_name_patterns) == {"document_sha256": f"00{HEX_MACHINE_NAME}11",
                                                            "window_title": "<machine name>"}


def test_any_failure_while_finishing_the_video_deletes_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video_path: Path = tmp_path / "video.mp4"
    video_path.write_bytes(b"not really a video")
    record: JourneyRecord = record_with_one_step(tmp_path, video_path)

    stopped_recording = SimpleNamespace(video_path=video_path, first_frame_unix_seconds=FIRST_FRAME_UNIX_SECONDS)

    def break_unexpectedly(*_arguments: object) -> None:
        raise ValueError("a bug while cutting frames")

    monkeypatch.setattr(supervisor, "check_real_frames", break_unexpectedly)
    supervisor.finish_video(record, tmp_path, stopped_recording)
    assert not video_path.exists() and record.video is None
    assert record.verdict == VERDICT_ENVIRONMENT and "video deleted: ValueError" in record.message


def test_game_inputs_hash_follows_meg_changes(tmp_path: Path) -> None:
    game_folder: Path = tmp_path / "corruption"
    (game_folder / "Data").mkdir(parents=True)
    meg: Path = game_folder / "Data" / "Config.meg"
    meg.write_bytes(b"meg")
    (game_folder / "Data" / "readme.txt").write_text("not a meg", encoding="utf-8")
    first: str = game_inputs_hash(game_folder, None)
    (game_folder / "Data" / "readme.txt").write_text("still not a meg, longer", encoding="utf-8")
    assert game_inputs_hash(game_folder, None) == first, "only megs count"
    os.utime(meg, ns=(meg.stat().st_atime_ns, meg.stat().st_mtime_ns + MTIME_STEP_NS))
    assert game_inputs_hash(game_folder, None) != first
    mod_folder: Path = tmp_path / "mod"
    (mod_folder / "Data" / "XML").mkdir(parents=True)
    with_mod: str = game_inputs_hash(game_folder, mod_folder)
    (mod_folder / "Data" / "XML" / "units.xml").write_text("<x/>", encoding="utf-8")
    assert game_inputs_hash(game_folder, mod_folder) != with_mod
