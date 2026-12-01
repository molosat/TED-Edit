"""The editor side of a journey run: sets up the isolated window, runs the journey's steps one
per QTimer callback on the application's event loop, and after each step writes its still,
state snapshot and verdict to journey.json. It judges nothing against a baseline and records
no video (the supervisor does both); stills.py and state_snapshot.py make what a step records.

Entry point: ``py -3.12 -m tests.journeys.runner <journey_id> <out_folder> [--wait-for-go]``;
the exit code is EXIT_OK, EXIT_FAILED or EXIT_ENVIRONMENT. From the start of the run until it
ends, journey.json says ``failed``, so a run killed midway never reads as passed.

Handshake with the supervisor (supervisor.py), through files in <out_folder>: once the window
is placed, the runner writes WINDOW_PLACED_FILE_NAME (``{"client_rect": [x, y, width,
height]}``, screen pixels of the client area). With --wait-for-go it then keeps the event loop
turning until the supervisor creates GO_FILE_NAME (video recording has its first frame), and
only then starts the first step. Before each step acts, the runner writes STEP_STARTED_FILE_NAME
(index, name, started_unix_seconds, not_footage), so a supervisor whose editor died mid-step
knows which step was on screen. After its final journey.json write, whatever the verdict (setup
failures included), the runner creates FINISHED_FILE_NAME: the journey has ended and the
process only has to close the window and exit, so a supervisor that then sees no exit kills it
without calling the journey hung."""

from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import os
import shutil
import sys
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import ModuleType, TracebackType
from unittest.mock import patch

from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

from tededit.ui.d3d_view import D3DTerrainView
from tededit.ui.main_window import MainWindow
from tededit.ui.minimap import Minimap
from tededit.ui.timers import call_later

from .isolation import (
    JOURNEYS_ROOT,
    WINDOW_HEIGHT_PX,
    WINDOW_WIDTH_PX,
    make_isolated_window,
)
from .real_input import ForegroundRefused, bring_window_to_foreground
from .run_record import (
    MS_PER_SECOND,
    STILLS_FOLDER_NAME,
    VERDICT_ENVIRONMENT,
    VERDICT_FAILED,
    VERDICT_OK,
    JourneyRecord,
    StepRecord,
    write_journey_record,
)
from .scene_freeze import frozen_scene
from .state_snapshot import snapshot_state
from .steps import Step, is_window_foreground, wait_until
from .stills import compose_still, write_regions

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_ENVIRONMENT = 2
EXIT_CODES: dict[str, int] = {VERDICT_OK: EXIT_OK, VERDICT_FAILED: EXIT_FAILED, VERDICT_ENVIRONMENT: EXIT_ENVIRONMENT}
# journey.json's verdict while steps remain: a killed run must not read as passed.
IN_PROGRESS_VERDICT = VERDICT_FAILED

STILL_FILE_SUFFIX = ".png"
# Stills sort by step: 000.png, 001.png, ...
STILL_INDEX_DIGITS = 3
JOURNEY_MODULE_PACKAGE = "tests.journeys"
# The handshake files in the out folder (see the module docstring).
WINDOW_PLACED_FILE_NAME = "window_placed.json"
GO_FILE_NAME = "go"
STEP_STARTED_FILE_NAME = "step_started.json"
FINISHED_FILE_NAME = "finished"
PARTIAL_FILE_SUFFIX = ".partial"
# Stands for the out folder in messages: it sits under the owner's profile.
OUT_FOLDER_PLACEHOLDER = "<journey folder>"
GO_TIMEOUT_SECONDS = 60
# Sweep steps record the remaining options of a tool once each; the report groups them.
SWEEP_NAME_PREFIX = "Sweep: "

IDLE_TIMEOUT_SECONDS = 60
WINDOW_READY_TIMEOUT_SECONDS = 60
# The 3D view presents about 30 times a second even when idle; a fresh status comes at once.
PRESENT_TIMEOUT_SECONDS = 5
# The D3D view reports every frame as "Presented" or "Frame skipped: <renderer error>". A skip
# with no error (S_PRESENT_OCCLUDED) this many times in a row means the display is asleep.
PRESENTED_STATUS = "Presented"
FRAME_SKIPPED_PREFIX = "Frame skipped:"
BLANK_SKIPS_FOR_DISPLAY_ASLEEP = 3
# Kinds of window task that are the thumbnail worker's, not the map's: they never settle
# while thumbnails stay placeholders.
THUMBNAIL_TASK_KINDS: frozenset[str] = frozenset({"thumbnails", "thumbnail_sources"})

HWND_TOPMOST = -1
SWP_NOSIZE = 0x1
SWP_NOMOVE = 0x2
SWP_NOACTIVATE = 0x10


class EnvironmentFailure(Exception):
    """The machine, not the editor, broke the step: lost foreground, display asleep."""


class SlotError(Exception):
    """An exception escaped an editor slot or timer while a step ran (Qt printed and dropped it)."""


class PresentWatch:
    """Counts the 3D view's presentation reports. Follows whichever view the window shows,
    since a renderer recovery replaces the view."""

    def __init__(self) -> None:
        self.status_count: int = 0
        self.has_presented: bool = False
        self.blank_skip_streak: int = 0
        self.renderer_error: str = ""
        self._view: D3DTerrainView | None = None

    def follow(self, view: D3DTerrainView) -> None:
        if view is self._view:
            return
        self._view = view
        view.frame_status.connect(self._on_view_frame_status)

    def _on_view_frame_status(self, status: str) -> None:
        self.status_count += 1
        self.has_presented = status == PRESENTED_STATUS
        if self.has_presented:
            self.blank_skip_streak = 0
            return
        error: str = status.removeprefix(FRAME_SKIPPED_PREFIX).strip()
        if error:
            self.renderer_error = error
        else:
            self.blank_skip_streak += 1


def check_presenting(window: MainWindow, watch: PresentWatch) -> None:
    """Wait for a fresh report from the 3D view: a present passes; skips with no error mean the
    display is asleep (environment); a skip with a renderer error fails the step."""
    view: QWidget | None = window.terrain_view
    if not isinstance(view, D3DTerrainView):
        return  # prepare_window required Direct3D 9; a view being replaced has no frames to judge
    watch.follow(view)
    reports_before: int = watch.status_count
    watch.renderer_error = ""

    def has_fresh_verdict() -> bool:
        has_fresh_report: bool = watch.status_count > reports_before
        is_decided: bool = (watch.has_presented or bool(watch.renderer_error)
                            or watch.blank_skip_streak >= BLANK_SKIPS_FOR_DISPLAY_ASLEEP)
        return has_fresh_report and is_decided

    wait_until(has_fresh_verdict, PRESENT_TIMEOUT_SECONDS)
    if watch.status_count > reports_before and watch.has_presented:
        return
    if watch.renderer_error:
        raise RuntimeError(f"the 3D view skipped a frame: {watch.renderer_error}")
    if watch.blank_skip_streak:
        raise EnvironmentFailure(f"the display is asleep: {watch.blank_skip_streak} frames skipped with no error")
    raise EnvironmentFailure(f"the 3D view reported no frame within {PRESENT_TIMEOUT_SECONDS} s")


@contextmanager
def collected_slot_errors() -> Iterator[list[str]]:
    """Collect a one-line summary of every exception Qt hands to sys.excepthook meanwhile.
    The previous hook still runs (the traceback stays in the log) and is restored after."""
    summaries: list[str] = []
    previous_hook: Callable[..., object] = sys.excepthook

    def collect(error_type: type[BaseException], error: BaseException, trace: TracebackType | None) -> None:
        summaries.append(summarise_exception(error_type, error, trace))
        previous_hook(error_type, error, trace)

    sys.excepthook = collect
    try:
        yield summaries
    finally:
        sys.excepthook = previous_hook


def summarise_exception(error_type: type[BaseException], error: BaseException, trace: TracebackType | None) -> str:
    summary: str = "".join(traceback.format_exception_only(error_type, error)).strip()
    if trace is None:
        return summary
    innermost: traceback.FrameSummary = traceback.extract_tb(trace)[-1]
    return f"{summary} (at {Path(innermost.filename).name}:{innermost.lineno} in {innermost.name})"


class JourneyRun:
    """Runs ``steps`` on ``window``, one per event-loop turn, and records each in ``out_folder``.
    ``exit_code`` is None until the run ends; ``finished`` is called then, whatever happened."""

    def __init__(self, window: MainWindow, journey_id: str, steps: list[Step], out_folder: Path,
                 finished: Callable[[], None]) -> None:
        self.window: MainWindow = window
        self.steps: list[Step] = steps
        self.out_folder: Path = out_folder
        self.finished: Callable[[], None] = finished
        self.record = JourneyRecord(journey_id, [], None, IN_PROGRESS_VERDICT, "")
        self.exit_code: int | None = None
        self.present_watch = PresentWatch()
        (out_folder / STILLS_FOLDER_NAME).mkdir(parents=True, exist_ok=True)

    def start(self) -> None:
        call_later(0, self.window, self._run_next_step)

    def _run_next_step(self) -> None:
        """A QTimer callback: an exception escaping it would be dropped by Qt and leave exec()
        running forever, so every failure here ends the run."""
        try:
            self._advance()
        except OSError as exc:
            self._finish(VERDICT_ENVIRONMENT, exc)
        except Exception as exc:  # noqa: BLE001 - ends the run as failed; _finish prints the traceback
            self._finish(VERDICT_FAILED, exc)

    def _advance(self) -> None:
        index: int = len(self.record.steps)
        if index == len(self.steps):
            self._finish(VERDICT_OK)
            return
        step_record: StepRecord = self._run_step(index, self.steps[index])
        self.record.steps.append(step_record)
        write_journey_record(self.record, self.out_folder)
        if step_record.verdict != VERDICT_OK:
            self._finish(step_record.verdict)
            return
        call_later(0, self.window, self._run_next_step)

    def _run_step(self, index: int, step: Step) -> StepRecord:
        still_path: Path = self.out_folder / STILLS_FOLDER_NAME / f"{index:0{STILL_INDEX_DIGITS}d}{STILL_FILE_SUFFIX}"
        record = StepRecord(index, step.name, step.coverage_ids, still_path, None, {}, 0.0, VERDICT_OK, "",
                            started_unix_seconds=time.time(), not_footage=step.not_footage)
        started_seconds: float = time.perf_counter()
        write_json_atomically(self.out_folder / STEP_STARTED_FILE_NAME,
                              {"index": index, "name": step.name, "started_unix_seconds": record.started_unix_seconds,
                               "not_footage": step.not_footage})
        try:
            self._check_environment()
            self._act_and_settle(step)
            self._check_environment()
            self._record_still_and_state(record)
            step.prove(self.window)
        except (EnvironmentFailure, ForegroundRefused) as exc:
            record.verdict, record.message = VERDICT_ENVIRONMENT, f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # noqa: BLE001 - any editor or step failure fails the step; the message carries it
            record.verdict, record.message = VERDICT_FAILED, f"{type(exc).__name__}: {exc}"
            self._record_failure_still(record)
        record.duration_ms = (time.perf_counter() - started_seconds) * MS_PER_SECOND
        return record

    def _act_and_settle(self, step: Step) -> None:
        with collected_slot_errors() as slot_errors:
            step.act(self.window)
            if not wait_until(lambda: is_editor_idle(self.window), IDLE_TIMEOUT_SECONDS):
                raise TimeoutError(f"the editor did not settle within {IDLE_TIMEOUT_SECONDS} s")
        if slot_errors:
            raise SlotError(f"{slot_errors[0]} ({len(slot_errors)} in all)")

    def _check_environment(self) -> None:
        if not is_window_foreground(self.window):
            raise EnvironmentFailure("the editor window lost the foreground")
        check_presenting(self.window, self.present_watch)

    def _record_still_and_state(self, record: StepRecord) -> None:
        # The state first: the freeze clears the status message, which visible_text must hold.
        record.state = snapshot_state(self.window)
        with frozen_scene(self.window):
            compose_still(self.window).save(str(record.still_png))
            write_regions(self.window, record.still_png)

    def _record_failure_still(self, record: StepRecord) -> None:
        """A failed step's still and state, if the still was not taken yet, for the report.
        A failure here is added to the message; the step has failed already."""
        if record.still_png.exists():
            return
        try:
            self._record_still_and_state(record)
        except Exception as exc:  # noqa: BLE001 - reported in the message, never swallowed
            record.message += f"; no still: {type(exc).__name__}: {exc}"

    def _finish(self, verdict: str, cause: BaseException | None = None) -> None:
        if self.exit_code is not None:
            return  # already finished; a failure while finishing was reported there
        self.exit_code = EXIT_CODES[verdict]
        if cause is not None:
            traceback.print_exception(cause, file=sys.stderr)
            self.record.message = describe_cause(cause, self.out_folder)
        try:
            self.record.verdict = verdict
            write_journey_record(self.record, self.out_folder)
        except OSError:
            traceback.print_exc(file=sys.stderr)
            self.exit_code = EXIT_ENVIRONMENT
        except Exception:  # noqa: BLE001 - printed; the run still has to end
            traceback.print_exc(file=sys.stderr)
            self.exit_code = EXIT_FAILED
        finally:
            mark_journey_finished(self.out_folder)
            self.finished()


def is_editor_idle(window: MainWindow) -> bool:
    """No map work in flight: no window task but the thumbnail worker's, no object uploads,
    no minimap render pending."""
    map_tasks: list[tuple[object, ...]] = [key for key in window._tasks if key[0] not in THUMBNAIL_TASK_KINDS]
    view: QWidget | None = window.terrain_view
    uploads_pending: bool = isinstance(view, D3DTerrainView) and view.uploads_pending()
    return not map_tasks and not uploads_pending and not window._map_loading() and is_minimap_settled(window)


def is_minimap_settled(window: MainWindow) -> bool:
    """No minimap render waits on its debounce timer or runs in the thread pool. The slot
    thumbnails arrive as a window task and recolour the minimap after that task is done, so
    without this wait a still taken after a map replace could show either colouring."""
    minimap: Minimap | None = getattr(window.shell, "minimap", None)  # Legacy has no minimap
    if minimap is None or not minimap.active:
        return True
    return not minimap.debounce.isActive() and minimap._running is None and not minimap._dirty


def find_journey_module(journey_id: str) -> ModuleType:
    """The journey file ``<journey_id>_<slug>.py`` beside this one, imported."""
    matches: list[Path] = sorted(Path(__file__).parent.glob(f"{journey_id}_*.py"))
    if len(matches) != 1:
        raise ValueError(f"expected one journey file for {journey_id!r}, found {[path.name for path in matches]}")
    module: ModuleType = importlib.import_module(f"{JOURNEY_MODULE_PACKAGE}.{matches[0].stem}")
    if module.JOURNEY_ID != journey_id:
        raise ValueError(f"{matches[0].name} declares JOURNEY_ID {module.JOURNEY_ID!r}")
    return module


def prepare_journey_folder(journey_id: str) -> Path:
    """A fresh %PUBLIC%\\Documents\\TED-Edit\\journey-workspace\\<journey_id> folder for this run. One fixed name per journey
    keeps the paths the editor shows (status bar, Recent files) the same from run to run."""
    folder: Path = JOURNEYS_ROOT / journey_id
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    return folder


def keep_window_on_top(window: MainWindow) -> None:
    """HWND_TOPMOST without activation, as the native tests do: another application's window
    cannot cover the editor, and Qt does not recreate the native window."""
    hwnd = ctypes.c_void_p(int(window.winId()))
    flags: int = SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE
    if not ctypes.windll.user32.SetWindowPos(hwnd, ctypes.c_void_p(HWND_TOPMOST), 0, 0, 0, 0, flags):
        raise OSError(f"SetWindowPos(HWND_TOPMOST) failed (error {ctypes.GetLastError()})")


def prepare_window(window: MainWindow) -> None:
    """Wait for Modern and its Direct3D 9 view at full size, keep the window on top and take
    the foreground (which sends Esc, so the menu bar is not left in keyboard mode)."""
    def is_ready() -> bool:
        has_3d_outcome: bool = window.terrain_view is not None or bool(window.renderer_failure)
        return window.shell.name == "modern" and has_3d_outcome

    if not wait_until(is_ready, WINDOW_READY_TIMEOUT_SECONDS):
        raise EnvironmentFailure(f"the window was not ready within {WINDOW_READY_TIMEOUT_SECONDS} s")
    if not isinstance(window.terrain_view, D3DTerrainView):
        raise EnvironmentFailure(f"Direct3D 9 is unavailable: {window.renderer_failure or 'another renderer started'}")
    size_matches: bool = window.width() == WINDOW_WIDTH_PX and window.height() == WINDOW_HEIGHT_PX
    if not size_matches:
        raise EnvironmentFailure(f"the window is {window.width()}x{window.height()}, not {WINDOW_WIDTH_PX}x"
                                 f"{WINDOW_HEIGHT_PX}; the screen's work area is {window.screen().availableGeometry()}")
    keep_window_on_top(window)
    bring_window_to_foreground(window)


def close_discarding_changes(window: MainWindow) -> None:
    """Close ``window``, answering every unsaved-changes prompt with Discard as the native
    tests do, so the end of a run never waits for a person."""
    for controller in (window.controllers.cinematics, window.controllers.events):
        controller.prompts.ask = _answer_discard
    with patch.object(QMessageBox, "question", _answer_discard_button):
        window.close()


def close_and_quit(window: MainWindow, application: QApplication) -> None:
    """Qt 6's quit() closes every window first: a failed step can leave edits unsaved, and
    the unsaved-changes prompt that close raises must be answered here, not left waiting."""
    close_discarding_changes(window)
    application.quit()


def _answer_discard(*_args: object, **_kwargs: object) -> str:
    return "Discard"


def _answer_discard_button(*_args: object, **_kwargs: object) -> QMessageBox.StandardButton:
    return QMessageBox.StandardButton.Discard


def end_failed_setup(record: JourneyRecord, out_folder: Path, window: MainWindow | None, verdict: str,
                     cause: BaseException) -> int:
    """Record a run that never reached its first step, close what was built, and give the
    exit code: environment for machine causes, failed for editor exceptions."""
    traceback.print_exception(cause, file=sys.stderr)
    record.verdict = verdict
    record.message = f"setup: {describe_cause(cause, out_folder)}"
    exit_code: int = EXIT_CODES[verdict]
    try:
        write_journey_record(record, out_folder)
    except OSError:
        traceback.print_exc(file=sys.stderr)
        exit_code = EXIT_ENVIRONMENT
    mark_journey_finished(out_folder)
    if window is not None:
        close_discarding_changes(window)
    return exit_code


def describe_cause(cause: BaseException, out_folder: Path) -> str:
    """The cause's one-line summary for journey.json, the out folder's path replaced."""
    summary: str = summarise_exception(type(cause), cause, cause.__traceback__)
    return summary.replace(str(out_folder), OUT_FOLDER_PLACEHOLDER)


def write_json_atomically(path: Path, value: dict[str, object]) -> None:
    """Write to a temporary name and rename, so the supervisor never reads half a file."""
    partial_path: Path = path.with_name(path.name + PARTIAL_FILE_SUFFIX)
    partial_path.write_text(json.dumps(value) + "\n", encoding="utf-8")
    os.replace(partial_path, path)


def mark_journey_finished(out_folder: Path) -> None:
    """The handshake's last file, after the final journey.json write."""
    try:
        (out_folder / FINISHED_FILE_NAME).touch()
    except OSError:
        # Printed, not raised: the run must still end. A supervisor that sees no marker and
        # no exit reports a hang, which is then what the editor log explains.
        traceback.print_exc(file=sys.stderr)


def write_window_placed(window: MainWindow, out_folder: Path) -> None:
    """The handshake's first file."""
    client_rect: list[int] = [window.geometry().x(), window.geometry().y(), window.width(), window.height()]
    write_json_atomically(out_folder / WINDOW_PLACED_FILE_NAME, {"client_rect": client_rect})


def wait_for_go(out_folder: Path) -> None:
    """Keep the window painting until the supervisor's go file appears."""
    go_path: Path = out_folder / GO_FILE_NAME
    if not wait_until(go_path.exists, GO_TIMEOUT_SECONDS):
        raise EnvironmentFailure(f"the supervisor gave no go within {GO_TIMEOUT_SECONDS} s")


def run_journey(journey_id: str, out_folder: Path, waits_for_go: bool = False) -> int:
    out_folder.mkdir(parents=True, exist_ok=True)
    record = JourneyRecord(journey_id, [], None, IN_PROGRESS_VERDICT, "")
    # At once, so a stale ``ok`` journey.json in a reused folder cannot survive a crash in setup.
    write_journey_record(record, out_folder)
    application: QApplication = QApplication.instance() or QApplication(sys.argv)
    window: MainWindow | None = None
    try:
        steps: list[Step] = find_journey_module(journey_id).build_steps()
        # A previous editor still holding files here makes the wipe fail: an OSError, the machine's.
        window = make_isolated_window(prepare_journey_folder(journey_id))
        prepare_window(window)
        write_window_placed(window, out_folder)
        if waits_for_go:
            wait_for_go(out_folder)
        run = JourneyRun(window, journey_id, steps, out_folder, partial(close_and_quit, window, application))
    except (EnvironmentFailure, OSError) as exc:
        return end_failed_setup(record, out_folder, window, VERDICT_ENVIRONMENT, exc)
    except Exception as exc:  # noqa: BLE001 - an editor exception during setup fails the run
        return end_failed_setup(record, out_folder, window, VERDICT_FAILED, exc)
    run.start()
    application.exec()
    if run.exit_code is None:
        print(f"journey {journey_id}: the event loop ended before the journey did", file=sys.stderr)
        return EXIT_FAILED
    return run.exit_code


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Run one journey in this process's editor window.")
    parser.add_argument("journey_id", help="the journey file's prefix, e.g. j01")
    parser.add_argument("out_folder", type=Path, help="where journey.json and the stills go")
    parser.add_argument("--wait-for-go", action="store_true",
                        help="wait for the supervisor's go file before the first step")
    parsed: argparse.Namespace = parser.parse_args(arguments)
    return run_journey(parsed.journey_id, parsed.out_folder, parsed.wait_for_go)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
