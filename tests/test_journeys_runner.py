"""Offscreen tests for the journey runner (tests/journeys/runner.py), the isolated window
(isolation.py) and journey 1's step list. No real input reaches the desktop: the steps here
act on nothing, and the foreground and scene freeze are stood in for."""

from __future__ import annotations

import sys

import pytest

if sys.platform != "win32":
    pytest.skip("Windows only: real input, job objects and the registry", allow_module_level=True)

import inspect
import json
import os
import re
import winreg
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget
from test_document_save import make_map  # noqa: F401  (fixture)
from test_ui_shells import app, fake_3d, make_window  # noqa: F401  (fixtures)

from tededit.document import MapDocument
from tededit.thumbnails.manager import ThumbnailManager
from tededit.ui import d3d_view, main_window
from tededit.ui.d3d_view import D3DTerrainView
from tededit.ui.main_window import MainWindow
from tededit.ui.minimap import Minimap
from tests.journeys import isolation, j01_first_land_map, runner, state_snapshot, stills
from tests.journeys.real_input import parse_key_chord
from tests.journeys.run_record import (
    VERDICT_ENVIRONMENT,
    VERDICT_FAILED,
    VERDICT_OK,
    JourneyRecord,
    read_journey_record,
    write_journey_record,
)
from tests.journeys.steps import ProofFailed, Step, wait_until

INVENTORY_PATH = Path(__file__).resolve().parents[1] / "docs" / "testing" / "feature-inventory.md"
# A coverage id is a backticked <area>.<feature> at the start of an inventory row's Feature cell.
INVENTORY_ID_PATTERN = re.compile(r"^\| `([a-z_]+\.[a-z_]+)` ", re.MULTILINE)
FIXTURE_MAP_CELLS = 14
RUN_TIMEOUT_SECONDS = 60
# Longer than an offscreen one-step run; a run still in exec() then is waiting on a prompt.
HANG_GUARD_MS = 10_000
OWNER_SETTINGS_ROOT_KEY = r"Software\tededit"
VK_OEM_4_OPEN_BRACKET = 0xDB
VK_OEM_6_CLOSE_BRACKET = 0xDD
# Editor internals the journeys read, with the journey code that reads each: a product rename
# must fail the default suite, not only a real journey run.
JOURNEY_WINDOW_ATTRIBUTES: dict[str, str] = {
    "_tasks": "runner.is_editor_idle",
    "_map_loading": "runner.is_editor_idle",
    "render_stats_timer": "scene_freeze._show_draw_count_only",
    "_show_render_stats": "scene_freeze._show_draw_count_only",
    "_poll_render_stats": "scene_freeze._restart_render_readout",
}
JOURNEY_MINIMAP_ATTRIBUTES: dict[str, str] = {
    "active": "runner.is_minimap_settled",
    "debounce": "runner.is_minimap_settled",
    "_running": "runner.is_minimap_settled",
    "_dirty": "runner.is_minimap_settled",
}
# Read from the class, or from d3d_view.py's source for the ones set on an instance: the
# offscreen suite has no Direct3D 9 view to build.
JOURNEY_D3D_VIEW_ATTRIBUTES: dict[str, str] = {
    "uploads_pending": "runner.is_editor_idle",
    "frame_status": "runner.PresentWatch",
    "_pixel_size": "stills.capture_view_without_particles",
    "_sync_scene": "stills.capture_view_without_particles",
    "_scene_draws": "stills.capture_view_without_particles",
    "_capture_leaves_out_particles": "stills.capture_view_without_particles",
    "renderer": "stills.capture_view_without_particles",
    "clear_colour": "stills.capture_view_without_particles",
    "request_frame": "stills.capture_view_without_particles",
    "_clock": "scene_freeze._pin_scene_clock",
}


@pytest.fixture
def map_window(make_window: Callable[[], MainWindow],  # noqa: F811
               make_map: Callable[..., tuple[MapDocument, bytes]]) -> MainWindow:  # noqa: F811
    window: MainWindow = make_window()
    document, _raw = make_map(FIXTURE_MAP_CELLS, FIXTURE_MAP_CELLS, lighting=True)
    assert window.open_map(document.path)
    window._replace_shell("modern")
    QApplication.processEvents()
    return window


def inventory_ids() -> set[str]:
    return set(INVENTORY_ID_PATTERN.findall(INVENTORY_PATH.read_text(encoding="utf-8")))


def test_journey_one_builds_steps_with_coverage_ids() -> None:
    known_ids: set[str] = inventory_ids()
    steps: list[Step] = j01_first_land_map.build_steps()
    assert j01_first_land_map.JOURNEY_ID == "j01" and j01_first_land_map.TITLE
    assert steps
    for step in steps:
        assert step.coverage_ids, f"{step.name!r} covers nothing"
        unknown: set[str] = set(step.coverage_ids) - known_ids
        assert not unknown, f"{step.name!r}: {unknown} are not inventory ids"
    sweep_flags: list[bool] = [step.name.startswith(runner.SWEEP_NAME_PREFIX) for step in steps]
    first_sweep: int = sweep_flags.index(True)
    assert all(sweep_flags[first_sweep:]), "sweep steps come last, after the journey proper"


def test_runner_finds_journey_one() -> None:
    assert runner.find_journey_module("j01") is j01_first_land_map


def test_brush_size_keys_parse() -> None:
    assert parse_key_chord("[") == ([], VK_OEM_4_OPEN_BRACKET)
    assert parse_key_chord("]") == ([], VK_OEM_6_CLOSE_BRACKET)


@contextmanager
def no_freeze(_window: MainWindow) -> Iterator[None]:
    """scene_freeze parks the real cursor, which an offscreen test must not move."""
    yield


def do_nothing(_window: MainWindow) -> None:
    pass


def fail_proof(_window: MainWindow) -> None:
    raise ProofFailed("the editor is not in the promised state")


def test_runner_writes_partial_record_on_failure(map_window: MainWindow, monkeypatch: pytest.MonkeyPatch,
                                                 tmp_path: Path) -> None:
    monkeypatch.setattr(runner, "is_window_foreground", lambda _window: True)
    monkeypatch.setattr(runner, "frozen_scene", no_freeze)
    steps: list[Step] = [
        Step("passes", ("files.new_land",), do_nothing, do_nothing),
        Step("fails its proof", ("files.save",), do_nothing, fail_proof),
        Step("never runs", ("files.revert",), do_nothing, do_nothing),
    ]
    run = runner.JourneyRun(map_window, "j99", steps, tmp_path, do_nothing)
    run.start()
    assert wait_until(lambda: run.exit_code is not None, RUN_TIMEOUT_SECONDS)
    assert run.exit_code == runner.EXIT_FAILED
    record: JourneyRecord = read_journey_record(tmp_path)
    assert record.verdict == VERDICT_FAILED
    assert [step.name for step in record.steps] == ["passes", "fails its proof"]
    assert [step.verdict for step in record.steps] == [VERDICT_OK, VERDICT_FAILED]
    assert "ProofFailed" in record.steps[1].message
    assert (tmp_path / runner.FINISHED_FILE_NAME).is_file(), "the supervisor's marker that the journey ended"
    step_started: dict[str, object] = json.loads((tmp_path / runner.STEP_STARTED_FILE_NAME).read_text(encoding="utf-8"))
    assert step_started["index"] == 1 and step_started["name"] == "fails its proof"
    assert step_started["started_unix_seconds"] == record.steps[1].started_unix_seconds
    for step in record.steps:
        assert step.still_png.is_file()
        assert step.still_png.with_suffix(stills.REGIONS_FILE_SUFFIX).is_file()
        assert {"document_sha256", "undo_labels", "selection_ids", "interface", "page", "window_title",
                "visible_text"} <= set(step.state)
        assert step.state["interface"] == "modern"


def test_editor_internals_the_journeys_read_still_exist(map_window: MainWindow) -> None:
    assert wait_until(lambda: runner.is_editor_idle(map_window), RUN_TIMEOUT_SECONDS), "the fixture map never settled"
    for name, reader in JOURNEY_WINDOW_ATTRIBUTES.items():
        assert hasattr(map_window, name), f"MainWindow.{name} is gone; tests/journeys/{reader} reads it"
    minimap: Minimap = map_window.shell.minimap
    for name, reader in JOURNEY_MINIMAP_ATTRIBUTES.items():
        assert hasattr(minimap, name), f"Minimap.{name} is gone; tests/journeys/{reader} reads it"
    view_module_source: str = inspect.getsource(d3d_view)
    for name, reader in JOURNEY_D3D_VIEW_ATTRIBUTES.items():
        is_named_in_module: bool = re.search(rf"\b{name}\b", view_module_source) is not None
        is_present: bool = hasattr(D3DTerrainView, name) or is_named_in_module
        assert is_present, f"D3DTerrainView.{name} is gone; tests/journeys/{reader} reads it"


def test_visible_text_holds_the_modern_status_message(map_window: MainWindow) -> None:
    map_window.statusBar().showMessage("Saved first_land.ted; backup kept")
    QApplication.processEvents()
    assert "Saved first_land.ted; backup kept" in state_snapshot.collect_visible_text(map_window)


def offscreen_run(window: MainWindow, steps: list[Step], out_folder: Path,
                  monkeypatch: pytest.MonkeyPatch) -> runner.JourneyRun:
    """Run ``steps`` to the end with the foreground and the scene freeze stood in for."""
    monkeypatch.setattr(runner, "is_window_foreground", lambda _window: True)
    monkeypatch.setattr(runner, "frozen_scene", no_freeze)
    run = runner.JourneyRun(window, "j99", steps, out_folder, do_nothing)
    run.start()
    assert wait_until(lambda: run.exit_code is not None, RUN_TIMEOUT_SECONDS)
    return run


def test_partial_record_reads_failed_until_the_run_ends(map_window: MainWindow, monkeypatch: pytest.MonkeyPatch,
                                                         tmp_path: Path) -> None:
    verdicts_seen: list[str] = []

    def read_verdict_so_far(_window: MainWindow) -> None:
        verdicts_seen.append(read_journey_record(tmp_path).verdict)

    steps: list[Step] = [Step("first", ("files.new_land",), do_nothing, do_nothing),
                         Step("second", ("files.save",), read_verdict_so_far, do_nothing)]
    run: runner.JourneyRun = offscreen_run(map_window, steps, tmp_path, monkeypatch)
    assert verdicts_seen == [VERDICT_FAILED], "a run killed after step 1 must not read as passed"
    assert run.exit_code == runner.EXIT_OK
    assert read_journey_record(tmp_path).verdict == VERDICT_OK


class _RaisingSlot(QObject):
    """A timer slot that raises, as an editor slot can: Qt prints the error and drops it."""

    def __init__(self) -> None:
        super().__init__()
        self.has_run: bool = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._on_timer_timeout)
        self._timer.start(0)

    def _on_timer_timeout(self) -> None:
        self.has_run = True
        raise ValueError("an editor slot broke")


def test_slot_error_during_act_fails_the_step(map_window: MainWindow, monkeypatch: pytest.MonkeyPatch,
                                              tmp_path: Path) -> None:
    raising_slots: list[_RaisingSlot] = []

    def start_raising_slot(_window: MainWindow) -> None:
        raising_slots.append(_RaisingSlot())
        assert wait_until(lambda: raising_slots[0].has_run, RUN_TIMEOUT_SECONDS)

    steps: list[Step] = [Step("a slot raises", ("files.new_land",), start_raising_slot, do_nothing)]
    run: runner.JourneyRun = offscreen_run(map_window, steps, tmp_path, monkeypatch)
    assert run.exit_code == runner.EXIT_FAILED
    message: str = read_journey_record(tmp_path).steps[0].message
    assert "SlotError" in message and "an editor slot broke" in message, message


def test_failure_outside_a_step_still_ends_the_run(map_window: MainWindow, monkeypatch: pytest.MonkeyPatch,
                                                  tmp_path: Path) -> None:
    finished_calls: list[bool] = []

    def refuse_write(_record: JourneyRecord, _folder: Path) -> Path:
        raise PermissionError("journey.json is locked")

    monkeypatch.setattr(runner, "is_window_foreground", lambda _window: True)
    monkeypatch.setattr(runner, "frozen_scene", no_freeze)
    monkeypatch.setattr(runner, "write_journey_record", refuse_write)
    steps: list[Step] = [Step("passes", ("files.new_land",), do_nothing, do_nothing)]
    run = runner.JourneyRun(map_window, "j99", steps, tmp_path, lambda: finished_calls.append(True))
    run.start()
    assert wait_until(lambda: run.exit_code is not None, RUN_TIMEOUT_SECONDS)
    assert run.exit_code == runner.EXIT_ENVIRONMENT
    assert finished_calls == [True]


def test_run_ending_with_unsaved_edits_closes_without_a_prompt(map_window: MainWindow,
                                                                monkeypatch: pytest.MonkeyPatch,
                                                                tmp_path: Path) -> None:
    """A failed step can leave edits unsaved. Qt 6's quit() closes the window first, so a
    real unsaved-changes prompt there blocked exec() until the supervisor killed the editor."""
    prompt_titles: list[str] = []

    def refuse_close(_parent: QWidget, title: str, *_args: object) -> QMessageBox.StandardButton:
        prompt_titles.append(title)
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "question", refuse_close)
    monkeypatch.setattr(MapDocument, "dirty", property(lambda _document: True))
    monkeypatch.setattr(runner, "is_window_foreground", lambda _window: True)
    monkeypatch.setattr(runner, "frozen_scene", no_freeze)
    monkeypatch.setattr(runner, "prepare_journey_folder", lambda _journey_id: tmp_path / "isolated")
    monkeypatch.setattr(runner, "make_isolated_window", lambda _root: map_window)
    monkeypatch.setattr(runner, "prepare_window", do_nothing)
    failing_steps: list[Step] = [Step("fails its proof", ("files.save",), do_nothing, fail_proof)]
    monkeypatch.setattr(runner, "find_journey_module",
                        lambda _journey_id: SimpleNamespace(build_steps=lambda: failing_steps))
    # exit(), not quit(): quit() would ask the refusing window again and keep the loop running.
    hang_guard = QTimer()
    hang_guard.setSingleShot(True)
    hang_guard.timeout.connect(QApplication.exit)
    hang_guard.start(HANG_GUARD_MS)
    try:
        assert runner.run_journey("j99", tmp_path / "out") == runner.EXIT_FAILED
    finally:
        hang_guard.stop()
        # Closing the last window inside exec() posted an automatic Quit that quit() left queued.
        # Delivered later, outside exec(), it sets the thread's quit flag, and every QEventLoop
        # in the rest of this pytest worker then returns at once.
        QCoreApplication.removePostedEvents(QApplication.instance(), QEvent.Type.Quit)
    assert prompt_titles == [], "the run's end met a real unsaved-changes prompt"


def test_setup_failure_records_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def locked_folder(_journey_id: str) -> Path:
        raise PermissionError(r"a previous editor holds %PUBLIC%\Documents\TED-Edit\journey-workspace\j01")

    monkeypatch.setattr(runner, "prepare_journey_folder", locked_folder)
    assert runner.run_journey("j01", tmp_path) == runner.EXIT_ENVIRONMENT
    record: JourneyRecord = read_journey_record(tmp_path)
    assert record.verdict == VERDICT_ENVIRONMENT and record.steps == []
    assert (tmp_path / runner.FINISHED_FILE_NAME).is_file(), "a failed setup ends the journey too"


def test_stale_ok_record_cannot_survive_a_setup_crash(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    write_journey_record(JourneyRecord("j01", [], None, VERDICT_OK, ""), tmp_path)

    def crash_hard(_journey_id: str) -> Path:
        raise SystemExit("the process dies in setup")  # not an Exception: nothing records it

    monkeypatch.setattr(runner, "prepare_journey_folder", crash_hard)
    with pytest.raises(SystemExit):
        runner.run_journey("j01", tmp_path)
    assert read_journey_record(tmp_path).verdict == VERDICT_FAILED


def test_present_watch_counts_blank_skips_apart_from_errors() -> None:
    watch = runner.PresentWatch()
    for _attempt in range(runner.BLANK_SKIPS_FOR_DISPLAY_ASLEEP):
        watch._on_view_frame_status(runner.FRAME_SKIPPED_PREFIX + " ")
    assert watch.blank_skip_streak == runner.BLANK_SKIPS_FOR_DISPLAY_ASLEEP and not watch.renderer_error
    watch._on_view_frame_status(runner.FRAME_SKIPPED_PREFIX + " device lost")
    assert watch.renderer_error == "device lost"
    watch._on_view_frame_status(runner.PRESENTED_STATUS)
    assert watch.has_presented and watch.blank_skip_streak == 0


def owner_registry_values() -> dict[str, object]:
    """Every value under HKCU\\Software\\tededit, read only, keyed by subkey path and name."""
    values: dict[str, object] = {}
    pending_keys: list[str] = [OWNER_SETTINGS_ROOT_KEY]
    while pending_keys:
        key_path: str = pending_keys.pop()
        try:
            key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path, 0, winreg.KEY_READ)
        except FileNotFoundError:
            continue  # no owner settings on this machine: nothing to change
        with key:
            subkey_count, value_count, _modified = winreg.QueryInfoKey(key)
            pending_keys.extend(f"{key_path}\\{winreg.EnumKey(key, index)}" for index in range(subkey_count))
            for index in range(value_count):
                name, value, _value_type = winreg.EnumValue(key, index)
                values[f"{key_path}\\{name}"] = value
    return values


def test_isolated_window_does_not_touch_registry(app: QApplication, fake_3d: type,  # noqa: F811
                                                 monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The real proof is the settings file name: the window's QSettings is the ini under root.
    tests/conftest.py already keeps every test window off the registry, so the registry
    comparison below only catches a write that bypasses main_window.QSettings. It reads the key
    with winreg: a registry-backed QSettings in a test breaks test_settings_isolation."""
    # Everything make_isolated_window redirects process-wide is put back after the test.
    monkeypatch.setattr(main_window, "QSettings", main_window.QSettings)
    monkeypatch.setattr(ThumbnailManager, "_spawn", ThumbnailManager._spawn)
    for variable in isolation.PROFILE_FOLDERS:
        monkeypatch.setenv(variable, os.environ.get(variable, ""))
    # Offscreen: no game data load, so the window settles at once.
    monkeypatch.setattr(isolation, "read_owner_game_folder", lambda: "")
    monkeypatch.setattr(main_window, "find_game_roots", list)
    registry_before: dict[str, object] = owner_registry_values()

    window: MainWindow = isolation.make_isolated_window(tmp_path)
    QApplication.processEvents()
    assert Path(window.settings.fileName()) == tmp_path / isolation.SETTINGS_FILE_NAME
    assert window.settings.value("terrainRenderer") == isolation.DIRECT3D9_RENDERER
    assert isolation.output_folder(window).is_dir()
    assert os.environ["LOCALAPPDATA"] == str(tmp_path / isolation.PROFILE_FOLDERS["LOCALAPPDATA"])
    runner.close_discarding_changes(window)
    window.deleteLater()
    QApplication.processEvents()

    assert owner_registry_values() == registry_before


def test_owner_game_folder_is_read_without_writing() -> None:
    registry_before: dict[str, object] = owner_registry_values()
    game_folder: str = isolation.read_owner_game_folder()
    assert isinstance(game_folder, str)
    assert owner_registry_values() == registry_before
