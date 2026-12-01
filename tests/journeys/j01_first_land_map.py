"""Journey 1, "First land map": New Land 5x5, the Overhead camera, Raise/Lower/Smooth strokes,
the [ and ] brush size keys, Undo and Redo, Save As through the native dialog, Save with its
backup, Revert, reopen from Recent files, then a sweep over the Height tool's other brush
options in the context bar and Tool details. Each step acts with real input and proves itself
from editor state; the runner takes the stills.
Spec: the design notes, "Journeys" item 1.

Acts record what later proofs compare against in _JourneyMemory; proofs only read it."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QPoint
from PySide6.QtGui import QAction

from tededit.camera_math import overhead, same_pose
from tededit.controllers.schema import Setting
from tededit.controllers.terrain import WHEEL_FACTOR, HeightController
from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow
from tededit.ui.shells.right_panel import RightPanel

from .controls import map_point_to_screen, resolve_widget
from .isolation import output_folder
from .native_save_dialog import save_through_native_dialog
from .real_input import click, drag, press_keys, type_text
from .steps import (
    ModalButtonClicker,
    ProofFailed,
    Step,
    click_command,
    click_menu_action,
    wait_until,
)

JOURNEY_ID = "j01"
TITLE = "First land map"

# Coverage ids: rows of docs/testing/feature-inventory.md.
NEW_LAND = "files.new_land"
RECENT_FILES = "files.recent_files"
SAVE = "files.save"
SAVE_AS = "files.save_as"
REVERT = "files.revert"
UNDO_REDO = "edit.undo_redo"
CAMERA_MODES = "view.camera_modes"
HEIGHT_BRUSHES = "height.brushes"
BRUSH_SIZE = "height.brush_size"

# New Land's dialog opens at 5x5 patches; the journey keeps that default.
LAND_PATCHES = 5
CELLS_PER_PATCH = 31
WORLD_UNITS_PER_CELL = 20.0
LAND_VERTICES_PER_SIDE = LAND_PATCHES * CELLS_PER_PATCH + 1
MAP_CENTRE_WORLD_UNITS = LAND_PATCHES * CELLS_PER_PATCH * WORLD_UNITS_PER_CELL / 2
STROKE_HALF_LENGTH_WORLD_UNITS = 300.0
# Raise and Lower strokes run in rows this far apart; Smooth crosses both.
STROKE_ROW_SPACING_WORLD_UNITS = 250.0
STROKE_DURATION_MS = 1200

SAVED_MAP_NAME = "first_land.ted"
MODAL_ANSWER_TIMEOUT_SECONDS = 30
NEW_LAND_DIALOG_TITLE = "New Land"
REVERT_DIALOG_TITLE = "Revert map"
UNTITLED_TITLE_PREFIX = "Untitled"
OVERHEAD_MODE = "Overhead"
OVERHEAD_BUTTON = "camera.mode.Overhead"

# Falloff and shape are not ranked into the Modern context bar; Tool details shows them.
TOOL_DETAILS_BUTTON = "toolDetails"
OPERATION_FIELD = "height.operation.combo"
SHAPE_FIELD = "height.shape.combo"
FALLOFF_FIELD = "height.falloff.combo"
STRENGTH_FIELD = "height.strength.inner"
RADIUS_FIELD = "height.radius.inner"
# The radius setting keeps two decimals, so a scaled radius is rounded to 0.01.
RADIUS_TOLERANCE = 0.01

StrokePath = tuple[tuple[float, float], tuple[float, float]]


@dataclass
class _JourneyMemory:
    """What later proofs compare against. Acts write it; proofs only read it."""

    heights_before_stroke: str = ""
    heights_before_undo: str = ""
    undo_count_before_stroke: int = 0
    radius_before_key: float = 0.0
    saved_heights: str = ""


def build_steps() -> list[Step]:
    memory = _JourneyMemory()
    centre: float = MAP_CENTRE_WORLD_UNITS
    row: float = STROKE_ROW_SPACING_WORLD_UNITS
    half: float = STROKE_HALF_LENGTH_WORLD_UNITS
    across_centre_row: StrokePath = ((centre - half, centre), (centre + half, centre))
    across_lower_row: StrokePath = ((centre - half, centre - row), (centre + half, centre - row))
    down_both_rows: StrokePath = ((centre, centre + row), (centre, centre - row))
    steps: list[Step] = [
        Step("New Land 5x5", (NEW_LAND,), _act_new_land, _prove_new_land),
        Step("Overhead camera", (CAMERA_MODES,), _act_overhead_camera, _prove_overhead_camera),
        Step("Open the Height tool", (HEIGHT_BRUSHES,), _act_open_height_tool, _prove_height_tool_open),
        _stroke_step("Raise stroke", "Raise", across_centre_row, memory),
        _brush_size_step("Larger brush (])", "]", WHEEL_FACTOR, memory),
        _brush_size_step("Smaller brush ([)", "[", 1 / WHEEL_FACTOR, memory),
        _stroke_step("Lower stroke", "Lower", across_lower_row, memory),
        _stroke_step("Smooth stroke", "Smooth", down_both_rows, memory),
        _undo_step(memory),
        _redo_step(memory),
        _save_as_step(memory),
        _stroke_step("Raise stroke after saving", "Raise", across_lower_row, memory),
        _save_step(memory),
        _stroke_step("Lower stroke before reverting", "Lower", across_centre_row, memory),
        _revert_step(memory),
        Step("New Land again", (NEW_LAND,), _act_new_land, _prove_new_land),
        _reopen_recent_step(memory),
    ]
    return steps + _sweep_steps()


def heights_sha256(window: MainWindow) -> str:
    return hashlib.sha256(window.document.heights.tobytes()).hexdigest()


def saved_map_path(window: MainWindow) -> Path:
    return output_folder(window) / SAVED_MAP_NAME


def require(condition: bool, failure: str) -> None:
    if not condition:
        raise ProofFailed(failure)


def answer_modal_during(clicker: ModalButtonClicker, open_dialog: Callable[[], None]) -> None:
    """Run ``open_dialog`` (a click that opens a modal dialog) while ``clicker`` answers it."""
    clicker.start()
    open_dialog()
    if not wait_until(clicker.is_done, MODAL_ANSWER_TIMEOUT_SECONDS):
        raise TimeoutError(f"no {clicker.title!r} dialog within {MODAL_ANSWER_TIMEOUT_SECONDS} s")
    if clicker.error:
        raise RuntimeError(clicker.error)


def enter_field_text(window: MainWindow, field_name: str, text: str) -> None:
    """Type into a context-bar field as a person does: click it, select all, type, Enter."""
    click(resolve_widget(window, field_name).center())
    press_keys("ctrl+a")
    type_text(text)
    press_keys("enter")


def stroke(window: MainWindow, path: StrokePath) -> None:
    points: list[QPoint] = [map_point_to_screen(window, *point) for point in path]
    drag(points, STROKE_DURATION_MS)


def _act_new_land(window: MainWindow) -> None:
    clicker = ModalButtonClicker(NEW_LAND_DIALOG_TITLE, "OK")
    answer_modal_during(clicker, lambda: click_command(window, "file.new_land"))


def _prove_new_land(window: MainWindow) -> None:
    document: MapDocument | None = window.document
    require(document is not None and document.kind == "land", "no new land map is open")
    expected_shape: tuple[int, int] = (LAND_VERTICES_PER_SIDE, LAND_VERTICES_PER_SIDE)
    require(document.heights.shape == expected_shape, f"heights {document.heights.shape}, expected {expected_shape}")
    require(document.path is None, f"the new map has a path: {document.path}")
    require(window.windowTitle().startswith(UNTITLED_TITLE_PREFIX), f"title {window.windowTitle()!r}")


def _act_overhead_camera(window: MainWindow) -> None:
    # New Land leaves a close perspective camera near a corner; Overhead shows the whole map.
    click(resolve_widget(window, OVERHEAD_BUTTON).center())


def _prove_overhead_camera(window: MainWindow) -> None:
    camera_mode: str = window.controllers.camera.get("mode")
    require(camera_mode == OVERHEAD_MODE, f"camera mode {camera_mode!r}")
    require(same_pose(window.controllers.camera.current(), overhead(window.document)),
            "the camera is not at the map's overhead pose")


def _act_open_height_tool(window: MainWindow) -> None:
    click(resolve_widget(window, "Height").center())


def _prove_height_tool_open(window: MainWindow) -> None:
    require(window.shell.entry == "Height", f"rail entry {window.shell.entry!r}")
    require(window.controllers.tool() == "Raise", f"tool {window.controllers.tool()!r}")


def _stroke_step(name: str, operation: str, path: StrokePath, memory: _JourneyMemory) -> Step:
    def act(window: MainWindow) -> None:
        memory.heights_before_stroke = heights_sha256(window)
        memory.undo_count_before_stroke = len(window.document.history.labels)
        enter_field_text(window, OPERATION_FIELD, operation)
        stroke(window, path)

    def prove(window: MainWindow) -> None:
        require(window.controllers.tool() == operation, f"tool {window.controllers.tool()!r}, expected {operation!r}")
        require(heights_sha256(window) != memory.heights_before_stroke, "the stroke changed no height")
        labels: tuple[str, ...] = window.document.history.labels
        # One undo entry per stroke, named for the operation.
        require(len(labels) == memory.undo_count_before_stroke + 1, f"undo entries {labels}")
        require(labels[-1] == operation, f"newest undo entry {labels[-1]!r}, expected {operation!r}")

    return Step(name, (HEIGHT_BRUSHES,), act, prove)


def _brush_size_step(name: str, key: str, radius_factor: float, memory: _JourneyMemory) -> Step:
    def act(window: MainWindow) -> None:
        memory.radius_before_key = float(window.controllers.height.get("radius"))
        press_keys(key)

    def prove(window: MainWindow) -> None:
        radius: float = float(window.controllers.height.get("radius"))
        expected_radius: float = memory.radius_before_key * radius_factor
        focus_name: str = window.focusWidget().objectName() if window.focusWidget() is not None else "nothing"
        require(math.isclose(radius, expected_radius, abs_tol=RADIUS_TOLERANCE),
                f"radius {radius}, expected {expected_radius} (keyboard focus on {focus_name!r})")

    return Step(name, (BRUSH_SIZE,), act, prove)


def _undo_step(memory: _JourneyMemory) -> Step:
    """Undoes the stroke just before it (Smooth), so it compares against that stroke's heights."""
    def act(window: MainWindow) -> None:
        memory.heights_before_undo = heights_sha256(window)
        click_command(window, "edit.undo")

    def prove(window: MainWindow) -> None:
        require(heights_sha256(window) == memory.heights_before_stroke, "Undo did not restore the heights")
        require(window.document.history.redo_label == "Smooth", f"redo entry {window.document.history.redo_label!r}")

    return Step("Undo the Smooth stroke (Edit menu)", (UNDO_REDO,), act, prove)


def _redo_step(memory: _JourneyMemory) -> Step:
    def act(window: MainWindow) -> None:
        press_keys("ctrl+y")

    def prove(window: MainWindow) -> None:
        require(heights_sha256(window) == memory.heights_before_undo, "Redo did not restore the smoothed heights")
        require(window.document.history.undo_label == "Smooth", f"undo entry {window.document.history.undo_label!r}")

    return Step("Redo it (Ctrl+Y)", (UNDO_REDO,), act, prove)


def _save_as_step(memory: _JourneyMemory) -> Step:
    def act(window: MainWindow) -> None:
        save_through_native_dialog(lambda: click_command(window, "file.save_as"), saved_map_path(window))
        memory.saved_heights = heights_sha256(window)

    def prove(window: MainWindow) -> None:
        target: Path = saved_map_path(window)
        document: MapDocument = window.document
        require(target.is_file(), f"{target} was not written")
        require(document.path is not None and Path(document.path) == target, f"map path {document.path}")
        require(not document.dirty, "the map is still dirty after Save As")
        require(window.windowTitle().startswith(SAVED_MAP_NAME), f"title {window.windowTitle()!r}")
        _require_file_holds_heights(target, memory.saved_heights)

    return Step("Save As first_land.ted (native dialog)", (SAVE_AS,), act, prove, not_footage=True)


def _require_file_holds_heights(path: Path, expected_heights: str) -> None:
    """The saved bytes, opened afresh, hold the heights the editor had when it saved."""
    reopened: MapDocument = MapDocument.open(path)
    require(hashlib.sha256(reopened.heights.tobytes()).hexdigest() == expected_heights,
            f"{path.name} reopens with other heights than were saved")


def _save_step(memory: _JourneyMemory) -> Step:
    def act(window: MainWindow) -> None:
        press_keys("ctrl+s")
        memory.saved_heights = heights_sha256(window)

    def prove(window: MainWindow) -> None:
        target: Path = saved_map_path(window)
        # The kernel keeps the replaced file as <map>.<timestamp>.bak beside it.
        backups: list[Path] = sorted(target.parent.glob(f"{target.name}.*.bak"))
        require(len(backups) == 1, f"backups beside {target.name}: {[path.name for path in backups]}")
        require(not window.document.dirty, "the map is still dirty after Save")
        _require_file_holds_heights(target, memory.saved_heights)

    return Step("Save (Ctrl+S) keeps a backup", (SAVE,), act, prove)


def _revert_step(memory: _JourneyMemory) -> Step:
    def act(window: MainWindow) -> None:
        clicker = ModalButtonClicker(REVERT_DIALOG_TITLE, "Yes")
        answer_modal_during(clicker, lambda: click_command(window, "file.revert"))

    def prove(window: MainWindow) -> None:
        require(heights_sha256(window) == memory.saved_heights, "Revert did not restore the saved heights")
        require(window.document.history.labels == (), f"undo entries after Revert: {window.document.history.labels}")
        require(not window.document.dirty, "the map is dirty after Revert")

    return Step("Revert to the saved map", (REVERT,), act, prove)


def _reopen_recent_step(memory: _JourneyMemory) -> Step:
    def act(window: MainWindow) -> None:
        target: str = str(saved_map_path(window).resolve())
        entries: list[QAction] = [action for action in window.recent_menu.actions() if action.data() == target]
        if len(entries) != 1:
            raise RuntimeError(f"Recent files lists {target} {len(entries)} times")
        click_menu_action(window, entries[0], f"Recent files: {SAVED_MAP_NAME}")

    def prove(window: MainWindow) -> None:
        target: Path = saved_map_path(window)
        document: MapDocument = window.document
        require(document.path is not None and Path(document.path) == target, f"map path {document.path}")
        require(heights_sha256(window) == memory.saved_heights, "the reopened map has other heights than were saved")
        require(not document.dirty, "the reopened map is dirty")

    return Step("Reopen from Recent files", (RECENT_FILES,), act, prove)


def _height_setting(name: str) -> Setting:
    return next(setting for setting in HeightController.SETTINGS if setting.name == name)


def _choices_ending_with_default(setting: Setting) -> list[str]:
    """The setting's choices with the default moved last, so each sweep step changes the value.
    These providers are fixed tuples: no controller is needed to list them."""
    assert not callable(setting.choices), f"{setting.name}'s choices need a controller"
    values: list[str] = [choice.value for choice in setting.choice_list(None)]
    return [value for value in values if value != setting.default] + [setting.default]


def _sweep_steps() -> list[Step]:
    """Strength and size at their minimum and maximum, then every falloff and shape choice once.
    Strength and size go first: once Tool details is open it shows them too, and a field
    name must match one visible widget."""
    sweep: list[Step] = []
    for setting_name, field_name in (("strength", STRENGTH_FIELD), ("radius", RADIUS_FIELD)):
        setting: Setting = _height_setting(setting_name)
        assert not callable(setting.range), f"{setting_name}'s range needs a controller"
        for bound in setting.bounds(None):
            sweep.append(_setting_step(setting_name, field_name, plain_number_text(bound), bound))
    sweep.append(Step("Sweep: Open Tool details", (HEIGHT_BRUSHES,), _act_open_tool_details, _prove_tool_details_open))
    for setting_name, field_name in (("falloff", FALLOFF_FIELD), ("shape", SHAPE_FIELD)):
        for value in _choices_ending_with_default(_height_setting(setting_name)):
            sweep.append(_setting_step(setting_name, field_name, value, value))
    return sweep


def _act_open_tool_details(window: MainWindow) -> None:
    click(resolve_widget(window, TOOL_DETAILS_BUTTON).center())


def _prove_tool_details_open(window: MainWindow) -> None:
    panel: RightPanel = window.shell.right_panel
    is_height_details: bool = panel.tabs.currentWidget() is panel.details and panel.controller_id == "height"
    require(is_height_details, f"Tool details shows {panel.controller_id!r}, tab {panel.tabs.currentWidget()!r}")


def plain_number_text(value: float) -> str:
    """``value`` as a person types it: no exponent, no trailing zeros (1000000, not 1e+06)."""
    return f"{value:f}".rstrip("0").rstrip(".")


def _setting_step(setting_name: str, field_name: str, typed_text: str, expected: object) -> Step:
    def act(window: MainWindow) -> None:
        enter_field_text(window, field_name, typed_text)

    def prove(window: MainWindow) -> None:
        value: object = window.controllers.height.get(setting_name)
        require(value == expected, f"{setting_name} is {value!r}, expected {expected!r}")

    coverage: str = BRUSH_SIZE if setting_name == "radius" else HEIGHT_BRUSHES
    return Step(f"Sweep: Height {setting_name} {typed_text}", (coverage,), act, prove)
