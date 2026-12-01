"""Offscreen tests for the journey step API's resolution side (tests/journeys/controls.py,
scene_freeze.py, real_input.parse_key_chord): command, widget and map-point lookup on a
real MainWindow with a substitute 3D view. No real input reaches the desktop; the native
test (tests/test_native_journeys_input.py) clicks for real."""

from __future__ import annotations

import sys

import pytest

if sys.platform != "win32":
    pytest.skip("Windows only: real input, job objects and the registry", allow_module_level=True)

from collections.abc import Callable
from contextlib import ExitStack

from PySide6.QtCore import QPoint, QRect
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QLineEdit,
    QToolButton,
    QWidget,
)
from test_document_save import make_map  # noqa: F401  (fixture)
from test_ui_shells import app, fake_3d, make_window  # noqa: F401  (fixtures)

from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow
from tededit.ui.view_host import WORKSPACE_2D
from tests.journeys import scene_freeze
from tests.journeys.controls import (
    QT_INTERNAL_NAME_PREFIX,
    ControlNotFound,
    global_rect,
    map_point_to_screen,
    resolve_command,
    resolve_widget,
    widget_addresses,
)
from tests.journeys.isolation import WINDOW_HEIGHT_PX, WINDOW_WIDTH_PX
from tests.journeys.j01_first_land_map import (
    FALLOFF_FIELD,
    RADIUS_FIELD,
    SHAPE_FIELD,
    STRENGTH_FIELD,
    TOOL_DETAILS_BUTTON,
)
from tests.journeys.real_input import MODIFIER_KEYS, NAMED_KEYS, parse_key_chord

FIXTURE_MAP_CELLS = 14
# World units per heightfield cell edge.
WORLD_UNITS_PER_CELL = 20.0
INTERACTIVE_CLASSES: tuple[type[QWidget], ...] = (QAbstractButton, QComboBox, QAbstractSlider, QLineEdit,
                                                  QAbstractSpinBox)
# Ratchet: interactive widgets with no address at 1280x800 on the Height tool, measured
# 2026-11-23. Modern 12: the asset browser's 11 buttons and search box. Legacy 13: the 11
# panel and mode bar buttons, the tool page's 2 scroll bars.
# Milestone M2 drives this to zero; lower it as widgets get names, never raise it.
UNADDRESSED_WIDGET_COUNT = 25


@pytest.fixture
def map_window(make_window: Callable[[], MainWindow],  # noqa: F811
               make_map: Callable[..., tuple[MapDocument, bytes]]) -> MainWindow:  # noqa: F811
    window: MainWindow = make_window()
    document, _raw = make_map(FIXTURE_MAP_CELLS, FIXTURE_MAP_CELLS, lighting=True)
    assert window.open_map(document.path)
    return window


def clear_cursor_park_point(window: MainWindow) -> None:
    """The offscreen screen is smaller than the test window; keep the window's frame off
    the screen's bottom-right corner, where freeze_scene parks the cursor."""
    window.move(window.screen().geometry().topLeft() - QPoint(window.width() // 2, window.height() // 2))
    QApplication.processEvents()


def enter_modern_on_height(window: MainWindow) -> None:
    window.controllers.session_controller.set("tool", "Raise", force=True)
    window._replace_shell("modern")
    QApplication.processEvents()


def test_resolve_command_returns_visible_rect(map_window: MainWindow) -> None:
    enter_modern_on_height(map_window)
    rect: QRect = resolve_command(map_window, "file.save")
    menu_bar_rect: QRect = global_rect(map_window.menuBar())
    assert not rect.isEmpty() and menu_bar_rect.contains(rect), (rect, menu_bar_rect)


def test_resolve_missing_command_raises_with_id(map_window: MainWindow) -> None:
    enter_modern_on_height(map_window)
    with pytest.raises(ControlNotFound) as unknown:
        resolve_command(map_window, "no.such_command")
    assert unknown.value.target == "no.such_command" and "no.such_command" in str(unknown.value)
    # Nothing to undo on a freshly opened map: the command exists but is disabled.
    with pytest.raises(ControlNotFound, match="disabled") as disabled:
        resolve_command(map_window, "edit.undo")
    assert disabled.value.target == "edit.undo"


def test_j01_sweep_fields_resolve_in_sweep_order(map_window: MainWindow) -> None:
    """The context bar shows strength and radius; falloff and shape live in Tool details."""
    map_window.resize(WINDOW_WIDTH_PX, WINDOW_HEIGHT_PX)
    enter_modern_on_height(map_window)
    for field_name in (STRENGTH_FIELD, RADIUS_FIELD):
        resolve_widget(map_window, field_name)
    resolve_widget(map_window, TOOL_DETAILS_BUTTON)
    map_window.shell.context_bar.more.click()
    QApplication.processEvents()
    for field_name in (FALLOFF_FIELD, SHAPE_FIELD):
        resolve_widget(map_window, field_name)


def test_map_point_round_trip(map_window: MainWindow) -> None:
    map_window.view_host.show_workspace(WORKSPACE_2D)
    QApplication.processEvents()
    centre: float = (FIXTURE_MAP_CELLS - 1) * WORLD_UNITS_PER_CELL / 2
    point: QPoint = map_point_to_screen(map_window, centre, centre)
    viewport_rect: QRect = global_rect(map_window.view.viewport())
    assert viewport_rect.contains(point), (point, viewport_rect)


def test_point_outside_the_view_raises(map_window: MainWindow) -> None:
    map_window.view_host.show_workspace(WORKSPACE_2D)
    QApplication.processEvents()
    far_away_world_units: float = 1e7
    with pytest.raises(ControlNotFound, match="outside the view"):
        map_point_to_screen(map_window, far_away_world_units, far_away_world_units)


def setting_keys(window: MainWindow) -> set[str]:
    return {f"{controller.id}.{setting.name}" for controller in window.controllers.all()
            for setting in controller.SETTINGS}


def is_command_button(widget: QWidget, window: MainWindow) -> bool:
    if not isinstance(widget, QToolButton) or widget.defaultAction() is None:
        return False
    return widget.defaultAction().data() in window.command_actions


def is_inside_setting_control(widget: QWidget, keys: set[str]) -> bool:
    """A field's line edit or slider is addressed through its setting control: the nearest
    ancestor named for a setting key, plus the child's role (``height.radius.inner``)."""
    ancestor: QWidget | None = widget.parentWidget()
    while ancestor is not None:
        if ancestor.objectName() in keys:
            return True
        ancestor = ancestor.parentWidget()
    return False


def parent_path(widget: QWidget) -> str:
    names: list[str] = []
    ancestor: QWidget | None = widget.parentWidget()
    while ancestor is not None:
        names.append(ancestor.objectName() or type(ancestor).__name__)
        ancestor = ancestor.parentWidget()
    return "/".join(reversed(names))


def unaddressed_widgets(window: MainWindow) -> list[str]:
    keys: set[str] = setting_keys(window)
    missing: list[str] = []
    for widget in window.findChildren(QWidget):
        if not isinstance(widget, INTERACTIVE_CLASSES) or not (widget.isVisible() and widget.isEnabled()):
            continue
        if widget.objectName().startswith(QT_INTERNAL_NAME_PREFIX):
            continue  # Qt's own parts (a spin box's line edit) belong to their named owner
        is_addressed: bool = (bool(widget_addresses(widget)) or is_command_button(widget, window)
                              or is_inside_setting_control(widget, keys))
        if not is_addressed:
            label: str = widget.text() if hasattr(widget, "text") and isinstance(widget.text(), str) else ""
            missing.append(f"{type(widget).__name__} {label!r} in {parent_path(widget)}")
    return missing


def test_every_interactive_widget_is_addressable(map_window: MainWindow) -> None:
    map_window.controllers.session_controller.set("tool", "Raise", force=True)
    QApplication.processEvents()
    legacy_missing: list[str] = unaddressed_widgets(map_window)
    enter_modern_on_height(map_window)
    modern_missing: list[str] = unaddressed_widgets(map_window)
    missing: list[str] = [f"Legacy: {entry}" for entry in legacy_missing] + [f"Modern: {entry}" for entry in modern_missing]
    # The ratchet fails for real when the count grows; only the remainder is expected.
    assert len(missing) <= UNADDRESSED_WIDGET_COUNT, (
        f"{len(missing)} unaddressed widgets, ratchet {UNADDRESSED_WIDGET_COUNT}:\n" + "\n".join(missing))
    if missing:
        pytest.xfail(f"{len(missing)} widgets still have no address; milestone M2 names them")


def test_parse_key_chord() -> None:
    assert parse_key_chord("Ctrl+Shift+L") == ([MODIFIER_KEYS["ctrl"], MODIFIER_KEYS["shift"]], ord("L"))
    assert parse_key_chord("Esc") == ([], NAMED_KEYS["esc"])
    with pytest.raises(ValueError, match="unknown key"):
        parse_key_chord("Ctrl+Nope")


def test_thaw_restores_what_freeze_changed(map_window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    enter_modern_on_height(map_window)
    placed_cursor_points: list[QPoint] = []
    # Offscreen runs must not move the real desktop cursor.
    monkeypatch.setattr(scene_freeze, "place_cursor", placed_cursor_points.append)
    clear_cursor_park_point(map_window)
    map_window.shell.toasts.show()
    was_readout_active: bool = map_window.render_stats_timer.isActive()
    with scene_freeze.frozen_scene(map_window):
        assert map_window.thumbnail_manager.signalsBlocked()
        assert not map_window.shell.toasts.isVisible()
        assert not map_window.render_stats_timer.isActive()
        assert not map_window.frameGeometry().contains(placed_cursor_points[0])
    assert not map_window.thumbnail_manager.signalsBlocked()
    assert map_window.shell.toasts.isVisible()
    assert map_window.render_stats_timer.isActive() == was_readout_active
    assert len(placed_cursor_points) == 2, "the cursor goes back where it was"


def test_failed_freeze_leaves_nothing_frozen(map_window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    enter_modern_on_height(map_window)
    monkeypatch.setattr(scene_freeze, "place_cursor", lambda point: None)
    clear_cursor_park_point(map_window)
    working_last_step: Callable[[MainWindow, ExitStack], None] = scene_freeze._hide_tooltip_and_toasts

    def fail(*_args: object) -> None:
        raise RuntimeError("toast host gone")

    monkeypatch.setattr(scene_freeze, "_hide_tooltip_and_toasts", fail)
    with pytest.raises(RuntimeError, match="toast host gone"):
        scene_freeze.freeze_scene(map_window)
    assert not map_window.thumbnail_manager.signalsBlocked()
    monkeypatch.setattr(scene_freeze, "_hide_tooltip_and_toasts", working_last_step)
    scene_freeze.freeze_scene(map_window)   # not left registered as frozen
    scene_freeze.thaw_scene(map_window)
