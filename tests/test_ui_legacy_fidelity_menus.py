"""LF8 popup rendering and action-state fidelity, using isolated offscreen windows.
Modern menus must recover their existing rendering after a Legacy round trip.
"""

# ruff: noqa: F811 -- shared fixtures intentionally match test arguments.
from collections.abc import Callable
from typing import Any

import pytest
from PySide6.QtCore import QPoint, QRect
from PySide6.QtGui import QAction, QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication, QMenu
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_map, make_window  # noqa: F401

from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow

REFERENCE_SCALE_RATIO = 1.5
REFERENCE_ROW_PITCH_PX = 35
REFERENCE_LABEL_START_PX = 56
REFERENCE_SHORTCUT_INSET_PX = 36
REFERENCE_SEPARATOR_INSET_PX = 13
REFERENCE_FRAME_WIDTH_PX = 2
REFERENCE_HIGHLIGHT_INSET_PX = 8
LABEL_SCAN_START_PX = 35
GLYPH_CORE_MAX_CHANNEL = 128
CHECK_SCAN_LEFT_PX = 16
CHECK_LEFT_PX = 19
CHECK_RIGHT_PX = 33
CHECK_HEIGHT_PX = 10
ARROW_INSET_PX = 29
ARROW_WIDTH_PX = 7
ARROW_HEIGHT_PX = 12
RASTER_TOLERANCE_PX = 3
SHORTCUT_SCAN_FRACTION_RATIO = 0.75
FRAME_SAMPLE_Y_PX = 5
MENU_NAMES = ("file", "edit", "view", "tools", "help")


def render_menu(menu: QMenu) -> QImage:
    menu.aboutToShow.emit()
    menu.ensurePolished()
    menu.resize(menu.sizeHint())
    image: QImage = QImage(round(menu.width() * REFERENCE_SCALE_RATIO),
                           round(menu.height() * REFERENCE_SCALE_RATIO), QImage.Format.Format_ARGB32)
    image.setDevicePixelRatio(REFERENCE_SCALE_RATIO)
    image.fill(QColor("magenta"))
    painter: QPainter = QPainter(image)
    try:
        menu.render(painter, QPoint())
    finally:
        painter.end()
    return image


def physical_row(menu: QMenu, action: QAction) -> QRect:
    row: QRect = menu.actionGeometry(action)
    return QRect(round(row.x() * REFERENCE_SCALE_RATIO), round(row.y() * REFERENCE_SCALE_RATIO),
                 round(row.width() * REFERENCE_SCALE_RATIO), round(row.height() * REFERENCE_SCALE_RATIO))


def ink_columns(image: QImage, row: QRect, colour: str, left_px: int, right_px: int) -> list[int]:
    return [column_px for column_px in range(left_px, right_px)
            if any(image.pixelColor(column_px, y_px).name() == colour
                   for y_px in range(row.top(), row.bottom()))]


@pytest.mark.parametrize("menu_name", MENU_NAMES)
def test_popup_reference_geometry_and_colours(
    menu_name: str, make_window: Callable[[], MainWindow],
) -> None:
    window: MainWindow = make_window()
    menu: QMenu = getattr(window, f"{menu_name}_menu")
    image: QImage = render_menu(menu)
    rows: list[QAction] = [action for action in menu.actions() if not action.isSeparator() and action.isVisible()]
    for action in rows:
        row: QRect = physical_row(menu, action)
        assert abs(row.height() - REFERENCE_ROW_PITCH_PX) <= 1
    for x_px in range(REFERENCE_FRAME_WIDTH_PX):
        assert image.pixelColor(x_px, FRAME_SAMPLE_Y_PX).name() == "#e5e5e5"
        assert image.pixelColor(image.width() - 1 - x_px, FRAME_SAMPLE_Y_PX).name() == "#e5e5e5"
    assert image.pixelColor(REFERENCE_FRAME_WIDTH_PX, FRAME_SAMPLE_Y_PX).name() == "#f9f9f9"
    first_row: QRect = physical_row(menu, rows[0])
    colour: str = "#000000" if rows[0].isEnabled() else "#9f9f9f"
    label_columns: list[int] = ink_columns(image, first_row, colour, LABEL_SCAN_START_PX,
                                          image.width() // 2)
    assert label_columns
    assert abs(label_columns[0] - REFERENCE_LABEL_START_PX) <= RASTER_TOLERANCE_PX
    for action in menu.actions():
        if not action.isSeparator():
            continue
        row = physical_row(menu, action)
        separator_columns: list[int] = ink_columns(image, row, "#d7d7d7", 0, image.width())
        assert separator_columns
        assert abs(separator_columns[0] - REFERENCE_SEPARATOR_INSET_PX) <= 1
        assert abs(image.width() - 1 - separator_columns[-1] - REFERENCE_SEPARATOR_INSET_PX) <= 1
        separator_rows: list[int] = [y_px for y_px in range(row.top(), row.bottom())
                                     if image.pixelColor(image.width() // 2, y_px).name() == "#d7d7d7"]
        assert len(separator_rows) == 1


def test_shortcuts_disabled_ink_and_keyboard_current_row(
    make_window: Callable[[], MainWindow],
) -> None:
    window: MainWindow = make_window()
    menu: QMenu = window.file_menu
    image: QImage = render_menu(menu)
    for command_id in ("file.new_land", "file.new_space", "file.open", "file.revert"):
        action: QAction = window.command_actions[command_id]
        row: QRect = physical_row(menu, action)
        colour: str = "#000000" if action.isEnabled() else "#9f9f9f"
        shortcut_columns: list[int] = ink_columns(image, row, colour,
                                                 round(image.width() * SHORTCUT_SCAN_FRACTION_RATIO), image.width())
        assert shortcut_columns
        assert abs(image.width() - 1 - shortcut_columns[-1] - REFERENCE_SHORTCUT_INSET_PX) <= RASTER_TOLERANCE_PX
    menu.setActiveAction(window.command_actions["file.new_land"])
    image = render_menu(menu)
    row = physical_row(menu, window.command_actions["file.new_land"])
    assert image.pixelColor(REFERENCE_HIGHLIGHT_INSET_PX - 1, row.center().y()).name() == "#f9f9f9"
    assert image.pixelColor(REFERENCE_HIGHLIGHT_INSET_PX, row.center().y()).name() == "#f0f0f0"


def test_modern_popup_rendering_and_captions_restored(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    assert switch(window, app, "modern") == (True, "")
    original: dict[str, QImage] = {name: render_menu(getattr(window, f"{name}_menu")) for name in MENU_NAMES}
    assert window.command_actions["objects.copy"].text() == "Copy objects"
    assert window.command_actions["objects.paste"].text() == "Paste objects"
    assert switch(window, app, "legacy") == (True, "")
    assert window.command_actions["objects.copy"].text() == "&Copy"
    assert window.command_actions["objects.paste"].text() == "&Paste"
    for name in MENU_NAMES:
        assert render_menu(getattr(window, f"{name}_menu")) != original[name]
    assert switch(window, app, "modern") == (True, "")
    for name in MENU_NAMES:
        assert render_menu(getattr(window, f"{name}_menu")) == original[name], name


def test_revert_dirty_rule_and_remove_teams_noop(
    make_window: Callable[[], MainWindow], make_map: Callable[..., Any], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument
    document, _ = make_map()
    assert window.open_map(document.path)
    revert: QAction = window.command_actions["file.revert"]
    assert not revert.isEnabled()
    teams: QAction = window.shell.classic_menus.remove_teams_action
    assert teams.isEnabled()
    teams.trigger()
    assert not window.document.dirty
    assert switch(window, app, "modern") == (True, "")
    assert revert.isEnabled()
    assert switch(window, app, "legacy") == (True, "")
    assert not revert.isEnabled()
    # Use the real edit/undo notifications so disabled shortcuts cannot go stale.
    window.document.reset_passability()
    app.processEvents()
    assert window.document.dirty and revert.isEnabled()
    window.document.undo()
    app.processEvents()
    assert not window.document.dirty and not revert.isEnabled()
    window.document.redo()
    app.processEvents()
    assert window.document.dirty and revert.isEnabled()
    window.document.save()
    app.processEvents()
    assert not window.document.dirty and not revert.isEnabled()


def test_tick_and_open_submenu_chevron(make_window: Callable[[], MainWindow]) -> None:
    window: MainWindow = make_window()
    menu: QMenu = window.view_menu
    toolbar: QAction = window.shell.toolbars.toolbar_action
    toolbar.setChecked(True)
    image: QImage = render_menu(menu)
    row: QRect = physical_row(menu, toolbar)
    tick_columns: list[int] = [x_px for x_px in range(CHECK_SCAN_LEFT_PX, LABEL_SCAN_START_PX)
                               if any(image.pixelColor(x_px, y_px).red() < GLYPH_CORE_MAX_CHANNEL
                                      for y_px in range(row.top(), row.bottom()))]
    assert toolbar.isChecked()
    assert tick_columns
    assert abs(tick_columns[0] - CHECK_LEFT_PX) <= RASTER_TOLERANCE_PX
    assert abs(tick_columns[-1] - CHECK_RIGHT_PX) <= RASTER_TOLERANCE_PX
    tick_rows: list[int] = [y_px for y_px in range(row.top(), row.bottom())
                            if any(image.pixelColor(x_px, y_px).name() != "#f9f9f9"
                                   for x_px in range(CHECK_LEFT_PX, CHECK_RIGHT_PX))]
    assert abs(len(tick_rows) - CHECK_HEIGHT_PX) <= RASTER_TOLERANCE_PX
    row = physical_row(menu, window.shell.faction_menu.menuAction())
    arrow_left_px: int = image.width() - ARROW_INSET_PX
    # An open chevron leaves the middle of its left side empty, unlike a triangle.
    assert image.pixelColor(arrow_left_px, row.center().y()).name() == "#f9f9f9"
    arrow_columns: list[int] = [x_px for x_px in range(arrow_left_px - RASTER_TOLERANCE_PX, image.width())
                                if any(image.pixelColor(x_px, y_px).red() < GLYPH_CORE_MAX_CHANNEL
                                       for y_px in range(row.top(), row.bottom()))]
    assert arrow_columns
    assert abs(arrow_columns[-1] - arrow_columns[0] - ARROW_WIDTH_PX) <= RASTER_TOLERANCE_PX
    arrow_rows: list[int] = [y_px for y_px in range(row.top(), row.bottom())
                             if any(image.pixelColor(x_px, y_px).red() < GLYPH_CORE_MAX_CHANNEL
                                    for x_px in arrow_columns)]
    assert abs(len(arrow_rows) - ARROW_HEIGHT_PX) <= RASTER_TOLERANCE_PX


def test_different_width_view_shortcuts_share_right_edge(make_window: Callable[[], MainWindow]) -> None:
    window: MainWindow = make_window()
    menu: QMenu = window.view_menu
    image: QImage = render_menu(menu)
    for command_id in ("camera.game", "camera.home"):
        action: QAction = window.shell.classic_menus.proxies[command_id]
        row: QRect = physical_row(menu, action)
        colour: str = "#000000" if action.isEnabled() else "#9f9f9f"
        shortcut_columns: list[int] = ink_columns(image, row, colour,
                                                 round(image.width() * SHORTCUT_SCAN_FRACTION_RATIO), image.width())
        assert shortcut_columns
        assert abs(image.width() - 1 - shortcut_columns[-1] - REFERENCE_SHORTCUT_INSET_PX) <= RASTER_TOLERANCE_PX
