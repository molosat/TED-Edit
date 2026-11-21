"""LF1 chrome behavior and restoration, using isolated offscreen windows.
Modern's existing menu golden remains the authoritative Modern presentation.
"""

# ruff: noqa: F811 -- imported fixtures intentionally match test arguments.
from collections.abc import Callable

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QImage, QKeySequence, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QToolBar, QToolButton, QWidget
from pytest import MonkeyPatch
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_map, make_window  # noqa: F401

from tededit.ui.classic.toolbars import PANEL_TRAILING_SPACE_PX
from tededit.ui.classic.menus import ClassicMenus, LABELS, SHORTCUTS, UNAVAILABLE_TOOLTIP
from tededit.ui.classic.status import ClassicStatusBar, PANES
from tededit.ui.classic.style import SEPARATOR_COLOUR, STATUS_PANE_WIDTHS_PX, classic_palette
from tededit.ui.main_window import MainWindow

WIDE_WIDTH_PX = 2560
TOOLBAR_EDGE_TOLERANCE_PX = 8
MAXIMISED_HEIGHT_PX = 1400
NARROW_WIDTH_PX = 550  # LF9 compact buttons fit on one row at 800 logical pixels.
WINDOW_HEIGHT_PX = 900
MESSAGE_TIMEOUT_MS = 30
MESSAGE_WAIT_MS = 100


def test_face_and_unfocused_selection(app: QApplication) -> None:
    palette: QPalette = classic_palette()
    assert palette.color(QPalette.ColorRole.Window).name() == "#f0f0f0"
    assert palette.color(QPalette.ColorRole.Button).name() == "#f0f0f0"
    assert palette.color(QPalette.ColorRole.Base).name() == "#ffffff"
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        assert palette.color(group, QPalette.ColorRole.Highlight).name() == "#0078d7"
        assert palette.color(group, QPalette.ColorRole.HighlightedText).name() == "#ffffff"


def test_command_bar_order_separators_and_wrapping(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.resize(WIDE_WIDTH_PX, MAXIMISED_HEIGHT_PX)
    window.show()
    app.processEvents()
    standard: QToolBar
    modes: QToolBar
    panels: QToolBar
    standard, modes, panels = window.shell.toolbars.bars
    app.processEvents()
    assert standard.y() == modes.y() == panels.y(), [(bar.geometry().getRect(), bar.sizeHint().width()) for bar in (standard, modes, panels)]
    assert standard.x() == 0
    assert standard.x() < modes.x() < panels.x()
    assert standard.widgetForAction(standard.actions()[-2]).geometry().right() < modes.x()
    right_edge_px: int = panels.mapTo(window, QPoint(panels.width(), 0)).x()
    assert abs(right_edge_px - window.width()) <= TOOLBAR_EDGE_TOLERANCE_PX
    last_button: QToolButton = panels.widgetForAction(panels.actions()[-1])
    last_button_right_px: int = last_button.mapTo(window, QPoint(last_button.width(), 0)).x()
    assert abs(last_button_right_px + PANEL_TRAILING_SPACE_PX - window.width()) <= TOOLBAR_EDGE_TOLERANCE_PX
    assert modes.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
    for bar in (modes, panels):
        for action in bar.actions():
            if action.isSeparator():
                continue
            button: QToolButton = bar.widgetForAction(action)
            assert button.toolButtonStyle() == bar.toolButtonStyle()
            assert button.text() == action.text()
            assert button.width() >= button.sizeHint().width()
            assert button.isVisibleTo(window)
    assert panels.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextBesideIcon
    labels: list[str] = [action.text() for action in panels.actions() if not action.isSeparator()]
    assert labels == ["Texture", "Height", "Water", "Nature", "Objects", "AI Data", "Decal", "Tracks", "Animation", "Cinematic"]
    assert all(action.isSeparator() for action in panels.actions()[1::2])
    for action in panels.actions()[1::2]:
        separator: QWidget = panels.widgetForAction(action)
        assert separator.isVisibleTo(window)
        image: QImage = separator.grab().toImage().scaled(separator.size())
        # Exact device-pixel pitch can move the stroke off the widget midpoint.
        assert any(image.pixelColor(column, image.height() // 2).name() == SEPARATOR_COLOUR
                   for column in range(image.width()))
    window.resize(NARROW_WIDTH_PX, WINDOW_HEIGHT_PX)
    app.processEvents()
    app.processEvents()
    assert modes.y() > standard.y()
    window.resize(WIDE_WIDTH_PX, WINDOW_HEIGHT_PX)
    app.processEvents()
    app.processEvents()
    assert standard.y() == modes.y() == panels.y()


def test_workspace_and_profiles_move_into_view(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    assert not window.tabs.tabBar().isVisible()
    assert not window.shell.profile_combo.isVisible()
    menus: ClassicMenus = window.shell.classic_menus
    assert window.profiles_menu.menuAction() in menus.ted_edit_menus["view"].actions()
    for workspace, action in menus.workspace_actions.items():
        assert action in menus.ted_edit_menus["view"].actions()
        action.trigger()
        assert window.view_host.current_workspace() == workspace and action.isChecked()
    assert switch(window, app, "modern") == (True, "")
    # Modern already hides the shared workspace tabs and exposes profiles in Settings.
    assert not window.tabs.tabBar().isVisible()
    window.shell.show_entry("Settings")
    assert window.shell.profile_combo.isVisible()
    assert window.profiles_menu.menuAction() not in window.view_menu.actions()


def test_labels_shortcuts_and_collision_restoration(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    assert switch(window, app, "modern") == (True, "")
    original: dict[str, tuple[str, list[str]]] = {
        key: (action.text(), [shortcut.toString() for shortcut in action.shortcuts()])
        for key, action in window.command_actions.items()
    }
    assert switch(window, app, "legacy") == (True, "")
    for key, label in LABELS.items():
        assert window.command_actions[key].text() == label
    for key, shortcuts in SHORTCUTS.items():
        assert [shortcut.toString() for shortcut in window.command_actions[key].shortcuts()] == [QKeySequence(shortcut).toString() for shortcut in shortcuts]
    assert window.command_actions["file.new_space"].text().endswith("\tCtrl+P")
    assert window.command_actions["view.toggle_passability"].shortcut().toString() == "Ctrl+P"
    assert [key for key, action in window.command_actions.items()
            if any(shortcut.toString() == "Ctrl+A" for shortcut in action.shortcuts())] == ["file.save_as"]
    assert window.shell.classic_menus.object_overview_action.text() == "Object Overview Dialog"
    assert switch(window, app, "modern") == (True, "")
    assert {key: (action.text(), [shortcut.toString() for shortcut in action.shortcuts()])
            for key, action in window.command_actions.items()} == original


def test_unavailable_render_choices(make_window: Callable[[], MainWindow]) -> None:
    window: MainWindow = make_window()
    menus: ClassicMenus = window.shell.classic_menus
    for menu in menus.render_menus:
        assert menu.menuAction() in window.view_menu.actions()
        assert menu.menuAction().isEnabled()
        assert all(action.isEnabled() and action.isCheckable() for action in menu.actions())
        assert sum(action.isChecked() for action in menu.actions()) == 1
    assert menus.anti_aliasing_action in window.view_menu.actions()
    assert not menus.anti_aliasing_action.isEnabled()
    assert menus.anti_aliasing_action.toolTip() == UNAVAILABLE_TOOLTIP


def test_flat_status_order_progress_and_real_timeout(
    make_window: Callable[[], MainWindow], app: QApplication, monkeypatch: MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    status: ClassicStatusBar = window.shell.status
    window.statusBar().clearMessage()
    window._show_render_stats("12 draws · 1.0 ms")
    app.processEvents()
    panes: list[QLabel] = list(status.panes.values())
    assert [pane.objectName() for pane in panes] == [name for name, _width in PANES]
    assert [pane.x() for pane in panes] == sorted(pane.x() for pane in panes)
    assert all(pane.frameShape() == QLabel.Shape.NoFrame for pane in panes)
    for pane, width_px in zip(panes[1:], STATUS_PANE_WIDTHS_PX):
        assert pane.width() == width_px
    stats: QLabel = panes[0]
    statistics: str = stats.text()
    assert statistics.startswith("Verts ") and "DrawCalls: 12" in statistics
    window.statusBar().showMessage("Saved", MESSAGE_TIMEOUT_MS)
    assert stats.text() == "Saved"
    QTest.qWait(MESSAGE_WAIT_MS)
    assert stats.text() == statistics
    status.show_progress("Building object templates")
    assert stats.text() == "Building object templates" and not window.progress.isVisible()

    monkeypatch.setattr(window, "_tasks", {("templates", window.game_generation, window._map_generation): None})
    window._update_progress()
    assert stats.text().startswith("Building object templates")
    assert not window.progress.isVisible()


def test_command_bars_fill_the_row_after_resizing_in_modern(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    assert switch(window, app, "modern") == (True, "")
    window.resize(WIDE_WIDTH_PX, MAXIMISED_HEIGHT_PX)
    app.processEvents()
    assert switch(window, app, "legacy") == (True, "")
    app.processEvents()
    standard: QToolBar
    modes: QToolBar
    panels: QToolBar
    standard, modes, panels = window.shell.toolbars.bars
    assert standard.x() == 0
    assert standard.y() == modes.y() == panels.y()
    assert abs(panels.geometry().right() - (window.width() - 1)) <= TOOLBAR_EDGE_TOLERANCE_PX
