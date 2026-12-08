"""Classic default layout, version migration and saved dock geometry.

Settings are supplied by the existing isolated-window fixtures.
"""

from collections.abc import Callable

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QDockWidget

from tededit.document import MapDocument
from tededit.ui.classic.pane import ToolPane
from tededit.ui.main_window import MainWindow, WINDOW_STATE_VERSION
from tededit.ui.shells.legacy import DEFAULT_PANE_DOCK_WIDTH_PX
from tededit.ui.shells.legacy import DOCKS, LEFT, LegacyShell
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_map, make_window, map_window  # noqa: F401

OLD_QT_STATE_VERSION = 1
CLASSIC_QT_STATE_VERSION = 2
RESIZED_PANE_WIDTH_PX = 340
ORIGINAL_PANE_WIDTH_PX = 186        # the original editor's pane, saved by TED-Edit 0.1.0
WIDTH_TOLERANCE_PX = 2
FLOATING_WIDTH_PX = 350
FLOATING_HEIGHT_PX = 300


def test_classic_default_hides_ted_edit_docks(make_window: Callable[[], MainWindow]) -> None:
    window: MainWindow = make_window()
    assert WINDOW_STATE_VERSION == CLASSIC_QT_STATE_VERSION
    for name, _area in DOCKS:
        dock: QDockWidget = window.shell.docks[name]
        assert dock.isVisibleTo(window) is (name == "tool_pane")
        assert dock.toggleViewAction() in window.shell.classic_menus.panels_menu.actions()
    assert window.dockWidgetArea(window.shell.tool_pane) == LEFT
    assert abs(window.shell.tool_pane.width() - DEFAULT_PANE_DOCK_WIDTH_PX) <= WIDTH_TOLERANCE_PX


def test_version_1_layout_is_ignored(make_window: Callable[[], MainWindow], app: QApplication) -> None:
    window: MainWindow = make_window()
    layers: QDockWidget = window.shell.docks["layers"]
    layers.toggleViewAction().trigger()
    window.resizeDocks([window.shell.tool_pane], [RESIZED_PANE_WIDTH_PX], Qt.Orientation.Horizontal)
    app.processEvents()
    old_layout: QByteArray = window.layout_snapshot(OLD_QT_STATE_VERSION)
    window.settings.setValue("windowState", old_layout)
    reopened: MainWindow = make_window()
    assert reopened.layout_restored[1] is False
    assert reopened.shell.docks["layers"].isHidden()
    assert abs(reopened.shell.tool_pane.width() - DEFAULT_PANE_DOCK_WIDTH_PX) <= WIDTH_TOLERANCE_PX
    reopened._save_layout()
    saved: QByteArray = reopened.settings.value("windowState")
    assert saved != old_layout
    assert reopened.shell.restore_layout(saved)


def test_saved_narrow_pane_opens_at_the_default_width(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    window.resizeDocks([window.shell.tool_pane], [ORIGINAL_PANE_WIDTH_PX], Qt.Orientation.Horizontal)
    app.processEvents()
    assert window.shell.tool_pane.width() < DEFAULT_PANE_DOCK_WIDTH_PX - WIDTH_TOLERANCE_PX
    window._save_layout()
    reopened: MainWindow = make_window()
    assert reopened.layout_restored[1]
    assert abs(reopened.shell.tool_pane.width() - DEFAULT_PANE_DOCK_WIDTH_PX) <= WIDTH_TOLERANCE_PX


def test_reset_layout(map_window: MainWindow, app: QApplication) -> None:
    window: MainWindow = map_window
    document: MapDocument = window.document
    before: bytes = document.preview_bytes
    pane: ToolPane = window.shell.tool_pane
    layers: QDockWidget = window.shell.docks["layers"]
    layers.toggleViewAction().trigger()
    layers.setFloating(True)
    window.resizeDocks([pane], [RESIZED_PANE_WIDTH_PX], Qt.Orientation.Horizontal)
    app.processEvents()
    reset: QAction = window.shell.reset_layout_action
    assert reset in window.shell.classic_menus.panels_menu.actions()
    reset.trigger()
    app.processEvents()
    for name, area in DOCKS:
        dock: QDockWidget = window.shell.docks[name]
        assert not dock.isFloating()
        assert window.dockWidgetArea(dock) == area
        assert dock.isHidden() is (name != "tool_pane")
    assert abs(pane.width() - DEFAULT_PANE_DOCK_WIDTH_PX) <= WIDTH_TOLERANCE_PX
    assert document.preview_bytes == before and not document.dirty


def test_floating_and_saved_layout_survive_restart(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window: MainWindow = make_window()
    layers: QDockWidget = window.shell.docks["layers"]
    layers.toggleViewAction().trigger()
    layers.setFloating(True)
    layers.resize(FLOATING_WIDTH_PX, FLOATING_HEIGHT_PX)
    window.resizeDocks([window.shell.tool_pane], [RESIZED_PANE_WIDTH_PX], Qt.Orientation.Horizontal)
    app.processEvents()
    floating_size: QSize = layers.size()
    pane_width_px: int = window.shell.tool_pane.width()
    window._save_layout()
    reopened: MainWindow = make_window()
    restored_layers: QDockWidget = reopened.shell.docks["layers"]
    assert reopened.layout_restored[1]
    assert restored_layers.isFloating() and restored_layers.isVisibleTo(reopened)
    assert restored_layers.size() == floating_size
    assert abs(reopened.shell.tool_pane.width() - pane_width_px) <= WIDTH_TOLERANCE_PX
    assert all(dock.isHidden() for name, dock in reopened.shell.docks.items() if name not in {"tool_pane", "layers"})


def test_swap_round_trip_keeps_the_classic_layout(map_window: MainWindow, app: QApplication) -> None:
    window: MainWindow = map_window
    legacy: LegacyShell = window.shell
    pane: ToolPane = legacy.tool_pane
    settings: QDockWidget = legacy.docks["settings"]
    settings.toggleViewAction().trigger()
    window.resizeDocks([pane], [RESIZED_PANE_WIDTH_PX], Qt.Orientation.Horizontal)
    pane.page_actions["water"].trigger()
    app.processEvents()
    pane_width_px: int = pane.width()
    visible: set[str] = {name for name, dock in legacy.docks.items() if not dock.isHidden()}
    assert switch(window, app, "modern") == (True, "")
    assert all(dock.isHidden() for dock in legacy.docks.values())
    assert switch(window, app, "legacy") == (True, "")
    assert window.shell is legacy
    assert {name for name, dock in legacy.docks.items() if not dock.isHidden()} == visible
    assert abs(pane.width() - pane_width_px) <= WIDTH_TOLERANCE_PX
    assert pane.current_page_id == "water"
