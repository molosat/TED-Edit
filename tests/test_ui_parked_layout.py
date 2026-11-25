"""Parked UI is inert; complete Legacy layouts survive activation and saving."""

from collections.abc import Callable

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu, QTabBar

from tededit.ui.main_window import MainWindow, WINDOW_STATE_VERSION
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_window, make_map, map_window  # noqa: F401


def settle(window, app):
    window.layout().activate()
    for _ in range(3):
        app.processEvents()


def test_parked_docks_absent_from_real_popup_and_view_menu(map_window: MainWindow, app: QApplication) -> None:
    window, shell = map_window, map_window.shell
    toggles = {dock.toggleViewAction() for dock in shell.docks.values()}
    enabled_before: dict[QAction, bool] = {action: action.isEnabled() for action in toggles}
    old_popup = window.createPopupMenu()
    assert toggles <= set(old_popup.actions())
    assert toggles <= set(window.shell.classic_menus.panels_menu.actions())        # View > Panels (the recorded test results)
    assert switch(window, app, "modern") == (True, "")
    popup = window.createPopupMenu()
    assert popup is None or toggles.isdisjoint(popup.actions())
    assert toggles.isdisjoint(window.view_menu.actions())
    for action in toggles:
        # Even a menu created before parking cannot expose its dock.
        assert not action.isEnabled() and not action.isVisible()
        action.trigger()
    assert all(dock.isHidden() for dock in shell.docks.values())
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    restored = window.createPopupMenu()
    assert toggles <= set(restored.actions())
    assert toggles <= set(window.shell.classic_menus.panels_menu.actions())
    assert all(action.isVisible() and action.isEnabled() == enabled_before[action] for action in toggles)
    dock = shell.docks["placement"]
    dock.hide()
    dock.toggleViewAction().trigger()
    assert dock.isVisible()
    for menu in (old_popup, popup, restored):
        if menu is not None:
            menu.deleteLater()


def test_parked_dock_inputs_and_application_shortcuts_do_nothing(
    map_window: MainWindow, app: QApplication,
) -> None:
    window, shell = map_window, map_window.shell
    dock = shell.docks["placement"]
    dock.show()
    shell.docks["tools"].ensure_built()
    controller = window.controllers.objects
    shortcut = QShortcut(QKeySequence("Ctrl+Alt+9"), dock)
    shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
    hits = []
    shortcut.activated.connect(lambda: hits.append("shortcut"))
    action = QAction("Dock action", window)
    action.setShortcut(QKeySequence("Ctrl+Alt+8"))
    action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
    dock.addAction(action)
    action.triggered.connect(lambda: hits.append("action"))
    # A menu outside View may also retain a dock action.
    menu = QMenu(window)
    menu.addAction(action)
    window.activateWindow()
    settle(window, app)
    QTest.keyClick(window, Qt.Key.Key_9, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier)
    assert hits == ["shortcut"]
    hits.clear()
    assert switch(window, app, "modern") == (True, "")
    before = controller.get("cell_snap"), controller.get("spacing"), window.controllers.tool()
    dock.cell_snap.setChecked(not before[0])
    dock.cell_snap.checkStateChanged.emit(Qt.CheckState.Checked.value)
    dock.spacing.setValue(before[1] + 1)
    tools = shell.docks["tools"]
    tools.group.buttonClicked.emit(tools.buttons["Lower"])
    QTest.keyClick(window, Qt.Key.Key_9, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier)
    QTest.keyClick(window, Qt.Key.Key_8, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier)
    action.trigger()
    shortcut.activated.emit()
    assert hits == [] and not action.isEnabled() and not shortcut.isEnabled()
    assert (controller.get("cell_snap"), controller.get("spacing"), window.controllers.tool()) == before
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    assert dock.cell_snap.isChecked() == before[0] and dock.spacing.value() == before[1]
    window.activateWindow()
    settle(window, app)
    QTest.keyClick(window, Qt.Key.Key_9, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier)
    action.trigger()
    assert hits == ["shortcut", "action"]
    dock.cell_snap.click()
    assert controller.get("cell_snap") != before[0]


def test_restore_state_show_and_tab_activation_cannot_expose_parked_docks(map_window, app):
    window, shell = map_window, map_window.shell
    floating = shell.docks["settings"]
    floating.setFloating(True)
    floating.show()
    settle(window, app)
    saved = shell.save_layout()
    assert switch(window, app, "modern") == (True, "")
    assert window.restoreState(saved, WINDOW_STATE_VERSION)
    for dock in shell.docks.values():
        dock.show()
        dock.raise_()
    for bar in window.findChildren(QTabBar):
        if bar is not window.tabs.tabBar():
            for index in range(bar.count()):
                bar.setCurrentIndex(index)
    settle(window, app)
    assert all(dock.isHidden() and not dock.isEnabled() for dock in shell.docks.values())
    # QMainWindow may keep a parked tab group's strip shown, but it holds no
    # tab to click and none of it is on screen.
    active_tabs = (window.tabs.tabBar(), window.shell.right_panel.tabs.tabBar())
    assert not [bar for bar in window.findChildren(QTabBar)
                if bar not in active_tabs and bar.isVisible()
                and (bar.count() > 0 or not bar.visibleRegion().isEmpty())]
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    assert floating.isFloating() and floating.isVisible() and floating.isEnabled()


def test_parked_modern_chrome_cannot_show_or_act(map_window, app):
    window = map_window
    assert switch(window, app, "modern") == (True, "")
    modern = window.shell
    modern.show_entry("Settings")
    renderer = window.controllers.session_controller.get("renderer")
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    for widget in (modern.root, *modern.chrome().values()):
        widget.show()
        assert widget.isHidden() and not widget.isEnabled()
    modern.renderer_combo.setCurrentIndex(1 - modern.renderer_combo.currentIndex())
    QTest.mouseClick(modern.interface_toggle, Qt.MouseButton.LeftButton)    # parked: disabled, ignored
    modern.rail_buttons["Height"].clicked.emit()
    assert window.shell.name == "legacy" and modern.entry == "Settings"
    assert window.controllers.session_controller.get("renderer") == renderer
    assert switch(window, app, "modern") == (True, "")
    assert all(widget.isVisible() and widget.isEnabled() for widget in modern.chrome().values())
    modern.rail_buttons["Height"].click()
    assert modern.entry == "Height"


def layout_snapshot(window):
    docks = window.shell.docks
    return {name: (window.dockWidgetArea(dock), dock.isFloating(), dock.isHidden(),
                   dock.geometry() if dock.isFloating() else dock.size(),
                   tuple(other.objectName() for other in window.tabifiedDockWidgets(dock)),
                   not dock.visibleRegion().isEmpty())
            for name, dock in docks.items()}


def tab_snapshot(window):
    groups = {frozenset([dock.windowTitle(), *(other.windowTitle() for other in window.tabifiedDockWidgets(dock))])
              for dock in window.shell.docks.values() if window.tabifiedDockWidgets(dock)}
    # Qt caches redundant tab bars after restoreState/tabifyDockWidget. Inspect
    # orders for current dock groups, ignoring duplicate cached strips.
    return sorted({(tuple(bar.tabText(index) for index in range(bar.count())), bar.currentIndex())
                   for bar in window.findChildren(QTabBar, options=Qt.FindChildOption.FindDirectChildrenOnly)
                   if not bar.visibleRegion().isEmpty()
                   and frozenset(bar.tabText(index) for index in range(bar.count())) in groups})


def assert_layout(window, expected):
    current = layout_snapshot(window)
    for name, (area, floating, hidden, geometry, tabs, exposed) in expected.items():
        actual = current[name]
        assert actual[:3] == (area, floating, hidden), (name, actual, expected[name])
        assert actual[4] == tabs, (name, actual[4], tabs)
        assert actual[5] == exposed, (name, actual[5], exposed)
        # Qt does not lay out an inactive tab until it is raised. Its stale
        # widget geometry is not the size of the tab group's splitter.
        if not exposed:
            continue
        assert abs(actual[3].width() - geometry.width()) <= 2, (name, actual[3], geometry)
        assert abs(actual[3].height() - geometry.height()) <= 2, (name, actual[3], geometry)
        if floating:
            assert actual[3].topLeft() == geometry.topLeft()


@pytest.mark.parametrize("arrangement", ["moved", "tabified", "floating", "resized"])
def test_rearranged_layout_survives_round_trips_and_new_window(
    make_window: Callable[[], MainWindow], app: QApplication, arrangement: str,
) -> None:
    window = make_window()
    # Rearrange after an initial round trip, as in the review reproduction.
    assert switch(window, app, "modern") == (True, "")
    assert switch(window, app, "legacy", workspace="2d") == (True, "")
    docks = window.shell.docks
    for name in ("objects", "properties"):
        docks[name].show()
    if arrangement == "moved":
        window.addDockWidget(Qt.DockWidgetArea.TopDockWidgetArea, docks["properties"])
    elif arrangement == "resized":
        docks["properties"].hide()
    elif arrangement == "tabified":
        docks["features"].show()
        window.tabifyDockWidget(docks["objects"], docks["properties"])
        window.tabifyDockWidget(docks["objects"], docks["features"])
        docks["properties"].raise_()
    else:
        docks["settings"].show()
        docks["settings"].setFloating(True)
        docks["settings"].setGeometry(50, 60, 360, 430)
    settle(window, app)
    if arrangement == "tabified":
        bar = next(bar for bar in window.findChildren(QTabBar)
                   if not bar.visibleRegion().isEmpty() and bar.count() == 3
                   and docks["objects"].windowTitle() in [bar.tabText(index) for index in range(bar.count())])
        bar.moveTab(0, 2)
        settle(window, app)
    sized = docks["properties"] if arrangement == "tabified" else docks["objects"]
    width = 500 if arrangement in ("tabified", "floating") else 310
    window.resizeDocks([sized], [width], Qt.Orientation.Horizontal)
    settle(window, app)
    assert abs(sized.width() - width) <= 2
    expected = layout_snapshot(window)
    tabs = tab_snapshot(window)
    for _ in range(4):
        assert switch(window, app, "modern") == (True, "")
        assert switch(window, app, "legacy", workspace="2d") == (True, "")
        settle(window, app)
        assert_layout(window, expected)
        assert tab_snapshot(window) == tabs
        # The switch must persist the fully activated layout, not the narrow
        # transient dock geometry produced while Modern chrome is removed.
        assert window.settings.value("windowState") == window.shell.save_layout()
    window.interface_switcher.faults["initialization"] = "layout rollback"
    ok, message = switch(window, app, "modern")
    assert not ok and "layout rollback" in message
    settle(window, app)
    assert_layout(window, expected)
    assert tab_snapshot(window) == tabs
    # A normal close saves the matching outer geometry as well.
    window._save_layout()
    window.settings.sync()
    restored = make_window()
    # Match the source's initialized 3D tab, whose minimum size differs from
    # the startup placeholder label even while the 2D tab is selected.
    restored.view_host.show_workspace("3d")
    restored.view_host.show_workspace("2d")
    restored.resize(window.size())
    settle(restored, app)
    assert restored.layout_restored[1]
    # The offscreen screen may clamp restoreGeometry during construction;
    # restore the persisted state at the same final outer size as the source.
    assert restored.restoreState(window.settings.value("windowState"), WINDOW_STATE_VERSION)
    settle(restored, app)
    assert_layout(restored, expected)
    assert tab_snapshot(restored) == tabs
