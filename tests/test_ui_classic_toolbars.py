"""Classic M3 toolbar routing, local presentation and persisted placement.
The shared isolated-window fixtures keep all settings out of the real profile.
"""

# ruff: noqa: F811 -- imported pytest fixtures intentionally match test arguments.

from collections.abc import Callable
from unittest.mock import PropertyMock

import pytest
from editing_helpers import fake_provider, object_map
from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QAction
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QDockWidget, QMainWindow, QToolBar, QWidgetAction
from test_features import fx
from toolbar_assertions import assert_modern_has_no_toolbars
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_map, make_window, map_window  # noqa: F401

from tededit.controllers.objects import ObjectsController
from tededit.controllers.schema import Choice
from tededit.document import MapDocument
from tededit.ui.classic.pages import PAGES
from tededit.ui.classic.pane import ToolPane
from tededit.ui.classic.style import classic_widgets
from tededit.ui.classic.toolbars import ClassicToolbars, ToolbarAction
from tededit.ui.main_window import WINDOW_STATE_VERSION, MainWindow

WIDE_WINDOW_WIDTH_PX = 1920
WINDOW_HEIGHT_PX = 900
TOOLBAR_ICON_SIZE_PX = 11  # LF9: nearest integer to 16 physical pixels / 1.5.
CLASSIC_STATE_VERSION = 2
PRE_CLASSIC_STATE_VERSION = 1
EXPECTED_BARS = ("classicStandardBar", "classicModeBar", "classicPanelBar")
EXPECTED_COMMANDS = (
    "file.new_land",
    "file.open",
    "file.save",
    None,
    "objects.cut",
    "objects.copy",
    "objects.paste",
    None,
    "help.about",
)
EXPECTED_MODES: dict[str, set[str]] = {
    "texture": {"Draw", "Sample", "Fill", "Ruler"},
    "height": {"Ruler"},
    "water": {"Ruler"},
    "objects": {"Draw", "Sample", "Scatter", "Ruler"},
}


def test_three_toolbars_in_order(
    make_window: Callable[[], MainWindow], app: QApplication
) -> None:
    window: MainWindow = make_window()
    window.resize(WIDE_WINDOW_WIDTH_PX, WINDOW_HEIGHT_PX)
    app.processEvents()
    bars: tuple[QToolBar, ...] = window.shell.toolbars.bars
    assert tuple(bar.objectName() for bar in bars) == EXPECTED_BARS
    assert len({bar.y() for bar in bars}) == 1
    assert [bar.x() for bar in bars] == sorted(bar.x() for bar in bars)
    for bar in bars:
        assert bar.isMovable() and bar.isVisibleTo(window)
        assert bar.iconSize() == QSize(TOOLBAR_ICON_SIZE_PX, TOOLBAR_ICON_SIZE_PX)
        assert window.toolBarArea(bar) == Qt.ToolBarArea.TopToolBarArea
        assert classic_widgets(bar) == []
    assert bars[-1].toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextBesideIcon


def test_standard_buttons_are_the_shared_commands(
    map_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = map_window
    dispatched: list[str] = []
    monkeypatch.setattr(window.command_dispatcher, "dispatch", dispatched.append)
    actions: list[QAction] = [action for action in window.shell.toolbars.bars[0].actions()
                              if action.text() not in ("Print", "Help") and not isinstance(action, QWidgetAction)]
    assert (
        tuple(None if action.isSeparator() else action.data() for action in actions)
        == EXPECTED_COMMANDS
    )
    for action in actions:
        if action.isSeparator():
            continue
        assert isinstance(action, ToolbarAction)
        source: QAction = window.command_actions[action.data()]
        assert source is action.source and source is not action
        assert (
            action.shortcuts() == []
            and not action.icon().isNull()
            and source.icon().isNull()
        )
        source.setEnabled(True)
        action.trigger()
        assert dispatched[-1] == source.data()


def test_local_actions_mirror_changes_once_and_only_when_different(
    make_window: Callable[[], MainWindow],
    app: QApplication,
) -> None:
    window: MainWindow = make_window()
    source: QAction = QAction("source", window)
    bar: QToolBar = window.shell.toolbars.bars[0]
    action: ToolbarAction = ToolbarAction(source, "new", bar)
    source.changed.connect(action._on_shared_action_changed)
    source.setText("renamed")
    source.setCheckable(True)
    source.setChecked(True)
    source.setToolTip("why disabled")
    source.setStatusTip("status reason")
    source.setEnabled(False)
    assert (
        action.text(),
        action.isEnabled(),
        action.isCheckable(),
        action.isChecked(),
        action.toolTip(),
        action.statusTip(),
    ) == ("renamed", False, True, True, "why disabled", "status reason")
    changed: QSignalSpy = QSignalSpy(action.changed)
    source.changed.emit()
    assert changed.count() == 0
    toolbar: ClassicToolbars = window.shell.toolbars
    registered_links: int = len(toolbar.links._items)
    for destination in ("modern", "legacy", "modern", "legacy"):
        assert switch(window, app, destination) == (True, "")
    assert len(toolbar.links._items) == registered_links


def test_print_help_and_animation_toolbar_entries(make_window: Callable[[], MainWindow]) -> None:
    window: MainWindow = make_window()
    labels: list[str] = [
        action.text().replace("&", "").lower()
        for bar in window.shell.toolbars.bars
        for action in bar.actions()
    ]
    assert "print" in labels and "help" in labels and "animation" in labels
    assert not window.shell.profile_combo.parentWidget() in window.shell.toolbars.bars


def test_sub_mode_buttons_per_page(map_window: MainWindow) -> None:
    window: MainWindow = map_window
    toolbar: ClassicToolbars = window.shell.toolbars
    modes: dict[str, QAction] = {
        action.text(): action for action in toolbar.bars[1].actions()
    }
    pane: ToolPane = window.shell.tool_pane
    pane.select_page("texture")
    for mode in ("Sample", "Fill", "Draw"):
        modes[mode].trigger()
        assert window.controllers.texture.get("mode") == mode
        assert [name for name, action in modes.items() if action.isChecked()] == [mode]
    for page_id in ("texture", "height", "water"):
        pane.select_page(page_id)
        modes["Ruler"].trigger()
        assert (
            window.controllers.tool() == "Measure" and pane.current_page_id == page_id
        )
        assert [name for name, action in modes.items() if action.isChecked()] == [
            "Ruler"
        ]
    pane.select_page("texture")
    window.controllers.session_controller.set("tool", "Paint passability")
    passability_mode: str = window.controllers.passability.get("mode")
    modes["Fill"].trigger()
    assert window.controllers.tool() == "Paint texture"
    assert window.controllers.passability.get("mode") == passability_mode
    pane.select_page("objects")
    window.controllers.objects.set("mode", "Place")
    modes["Sample"].trigger()
    assert window.controllers.objects.get("mode") == "Eyedropper"
    modes["Draw"].trigger()
    assert window.controllers.objects.get("mode") == "Place"
    modes["Ruler"].trigger()
    assert window.controllers.objects.get("mode") == "Ruler"
    modes["Draw"].trigger()
    assert window.controllers.objects.get("mode") == "Place"
    # Scatter's existing refusal (no placement type) restores the checked mode.
    window.controllers.objects.set("placement_type", None)
    modes["Scatter"].trigger()
    assert modes["Draw"].isChecked() and not modes["Scatter"].isChecked()
    window.controllers.objects.set("mode", "Select")
    modes["Sample"].trigger()
    modes["Draw"].trigger()
    assert window.controllers.objects.get("mode") == "Select"
    assert all(action.actionGroup().isExclusive() for action in modes.values())


@pytest.mark.parametrize("refresh_before_click", (False, True))
def test_texture_sub_modes_preserve_state_on_refused_tool_switch(
    map_window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    refresh_before_click: bool,
) -> None:
    window: MainWindow = map_window
    toolbar: ClassicToolbars = window.shell.toolbars
    window.shell.tool_pane.select_page("texture")
    assert window.document.kind == "land"
    monkeypatch.setattr(MapDocument, "editable", PropertyMock(return_value=False))
    assert window.controllers.session_controller.set("tool", "Measure")
    assert window.shell.tool_pane.current_page_id == "texture"
    modes: dict[str, QAction] = {
        action.text(): action for action in toolbar.bars[1].actions()
    }
    assert window.controllers.texture.get("mode") == "Draw"
    if refresh_before_click:
        toolbar.sync()
        choice: Choice = next(
            choice
            for choice in window.controllers.session_controller.choices("tool")
            if choice.value == "Paint texture"
        )
        reason: str = choice.reason or "Paint texture is unavailable"
        for name in ("Draw", "Sample", "Fill"):
            assert not modes[name].isEnabled()
            assert modes[name].toolTip() == reason
            assert modes[name].statusTip() == reason
    else:
        # A queued click can arrive after availability changed but before refresh.
        toolbar.mode_actions["Fill"].setEnabled(True)
        modes["Fill"].setEnabled(True)
    modes["Fill"].trigger()
    assert window.controllers.tool() == "Measure"
    assert window.controllers.texture.get("mode") == "Draw"
    assert [name for name, action in modes.items() if action.isChecked()] == ["Ruler"]


def test_sub_mode_enabling_matches_the_inventory(map_window: MainWindow) -> None:
    window: MainWindow = map_window
    modes: list[QAction] = window.shell.toolbars.bars[1].actions()
    for spec in PAGES:
        window.shell.tool_pane.select_page(spec.id)
        assert {
            action.text() for action in modes if action.isEnabled()
        } == EXPECTED_MODES.get(spec.id, set())
        for action in modes:
            if not action.isEnabled():
                assert action.toolTip() and action.statusTip()


def test_objects_scatter_and_parked_draw_choice(
    make_window: Callable[[], MainWindow],
    app: QApplication,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = object_map()
    window.show_document(document)
    objects: ObjectsController = window.controllers.objects
    objects.provider = fake_provider(window.document)
    assert objects.set("placement_type", objects.placement_choices()[0].value)
    window.shell.tool_pane.select_page("objects")
    modes: dict[str, QAction] = {
        action.text(): action for action in window.shell.toolbars.bars[1].actions()
    }
    modes["Scatter"].trigger()
    assert objects.get("mode") == "Scatter" and modes["Scatter"].isChecked()
    assert switch(window, app, "modern") == (True, "")
    objects.set("mode", "Place")
    objects.set("mode", "Ruler")
    assert switch(window, app, "legacy") == (True, "")
    assert modes["Ruler"].isChecked()
    modes["Draw"].trigger()
    assert objects.get("mode") == "Place" and modes["Draw"].isChecked()


def test_panel_buttons_check_the_current_page(map_window: MainWindow) -> None:
    window: MainWindow = map_window
    actions: list[QAction] = [action for action in window.shell.toolbars.bars[2].actions()
                              if not action.isSeparator()]
    assert [action.text() for action in actions] == [
        *[spec.label for spec in PAGES[:-1]], "Animation", PAGES[-1].label,
    ]
    assert actions[-2].source is window.animation_action
    actions[-2].trigger()
    assert window.animation_dialog.isVisible()
    window.animation_dialog.close()
    actions = [action for action in actions if action.source is not window.animation_action]
    for action in actions:
        assert isinstance(action, ToolbarAction)
        assert action.source is window.shell.tool_pane.page_actions[action.data()]
        action.trigger()
        assert window.shell.tool_pane.current_page_id == action.data()
        assert [item for item in actions if item.isChecked()] == [action]
        assert action.actionGroup().isExclusive()
    window.controllers.session_controller.set("tool", "Noise")
    assert [action.data() for action in actions if action.isChecked()] == ["height"]
    document: MapDocument = MapDocument.from_bytes(fx.space_map(), "space.ted")
    window.show_document(document)
    for spec, action in zip(PAGES, actions):
        assert action.isEnabled() == (not spec.land_only)
        if spec.land_only:
            assert "land map" in action.toolTip() and "land map" in action.statusTip()


def test_toolbars_absent_in_modern(map_window: MainWindow, app: QApplication) -> None:
    window: MainWindow = map_window
    toolbar: ClassicToolbars = window.shell.toolbars
    assert switch(window, app, "modern") == (True, "")
    assert_modern_has_no_toolbars(window)
    assert toolbar.toolbar_action not in window.actions()
    assert switch(window, app, "legacy") == (True, "")
    assert window.shell.toolbars is toolbar
    assert all(bar.isVisibleTo(window) for bar in toolbar.bars)
    assert all(action.icon().isNull() for action in window.command_actions.values())


@pytest.mark.parametrize("mounted, visible", ((False, True), (True, False)))
def test_modern_toolbar_assertion_rejects_unrelated_bars(
    map_window: MainWindow,
    app: QApplication,
    mounted: bool,
    visible: bool,
) -> None:
    window: MainWindow = map_window
    assert switch(window, app, "modern") == (True, "")
    unrelated: QToolBar = QToolBar("Unrelated", window)
    unrelated.setObjectName("unrelatedBar")
    if mounted:
        window.addToolBar(unrelated)
    unrelated.setVisible(visible)
    with pytest.raises(AssertionError, match="unrelatedBar"):
        assert_modern_has_no_toolbars(window)
    unrelated.hide()
    window.removeToolBar(unrelated)
    assert_modern_has_no_toolbars(window)


def test_toolbar_positions_saved_in_the_layout(
    make_window: Callable[[], MainWindow],
    app: QApplication,
) -> None:
    window: MainWindow = make_window()
    standard: QToolBar
    modes: QToolBar
    panels: QToolBar
    standard, modes, panels = window.shell.toolbars.bars
    window.addToolBar(Qt.ToolBarArea.BottomToolBarArea, modes)
    window.insertToolBarBreak(panels)
    window.shell.toolbars.toolbar_action.trigger()
    app.processEvents()
    assert standard.isHidden()
    assert WINDOW_STATE_VERSION == CLASSIC_STATE_VERSION
    window._save_layout()
    reopened: MainWindow = make_window()
    restored_standard: QToolBar
    restored_modes: QToolBar
    restored_panels: QToolBar
    restored_standard, restored_modes, restored_panels = reopened.shell.toolbars.bars
    assert restored_standard.isHidden()
    assert window.toolBarArea(modes) == reopened.toolBarArea(restored_modes)
    assert reopened.toolBarBreak(restored_panels)
    assert switch(window, app, "modern") == (True, "")
    assert switch(window, app, "legacy") == (True, "")
    assert (
        standard.isHidden()
        and window.toolBarArea(modes) == Qt.ToolBarArea.BottomToolBarArea
    )
    assert window.toolBarBreak(panels)
    window.shell.reset_layout_action.trigger()
    assert all(
        window.toolBarArea(bar) == Qt.ToolBarArea.TopToolBarArea
        and not window.toolBarBreak(bar)
        and not bar.isHidden()
        for bar in window.shell.toolbars.bars
    )


def test_ctrl_t_toggles_only_the_standard_bar(
    make_window: Callable[[], MainWindow], app: QApplication
) -> None:
    window: MainWindow = make_window()
    window.activateWindow()
    window.setFocus()
    app.processEvents()
    standard: QToolBar
    modes: QToolBar
    panels: QToolBar
    standard, modes, panels = window.shell.toolbars.bars
    QTest.keyClick(window, Qt.Key.Key_T, Qt.KeyboardModifier.ControlModifier)
    assert standard.isHidden() and not window.shell.toolbars.toolbar_action.isChecked()
    assert modes.isVisibleTo(window) and panels.isVisibleTo(window)
    QTest.keyClick(window, Qt.Key.Key_T, Qt.KeyboardModifier.ControlModifier)
    assert (
        standard.isVisibleTo(window)
        and window.shell.toolbars.toolbar_action.isChecked()
    )


def test_m2_version_2_layout_keeps_the_default_toolbar_row(
    make_window: Callable[[], MainWindow],
    app: QApplication,
) -> None:
    window: MainWindow = make_window()
    old_window: QMainWindow = QMainWindow()
    old_pane: QDockWidget = QDockWidget("Tool pane", old_window)
    old_pane.setObjectName("toolPaneDock")
    old_window.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, old_pane)
    window.settings.setValue("windowState", old_window.saveState(CLASSIC_STATE_VERSION))
    old_window.deleteLater()
    reopened: MainWindow = make_window()
    reopened.resize(WIDE_WINDOW_WIDTH_PX, WINDOW_HEIGHT_PX)
    app.processEvents()
    bars: tuple[QToolBar, ...] = reopened.shell.toolbars.bars
    assert reopened.layout_restored[1]
    assert all(
        bar.isVisibleTo(reopened) and not reopened.toolBarBreak(bar) for bar in bars
    )
    assert len({bar.y() for bar in bars}) == 1


def test_replacement_bars_restore_and_persist_the_saved_positions(
    make_window: Callable[[], MainWindow],
    app: QApplication,
) -> None:
    window: MainWindow = make_window()
    modes: QToolBar = window.shell.toolbars.bars[1]
    window.addToolBar(Qt.ToolBarArea.BottomToolBarArea, modes)
    window.shell.toolbars.toolbar_action.trigger()
    app.processEvents()
    assert switch(window, app, "modern") == (True, "")
    window.interface_switcher.release_parked()
    assert switch(window, app, "legacy") == (True, "")
    standard: QToolBar = window.shell.toolbars.bars[0]
    modes = window.shell.toolbars.bars[1]
    assert (
        standard.isHidden()
        and window.toolBarArea(modes) == Qt.ToolBarArea.BottomToolBarArea
    )
    reopened: MainWindow = make_window()
    assert reopened.shell.toolbars.bars[0].isHidden()
    assert (
        reopened.toolBarArea(reopened.shell.toolbars.bars[1])
        == Qt.ToolBarArea.BottomToolBarArea
    )


@pytest.mark.parametrize("layout_kind", ("old_version", "malformed"))
def test_replacement_rejects_invalid_deferred_layouts(
    make_window: Callable[[], MainWindow],
    app: QApplication,
    layout_kind: str,
) -> None:
    window: MainWindow = make_window()
    rejected: QByteArray = (
        window.layout_snapshot(PRE_CLASSIC_STATE_VERSION)
        if layout_kind == "old_version"
        else QByteArray(b"malformed Qt state")
    )
    assert switch(window, app, "modern") == (True, "")
    window.interface_switcher.release_parked()
    window.settings.setValue("windowState", rejected)
    assert switch(window, app, "legacy") == (True, "")
    assert all(
        window.toolBarArea(bar) == Qt.ToolBarArea.TopToolBarArea and not bar.isHidden()
        for bar in window.shell.toolbars.bars
    )
    assert all(
        dock.isHidden()
        for name, dock in window.shell.docks.items()
        if name != "tool_pane"
    )
    assert window.settings.value("windowState") != rejected
    assert window.shell.restore_layout(window.settings.value("windowState"))


def test_replacement_bars_build_after_the_timed_swap(
    make_window: Callable[[], MainWindow],
    app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window: MainWindow = make_window()
    window._replace_shell("modern")
    builds: list[int] = []
    original: Callable[[ClassicToolbars], None] = ClassicToolbars.ensure_built

    def build(toolbars: ClassicToolbars) -> None:
        assert window.interface_switcher.pending is None
        builds.append(len(window.interface_switcher.timings))
        original(toolbars)

    monkeypatch.setattr(ClassicToolbars, "ensure_built", build)
    assert switch(window, app, "legacy") == (True, "")
    assert builds == [1]
    assert all(bar.isVisibleTo(window) for bar in window.shell.toolbars.bars)
