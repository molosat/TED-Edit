"""Retained Legacy Classic row proofs from legacy-classic section 7.1.
Aliases reuse the milestone assertions and their isolated fixtures.
"""

# ruff: noqa: F401, F811 -- row aliases and imported fixtures are pytest entry points.
from collections.abc import Callable
from pathlib import Path

import pytest

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QAction, QColor, QImage, QWheelEvent
from PySide6.QtWidgets import QApplication, QScrollBar, QTabWidget

from tededit.document import MapDocument
from tededit.budget import Budget
from editing_helpers import object_map
from test_ui_budget import segment
from tededit.ui.classic.field_row import ClassicField
from tededit.ui.classic.pane import ClassicPage, ToolPane
from tededit.ui.classic.status import ClassicStatusBar
from tededit.ui.main_window import MainWindow
from test_ui_shells import app, fake_3d, make_map, make_window, map_window, settings_map
from test_ui_classic_pages import synthetic_textures, PAGE_INVENTORY, fake_provider
from tededit.controllers.objects import ObjectsController
from tededit.templates import TemplateChoice
from tededit.ui.classic.object_tree import ObjectPreview
from test_ui_session import run_until
from test_ui_classic_cinematic import cinematic_window
from test_ui_interface_switch import switch
from test_ui_classic_toolbars import test_standard_buttons_are_the_shared_commands as assert_standard_commands
from test_ui_classic_toolbars import test_toolbars_absent_in_modern as assert_modern_bars_absent
from test_parity_dialogs import test_ctrl_m_shows_map_settings_in_both_shells as assert_map_properties
from test_ui_modern_objects import modern_objects, test_status_texts_both_shells as assert_object_status

from test_ui_classic_startup import test_title_hyphen_in_legacy_em_dash_in_modern as test_a2
from test_ui_classic_layout import test_swap_round_trip_keeps_the_classic_layout as test_a3
from test_ui_classic_pane import test_pane_is_a_titleless_fixed_left_dock as test_a6
from test_ui_classic_toolbars import test_panel_buttons_check_the_current_page as test_a9
from test_ui_classic_toolbars import test_sub_mode_buttons_per_page as test_a12
from test_ui_classic_cursors import test_legacy_cursor_set_and_modern_unchanged as test_a14
from test_ui_classic_layout import test_version_1_layout_is_ignored as test_a16
from test_ui_classic_menus import test_inline_recent_files_four_then_more as test_b11
from test_ui_classic_menus import test_modern_menu_tree_unchanged_except_agent_actions as assert_modern_menu
from test_ui_classic_menus import test_ctrl_t_ctrl_b_legacy_only_no_conflicts as test_d1
from test_ui_classic_status import test_message_holds_then_stats_return as test_d11
from test_ui_classic_status import test_mouse_and_hit_panes_follow_the_cursor as test_d12
from test_ui_classic_status import test_readout_wording_unchanged_in_context_pane as test_d13
from test_ui_classic_status import test_stats_pane_folds_counts_and_objects_once as assert_stats_counts
from test_ui_classic_status import test_lock_key_panes as test_d16
from test_ui_classic_startup import test_legacy_opens_on_3d_first_tab as test_d18
from test_ui_classic_pages import test_slot_grid_selects_the_slot_and_shows_thumbnails as test_f20
from test_ui_classic_pages import test_type_tree_categories_add_list_and_preview as test_g1
from test_ui_classic_cinematic import test_tabs_in_the_original_order_multiple_rows as test_i1
from test_ui_classic_cinematic import test_events_tab_hosts_the_replay_editor as test_i5


WHEEL_STEP_UNITS = 120


def test_a5(map_window: MainWindow, app: QApplication) -> None:
    pane: ToolPane = map_window.shell.tool_pane
    for spec in pane.page_actions:
        pane.select_page(spec)
        app.processEvents()
        page: ClassicPage = pane.pages[spec]
        assert page.verticalScrollBarPolicy() != Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    pane.select_page("height")
    page = pane.pages["height"]
    app.processEvents()
    scroll: QScrollBar = page.verticalScrollBar()
    assert scroll.maximum() > 0
    scroll.setValue(0)
    position: QPointF = QPointF(page.viewport().rect().center())
    event: QWheelEvent = QWheelEvent(position, position, QPoint(), QPoint(0, -WHEEL_STEP_UNITS),
                                   Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                                   Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(page.viewport(), event)
    assert scroll.value() == 0


def test_a10(map_window: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    assert_standard_commands(map_window, monkeypatch)
    assert_modern_bars_absent(map_window, app)


def test_d14(modern_objects: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    assert_object_status(modern_objects, app, "legacy", monkeypatch)
    modern_objects.controllers.objects.set_hovered(12)
    status: ClassicStatusBar = modern_objects.shell.status
    assert "PROP_A" in status.panes["classicContextPane"].toolTip()
    assert status.panes["classicIndexPane"].text() == "2 of 3"
    assert status.panes["classicObjectsPane"].text() == "6 Objects"


def test_d15(modern_objects: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    assert_object_status(modern_objects, app, "modern", monkeypatch)
    assert switch(modern_objects, app, "legacy") == (True, "")
    modern_objects.controllers.objects.set_hovered(12)
    status: ClassicStatusBar = modern_objects.shell.status
    assert status.panes["classicIndexPane"].text() == "2 of 3"
    assert status.panes["classicObjectsPane"].text() == "6 Objects"


def test_f21(make_window: Callable[[], MainWindow], settings_map: tuple[MapDocument, bytes], app: QApplication) -> None:
    window: MainWindow = make_window()
    window.show_document(settings_map[0])
    window.shell.tool_pane.select_page("texture")
    page: ClassicPage = window.shell.tool_pane.pages["texture"]
    assert page.groups["Material Settings"].isVisibleTo(window)
    material: ClassicField = page.controls["texture.layer_material"][0]
    assert material.target(material._field_spec) == {"slot": window.controllers.texture.get("slot")}
    window.settings_dock.ensure_built()
    tabs: QTabWidget = window.settings_dock.tabs
    assert "Layer materials" in [tabs.tabText(index) for index in range(tabs.count())]


def test_j1(make_window: Callable[[], MainWindow], app: QApplication) -> None:
    window: MainWindow = make_window()
    assert window.command_actions["map.properties"] in window.file_menu.actions()
    assert window.command_actions["map.properties"] not in window.tools_menu.actions()
    assert_map_properties(make_window, app)


def test_i12(make_window: Callable[[], MainWindow]) -> None:
    window: MainWindow = make_window()
    window.shell.tool_pane.select_page("environment")
    page: ClassicPage = window.shell.tool_pane.pages["environment"]
    inventory: tuple[tuple[str, tuple[str, ...]], ...] = next(groups for page_id, _citation, groups in PAGE_INVENTORY if page_id == "environment")
    assert tuple(group.label for group in page.spec.groups if not group.advanced and group.label != "TED-Edit") == tuple(name for name, _rows in inventory)
    assert all(page.groups[name].isVisibleTo(window) for name, _rows in inventory)


def test_b24(make_window: Callable[[], MainWindow], app: QApplication) -> None:
    window: MainWindow = make_window()
    assert window.command_actions["file.test_again"] not in window.file_menu.actions()
    actions: list[QAction] = window.tools_menu.actions()
    assert actions[actions.index(window.command_actions["file.test_in_game"]) + 1].isSeparator()
    assert actions[-1].menu() is window.shell.classic_menus.ted_edit_menus["tools"]
    assert window.command_actions["file.test_again"] in actions[-1].menu().actions()
    assert_modern_menu(make_window, app)


def test_d30(make_window: Callable[[], MainWindow], app: QApplication) -> None:
    assert_stats_counts(make_window, app)
    window: MainWindow = make_window()
    window.show_document(object_map())
    window.update_budget()
    shown: Budget = window.budget()
    assert switch(window, app, "modern") == (True, "")
    window.update_budget()
    assert segment(window) == (shown.text, shown.tooltip)


def test_g25(
    make_window: Callable[[], MainWindow], app: QApplication, monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    window: MainWindow = make_window()
    document: MapDocument = object_map()
    window.show_document(document)
    window.template_provider = fake_provider(document)
    objects: ObjectsController = window.controllers.objects
    objects.provider = window.template_provider
    objects.catalogue_changed()
    window.shell.tool_pane.select_page("objects")
    preview: ObjectPreview = window.shell.tool_pane.pages["objects"].controls["object_preview"][0]
    run_until(app, lambda: preview._signature is not None)
    image: QImage = QImage(1, 1, QImage.Format.Format_ARGB32)
    colour: QColor = QColor("red")
    image.fill(colour)
    path: Path = tmp_path / "preview.png"
    assert image.save(str(path))
    monkeypatch.setattr(window.thumbnail_manager, "path", lambda _name, _kind: path)
    choice: TemplateChoice = objects.get("placement_type")
    window.thumbnail_manager.card_ready.emit(choice.name, document.kind, str(path))
    run_until(app, lambda: preview.image.pixmap() is not None and not preview.image.pixmap().isNull())
    assert preview.image.pixmap().toImage().pixelColor(0, 0) == colour


def test_a4(make_window: Callable[[], MainWindow], app: QApplication) -> None:
    window: MainWindow = make_window()
    pane: ToolPane = window.shell.tool_pane
    for page_id in pane.page_actions:
        pane.select_page(page_id)
    app.processEvents()
    widest_page_px: int = max(page.minimumSizeHint().width() for page in pane.pages.values())
    assert pane.stack.minimumSizeHint().width() >= widest_page_px
    assert pane.minimumSizeHint().width() >= pane.stack.minimumSizeHint().width()


def test_c8(make_window: Callable[[], MainWindow]) -> None:
    window: MainWindow = make_window()
    assert window.command_actions["passability.reset"] in window.edit_menu.actions()
    assert window.command_actions["passability.reset"] not in window.tools_menu.actions()


def test_c9(make_window: Callable[[], MainWindow]) -> None:
    window: MainWindow = make_window()
    assert window.command_actions["water.convert"] in window.edit_menu.actions()
    assert window.command_actions["water.convert"] not in window.tools_menu.actions()
