"""Modern object chrome acceptance; real controllers and substitute viewport."""
from dataclasses import replace

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, Qt
from PySide6.QtGui import QAction, QFont
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QGroupBox, QLabel, QPushButton, QScrollArea, QScrollBar, QSplitter, QWidget
from pytest import MonkeyPatch

from editing_helpers import app, fake_3d, make_window, object_map, fake_provider, retype_provider
from test_ui_interface_switch import switch
from test_ui_modern_scaling import layout_font, tab_targets  # noqa: F401
from test_viewport_input import mouse
from tededit import spline_groups
from tededit.controllers.objects import ObjectsController
from tededit.controllers.search import SearchEntry
from tededit.palette import Palette
from tededit.placement_tools import Unresolved
from tededit.templates import TemplateChoice, TemplateProvider
from tededit.ui.controls import build_control
from tededit.ui.main_window import MainWindow
from tededit.ui.object_editors import TypePicker
from tededit.ui.palette import CommandPalette
from tededit.ui.shells.context_bar import ContextBar
from tededit.ui.shells.modern import ModernShell
from tededit.ui.shells.right_panel import RightPanel
from tededit.ui.theme import unthemed_widgets
from tededit.ui.viewport_input import ViewportInput

DETAILS_WINDOW_SIZE_PX = (1024, 768)
WIDE_CONTEXT_WINDOW_SIZE_PX = (1280, 800)
CONTEXT_HEIGHT_PX = 44
FIXED_ACTIONS_ONLY_BAR_WIDTH_PX = 300
DEFAULT_DETAILS_WIDTH_PX = 296
SPLINE_INTERVAL_WORLD = 50.0
SPLINE_POINTS_WORLD = ((100.0, 320.0), (300.0, 360.0), (520.0, 320.0))
BRUSH_RADIUS_WORLD = 125.0
PLACEMENT_POINT_WORLD = (100.0, 200.0, 0.0)
MIRRORED_PLACEMENT_COUNT = 2
SELECTION_IDS = (11, 12, 13)


@pytest.fixture
def modern_objects(make_window, app):
    window = make_window()
    document = object_map()
    window.show_document(document)
    window.template_provider = fake_provider(document)
    window.type_names = window.template_provider.names
    window.controllers.objects.provider = window.template_provider
    assert switch(window, app, "modern") == (True, "")
    window.shell.activate_entry("Objects")
    app.processEvents()
    return window


def placement_picker(window):
    """The Tool Details type picker, shown. A hidden picker refreshes when shown."""
    panel = window.shell.right_panel
    panel.focus_details("objects", "objects.placement_type")
    picker = panel.controls["objects.placement_type"]
    QApplication.processEvents()  # a shown picker fills on the next event-loop turn
    assert picker.isVisible() and not picker._stale
    return picker


def test_objects_rail_live(modern_objects, app):
    window = modern_objects
    shell = window.shell
    assert not shell.rail_buttons["Objects"].deferred
    shell.activate_entry("Height")
    window.activateWindow()
    window.terrain_view.setFocusPolicy(Qt.StrongFocus)
    window.terrain_view.setFocus()
    QTest.keyClick(window.terrain_view, Qt.Key_5)
    app.processEvents()
    assert shell.entry == "Objects"
    assert window.controllers.objects.get("mode") == "Select"
    assert "objects.properties" in shell.reachable()


def test_objects_context_bar_never_scrolls_at_1024(modern_objects, app):
    window = modern_objects
    controller = window.controllers.objects
    controller.set("placement_type", controller.placement_choices()[0].value)
    controller.set("mode", "Scatter")
    window.resize(1024, 768)
    app.processEvents()
    bar = window.shell.context_bar
    bar._fit_to_width()
    assert not bar.findChildren(QScrollArea)
    assert {"objects.scatter_rate", "objects.scatter_radius"} <= set(bar.controls)
    assert bar.more_menu.actions()
    assert all(bar.rect().contains(holder.geometry().translated(holder.parentWidget().pos()))
               for _, holder in bar.pages["objects"][2] if holder.isVisible())


@pytest.mark.parametrize(("mirror", "placed_count"), [("Off", 1), ("X", MIRRORED_PLACEMENT_COUNT)])
def test_context_picker_keeps_game_type_after_first_placement(
    modern_objects: MainWindow, app: QApplication, mirror: str, placed_count: int,
) -> None:
    window: MainWindow = modern_objects
    objects: ObjectsController = window.controllers.objects
    # PROP_C is offered only by the game catalogue, so the picker starts on PROP_C (game).
    provider: TemplateProvider = retype_provider(window.document)
    provider.game[window.document.kind] = replace(provider.index, templates={"PROP_C": provider.index.templates["PROP_C"]})
    provider.index = window.template_provider.index
    window.template_provider = provider
    objects.catalogue_changed()

    game_choice: TemplateChoice = TemplateChoice("PROP_C", "game")
    assert objects.set("placement_type", game_choice)
    assert objects.set("mode", "Place")
    assert window.controllers.session_controller.set("mirror", mirror)
    window.resize(*WIDE_CONTEXT_WINDOW_SIZE_PX)
    app.processEvents()
    picker: TypePicker = window.shell.context_bar.controls["objects.placement_type"]
    assert picker.isVisible()
    picker.refresh()
    assert picker.combo.currentText() == "PROP_C (game)"
    assert not objects.get("add_list")

    assert objects.begin_place(PLACEMENT_POINT_WORLD, line=False)
    assert objects.end_place()
    app.processEvents()
    assert len(objects.session.selection) == placed_count
    assert picker.combo.currentText() == "PROP_C (map)"
    assert picker.combo.currentData() == objects.get("placement_type")


def test_pending_spline_bar_at_both_widths(
    layout_font: QFont, modern_objects: MainWindow, app: QApplication, monkeypatch: MonkeyPatch,
) -> None:
    window: MainWindow = modern_objects
    shell: ModernShell = window.shell
    bar: ContextBar = shell.context_bar
    objects: ObjectsController = window.controllers.objects
    assert objects.set("placement_type", objects.provider.choices()[0])
    assert objects.set("mode", "Spline")
    for point in SPLINE_POINTS_WORLD:
        assert objects.spline_add_point(*point)
    shell.hint.close_hint()
    interval: QWidget = bar.controls["objects.spline_interval"]
    for size_px in (WIDE_CONTEXT_WINDOW_SIZE_PX, DETAILS_WINDOW_SIZE_PX):
        window.resize(*size_px)
        app.processEvents()
        assert bar.height() == CONTEXT_HEIGHT_PX
        assert bar.more.text() == "Tool details"
        assert not [scrollbar for scrollbar in bar.findChildren(QScrollBar) if scrollbar.window() is bar.window()]
        buttons: tuple[QWidget, ...] = (shell.interface_toggle, bar.more,
                                        bar.findChild(QPushButton, "objects.spline_apply"),
                                        bar.findChild(QPushButton, "objects.spline_cancel"))
        for button in buttons:
            assert button.isVisible() and button.isEnabled()
            assert bar.rect().contains(QRect(button.mapTo(bar, QPoint()), button.size()))
        for _, holder in bar.pages["objects"][2]:
            if holder.isVisible():
                assert holder.width() >= holder.sizeHint().width()
                assert bar.rect().contains(QRect(holder.mapTo(bar, QPoint()), holder.size()))
        assert bar.controls["objects.mode"].isVisible() and bar.controls["objects.spline_types"].isVisible()
        assert interval.isVisible() == (size_px == WIDE_CONTEXT_WINDOW_SIZE_PX)
        targets: set[QWidget] = {*buttons, bar.controls["objects.mode"].combo,
                                 bar.controls["objects.spline_types"].combo}
        if interval.isVisible():
            targets.add(interval.draft_focus_widget())
        reached, trail = tab_targets(window, app, targets)
        assert reached == targets, trail
    watched_keys: list[str] = []
    ranked_keys = bar._ranked_keys

    def watch_ranking() -> tuple[str, ...]:
        keys: tuple[str, ...] = ranked_keys()
        watched_keys.extend(keys)
        return keys

    monkeypatch.setattr(bar, "_ranked_keys", watch_ranking)
    assert objects.spline.begin_drag(0)
    for point in SPLINE_POINTS_WORLD[1:]:
        objects.spline.drag_to(*point)
        app.processEvents()
    assert not watched_keys


def test_overflow_targets_exact_editor(
    layout_font: QFont, modern_objects: MainWindow, app: QApplication,
) -> None:
    window: MainWindow = modern_objects
    shell: ModernShell = window.shell
    bar: ContextBar = shell.context_bar
    objects: ObjectsController = window.controllers.objects
    assert objects.set("mode", "Spline")
    assert objects.spline_add_point(*SPLINE_POINTS_WORLD[0])
    shell.hint.close_hint()
    window.resize(*WIDE_CONTEXT_WINDOW_SIZE_PX)
    app.processEvents()
    field: QWidget = bar.controls["objects.spline_interval"].draft_focus_widget()
    window.activateWindow()
    field.setFocus()
    assert app.focusWidget() is field
    window.resize(*DETAILS_WINDOW_SIZE_PX)
    app.processEvents()
    assert app.focusWidget() is bar.more
    requested = QSignalSpy(bar.details_requested)
    QTest.keyClick(bar.more, Qt.Key.Key_Down)
    app.processEvents()
    menu = bar.more_menu
    assert menu.isVisible()
    actions = menu.actions()
    assert actions[0].objectName() == "objects.spline_interval"
    assert actions[0].text() == "Spline interval"
    if menu.activeAction() is None:
        QTest.keyClick(menu, Qt.Key.Key_Down)
    QTest.keyClick(menu, Qt.Key.Key_Return)
    app.processEvents()
    assert requested.count() == 1 and requested.at(0) == ["objects.spline_interval"]
    panel: RightPanel = shell.right_panel
    assert panel.tabs.currentWidget() is panel.details
    assert app.focusWidget() is panel.controls["objects.spline_interval"].draft_focus_widget()
    assert objects.spline.pending()
    assert shell.activate_entry("Height")
    assert window.controllers.height.set("operation", "Ramp")
    bar.setFixedWidth(FIXED_ACTIONS_ONLY_BAR_WIDTH_PX)
    app.processEvents()
    operation: QAction = next(action for action in bar.more_menu.actions()
                              if action.objectName() == "height.operation")
    operation.trigger()
    assert panel.controller_id == "height"
    assert app.focusWidget() is panel.controls["height.operation"].draft_focus_widget()


def test_tool_details_objects_groups(modern_objects, monkeypatch):
    panel = modern_objects.shell.right_panel
    assert {"Place", "Scatter", "Properties"} <= {w.title() for w in panel.findChildren(QGroupBox)}
    calls = []
    monkeypatch.setattr(modern_objects.command_dispatcher, "dispatch", lambda cid, **kw: calls.append(cid))
    for cid in ("objects.place_at_centre", "objects.clear_add_list", "objects.duplicate", "objects.delete"):
        button = panel.findChild(QWidget, cid)
        assert button is not None
        button.setEnabled(True)
        button.click()
    assert calls == ["objects.place_at_centre", "objects.clear_add_list", "objects.duplicate", "objects.delete"]


@pytest.mark.parametrize("key", ("objects.placement_type", "objects.properties", "objects.add_list"))
def test_build_control_bespoke_objects(modern_objects, key):
    shell = modern_objects.shell
    _, setting = modern_objects.controllers.registry.setting(key)
    widget = build_control(shell.binder.scope(shell.root), key, setting, shell.root)
    assert widget.property("tedTheme")


def test_theme_leak_objects(modern_objects):
    shell = modern_objects.shell
    assert not [w for root in shell.theme_roots() for w in unthemed_widgets(root)]


@pytest.mark.parametrize("shell_name", ("legacy", "modern"))
def test_status_texts_both_shells(modern_objects, app, shell_name, monkeypatch):
    window = modern_objects
    if shell_name == "legacy":
        assert switch(window, app, "legacy")[0]
    controller = window.controllers.objects
    monkeypatch.setattr(controller.provider, "type_name", lambda *_: pytest.fail("Hover resolved a type"))
    controller.set_hovered(12)
    controller.ruler_click((0, 0, 0))
    controller.ruler_hover((60, 80, 0))
    text = window.object_status.text() if shell_name == "legacy" else " | ".join(window.shell.status.segments.values())
    count_text: str = "6 Objects" if shell_name == "legacy" else "6 objects"
    assert "PROP_A" in text and "2 of 3" in text and count_text in text
    if shell_name == "modern":
        assert text.casefold().count("6 objects") == 1
    assert "Ruler: 100.00 (2D 100.00)" in text and "5.00 cells" in text
    controller.report("info", controller.ruler_text())
    controller.ruler_clear()
    controller.set_hovered(None)
    text = window.object_status.text() if shell_name == "legacy" else " | ".join(window.shell.status.segments.values())
    assert "Ruler:" not in text and "2 of 3" not in text
    assert "Ruler:" not in window.statusBar().currentMessage()
    assert not window.document.history.labels


def test_progress_pill_tracks_manager(modern_objects):
    window = modern_objects
    pill = window.shell.thumbnail_pill
    window.thumbnail_manager.progress.emit(412, 2219)
    assert pill.text() == "Thumbnails 412 / 2219" and pill.isVisible()
    window.thumbnail_manager.progress.emit(2219, 2219)
    assert not pill.isVisible()
    assert pill.property("tedTheme")


def test_picker_refreshes_catalogue_without_rebuilding_on_edits(modern_objects, monkeypatch):
    window = modern_objects
    picker = placement_picker(window)
    old = {c.value.name for c in picker.choice.choice_items()}
    provider = window.template_provider
    choices = provider.choices()
    from tededit.templates import TemplateChoice
    monkeypatch.setattr(provider, "choices", lambda: [*choices, TemplateChoice("ARRIVED", "xml")])
    window.controllers.objects.types_changed.emit()
    assert {c.value.name for c in picker.choice.choice_items()} == old | {"ARRIVED"}
    calls = []
    replace = picker.choice.replace_choices
    monkeypatch.setattr(picker.choice, "replace_choices", lambda *args: (calls.append(True), replace(*args)))
    window.controllers.objects.select([11])
    window.controllers.objects.set_field("health", 10)
    assert not calls


def test_progress_pill_catches_running_manager_on_mount(modern_objects, app):
    window = modern_objects
    assert switch(window, app, "legacy")[0]
    window.thumbnail_manager.progress.emit(5, 100)
    assert switch(window, app, "modern")[0]
    assert window.shell.thumbnail_pill.text() == "Thumbnails 5 / 100"
    assert window.shell.thumbnail_pill.isVisible()


def test_tool_details_add_list_cannot_be_corrupted_by_typing(modern_objects):
    from PySide6.QtWidgets import QLabel, QLineEdit
    window = modern_objects
    controller = window.controllers.objects
    choice = controller.provider.choices()[0]
    controller.set("placement_type", choice)
    assert controller.begin_place((200., 200., 0.), line=False)
    assert controller.end_place()
    widget = window.shell.right_panel.controls["objects.add_list"]
    assert isinstance(widget, QLabel) and not widget.findChildren(QLineEdit)
    assert choice.name in widget.text()
    QTest.keyClicks(widget, "broken")
    assert controller.get("add_list") == (choice,)
    assert controller.begin_place((240., 200., 0.), line=False)
    assert controller.end_place()
    assert controller.get("add_list") == (choice,)
    assert window.document.history.labels == ("Place object", "Place object")


@pytest.mark.parametrize("key,value", [
    ("add_list", "bad"), ("add_list", ["bad"]), ("add_list", ("bad",)),
    ("add_list", None), ("placement_type", "bad"), ("placement_type", ()),
])
@pytest.mark.parametrize("force", [False, True])
def test_objects_reject_wrong_choice_types(modern_objects, key, value, force):
    window = modern_objects
    controller = window.controllers.objects
    before = controller.get(key)
    assert controller.set(key, value, force=force) is False
    assert controller.get(key) == before
    assert "template choice" in window.statusBar().currentMessage()


@pytest.mark.parametrize("operation", ["rebuild", "reindex"])
def test_picker_reloads_same_digest_publication(modern_objects, tmp_path, operation):
    from test_thumbnail_identity import Install
    from test_thumbnail_worker import wait_until
    from tededit.templates import TemplateChoice
    window = modern_objects
    manager = window.thumbnail_manager
    install = Install(tmp_path / "game")
    controller = window.controllers.objects
    controller.set("placement_type", TemplateChoice("A", "xml"))
    picker = placement_picker(window)
    manager.start(*install.sources(), [("A", "land")])
    wait_until(lambda: manager.path("A", "land") is not None)
    path, key = manager.path("A", "land"), picker.icon.pixmap().cacheKey()
    if operation == "rebuild":
        manager.rebuild()
        assert picker.icon.pixmap().isNull()
    else:
        manager.reindex(*install.sources())
        assert picker.icon.pixmap().isNull()
    wait_until(lambda: manager._done == manager._total and manager.path("A", "land") is not None)
    assert manager.path("A", "land") == path
    assert not picker.icon.pixmap().isNull() and picker.icon.pixmap().cacheKey() != key


def test_picker_clears_icon_after_failed_rebuild(modern_objects, tmp_path, monkeypatch):
    from test_thumbnail_identity import Install
    from test_thumbnail_worker import wait_until
    from tededit.templates import TemplateChoice
    window = modern_objects
    manager = window.thumbnail_manager
    install = Install(tmp_path / "game")
    window.controllers.objects.set("placement_type", TemplateChoice("A", "xml"))
    picker = placement_picker(window)
    manager.start(*install.sources(), [("A", "land")])
    wait_until(lambda: manager.path("A", "land") is not None)
    assert not picker.icon.pixmap().isNull()
    monkeypatch.setenv("TEDEDIT_THUMBNAIL_FAULT", "crash:A")
    manager.rebuild()
    assert picker.icon.pixmap().isNull()
    wait_until(lambda: ("A", "land") in manager.cache.failures())
    assert picker.icon.pixmap().isNull()
    picker.refresh()
    assert picker.icon.pixmap().isNull()
    monkeypatch.delenv("TEDEDIT_THUMBNAIL_FAULT")
    manager.retry([("A", "land")])
    wait_until(lambda: manager.path("A", "land") is not None)
    assert not picker.icon.pixmap().isNull()


def test_type_picker_follows_game_templates_when_xml_fails(modern_objects, monkeypatch, app):
    from tededit import kernel
    from tededit.templates import TemplateChoice
    from editing_helpers import fx

    window = modern_objects
    provider = window.template_provider
    picker = placement_picker(window)
    module = kernel.import_kernel_module("ted_templates")
    crc = kernel.import_kernel_module("crc").eaw_crc32
    raw = module.normalize_record(fx.modern_object_record(1, crc("GAME_ONLY"), (0, 0, 0), (0, 0, 0)))
    template = module.Template("GAME_ONLY", window.document.kind, raw, False)
    game = {window.document.kind: module.TemplateIndex(module.E2_PROVEN_EDITOR_BUILD, {"GAME_ONLY": template})}
    assert TemplateChoice("GAME_ONLY", "game") not in {c.value for c in picker.choice.choice_items()}
    assert provider.xml is None
    stages = []
    monkeypatch.setattr(window, "_start_task", lambda key, work: stages.append(key))

    window._task_finished(("templates", window._game_generation), game)
    app.processEvents()
    assert stages == [("xml", window._game_generation)]
    window._task_finished(stages[0], RuntimeError("XML stage failed"))
    app.processEvents()

    assert provider.game is game and provider.xml is None
    assert "XML object catalogue unavailable" in window.statusBar().currentMessage()
    assert TemplateChoice("GAME_ONLY", "game") in {c.value for c in picker.choice.choice_items()}


def count_calls(monkeypatch, owner, name, calls):
    """Record (name, args) for each call that goes through owner.name."""
    original = getattr(owner, name)

    def counted(*args, **kwargs):
        calls.append((name, args))
        return original(*args, **kwargs)
    monkeypatch.setattr(owner, name, counted)


def chrome_calls(window, monkeypatch):
    shell = window.shell
    panel, browser = shell.right_panel, shell.browser
    calls = []
    count_calls(monkeypatch, browser.model, "replace", calls)
    count_calls(monkeypatch, panel.outliner, "rebuild", calls)
    count_calls(monkeypatch, panel.outliner, "update_object", calls)
    count_calls(monkeypatch, window.session, "history_entries", calls)
    return calls


def test_modern_mount_does_no_rebuild_when_unchanged(modern_objects, app, monkeypatch):
    window = modern_objects
    shell = window.shell
    panel = shell.right_panel
    tabs = (panel.outliner, panel.history)
    for _ in range(2):  # the first showing of each tab builds it
        for tab in tabs:
            panel.tabs.setCurrentWidget(tab)
        app.processEvents()
    calls = chrome_calls(window, monkeypatch)
    for trip in range(10):
        panel.tabs.setCurrentWidget(tabs[trip % 2])
        assert switch(window, app, "legacy")[0]
        assert switch(window, app, "modern")[0]
        app.processEvents()
        assert window.shell is shell
    assert calls == []

    # An edit made in Legacy reaches each shown tab once, on the next mount.
    panel.tabs.setCurrentWidget(panel.history)
    assert switch(window, app, "legacy")[0]
    window.controllers.objects.select([11])
    assert window.controllers.objects.set_field("health", 10)
    assert calls == []
    assert switch(window, app, "modern")[0]
    app.processEvents()
    assert [name for name, _ in calls] == ["history_entries"]
    assert panel.history.entries.item(0).text() == "Current · Edit Initial Health"
    calls.clear()
    panel.tabs.setCurrentWidget(panel.outliner)  # shown, it catches up with that edit
    assert calls == [("update_object", (11,))]
    calls.clear()
    assert switch(window, app, "legacy")[0]
    window.controllers.objects.move_object(11, 140, 140)
    assert calls == []
    assert switch(window, app, "modern")[0]
    app.processEvents()
    assert calls == [("update_object", (11,))]
    assert panel.outliner.rows[11].text() == "PROP_A · 11"
    assert "X 140.00, Y 140.00" in panel.outliner.rows[11].toolTip()


def test_open_map_refreshes_chrome_once(modern_objects, app, monkeypatch, tmp_path):
    from test_ui_session import run_until
    window = modern_objects
    panel, browser = window.shell.right_panel, window.shell.browser
    panel.tabs.setCurrentWidget(panel.outliner)
    browser.set_collapsed(False)
    app.processEvents()
    (tmp_path / "open.ted").write_bytes(object_map(count=20).original_bytes)
    calls = chrome_calls(window, monkeypatch)
    assert window.open_map(tmp_path / "open.ted")
    run_until(app, lambda: not window._tasks, timeout=5000)
    app.processEvents()
    names = [name for name, _ in calls]
    assert names.count("replace") == 1 and names.count("rebuild") == 1
    assert set(panel.outliner.rows) == {o.objectid for o in window.document.objects}
    assert browser.model.cards and all(c.kind in (window.document.kind, "texture", "decal", "track_texture") for c in browser.model.cards)


def test_hover_readout_follows_type_name_changes(modern_objects, app):
    window = modern_objects
    c = window.controllers.objects
    obj = window.session.map_document.objects[0]
    c.set_hovered(obj.objectid)
    app.processEvents()
    before = window.shell.status.segment("hover")
    assert before and before == c.hover_text(obj.objectid)
    window.set_type_names({obj.type_crc: "RENAMED_TYPE"})
    app.processEvents()
    after = c.hover_text(obj.objectid)
    assert "RENAMED_TYPE" in after
    assert window.shell.status.segment("hover") == after
    assert after in window.object_status.text()


def test_select_leads_with_selection_and_reveals_arrange(
    modern_objects: MainWindow, app: QApplication,
) -> None:
    panel: RightPanel = modern_objects.shell.right_panel
    panel.focus_details("objects")
    count: QLabel = panel.findChild(QLabel, "objectsSelectionSummary")
    assert count is not None and "select" in count.text().lower()
    for command_id in ("objects.duplicate", "objects.delete"):
        button: QPushButton = panel.findChild(QPushButton, command_id)
        assert button.isVisible() and not button.isEnabled() and button.statusTip()

    modern_objects.controllers.objects.select(SELECTION_IDS)
    app.processEvents()
    assert count.text() == f"{len(SELECTION_IDS)} objects selected"
    controls: dict[str, QWidget] = panel.controls
    assert controls["objects.select_shape"].isVisible()
    assert not controls["objects.grid_columns"].isVisible()
    arrange: QPushButton = panel.findChild(QPushButton, "objectsArrangeDisclosure")
    QTest.mouseClick(arrange, Qt.MouseButton.LeftButton)
    for name, shown, hidden in (("Grid", "grid_columns", "circle_radius"),
                                ("Circle", "circle_radius", "grid_columns")):
        choice: QWidget = panel.findChild(QWidget, f"objectsArrange{name}")
        assert choice is not None and choice.isVisible()
        QTest.mouseClick(choice, Qt.MouseButton.LeftButton)
        assert controls[f"objects.{shown}"].isVisible()
        assert not controls[f"objects.{hidden}"].isVisible()
        assert panel.findChild(QPushButton, f"objects.arrange_{name.lower()}").isVisible()
    assert not panel.findChild(QPushButton, "objects.arrange_grid").isVisible()


def test_spline_preview_actions_above_fold(modern_objects: MainWindow, app: QApplication) -> None:
    window: MainWindow = modern_objects
    objects: ObjectsController = window.controllers.objects
    panel: RightPanel = window.shell.right_panel
    window.resize(*DETAILS_WINDOW_SIZE_PX)
    splitter: QSplitter = window.view_host.frame.panel_splitter
    splitter.setSizes([splitter.width() - DEFAULT_DETAILS_WIDTH_PX, DEFAULT_DETAILS_WIDTH_PX])
    assert objects.set("placement_type", objects.provider.choices()[0])
    assert objects.set("mode", "Spline")
    assert objects.set("spline_interval", SPLINE_INTERVAL_WORLD)
    panel.focus_details("objects")
    summary: QLabel = panel.findChild(QLabel, "objectsSplineSummary")
    assert summary is not None and "click" in summary.text().lower()
    for point in SPLINE_POINTS_WORLD:
        assert objects.spline_add_point(*point)
    app.processEvents()
    assert panel.width() == DEFAULT_DETAILS_WIDTH_PX
    assert panel.scroll.verticalScrollBar().value() == 0
    place: QPushButton = panel.findChild(QPushButton, "objects.spline_apply")
    cancel: QPushButton = panel.findChild(QPushButton, "objects.spline_cancel")
    viewport: QWidget = panel.scroll.viewport()
    for widget in (panel.controls["objects.spline_interval"], summary, place, cancel):
        assert widget.isVisible()
        assert viewport.rect().contains(QRect(widget.mapTo(viewport, QPoint()), widget.size()))
    assert place.mapTo(viewport, QPoint()).y() == cancel.mapTo(viewport, QPoint()).y()
    preview_count: int = len(objects.spline.overlay().ghosts)
    assert preview_count > 0 and f"{preview_count} objects" in summary.text()
    assert f"{SPLINE_INTERVAL_WORLD:.1f} units" in summary.text()
    assert not window.shell.status.segment("spline")
    panel.tabs.setCurrentWidget(panel.selection)
    assert f"{preview_count} objects" in window.shell.status.segment("spline")
    panel.focus_details("objects")
    before: int = len(window.document.objects)
    QTest.mouseClick(place, Qt.MouseButton.LeftButton)
    assert len(window.document.objects) == before + preview_count
    edit: QPushButton = panel.findChild(QPushButton, "objects.spline_edit")
    detach: QPushButton = panel.findChild(QPushButton, "objects.spline_detach")
    assert edit.isVisible() and detach.isVisible()
    QTest.mouseClick(edit, Qt.MouseButton.LeftButton)
    assert objects.spline.pending() and not edit.isVisible()
    QTest.mouseClick(cancel, Qt.MouseButton.LeftButton)
    assert len(window.document.objects) == before + preview_count
    assert window.document.undo() and len(window.document.objects) == before
    for point in SPLINE_POINTS_WORLD:
        assert objects.spline_add_point(*point)
    QTest.mouseClick(cancel, Qt.MouseButton.LeftButton)
    assert not objects.spline.pending() and len(window.document.objects) == before


def test_scatter_shape_switch_preserves_values(modern_objects: MainWindow, app: QApplication) -> None:
    window: MainWindow = modern_objects
    objects: ObjectsController = window.controllers.objects
    panel: RightPanel = window.shell.right_panel
    assert objects.set("mode", "Scatter")
    assert objects.set("scatter_radius", BRUSH_RADIUS_WORLD)
    panel.focus_details("objects")
    controls: dict[str, QWidget] = panel.controls
    assert controls["objects.scatter_radius"].isVisible()
    assert controls["objects.scatter_rate"].isVisible()
    assert not controls["objects.scatter_spacing"].isVisible()
    hint: QLabel = panel.findChild(QLabel, "objectsScatterHint")
    for shape, field, instruction in (("Ring", "scatter_ring_outer_radius", "centre"),
                                      ("Polygon", "", "corners"),
                                      ("Rectangle", "scatter_rectangle_width", "drag")):
        assert objects.set("scatter_shape", shape)
        app.processEvents()
        assert hint is not None and instruction in hint.text().lower()
        assert not controls["objects.scatter_radius"].isVisible()
        if field:
            widget: QWidget = controls[f"objects.{field}"]
            assert widget.isVisible() and not widget.isEnabled() and widget.statusTip()
    assert objects.set("scatter_shape", "Brush")
    assert controls["objects.scatter_radius"].binding_value() == BRUSH_RADIUS_WORLD
    assert "objects.scatter_depth" not in controls or not controls["objects.scatter_depth"].isVisible()
    window.show_document(object_map("space"))
    assert objects.set("mode", "Scatter")
    assert objects.set("scatter_fill", "Density")
    panel.focus_details("objects", "objects.scatter_depth")
    assert controls["objects.scatter_depth"].isVisible()
    assert not controls["objects.scatter_z_min"].isEnabled() and controls["objects.scatter_z_min"].statusTip()


def test_reveal_expands_advanced_and_focuses_field(modern_objects: MainWindow, app: QApplication) -> None:
    window: MainWindow = modern_objects
    panel: RightPanel = window.shell.right_panel
    objects: ObjectsController = window.controllers.objects
    seed_key: str = "objects.spline_seed"
    seed: QWidget = panel.controls[seed_key]
    bindings: tuple[QWidget, ...] = tuple(window.shell.binder.widgets[seed_key])
    for mode in ("Spline", "Scatter", "Select", "Spline"):
        objects.set("mode", mode)
    assert not seed.isVisible()
    panel.pin(True)
    panel.focus_details("objects", seed_key)
    app.processEvents()
    assert not panel.pinned and seed.isVisible()
    assert seed.hasFocus() or seed.isAncestorOf(app.focusWidget())
    assert tuple(window.shell.binder.widgets[seed_key]) == bindings

    assert objects.set("mode", "Select")
    assert window.open_palette()
    palette: CommandPalette = window.command_palette
    palette.query.setText("Spline seed")
    QTest.keyClick(palette.query, Qt.Key.Key_Return)
    app.processEvents()
    assert objects.get("mode") == "Spline" and seed.isVisible()
    assert seed.isAncestorOf(app.focusWidget())

    assert objects.set("mode", "Select")
    objects.select(SELECTION_IDS)
    panel.pin(True)
    assert window.open_palette()
    history: tuple[str, ...] = window.document.history.labels
    palette.query.setText("Arrange on grid")
    QTest.keyClick(palette.query, Qt.Key.Key_Return)
    app.processEvents()
    columns: QWidget = panel.controls["objects.grid_columns"]
    assert not panel.pinned and columns.isVisible()
    assert columns.hasFocus() or columns.isAncestorOf(app.focusWidget())
    assert window.document.history.labels == history


def start_spline(window: MainWindow) -> ObjectsController:
    objects: ObjectsController = window.controllers.objects
    assert objects.set("placement_type", objects.provider.choices()[0])
    assert objects.set("mode", "Spline")
    assert objects.set("spline_interval", SPLINE_INTERVAL_WORLD)
    for point in SPLINE_POINTS_WORLD[:2]:
        assert objects.spline_add_point(*point)
    return objects


def search_palette(window: MainWindow, query: str, key: str) -> tuple[CommandPalette, SearchEntry]:
    assert window.open_palette()
    palette: CommandPalette = window.command_palette
    palette.query.setText(query)
    for index in range(palette.results.count()):
        entry: SearchEntry = palette.results.item(index).data(Qt.ItemDataRole.UserRole)
        if entry.id == key:
            palette.results.setCurrentRow(index)
            return palette, entry
    pytest.fail(f"No result for {key!r} when searching {query!r}")


@pytest.mark.parametrize("route", ("overflow", "palette"))
def test_revealing_spacing_keeps_spline_draft(
    modern_objects: MainWindow, app: QApplication, route: str,
) -> None:
    objects: ObjectsController = start_spline(modern_objects)
    assert objects.set("spline_interval", 0.0)
    points = tuple(objects.spline.points)
    key: str = "objects.spacing"
    if route == "overflow":
        bar = modern_objects.shell.context_bar
        bar.resize(DEFAULT_DETAILS_WIDTH_PX, bar.height())
        bar._fit_to_width()
        spacing_action = next(action for action in bar.more_menu.actions() if action.objectName() == key)
        spacing_action.trigger()
    else:
        palette, entry = search_palette(modern_objects, "Spacing", key)
        assert palette.run_entry(entry)
    app.processEvents()
    assert objects.get("mode") == "Spline" and tuple(objects.spline.points) == points
    spacing: QWidget = modern_objects.shell.right_panel.controls[key]
    assert spacing.isVisible() and spacing.isAncestorOf(app.focusWidget())
    previous_step: float = objects.spline.plan().step
    assert objects.set("spacing", SPLINE_INTERVAL_WORLD)
    assert objects.spline.plan().step == previous_step + SPLINE_INTERVAL_WORLD


def test_palette_refuses_land_depth_without_cancelling_spline(
    modern_objects: MainWindow, app: QApplication,
) -> None:
    objects: ObjectsController = start_spline(modern_objects)
    panel: RightPanel = modern_objects.shell.right_panel
    panel.pin(True)
    before = (objects.hub.tool(), objects.get("scatter_fill"), tuple(objects.spline.points))
    palette, entry = search_palette(modern_objects, "Scatter Depth", "objects.scatter_depth")
    assert not palette.run_entry(entry)
    app.processEvents()
    assert palette.isVisible() and palette.reason_text() == "Space maps only"
    assert panel.pinned and objects.get("mode") == "Spline"
    assert (objects.hub.tool(), objects.get("scatter_fill"), tuple(objects.spline.points)) == before


def test_palette_refuses_disabled_arrangement_from_height(
    modern_objects: MainWindow, app: QApplication,
) -> None:
    objects: ObjectsController = modern_objects.controllers.objects
    objects.select(SELECTION_IDS)
    modern_objects.shell.activate_entry("Height")
    panel: RightPanel = modern_objects.shell.right_panel
    panel.pin(True)
    assert objects.hub.tool() == "Raise"
    palette, entry = search_palette(modern_objects, "Arrange on grid", "objects.arrange_grid")
    assert not palette.run_entry(entry)
    app.processEvents()
    assert palette.isVisible() and "Select" in palette.reason_text()
    assert panel.pinned and panel.controller_id == "height"
    assert objects.hub.tool() == "Raise" and objects.get("mode") == "Select"
    assert tuple(objects.selected_ids()) == SELECTION_IDS


def test_palette_refuses_editor_without_a_focus_target(
    modern_objects: MainWindow, app: QApplication,
) -> None:
    objects: ObjectsController = start_spline(modern_objects)
    key: str = "objects.type_search"
    panel: RightPanel = modern_objects.shell.right_panel
    editor: QWidget = panel.controls[key]
    editor.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    points = tuple(objects.spline.points)
    palette, entry = search_palette(modern_objects, "Search types", key)
    assert not palette.run_entry(entry)
    app.processEvents()
    assert palette.isVisible() and palette.reason_text() == "This setting has no focusable editor"
    assert objects.get("mode") == "Spline" and tuple(objects.spline.points) == points


def test_palette_reveals_arrangement_from_another_objects_mode(
    modern_objects: MainWindow, app: QApplication,
) -> None:
    objects: ObjectsController = modern_objects.controllers.objects
    assert objects.set("placement_type", objects.provider.choices()[0])
    assert objects.set("mode", "Spline") and objects.hub.tool() == "Place"
    objects.select(SELECTION_IDS)
    palette, entry = search_palette(modern_objects, "Arrange on grid", "objects.arrange_grid")
    assert palette.run_entry(entry), palette.reason_text()
    app.processEvents()
    columns: QWidget = modern_objects.shell.right_panel.controls["objects.grid_columns"]
    assert objects.get("mode") == "Select" and objects.hub.tool() == "Select"
    assert columns.isVisible() and columns.isAncestorOf(app.focusWidget())


def test_objects_details_can_reveal_session_mirror(modern_objects: MainWindow) -> None:
    panel: RightPanel = modern_objects.shell.right_panel
    panel.pin(True)
    panel.focus_details("objects", "session.mirror")
    assert not panel.pinned
    assert panel.controls["session.mirror"].isVisible()


def test_enabled_spline_group_commands_stay_visible_in_ruler(
    modern_objects: MainWindow, app: QApplication,
) -> None:
    objects: ObjectsController = start_spline(modern_objects)
    assert objects.spline_apply()
    assert objects.spline.selected_group() is not None
    assert objects.set("mode", "Ruler")
    app.processEvents()
    panel: RightPanel = modern_objects.shell.right_panel
    panel.focus_details("objects")
    for command_id in ("objects.spline_edit", "objects.spline_detach", "objects.spline_reroll"):
        assert objects.hub.registry.state(command_id).enabled
        button: QPushButton = panel.findChild(QPushButton, command_id)
        assert button.isVisible() and button.isEnabled()


@pytest.mark.parametrize("session_name", ["Second", "First"])
def test_reopened_spline_names_retained_palette(
    modern_objects: MainWindow, app: QApplication, session_name: str,
) -> None:
    objects: ObjectsController = start_spline(modern_objects)
    first: Palette = Palette((("PROP_A", 100),))
    second: Palette = Palette((("PROP_B", 100),))
    assert objects.set("palette_name", "First") and objects.set("palette", first)
    assert objects.set("spline_types", "Palette") and objects.spline_apply()
    document = modern_objects.document
    group, = spline_groups.read_groups(document.sidecar)
    assert objects.set("palette_name", session_name) and objects.set("palette", second)
    assert objects.spline_edit()
    app.processEvents()
    assert objects.get("palette") == first
    assert {choice.name for choice in objects.spline.plan().choices} == {"PROP_A"}
    summary: QLabel = modern_objects.shell.right_panel.findChild(QLabel, "objectsSourceSummary")
    assert summary.text() == f"Weighted palette · Spline group {group.group_id} contents"
    assert objects.spline_cancel()
    assert objects.get("palette") == second and summary.text() == f"Weighted palette · {session_name}"


def test_refused_spline_summary_includes_count_and_interval(
    modern_objects: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = modern_objects.document
    monkeypatch.setattr(document, "footprint_state", lambda _crc: Unresolved("PROP_A", "missing model"))
    objects: ObjectsController = start_spline(modern_objects)
    modern_objects.shell.right_panel.focus_details("objects")
    app.processEvents()
    plan = objects.spline.plan()
    assert plan.refusal and plan.step == SPLINE_INTERVAL_WORLD
    summary: str = modern_objects.shell.right_panel.visible_spline_summary()
    assert plan.refusal in summary
    assert f"{len(plan.positions)} objects every {plan.step:.1f} units" in summary


def test_palette_search_finds_visible_grid_columns_caption(
    modern_objects: MainWindow, app: QApplication,
) -> None:
    objects: ObjectsController = modern_objects.controllers.objects
    objects.select(SELECTION_IDS)
    palette, entry = search_palette(modern_objects, "Grid columns", "objects.grid_columns")
    assert palette.run_entry(entry)
    app.processEvents()
    columns: QWidget = modern_objects.shell.right_panel.controls["objects.grid_columns"]
    assert columns.isVisible() and columns.isAncestorOf(app.focusWidget())


def test_spline_drag_release_notifies_once_without_repicking(
    modern_objects: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    objects: ObjectsController = start_spline(modern_objects)
    spline = objects.spline
    modern_objects.shell.right_panel.focus_details("objects")
    app.processEvents()
    router = modern_objects.view.object_input
    router._pointer = QPointF()
    calls: list[tuple[str, tuple[object, ...]]] = []
    count_calls(monkeypatch, router.surface, "pick_object_at", calls)
    count_calls(monkeypatch, router, "_object_ground", calls)
    assert spline.begin_drag(len(spline.points) - 1)
    # A real map edit changes the occupied cells, so the held preview is stale on release.
    position: tuple[float, float] = spline.plan().positions[0]
    document = modern_objects.document
    monkeypatch.setattr(document, "footprint_state", lambda _crc: (18.0, 18.0, 0.0, 0.0))
    objects.footprints_changed()
    assert document.move_objects({11: position})
    app.processEvents()
    old_plan = spline.plan()
    changes: QSignalSpy = QSignalSpy(objects.spline_changed)
    calls.clear()
    assert spline.end_drag()
    assert spline.plan().positions != old_plan.positions
    assert changes.count() == 1
    assert calls == []
    summary: str = modern_objects.shell.right_panel.visible_spline_summary()
    assert f"{len(spline.plan().positions)} objects" in summary

    assert spline.begin_drag(len(spline.points) - 1) and spline.end_drag()
    assert changes.count() == 1
    assert calls == []


def test_viewport_spline_release_coalesces_final_pointer_position(
    modern_objects: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    objects: ObjectsController = start_spline(modern_objects)
    modern_objects.shell.right_panel.focus_details("objects")
    view = modern_objects.view
    router: ViewportInput = view.object_input
    app.processEvents()
    end_x, end_y = SPLINE_POINTS_WORLD[1]
    [[press_x, press_y], [release_x, release_y]] = view.project(
        ((end_x, end_y, 0.0), (*SPLINE_POINTS_WORLD[-1], 0.0))
    )
    monkeypatch.setattr(router, "_focused", lambda: True)
    router.press(mouse(Qt.LeftButton, x=press_x, y=press_y))
    assert objects.spline.dragging == 1
    calls: list[tuple[str, tuple[object, ...]]] = []
    count_calls(monkeypatch, router.surface, "pick_object_at", calls)
    count_calls(monkeypatch, router, "_object_ground", calls)
    count_calls(monkeypatch, router, "_gesture_xy", calls)
    changes: QSignalSpy = QSignalSpy(objects.spline_changed)
    router.release(mouse(Qt.LeftButton, x=release_x, y=release_y, kind=QEvent.Type.MouseButtonRelease))
    assert objects.spline.dragging is None
    assert objects.spline.points[-1] == pytest.approx(SPLINE_POINTS_WORLD[-1], abs=3.0)
    assert changes.count() == 1
    assert [name for name, _args in calls] == ["_gesture_xy"]



@pytest.mark.parametrize("draft", ["9999", "43.5"])
def test_resize_keeps_spline_interval_draft(layout_font, modern_objects, app, draft):
    window = modern_objects
    shell = window.shell
    bar = shell.context_bar
    objects = window.controllers.objects
    assert objects.set("mode", "Spline")
    assert objects.spline_add_point(*SPLINE_POINTS_WORLD[0])
    shell.hint.close_hint()
    window.resize(*WIDE_CONTEXT_WINDOW_SIZE_PX)
    app.processEvents()
    interval = bar.controls["objects.spline_interval"]
    field = interval.draft_focus_widget()
    window.activateWindow()
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, draft)
    assert field.text() == draft and app.focusWidget() is field

    window.resize(*DETAILS_WINDOW_SIZE_PX)
    app.processEvents()
    assert objects.get("spline_interval") == 0.0
    assert field.text() == draft and app.focusWidget() is field

    minimum, maximum = bar.minimumWidth(), bar.maximumWidth()
    bar.setFixedWidth(FIXED_ACTIONS_ONLY_BAR_WIDTH_PX)
    app.processEvents()
    assert not interval.isVisible() and field.text() == draft
    assert objects.get("spline_interval") == 0.0
    bar.setMinimumWidth(minimum)
    bar.setMaximumWidth(maximum)
    window.resize(*WIDE_CONTEXT_WINDOW_SIZE_PX)
    app.processEvents()
    assert interval.isVisible() and field.text() == draft
    assert bar.controls["objects.spline_interval"] is interval
    assert objects.get("spline_interval") == 0.0
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, "43.5")
    QTest.keyClick(field, Qt.Key.Key_Return)
    assert objects.get("spline_interval") == 43.5


def test_pending_scatter_ring_lists_both_radius_editors(modern_objects, app):
    window = modern_objects
    bar, panel = window.shell.context_bar, window.shell.right_panel
    objects = window.controllers.objects
    assert objects.set("mode", "Scatter")
    assert objects.set("scatter_shape", "Ring")
    for point in SPLINE_POINTS_WORLD[:2]:
        assert objects.density.field_add_point(*point)
    app.processEvents()

    actions = {action.objectName(): action for action in bar.more_menu.actions()}
    for key in ("objects.scatter_ring_outer_radius", "objects.scatter_ring_inner_radius"):
        assert actions[key].isEnabled()
        actions[key].trigger()
        app.processEvents()
        assert app.focusWidget() is panel.controls[key].draft_focus_widget()
        assert objects.get("mode") == "Scatter" and objects.get("scatter_shape") == "Ring"
        assert objects.density.field_pending()


def test_select_lists_and_reveals_cell_snap_without_leaving_select(modern_objects, app):
    window = modern_objects
    bar, panel = window.shell.context_bar, window.shell.right_panel
    objects = window.controllers.objects
    assert objects.get("mode") == "Select"
    app.processEvents()
    actions = {action.objectName(): action for action in bar.more_menu.actions()}
    key = "objects.cell_snap"
    assert actions[key].isEnabled()
    actions[key].trigger()
    app.processEvents()
    control = panel.controls[key]
    assert control.isVisible() and app.focusWidget() is control.draft_focus_widget()
    assert objects.get("mode") == "Select"

    objects.select([window.document.objects[0].objectid])
    app.processEvents()
    relative = next(action for action in bar.more_menu.actions() if action.objectName() == "objects.relative_edit")
    assert relative.isEnabled()
    relative.trigger()
    assert app.focusWidget() is panel.controls["objects.properties"].relative
    assert objects.get("mode") == "Select"


@pytest.mark.parametrize("key", ["objects.cell_snap", "objects.random_angle"])
def test_scatter_rate_overflow_never_navigates_to_place(modern_objects, app, key):
    window = modern_objects
    objects = window.controllers.objects
    assert objects.set("mode", "Scatter")
    assert objects.get("scatter_fill") == "Rate"
    app.processEvents()
    action = next(action for action in window.shell.context_bar.more_menu.actions() if action.objectName() == key)
    assert action.isEnabled()
    action.trigger()
    control = window.shell.right_panel.controls[key]
    assert control.isVisible() and app.focusWidget() is control.draft_focus_widget()
    assert objects.get("mode") == "Scatter"
    assert objects.get("scatter_fill") == "Rate"


def test_revealed_density_leaves_bar_when_rate_becomes_active(modern_objects, app):
    window = modern_objects
    bar = window.shell.context_bar
    objects = window.controllers.objects
    assert objects.set("mode", "Scatter")
    assert objects.set("scatter_fill", "Density")
    density = bar.controls["objects.scatter_density"]
    assert bar.reveal_editor(density)
    assert density.isVisible()

    assert objects.set("scatter_fill", "Rate")
    app.processEvents()
    assert not density.isVisible()
    assert "objects.scatter_density" not in {action.objectName() for action in bar.more_menu.actions()}
    assert bar.controls["objects.scatter_rate"].isVisible()
