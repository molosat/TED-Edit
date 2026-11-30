"""Modern object chrome acceptance; real controllers and substitute viewport."""
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QGroupBox, QScrollArea, QWidget

from editing_helpers import app, fake_3d, make_window, object_map, fake_provider
from test_ui_interface_switch import switch
from tededit.ui.controls import build_control
from tededit.ui.theme import unthemed_widgets


@pytest.fixture
def modern_objects(make_window, app):
    window = make_window()
    document = object_map()
    window.show_document(document)
    window.template_provider = fake_provider(document)
    window.type_names = window.template_provider.names
    window.controllers.objects.provider = window.template_provider
    assert switch(window, app, "modern")[0]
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
    bar._overflow()
    assert not bar.findChildren(QScrollArea)
    assert {"objects.scatter_rate", "objects.scatter_radius"} <= set(bar.controls)
    assert bar.more_menu.actions()
    assert all(bar.rect().contains(holder.geometry().translated(holder.parentWidget().pos()))
               for _, holder in bar.pages["objects"][2] if holder.isVisible())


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
    assert panel.outliner.rows[11].text().startswith("11 · 140.00, 140.00")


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

