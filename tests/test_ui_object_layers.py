"""User and automatic layers with hide and lock in both shells (X5, G37)."""

from dataclasses import replace
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QPoint, QRectF, Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog, QMenu, QMessageBox, QStyle, QStyleOptionViewItem

from tededit import kernel, object_layers, profiles, sidecar as sidecars
from tededit.document import MapDocument
from tededit.object_layers import CATEGORY_COLOURS, AutoLayer, Group, UserLayer
from tededit.overlay_style import UNFOCUSED_MARKER_OPACITY_RATIO
from tededit.templates import TemplateChoice, XmlCatalogue
from tededit.ui.main_window import MainWindow
from editing_helpers import app, auto_map, fake_3d, fake_provider, layered, make_window, object_map  # noqa: F401
from test_mirror_strokes import hub_for
from test_ui_shaping import shell  # noqa: F401

crc = kernel.import_kernel_module("crc").eaw_crc32
UNREADABLE = "This map's layers were written by a newer TED-Edit"
NO_XML = "Automatic layers need the game XML"


def category_catalogue(**tags: str) -> XmlCatalogue:
    definitions = {name: SimpleNamespace(tag=tag) for name, tag in tags.items()}
    return XmlCatalogue(definitions, [], tuple(tags), {"land": (), "space": ()})

def statuses(hub):
    entries = []
    hub.object_layers.status.connect(lambda level, text: entries.append((level, text)))
    return entries


def rows(hub):
    return hub.object_layers.record_value("rows")


def row(hub, name):
    return next(r for r in rows(hub) if r.name == name)


def choose(hub, name):
    hub.object_layers.select([r.name for r in rows(hub)].index(name))


def test_new_rename_delete_assign_one_entry_each(app):
    doc = object_map()
    hub = hub_for(doc)
    hub.prompts.answers = ["Walls"]
    assert hub.registry.run("object_layers.new")
    assert doc.history.labels == ("New layer",) and rows(hub)[0].name == "Walls"
    choose(hub, "Walls")
    hub.objects.select((11, 12))
    assert hub.registry.run("object_layers.assign")
    assert doc.history.labels[-1] == "Assign to layer" and row(hub, "Walls").count == 2
    hub.prompts.answers = ["Towers"]
    assert hub.registry.run("object_layers.rename")
    assert doc.history.labels[-1] == "Rename layer" and rows(hub)[0].name == "Towers"
    hub.objects.select((12,))
    assert hub.registry.run("object_layers.unassign")
    assert doc.history.labels[-1] == "Remove from layer" and row(hub, "Towers").count == 1
    assert hub.registry.run("object_layers.delete")
    assert doc.history.labels[-1] == "Delete layer" and object_layers.layer_of(doc.sidecar, 11) is None
    assert rows(hub)[0].automatic
    expected = [("Towers", 1), ("Towers", 2), ("Walls", 2), ("Walls", 0)]
    for name, count in expected:
        doc.undo()
        assert (rows(hub)[0].name, rows(hub)[0].count) == (name, count)
    doc.undo()
    assert doc.sidecar.layers == () and not doc.dirty


def test_assign_moves_members_from_another_layer(app):
    doc = object_map()
    hub = hub_for(doc)
    layered(doc, layers=(UserLayer("A", (11, 12)), UserLayer("B")))
    choose(hub, "B")
    hub.objects.select((12,))
    hub.registry.run("object_layers.assign")
    assert doc.sidecar.layers == (UserLayer("A", (11,)), UserLayer("B", (12,)))


def test_open_reports_split_group_once_and_assignment_reunites_it(
    make_window: Callable[[], MainWindow], tmp_path: Path,
) -> None:
    path: Path = tmp_path / "split.ted"
    path.write_bytes(object_map().original_bytes)
    source: MapDocument = MapDocument.open(path)
    group = Group("Bridge", (11, 12, 13))
    layers: tuple[UserLayer, ...] = (UserLayer("A", (11, 14)), UserLayer("B", (12,)))
    layered(source, groups=(group,), layers=layers)
    source.save()

    window: MainWindow = make_window()
    messages: list[str] = []
    window.statusBar().messageChanged.connect(messages.append)
    opened: MapDocument = MapDocument.open(path)
    window.show_document(opened)
    assert opened.sidecar.groups == (group,) and opened.sidecar.layers == layers
    assert not opened.dirty

    hub = window.controllers
    choose(hub, "B")
    hub.objects.select((12,))
    assert hub.registry.run("object_layers.assign")
    assert object_layers.group_layer(opened.sidecar, group) is opened.sidecar.layers[1]
    assert set(opened.sidecar.layers[1].members) == set(group.members)
    assert hub.registry.run("object_layers.unassign")
    assert opened.sidecar.layers == (UserLayer("A", (14,)), UserLayer("B"))
    assert [message for message in messages if "Groups split across layers" in message] == [
        "Sidecar: Groups split across layers: Bridge. Assign a member to reunite its group."]


def test_duplicate_and_empty_names_refused(app):
    doc = object_map()
    hub = hub_for(doc)
    messages = statuses(hub)
    hub.prompts.answers = ["Walls"]
    hub.registry.run("object_layers.new")
    labels = doc.history.labels
    hub.prompts.answers = ["walls"]
    hub.registry.run("object_layers.new")
    assert doc.history.labels == labels and messages[-1][1] == "A layer named walls exists"
    for answer in ("", "   ", None):
        hub.prompts.answers = [answer]
        hub.registry.run("object_layers.new")
        assert doc.history.labels == labels


def test_hide_and_lock_toggle_entries(app):
    doc = object_map()
    hub = hub_for(doc)
    messages = statuses(hub)
    layered(doc, layers=(UserLayer("Walls", (11, 12)),))
    choose(hub, "Walls")
    hub.objects.select((11, 12, 13))
    hub.registry.run("object_layers.toggle_hidden")
    assert doc.history.labels[-1] == "Hide layer" and row(hub, "Walls").hidden
    assert hub.session.selection == (13,)
    assert "(the selection keeps only visible, unlocked objects)" in messages[-1][1]
    assert messages[-1][1].startswith("Layer Walls: 2 objects hidden")
    hub.registry.run("object_layers.toggle_hidden")
    assert doc.history.labels[-1] == "Show layer" and not row(hub, "Walls").hidden
    hub.registry.run("object_layers.toggle_locked")
    assert doc.history.labels[-1] == "Lock layer" and row(hub, "Walls").locked
    hub.registry.run("object_layers.toggle_locked")
    assert doc.history.labels[-1] == "Unlock layer"
    assert doc.dirty and not doc.map_dirty


def test_automatic_layers_need_the_xml(app):
    doc = object_map()
    hub = hub_for(doc)
    layered(doc, auto_layers=(AutoLayer("Other props", hidden=True),))
    automatic = [r for r in rows(hub) if r.automatic]
    assert [r.name for r in automatic] == list(object_layers.AUTOMATIC)
    assert all(not r.enabled and r.reason == NO_XML for r in automatic if r.name != "Uncategorised")
    assert row(hub, "Uncategorised").count == 6
    assert hub.objects.hidden_ids() == frozenset()
    choose(hub, "Other props")
    assert hub.registry.state("object_layers.toggle_hidden").reason == NO_XML
    auto_map(doc)
    hub.objects.layers_resolved(); hub.object_layers.layers_resolved()
    assert row(hub, "Other props").count == 3 and row(hub, "Other props").enabled
    assert hub.objects.hidden_ids() == {11, 12, 13}


def test_type_placed_later_is_unknown_until_resolved(app):
    doc = auto_map(object_map())
    hub = hub_for(doc)
    hub.objects.provider = fake_provider(doc)
    layered(doc, auto_layers=(AutoLayer("Units", locked=True),))
    hub.objects.layers_resolved()
    [new] = doc.place_objects(hub.objects.provider, TemplateChoice("INDEX_ONLY", "index"), [(300.0, 300.0)])
    assert new not in hub.objects.locked_ids()
    doc.automatic_layers = {**doc.automatic_layers, crc("INDEX_ONLY"): "Units"}
    hub.objects.layers_resolved(); hub.object_layers.layers_resolved()
    assert new in hub.objects.locked_ids()


def test_sync_automatic_layers_reuses_the_catalogue(make_window: Callable[[], MainWindow], app: QApplication,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    window.template_provider = provider = fake_provider(doc)
    asked: list[str] = []
    classify = provider.chip

    def record_chip(choice: TemplateChoice) -> str:
        asked.append(choice.name)
        return classify(choice)

    monkeypatch.setattr(provider, "xml", category_catalogue(PROP_A="Prop", PROP_B="Prop", INDEX_ONLY="Unit"))
    monkeypatch.setattr(provider, "chip", record_chip)
    window._sync_automatic_layers()
    assert doc.automatic_layers == {crc("PROP_A"): "Other props", crc("PROP_B"): "Other props"}
    assert sorted(asked) == ["INDEX_ONLY", "PROP_A", "PROP_B"]
    asked.clear()
    doc.place_objects(fake_provider(doc), TemplateChoice("INDEX_ONLY", "index"), [(300.0, 300.0)])
    window._sync_automatic_layers()
    assert not asked and doc.automatic_layers[crc("INDEX_ONLY")] == "Units"
    monkeypatch.setattr(provider, "xml", None)
    window._sync_automatic_layers()
    assert doc.automatic_layers is None


def test_sync_runs_at_idle_after_a_catalogue_change(make_window, app, monkeypatch):
    from tededit.ui.main_window import MainWindow
    window = make_window()
    calls = []
    monkeypatch.setattr(MainWindow, "_sync_automatic_layers", lambda self: calls.append(True))
    window.show_document(object_map())
    assert not calls                    # not inside the open
    app.processEvents()
    assert calls


def test_unreadable_layers_disable_everything(tmp_path, app):
    path = tmp_path / "objects.ted"
    path.write_bytes(object_map().original_bytes)
    raw = {"format": 3, "items": [{"name": "Future", "members": [12]}]}
    sidecars.path_for(path).write_text(
        __import__("json").dumps({"format": 1, "layers": raw}), encoding="utf-8")
    doc = MapDocument.open(path)
    hub = hub_for(doc)
    assert object_layers.unreadable(doc.sidecar, "layers")
    for command in ("new", "rename", "delete", "assign", "unassign", "toggle_hidden", "toggle_locked"):
        state = hub.registry.state(f"object_layers.{command}")
        assert not state.enabled and state.reason == UNREADABLE, command
    assert object_layers.layer_filter(doc) is object_layers.EMPTY_FILTER
    layered(doc, groups=(object_layers.Group("G", (11, 12)),))
    doc.save()
    import json
    assert json.loads(sidecars.path_for(path).read_text(encoding="utf-8"))["layers"] == raw


def open_window(make_window, app, shell):
    from test_ui_interface_switch import switch
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    window.template_provider = fake_provider(doc)
    app.processEvents()             # the idle sync: no game XML, no automatic layers
    assert doc.automatic_layers is None
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    auto_map(doc)                   # as a sync with the game XML would set it
    window.controllers.objects.layers_resolved(); window.controllers.object_layers.layers_resolved()
    return window, doc


def test_layer_column_and_filter_in_both_shells(make_window, app, shell):
    window, doc = open_window(make_window, app, shell)
    hub = window.controllers
    layered(doc, layers=(UserLayer("Walls", (11,)), UserLayer("Keep", (13,), locked=True)))
    hub.objects.layers_resolved(); hub.object_layers.layers_resolved()
    app.processEvents()
    if shell == "legacy":
        dock = window.objects_dock
        dock.show(); app.processEvents()
        column = dock.COLUMNS.index("Layer")

        def cell(oid: int) -> tuple[str, QColor]:
            item = dock.table.item(dock.shown_ids().index(oid), column)
            return item.text(), item.data(Qt.ItemDataRole.DecorationRole).toImage().pixelColor(0, 0)

        def shown():
            return [oid for row, oid in enumerate(dock.shown_ids()) if not dock.table.isRowHidden(row)]
        combo = dock.layer_filter
        assert combo.objectName() == "objectsLayerFilter"
    else:
        panel = window.shell.right_panel
        panel.tabs.setCurrentWidget(panel.outliner); app.processEvents()
        outliner = panel.outliner

        def cell(oid: int) -> tuple[str, QColor]:
            item = outliner.rows[oid]
            layer_item = item.parent().child(item.row(), 1)
            return layer_item.text(), layer_item.data(Qt.ItemDataRole.DecorationRole).toImage().pixelColor(0, 0)

        def shown():
            return [oid for oid, item in outliner.rows.items()
                    if outliner.proxy.mapFromSource(item.index()).isValid()]
        combo = outliner.layer_filter
        assert combo.objectName() == "outlinerLayerFilter"
    assert cell(11) == ("Walls", QColor(UserLayer("Walls").colour))
    assert cell(14) == ("(Units)", QColor(CATEGORY_COLOURS["Units"]))
    assert cell(13)[0] == "Keep (locked)"
    assert hub.object_layers.set_colour("Walls", "#ff7700")
    assert cell(11) == ("Walls", QColor("#ff7700"))
    combo.setCurrentIndex(combo.findText("Walls")); app.processEvents()
    assert shown() == [11]
    combo.setCurrentIndex(combo.findText("No layer")); app.processEvents()
    assert 11 not in shown() and 13 not in shown()
    combo.setCurrentIndex(combo.findText("All layers")); app.processEvents()
    assert sorted(shown()) == [11, 12, 13, 14, 15, 16]


def test_layers_list_reachable_in_both_shells(make_window, app, shell):
    from tededit.ui.object_layers_list import FOCUS_COLUMN, HIDE_COLUMN, LOCK_COLUMN, ObjectLayersList
    window, doc = open_window(make_window, app, shell)
    keys = {"object_layers.rows", *(f"object_layers.{c}" for c in (
        "new", "rename", "delete", "assign", "unassign", "toggle_hidden", "toggle_locked",
        "clear_focus", "frame_focus", "select_focused"))}
    assert keys <= window.shell.reachable(), keys - window.shell.reachable()
    if shell == "legacy":
        window.layers_dock.show()
        app.processEvents()
        lists = window.layers_dock.findChildren(ObjectLayersList)
    else:
        panel = window.shell.right_panel
        panel.tabs.setCurrentWidget(panel.layers); app.processEvents()
        lists = panel.layers.findChildren(ObjectLayersList)
    assert len(lists) == 1
    layered(doc, layers=(UserLayer("Walls", (11,)),))
    app.processEvents()
    widget = lists[0]
    assert widget.table.item(0, 0).text() == "Walls"
    assert widget.table.rowCount() == len(object_layers.AUTOMATIC) + 1
    assert window.controllers.object_layers.set_colour("Walls", "#ff7700")
    assert doc.sidecar.layers[0].colour == "#ff7700"
    widget.table.item(0, HIDE_COLUMN).setCheckState(Qt.CheckState.Checked)
    app.processEvents()
    assert doc.history.labels[-1] == "Hide layer" and doc.sidecar.layers[0].hidden
    assert window.controllers.objects.hidden_ids() == {11}
    layers = window.controllers.object_layers
    units_row = layers.filter_names().index("(Units)") - 1
    labels = doc.history.labels
    widget.table.item(0, FOCUS_COLUMN).setCheckState(Qt.CheckState.Checked)
    units_check = widget.table.item(units_row, FOCUS_COLUMN)
    widget.table.scrollToItem(units_check)
    option = QStyleOptionViewItem()
    option.rect = widget.table.visualItemRect(units_check)
    option.features |= QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
    indicator = widget.table.style().subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator,
                                                   option, widget.table)
    QTest.mouseClick(widget.table.viewport(), Qt.MouseButton.LeftButton, pos=indicator.center())
    app.processEvents()
    assert layers.focus.ids == {11, 14, 15, 16}
    assert layers.selected_row().name == "Walls"
    assert widget.table.item(0, HIDE_COLUMN).checkState() == Qt.CheckState.Checked
    assert widget.table.item(units_row, LOCK_COLUMN).checkState() == Qt.CheckState.Unchecked
    assert doc.history.labels == labels
    widget.buttons["object_layers.clear_focus"].click()
    assert not layers.focus.active
    assert all(widget.table.item(index, FOCUS_COLUMN).checkState() == Qt.CheckState.Unchecked
               for index in (0, units_row))


def test_focus_is_view_state_and_select_focused_is_one_change(app: QApplication) -> None:
    doc = auto_map(object_map())
    hub = hub_for(doc)
    layers = hub.object_layers
    saved_sidecar = doc.sidecar
    hub.objects.select((12,))
    layers.set_focused(row(hub, "Other props"), True)
    assert layers.focus.ids == {11, 12, 13}
    assert hub.session.selection == (12,)
    assert not doc.dirty and not doc.can_undo and doc.sidecar is saved_sidecar
    layered(doc, layers=(UserLayer("Hidden", (11,), hidden=True), UserLayer("Locked", (12,), locked=True)))
    hub.objects.select((14,))
    selections: list[tuple[int, ...]] = []
    hub.session.selection_changed.connect(selections.append)
    hub.registry.run("object_layers.select_focused")
    assert hub.session.selection == (13,)
    assert selections == [(13,)]
    assert doc.history.labels == ("Layers",)
    hub.session.set_document("map", auto_map(object_map()))
    assert not layers.focus.active
    assert not hub.registry.state("object_layers.clear_focus").enabled


def test_select_focused_skips_ids_shared_with_an_unfocused_record(app: QApplication) -> None:
    from editing_helpers import fx, selected_record

    records = [selected_record(object_id, crc(name), (40, 60, 0), (0, 0, 0), 0)
               for object_id, name in ((11, "PROP_A"), (11, "PROP_B"), (12, "PROP_A"))]
    raw = fx.land_map(*records, grid=fx.height_grid(33, 33, cells=[0] * 1089))
    hub = hub_for(auto_map(MapDocument.from_bytes(raw, Path("shared.ted"))))
    layers = hub.object_layers
    layers.set_focused(row(hub, "Other props"), True)
    assert layers.focus.ids == {11, 12}
    hub.registry.run("object_layers.select_focused")
    assert hub.session.selection == (12,)


def test_focus_uses_user_tint_and_frames_2d_bounds(
    make_window: Callable[[], MainWindow], app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, doc = open_window(make_window, app, "legacy")
    hub = window.controllers
    view = window.view
    layered(doc, layers=(UserLayer("Walls", (11,), colour="#ff7700"),))
    view.set_objects_visible(True, 0.8)
    original = tuple(marker.brush().color() for marker in view.markers)
    hub.object_layers.set_focused(row(hub, "Other props"), True)
    hub.object_layers.set_focused(row(hub, "Walls"), True)
    assert view.markers[0].brush().color() == QColor("#ff7700")
    assert view.markers[1].brush().color() == QColor(CATEGORY_COLOURS["Other props"])
    assert view.markers[1].opacity() == pytest.approx(0.8)
    assert view.markers[3].brush().color() == original[3]
    assert view.markers[3].opacity() == pytest.approx(0.8 * UNFOCUSED_MARKER_OPACITY_RATIO)

    fitted: list[tuple[float, float, float, float]] = []
    original_fit = view.fitInView

    def record_fit(bounds: QRectF, aspect: Qt.AspectRatioMode) -> None:
        fitted.append(bounds.getRect())
        original_fit(bounds, aspect)

    monkeypatch.setattr(view, "fitInView", record_fit)
    hub.registry.run("object_layers.frame_focus")
    assert fitted == [(0.0, -5.0, 6.0, 4.0)]
    hub.registry.run("view.fit")
    assert fitted[-1] == view._content_rect.getRect()

    hub.registry.run("object_layers.clear_focus")
    assert tuple(marker.brush().color() for marker in view.markers) == original
    assert all(marker.opacity() == pytest.approx(0.8) for marker in view.markers)


def test_deleting_an_object_under_a_focused_category_keeps_the_focus(app: QApplication) -> None:
    doc = auto_map(object_map())
    hub = hub_for(doc)
    layers = hub.object_layers
    layers.set_focused(row(hub, "Units"), True)
    hub.objects.delete((11,))
    assert layers.focus.ids == {14, 15, 16}
    hub.objects.delete((14,))
    assert layers.focus.ids == {15, 16}


@pytest.mark.parametrize("command", ["rename", "delete"])
def test_edited_layer_drops_out_of_focus(app: QApplication, command: str) -> None:
    doc = auto_map(object_map())
    hub = hub_for(doc)
    layers = hub.object_layers
    layered(doc, layers=(UserLayer("Walls", (11,)),))
    choose(hub, "Walls")
    layers.set_focused(row(hub, "Walls"), True)
    layers.set_focused(row(hub, "Units"), True)
    hub.prompts.answers = ["Towers"]
    assert hub.registry.run(f"object_layers.{command}")
    assert layers.focus.layers == {(True, "Units")}
    assert layers.focus.ids == {14, 15, 16}
    doc.undo()
    assert layers.focus.layers == {(True, "Units")}


def test_focus_ring_limit_status_appears_once_when_3d_opens(
    make_window: Callable[[], MainWindow], app: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tededit.d3d import overlays
    from tededit.ui import main_window
    from tededit.ui.view_host import WORKSPACE_2D, WORKSPACE_3D, WORKSPACE_ORDER

    window, doc = open_window(make_window, app, "legacy")
    monkeypatch.setattr(overlays, "MAX_FOCUS_RINGS", 2)
    monkeypatch.setattr(main_window, "MAX_FOCUS_RINGS", 2)
    window.tabs.setCurrentIndex(WORKSPACE_ORDER.index(WORKSPACE_2D))
    messages: list[str] = []
    window.statusBar().messageChanged.connect(messages.append)
    hub = window.controllers
    hub.object_layers.set_focused(row(hub, "Units"), True)
    notice = "3D focus shows the nearest 2 object rings"
    assert notice not in messages
    window.tabs.setCurrentIndex(WORKSPACE_ORDER.index(WORKSPACE_3D))
    assert messages.count(notice) == 1
    doc.move_object(14, 210, 210)
    assert (210.0, 210.0) in [placed.position[:2] for placed in hub.object_layers.focus.objects]
    window.tabs.setCurrentIndex(WORKSPACE_ORDER.index(WORKSPACE_2D))
    window.statusBar().clearMessage()
    window.tabs.setCurrentIndex(WORKSPACE_ORDER.index(WORKSPACE_3D))
    assert messages.count(notice) == 1


def test_type_and_outliner_menus_share_mod_override(
    make_window: Callable[[], MainWindow], app: QApplication,
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from tededit.ui import object_menu
    from test_ui_interface_switch import switch

    window = make_window()
    window.settings.setValue("modFolder", str(tmp_path))
    doc = object_map()
    window.show_document(doc)
    window.template_provider = provider = fake_provider(doc)
    provider.xml = category_catalogue(PROP_A="Prop", PROP_B="Unit")
    window._sync_automatic_layers()
    assert switch(window, app, "modern")[0]
    layered(doc, auto_layers=(AutoLayer("Rocks & cliffs", hidden=True),))
    browser = window.shell.browser
    browser.refresh_catalogue()
    card = next(card for card in browser.model.cards if card.name == "PROP_A")
    assert card.chip == "Other props"
    monkeypatch.setattr(QInputDialog, "getItem", lambda *args, **kwargs: ("Rocks & cliffs", True))
    menu = browser.card_menu(card)
    next(action for action in menu.actions() if action.text() == "Set category...").trigger()
    menu.deleteLater()
    app.processEvents()
    browser.refresh_catalogue()
    assert next(card for card in browser.model.cards if card.name == "PROP_A").chip == "Rocks & cliffs"
    assert window.controllers.objects.hidden_ids() == {11, 12, 13}
    library, _ = profiles.load()
    assert library.categories_for_mod(tmp_path) == {"PROP_A": "Rocks & cliffs"}

    replacement = object_map()
    window.show_document(replacement)
    assert replacement.category_of_type(crc("PROP_A")) == "Rocks & cliffs"
    outliner = window.shell.right_panel.outliner

    def trigger_category(menu: QMenu, pos: QPoint) -> None:
        next(action for action in menu.actions() if action.text() == "Set category...").trigger()

    monkeypatch.setattr(QInputDialog, "getItem", lambda *args, **kwargs: (object_menu.DEFAULT_CATEGORY, True))
    monkeypatch.setattr(object_menu, "exec_menu", trigger_category)
    object_menu.show_object_menu(window, outliner.tree, 11, QPoint())
    assert replacement.category_of_type(crc("PROP_A")) == "Other props"


def test_hide_only_change_closes_with_a_prompt(make_window, app, tmp_path, monkeypatch):
    window = make_window()
    path = tmp_path / "objects.ted"
    raw = object_map().original_bytes
    path.write_bytes(raw)
    assert window.open_map(path)
    doc = window.document
    mtime = path.stat().st_mtime_ns
    layered(doc, layers=(UserLayer("Walls", (11,), hidden=True),))
    asked = []

    def question(*args, **kwargs):
        asked.append(args)
        return QMessageBox.StandardButton.Save
    monkeypatch.setattr(QMessageBox, "question", question)
    assert window.close()
    assert asked
    assert path.read_bytes() == raw and path.stat().st_mtime_ns == mtime
    assert MapDocument.open(path).sidecar.layers == (UserLayer("Walls", (11,), hidden=True),)


def test_text_prompt_headless_and_qt(app, monkeypatch):
    from PySide6.QtWidgets import QInputDialog, QWidget
    from tededit.controllers.base import Prompts
    from tededit.ui.prompts import QtPrompts
    prompts = Prompts()
    assert prompts.text("New layer", "Name", "Layer 1") == "Layer 1"
    prompts.answers = ["Walls"]
    assert prompts.text("New layer", "Name", "Layer 1") == "Walls"
    assert prompts.asked[-1] == ("text", "New layer", "Name")
    parent = QWidget()
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("x", False))
    assert QtPrompts(parent).text("New layer", "Name", "Layer 1") is None
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Walls", True))
    assert QtPrompts(parent).text("New layer", "Name", "Layer 1") == "Walls"
    parent.deleteLater()


def test_outliner_follows_a_lock_made_while_it_was_hidden(make_window, app):
    """shown once, hidden, a layer locked, shown again, then
    unlocked: the cached lock state was stale, so the unlock changed no row
    and both cells of the row stayed unselectable."""
    window, doc = open_window(make_window, app, "modern")
    hub = window.controllers
    layered(doc, layers=(UserLayer("Walls", (11,)),))
    hub.objects.layers_resolved(); hub.object_layers.layers_resolved()
    panel = window.shell.right_panel
    outliner = panel.outliner
    panel.tabs.setCurrentWidget(outliner); app.processEvents()

    def cells():
        item = outliner.rows[11]
        return item, item.parent().child(item.row(), 1)

    assert all(cell.isSelectable() for cell in cells())
    panel.tabs.setCurrentWidget(panel.history); app.processEvents()
    assert not outliner.isVisible()
    choose(hub, "Walls")
    hub.registry.run("object_layers.toggle_locked"); app.processEvents()
    assert row(hub, "Walls").locked
    panel.tabs.setCurrentWidget(outliner); app.processEvents()
    assert not any(cell.isSelectable() for cell in cells())
    hub.registry.run("object_layers.toggle_locked"); app.processEvents()
    assert not row(hub, "Walls").locked
    assert all(cell.isSelectable() for cell in cells())


def test_an_id_two_objects_share_never_joins_a_layer_or_group(tmp_path, app):
    """Adversarial pass: open and recovery hold a member whose id names two
    records, but Assign and Group took it, locking both records."""
    from editing_helpers import fx, selected_record
    ids = (11, 12, 13, 15, 15, 16)
    records = [selected_record(oid, crc("PROP_A"), (40 + i * 20, 60, 0), (3, 4, 15), 0) for i, oid in enumerate(ids)]
    path = tmp_path / "shared.ted"
    path.write_bytes(fx.land_map(*records, grid=fx.height_grid(33, 33, cells=[0] * 1089,
                                 layers=fx.layer_list(fx.retail_like_names())),
                                 extra_terrain=fx.passability_chunk([1] * 1089)))
    doc = MapDocument.open(path)
    assert [o.objectid for o in doc.objects].count(15) == 2
    hub = hub_for(doc)
    messages = statuses(hub)
    layered(doc, layers=(UserLayer("L", ()),))
    choose(hub, "L")
    hub.objects.select((15, 16))
    assert hub.registry.run("object_layers.assign")
    assert doc.sidecar.layers[0].members == (16,)
    assert any("share an id" in text for _level, text in messages)
    hub.objects.select((15, 16))
    assert not hub.objects.group() and doc.sidecar.groups == ()
    hub.objects.select((15, 13))
    assert not hub.objects.group()


def test_rows_are_announced_only_when_they_change(app):
    """Native trial: a bulk Replace type recomputed the layer rows and
    announced them though nothing changed, and every view walked all its
    rows. A recomputed equal tuple is no change."""
    from test_lock_hide import retype_provider
    doc = object_map()
    hub = hub_for(doc)
    hub.objects.provider = retype_provider(doc)
    layered(doc, layers=(UserLayer("Walls", (11,)),))
    hub.object_layers.layers_resolved()
    announced = []
    hub.object_layers.changed.connect(announced.append)
    result = hub.objects.replace_type(from_crc=crc("PROP_A"), to=TemplateChoice("PROP_C", "index"),
                                      scope="Whole map")
    assert result.mapping and "rows" not in announced
    choose(hub, "Walls")
    hub.registry.run("object_layers.toggle_locked")
    assert "rows" in announced                              # a real change still is
    layered(doc, layers=(UserLayer("Walls", (14,)), UserLayer("Keep", (15,))))
    announced.clear()
    before = rows(hub)
    layered(doc, layers=(UserLayer("Walls", (15,)), UserLayer("Keep", (14,))))
    assert rows(hub) == before and "rows" in announced      # equal counts, members moved


def test_hidden_objects_dock_catches_up_on_layers_when_shown(make_window, app):
    window, doc = open_window(make_window, app, "legacy")
    hub = window.controllers
    layered(doc, layers=(UserLayer("Walls", (11,)),))
    hub.objects.layers_resolved(); hub.object_layers.layers_resolved()
    dock = window.shell.docks["objects"]
    dock.show(); app.processEvents()
    column = dock.COLUMNS.index("Layer")

    def cell():
        return dock.table.item(dock.shown_ids().index(11), column).text()
    assert cell() == "Walls"
    dock.hide(); app.processEvents()
    walked = []
    real = dock._layer_text
    dock._layer_text = lambda obj: (walked.append(obj.objectid), real(obj))[1]
    choose(hub, "Walls")
    hub.registry.run("object_layers.toggle_locked"); app.processEvents()
    assert walked == [] and cell() == "Walls"               # hidden: nothing walked
    dock.show(); app.processEvents()
    assert cell() == "Walls (locked)" and walked

    def shown():
        return sorted(oid for row, oid in enumerate(dock.shown_ids()) if not dock.table.isRowHidden(row))
    dock.layer_filter.setCurrentIndex(dock.layer_filter.findText("Walls")); app.processEvents()
    assert shown() == [11]
    dock.hide(); app.processEvents()
    choose(hub, "Walls")
    assert hub.registry.run("object_layers.delete"); app.processEvents()
    dock.show(); app.processEvents()                        # the catch-up falls back to All layers
    assert dock.layer_filter.currentText() == "All layers" and shown() == [11, 12, 13, 14, 15, 16]


def test_deleting_the_filtered_layer_shows_every_row_again(make_window, app):
    """deleting the layer the Objects dock filtered on fell
    back to All layers with its signals blocked and refiltered only the
    rows whose Layer text changed, so the rest stayed hidden."""
    window, doc = open_window(make_window, app, "legacy")
    hub = window.controllers
    layered(doc, layers=(UserLayer("Walls", (11,)),))
    hub.objects.layers_resolved(); hub.object_layers.layers_resolved()
    dock = window.shell.docks["objects"]
    dock.show(); app.processEvents()

    def shown():
        return sorted(oid for row, oid in enumerate(dock.shown_ids()) if not dock.table.isRowHidden(row))
    dock.layer_filter.setCurrentIndex(dock.layer_filter.findText("Walls")); app.processEvents()
    assert shown() == [11]
    choose(hub, "Walls")
    assert hub.registry.run("object_layers.delete"); app.processEvents()
    assert dock.layer_filter.currentText() == "All layers"
    assert shown() == [11, 12, 13, 14, 15, 16]


def test_swapping_equally_full_categories_is_announced(make_window, app):
    """the automatic map swapping two categories of equal
    size left every row equal, so nothing was announced and the Layer
    cells kept the old categories."""
    window, doc = open_window(make_window, app, "legacy")
    hub = window.controllers
    dock = window.shell.docks["objects"]
    dock.show(); app.processEvents()
    column = dock.COLUMNS.index("Layer")

    def cell(oid):
        return dock.table.item(dock.shown_ids().index(oid), column).text()
    assert (cell(11), cell(14)) == ("(Other props)", "(Units)")
    before = rows(hub)
    announced = []
    hub.object_layers.changed.connect(announced.append)
    doc.automatic_layers = {crc("PROP_A"): "Units", crc("PROP_B"): "Other props"}
    hub.objects.layers_resolved(); hub.object_layers.layers_resolved(); app.processEvents()
    assert rows(hub) == before and "rows" in announced
    assert (cell(11), cell(14)) == ("(Units)", "(Other props)")
    announced.clear()
    doc.automatic_layers = dict(doc.automatic_layers)        # an equal map: no change
    hub.object_layers.layers_resolved()
    assert "rows" not in announced
    layered(doc, layers=(UserLayer("Walls", (11,)), UserLayer("Keep", (14,))))
    app.processEvents(); announced.clear()
    layered(doc, layers=(UserLayer("Walls", (14,)), UserLayer("Keep", (11,))))   # members swapped, counts equal
    app.processEvents()
    assert "rows" in announced and (cell(11), cell(14)) == ("Keep", "Walls")


def test_a_bulk_command_bringing_an_unknown_type_increases_the_category_count(
    make_window: Callable[[], MainWindow], app: QApplication,
) -> None:
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    window.template_provider = provider = fake_provider(doc)
    provider.xml = category_catalogue(PROP_A="Prop", PROP_B="Unit")
    window._sync_automatic_layers()
    hub = window.controllers
    assert row(hub, "Other props").count == 3
    announced = []
    hub.object_layers.changed.connect(announced.append)
    doc.place_objects(fake_provider(doc), TemplateChoice("INDEX_ONLY", "index"),
                      [(300.0, 300.0), (320.0, 300.0), (340.0, 300.0)])
    window._sync_automatic_layers()
    assert doc.automatic_layers[crc("INDEX_ONLY")] == "Uncategorised"
    assert row(hub, "Uncategorised").count == 3 and "rows" in announced
