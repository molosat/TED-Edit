"""Selection drafts, incremental Outliner and explicit History targets."""
import pytest
from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtWidgets import QApplication, QGroupBox, QLabel

from test_ui_modern_objects import modern_objects, app, fake_3d, make_window
from editing_helpers import object_map, fake_provider, layered
from test_ui_objects import draft
from tededit import kernel
from tededit.document import MapDocument
from tededit.object_layers import Group, UserLayer
from tededit.ui.controls import FactionMenu
from tededit.ui.main_window import MainWindow
from tededit.ui.shells.selection_tab import SelectionTab
from tededit.ui.shells.outliner_tab import OutlinerTab
from tededit.ui.shells.history_tab import HistoryTab

TEARDOWN_ATTEMPTS = 4
PANEL_HEADER_MIN_HEIGHT_PX = 36
POSITION_DELTA_WORLD = 10.0
MIXED_HEADING_DEGREES = 45.0
SPECIALIST_SELECTION_IDS = (11, 12, 14)
SEARCH_INSTANCE_IDS = (14, 15, 16)
OUTLINER_INDENTATION_PX = 8
OUTLINER_LAYER_CAP_PX = 64
LONG_TYPE_NAME = "PROP_B_INDUSTRIAL_GENERATOR_WITH_EXTENDED_COOLANT_HOUSING"


def test_primary_position_and_offset_labels(modern_objects: MainWindow, app: QApplication) -> None:
    window = modern_objects
    document = window.document
    objects = window.controllers.objects
    assert document.rotate_object(SPECIALIST_SELECTION_IDS[-1], MIXED_HEADING_DEGREES)
    objects.select(SPECIALIST_SELECTION_IDS)
    panel = window.shell.right_panel
    panel.tabs.setCurrentWidget(panel.selection)
    app.processEvents()
    tab = panel.selection
    form = tab.editor
    assert [label.text() for label in tab.findChildren(QLabel) if label.isVisible() and "3 objects" in label.text()] == [
        "3 objects selected"]
    assert tab.primary_type.text() == "Primary · PROP_B"
    assert str(SPECIALIST_SELECTION_IDS[-1]) in form.identity.text()
    position = form.findChild(QGroupBox, "objectPosition")
    assert position is not None and position.title() == "Position · world units"
    assert "translates the whole selection" in form.position_help.text()
    assert form.findChild(QLabel, "terrainFollowingZ").isVisible()
    assert form.editors["angle_z"].lineEdit().placeholderText() == "Mixed"
    assert form.editors["health"].lineEdit().placeholderText() == ""
    assert form.editors["vertical_offset"].lineEdit().placeholderText() == ""
    assert form.relative.text() == "Edit by offset"
    baseline = [document.object(object_id).position[0] for object_id in SPECIALIST_SELECTION_IDS]
    history_size = len(document.history.labels)
    draft(form.x, baseline[-1] + POSITION_DELTA_WORLD)
    form.x.editingFinished.emit()
    assert [document.object(object_id).position[0] for object_id in SPECIALIST_SELECTION_IDS] == pytest.approx(
        [value + POSITION_DELTA_WORLD for value in baseline])
    assert len(document.history.labels) == history_size + 1
    assert document.undo()
    form.relative.click()
    assert "each object's own value" in form.position_help.text()
    assert form.z.isVisible() and form.z.isEnabled()
    draft(form.x, f"{form.x.prefix()}{POSITION_DELTA_WORLD:+g}")
    form.x.editingFinished.emit()
    assert [document.object(object_id).position[0] for object_id in SPECIALIST_SELECTION_IDS] == pytest.approx(
        [value + POSITION_DELTA_WORLD for value in baseline])
    assert len(document.history.labels) == history_size + 1


def test_flat_search_keeps_identity(modern_objects: MainWindow) -> None:
    window = modern_objects
    tab = outliner(window)
    window.controllers.objects.select(SEARCH_INSTANCE_IDS[:2])
    group = tab.proxy.mapFromSource(tab.rows[SEARCH_INSTANCE_IDS[0]].parent().index())
    tab.tree.setExpanded(group, True)
    assert tab.tree.indentation() == OUTLINER_INDENTATION_PX
    assert tab.tree.columnWidth(1) <= OUTLINER_LAYER_CAP_PX
    tab.search.setText("PROP_B")
    assert tab.proxy.rowCount() == len(SEARCH_INSTANCE_IDS)
    for row, object_id in enumerate(SEARCH_INSTANCE_IDS):
        index = tab.proxy.index(row, 0)
        assert index.data() == f"PROP_B · {object_id}" and not index.parent().isValid()
        assert str(object_id) in index.data(Qt.ItemDataRole.ToolTipRole) and "X" in index.data(Qt.ItemDataRole.ToolTipRole)
    window.controllers.view.set("faction_filter", frozenset({0}))
    hidden = tab.proxy.index(0, 0)
    assert not hidden.flags() & Qt.ItemFlag.ItemIsSelectable
    tab.search.clear()
    group = tab.proxy.mapFromSource(tab.rows[SEARCH_INSTANCE_IDS[0]].parent().index())
    assert tab.tree.isExpanded(group)
    assert window.session.selection == SEARCH_INSTANCE_IDS[1:2]
    assert {index.data(Qt.UserRole) for index in tab.tree.selectionModel().selectedRows()} == set(SEARCH_INSTANCE_IDS[1:2])
    tab.search.setText("PROP_B")
    selected_id = SEARCH_INSTANCE_IDS[1]
    retained = tab._search_rows[selected_id]
    type_crc = window.controllers.objects._roster[selected_id].type_crc
    window.set_type_names({**window.type_names, type_crc: LONG_TYPE_NAME})
    assert tab._search_rows[selected_id] is retained
    assert retained.text() == f"{LONG_TYPE_NAME} · {selected_id}"
    assert LONG_TYPE_NAME in retained.toolTip() and tab.tree.columnWidth(1) <= OUTLINER_LAYER_CAP_PX


def test_flat_search_incremental_cost(modern_objects: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    window = modern_objects
    tab = outliner(window)
    tab.search.setText("PROP_B")
    assert tab.proxy.rowCount() == len(SEARCH_INSTANCE_IDS)
    changed: list[int] = []
    updated = tab.update_object

    def fail_read(*_args: object) -> None:
        pytest.fail("Outliner searched map data instead of its retained roster")

    def update(object_id: int) -> None:
        changed.append(object_id)
        with monkeypatch.context() as patched:
            patched.setattr(kernel, "_modules", fail_read)
            patched.setattr(window.document, "object", fail_read)
            updated(object_id)

    dirty_rows: list[int] = []
    tab.proxy.dataChanged.connect(lambda start, end, roles: dirty_rows.extend(range(start.row(), end.row() + 1)))
    object_id = SEARCH_INSTANCE_IDS[0]
    original = tab.proxy.index(0, 0).data(Qt.ItemDataRole.ToolTipRole)
    position = window.document.object(object_id).position
    with monkeypatch.context() as patched:
        patched.setattr(tab, "update_object", update)
        patched.setattr(tab, "rebuild", fail_read)
        assert window.controllers.objects.move_object(object_id, position[0] + POSITION_DELTA_WORLD, position[1])
    assert changed == [object_id] and set(dirty_rows) == {0}
    assert tab.proxy.index(0, 0).data(Qt.ItemDataRole.ToolTipRole) != original


def test_header_tracks_page_pin_and_tab(modern_objects: MainWindow, app: QApplication) -> None:
    shell = modern_objects.shell
    panel = shell.right_panel
    assert shell.activate_entry("Height")
    panel.tabs.setCurrentWidget(panel.details)
    app.processEvents()

    title: QLabel = panel.details.findChild(QLabel, "panelTabTitle")
    assert title is not None and title.isVisible()
    assert title.text() == "Tool details · Height"
    assert title.parentWidget().height() >= PANEL_HEADER_MIN_HEIGHT_PX
    assert title.parentWidget().geometry().bottom() < panel.scroll.geometry().top()
    assert panel.pin_button.isCheckable() and panel.pin_button.accessibleName() == "Pin tool details"

    panel.focus_details("cinematics")
    panel.pin_button.click()
    assert shell.activate_entry("Height")
    assert panel.controller_id == "cinematics"
    assert title.text() == "Cinematics · Pinned"
    assert panel.pin_button.isChecked() and panel.pin_button.accessibleName() == "Unpin tool details"

    history_tab: HistoryTab = history(modern_objects)
    app.processEvents()
    history_title: QLabel = history_tab.findChild(QLabel, "panelTabTitle")
    assert history_title is not None and history_title.isVisible() and history_title.text() == "History"
    assert history_title.parentWidget().height() >= PANEL_HEADER_MIN_HEIGHT_PX
    assert not panel.pin_button.isVisible()
    panel.tabs.setCurrentWidget(panel.details)
    assert title.isVisible() and title.text() == "Cinematics · Pinned"

    panel.pin_button.click()
    assert shell.activate_entry("Objects")
    assert modern_objects.controllers.objects.set("mode", "Spline")
    assert title.text() == "Tool details · Spline"


def test_current_marker_tracks_initial_state(modern_objects: MainWindow) -> None:
    tab: HistoryTab = history(modern_objects)
    objects = modern_objects.controllers.objects
    objects.select([11])
    assert objects.set_field("health", 10)

    def marked_entries() -> list[int]:
        return [tab.entries.item(row).data(Qt.ItemDataRole.UserRole) for row in range(tab.entries.count())
                if tab.entries.item(row).text().startswith("Current · ")]

    assert marked_entries() == [1]
    assert tab.jump_to(0)
    assert marked_entries() == [0]
    assert tab.entries.item(tab.entries.count() - 1).text() == "Current · Initial state"
    assert modern_objects.session.redo("map")
    assert marked_entries() == [1]
    assert modern_objects.session.undo("map")
    assert marked_entries() == [0]


def editor(window):
    return window.shell.right_panel.selection.editor


def outliner(window):
    """The Outliner, shown. Hidden tabs catch up when shown."""
    panel = window.shell.right_panel
    panel.tabs.setCurrentWidget(panel.outliner)
    return panel.outliner


def history(window):
    panel = window.shell.right_panel
    panel.tabs.setCurrentWidget(panel.history)
    return panel.history


def test_selection_tab_multi_edit(modern_objects):
    window = modern_objects
    window.controllers.objects.select([11, 12, 13])
    form = editor(window)
    draft(form.editors["angle_z"], 90)
    for edit in form.prepare_pending():
        assert edit.commit()
    assert window.document.field_values([11, 12, 13], "angle_z") == 90
    assert window.document.history.labels == ("Edit Z Angle",)
    assert "3" in window.shell.right_panel.selection.count.text()


def test_selection_tab_mixed_and_disabled_reasons(modern_objects):
    window = modern_objects
    window.controllers.objects.select([11])
    window.controllers.objects.set_field("health", 10)
    window.controllers.objects.select([11, 12])
    form = editor(window)
    assert form.editors["health"].lineEdit().placeholderText() == "Mixed"
    assert not form.editors["vertical_offset"].isEnabled()
    assert "Layer_Z_Adjust needs the game XML" in form.editors["vertical_offset"].toolTip()
    assert not form.z.isEnabled() and "terrain" in form.z.toolTip()


@pytest.mark.parametrize("shell_name", ["legacy", "modern"])
def test_fields_render_in_both_shells(make_window, app, monkeypatch, shell_name):
    """G16: the Properties dock and the Selection tab both show a line edit
    for Marker Hint and a combo for Starting Object, and commit one entry."""
    from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QLineEdit
    from tededit import document as document_module
    from test_ui_shells import objects_window
    monkeypatch.setattr(document_module, "MARKER_HINT_WRITES_VERIFIED", True)
    window = objects_window(make_window, app)
    if shell_name == "modern":
        from test_ui_interface_switch import switch
        assert switch(window, app, "modern")[0]
        window.shell.activate_entry("Objects")
    window.controllers.objects.select([11, 12]); app.processEvents()
    form = window.properties_dock if shell_name == "legacy" else editor(window)
    hint, pad, offset = (form.editors[key] for key in ("marker_hint", "starting_object", "vertical_offset"))
    assert isinstance(hint, QLineEdit) and hint.isEnabled() and hint.text() == ""
    assert isinstance(pad, QComboBox) and not pad.isEnabled() and pad.toolTip() == "Not a build pad"
    assert isinstance(offset, QDoubleSpinBox) and not offset.isEnabled()
    hint.setText("pointguard"); hint.textEdited.emit("pointguard"); hint.editingFinished.emit()
    app.processEvents()
    doc = window.document
    assert doc.marker_hint(11) == doc.marker_hint(12) == "pointguard" and doc.marker_hint(13) is None
    assert doc.history.labels == ("Edit Marker Hint",) and doc.dirty
    assert hint.text() == "pointguard" and hint.placeholderText() == ""
    window.controllers.objects.select([11, 13]); app.processEvents()
    assert hint.text() == "" and hint.placeholderText() == "Mixed"


@pytest.mark.parametrize("key,value", [("health", 10), ("angle_x", 90), ("x", 90)])
@pytest.mark.parametrize("when", ["before_prepare", "after_prepare"])
def test_frozen_target_fields_and_positions(modern_objects, key, value, when):
    window = modern_objects
    window.controllers.objects.select([11, 12])
    form = editor(window)
    control = form.x if key == "x" else form.editors[key]
    old = window.document.object(13)
    draft(control, value)
    assert form._drafts[key].objectids == (11, 12)
    if when == "before_prepare":
        window.controllers.objects.select([13])
    edits = form.prepare_pending()
    if when == "after_prepare":
        window.controllers.objects.select([13])
    assert all(e.commit() for e in edits)
    assert window.document.object(13) == old
    assert len(window.document.history.labels) == 1
    if key == "x":
        assert [window.document.object(i).position[0] for i in (11, 12)] == [70, 90]
    else:
        assert window.document.field_values([11, 12], key) == pytest.approx(value)


@pytest.mark.parametrize("when", ["before_prepare", "after_prepare", "hide", "remove", "replace"])
def test_space_z_prepared_target(modern_objects, space_object_fields, tmp_path, when):
    window = modern_objects
    doc = object_map("space")
    window.show_document(doc)
    window.controllers.objects.select([11, 12])
    old = doc.objects
    form = editor(window)
    draft(form.z, -42)
    if when == "before_prepare":
        window.controllers.objects.select([13])
    edits = form.prepare_pending()
    if when == "after_prepare":
        window.controllers.objects.select([13])
    if when in ("hide", "remove", "replace"):
        if when == "hide": window.controllers.view.set("faction_filter", frozenset({0}))
        elif when == "remove": doc.delete_object(12)
        else: window.show_document(object_map("space"))
        current = window.document
        before = current.preview_bytes, current.history.labels
        assert all(e.commit() is False for e in edits)
        assert not window.save_map(path=tmp_path / "refused.ted")
        assert (current.preview_bytes, current.history.labels) == before
        return
    assert all(e.commit() for e in edits)
    assert [doc.object(i).position[2] for i in (11, 12)] == [-42, -42]
    assert doc.object(13) == old[2] and doc.history.labels == ("Move objects",)
    doc.save(tmp_path / "z.ted")
    assert [MapDocument(doc.path).object(i).position[2] for i in (11, 12)] == [-42, -42]
    assert doc.undo() and doc.objects == old


def test_space_z_multi_selection_absolute(modern_objects, space_object_fields):
    window = modern_objects
    doc = object_map("space")
    window.show_document(doc)
    window.controllers.objects.select([11, 12])
    old = doc.objects
    form = editor(window)
    draft(form.z, -42)
    assert all(e.commit() for e in form.prepare_pending())
    assert [doc.object(i).position[2] for i in (11, 12)] == [-42, -42]
    assert [doc.object(i).position[:2] for i in (11, 12)] == [o.position[:2] for o in old[:2]]
    assert doc.history.labels == ("Move objects",) and doc.undo() and doc.objects == old


@pytest.mark.parametrize("change", ["hide", "remove", "replace", "shell"])
def test_pending_draft_refused_after_hide_or_replace(modern_objects, tmp_path, change):
    window = modern_objects
    window.controllers.objects.select([11, 12])
    form = editor(window)
    draft(form.editors["health"], 10)
    edits = form.prepare_pending()
    if change == "hide": window.controllers.view.set("faction_filter", frozenset({0}))
    elif change == "remove": window.document.delete_object(12)
    elif change == "replace": window.show_document(object_map())
    else: window._replace_shell("legacy")
    doc = window.document
    before = doc.preview_bytes, doc.history.labels
    assert all(e.commit() is False for e in edits)
    if change != "shell":
        assert not window.save_map(path=tmp_path / "refused.ted")
    assert (doc.preview_bytes, doc.history.labels) == before
    assert window.statusBar().currentMessage()


def test_outliner_groups_and_select(modern_objects: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    window = modern_objects
    layered(window.document, groups=(Group("Bridge", (11, 12)),), layers=(UserLayer("Scenery", (11, 12, 13)),))
    tab = outliner(window)
    item = tab.rows[11]
    assert item.text() == "PROP_A · 11"
    assert item.parent().text() == "Bridge (2)"
    assert item.parent().parent().text() == "Scenery (3)"
    assert tab.rows[13].parent().parent() is item.parent().parent()
    assert tab.rows[13].parent().text() == "PROP_A (1)"
    assert tab.rows[14].parent().parent().parent().text() == "No layer (3)"
    index = tab.proxy.mapFromSource(item.index())
    tab.tree.selectionModel().select(index, QItemSelectionModel.ClearAndSelect)
    assert window.session.selection == (11,)
    centres = []
    monkeypatch.setattr(window.controllers.camera, "centre_on", lambda x, y: centres.append((x, y)))
    tab.centre_object(index)
    assert centres == [window.document.object(11).position[:2]]
    tab.search.setText("PROP_B")
    assert not tab.proxy.mapFromSource(item.index()).isValid()


@pytest.mark.parametrize("is_hidden", [False, True])
def test_outliner_updates_a_moved_group_in_place(
    modern_objects: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch, is_hidden: bool,
) -> None:
    window = modern_objects
    group = Group("Bridge", (11, 12))
    layered(window.document, groups=(group,), layers=(UserLayer("A", (11, 12, 13)), UserLayer("B", (14,))))
    tab = outliner(window)
    unaffected = tab.rows[13]
    old_group_branch = tab.rows[11].parent()
    combo = tab.layer_filter
    combo.setCurrentText("A")
    assert tab.proxy.mapFromSource(tab.rows[11].index()).isValid()
    if is_hidden:
        panel = window.shell.right_panel
        panel.tabs.setCurrentWidget(panel.history)
        app.processEvents()

    changed: list[int] = []
    update = tab.update_object

    def track_update(object_id: int) -> None:
        changed.append(object_id)
        update(object_id)

    monkeypatch.setattr(tab, "update_object", track_update)
    monkeypatch.setattr(tab, "rebuild", lambda: pytest.fail("Full Outliner rebuild"))
    layers = window.controllers.object_layers
    layers.select(next(index for index, row in enumerate(layers.rows()) if row.name == "B"))
    window.controllers.objects.select((11,))
    assert layers.assign()
    if is_hidden:
        assert not changed and tab.rows[11].parent() is old_group_branch
        outliner(window)
        app.processEvents()

    assert sorted(changed) == [11, 12]
    assert tab.rows[13] is unaffected
    branch = tab.rows[11].parent()
    assert branch is tab.rows[12].parent() and branch.text() == "Bridge (2)"
    assert branch.parent().text() == "B (3)"
    assert not tab.proxy.mapFromSource(tab.rows[11].index()).isValid()
    combo.setCurrentText("B")
    assert tab.proxy.mapFromSource(tab.rows[11].index()).isValid()


def test_outliner_hidden_not_selectable(modern_objects):
    window = modern_objects
    tab = outliner(window)
    window.controllers.view.set("faction_filter", frozenset({0}))
    assert not tab.rows[12].flags() & Qt.ItemIsSelectable
    assert not tab.rows[12].flags() & Qt.ItemIsEnabled
    assert tab.rows[11].flags() & Qt.ItemIsSelectable


def test_outliner_fresh_after_new_open_revert(modern_objects):
    window = modern_objects
    tab = outliner(window)
    window.show_document(object_map(count=2))
    assert set(tab.rows) == {11, 12}
    window.document.delete_object(11)
    assert set(tab.rows) == {12}
    window.document.undo()
    assert set(tab.rows) == {11, 12}
    window.show_document(object_map(count=1))
    assert set(tab.rows) == {11}


def test_outliner_incremental_changed_ids(modern_objects, monkeypatch, app):
    window = modern_objects
    doc = object_map(count=2000)
    window.show_document(doc)
    tab = outliner(window)
    rows = dict(tab.rows)
    changed = []
    update = tab.update_object
    monkeypatch.setattr(tab, "update_object", lambda oid: (changed.append(oid), update(oid)))
    monkeypatch.setattr(tab, "rebuild", lambda *_: pytest.fail("Full Outliner rebuild"))
    monkeypatch.setattr(window.template_provider, "choices", lambda: pytest.fail("Choices refreshed"))
    window.controllers.objects.move_object(11, 140, 140)
    assert changed == [11] and tab.rows[12] is rows[12]
    changed.clear()
    window.controllers.objects.select(range(11, 61))
    assert window.controllers.objects.set_field("health", 10)
    assert set(changed) == set(range(11, 61)) and len(changed) == 50
    assert tab.rows[61] is rows[61]


def test_history_jump_and_selector(modern_objects):
    from tededit.cinematic import CinematicDocument
    window = modern_objects
    tab = history(window)
    doc = window.document
    window.controllers.objects.select([11])
    window.controllers.objects.set_field("health", 10)
    window.controllers.objects.set_field("health", 20)
    cinematic = CinematicDocument.new()
    cinematic.add_key(0, 10)
    cinematic.add_key(0, 20)
    window.session.set_document("cinematic", cinematic)
    assert {tab.document_selector.itemData(i) for i in range(tab.document_selector.count())} == {"map", "cinematic"}
    assert tab.jump_to(1) and doc.field_values([11], "health") == pytest.approx(10)
    assert tab.jump_to(2) and doc.field_values([11], "health") == pytest.approx(20)
    tab.document_selector.setCurrentIndex(tab.document_selector.findData("cinematic"))
    assert tab.kind == "cinematic" and window.session.target == "cinematic"
    assert tab.jump_to(1) and window.session.history_entries("cinematic")[1] == 1


def test_history_jump_refused_mid_stroke_toast(modern_objects):
    window = modern_objects
    doc = window.document
    window.controllers.objects.select([11])
    window.controllers.objects.set_field("health", 10)
    doc.history.begin_stroke("Hold")
    try:
        assert not window.shell.right_panel.history.jump_to(0)
        assert window.shell.toasts.messages
        assert doc.field_values([11], "health") == pytest.approx(10)
    finally:
        doc.history.cancel_stroke()


@pytest.mark.parametrize("gesture,label", [
    ("place", "Place object"), ("drag", "Move objects"),
    ("scatter", "Scatter objects"), ("terrain", "Raise"),
])
def test_history_follows_completed_viewport_strokes(modern_objects, monkeypatch, gesture, label):
    from test_viewport_objects import ObjectSurface
    from test_viewport_input import mouse, mouse_move
    from PySide6.QtGui import QMouseEvent
    from tededit.ui.viewport_input import ViewportInput
    window = modern_objects
    doc, hub = window.document, window.controllers
    tab = history(window)
    surface = ObjectSurface()
    router = ViewportInput(surface, hub)
    surface.stroke_started.connect(window._begin_stroke)
    surface.stroke_moved.connect(window._move_stroke)
    surface.stroke_finished.connect(window._end_stroke)
    hub.objects.set("placement_type", hub.objects.provider.choices()[0])
    clock = [0.]
    monkeypatch.setattr("tededit.controllers.objects.monotonic", lambda: clock[0])
    monkeypatch.setattr("tededit.ui.viewport_input.monotonic", lambda: clock[0])

    def check(cursor):
        labels, actual_cursor = window.session.history_entries("map")
        undo, redo = doc.history.entries()
        assert labels == list(undo + redo) and actual_cursor == cursor
        assert tab.entries.count() == len(labels) + 1
        assert [tab.entries.item(i).text().removeprefix("Current · ")
                for i in range(len(labels))] == list(reversed(labels))
        assert [tab.entries.item(i).data(Qt.UserRole) for i in range(tab.entries.count())
                if tab.entries.item(i).text().startswith("Current · ")] == [cursor]

    try:
        x, y = 200, 200
        if gesture == "terrain":
            hub.session_controller.set("tool", "Raise")
        else:
            hub.objects.set("mode", {"place": "Place", "drag": "Select", "scatter": "Scatter"}[gesture])
        if gesture == "drag":
            hub.objects.select([11])
            surface.hit = 11
            x, y = 40, 60
        router.set_effective_tool(hub.tool())
        router.press(mouse(Qt.LeftButton, x=x, y=y))
        if gesture == "drag":
            router.move(mouse_move(x + 40, y + 20, mods=Qt.AltModifier))
        elif gesture == "scatter":
            clock[0] = 1.6
            router._scatter_tick()
        router.release(mouse(Qt.LeftButton, Qt.AltModifier if gesture == "drag" else Qt.NoModifier,
                             x + 40 if gesture == "drag" else x,
                             y + 20 if gesture == "drag" else y, QMouseEvent.Type.MouseButtonRelease))
        assert doc.history.labels == (label,)
        if gesture == "scatter":
            # The approved Scatter redesign keeps Tool Details open during Scatter.
            assert window.shell.right_panel.current_tab() == "Tool Details"
            history(window)
        check(1)
        assert window.session.undo("map")
        check(0)
        assert window.session.redo("map")
        check(1)
        doc.begin_stroke("Cancelled")
        doc.rotate_object(11, 75)
        assert doc.history.cancel_stroke()
        check(1)
    finally:
        router.focus_out()


def test_outliner_reindexes_categories_in_place(modern_objects: MainWindow) -> None:
    from tededit.templates import XmlCatalogue
    from xml.etree.ElementTree import fromstring
    window = modern_objects
    tab = outliner(window)
    item = tab.rows[11]
    assert " / Unknown / " in item.toolTip()
    window.template_provider.xml = XmlCatalogue({"PROP_A": fromstring('<Prop Name="PROP_A"/>')}, [],
                                               ("PROP_A",), {"land": ("PROP_A",), "space": ()})
    window.controllers.objects.availability_changed.emit()
    assert tab.rows[11] is item and " / Prop / " in item.toolTip()
    assert len(tab.rows) == 6


def test_legacy_incremental_changed_ids(make_window, monkeypatch, app):
    window = make_window()
    window.show_document(object_map(count=2000))
    app.processEvents()
    table = window.objects_dock.table
    retained = table.item(100, 2)
    cells = []
    original = table.setItem
    monkeypatch.setattr(table, "setItem", lambda row, col, item: (cells.append((row, col)), original(row, col, item)))
    monkeypatch.setattr(window, "_refresh_templates", lambda: pytest.fail("Types unchanged"))
    dock = window.objects_dock

    def snapshot():
        return [[table.item(r, c) for c in range(table.columnCount())] for r in range(table.rowCount())],                [[table.item(r, c).text() for c in range(table.columnCount())] for r in range(table.rowCount())]

    def row_of(oid):
        return next(r for r in range(table.rowCount()) if table.item(r, 0).data(Qt.UserRole) == oid)

    items, texts = snapshot()
    window.controllers.objects.move_object(11, 140, 140)
    app.processEvents()
    assert table.columnCount() == 8                 # Category (G20) and Layer (X5) included
    # RT8: existing rows keep their items; only the moved row's texts that
    # differ are rewritten, to what a new row would hold.
    after_items, after_texts = snapshot()
    row11 = row_of(11)
    assert not cells and after_items == items
    assert after_texts[row11] == list(dock._row_values(window.document.object(11)))
    assert after_texts[row11] != texts[row11]
    assert all(after_texts[r] == texts[r] for r in range(len(texts)) if r != row11)
    window.controllers.objects.select(range(11, 61))
    items, texts = snapshot()
    assert window.controllers.objects.set_field("health", 10)
    app.processEvents()
    after_items, after_texts = snapshot()
    rows = {row_of(oid) for oid in range(11, 61)}
    assert not cells and after_items == items and table.item(100, 2) is retained
    assert all(after_texts[r] == list(dock._row_values(window.document.object(table.item(r, 0).data(Qt.UserRole))))
               for r in rows)
    assert all(after_texts[r] == texts[r] for r in range(len(texts)) if r not in rows)


def test_outliner_filter_preserves_selection_without_kernel(modern_objects, monkeypatch):
    from tededit import kernel
    window = modern_objects
    tab = outliner(window)
    window.controllers.objects.select([11, 12])
    with monkeypatch.context() as patched:
        patched.setattr(kernel, "_modules", lambda: pytest.fail("Filter called the kernel"))
        tab.search.setText("PROP_B")
        assert window.session.selection == (11, 12)
        tab.search.clear()
    assert window.session.selection == (11, 12)
    assert {i.data(Qt.UserRole) for i in tab.tree.selectionModel().selectedRows()} == {11, 12}


def test_history_tab_reads_once_per_commit(modern_objects, monkeypatch):
    from tededit import brushes
    from tededit.brushes import Brush

    window = modern_objects
    doc = window.document
    tab = history(window)
    reads = []
    entries = doc.history.entries

    def read_entries():
        reads.append(True)
        return entries()

    monkeypatch.setattr(doc.history, "entries", read_entries)

    def check_rows():
        undo, redo = entries()
        labels = undo + redo
        assert tab.entries.count() == len(labels) + 1
        assert [tab.entries.item(i).text().removeprefix("Current · ")
                for i in range(len(labels))] == list(reversed(labels))
        assert tab.entries.item(len(labels)).text().removeprefix("Current · ") == "Initial state"
        tab.refresh()

    doc.begin_stroke("Raise")
    try:
        for _ in range(10):
            brushes.raise_height(doc, Brush(radius=55, strength=25), (60, 40))
            assert reads == []
        assert doc.end_stroke()
    finally:
        if doc.history.stroke is not None:
            doc.history.cancel_stroke()
    check_rows()
    assert len(reads) == 1
    assert doc.history.labels == ("Raise",)
    assert window.session.undo("map")
    check_rows()
    assert len(reads) == 2
    assert window.session.redo("map")
    check_rows()
    assert len(reads) == 3


@pytest.mark.parametrize("kind", ["cinematic", "replay"])
def test_history_tab_filters_sequence_document_edits(modern_objects, monkeypatch, kind):
    from tededit.cinematic import CinematicDocument
    from tededit.replay import ReplayDocument

    window = modern_objects
    tab = history(window)
    cinematic = CinematicDocument.new()
    replay = ReplayDocument.new("map.ted")
    window.session.set_document("cinematic", cinematic)
    window.session.set_document("replay", replay)
    tab.document_selector.setCurrentIndex(tab.document_selector.findData(kind))
    reads = []
    history_entries = window.session.history_entries

    def read_entries(target):
        reads.append(target)
        return history_entries(target)

    monkeypatch.setattr(window.session, "history_entries", read_entries)
    window.document.rotate_object(11, 30)
    other = "replay" if kind == "cinematic" else "cinematic"
    if kind == "cinematic":
        replay.add_entry("Move", 5, 0, [])
    else:
        cinematic.add_key(0, 10)
    # Phase 4 M3: the last edited document is the target, and the tab follows
    # it, reading only the document it shows.
    assert reads == ["map", other]
    assert tab.document_selector.currentData() == other
    reads.clear()

    if kind == "cinematic":
        cinematic.add_key(0, 10)
    else:
        replay.add_entry("Move", 5, 0, [])
    assert reads == [kind]
    assert tab.entries.item(0).text() == "Current · Edit 1"
    assert window.session.undo(kind)
    assert reads == [kind] * 2
    assert tab.entries.item(0).text() == "Edit 1"
    assert window.session.redo(kind)
    tab.refresh()
    assert reads == [kind] * 3
    assert tab.entries.item(0).text() == "Current · Edit 1"


def test_history_tab_refreshes_at_cap_and_on_document_replacement(modern_objects):
    window = modern_objects
    doc = window.document
    tab = history(window)
    doc.history.max_entries = 1
    doc.set_object_fields([11], "health", 10)
    assert tab.entries.item(0).text() == "Current · Edit Initial Health"
    doc.rotate_object(11, 30)
    assert tab.entries.count() == 2
    assert tab.entries.item(0).text() == "Current · Rotate objects"

    replacement = object_map()
    replacement.begin_stroke("Replacement")
    replacement.rotate_object(11, 60)
    replacement.end_stroke()
    window.show_document(replacement)
    assert tab.entries.count() == 2
    assert tab.entries.item(0).text() == "Current · Replacement"


def test_hidden_chrome_does_no_work_on_edits(modern_objects, app, monkeypatch):
    from test_ui_interface_switch import switch
    from test_ui_modern_objects import count_calls
    from tededit.ui.object_editors import ObjectPropertiesEditor, TypePicker
    window = modern_objects
    shell = window.shell
    panel, browser = shell.right_panel, shell.browser
    panel.focus_details("objects")
    for tab in (panel.outliner, panel.history, panel.selection):
        panel.tabs.setCurrentWidget(tab)
    app.processEvents()
    assert switch(window, app, "legacy")[0]
    calls = []
    count_calls(monkeypatch, browser, "refresh_catalogue", calls)
    count_calls(monkeypatch, browser.model, "replace", calls)
    count_calls(monkeypatch, browser.model, "notify_rows", calls)
    count_calls(monkeypatch, panel.outliner, "rebuild", calls)
    count_calls(monkeypatch, panel.outliner, "update_object", calls)
    count_calls(monkeypatch, panel.outliner, "_set_visibility", calls)
    count_calls(monkeypatch, panel.selection.count, "setText", calls)
    count_calls(monkeypatch, window.session, "history_entries", calls)
    count_calls(monkeypatch, panel.history.entries, "clear", calls)
    # M4 embeds a visible Legacy editor; probe every editor currently hidden.
    editors: list[ObjectPropertiesEditor] = [
        editor for editor in shell.root.window().findChildren(ObjectPropertiesEditor)
        if not editor.isVisible()
    ]
    pickers = shell.root.window().findChildren(TypePicker)
    assert len(editors) >= 2 and pickers
    for editor in editors:
        count_calls(monkeypatch, editor, "configure", calls)
    for picker in pickers:
        count_calls(monkeypatch, picker.choice, "replace_choices", calls)
    controller = window.controllers.objects
    for value in range(10):
        controller.select([11 + value % 3])
        assert controller.set_field("health", 10 + value)
    app.processEvents()
    assert calls == []
    assert switch(window, app, "modern")[0]
    app.processEvents()
    assert panel.selection.count.text() == "1 object selected"
    assert window.document.field_values([11], "health") == pytest.approx(19)
    assert panel.selection.editor.editors["health"].value() == pytest.approx(19)


@pytest.mark.parametrize("attempt", range(TEARDOWN_ATTEMPTS))
def test_parked_faction_menu_is_quiet_during_teardown(
    modern_objects: MainWindow, app: QApplication, monkeypatch: pytest.MonkeyPatch, attempt: int,
) -> None:
    window: MainWindow = modern_objects
    menu: FactionMenu = window.interface_switcher.parked["legacy"].faction_menu
    window.controllers.view.set("faction_filter", frozenset({0}))
    rebuilds: list[list[tuple[int | None, str]]] = []

    def count_rebuild(entries: list[tuple[int | None, str]]) -> None:
        rebuilds.append(entries)

    monkeypatch.setattr(menu, "rebuild", count_rebuild)
    # make_window uses this same detach step immediately before deleteLater.
    window._detach_document()
    app.processEvents()
    assert rebuilds == [], f"Attempt {attempt}: parked menu rebuilt during document detach"
