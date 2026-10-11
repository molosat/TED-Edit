"""Offscreen feature inspection, runtime gates and authoring gestures."""

import os
import math

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QSignalSpy, QTest

from tededit import features, kernel
from tededit.raster import grid_to_world
from tededit.document import MapDocument
from test_features import feature_map, settings_map, fx
from test_ui_editor import app, window


@pytest.mark.parametrize("tool,family,position", [
    ("Decals", "decals", (1, 2)), ("Tracks", "tracks", (5, 10)),
    ("AI Zones", "zones", (.0625, -.125))])
def test_each_tool_selects_overlay_and_gates_authoring(window, app, feature_map, tool, family, position):
    doc, raw = feature_map
    window.show_document(doc)
    window.layers_dock.checkboxes[family].setChecked(True)
    window.tools_dock.set_tool(tool)
    app.processEvents()
    assert window.view._brush is None
    assert window.features_dock.tabs.currentIndex() == tuple(features.TOOLS).index(tool)
    assert window.tools_dock.buttons[tool].isEnabled()
    dock = window.features_dock
    for label, button in dock.commands[family].items():
        command = dock.BUTTONS[family][label]
        gate = features.capability(family, doc.kind, command)
        assert button.isEnabled() == gate.enabled
        if not gate.enabled:
            assert gate.reason == button.toolTip()
    scene = window.view.grid_to_scene(*position)
    window.view.centerOn(scene)
    app.processEvents()
    click = window.view.mapFromScene(scene)
    picked = QSignalSpy(window.view.feature_selected)
    QTest.mouseClick(window.view.viewport(), Qt.MouseButton.LeftButton, pos=click)
    assert picked.count() == 1 and picked.at(0)[:2] == [family, 0]
    assert window.features_dock.selectors[family].currentIndex() == 0
    assert not window.delete_action.isEnabled() and not window.rotate_action.isEnabled()
    assert doc.preview_bytes == raw and not doc.can_undo and not doc.dirty
    window.layers_dock.sliders[family].setValue(42)
    assert all(item.isVisible() and item.opacity() == .42 for item in window.view.feature_items[family])
    window.layers_dock.checkboxes[family].setChecked(False)
    assert all(not item.isVisible() for item in window.view.feature_items[family])


def test_oriented_rectangles_track_points_and_centres_use_y_up(window, feature_map):
    doc, _ = feature_map
    window.show_document(doc)
    decal = window.view.feature_items["decals"][0]
    assert decal.pos().x() == 1 and decal.pos().y() == -2
    assert decal.rotation() == pytest.approx(-45.)
    assert decal.boundingRect().width() > 0
    points = [item for item in window.view.feature_items["tracks"] if item.data(2)[2] >= 0]
    assert len(points) == 3
    assert [(p.pos().x(), p.pos().y()) for p in points] == [(5, -10), (6, -12), (-2.5, -15)]
    zone = window.view.feature_items["zones"][0]
    assert zone.pos().x() == .0625 and zone.pos().y() == .125


def test_dock_reads_all_properties_and_current_point(window, feature_map):
    doc, _ = feature_map
    window.show_document(doc)
    dock = window.features_dock
    assert dock.controls["decals"]["angle"].value() == pytest.approx(45.)
    assert dock.controls["decals"]["column"].maximum() == 3
    assert dock.controls["decals"]["row"].maximum() == 3
    assert dock.controls["tracks"]["segment_width"].value() == 50
    dock.point_selector.setCurrentIndex(1)
    assert dock.controls["tracks"]["point_width"].value() == 44
    assert dock.controls["tracks"]["track_width"].value() == 44
    assert "120.0" in dock.controls["tracks"]["point_position"].text()
    assert dock.controls["zones"]["name"].text() == "Alpha"
    assert dock.hints.rowCount() == 2
    dock.hints.setCurrentCell(1, 0)
    assert dock.controls["zones"]["token"].currentText() == "Retreat"
    assert dock.controls["zones"]["value"].value() == 4
    assert [dock.controls["zones"]["token"].itemText(i) for i in range(6)] == list(features.HINT_TOKENS)


def test_space_map_disables_tools_and_commands(window, app):
    doc = MapDocument.from_bytes(fx.space_map(), "space.ted")
    window.show_document(doc)
    app.processEvents()
    for tool, family in features.TOOLS.items():
        assert not window.tools_dock.buttons[tool].isEnabled()
        assert "space-map kernel evidence" in window.tools_dock.buttons[tool].toolTip()
        for command in window.features_dock.commands[family].values():
            assert not command.isEnabled() and command.toolTip()


def test_switching_documents_clears_overlays_and_lists(window, feature_map):
    doc, _ = feature_map
    window.show_document(doc)
    assert all(window.view.feature_items.values())
    window.show_document(MapDocument.from_bytes(fx.space_map(), "space.ted"))
    assert all(not items for items in window.view.feature_items.values())
    assert all(selector.count() == 0 for selector in window.features_dock.selectors.values())
    assert window.features_dock.hints.rowCount() == 0


def test_browse_tool_cannot_delete_previous_object_selection(window, feature_map):
    doc, raw = feature_map
    window.show_document(doc)
    window._set_selection({11})
    assert window.delete_action.isEnabled()
    window.tools_dock.set_tool("Tracks")
    window.delete_selected()
    window.rotate_selected()
    window.duplicate_selected()
    assert doc.preview_bytes == raw and doc.objects[0].objectid == 11


@pytest.mark.parametrize("family", features.FAMILIES)
def test_dock_activation_clears_prior_objects_and_activates_inspection(window, feature_map, family):
    doc, raw = feature_map
    window.show_document(doc)
    window._set_selection({11})
    assert window.delete_action.isEnabled()
    window.features_dock.selectors[family].activated.emit(0)
    assert not doc.selection and not window.view.selected_ids()
    assert window.tools_dock.tool == next(name for name, value in features.TOOLS.items() if value == family)
    if family != "decals":
        window.delete_selected()
    assert doc.preview_bytes == raw and not doc.can_undo


def test_hint_table_click_clears_prior_objects(window, feature_map):
    doc, raw = feature_map
    window.show_document(doc)
    window._set_selection({11})
    window.features_dock.hints.cellClicked.emit(0, 0)
    assert window.tools_dock.tool == "AI Zones" and not doc.selection
    window.delete_selected()
    assert doc.preview_bytes == raw


def test_partial_read_error_is_displayed_without_hiding_good_overlays(window, feature_map):
    doc, raw = feature_map
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    tree.find_all((("c", 1), ("c", 0x101), ("c", 6)))[0].body = fmt.RawBody(b"bad")
    window.show_document(MapDocument.from_bytes(tree.to_bytes(), "bad.ted"))
    assert not window.layers_dock.checkboxes["decals"].isEnabled()
    assert "ValueError" in window.features_dock.notices["decals"].text()
    assert window.view.feature_items["tracks"] and window.view.feature_items["zones"]


def test_current_enabled_commands(window, feature_map):
    doc, _ = feature_map
    window.show_document(doc)
    enabled = {(family, label) for family, commands in window.features_dock.commands.items()
               for label, button in commands.items() if button.isEnabled()}
    assert enabled == {("decals", label) for label in ("Place decal", "Move", "Delete decal", "Rotate", "Scale",
                                                       "Apply fields")} | {
        ("tracks", label) for label in ("Add track", "Delete track", "Add point", "Move point", "Delete point",
                                        "Apply properties", "Apply point width", "Apply track width")} | {
        ("zones", label) for label in ("Add zone", "Delete zone", "Add hint", "Apply hint value",
                                       "Apply parameters", "Remove hint", "Replace token")}


def test_decal_click_drag_delete_and_history(window, app, feature_map):
    doc, raw = feature_map
    window.show_document(doc)
    dock = window.features_dock
    c = dock.controls["decals"]
    c["angle"].setValue(30)
    c["scale_x"].setValue(24)
    c["scale_y"].setValue(12)
    c["render_mode"].setCurrentIndex(4)
    c["column"].setValue(99)
    c["row"].setValue(-10)
    dock.commands["decals"]["Place decal"].click()
    app.processEvents()
    scene = window.view.grid_to_scene(10, 10)
    window.view.centerOn(scene)
    click = window.view.mapFromScene(scene)
    QTest.mouseClick(window.view.viewport(), Qt.MouseButton.LeftButton, pos=click)
    app.processEvents()
    assert len(doc.decals) == 2
    added = doc.decals[-1]
    assert added.angle == pytest.approx(math.pi/6) and added.scale == (24, 12)
    assert added.render_mode == 4 and added.picker == (3, 0)
    assert len(doc.history.labels) == 1
    placed = doc.preview_bytes
    # Select the new record to end explicit placement, then drag with an offset.
    dock.selectors["decals"].activated.emit(1)
    app.processEvents()
    start = window.view.mapFromScene(window.view.grid_to_scene(*(v/20 for v in added.position[:2])))
    end = start + window.view.mapFromScene(2, -1) - window.view.mapFromScene(0, 0)
    QTest.mousePress(window.view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(window.view.viewport(), end)
    QTest.mouseRelease(window.view.viewport(), Qt.MouseButton.LeftButton, pos=end)
    app.processEvents()
    assert doc.decals[-1].position != added.position and len(doc.history.labels) == 2
    moved = doc.preview_bytes
    assert doc.save().written
    assert MapDocument(doc.path).decals == doc.decals
    assert doc.undo() and doc.preview_bytes == placed
    assert doc.redo() and doc.preview_bytes == moved
    assert window.delete_decal_action.isEnabled()
    window.view.setFocus()
    QTest.keyClick(window.view, Qt.Key.Key_Delete)
    app.processEvents()
    assert len(doc.decals) == 1 and doc.can_undo
    assert doc.undo() and doc.preview_bytes == moved
    assert doc.undo() and doc.undo() and doc.preview_bytes == raw


def test_hint_add_and_value_buttons(window, feature_map):
    doc, raw = feature_map
    window.show_document(doc)
    dock = window.features_dock
    c = dock.controls["zones"]
    c["token"].setCurrentText("Chokepoint")
    c["value"].setValue(7.25)
    dock.commands["zones"]["Add hint"].click()
    assert doc.zones[0].hints[-1] == ("Chokepoint", 7.25)
    dock.hints.setCurrentCell(2, 0)
    c["value"].setValue(3.5)
    dock.commands["zones"]["Apply hint value"].click()
    assert doc.zones[0].hints[-1] == ("Chokepoint", 3.5)
    assert doc.save().written and MapDocument(doc.path).zones == doc.zones
    assert doc.undo() and doc.undo() and doc.preview_bytes == raw


UI_FUTURE = [
    ("DECAL_WRITES_VERIFIED", "decals", "Rotate"),
    ("DECAL_WRITES_VERIFIED", "decals", "Scale"),
    ("DECAL_WRITES_VERIFIED", "decals", "Apply fields"),
    *[("TRACK_MEMBERSHIP_WRITES_VERIFIED", "tracks", label) for label in ("Add track", "Delete track")],
    *[("TRACK_WRITES_VERIFIED", "tracks", label) for label in (
        "Add point", "Move point", "Delete point", "Apply properties",
        "Apply point width", "Apply track width")],
    ("HINT_ZONE_NAME_WRITES_VERIFIED", "zones", "Apply parameters"),
    ("HINT_ZONE_REMOVE_VERIFIED", "zones", "Remove hint"),
    ("HINT_ZONE_TOKEN_WRITES_VERIFIED", "zones", "Replace token"),
    ("ZONE_MEMBERSHIP_WRITES_VERIFIED", "zones", "Add zone"),
    ("ZONE_MEMBERSHIP_WRITES_VERIFIED", "zones", "Delete zone"),
]


@pytest.mark.parametrize("flag,family,label", UI_FUTURE)
def test_future_flag_enables_ui_command_end_to_end(window, feature_map, monkeypatch, flag, family, label):
    doc, raw = feature_map
    # Flags flip True as evidence lands; start from False so the test proves the enable path either way.
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), flag, False)
    window.show_document(doc)
    dock = window.features_dock
    button = dock.commands[family][label]
    assert not button.isEnabled() and flag in button.toolTip()
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), flag, True)
    # A normal dock refresh re-reads the kernel flag; no cached authorization.
    dock.configure(doc.to_model())
    assert button.isEnabled()
    c = dock.controls[family]
    if family == "decals":
        c["angle"].setValue(30)
        c["scale_x"].setValue(22)
        c["intensity"].setValue(.5)
    elif family == "tracks":
        c["point_position"].setText("(25, 35, 0)")
        c["point_width"].setValue(99)
        c["track_width"].setValue(88)
        c["opacity"].setValue(.5)
    else:
        c["name"].setText("Beta")
        c["token"].setCurrentText("High_Ground")
    button.click()
    assert doc.preview_bytes != raw, window.statusBar().currentMessage()
    staged = doc.preview_bytes
    assert doc.save().written
    reloaded = MapDocument(doc.path)
    assert (reloaded.decals, reloaded.tracks, reloaded.zones) == (doc.decals, doc.tracks, doc.zones)
    assert doc.undo() and doc.preview_bytes == raw
    assert doc.redo() and doc.preview_bytes == staged


def test_kernel_picker_refusal_is_shown_in_status_bar(window, feature_map, monkeypatch):
    doc, raw = feature_map
    window.show_document(doc)
    edit = kernel.import_kernel_module("ted_edit")
    def refuse(*args, **kwargs):
        raise edit.ConstraintViolation("picker must be a cell in the evidenced 4x4 atlas (0..3)")
    monkeypatch.setattr(edit, "apply_edits", refuse)
    window._place_decal(5, 5)
    assert "picker" in window.statusBar().currentMessage()
    assert "ConstraintViolation" in window.statusBar().currentMessage()
    assert doc.preview_bytes == raw and not doc.can_undo and not doc.dirty


def test_add_zone_uses_viewport_centre_and_editor_default_name(window, feature_map):
    doc, raw = feature_map
    window.show_document(doc)
    window.view.centerOn(window.view.grid_to_scene(20, 30))
    point = window.view.mapToScene(window.view.viewport().rect().center())
    x, y = grid_to_world(point.x(), -point.y())
    window.features_dock.commands["zones"]["Add zone"].click()
    zone = doc.zones[-1]
    assert len(doc.zones) == 2 and zone.name == "New Zone 2" and zone.hints == ()
    assert zone.centre == pytest.approx(kernel.object_position(doc.tree, doc.heights, x, y, 0.))
    assert window.features_dock.selectors["zones"].currentIndex() == 1
    assert doc.save().written and MapDocument(doc.path).zones == doc.zones
    assert doc.undo() and doc.preview_bytes == raw
