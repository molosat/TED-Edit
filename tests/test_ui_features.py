"""Offscreen feature inspection, runtime gates and authoring gestures."""

import os
import math
from dataclasses import replace

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QSignalSpy, QTest

from tededit import features, kernel
from tededit.raster import grid_to_world
from tededit.document import MapDocument
from test_features import feature_map, settings_map, zone_geometry_map, auto_connect_map, build_auto_connect_map, fx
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
        if command in ("finish_track", "cancel_track"):
            assert not button.isEnabled()
            continue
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


def test_alt_feature_hit_keeps_existing_selection_without_camera_move(window, app, feature_map):
    from tededit.camera_math import same_pose
    doc, _ = feature_map
    window.show_document(doc)
    window.layers_dock.checkboxes["tracks"].setChecked(True)
    window.tools_dock.set_tool("Tracks")
    scene = window.view.grid_to_scene(5, 10)
    window.view.centerOn(scene); app.processEvents()
    before = window.controllers.camera.current()
    picked = QSignalSpy(window.view.feature_selected)
    QTest.mouseClick(window.view.viewport(), Qt.LeftButton, Qt.AltModifier, window.view.mapFromScene(scene))
    assert picked.count() == 1 and picked.at(0)[:2] == ["tracks", 0]
    assert same_pose(window.controllers.camera.current(), before)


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
    window.flush_chrome()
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
    window.flush_chrome()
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
    # Pass 30 tools follow the zone geometry wave (an earlier kernel change).
    geometry = {("zones", label) for label in ("Paint cells", "Erase cells", "Connect", "Set centre")}
    assert enabled == geometry | {("decals", label) for label in ("Place decal", "Place decal at view centre", "Move", "Delete decal", "Rotate", "Scale",
                                                       "Apply fields")} | {
        ("tracks", label) for label in ("New track", "Browse texture", "Set texture", "Add track", "Delete track", "Add point", "Move point", "Delete point",
                                        "Apply properties", "Apply point width", "Apply track width",
                                        "Apply river passability")} | {
        ("zones", label) for label in ("Mark All As User Defined", "Add zone", "Delete zone", "Add hint", "Apply hint value",
                                       "Apply parameters", "Remove hint", "Replace token", "Reset AI Hint Zones", "Reset connections", "Auto connect", "Generate zones")}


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
    assert doc.zones[0].hints[-1] == ("Chokepoint", 0.)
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


def prepare_zone_tool(window, app, doc, monkeypatch, flag, label):
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), flag, True)
    window.show_document(doc)
    window.features_dock.commands["zones"][label].click()
    app.processEvents()
    window.view.centerOn(window.view.grid_to_scene(1.5, 1.5))
    window.view.scale(4, 4)
    app.processEvents()


def zone_click(window, app, gx, gy):
    click = window.view.mapFromScene(window.view.grid_to_scene(gx, gy))
    QTest.mouseClick(window.view.viewport(), Qt.MouseButton.LeftButton, pos=click)
    app.processEvents()
    return window.view.mapToScene(click)


@pytest.mark.parametrize("label,mode", [("Paint cells", "paint_cells"), ("Erase cells", "erase_cells")])
def test_zone_drag_commits_one_command_on_release(window, app, zone_geometry_map, monkeypatch, label, mode):
    doc, raw = zone_geometry_map
    prepare_zone_tool(window, app, doc, monkeypatch, "ZONE_CELL_WRITES_VERIFIED", label)
    view, dock = window.view, window.features_dock
    dock.controls["zones"]["brush"].setCurrentText("Square")
    dock.controls["zones"]["cell_radius"].setValue(1)
    first = view.mapFromScene(view.grid_to_scene(.5, .5))
    last = view.mapFromScene(view.grid_to_scene(2.5, 2.5))
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=first)
    QTest.mouseMove(view.viewport(), last)
    assert doc.preview_bytes == raw and not doc.can_undo
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=last)
    assert len(doc.history.labels) == len(doc.pending_operations) == 1
    assert doc.pending_operations[0].command == mode
    assert view.zone_index == dock.selectors["zones"].currentIndex() == 0
    assert doc.zones[1].cells == ((0, 0, 1),)
    if mode == "paint_cells":
        assert (3, 3, 1) in doc.zones[0].cells
        assert all(cell[:2] != (0, 0) for cell in doc.zones[0].cells)
    else:
        assert doc.zones[0].cells == ()
    staged = doc.preview_bytes
    assert doc.save().written and MapDocument(doc.path).zones == doc.zones
    window.undo()
    assert doc.preview_bytes == raw and not doc.can_undo
    window.redo()
    assert doc.preview_bytes == staged


def test_zone_connect_click_toggles_only_selected_bit(window, app, zone_geometry_map, monkeypatch):
    doc, raw = zone_geometry_map
    prepare_zone_tool(window, app, doc, monkeypatch, "ZONE_CONNECTION_WRITES_VERIFIED", "Connect")
    combo = window.features_dock.controls["zones"]["connection_type"]
    assert [combo.itemText(i) for i in range(combo.count())] == list(features.connection_types().values())
    combo.setCurrentText("Shield")
    zone_click(window, app, .5, .5)  # Beta owns cell (0, 0).
    assert dict(doc.zones[0].connections)[5678] == 96
    assert dict(doc.zones[1].connections)[1234] == 98
    assert window.features_dock.selectors["zones"].currentIndex() == window.view.zone_index == 0
    assert combo.currentText() == "Shield"  # Refresh retains authoring settings.
    assert doc.save().written and MapDocument(doc.path).zones == doc.zones
    zone_click(window, app, .5, .5)
    assert dict(doc.zones[0].connections)[5678] == 32
    assert dict(doc.zones[1].connections)[1234] == 34
    assert len(doc.history.labels) == 2
    assert doc.save().written and MapDocument(doc.path).zones == doc.zones
    assert doc.undo() and dict(doc.zones[0].connections)[5678] == 96
    assert doc.undo() and doc.preview_bytes == raw


def test_zone_set_centre_uses_ground_height(window, app, zone_geometry_map, monkeypatch):
    doc, raw = zone_geometry_map
    doc.heights[:] = 256  # Stored height units: 256 * 25/512 = 12.5 world units.
    prepare_zone_tool(window, app, doc, monkeypatch, "ZONE_CENTRE_WRITES_VERIFIED", "Set centre")
    original_cells = doc.zones[0].cells
    clicked = zone_click(window, app, 2.25, 1.25)
    x, y = grid_to_world(clicked.x(), -clicked.y())
    assert doc.zones[0].centre == pytest.approx(kernel.object_position(doc.tree, doc.heights, x, y, 0.))
    assert doc.zones[0].centre[2] == 12.5 and doc.zones[0].cells == original_cells
    assert len(doc.history.labels) == 1
    # The height setup is deliberately outside history; check the centre command's bytes.
    assert doc.undo() and doc.preview_bytes == raw


def test_zone_modes_mutually_exclusive_and_runtime_disabled_tooltips(window, zone_geometry_map, monkeypatch):
    doc, raw = zone_geometry_map
    edit = kernel.import_kernel_module("ted_edit")
    rows = [("Paint cells", "ZONE_CELL_WRITES_VERIFIED"), ("Erase cells", "ZONE_CELL_WRITES_VERIFIED"),
            ("Connect", "ZONE_CONNECTION_WRITES_VERIFIED"), ("Set centre", "ZONE_CENTRE_WRITES_VERIFIED")]
    for _, flag in rows:
        monkeypatch.setattr(edit, flag, False)
    window.show_document(doc)
    dock = window.features_dock
    for label, flag in rows:
        button = dock.commands["zones"][label]
        assert not button.isEnabled() and f"{flag} is False" in button.toolTip()
    for _, flag in rows:
        monkeypatch.setattr(edit, flag, True)
    dock.configure(doc.to_model())
    for label, _ in rows:
        dock.commands["zones"][label].click()
        assert [name for name, _ in rows if dock.commands["zones"][name].isChecked()] == [label]
        assert window.view.zone_mode == dock.BUTTONS["zones"][label]
    radius = dock.controls["zones"]["cell_radius"]
    assert (radius.minimum(), radius.maximum()) == (0, 10)
    window.tools_dock.set_tool("Select")
    assert not window.view.zone_mode and not any(dock.commands["zones"][name].isChecked() for name, _ in rows)
    window._feature_command("zones", "paint_cells")
    assert window.view.zone_mode == "paint_cells"
    assert doc.preview_bytes == raw and not doc.can_undo


@pytest.mark.parametrize("label,flag", [("Paint cells", "ZONE_CELL_WRITES_VERIFIED"),
    ("Erase cells", "ZONE_CELL_WRITES_VERIFIED"), ("Connect", "ZONE_CONNECTION_WRITES_VERIFIED"),
    ("Set centre", "ZONE_CENTRE_WRITES_VERIFIED")])
def test_zone_gesture_refusal_preserves_history_and_reports_status(window, app, zone_geometry_map, monkeypatch, label, flag):
    doc, raw = zone_geometry_map
    prepare_zone_tool(window, app, doc, monkeypatch, flag, label)
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), flag, False)
    zone_click(window, app, .5, .5)
    assert flag in window.statusBar().currentMessage()
    assert doc.preview_bytes == raw and not doc.can_undo and not doc.dirty


def test_zone_cells_select_colour_highlight_and_bounded_overlay_items(window, app, feature_map):
    doc, _ = feature_map
    model = doc.to_model()
    zone = replace(doc.zones[0], cells=((1, 2, 1),), colour=(.2, .4, .6, 1.))
    model = replace(model, zones=(zone,))
    window.show_model(model)
    view = window.view
    small_count = len(view.feature_items["zones"])
    cell_item = next(item for item in view.feature_items["zones"] if item.data(3) == "cells")
    rect = cell_item.path().boundingRect()
    assert (rect.x(), rect.y(), rect.width(), rect.height()) == (1, -3, 1, 1)
    assert cell_item.brush().color().redF() == pytest.approx(.2, abs=.001)
    before = cell_item.brush().color()
    view.select_feature("zones", 0, center=False)
    assert cell_item.brush().color() != before
    model = replace(model, zones=(replace(zone, cells=tuple((x, y, 1) for y in range(200) for x in range(250))),))
    view.sync_features(model)
    assert len(view.feature_items["zones"]) == small_count <= 3
    view.set_features_visible("zones", True, 1.)
    view.object_tool = "AI Zones"
    view.centerOn(view.grid_to_scene(1.5, 2.5))
    spy = QSignalSpy(view.feature_selected)
    zone_click(window, app, 1.5, 2.5)
    assert spy.count() == 1 and spy.at(0) == ["zones", 0, -1]


def test_zone_connections_draw_between_kernel_centres(window, zone_geometry_map):
    doc, _ = zone_geometry_map
    window.show_document(doc)
    item = next(item for item in window.view.feature_items["zones"] if item.data(3) == "connections")
    path = item.path()
    first, last = path.elementAt(0), path.elementAt(1)
    assert (first.x, first.y) == pytest.approx((.0625, .125))
    assert (last.x, last.y) == pytest.approx((.5, -.5))


@pytest.mark.parametrize("label,command,flag", [
    ("Reset connections", "reset_connections", "ZONE_RESET_WRITES_VERIFIED"),
    ("Auto connect", "auto_connect", "ZONE_AUTO_CONNECT_WRITES_VERIFIED")])
def test_whole_map_zone_button_gates(window, zone_geometry_map, monkeypatch, label, command, flag):
    doc, raw = zone_geometry_map
    window.show_document(doc)
    dock = window.features_dock
    button = dock.commands["zones"][label]
    assert button.isEnabled() and not button.isCheckable() and button.toolTip() == label   # A15: the command's own tooltip
    dock.selectors["zones"].setCurrentIndex(-1)
    assert button.isEnabled()  # Whole-map command needs no selected zone.
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), flag, False)
    dock.configure(doc.to_model())
    assert not button.isEnabled() and features.capability("zones", doc.kind, command).reason == button.toolTip()
    window._feature_command("zones", command)
    assert flag in window.statusBar().currentMessage()
    assert doc.preview_bytes == raw and not doc.can_undo
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), flag, True)
    dock.configure(replace(doc.to_model(), zones=()))
    assert not button.isEnabled()


def test_reset_connections_clears_overlay_in_one_undo_step(window, zone_geometry_map):
    doc, raw = zone_geometry_map
    window.show_document(doc)
    window.tools_dock.set_tool("AI Zones")
    dock = window.features_dock
    dock.select("zones", 1)
    original = doc.zones
    assert any(item.data(3) == "connections" for item in window.view.feature_items["zones"])
    dock.commands["zones"]["Reset connections"].click()
    assert doc.zones == tuple(replace(zone, connections=()) for zone in original)
    assert len(doc.history.labels) == len(doc.pending_operations) == 1
    assert dock.selectors["zones"].currentIndex() == 1
    assert window.view.zone_index == 1
    assert not any(item.data(3) == "connections" for item in window.view.feature_items["zones"])
    assert doc.undo() and doc.zones == original and doc.preview_bytes == raw
    assert dock.selectors["zones"].currentIndex() == 1
    assert any(item.data(3) == "connections" for item in window.view.feature_items["zones"])
    assert not doc.can_undo


def test_auto_connect_button_updates_connections_in_one_undo_step(window, auto_connect_map):
    doc, raw = auto_connect_map
    window.show_document(doc)
    window.tools_dock.set_tool("AI Zones")
    dock = window.features_dock
    dock.select("zones", 1)
    original = doc.zones
    dock.commands["zones"]["Auto connect"].click()
    changed = (replace(original[0], connections=((5678, 34),)),
               replace(original[1], connections=((1234, 128),)))
    assert doc.zones == changed
    assert len(doc.history.labels) == len(doc.pending_operations) == 1
    assert dock.selectors["zones"].currentIndex() == window.view.zone_index == 1
    assert any(item.data(3) == "connections" for item in window.view.feature_items["zones"])
    dock.commands["zones"]["Auto connect"].click()
    assert len(doc.history.labels) == 1
    assert doc.undo() and doc.zones == original and doc.preview_bytes == raw
    assert doc.redo() and doc.zones == changed


@pytest.mark.parametrize("fault,reason", [("zero_code", "code 0"), ("empty_window", "window")])
def test_auto_connect_kernel_refusal_shows_status(window, zone_geometry_map, fault, reason):
    doc, raw = build_auto_connect_map(zone_geometry_map, **{fault: True})
    window.show_document(doc)
    doc.set_zone_parameters(0, name="Renamed")
    assert doc.undo()
    before = doc._object_snapshot(), doc.history.labels, doc.can_redo
    window.features_dock.commands["zones"]["Auto connect"].click()
    assert reason in window.statusBar().currentMessage()
    assert (doc._object_snapshot(), doc.history.labels, doc.can_redo) == before
    assert doc.preview_bytes == raw and not doc.dirty
    assert not doc.can_undo


@pytest.mark.parametrize("preserve", [True, False])
def test_generate_button_zero_zones_and_warning(window, feature_map, monkeypatch, preserve):
    from PySide6.QtWidgets import QMessageBox
    doc, raw = feature_map
    window.show_document(doc)
    dock = window.features_dock
    checkbox = dock.controls["zones"]["preserve"]
    assert checkbox.isChecked()
    dock.configure(replace(doc.to_model(), zones=()), editable_land=True)
    button = dock.commands["zones"]["Generate zones"]
    assert button.isEnabled() and checkbox.isEnabled() and not button.isCheckable()
    checkbox.setChecked(preserve)
    calls, warnings = [], []
    edit = kernel.import_kernel_module("ted_edit")
    def apply(before, ops, kind):
        calls.append(ops)
        return before, [edit.OpResult("GenerateZones", "applied", guards=("divide-by-zero", "invalid-neighbour"))]
    monkeypatch.setattr(edit, "apply_edits", apply)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    button.click()
    assert calls == [[edit.DeleteZone(1234)], [edit.GenerateZones(preserve=preserve, strict=False)]]
    assert f"{len(doc.zones)} zones" in window.statusBar().currentMessage()
    assert len(warnings) == 1
    assert all(text in warnings[0] for text in ("Petroglyph", "would crash", "divide-by-zero", "invalid-neighbour", "safe fallbacks"))
    assert doc.preview_bytes == raw and not doc.can_undo
    monkeypatch.setattr(edit, "ZONE_GENERATE_WRITES_VERIFIED", False)
    dock.configure(doc.to_model(), editable_land=True)
    assert not button.isEnabled() and not checkbox.isEnabled()
    assert "ZONE_GENERATE_WRITES_VERIFIED" in button.toolTip()
    monkeypatch.setattr(edit, "ZONE_GENERATE_WRITES_VERIFIED", True)
    dock.configure(replace(doc.to_model(), kind="space"), editable_land=True)
    assert not button.isEnabled()
    dock.editable_land = False
    dock._gates("zones")
    assert not button.isEnabled()


@pytest.mark.parametrize("refusal", ["generate", "write"])
def test_generate_refusal_shows_status(window, feature_map, monkeypatch, refusal):
    doc, raw = feature_map
    window.show_document(doc)
    doc.set_zone_parameters(0, name="Renamed")
    assert doc.undo()
    snapshot = doc._object_snapshot(), doc.history.labels, doc.can_redo
    def apply(*args, **kwargs):
        if refusal == "generate":
            cls = kernel.import_kernel_module("ted_zone_generate").ZoneGenerateRefusal
            raise cls("invalid-neighbour", "invalid neighbour fixture")
        raise kernel.WriteRefusal("generate-refused", "write fixture refused")
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), "apply_edits", apply)
    window.features_dock.commands["zones"]["Generate zones"].click()
    assert "Feature edit refused" in window.statusBar().currentMessage()
    assert ("invalid neighbour fixture" if refusal == "generate" else "write fixture refused") in window.statusBar().currentMessage()
    assert (doc._object_snapshot(), doc.history.labels, doc.can_redo) == snapshot
    assert doc.preview_bytes == raw and not doc.dirty
