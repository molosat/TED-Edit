"""Offscreen direct manipulation and object dock synchronization."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6", reason="Offscreen UI tests require PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest

from tededit import kernel, templates
from tededit.ui.main_window import MainWindow

try:
    kernel.locate_kernel()
except kernel.KernelNotFound as exc:
    pytest.skip(str(exc), allow_module_level=True)

from test_objects import NAMES, object_map, space_map, template_index_path
from test_ui_editor import app, window


def show_objects(window, app, object_map):
    doc, _ = object_map
    window.show_document(doc)
    window.set_type_names(NAMES)
    window.tools_dock.set_tool("Select")
    app.processEvents()
    window.view.fit()
    return doc


def click(window, gx, gy, modifiers=Qt.KeyboardModifier.NoModifier):
    point = window.view.mapFromScene(window.view.grid_to_scene(gx, gy))
    QTest.mouseClick(window.view.viewport(), Qt.MouseButton.LeftButton, modifiers, point)
    window.flush_chrome()     # the event-loop turn after a real click (RT2 coalesced chrome)


def selected_rows(window):
    return {index.row() for index in window.objects_dock.table.selectionModel().selectedRows()}


def test_selection_sync_shift_add_and_clear(window, app, object_map):
    doc = show_objects(window, app, object_map)
    click(window, 1, 1)
    assert doc.selection == {11} and selected_rows(window) == {0}
    assert window.properties_dock.objectid == 11
    assert window.properties_dock.type_name.text() == "PROP_A"
    assert window.properties_dock.x.isEnabled()
    assert window.properties_dock.z.isReadOnly() and not window.properties_dock.z.isEnabled()
    click(window, 4, 4, Qt.KeyboardModifier.ShiftModifier)
    assert doc.selection == {11, 12} and selected_rows(window) == {0, 1}
    assert window.view.selected_ids() == {11, 12}
    assert window.properties_dock.objectid is None
    table = window.objects_dock.table
    QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton,
                    pos=table.visualRect(table.model().index(1, 0)).center())
    assert doc.selection == {12} and window.view.selected_ids() == {12}
    assert window.properties_dock.team.text() == "Yes"
    click(window, 6, 6)
    assert not doc.selection and not selected_rows(window)
    assert not window.delete_action.isEnabled()


def test_nearest_marker_pixel_tolerance_and_hover(window, app, object_map):
    doc = show_objects(window, app, object_map)
    marker = window.view.markers[0]
    assert "PROP_A" in marker.toolTip()
    point = window.view.mapFromScene(marker.pos())
    QTest.mouseClick(window.view.viewport(), Qt.MouseButton.LeftButton, pos=point+QPoint(6, 0))
    assert doc.selection == {11}
    QTest.mouseClick(window.view.viewport(), Qt.MouseButton.LeftButton, pos=point+QPoint(18, 0))
    assert not doc.selection


@pytest.mark.parametrize("keep_z", [False, True])
def test_select_drag_moves_one_stroke_and_alt(window, app, object_map, keep_z):
    doc = show_objects(window, app, object_map)
    first = window.view.mapFromScene(window.view.grid_to_scene(1, 1))
    end = window.view.mapFromScene(window.view.grid_to_scene(2, 3))
    modifiers = Qt.KeyboardModifier.AltModifier if keep_z else Qt.KeyboardModifier.NoModifier
    initial = doc.objects
    camera_before = window.controllers.camera.current()
    QTest.mousePress(window.view.viewport(), Qt.MouseButton.LeftButton, modifiers, first)
    event = QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(end), QPointF(end),
                        Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, modifiers)
    app.sendEvent(window.view.viewport(), event)
    QTest.mouseRelease(window.view.viewport(), Qt.MouseButton.LeftButton, modifiers, end)
    window.flush_chrome()
    assert doc.history.labels == ("Move objects",)
    obj = doc.object(11)
    assert obj.position[:2] == pytest.approx((40, 60), abs=1.5)
    assert obj.position[2] == pytest.approx(75 if keep_z else obj.position[0]/20*25+obj.position[1]/20*50)
    assert doc.selection == {11} and window.view.selected_ids() == {11}
    assert window.properties_dock.x.value() == pytest.approx(obj.position[0], abs=1e-3)
    assert float(window.objects_dock.table.item(0, 2).text()) == pytest.approx(obj.position[0], abs=1e-3)
    QTest.keyClick(window.view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert doc.objects == initial
    window.flush_chrome()
    QTest.keyClick(window.view, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    assert doc.object(11) == obj
    from tededit.camera_math import same_pose
    assert same_pose(window.controllers.camera.current(), camera_before)


# E11 under every tool but the height, texture and passability families,
# where Alt+middle-click centres instead (P8-D10 a; Alt+click picks there).
@pytest.mark.parametrize("tool, button", [("Raise", Qt.MiddleButton), ("Place", Qt.LeftButton),
                                          ("Select", Qt.LeftButton)])
def test_legacy_alt_click_centres_3d(window, app, object_map, tool, button):
    from tededit.camera_math import same_pose
    from tededit.terrain import sample_height
    doc = show_objects(window, app, object_map)
    window.controllers.session_controller.set("tool", tool)
    window.view.fit()
    first = window.view.mapFromScene(window.view.grid_to_scene(6, 6))
    end = first+QPoint(5, 5)
    world = window.view._event_grid(QMouseEvent(QMouseEvent.Type.MouseButtonPress,
        QPointF(first), QPointF(first), button, button, Qt.AltModifier))
    x, y = world.x()*20, world.y()*20
    initial = (doc.preview_bytes, doc.heights.copy(), doc.layers.copy(), doc.objects, doc.dirty, doc.history.labels)
    QTest.mousePress(window.view.viewport(), button, Qt.AltModifier, first)
    app.sendEvent(window.view.viewport(), QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(end), QPointF(end),
        Qt.NoButton, button, Qt.AltModifier))
    QTest.mouseRelease(window.view.viewport(), button, Qt.AltModifier, end)
    assert window.controllers.camera.current().target == pytest.approx((x, y, sample_height(doc.to_model().heights, x, y)))
    assert doc.preview_bytes == initial[0] and np.array_equal(doc.heights, initial[1])
    assert np.array_equal(doc.layers, initial[2]) and doc.objects == initial[3]
    assert (doc.dirty, doc.history.labels) == initial[4:]


@pytest.mark.parametrize("boundary", ["release", "tool-change", "switch", "save", "rollback"])
@pytest.mark.parametrize("keep_z", [False, True])
def test_legacy_object_drag_finalizes_on_every_boundary(window, app, object_map, tmp_path, boundary, keep_z):
    from tededit.document import MapDocument
    from test_ui_interface_switch import switch
    doc = show_objects(window, app, object_map)
    first = window.view.mapFromScene(window.view.grid_to_scene(1, 1))
    end = window.view.mapFromScene(window.view.grid_to_scene(2, 3))
    mods = Qt.AltModifier if keep_z else Qt.NoModifier
    initial = doc.objects
    QTest.mousePress(window.view.viewport(), Qt.LeftButton, mods, first)
    app.sendEvent(window.view.viewport(), QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(end), QPointF(end),
                  Qt.NoButton, Qt.LeftButton, mods))
    h = window.controllers
    assert doc.history.stroke is None and not h.strokes.active
    assert h.objects._drag_pending is not None
    if boundary == "release":
        QTest.mouseRelease(window.view.viewport(), Qt.LeftButton, mods, end)
    elif boundary == "tool-change":
        h.session_controller.set("tool", "Raise")
    elif boundary in ("switch", "rollback"):
        if boundary == "rollback":
            window.interface_switcher.faults["initialization"] = "injected failure"
        # Native 3D readiness is M2; offscreen rollback still finalizes first.
        switch(window, app, "modern")
    else:
        assert window.save_map(path=tmp_path / "drag.ted")
        assert MapDocument(tmp_path / "drag.ted").objects == doc.objects
    assert doc.history.stroke is None and doc.history.labels == ("Move objects",)
    moved = doc.objects
    assert doc.object(11).position[:2] == pytest.approx((40, 60), abs=1.5)
    assert not window.view._object_drag and h.objects._drag_origin is None
    QTest.mouseRelease(window.view.viewport(), Qt.LeftButton, mods, end)
    h.end_stroke(); assert doc.history.labels == ("Move objects",)
    assert doc.undo() and doc.objects == initial
    assert doc.redo() and doc.objects == moved


def test_properties_rotation_shortcut_wheel_delete(window, app, object_map, monkeypatch):
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    doc = show_objects(window, app, object_map)
    click(window, 1, 1)
    properties = window.properties_dock
    properties.x.setValue(30)
    properties.y.setValue(50)
    properties.x.editingFinished.emit()
    assert doc.object(11).position == pytest.approx((30, 50, 162.5))
    properties.heading.setValue(80)
    properties.heading.editingFinished.emit()
    assert doc.object(11).rotation == (3, 4, 80)
    QTest.keyClick(window.view, Qt.Key.Key_R)
    assert doc.object(11).rotation[2] == 95
    scale = window.view.transform().m11()
    event = QWheelEvent(QPointF(50, 50), QPointF(50, 50), QPoint(), QPoint(0, 120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.ShiftModifier,
                        Qt.ScrollPhase.NoScrollPhase, False)
    app.sendEvent(window.view.viewport(), event)
    assert window.view.transform().m11() == scale
    assert doc.object(11).rotation == (3, 4, 95)  # Shift+wheel no longer rotates (O1).
    window.tools_dock.set_tool("Place")
    picker = window.placement_dock.types
    picker.setCurrentIndex(0)
    before = picker.currentData()
    assert before is not None and picker.count() > 1
    app.sendEvent(window.view.viewport(), event)
    assert picker.currentData() != before
    assert doc.object(11).rotation == (3, 4, 95)
    assert window.view.transform().m11() == scale
    window.tools_dock.set_tool("Select")
    QTest.keyClick(window.view, Qt.Key.Key_E)
    assert doc.object(11).rotation == (3, 4, 100)
    QTest.keyClick(window.view, Qt.Key.Key_Delete)
    assert [obj.objectid for obj in doc.objects] == [12]
    assert len(window.view.markers) == window.objects_dock.table.rowCount() == 1
    window.flush_chrome()
    QTest.keyClick(window.view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert len(doc.objects) == len(window.view.markers) == window.objects_dock.table.rowCount() == 2


def test_objects_dock_row_maps_to_objectid_after_undo(window, app, object_map):
    doc = show_objects(window, app, object_map)
    click(window, 1, 1)
    QTest.keyClick(window.view, Qt.Key.Key_Delete)
    window.undo()
    table = window.objects_dock.table
    row = next(r for r in range(table.rowCount()) if table.item(r, 0).text() == "12")
    QTest.mouseClick(table.viewport(), Qt.LeftButton,
                    pos=table.visualRect(table.model().index(row, 0)).center())
    assert doc.selection == window.view.selected_ids() == {12}
    assert table.item(row, 0).data(Qt.UserRole) == 12
    assert selected_rows(window) == {row}
    QTest.keyClick(window.view, Qt.Key.Key_Delete)
    assert [obj.objectid for obj in doc.objects] == [11]
    window.undo()
    window.controllers.objects.select([12])
    assert {table.item(r, 0).data(Qt.UserRole) for r in selected_rows(window)} == {12}


def test_flag_false_disables_duplicate_and_map_place(window, app, object_map, monkeypatch):
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", False)
    doc = show_objects(window, app, object_map)
    click(window, 1, 1)
    assert not window.duplicate_action.isEnabled()
    assert "In-map duplication is disabled" in window.duplicate_action.toolTip()
    assert not window.tools_dock.buttons["Place"].isEnabled()
    assert "In-map duplication is disabled" in window.tools_dock.buttons["Place"].toolTip()
    picker = window.placement_dock.types
    assert picker.count() == 2
    assert all(not picker.model().item(i).isEnabled() for i in range(picker.count()))
    QTest.keyClick(window.view, Qt.Key.Key_J, Qt.KeyboardModifier.ControlModifier)
    assert not doc.dirty


def test_ctrl_j_and_map_click_place(window, app, object_map, monkeypatch):
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    doc = show_objects(window, app, object_map)
    click(window, 1, 1)
    QTest.keyClick(window.view, Qt.Key.Key_J, Qt.KeyboardModifier.ControlModifier)
    assert doc.selection == {13} and doc.object(13).type_crc == doc.object(11).type_crc
    assert len(window.view.markers) == 3 and selected_rows(window) == {2}
    window.placement_dock.search.setText("PROP_A")
    assert window.placement_dock.types.count() == 1
    window.tools_dock.set_tool("Place")
    assert window.view._brush is None and window.view.object_tool == "Place"
    click(window, 2, 3)
    assert doc.selection == {14}
    obj = doc.object(14)
    assert obj.type_crc == doc.object(11).type_crc
    assert obj.position[:2] == pytest.approx((40, 60), abs=1.5)
    assert doc.history.labels == ("Duplicate objects", "Place object")
    assert window.save_map()
    assert kernel.object_roster(doc.path.read_bytes()) == doc.objects


def test_settings_index_enables_place_without_map_flag(window, app, object_map, template_index_path, monkeypatch):
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", False)
    doc = show_objects(window, app, object_map)
    assert window.load_template_index(template_index_path)
    window.flush_chrome()
    assert window.settings.value("templateIndex") == str(template_index_path)
    assert window.tools_dock.buttons["Place"].isEnabled()
    assert window.placement_dock.choice.source == "index"
    window.tools_dock.set_tool("Place")
    click(window, 2, 3)
    assert doc.object(13).type_crc == doc.object(11).type_crc
    assert window.save_map()
    assert len(kernel.object_roster(doc.path.read_bytes())) == 3


def test_index_names_in_properties_and_hover_without_game(window, app, object_map, template_index_path):
    doc, _ = object_map
    window.show_document(doc)
    window.set_type_names({})
    assert window.load_template_index(template_index_path)
    window.objects_dock.table.selectRow(0)
    window.flush_chrome()
    assert window.properties_dock.type_name.text() == "PROP_A"
    assert "PROP_A" in window.view.markers[0].toolTip()
    assert window.objects_dock.table.item(0, 1).text() == "PROP_A"


def test_selection_click_preserves_redo(window, app, object_map):
    doc = show_objects(window, app, object_map)
    doc.rotate_object(11, 90)
    window.undo()
    click(window, 1, 1)
    assert doc.can_redo
    window.redo()
    assert doc.object(11).rotation[2] == 90


def test_group_drag_moves_both_objects_and_syncs(window, app, object_map):
    doc = show_objects(window, app, object_map)
    click(window, 1, 1)
    click(window, 4, 4, Qt.KeyboardModifier.ShiftModifier)
    initial = doc.objects
    first = window.view.mapFromScene(window.view.grid_to_scene(1, 1))
    end = window.view.mapFromScene(window.view.grid_to_scene(2, 2))
    QTest.mousePress(window.view.viewport(), Qt.MouseButton.LeftButton, pos=first)
    QTest.mouseMove(window.view.viewport(), end)
    QTest.mouseRelease(window.view.viewport(), Qt.MouseButton.LeftButton, pos=end)
    assert doc.selection == window.view.selected_ids() == {11, 12}
    assert selected_rows(window) == {0, 1}
    assert doc.object(11).position[:2] == pytest.approx((40, 40), abs=1.5)
    assert doc.object(12).position[:2] == pytest.approx((100, 100), abs=1.5)
    assert doc.history.labels == ("Move objects",)
    window.undo()
    assert doc.objects == initial


def test_refusal_is_visible_and_does_not_mutate(window, app, object_map, monkeypatch):
    doc = show_objects(window, app, object_map)
    click(window, 1, 1)
    def refuse(*args, **kwargs):
        raise kernel.WriteRefusal("ObjectCouplingUndecodable", "opaque team table")
    # A refusal from the kernel's planning, which every object edit runs.
    monkeypatch.setattr(kernel._modules().edit, "plan_ops", refuse)
    QTest.keyClick(window.view, Qt.Key.Key_Delete)
    assert "ObjectCouplingUndecodable" in window.statusBar().currentMessage()
    assert "opaque team table" in window.statusBar().currentMessage()
    assert not doc.dirty and len(doc.objects) == 2


def test_space_tools_properties_extent_and_grid(space_object_fields, window, app, space_map):
    doc = show_objects(window, app, space_map)
    click(window, -50, 50)
    assert doc.selection == {11}
    assert all(action.isEnabled() for action in (window.delete_action, window.rotate_action,
               window.duplicate_action, window.save_action, window.save_as_action))
    assert window.tools_dock.buttons["Place"].isEnabled()
    assert window.tools_dock.buttons["Select"].isEnabled()
    assert all(not button.isEnabled() for name, button in window.tools_dock.buttons.items()
               if name not in ("Select", "Place"))
    assert all(not control.isEnabled() for control in (window.tools_dock.shape,
               window.tools_dock.radius, window.tools_dock.strength, window.tools_dock.falloff,
               window.tools_dock.recompute_lighting, window.lighting_action))
    assert window.view._brush is None
    assert window.placement_dock.types.isEnabled()
    properties = window.properties_dock
    assert all(field.isEnabled() for field in (properties.x, properties.y, properties.z, properties.heading))
    assert not properties.z.isReadOnly()
    assert properties.z.value() == 75
    view = window.view
    assert view.backgroundBrush().color().name() == "#151b26"
    assert view._content_rect == view.space_boundary.rect()
    assert (view._content_rect.x(), view._content_rect.y(), view._content_rect.width(),
            view._content_rect.height()) == (-200, -150, 400, 300)
    path = view.space_grid.path()
    assert path.elementCount() == (9 + 7) * 2
    assert path.elementAt(2).x - path.elementAt(0).x == 50  # 1000 world units
    # +y is above the origin; fit includes both corners of the full extent.
    assert view.markers[0].pos() == QPointF(-50, -50)
    view.fit()
    assert view.viewport().rect().contains(view.mapFromScene(view._content_rect.topLeft()))
    assert view.viewport().rect().contains(view.mapFromScene(view._content_rect.bottomRight()))
    properties.x.setValue(-500)
    properties.y.setValue(2000)
    properties.z.setValue(-42)
    properties.z.editingFinished.emit()
    assert doc.object(11).position == (-500, 2000, -42)
    properties.x.setValue(4001)
    properties.x.editingFinished.emit()
    assert "position-outside-bounds" in window.statusBar().currentMessage()
    assert "outside the space extent" in window.statusBar().currentMessage()
    assert doc.object(11).position == (-500, 2000, -42)
    window.flush_chrome()
    assert properties.x.value() == -500  # Refused properties reflect the actual object.


def test_space_drag_move_rotation_delete_undo_redo(space_object_fields, window, app, space_map):
    doc = show_objects(window, app, space_map)
    initial = doc.objects
    view = window.view
    first = view.mapFromScene(view.grid_to_scene(-50, 50))
    end = view.mapFromScene(view.grid_to_scene(-25, 100))
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=first)
    QTest.mouseMove(view.viewport(), end)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=end)
    window.flush_chrome()
    assert doc.object(11).position[:2] == pytest.approx((-500, 2000), abs=60)
    assert doc.object(11).position[2] == 75 and doc.history.labels == ("Move objects",)
    QTest.keyClick(view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert doc.objects == initial
    window.flush_chrome()
    QTest.keyClick(view, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    assert doc.object(11).position[2] == 75
    properties = window.properties_dock
    properties.heading.setValue(80)
    properties.heading.editingFinished.emit()
    QTest.keyClick(view, Qt.Key.Key_R)
    event = QWheelEvent(QPointF(50, 50), QPointF(50, 50), QPoint(), QPoint(0, 120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.ShiftModifier,
                        Qt.ScrollPhase.NoScrollPhase, False)
    app.sendEvent(view.viewport(), event)
    assert doc.object(11).rotation == (3, 4, 95)
    QTest.keyClick(view, Qt.Key.Key_E)
    assert doc.object(11).rotation == (3, 4, 100)
    QTest.keyClick(view, Qt.Key.Key_Delete)
    assert [obj.objectid for obj in doc.objects] == [12]
    window.undo()
    assert len(doc.objects) == len(view.markers) == window.objects_dock.table.rowCount() == 2
    assert window.save_map()
    assert kernel.object_roster(doc.path.read_bytes()) == doc.objects


def test_space_drag_bounds_refusal_preserves_history(window, app, space_map):
    doc = show_objects(window, app, space_map)
    window._set_selection({11, 12})
    initial = doc._object_snapshot()
    window._begin_object_drag(-50, 50)
    window._move_object_drag(300, 50, False)
    assert "outside the space extent" in window.statusBar().currentMessage()
    window._end_stroke()
    assert doc._object_snapshot() == initial and not doc.dirty and not doc.history.labels
    assert doc.selection == {11, 12}


def test_space_ctrl_j_place_and_save_as(window, app, space_map, tmp_path):
    doc = show_objects(window, app, space_map)
    click(window, -50, 50)
    QTest.keyClick(window.view, Qt.Key.Key_J, Qt.KeyboardModifier.ControlModifier)
    assert doc.selection == {13} and doc.object(13).position == doc.object(11).position
    window.placement_dock.search.setText("PROP_A")
    window.tools_dock.set_tool("Place")
    click(window, -25, 100)
    assert doc.selection == {14} and doc.object(14).position[2] == 0
    assert doc.history.labels == ("Duplicate objects", "Place object")
    assert doc.object(14).position[:2] == pytest.approx((-500, 2000), abs=60)
    window.undo()
    assert len(doc.objects) == 3
    window.redo()
    assert len(doc.objects) == 4
    source = doc.path
    assert window.save_map(path=tmp_path / "space-copy.ted")
    assert source.read_bytes() == space_map[1]
    assert kernel.object_roster(doc.path.read_bytes()) == doc.objects


@pytest.fixture
def m1_window(window, app):
    from editing_helpers import object_map
    doc = object_map(); window.show_document(doc); app.processEvents()
    window.controllers.objects.select([11,12])
    window.flush_chrome()
    return window, doc


def draft(editor, text):
    editor.lineEdit().setText(str(text))
    editor.lineEdit().textEdited.emit(str(text))


@pytest.mark.parametrize("draft_state", ["clean", "draft", "prepared"])
def test_properties_dock_ambiguous_primary_disables_and_drops_stale_target(window, app, tmp_path, monkeypatch, draft_state):
    import struct
    import sys
    from editing_helpers import object_map
    from tededit.document import MapDocument

    initial = object_map(count=3)
    tree = kernel._modules().format.parse(initial.preview_bytes)
    record = kernel._modules().objects._object_records(tree)[2]
    objectid = next(m for m in kernel._modules().objects._transform_minis(record) if m.mini_id == 0)
    objectid.payload = struct.pack("<I", 12)
    raw = tree.to_bytes()
    path = tmp_path / "duplicate-ids.ted"
    path.write_bytes(raw)
    doc = MapDocument(path)
    assert len(doc.object_occurrences()[12]) == 2
    exceptions = []
    monkeypatch.setattr(sys, "excepthook", lambda *args: exceptions.append(args))
    window.show_document(doc)
    objects = window.controllers.objects
    objects.select([11])
    app.processEvents()
    dock = window.properties_dock
    health = dock.editors["health"]
    assert dock.objectid == 11 and health.isEnabled()
    before = (doc.object(11), doc.preview_bytes, doc._object_snapshot(), doc.history.labels, doc.dirty)
    prepared = []
    if draft_state != "clean":
        draft(health, 15)
        assert dock._drafts
        if draft_state == "prepared":
            prepared = dock.prepare_pending()
            assert prepared

    objects.select([12])
    app.processEvents()
    reason = "Object 12 is ambiguous: 2 records share this id"
    assert window.session.selection == (12,)
    assert dock.objectid is None and not dock._displayed_target.objectids
    assert reason in dock.identity.text()
    for editor in dock._field_contexts.values():
        assert not editor.isEnabled()
        assert reason in editor.toolTip()
    assert not dock._drafts and not dock._pending
    assert objects.record_value("properties") is None
    QTest.keyClicks(health.lineEdit(), "25")
    draft(health, 25)  # Programmatic signals must also be harmless while disabled.
    health.editingFinished.emit()
    assert dock.prepare_pending() == []
    assert all(edit.commit() is False for edit in prepared)
    for edit in prepared:
        with pytest.raises(ValueError, match="unmounted"):
            edit.stage()
    assert not exceptions
    assert (doc.object(11), doc.preview_bytes, doc._object_snapshot(), doc.history.labels, doc.dirty) == before
    assert path.read_bytes() == raw and not doc.pending_operations

    objects.select([11])
    app.processEvents()
    assert dock.objectid == 11 and health.isEnabled()
    assert reason not in health.toolTip()
    draft(health, 25)
    health.editingFinished.emit()
    assert doc.object(11).health == pytest.approx(.25)
    assert doc.dirty and doc.history.labels == ("Edit Initial Health",)
    assert not exceptions


def test_properties_dock_missing_primary_disables_and_drops_stale_target(m1_window, app):
    window, doc = m1_window
    window.controllers.objects.select([11])
    window.flush_chrome()
    dock = window.properties_dock
    health = dock.editors["health"]
    before = (doc.preview_bytes, doc._object_snapshot(), doc.history.labels, doc.dirty)
    draft(health, 15)
    prepared = dock.prepare_pending()
    assert prepared
    # A stale id can reach the session before selection reconciliation.
    window.session.set_selection([99])
    app.processEvents()
    assert dock.objectid is None and not dock._displayed_target.objectids
    assert "Object 99 is missing" in dock.identity.text()
    for editor in dock._field_contexts.values():
        assert not editor.isEnabled()
        assert "Object 99 is missing" in editor.toolTip()
    draft(health, 25)
    health.editingFinished.emit()
    assert dock.prepare_pending() == []
    assert all(edit.commit() is False for edit in prepared)
    assert (doc.preview_bytes, doc._object_snapshot(), doc.history.labels, doc.dirty) == before


@pytest.mark.parametrize("key", ["ai_usable", "reflection"])
def test_mixed_checkbox_click_applies_to_selection(window, app, key):
    from editing_helpers import object_map
    from tededit.document import MapDocument
    from tededit.object_fields import MIXED
    initial = object_map()
    initial.set_object_fields([11], key, True)
    initial.set_object_fields([12], key, False)
    doc = MapDocument.from_bytes(initial.preview_bytes, initial.path)
    window.show_document(doc)
    window.controllers.objects.select([11, 12])
    app.processEvents()
    editor = window.properties_dock.editors[key]
    assert doc.field_values([11, 12], key) is MIXED
    assert editor.isEnabled() and editor.checkState() == Qt.PartiallyChecked
    original = doc.objects
    QTest.mouseClick(editor, Qt.LeftButton, pos=QPoint(5, editor.height() // 2))
    assert editor.checkState() == Qt.Checked
    assert doc.field_values([11, 12], key) is editor.isChecked()
    assert doc.dirty and len(doc.history.labels) == 1
    assert doc.undo() and doc.objects == original and not doc.dirty
    window.flush_chrome()
    assert editor.checkState() == Qt.PartiallyChecked


def test_properties_dock_connects_no_closures(m1_window):
    import gc
    import inspect
    w, doc = m1_window
    dock = w.properties_dock.ensure_built()
    editors = {"x": dock.x, "y": dock.y, "z": dock.z, **dock.editors}
    links = tuple(dock._links._items)
    assert links
    for signal, receiver in links:
        assert inspect.ismethod(receiver) and receiver.__self__ is dock
    assert not any(inspect.isfunction(value) for value in vars(dock).values())
    contexts = dict(dock._field_contexts)
    assert contexts == editors
    gc.collect()
    before = sum(isinstance(obj, type(dock)) for obj in gc.get_objects())
    for _ in range(50):
        dock.configure(doc.object(12), {}, True)
    gc.collect()
    assert dock._field_contexts == contexts
    assert tuple(dock._links._items) == links
    assert sum(isinstance(obj, type(dock)) for obj in gc.get_objects()) <= before


def test_legacy_docks_reach_new_settings(m1_window):
    from tededit.object_fields import FIELDS
    w,doc=m1_window
    for key in ("mode","random_angle","scatter_rate","scatter_radius"):
        assert "objects."+key in w.binder.widgets or "objects."+key in w.binder.editors
    for cid in ("objects.clear_add_list","objects.place_at_centre"):
        assert cid in w.shell.reachable()
    assert {f.key for f in FIELDS} <= w.properties_dock.editors.keys()
    for field in FIELDS:
        enabled,reason,_=w.controllers.objects.field_state(field.key)
        if not enabled: assert reason in w.properties_dock.editors[field.key].toolTip()


@pytest.mark.parametrize("key,value", [("health",10),("angle_z",90),("x",90)])
def test_draft_target_captured_at_first_edit(m1_window,key,value):
    w,doc=m1_window; dock=w.properties_dock; objects=w.controllers.objects
    objects.select([13]); objects.select([11,12]); w.flush_chrome()
    widget=getattr(dock,key) if key == "x" else dock.editors[key]
    old=doc.objects; draft(widget,value)
    captured=dock._drafts[key]
    objects.select([13]); w.flush_chrome(); prepared=dock.prepare_pending()
    assert prepared and captured.objectids == (11,12) and captured.document_id == id(doc)
    assert all(e.commit() is not False for e in prepared)
    assert doc.object(13) == old[2] and len(doc.history.labels) == 1
    if key == "x": assert [doc.object(i).position[0] for i in (11,12)] == [70,90]
    else: assert doc.field_values([11,12],key) == pytest.approx(value)
    assert w.session.selection == (13,)


@pytest.mark.parametrize("key,value", [("health",10),("angle_x",90),("y",90)])
def test_selection_change_between_prepare_and_commit_keeps_target(m1_window,key,value):
    w,doc=m1_window;dock=w.properties_dock
    widget=getattr(dock,key) if key == "y" else dock.editors[key]
    draft(widget,value);prepared=dock.prepare_pending();old=doc.object(13)
    w.controllers.objects.select([13]);w.flush_chrome();assert all(e.commit() is not False for e in prepared)
    assert doc.object(13) == old and len(doc.history.labels) == 1
    if key == "y": assert [doc.object(i).position[1] for i in (11,12)] == [90,90]
    else: assert doc.field_values([11,12],key) == pytest.approx(value)


@pytest.mark.parametrize("change", ["hide","remove","replace","shell"])
def test_pending_draft_refused_after_hide_or_replace(m1_window,change):
    from editing_helpers import object_map
    w,doc=m1_window;dock=w.properties_dock;draft(dock.editors["health"],10)
    prepared=dock.prepare_pending()
    if change == "hide": w.controllers.view.set("faction_filter",frozenset({0}))
    elif change == "remove": doc.delete_object(12)
    elif change == "replace": w.show_document(object_map())
    else: w._replace_shell("modern")
    current=w.document;before=(current.preview_bytes,current.history.labels)
    assert all(e.commit() is False for e in prepared)
    assert (current.preview_bytes,current.history.labels) == before
    assert w.statusBar().currentMessage()


@pytest.mark.parametrize("selection_change", ["before_prepare","after_prepare","hide","remove","replace"])
def test_space_z_prepared_target(space_object_fields,window,app,tmp_path,selection_change):
    from editing_helpers import object_map
    from tededit.document import MapDocument
    doc=object_map("space");window.show_document(doc);window.controllers.objects.select([11,12]);app.processEvents()
    dock=window.properties_dock;old=doc.objects;draft(dock.z,-42)
    if selection_change == "before_prepare": window.controllers.objects.select([13])
    pending=dock.prepare_pending()
    if selection_change == "after_prepare": window.controllers.objects.select([13])
    if selection_change in ("hide","remove","replace"):
        if selection_change == "hide": window.controllers.view.set("faction_filter",frozenset({0}))
        elif selection_change == "remove": doc.delete_object(12)
        else: window.show_document(object_map("space"))
        current=window.document; before=(current.preview_bytes,current.history.labels)
        assert all(e.commit() is False for e in pending)
        assert not window.save_map(path=tmp_path / "refused.ted")
        assert (current.preview_bytes,current.history.labels) == before
        assert not (tmp_path / "refused.ted").exists()
        return
    assert all(e.commit() is not False for e in pending)
    assert [doc.object(i).position[2] for i in (11,12)] == [-42,-42] and doc.object(13) == old[2]
    assert doc.history.labels == ("Move objects",)
    doc.save(tmp_path / "z.ted");assert [MapDocument(doc.path).object(i).position[2] for i in (11,12)] == [-42,-42]
    assert doc.undo() and doc.objects == old


def test_space_z_multi_selection_absolute(space_object_fields,window,app):
    from editing_helpers import object_map
    doc=object_map("space");window.show_document(doc);window.controllers.objects.select([11,12]);app.processEvents()
    old=doc.objects;dock=window.properties_dock;draft(dock.z,-42)
    assert all(e.commit() is not False for e in dock.prepare_pending())
    assert [doc.object(i).position[2] for i in (11,12)] == [-42,-42]
    assert [doc.object(i).position[:2] for i in (11,12)] == [o.position[:2] for o in old[:2]]
    assert doc.history.labels == ("Move objects",) and doc.undo() and doc.objects == old


def test_pending_draft_save_refused_after_hide(m1_window,tmp_path):
    w,doc=m1_window;draft(w.properties_dock.editors["health"],10)
    w.controllers.view.set("faction_filter",frozenset({0}))
    before=(doc.preview_bytes,doc.history.labels)
    assert not w.save_map(path=tmp_path / "refused.ted")
    assert (doc.preview_bytes,doc.history.labels) == before and not (tmp_path / "refused.ted").exists()


def test_noop_draft_does_not_survive_unmount(m1_window):
    w,doc=m1_window;dock=w.properties_dock;raw=doc.preview_bytes
    draft(dock.x,dock.x.value())
    assert dock.prepare_pending() == []
    dock.invalidate_drafts()
    assert dock.prepare_pending() == []
    assert doc.preview_bytes == raw and not doc.history.labels and w.session.selection == (11,12)


def test_objects_dock_sync_matches_a_full_refilter_and_rebuild(window, app, monkeypatch):
    """The dock rewrites and refilters only the changed rows: every row's
    texts, id and filter state equal a full refilter and a fresh dock."""
    from editing_helpers import object_map as dense_map, fake_provider
    from tededit.ui.docks import ObjectsDock
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    doc = dense_map(count=12)
    window.show_document(doc)
    window.set_type_names({kernel.import_kernel_module("crc").eaw_crc32(n): n for n in ("PROP_A", "PROP_B")})
    dock = window.objects_dock
    dock.filter.setText("prop_a")
    app.processEvents()
    provider = fake_provider(doc)

    def rows(target):
        table = target.table
        return {table.item(row, 0).data(Qt.UserRole):
                (tuple(table.item(row, col).text() for col in range(table.columnCount())),
                 table.isRowHidden(row)) for row in range(table.rowCount())}

    for edit in (lambda: doc.move_objects({11: (90, 90), 14: (120, 70)}),
                 lambda: doc.set_object_fields([12], "owner", 2),
                 lambda: doc.delete_objects([12, 15]),
                 lambda: doc.place_objects(provider, provider.choices()[0], [(150, 150), (170, 150)]),
                 lambda: doc.duplicate_objects(provider, [11, 14]),
                 doc.undo, doc.undo, doc.undo, doc.redo):
        edit()
        app.processEvents()
        incremental = rows(dock)
        assert dock.table.rowCount() == len(doc.objects)
        dock._filter_rows()
        assert rows(dock) == incremental
        fresh = ObjectsDock(controllers=window.controllers)
        try:
            fresh.names = dict(dock.names)
            fresh.filter.setText(dock.filter.text())
            fresh.configure(window.model)
            assert rows(fresh) == incremental
        finally:
            fresh.deleteLater()
    assert any(hidden for _, hidden in incremental.values())
    assert any(not hidden for _, hidden in incremental.values())
