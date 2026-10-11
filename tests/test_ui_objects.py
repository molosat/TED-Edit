"""Offscreen direct manipulation and object dock synchronization."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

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

from test_objects import NAMES, object_map, template_index_path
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


def selected_rows(window):
    return {index.row() for index in window.objects_dock.table.selectionModel().selectedRows()}


def test_selection_sync_shift_add_and_clear(window, app, object_map):
    doc = show_objects(window, app, object_map)
    click(window, 1, 1)
    assert doc.selection == {11} and selected_rows(window) == {0}
    assert window.properties_dock.objectid == 11
    assert window.properties_dock.type_name.text() == "PROP_A"
    assert window.properties_dock.x.isEnabled()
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
    QTest.mousePress(window.view.viewport(), Qt.MouseButton.LeftButton, modifiers, first)
    event = QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(end), QPointF(end),
                        Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, modifiers)
    app.sendEvent(window.view.viewport(), event)
    QTest.mouseRelease(window.view.viewport(), Qt.MouseButton.LeftButton, modifiers, end)
    assert doc.history.labels == ("Move objects",)
    obj = doc.object(11)
    assert obj.position[:2] == pytest.approx((40, 60), abs=1.5)
    assert obj.position[2] == pytest.approx(75 if keep_z else obj.position[0]/20*25+obj.position[1]/20*50)
    assert doc.selection == {11} and window.view.selected_ids() == {11}
    assert window.properties_dock.x.value() == pytest.approx(obj.position[0], abs=1e-3)
    assert float(window.objects_dock.table.item(0, 2).text()) == pytest.approx(obj.position[0], abs=1e-3)
    QTest.keyClick(window.view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert doc.objects == initial
    QTest.keyClick(window.view, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    assert doc.object(11) == obj


def test_properties_rotation_shortcut_wheel_delete(window, app, object_map):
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
    assert doc.object(11).rotation == (3, 4, 100)
    assert window.view.transform().m11() == scale
    QTest.keyClick(window.view, Qt.Key.Key_Delete)
    assert [obj.objectid for obj in doc.objects] == [12]
    assert len(window.view.markers) == window.objects_dock.table.rowCount() == 1
    QTest.keyClick(window.view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert len(doc.objects) == len(window.view.markers) == window.objects_dock.table.rowCount() == 2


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
    QTest.keyClick(window.view, Qt.Key.Key_D, Qt.KeyboardModifier.ControlModifier)
    assert not doc.dirty


def test_ctrl_d_and_map_click_place(window, app, object_map, monkeypatch):
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    doc = show_objects(window, app, object_map)
    click(window, 1, 1)
    QTest.keyClick(window.view, Qt.Key.Key_D, Qt.KeyboardModifier.ControlModifier)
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
    monkeypatch.setattr(kernel._modules().edit, "apply_edits", refuse)
    QTest.keyClick(window.view, Qt.Key.Key_Delete)
    assert "ObjectCouplingUndecodable" in window.statusBar().currentMessage()
    assert "opaque team table" in window.statusBar().currentMessage()
    assert not doc.dirty and len(doc.objects) == 2


def test_space_object_ui_disabled(window, app, tmp_path, monkeypatch):
    from test_objects import fx, crc
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    path = tmp_path / "space.ted"
    path.write_bytes(fx.space_map(fx.modern_object_record(11, crc("PROP_A"), (0, 0, 0), (0, 0, 0))))
    assert window.open_map(path)
    window.set_type_names(NAMES)
    window.objects_dock.table.selectRow(0)
    assert not any(action.isEnabled() for action in (window.delete_action, window.rotate_action,
               window.duplicate_action, window.save_action))
    assert not window.tools_dock.buttons["Place"].isEnabled()
    assert not window.properties_dock.x.isEnabled() and not window.properties_dock.heading.isEnabled()
    assert not window.placement_dock.types.isEnabled()
