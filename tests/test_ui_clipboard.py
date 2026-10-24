"""Offscreen clipboard action and cursor placement checks."""

import os
from dataclasses import replace

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest

from tededit import templates
from test_objects import object_map
from test_ui_editor import app, window
from test_ui_objects import click, show_objects
from test_xml_templates import catalogue


def test_enablement_and_shortcuts(window, app, object_map, monkeypatch):
    assert not window.copy_action.isEnabled() and not window.paste_action.isEnabled()
    doc = show_objects(window, app, object_map)
    assert window.copy_action.shortcut().toString() == "Ctrl+C"
    assert window.paste_action.shortcut().toString() == "Ctrl+V"
    assert not window.copy_action.isEnabled() and not window.paste_action.isEnabled()
    click(window, 1, 1)
    assert window.copy_action.isEnabled()
    QTest.keyClick(window.view, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    window.flush_chrome()
    assert len(window.object_clipboard) == 1 and not doc.dirty
    assert window.paste_action.isEnabled()
    point = window.view.mapFromScene(window.view.grid_to_scene(3, 3))
    QTest.mouseMove(window.view.viewport(), point)
    app.processEvents()
    target = window.view.cursor_world_position
    QTest.keyClick(window.view, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
    assert len(doc.objects) == 3 and len(doc.selection) == 1
    assert doc.object(next(iter(doc.selection))).position[:2] == pytest.approx(target[:2])
    assert window.statusBar().currentMessage() == (
        "Pasted 1 objects; skipped 0; cloned 1 objects"
        " because game XML was unavailable for their types")
    doc.begin_stroke("Busy")
    window._update_object_actions()
    assert not window.copy_action.isEnabled() and not window.paste_action.isEnabled()
    doc.end_stroke()
    window.tools_dock.set_tool("Raise")
    assert not window.copy_action.isEnabled() and not window.paste_action.isEnabled()
    window.tools_dock.set_tool("Select")
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", False)
    window._update_object_actions()
    assert not window.copy_action.isEnabled() and not window.paste_action.isEnabled()


def test_selection_order_and_skipped_count(window, app, object_map):
    doc = show_objects(window, app, object_map)
    click(window, 4, 4)
    click(window, 1, 1, Qt.KeyboardModifier.ShiftModifier)
    window.copy_selected()
    assert [entry.source.objectid for entry in window.object_clipboard] == [12, 11]
    window.view._cursor_point = QPointF(5.5, -5.5)
    window.paste_selected()
    assert len(doc.objects) == 3 and len(doc.selection) == 1
    assert window.statusBar().currentMessage() == (
        "Pasted 1 objects; skipped 1; cloned 1 objects"
        " because game XML was unavailable for their types")


def test_fresh_paste_has_no_clone_notice(window, app, object_map, catalogue):
    doc = show_objects(window, app, object_map)
    window.template_provider.xml = catalogue
    window._set_selection([11])
    window.copy_selected()
    window.view._cursor_point = QPointF(3, -3)
    window.paste_selected()
    assert len(doc.objects) == 3
    assert not doc.pending_object_ops[-1].in_map
    assert window.statusBar().currentMessage() == "Pasted 1 objects; skipped 0"


def test_mixed_paste_reports_only_missing_type_as_clone(window, app, object_map, catalogue):
    doc = show_objects(window, app, object_map)
    window.template_provider.xml = replace(catalogue, definitions={
        name: definition for name, definition in catalogue.definitions.items() if name != "PROP_A"})
    window._set_selection([11, 12])
    window.copy_selected()
    window.view._cursor_point = QPointF(3.5, -3.5)
    window.paste_selected()
    assert len(doc.objects) == 4 and len(doc.selection) == 2
    assert [op.in_map for op in doc.pending_object_ops] == [True, False]
    assert window.statusBar().currentMessage() == (
        "Pasted 2 objects; skipped 0; cloned 1 objects"
        " because game XML was unavailable for their types")


def test_paste_view_center_and_clipboard_survives_delete(window, app, object_map):
    doc = show_objects(window, app, object_map)
    window._set_selection([11])
    window.copy_selected()
    window.delete_selected()
    window.flush_chrome()
    assert not window.copy_action.isEnabled() and window.paste_action.isEnabled()
    window.view._cursor_point = None
    centre = window.view.mapToScene(window.view.viewport().rect().center())
    window.paste_selected()
    pasted = doc.object(next(iter(doc.selection)))
    assert pasted.position[:2] == pytest.approx((centre.x() * 20, -centre.y() * 20))
    assert pasted.rotation == (3, 4, 15)


def test_cut_copies_then_deletes_in_one_undo_step(window, app, object_map, monkeypatch):
    doc = show_objects(window, app, object_map)
    assert window.cut_action.shortcut().toString() == "Ctrl+X"
    assert not window.cut_action.isEnabled()
    click(window, 4, 4)
    click(window, 1, 1, Qt.KeyboardModifier.ShiftModifier)
    assert window.cut_action.isEnabled()
    QTest.keyClick(window.view, Qt.Key.Key_X, Qt.KeyboardModifier.ControlModifier)
    window.flush_chrome()
    assert [entry.source.objectid for entry in window.object_clipboard] == [12, 11]
    assert len(doc.objects) == 0 and not doc.selection and doc.dirty
    assert not window.cut_action.isEnabled() and window.paste_action.isEnabled()
    window.undo()
    assert sorted(obj.objectid for obj in doc.objects) == [11, 12]
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", False)
    window._set_selection([11])
    window.flush_chrome()
    assert not window.cut_action.isEnabled()
