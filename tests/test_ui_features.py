"""Offscreen inspection tools and disabled authoring commands for M4b."""

import os
import math

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QSignalSpy, QTest

from tededit import features, kernel
from tededit.document import MapDocument
from test_features import feature_map, settings_map, fx
from test_ui_editor import app, window


@pytest.mark.parametrize("tool,family,position", [
    ("Decals", "decals", (1, 2)), ("Tracks", "tracks", (5, 10)),
    ("AI Zones", "zones", (.0625, -.125))])
def test_each_tool_selects_overlay_and_disables_authoring(window, app, feature_map, tool, family, position):
    doc, raw = feature_map
    window.show_document(doc)
    window.layers_dock.checkboxes[family].setChecked(True)
    window.tools_dock.set_tool(tool)
    app.processEvents()
    assert window.view._brush is None
    assert window.features_dock.tabs.currentIndex() == tuple(features.TOOLS).index(tool)
    assert window.tools_dock.buttons[tool].isEnabled()
    assert "missing kernel" in window.tools_dock.buttons[tool].toolTip()
    for button in window.features_dock.commands[family].values():
        assert not button.isEnabled() and "missing kernel" in button.toolTip()
    for control in window.features_dock.controls[family].values():
        assert not control.isEnabled() and "missing kernel" in control.toolTip()
    scene = window.view.grid_to_scene(*position)
    window.view.centerOn(scene)
    app.processEvents()
    click = window.view.mapFromScene(scene)
    picked = QSignalSpy(window.view.feature_selected)
    QTest.mouseClick(window.view.viewport(), Qt.MouseButton.LeftButton, pos=click)
    assert picked.count() == 1 and picked.at(0)[:2] == [family, 0]
    QTest.mousePress(window.view.viewport(), Qt.MouseButton.LeftButton, pos=click)
    QTest.mouseMove(window.view.viewport(), click + window.view.mapFromScene(1, 0) - window.view.mapFromScene(0, 0))
    QTest.mouseRelease(window.view.viewport(), Qt.MouseButton.LeftButton, pos=click)
    QTest.keyClick(window.view, Qt.Key.Key_Delete)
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
            assert not command.isEnabled() and "space-map kernel evidence" in command.toolTip()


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
