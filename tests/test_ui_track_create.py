"""Offscreen track placement and texture controls."""
import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest
pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from test_features import feature_map, settings_map
from test_ui_editor import app, window


def click_point(window, app, x, y):
    app.processEvents()
    view = window.view
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton,
                    pos=view.mapFromScene(view.grid_to_scene(x, y)))


def test_place_finish_cancel_escape(window, app, feature_map):
    doc, raw = feature_map
    window.show_document(doc)
    buttons = window.features_dock.commands["tracks"]
    buttons["New track"].click()
    assert window.view.track_placement
    assert window.tools_dock.tool == "Tracks"
    assert not buttons["Finish track"].isEnabled()
    for x, y in [(1, 1), (2, 1)]:
        click_point(window, app, x, y)
        assert not buttons["Finish track"].isEnabled()
    assert doc.preview_bytes == raw
    assert "2 points" in window.statusBar().currentMessage()
    click_point(window, app, 2, 2)
    assert buttons["Finish track"].isEnabled()
    assert window.view._pending_track_item.path().elementCount() > 3
    count = len(doc.tracks)
    buttons["Finish track"].click()
    assert len(doc.tracks) == count + 1
    assert window.features_dock.selectors["tracks"].currentIndex() == count
    assert not window.view.pending_track_points and not window.view.track_placement
    for cancel in ["button", "escape", "tool", "document"]:
        buttons["New track"].click()
        click_point(window, app, 1, 1)
        preview = doc.preview_bytes
        if cancel == "button":
            buttons["Cancel track"].click()
        elif cancel == "escape":
            combo = window.features_dock.controls["tracks"]["texture"]
            combo.setFocus()
            QTest.keyClick(combo, Qt.Key.Key_Escape)
        elif cancel == "tool":
            window.tools_dock.set_tool("Select")
        else:
            window.show_document(doc)
        assert not window.view.pending_track_points and not window.view.track_placement
        assert window.view._pending_track_item is None
        assert not buttons["Finish track"].isEnabled()
        assert doc.preview_bytes == preview


def test_texture_combo_applies_and_refuses(window, feature_map):
    doc, _ = feature_map
    window.show_document(doc)
    combo = window.features_dock.controls["tracks"]["texture"]
    assert combo.isEditable() and combo.currentText() == doc.tracks[0].texture
    combo.setEditText("W_Custom.tga")
    window.features_dock.commands["tracks"]["Set texture"].click()
    assert doc.tracks[0].texture == "W_Custom.tga"
    preview = doc.preview_bytes
    combo.setEditText("bad/path.tga")
    window.features_dock.commands["tracks"]["Set texture"].click()
    assert doc.preview_bytes == preview
    assert "refused" in window.statusBar().currentMessage()


def test_texture_list_loaded_game_and_map(window, feature_map):
    doc, _ = feature_map
    class Data:
        def list(self, pattern):
            assert pattern == "DATA/ART/TEXTURES/*"
            return ["DATA/ART/TEXTURES/W_ZEBRA.DDS", "DATA/ART/TEXTURES/w_alpha.tga",
                    "DATA/ART/TEXTURES/W_ZEBRA.TGA", "DATA/ART/TEXTURES/other.dds"]
    window.game_data = Data()
    window.show_document(doc)
    combo = window.features_dock.controls["tracks"]["texture"]
    names = [combo.itemText(i) for i in range(combo.count())]
    assert names == sorted(names, key=str.casefold)
    assert len({name.casefold() for name in names}) == len(names)
    assert "W_ZEBRA.tga" in names and "w_alpha.tga" in names
    assert doc.tracks[0].texture in names
    assert "other.tga" not in names


def test_creation_on_empty_track_list(window, app, feature_map):
    doc, _ = feature_map
    while doc.tracks:
        doc.delete_track(0)
    window.show_document(doc)
    buttons = window.features_dock.commands["tracks"]
    assert buttons["New track"].isEnabled()
    buttons["New track"].click()
    for x, y in [(1, 1), (2, 1), (2, 2)]:
        click_point(window, app, x, y)
    buttons["Finish track"].click()
    assert len(doc.tracks) == 1


@pytest.mark.parametrize("flag,label", [("TRACK_MEMBERSHIP_WRITES_VERIFIED", "New track"),
                                       ("TRACK_TEXTURE_WRITES_VERIFIED", "Set texture")])
def test_track_button_gate_tooltip(window, feature_map, monkeypatch, flag, label):
    from tededit import kernel
    doc, _ = feature_map
    monkeypatch.setattr(kernel.import_kernel_module("ted_edit"), flag, False)
    window.show_document(doc)
    button = window.features_dock.commands["tracks"][label]
    assert not button.isEnabled() and flag in button.toolTip()
