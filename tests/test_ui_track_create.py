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
        track_textures = ("W_ZEBRA.tga", "w_alpha.tga", "W_ZEBRA.tga")

        def list(self, pattern):
            pytest.fail("Track choices must use the install worker's cached list")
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


def test_river_passability_button_type_and_raster(window, feature_map):
    import numpy as np
    from tededit.raster import passability_rgba
    from test_river_passability import river_track, kernel_cells
    doc, _ = feature_map
    index = river_track(doc)
    doc.set_track_properties(index, track_type=1)
    window.show_document(doc)
    dock = window.features_dock
    dock.select("tracks", index)
    button = dock.commands["tracks"]["Apply river passability"]
    assert not button.isEnabled() and "River tracks only" in button.toolTip()
    # Changing the unapplied input does not change the selected track's type.
    dock.controls["tracks"]["track_type"].setCurrentIndex(2)
    assert not button.isEnabled()
    doc.set_track_properties(index, track_type=2)
    window.flush_chrome()                  # bindings refresh at the chrome turn
    assert button.isEnabled()
    assert not window.layers_dock.checkboxes["passability"].isChecked()
    cells = kernel_cells(doc, index)
    button.click()
    assert window.statusBar().currentMessage() == f"Apply river passability: {len(cells)} cells became Water"
    np.testing.assert_array_equal(window._rasters["passability"], passability_rgba(doc.passability))
    assert all(doc.passability[row, column] == 0x20 for row, column in cells)
    button.click()
    assert "0 cells became Water" in window.statusBar().currentMessage()
    assert doc.undo()
    np.testing.assert_array_equal(window._rasters["passability"], passability_rgba(doc.passability))
    doc.set_track_properties(index, track_type=1)
    # Before the chrome turn the button may still look enabled; a click
    # rechecks the command and changes nothing.
    passability, labels = doc.passability.copy(), doc.history.labels
    button.click()
    assert np.array_equal(doc.passability, passability) and doc.history.labels == labels
    window.flush_chrome()
    assert not button.isEnabled()
    dock.selectors["tracks"].setCurrentIndex(-1)
    assert not button.isEnabled()


def test_river_passability_requires_editable_document(window, feature_map):
    from test_river_passability import river_track
    doc, _ = feature_map
    index = river_track(doc)
    window.show_model(doc.to_model())
    window.features_dock.select("tracks", index)
    assert not window.features_dock.commands["tracks"]["Apply river passability"].isEnabled()
    doc.heights = None
    window.show_document(doc)
    window.features_dock.select("tracks", index)
    assert not window.features_dock.commands["tracks"]["Apply river passability"].isEnabled()


def test_river_passability_refusal_uses_status_bar(window, feature_map, monkeypatch):
    from tededit import kernel
    from test_river_passability import river_track
    doc, _ = feature_map
    index = river_track(doc)
    window.show_document(doc)
    window.features_dock.select("tracks", index)
    def refuse(_):
        raise kernel.WriteRefusal("not-river-track", "River tracks only")
    monkeypatch.setattr(doc, "apply_river_passability", refuse)
    window.features_dock.commands["tracks"]["Apply river passability"].click()
    assert "Feature edit refused" in window.statusBar().currentMessage()
    assert "not-river-track" in window.statusBar().currentMessage()
    assert window._pending_window is None
