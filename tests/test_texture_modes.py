"""Texture sampling, bounded fill, lock refusal and selected-slot materials."""
import numpy as np
import pytest
from tededit import fields
from editing_helpers import (app, hub, flat_map, two_layer_map, split_map, big_map, settings_map,
    material_map, map_with_locked_slot, tem_file, reports, LOCKED, layer_at, layers_right_half,
    fake_3d, make_window, legacy_window)  # noqa: F401


def test_sample_sets_slot_and_returns_to_draw(hub, two_layer_map):
    hub.texture.set("mode", "Sample"); hub.texture.sample(5, 5)
    assert hub.texture.get("slot") == layer_at(two_layer_map, 5, 5) and hub.texture.get("mode") == "Draw"
    assert two_layer_map.history.labels == () and not two_layer_map.dirty


def test_fill_200x200_region_is_iterative_bounded_and_one_entry(hub, big_map):
    hub.texture.set("slot", 2); changed = hub.texture.fill(0, 0)
    assert changed == 201 * 201 and len(big_map.history.labels) == 1 and big_map.dirty
    assert big_map.undo() and np.all(big_map.layers == 0)


def test_fill_stops_at_another_layers_border(hub, split_map):
    before = split_map.layers.copy(); original_right_half = layers_right_half(split_map).copy()
    hub.texture.set("slot", 3); assert hub.texture.fill(1, 1) == 33 * 16
    np.testing.assert_array_equal(layers_right_half(split_map), original_right_half)
    assert split_map.undo(); np.testing.assert_array_equal(split_map.layers, before)


@pytest.mark.parametrize("operation", ["paint", "fill", "materials.load"])
def test_locked_slot_refuses_paint_fill_and_material_load(hub, map_with_locked_slot, tem_file, reports, operation):
    doc = map_with_locked_slot
    hub.session_controller.set("tool", "Paint texture")
    hub.texture.set("mode", "Draw"); hub.texture.set("slot", LOCKED)
    hub.texture.set("radius", 20); hub.texture.set("strength", 1)
    before = (doc.preview_bytes, doc.layers.tobytes(), doc.history.labels,
              tuple(doc.history._redo), doc.history.stroke, doc.dirty)
    reports.clear()
    if operation == "paint":
        assert not hub.strokes.begin(1, 1); hub.strokes.end()
    elif operation == "fill":
        assert hub.texture.fill(1, 1) == 0
    else:
        hub.registry.run("materials.load", path=str(tem_file))
    assert ("warning", f"Layer {LOCKED} is locked") in reports
    assert (doc.preview_bytes, doc.layers.tobytes(), doc.history.labels,
            tuple(doc.history._redo), doc.history.stroke, doc.dirty) == before


def test_unlocked_slot_same_draw_gesture_paints(hub, map_with_locked_slot, reports):
    doc = map_with_locked_slot
    hub.environment.commit_field("terrain.layer_lock", {"slot": LOCKED}, 0)
    assert not hub.texture.locked(LOCKED)
    hub.session_controller.set("tool", "Paint texture")
    hub.texture.set("mode", "Draw"); hub.texture.set("slot", LOCKED)
    hub.texture.set("radius", 20); hub.texture.set("strength", 1)
    before = doc.layers.copy(); labels = doc.history.labels
    assert before[1, 1] != LOCKED
    reports.clear()
    assert hub.strokes.begin(1, 1); hub.strokes.end()
    assert doc.layers[1, 1] == LOCKED and np.any(doc.layers != before)
    assert doc.history.labels == labels + ("Paint texture",) and doc.history.stroke is None
    assert ("warning", f"Layer {LOCKED} is locked") not in reports
    assert doc.undo(); np.testing.assert_array_equal(doc.layers, before)


def test_material_bundle_targets_selected_slot_and_keeps_pending_target(hub, map_with_locked_slot):
    hub.texture.set("slot", 2)
    assert hub.texture.material_target() == {"slot": 2}
    assert all(f.group == "Layer materials" for f in hub.texture.material_fields())
    before = fields.read_value(map_with_locked_slot, "terrain.layer_shininess", {"slot": 3})
    assert hub.texture.commit_material("terrain.layer_shininess", 64)
    assert fields.read_value(map_with_locked_slot, "terrain.layer_shininess", {"slot": 2}) == 64
    assert fields.read_value(map_with_locked_slot, "terrain.layer_shininess", {"slot": 3}) == before


def test_real_legacy_material_preparation_freezes_slot(legacy_window, map_with_locked_slot):
    from PySide6.QtTest import QTest
    w = legacy_window; h = w.controllers; h.texture.set("slot", 2)
    editor = w.settings_dock.editors["terrain.layer_shininess"]
    editor.spins[0].lineEdit().selectAll(); QTest.keyClicks(editor.spins[0].lineEdit(), "64")
    edits = w.settings_dock.prepare_material_pending()
    assert len(edits) == 1 and w.settings_dock.prepare_pending() == []
    h.texture.set("slot", 3)
    edits[0].validate(); edits[0].commit()
    assert fields.read_value(map_with_locked_slot, "terrain.layer_shininess", {"slot": 2}) == 64
    assert fields.read_value(map_with_locked_slot, "terrain.layer_shininess", {"slot": 3}) != 64


def test_parked_material_slot_sync_does_not_create_an_edit(legacy_window, map_with_locked_slot, app):
    from test_ui_interface_switch import switch
    w, doc = legacy_window, map_with_locked_slot
    h = w.controllers
    assert h.environment.commit_field("terrain.layer_texture_scale", {"slot": 2}, 4.0)
    before = doc.preview_bytes, doc.history.labels
    assert h.texture.get("slot") == 0
    assert switch(w, app, "modern") == (True, "")
    h.texture.set("slot", 2)
    assert h.environment.get("targets")["Layer materials"] == {"slot": 2}
    assert switch(w, app, "legacy") == (True, "")
    dock = w.settings_dock
    assert dock.selectors["Layer materials"].currentData() == {"slot": 2}
    assert dock.editors["terrain.layer_texture_scale"].spins[0].value() == 4.0
    assert dock.prepare_material_pending() == []
    assert switch(w, app, "modern") == (True, "")
    assert (doc.preview_bytes, doc.history.labels) == before


@pytest.mark.parametrize("pending", [False, True])
def test_material_edit_after_parked_slot_change_uses_displayed_identity(
        legacy_window, map_with_locked_slot, app, pending):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from test_ui_interface_switch import switch
    w, doc = legacy_window, map_with_locked_slot
    h = w.controllers
    name = "terrain.layer_texture_scale"
    assert h.environment.commit_field(name, {"slot": 2}, 4.0)
    before = {slot: fields.read_value(doc, name, {"slot": slot}) for slot in (0, 3)}
    labels = doc.history.labels
    assert switch(w, app, "modern") == (True, "")
    h.texture.set("slot", 2)
    assert switch(w, app, "legacy") == (True, "")
    editor = w.settings_dock.editors[name]
    assert editor.displayed_document is doc and editor.displayed_target == {"slot": 2}
    line = editor.spins[0].lineEdit()
    line.selectAll(); QTest.keyClicks(line, "7")
    if pending:
        edits = w.settings_dock.prepare_material_pending()
        assert len(edits) == 1 and edits[0].document is doc
        h.texture.set("slot", 3)
        edits[0].validate(); edits[0].commit()
    else:
        QTest.keyClick(line, Qt.Key_Return)
    assert fields.read_value(doc, name, {"slot": 2}) == 7.0
    assert all(fields.read_value(doc, name, {"slot": slot}) == value for slot, value in before.items())
    assert len(doc.history.labels) == len(labels) + 1


def test_material_draft_rejects_replaced_document(legacy_window, map_with_locked_slot, tmp_path):
    from tededit.document import MapDocument
    w, doc = legacy_window, map_with_locked_slot
    editor = w.settings_dock.editors["terrain.layer_texture_scale"]
    editor.spins[0].lineEdit().setText("7")
    edits = w.settings_dock.prepare_material_pending()
    assert len(edits) == 1 and edits[0].document is doc
    replacement = MapDocument.from_bytes(doc.preview_bytes, tmp_path / "replacement.ted")
    w.show_document(replacement)
    before = doc.preview_bytes, doc.history.labels, replacement.preview_bytes, replacement.history.labels
    with pytest.raises(ValueError, match="document was replaced"):
        edits[0].commit()
    assert (doc.preview_bytes, doc.history.labels, replacement.preview_bytes, replacement.history.labels) == before
