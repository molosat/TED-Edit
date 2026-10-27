"""Slot tools (X2) through the texture controller and both shells."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QGroupBox, QPushButton

from tededit.ui.slot_usage import SlotUsage
from editing_helpers import (app, fake_3d, flat_map, hub, legacy_window, make_editable_map, make_map,  # noqa: F401
                             make_window, map_with_locked_slot, material_map, reports, settings_map, split_map)

COMMANDS = ("texture.replace_slot", "texture.swap_slots", "texture.clear_unused")
KEYS = {"texture.slot_from", "texture.slot_to", "texture.slot_scope", "texture.slot_usage", *COMMANDS}


def run(hub, command):
    return hub.registry.run(command)


def choose(hub, source, target, scope="Whole map"):
    texture = hub.texture
    texture._values["slot_from"], texture._values["slot_to"] = source, target
    assert texture.set("slot_scope", scope)


def no_entry(doc, entries=0):
    assert len(doc.history.labels) == entries and not doc.dirty


def test_controller_replace_swap_refusals(hub, split_map, reports, monkeypatch):
    doc = split_map
    for command in ("texture.replace_slot", "texture.swap_slots"):
        choose(hub, 1, 1)
        run(hub, command)
        assert reports[-1] == ("warning", "Choose two different slots")
    choose(hub, 1, 7)
    names = list(doc.layer_names); names[7] = ""
    monkeypatch.setattr(doc, "layer_names", tuple(names))
    run(hub, "texture.replace_slot")
    assert reports[-1] == ("warning", "Slot 7 has no texture name")
    monkeypatch.undo()
    choose(hub, 5, 1)
    run(hub, "texture.replace_slot")
    assert reports[-1] == ("info", "Slot 5 is not used")
    choose(hub, 1, 2, "Whole map")
    choices = {c.value: c for c in hub.texture.choices("slot_scope")}
    assert not choices["Polygon"].enabled
    assert choices["Polygon"].reason == "Draw a polygon with Paint texture's Polygon mode first"
    hub.texture._values["slot_scope"] = "Polygon"
    run(hub, "texture.replace_slot")
    assert reports[-1] == ("warning", "Draw a polygon with Paint texture's Polygon mode first")
    no_entry(doc)


def test_locked_slot_refuses(map_with_locked_slot):
    from test_mirror_strokes import hub_for
    doc = map_with_locked_slot
    hub = hub_for(doc)
    found = []
    hub.texture.status.connect(lambda level, text: found.append((level, text)))
    for command in ("texture.replace_slot", "texture.swap_slots"):
        choose(hub, 0, 2)
        run(hub, command)
        assert found[-1] == ("warning", "Layer 2 is locked")
        choose(hub, 2, 0)
        run(hub, command)
        assert found[-1] == ("warning", "Layer 2 is locked")
    no_entry(doc)


def test_replace_and_swap_report(hub, split_map, reports):
    choose(hub, 1, 2)
    assert run(hub, "texture.replace_slot") == 33 * 17
    assert reports[-1] == ("info", f"Replaced slot 1 with 2 on {33 * 17} vertices")
    choose(hub, 0, 2)
    assert run(hub, "texture.swap_slots") == 33 * 33
    assert reports[-1] == ("info", f"Swapped slots 0 and 2 on {33 * 33} vertices")
    assert tuple(split_map.history.labels) == ("Replace slot", "Swap slots")


def test_polygon_scope_uses_the_pending_fill_polygon(hub, split_map, reports):
    doc = split_map
    hub.session_controller.set("tool", "Paint texture")
    assert hub.texture.set("mode", "Polygon")
    corners = ((200.0, 100.0), (500.0, 100.0), (500.0, 300.0), (200.0, 300.0))
    for point in corners:
        hub.shape.add_point(*point)
    assert hub.texture.pending_polygon() == corners
    choices = {c.value: c for c in hub.texture.choices("slot_scope")}
    assert choices["Polygon"].enabled
    choose(hub, 1, 2, "Polygon")
    before = doc.layers.copy()
    count = run(hub, "texture.replace_slot")
    region = np.zeros(doc.layers.shape, bool)
    window = hub.shape.fill_window(doc)
    region[window.rows, window.cols] = window.weight > 0
    np.testing.assert_array_equal(doc.layers, np.where(region & (before == 1), 2, before))
    assert count == int((region & (before == 1)).sum()) > 0
    assert hub.shape.pending() and hub.texture.pending_polygon() == corners
    choose(hub, 7, 2, "Polygon")
    run(hub, "texture.replace_slot")
    assert reports[-1] == ("info", "Slot 7 is not used inside the polygon")


def test_clear_unused_confirms_with_the_names(hub, flat_map, reports):
    doc = flat_map
    hub.prompts.answers = ["No"]
    run(hub, "texture.clear_unused")
    assert len(hub.prompts.asked) == 1
    text = hub.prompts.asked[0][2]
    assert "3 (L03)" in text and "0 (L00)" not in text
    assert "Painted cells are unchanged. This can be undone." in text
    no_entry(doc)
    assert doc.layer_names[3] == "L03"
    hub.prompts.answers = ["Yes"]
    assert run(hub, "texture.clear_unused") == 63
    assert doc.layer_names[0] == "L00" and not any(doc.layer_names[1:])
    assert tuple(doc.history.labels) == ("Clear unused slots",)
    asked = len(hub.prompts.asked)
    run(hub, "texture.clear_unused")
    assert len(hub.prompts.asked) == asked
    assert reports[-1] == ("info", "Every named slot is in use")


def test_clear_unused_with_every_slot_used(app, tmp_path):
    from test_mirror_strokes import hub_for
    layers = (np.arange(33 * 33) % 64).reshape(33, 33).astype(np.uint8)
    doc = make_editable_map(tmp_path, np.zeros((33, 33), np.int16), layers=layers)
    hub = hub_for(doc)
    found = []
    hub.texture.status.connect(lambda level, text: found.append((level, text)))
    run(hub, "texture.clear_unused")
    assert hub.prompts.asked == [] and found[-1] == ("info", "Every named slot is in use")
    no_entry(doc)


def test_clear_unused_drops_the_cleared_slot_from_pickers(hub, split_map):
    assert hub.texture.set("slot", 3)
    assert 3 in [c.value for c in hub.texture.choices("mask_slots")]
    hub.prompts.answers = ["Yes"]
    run(hub, "texture.clear_unused")
    assert hub.texture.get("slot") == 0
    assert 3 not in [c.value for c in hub.texture.choices("mask_slots")]
    assert 3 not in [c.value for c in hub.texture.choices("slot")]
    assert [c.value for c in hub.texture.choices("slot_from")] == [0, 1]


def test_usage_rows(hub, split_map):
    rows = hub.texture.usage_rows()
    assert rows[0] == (0, "L00", 33 * 16) and rows[1] == (1, "L01", 33 * 17)
    assert rows[2] == (2, "L02", 0) and len(rows) == 64


def test_usage_table_counts_and_refreshes(legacy_window, split_map, app, monkeypatch):
    window = legacy_window
    dock = window.settings_dock
    dock.show()
    dock.raise_()
    assert dock.show_group("Layer materials")
    app.processEvents()
    table = dock.slot_usage
    assert table is not None and table.isVisible()
    assert table.count_for(1) == 33 * 17
    calls = []
    original = table.refresh
    monkeypatch.setattr(table, "refresh", lambda: (calls.append(1), original()))
    hub = window.controllers
    hub.session_controller.set("tool", "Paint texture")
    assert hub.texture.set("slot", 2)
    assert hub.strokes.begin(5, 5)
    hub.strokes.move(8, 5)
    assert calls == []
    hub.end_stroke()
    assert calls
    assert table.count_for(2) > 0 and table.count_for(2) == int((split_map.layers == 2).sum())


@pytest.mark.parametrize("shell", ["legacy", "modern"])
def test_slot_tools_reachable_in_both_shells(make_window, split_map, app, shell):
    from test_ui_interface_switch import switch
    window = make_window()
    if shell == "legacy":
        assert KEYS <= window.shell.reachable(), KEYS - window.shell.reachable()
    window.show_document(split_map)
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    assert KEYS <= window.shell.reachable(), KEYS - window.shell.reachable()


def test_modern_slot_tools_sit_in_material_settings(make_window, split_map, app):
    from test_ui_interface_switch import switch
    window = make_window()
    window.show_document(split_map)
    app.processEvents()
    assert switch(window, app, "modern") == (True, "")
    window.controllers.session_controller.set("tool", "Paint texture")
    right = window.shell.right_panel
    right.show_controller("texture", force=True)
    page, _controls = right.pages["texture"]
    group = next(box for box in page.findChildren(QGroupBox) if box.title() == "Material Settings")
    names = {button.objectName() for button in group.findChildren(QPushButton)}
    assert set(COMMANDS) <= names
    usage = group.findChild(SlotUsage)
    assert usage is not None and usage.findChildren(QPushButton) == []
