"""Polygon fill for texture slots and passability codes (X2), at hub level."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import brushes, shaping
from tededit.controllers.terrain import GESTURE_SHAPE_TOOLS, POLYGON_FILLS, view_tool
from tededit.sidecar import ProtectRegion, Sidecar
from editing_helpers import (app, flat_map, split_map, map_with_locked_slot, make_editable_map,  # noqa: F401
                             material_map, settings_map, make_map)
from test_mirror_strokes import hub_for

SQUARE = ((100.0, 100.0), (300.0, 100.0), (300.0, 300.0), (100.0, 300.0))
FAMILY = {"texture": ("Paint texture", "layers"), "passability": ("Paint passability", "passability")}


def statuses(hub):
    entries = []
    for controller in hub.all():
        controller.status.connect(lambda level, text: entries.append((level, text)))
    return entries


def polygon_mode(hub, family):
    hub.session_controller.set("tool", FAMILY[family][0])
    assert hub.by_id(family).set("mode", "Polygon")
    assert view_tool(hub) == POLYGON_FILLS[FAMILY[family][0]]


def fill(hub, family, points):
    polygon_mode(hub, family)
    for point in points:
        hub.shape.add_point(*point)
    return hub.shape.apply()


def inside(doc, points):
    x = np.arange(doc.width, dtype=np.float64)[None, :] * 20.0
    y = np.arange(doc.height, dtype=np.float64)[:, None] * 20.0
    return shaping.inside_polygon(shaping._distinct(points), x, y)


def protect(doc, polygon):
    doc.set_sidecar(Sidecar((ProtectRegion("Region 1", tuple(polygon)),)), label="Protect region")
    doc.save()
    assert not doc.dirty


def test_view_tool_follows_the_mode(flat_map):
    hub = hub_for(flat_map)
    for family, (tool, _plane) in FAMILY.items():
        hub.session_controller.set("tool", tool)
        assert hub.by_id(family).get("mode") == "Draw"
        assert view_tool(hub) == tool
        assert hub.by_id(family).set("mode", "Polygon")
        assert view_tool(hub) == POLYGON_FILLS[tool]
        assert hub.shape.tool() == POLYGON_FILLS[tool]
        assert hub.by_id(family).set("mode", "Draw")
        assert view_tool(hub) == tool and hub.shape.tool() is None
    assert set(POLYGON_FILLS.values()) <= set(GESTURE_SHAPE_TOOLS)


@pytest.mark.parametrize("input", ["corners", "lasso"])
def test_texture_polygon_fills_inside_only(flat_map, input):
    hub = hub_for(flat_map)
    polygon_mode(hub, "texture")
    assert hub.texture.set("slot", 3)
    shape = hub.shape
    if input == "corners":
        for point in SQUARE:
            shape.add_point(*point)
    else:
        assert shape.begin_lasso(*SQUARE[0])
        for point in (*SQUARE[1:], SQUARE[0]):
            shape.extend_lasso(*point)
        assert shape.end_lasso()
    points = list(shape.points)
    before = flat_map.layers.copy()
    entries = len(flat_map.history.labels)
    assert shape.apply()
    expected = np.where(inside(flat_map, points), 3, before)
    np.testing.assert_array_equal(flat_map.layers, expected)
    assert (flat_map.layers == 3).sum() > 50
    assert len(flat_map.history.labels) == entries + 1
    assert flat_map.history.labels[-1] == "Fill texture"
    assert not shape.pending()


def test_passability_polygon_fills_with_the_code(flat_map):
    hub = hub_for(flat_map)
    reports = statuses(hub)
    polygon_mode(hub, "passability")
    assert hub.passability.set("code", 0x100)
    for point in SQUARE:
        hub.shape.add_point(*point)
    before = flat_map.passability.copy()
    assert hub.shape.apply()
    mask = inside(flat_map, SQUARE)
    np.testing.assert_array_equal(flat_map.passability, np.where(mask, 0x100, before))
    assert tuple(flat_map.history.labels) == ("Fill passability",)
    assert reports[-1] == ("info", f"Fill passability: {int(mask.sum())} vertices")


def test_fill_honours_the_family_mask(split_map):
    hub = hub_for(split_map)
    polygon_mode(hub, "texture")
    assert hub.texture.set("mask_slots", frozenset({1}))
    assert hub.texture.set("slot", 3)
    polygon = ((200.0, 100.0), (500.0, 100.0), (500.0, 300.0), (200.0, 300.0))
    before = split_map.layers.copy()
    for point in polygon:
        hub.shape.add_point(*point)
    assert hub.shape.apply()
    mask = inside(split_map, polygon)
    np.testing.assert_array_equal(split_map.layers, np.where(mask & (before == 1), 3, before))
    assert (mask & (before == 0)).any()


def test_fill_honours_protection_and_mirror(flat_map):
    shape = flat_map.heights.shape
    image = shaping.mirror_windows(shaping.polygon_window(SQUARE, shape), "X", shape)[1]
    # Protect the image's top half.
    top = image.rows.start + (image.rows.stop - image.rows.start) // 2
    region = ((image.cols.start * 20 - 10.0, image.rows.start * 20 - 10.0),
              (image.cols.stop * 20 - 10.0, image.rows.start * 20 - 10.0),
              (image.cols.stop * 20 - 10.0, top * 20 - 10.0),
              (image.cols.start * 20 - 10.0, top * 20 - 10.0))
    protect(flat_map, region)
    hub = hub_for(flat_map)
    hub.session_controller.set("mirror", "X")
    polygon_mode(hub, "passability")
    assert hub.passability.set("code", 0x20)
    for point in SQUARE:
        hub.shape.add_point(*point)
    assert hub.shape.preview().images
    assert hub.shape.apply()
    source = inside(flat_map, SQUARE)
    assert (flat_map.passability[source] == 0x20).all()
    filled = np.zeros(shape, bool)
    filled[image.rows, image.cols] = image.weight > 0
    protected = flat_map.protected
    assert (filled & protected).any() and (filled & ~protected & ~source).any()
    assert (flat_map.passability[filled & protected] == 1).all()
    assert (flat_map.passability[filled & ~protected] == 0x20).all()


def _no_entry(doc, entries):
    assert len(doc.history.labels) == entries
    assert not doc.dirty


def test_fill_refusals_locked_slot(map_with_locked_slot):
    doc = map_with_locked_slot
    hub = hub_for(doc)
    reports = statuses(hub)
    polygon_mode(hub, "texture")
    assert hub.texture.set("slot", 2)
    entries = len(doc.history.labels)
    for point in SQUARE:
        hub.shape.add_point(*point)
    assert not hub.shape.apply()
    assert ("warning", "Layer 2 is locked") in reports
    _no_entry(doc, entries)


def test_fill_refusals(flat_map, monkeypatch):
    doc = flat_map
    hub = hub_for(doc)
    reports = statuses(hub)
    # An unnamed slot: the write refuses (BrushRefused), reported as an error.
    names = list(doc.layer_names); names[5] = ""
    monkeypatch.setattr(doc, "layer_names", tuple(names))
    polygon_mode(hub, "texture")
    hub.texture._values["slot"] = 5
    for point in SQUARE:
        hub.shape.add_point(*point)
    assert not hub.shape.apply()
    assert reports[-1][0] == "error" and "layer-slot-empty" in reports[-1][1]
    _no_entry(doc, 0)
    hub.shape.cancel(quiet=True)
    # A code the kernel does not author.
    window = shaping.polygon_window(SQUARE, doc.heights.shape)
    with pytest.raises(brushes.BrushRefused) as refused:
        brushes.fill_window(doc, window, "passability", 4, label="Fill passability")
    assert refused.value.error_class == "invalid-passability-code"
    _no_entry(doc, 0)
    # Two corners.
    polygon_mode(hub, "passability")
    for point in SQUARE[:2]:
        hub.shape.add_point(*point)
    assert not hub.shape.apply()
    assert reports[-1] == ("warning", "Fill passability not applied: a polygon needs at least three "
                                      "distinct corners")
    hub.shape.cancel(quiet=True)
    # Wholly off the map.
    for point in ((-500.0, -500.0), (-300.0, -500.0), (-300.0, -300.0)):
        hub.shape.add_point(*point)
    assert not hub.shape.apply()
    assert reports[-1][0] == "warning" and "lie on the map" in reports[-1][1]
    hub.shape.cancel(quiet=True)
    _no_entry(doc, 0)


def test_fill_wholly_protected_changes_nothing(flat_map):
    protect(flat_map, SQUARE)
    entries = len(flat_map.history.labels)
    hub = hub_for(flat_map)
    reports = statuses(hub)
    assert not fill(hub, "passability", ((150.0, 150.0), (250.0, 150.0), (250.0, 250.0)))
    assert reports[-1] == ("info", "Fill passability: nothing to change")
    _no_entry(flat_map, entries)


def test_mode_or_tool_change_cancels_the_polygon(flat_map, tmp_path):
    hub = hub_for(flat_map)
    polygon_mode(hub, "texture")
    for point in SQUARE[:2]:
        hub.shape.add_point(*point)
    assert hub.shape.pending()
    assert hub.texture.set("mode", "Draw")
    assert not hub.shape.pending()
    polygon_mode(hub, "passability")
    for point in SQUARE[:2]:
        hub.shape.add_point(*point)
    hub.session_controller.set("tool", "Raise")
    assert not hub.shape.pending()
    polygon_mode(hub, "passability")
    for point in SQUARE[:2]:
        hub.shape.add_point(*point)
    other = make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16))
    hub.session.set_document("map", other)
    assert not hub.shape.pending()
    assert not flat_map.history.labels and not flat_map.dirty


def test_ramp_plateau_protect_unchanged(flat_map):
    hub = hub_for(flat_map)
    for tool in ("Ramp", "Plateau", "Protect"):
        hub.session_controller.set("tool", tool)
        assert view_tool(hub) == tool and hub.shape.tool() == tool
    for tool in ("Paint texture", "Raise", "Select"):
        hub.session_controller.set("tool", tool)
        assert hub.shape.tool() is None
    hub.session_controller.set("tool", "Protect")
    for point in SQUARE[:3]:
        hub.shape.add_point(*point)
    assert hub.shape.apply()
    assert len(flat_map.sidecar.protect) == 1


def test_draw_stroke_never_starts_in_polygon_mode(flat_map):
    hub = hub_for(flat_map)
    polygon_mode(hub, "texture")
    assert hub.strokes.begin(5, 5) is False
    assert flat_map.history.stroke is None and not hub.strokes.active
    hub.texture.set("mode", "Draw")
    assert hub.strokes.begin(5, 5)
    hub.end_stroke()


def test_gesture_rows_route_fill_tools(flat_map):
    hub = hub_for(flat_map)
    registry = hub.registry
    for tool in POLYGON_FILLS.values():
        found = registry.lookup_gesture(tool=tool, trigger="pointer", buttons=frozenset({"LMB"}), key=None,
                                        modifiers=frozenset(), scope="viewport")
        assert found.operation_id == "shape.point"
        found = registry.lookup_gesture(tool=tool, trigger="pointer", buttons=frozenset({"LMB"}), key=None,
                                        modifiers=frozenset({"Shift"}), scope="viewport")
        assert found.operation_id == "shape.lasso"
        found = registry.lookup_gesture(tool=tool, trigger="double-click", buttons=frozenset({"LMB"}),
                                        key=None, modifiers=frozenset(), scope="viewport")
        assert found.operation_id == "shape.commit"
    assert registry.gesture_conflicts() == []


def test_protect_hover_skips_fill_modes(split_map):
    hub = hub_for(split_map)
    hub.session_controller.set("tool", "Paint texture")
    assert hub.texture.set("mask_slots", frozenset({1}))
    hub.protect.hover(320.0, 320.0)
    assert hub.protect.masked_points() != ()
    assert hub.texture.set("mode", "Polygon")
    hub.protect.hover(330.0, 320.0)
    assert hub.protect.masked_points() == ()
