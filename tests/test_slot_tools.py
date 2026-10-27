"""Slot usage counts, Replace, Swap and Clear unused (X2), Qt-free and document level."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import fields, slot_tools
from tededit.document import MapDocument
from tededit.sidecar import ProtectRegion, Sidecar
from editing_helpers import app, flat_map, split_map  # noqa: F401


def test_usage_counts_match_unique():
    plane = np.random.default_rng(4).integers(0, 40, (57, 61)).astype(np.uint8)
    counts = slot_tools.usage_counts(plane)
    assert counts.shape == (256,) and counts.dtype == np.int64
    values, expected = np.unique(plane, return_counts=True)     # test-only np.unique
    assert dict(zip(values.tolist(), expected.tolist())) == {s: int(c) for s, c in enumerate(counts) if c}


def test_unused_named_slots():
    counts = np.zeros(256, np.int64)
    counts[[0, 2]] = 5
    names = ("L00", "", "L02", "L03")
    assert slot_tools.unused_named_slots(counts, names, 63) == (3,)
    assert slot_tools.unused_named_slots(counts, names, 2) == ()
    assert slot_tools.unused_named_slots(counts, ("L00", "", "L02", "L03", "L04"), 63) == (3, 4)


def test_replaced_and_swapped_planes():
    plane = np.array([[0, 1, 2], [1, 1, 0]], np.uint8)
    np.testing.assert_array_equal(slot_tools.replaced(plane, 1, 2), [[0, 2, 2], [2, 2, 0]])
    np.testing.assert_array_equal(slot_tools.swapped(plane, 0, 1), [[1, 0, 2], [0, 0, 1]])
    region = np.array([[True, True, True], [False, False, False]])
    np.testing.assert_array_equal(slot_tools.replaced(plane, 1, 2, region), [[0, 2, 2], [1, 1, 0]])
    np.testing.assert_array_equal(slot_tools.swapped(plane, 0, 1, region), [[1, 0, 2], [1, 1, 0]])
    assert slot_tools.replaced(plane, 1, 2).dtype == np.uint8


def test_replace_everywhere_and_in_region(split_map):
    doc = split_map
    before = doc.layers.copy()
    assert slot_tools.replace_slot(doc, 1, 2) == int((before == 1).sum())
    assert not (doc.layers == 1).any()
    assert tuple(doc.history.labels) == ("Replace slot",)
    assert doc.undo()
    np.testing.assert_array_equal(doc.layers, before)
    region = np.zeros(doc.layers.shape, bool)
    region[:, 16:21] = True
    assert slot_tools.replace_slot(doc, 1, 2, region=region) == 33 * 5
    np.testing.assert_array_equal(doc.layers, np.where(region & (before == 1), 2, before))


def test_swap_trades_cells(split_map):
    doc = split_map
    before = doc.layers.copy()
    materials = {s: fields.read_value(doc, "terrain.layer_color", {"slot": s}) for s in (0, 1)}
    assert slot_tools.swap_slots(doc, 0, 1) == 33 * 33
    np.testing.assert_array_equal(doc.layers, 1 - before)
    assert tuple(doc.history.labels) == ("Swap slots",)
    assert {s: fields.read_value(doc, "terrain.layer_color", {"slot": s}) for s in (0, 1)} == materials
    assert slot_tools.swap_slots(doc, 5, 6) == 0
    assert tuple(doc.history.labels) == ("Swap slots",)


def test_replace_honours_protection(split_map):
    doc = split_map
    square = ((380.0, 100.0), (500.0, 100.0), (500.0, 300.0), (380.0, 300.0))
    doc.set_sidecar(Sidecar((ProtectRegion("Region 1", square),)), label="Protect region")
    doc.save()
    protected = doc.protected
    assert (protected & (doc.layers == 1)).any()
    slot_tools.replace_slot(doc, 1, 2)
    assert (doc.layers[protected & (doc.layers != 0)] == 1).all()
    assert not (doc.layers[~protected] == 1).any()


@pytest.mark.parametrize("catalog", [None, frozenset({"l03_b"})])
def test_clear_layer_colors(flat_map, catalog):
    doc = flat_map
    doc.texture_catalog = catalog
    normals = {s: fields.read_value(doc, "terrain.layer_normal", {"slot": s}) for s in (3, 4)}
    assert doc.clear_layer_colors((3, 4), label="Clear unused slots") == 2
    assert doc.layer_names[3] == doc.layer_names[4] == ""
    assert doc.layer_names[5] == "L05"
    assert {s: fields.read_value(doc, "terrain.layer_normal", {"slot": s}) for s in (3, 4)} == normals
    assert tuple(doc.history.labels) == ("Clear unused slots",)
    assert doc.undo()
    assert doc.layer_names[3] == "L03" and doc.layer_names[4] == "L04"
    assert doc.redo()
    assert doc.save().written
    reopened = MapDocument(doc.path)
    assert reopened.layer_names[3] == reopened.layer_names[4] == ""
    assert {s: fields.read_value(reopened, "terrain.layer_normal", {"slot": s}) for s in (3, 4)} == normals
