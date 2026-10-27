"""Mask filters in every brush, shape and fill (X1)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import statistics
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import brushes, masking
from editing_helpers import flat_map, make_editable_map  # noqa: F401
from test_mirror_strokes import hub_for, stroke

HEIGHT = ["Raise", "Lower", "Smooth", "Flatten", "Set height", "Noise"]


@pytest.fixture
def ramp_map(tmp_path):
    """Heights rising with x, so half the map is above any mid threshold."""
    heights = np.tile(np.arange(33, dtype=np.int16) * 60, (33, 1))
    rng = np.random.default_rng(2)
    heights = (heights + rng.integers(-20, 20, (33, 33))).astype(np.int16)
    layers = np.tile((np.arange(33) // 4 % 3).astype(np.int16), (33, 1))
    doc = make_editable_map(tmp_path, heights, layers=layers)
    doc.passability[:] = np.where((np.arange(33)[:, None] // 3) % 2 == 0, 1, 32)
    return doc


@pytest.mark.parametrize("tool", HEIGHT)
def test_height_brush_respects_the_height_mask(ramp_map, tool):
    doc = ramp_map
    hub = hub_for(doc)
    world = doc.heights.astype(np.float64) * doc.height_scale
    limit = float(np.median(world))
    hub.height.set("mask_height_max", limit)
    before = doc.heights.copy()
    settings = {"radius": 200.0, "strength": 80.0}
    if tool == "Set height":
        settings["target"] = 30.0
    stroke(hub, tool, [(16, 4), (16, 16), (16, 28)], **settings)
    above = world > limit
    assert (doc.heights[above] == before[above]).all()
    assert (doc.heights[~above] != before[~above]).any()


def test_texture_and_passability_paint_respect_codes_and_slots(ramp_map):
    doc = ramp_map
    hub = hub_for(doc)
    hub.texture.set("mask_codes", frozenset({32}))
    before = doc.layers.copy()
    stroke(hub, "Paint texture", [(4, 16), (28, 16)], slot=3, radius=400.0)
    water = doc.passability == 32
    assert (doc.layers[~water] == before[~water]).all() and (doc.layers[water] == 3).any()
    hub.passability.set("mask_slots", frozenset({1}))
    codes = doc.passability.copy()
    stroke(hub, "Paint passability", [(4, 16), (28, 16)], code=256, radius=400.0)
    slot1 = doc.layers == 1
    assert (doc.passability[~slot1] == codes[~slot1]).all() and (doc.passability[slot1] == 256).any()


def test_texture_fill_floods_only_admitted_cells(flat_map):
    doc = flat_map
    doc.layers[:] = 0
    doc.passability[:, 16] = 32            # a masked wall down the middle
    hub = hub_for(doc)
    hub.session_controller.set("tool", "Paint texture")
    hub.texture.set("slot", 2)
    hub.texture.set("mask_codes", frozenset({1}))
    hub.texture.fill(4, 4)
    assert (doc.layers[:, :16] == 2).all()
    assert (doc.layers[:, 16:] == 0).all()


@pytest.mark.parametrize("tool", ["Ramp", "Plateau"])
def test_ramp_and_plateau_respect_the_height_mask(ramp_map, tool):
    doc = ramp_map
    hub = hub_for(doc)
    world = doc.heights.astype(np.float64) * doc.height_scale
    limit = float(np.median(world))
    hub.height.set("mask_height_max", limit)
    hub.session_controller.set("tool", tool)
    shape = hub.shape
    if tool == "Ramp":
        shape.set("ramp_ends", "Typed"); shape.set("ramp_h0", 0.0); shape.set("ramp_h1", 0.0)
        shape.set("ramp_width", 400.0)
        shape.add_point(20.0, 320.0); shape.add_point(620.0, 320.0)
    else:
        shape.set("plateau_target_mode", "Typed"); shape.set("plateau_target", 0.0)
        for corner in ((20.0, 20.0), (620.0, 20.0), (620.0, 620.0), (20.0, 620.0)):
            shape.add_point(*corner)
    surface = shape.preview().surface
    assert surface is not None
    xs, ys = (surface.x / 20).astype(int), (surface.y / 20).astype(int)
    masked = world[np.ix_(ys, xs)] > limit
    assert (surface.weight[masked] == 0).all() and (surface.weight[~masked] > 0).any()
    before = doc.heights.copy()
    assert shape.apply()
    above = world > limit
    assert (doc.heights[above] == before[above]).all() and (doc.heights[~above] != before[~above]).any()


def _shape(hub, tool):
    hub.session_controller.set("tool", tool)
    shape = hub.shape
    shape.set("update_passability", True)
    if tool == "Ramp":
        shape.set("ramp_ends", "Typed"); shape.set("ramp_h0", 0.0); shape.set("ramp_h1", 0.0)
        shape.set("ramp_width", 400.0)
        shape.add_point(20.0, 320.0); shape.add_point(620.0, 320.0)
    else:
        shape.set("plateau_target_mode", "Typed"); shape.set("plateau_target", 0.0)
        for corner in ((20.0, 20.0), (620.0, 20.0), (620.0, 620.0), (20.0, 620.0)):
            shape.add_point(*corner)
    return shape


@pytest.mark.parametrize("tool", ["Ramp", "Plateau"])
def test_update_passability_follows_the_height_mask(ramp_map, tool):
    """Update passability writes only where the height mask admits the
    vertex; a mask that refuses every vertex changes nothing at all."""
    doc = ramp_map
    hub = hub_for(doc)
    hub.height.set("mask_height_min", 4999.0)
    labels, codes = doc.history.labels, doc.passability.copy()
    _shape(hub, tool).apply()
    assert (doc.passability == codes).all() and doc.history.labels == labels
    hub.shape.cancel(quiet=True)
    world = doc.heights.astype(np.float64) * doc.height_scale
    limit = float(np.median(world))
    hub.height.set("mask_height_min", None)
    hub.height.set("mask_height_max", limit)
    assert _shape(hub, tool).apply()
    above = world > limit
    assert (doc.passability[above] == codes[above]).all()
    assert (doc.passability[~above] != codes[~above]).any()


def test_mask_excluding_everything_makes_no_entry(ramp_map):
    doc = ramp_map
    doc.save()
    hub = hub_for(doc)
    hub.height.set("mask_height_min", 4999.0)
    labels = doc.history.labels
    stroke(hub, "Raise", [(10, 10), (20, 20)], radius=200.0, strength=50.0)
    assert doc.history.labels == labels and not doc.dirty
    # Invert over a mask that admits every vertex.
    hub.height.set("mask_height_min", -4999.0)
    hub.height.set("mask_invert", True)
    stroke(hub, "Raise", [(10, 10), (20, 20)], radius=200.0, strength=50.0)
    assert doc.history.labels == labels and not doc.dirty


def test_mirrored_stamp_masks_each_image_where_it_lands(ramp_map):
    doc = ramp_map
    hub = hub_for(doc)
    hub.session_controller.set("mirror", "X")
    hub.height.set("mask_codes", frozenset({32}))
    before = doc.heights.copy()
    stroke(hub, "Raise", [(6, 16), (6, 17)], radius=120.0, strength=50.0)
    changed = doc.heights != before
    assert changed[:, :16].any() and changed[:, 17:].any()
    assert not changed[doc.passability != 32].any()


def test_unmasked_stroke_is_unchanged(flat_map, monkeypatch):
    hub = hub_for(flat_map)
    calls = []
    original = brushes.raise_height
    def record(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(brushes, "raise_height", record)
    stroke(hub, "Raise", [(10, 10), (12, 10)], radius=60.0, strength=20.0)
    assert calls and all("window" not in kwargs for kwargs in calls)
    assert hub.height.filters() == masking.MASK_OFF


def test_mask_settings_are_per_family(flat_map):
    hub = hub_for(flat_map)
    assert hub.height.set("mask_invert", True)
    assert hub.texture.get("mask_invert") is False and hub.passability.get("mask_invert") is False
    hub.session_controller.set("tool", "Paint texture")
    hub.session_controller.set("tool", "Raise")
    assert hub.height.get("mask_invert") is True
    assert hub.height.filters().invert


def test_masked_stamp_budget_offscreen(tmp_path):
    rng = np.random.default_rng(1)
    heights = rng.integers(-2000, 2000, (257, 257)).astype(np.int16)
    doc = make_editable_map(tmp_path, heights)
    brush = brushes.Brush("circle", 200.0, 1.0, "smooth")
    filters = masking.MASK_OFF.__class__(codes=frozenset({1}), skip_occupied=False, max_slope=30.0,
                                         height_min=-50.0)

    def plain(centre):
        brushes.raise_height(doc, brush, centre)

    def masked(centre):
        rows, cols, w = brushes.weights(brush, centre, doc.width, doc.height)
        w = w * masking.window_mask(doc, rows, cols, filters)
        brushes.raise_height(doc, brush, centre, window=(rows, cols, w.astype(np.float32)))

    def median(operation):
        times = []
        for i in range(30):
            centre = (2000.0 + 40 * i, 2600.0)
            start = time.perf_counter()
            operation(centre)
            times.append((time.perf_counter() - start) * 1000)
        return statistics.median(times)
    plain_ms, masked_ms = [], []
    for _ in range(2):          # alternating rounds
        plain_ms.append(median(plain))
        masked_ms.append(median(masked))
    assert min(masked_ms) <= min(plain_ms) + 2.0, (plain_ms, masked_ms)
