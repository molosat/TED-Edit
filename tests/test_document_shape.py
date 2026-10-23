"""MapDocument.apply_shape: one undo entry for heights, passability and reseated objects (W1)."""

import numpy as np
import pytest

from tededit import kernel, shaping, slope_rule
from tededit.shaping import RampSpec
from tededit.terrain import sample_height
from editing_helpers import object_offsets, read_only_map, seated_map, make_map  # noqa: F401


def ramp_inputs(doc, *, passability=True):
    spec = RampSpec((200.0, 320.0), (500.0, 320.0), 120.0, 40.0, "linear", 0.0, 60.0)
    window = shaping.expand(shaping.ramp_window(spec, doc.heights.shape), doc.heights.shape)
    heights, clamps = shaping.blend(doc.heights[window.rows, window.cols], window, doc.height_scale)
    codes = None
    if passability:
        full = doc.heights.copy()
        full[window.rows, window.cols] = heights
        codes = slope_rule.reset_region(doc.passability, full, window.rows, window.cols)
    world = doc.heights.astype(np.float32) * doc.height_scale
    offsets = {o.objectid: o.position[2] - sample_height(world, *o.position[:2]) for o in doc.objects}
    return window, heights, codes, offsets, clamps


def state(doc):
    return (doc.heights.tobytes(), doc.passability.tobytes(),
            tuple((o.objectid, tuple(o.position)) for o in doc.objects), doc.preview_bytes)


def test_apply_shape_is_one_undo_entry_with_passability_and_reseat(seated_map):
    doc = seated_map
    before = state(doc)
    offsets_before = object_offsets(doc)
    window, heights, codes, offsets, clamps = ramp_inputs(doc)
    changed = doc.apply_shape(window.rows, window.cols, heights, label="Ramp", passability=codes,
                              offsets=offsets, clamps=clamps)
    assert changed > 0
    assert doc.history.labels == ("Ramp",) and doc.dirty
    assert np.array_equal(doc.heights[window.rows, window.cols], heights)
    assert np.array_equal(doc.passability[window.rows, window.cols], codes)
    assert (doc.passability[window.rows, window.cols] == 2).any()
    # The objects on the ramp moved with the terrain and kept their offsets.
    seated = {o.objectid: o.position for o in doc.objects}
    assert seated[11][2] > 1.0 and seated[12][2] > 76.0 and seated[13][2] == 100.0
    assert object_offsets(doc) == pytest.approx(offsets_before, abs=1e-3)
    after = state(doc)
    assert doc.undo()
    assert state(doc) == before
    assert doc.redo()
    assert state(doc) == after
    assert len(doc.history.labels) == 1


def test_update_passability_off_leaves_codes(seated_map):
    doc = seated_map
    codes = doc.passability.copy()
    window, heights, _codes, offsets, clamps = ramp_inputs(doc, passability=False)
    doc.apply_shape(window.rows, window.cols, heights, label="Ramp", offsets=offsets, clamps=clamps)
    assert np.array_equal(doc.passability, codes)
    assert doc.history.labels == ("Ramp",)


def test_apply_shape_without_change_adds_no_entry(seated_map):
    doc = seated_map
    rows, cols = slice(2, 6), slice(2, 6)
    assert doc.apply_shape(rows, cols, doc.heights[rows, cols].copy(), label="Plateau") == 0
    assert doc.history.labels == () and not doc.dirty


def test_apply_shape_refuses_a_read_only_map(read_only_map):
    doc = read_only_map
    rows, cols = slice(0, 2), slice(0, 2)
    with pytest.raises(kernel.WriteRefusal):
        doc.apply_shape(rows, cols, doc.heights[rows, cols] + 1, label="Ramp")
    assert doc.history.labels == ()


def test_apply_shape_notifies_the_views_once_after_its_stroke(seated_map):
    """Heights, passability and the reseat are one notification, sent once
    the undo entry is closed, so the views redraw the window once."""
    doc = seated_map
    seen = []
    doc.callbacks.append(lambda d: seen.append((d.history.stroke is None, d.history.labels)))
    window, heights, codes, offsets, clamps = ramp_inputs(doc)
    assert doc.apply_shape(window.rows, window.cols, heights, label="Ramp", passability=codes,
                           offsets=offsets, clamps=clamps) > 0
    assert seen == [(True, ("Ramp",))]
    # A refused shape (an open stroke) sends nothing and holds nothing back.
    seen.clear()
    doc.begin_stroke("Raise")
    with pytest.raises(kernel.WriteRefusal):
        doc.apply_shape(window.rows, window.cols, heights, label="Ramp")
    doc.history.cancel_stroke()
    assert doc._held == 0 and not doc._held_pending


def test_a_refused_reseat_rolls_the_whole_shape_back(seated_map, monkeypatch):
    """The commit has no separate reseat preflight: a refusal while staging
    the object moves cancels the group, heights and passability included."""
    doc = seated_map
    before, pending = state(doc), list(doc.pending_operations)
    window, heights, codes, offsets, clamps = ramp_inputs(doc)

    def refuse(*_args, **_kwargs):
        raise kernel.WriteRefusal("probe", "refused for the test")
    monkeypatch.setattr(kernel, "stage_object_operations", refuse)
    seen = []
    doc.callbacks.append(lambda d: seen.append(d.history.labels))
    with pytest.raises(kernel.WriteRefusal):
        doc.apply_shape(window.rows, window.cols, heights, label="Ramp", passability=codes,
                        offsets=offsets, clamps=clamps)
    assert state(doc) == before and doc.history.labels == () and not doc.dirty
    assert list(doc.pending_operations) == pending
