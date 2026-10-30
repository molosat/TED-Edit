"""History checkpoints (Phase 8 X8, M8 Decisions 7 and 8), Qt-free: a
checkpoint's position in the history as entries are undone, redone,
evicted and replaced, why it drops, and the snapshot it holds."""

import numpy as np
import pytest

from tededit import checkpoints
from tededit.checkpoints import Checkpoint
from editing_helpers import flat_map  # noqa: F401


def edit(doc, value=1):
    """One history entry: vertex (1, 1) set to ``value``."""
    doc.begin_stroke("Edit")
    doc.history.capture("heights", slice(1, 2), slice(1, 2))
    doc.heights[1, 1] = value
    assert doc.end_stroke()


def named(doc, name="Base"):
    history = doc.history
    return Checkpoint(name, history._undo[-1] if history._undo else None, history.evicted, checkpoints.capture(doc))


def test_position_tracks_undo_and_redo(flat_map):
    doc = flat_map
    for value in (1, 2, 3):
        edit(doc, value)
    base = named(doc)
    assert checkpoints.position(doc.history, base) == 3
    assert doc.undo() and doc.undo()
    assert checkpoints.position(doc.history, base) == 3
    assert doc.history.entries()[1][-1] == "Edit" and len(doc.history._redo) == 2
    assert doc.redo() and doc.redo()
    assert checkpoints.position(doc.history, base) == 3
    edit(doc, 4)
    assert checkpoints.position(doc.history, base) == 3


def evict(doc, base):
    for value in range(10, 16):
        edit(doc, value)
    return None, checkpoints.FELL_OUT


def replace_branch(doc, base):
    assert doc.undo() and doc.undo()
    edit(doc, 99)
    return None, checkpoints.REPLACED


def cancelled_stroke(doc, base):
    assert doc.undo() and doc.undo()
    doc.begin_stroke("Edit")
    doc.history.capture("heights", slice(1, 2), slice(1, 2))
    doc.heights[1, 1] = 50
    assert doc.history.cancel_stroke()
    return 3, None


@pytest.mark.parametrize("sequence", [evict, replace_branch, cancelled_stroke])
def test_lifecycle_drops(flat_map, sequence):
    doc = flat_map
    doc.history.max_entries = 5
    for value in (1, 2, 3):
        edit(doc, value)
    base = named(doc)
    was_redo = False
    expected, reason = sequence(doc, base)
    # The side the checkpoint was last seen on, as the controller records it.
    was_redo = sequence is replace_branch
    assert checkpoints.position(doc.history, base) == expected
    if reason is not None:
        assert checkpoints.drop_reason(base, was_redo) == reason


def test_initial_state_checkpoint(flat_map):
    doc = flat_map
    doc.history.max_entries = 5
    initial = named(doc, "Initial")
    assert initial.entry is None and checkpoints.position(doc.history, initial) == 0
    edit(doc, 1)
    assert doc.undo() and checkpoints.position(doc.history, initial) == 0
    assert doc.redo() and checkpoints.position(doc.history, initial) == 0
    for value in range(2, 6):
        edit(doc, value)
    assert doc.history.evicted == 0 and checkpoints.position(doc.history, initial) == 0
    edit(doc, 6)
    assert doc.history.evicted == 1 and checkpoints.position(doc.history, initial) is None
    assert checkpoints.drop_reason(initial, False) == checkpoints.FELL_OUT


def test_capture_copies(flat_map):
    doc = flat_map
    snapshot = checkpoints.capture(doc)
    before = snapshot.heights.copy()
    doc.heights[3, 3] = 77
    np.testing.assert_array_equal(snapshot.heights, before)
    assert snapshot.shape == doc.heights.shape
    assert snapshot.layers is not None and snapshot.passability is not None
    assert all(len(value) == 4 for value in snapshot.objects.values())
    doc.errors["texture"] = "unreadable"
    try:
        broken = checkpoints.capture(doc)
    finally:
        del doc.errors["texture"]
    assert broken.layers is None and "texture" in broken.errors and broken.heights is not None


def test_evicted_counts_trimmed_entries(flat_map):
    doc = flat_map
    doc.history.max_entries = 2
    assert doc.history.evicted == 0
    for value in range(1, 6):
        edit(doc, value)
    assert len(doc.history._undo) == 2 and doc.history.evicted == 3


# -- the diff (M8 Decision 8) ------------------------------------------------------------

from dataclasses import replace

OBJECTS = {1: (0xA, 100.0, 100.0, 0.0), 2: (0xB, 200.0, 200.0, 0.0), 3: (0xC, 300.0, 300.0, 0.0)}


def world_of(snapshot):
    return snapshot.heights.astype(np.float32)


def test_diff_counts_and_colours(flat_map):
    before = replace(checkpoints.capture(flat_map), objects=dict(OBJECTS))
    heights, layers, passability = before.heights.copy(), before.layers.copy(), before.passability.copy()
    heights[4, 5] += 3
    passability[4, 5] = 1 if passability[4, 5] != 1 else 2
    layers[20, 26] = 1 if layers[20, 26] != 1 else 2
    objects = {1: OBJECTS[1], 3: (0xC, 300.5, 300.0, 0.0), 4: (0xD, 500.0, 500.0, 0.0)}
    after = replace(before, heights=heights, layers=layers, passability=passability, objects=objects)
    report = checkpoints.compute_diff(before, after, world_of(after), name="Base")
    assert (report.height_cells, report.slot_cells, report.code_cells) == (1, 1, 1)
    assert (report.added, report.removed, report.moved) == (1, 1, 1)
    assert report.not_compared == ()
    rgba = report.rgba
    assert rgba.shape == (*heights.shape, 4)
    assert tuple(rgba[4, 5]) == (255, 255, 255, 255)
    assert tuple(rgba[20, 26]) == (*checkpoints.SLOT_RGB, 255)
    for iy, ix in ((10, 10), (15, 15), (25, 25)):          # removed, moved, added: their 3 x 3 blocks
        assert all(tuple(rgba[r, c]) == (*checkpoints.OBJECT_RGB, 255)
                   for r in range(iy - 1, iy + 2) for c in range(ix - 1, ix + 2))
    assert rgba[0, 0, 3] == 0 and rgba[30, 2, 3] == 0
    assert len(report.vertices) and len(report.indices)
    assert report.summary == ('Since checkpoint "Base": 1 height, 1 slot and 1 passability cells changed; '
                              '1 objects added, 1 removed, 1 moved')


def test_single_plane_colours(flat_map):
    before = checkpoints.capture(flat_map)
    heights, passability = before.heights.copy(), before.passability.copy()
    heights[2, 2] += 1
    passability[6, 6] = 1 if passability[6, 6] != 1 else 2
    report = checkpoints.compute_diff(before, replace(before, heights=heights, passability=passability), None)
    assert tuple(report.rgba[2, 2]) == (*checkpoints.HEIGHT_RGB, 255)
    assert tuple(report.rgba[6, 6]) == (*checkpoints.CODE_RGB, 255)
    unchanged = checkpoints.compute_diff(before, before, None)
    assert not unchanged.rgba[..., 3].any() and not len(unchanged.vertices)


def test_not_compared_planes(flat_map):
    before = replace(checkpoints.capture(flat_map), objects=dict(OBJECTS))
    rows, cols = before.heights.shape
    grown = (rows + 2, cols + 2)
    after = replace(before, shape=grown, heights=np.ones(grown, before.heights.dtype),
                    layers=np.ones(grown, before.layers.dtype), passability=np.ones(grown, before.passability.dtype),
                    objects={**OBJECTS, 9: (0xE, 60.0, 60.0, 0.0)})
    report = checkpoints.compute_diff(before, after, world_of(after))
    assert report.not_compared == ("heights: the map's size changed", "layers: the map's size changed",
                                   "passability: the map's size changed")
    assert (report.height_cells, report.slot_cells, report.code_cells) == (0, 0, 0)
    assert report.added == 1 and report.rgba.shape == (*grown, 4)
    coloured = report.rgba[..., 3] > 0
    assert coloured.sum() == 9 and coloured[2:5, 2:5].all()   # only the added object's block
    assert report.summary.endswith("; not compared: heights: the map's size changed, layers: the map's size "
                                   "changed, passability: the map's size changed")
    for side in ("before", "after"):
        broken = replace(before, layers=None, errors=("texture",))
        pair = (broken, before) if side == "before" else (before, broken)
        layers = before.layers.copy()
        layers[3, 3] = 1 if layers[3, 3] != 1 else 2
        pair = (pair[0], replace(pair[1], layers=layers if pair[1].layers is not None else None))
        report = checkpoints.compute_diff(*pair, None)
        assert report.not_compared == ("layers: unreadable",), side
        assert report.slot_cells == 0 and not report.rgba[..., 3].any()
    # A snapshot that still holds the plane but names its error key.
    flagged = replace(before, errors=("texture",))
    layers = before.layers.copy()
    layers[3, 3] = 1 if layers[3, 3] != 1 else 2
    report = checkpoints.compute_diff(flagged, replace(before, layers=layers), None)
    assert report.not_compared == ("layers: unreadable",) and report.slot_cells == 0
    unreadable_objects = replace(before, objects={}, errors=("objects",))
    report = checkpoints.compute_diff(before, unreadable_objects, None)
    assert report.not_compared == ("objects: unreadable",) and report.removed == 0


def test_replace_type_is_removed_plus_added(flat_map):
    before = replace(checkpoints.capture(flat_map), objects={1: (0xA, 100.0, 100.0, 0.0)})
    for objects in ({7: (0xB, 100.0, 100.0, 0.0)}, {1: (0xB, 100.0, 100.0, 0.0)}):
        report = checkpoints.compute_diff(before, replace(before, objects=objects), None)
        assert (report.added, report.removed, report.moved) == (1, 1, 0)
    still = checkpoints.compute_diff(before, replace(before, objects={1: (0xA, 100.0005, 100.0, 0.0)}), None)
    assert (still.added, still.removed, still.moved) == (0, 0, 0)
