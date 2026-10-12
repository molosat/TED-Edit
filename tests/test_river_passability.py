"""River computation uses preview tracks and the undoable passability plane."""
import numpy as np
import pytest

from tededit import kernel
from tededit.document import MapDocument
from test_features import feature_map, settings_map


def river_track(doc):
    doc.new_track([(0, 10, 0), (30, 20, 0), (60, 50, 0)])
    index = len(doc.tracks) - 1
    doc.set_track_properties(index, track_type=2)
    return index


def kernel_cells(doc, index):
    tree = kernel.import_kernel_module("ted_format").parse(doc.preview_bytes)
    track = kernel.import_kernel_module("ted_tracks").read_tracks(tree).tracks[index]
    height, width = doc.passability.shape
    return kernel.import_kernel_module("ted_river_passability").river_cells_for_track(track, width, height)


def state(doc):
    return (doc.preview_bytes, tuple(doc.pending_operations), doc.can_undo, doc.can_redo, doc.dirty)


def test_apply_exact_cells_history_save(feature_map):
    doc, _ = feature_map
    index = river_track(doc)
    doc.save()
    # A pending point edit must be used rather than the saved track.
    doc.move_control_point(index, 1, 40, 30, 0)
    before = doc.passability.copy()
    expected = before.copy()
    cells = kernel_cells(doc, index)
    assert cells and len(cells) < before.size
    for row, column in cells:
        expected[row, column] = 0x20
    preview = doc.preview_bytes
    assert doc.apply_river_passability(index) == len(cells)
    np.testing.assert_array_equal(doc.passability, expected)
    assert doc.preview_bytes == preview and doc.dirty
    assert doc.history.undo_label == "Apply river passability"
    after = state(doc)
    assert doc.apply_river_passability(index) is False
    assert state(doc) == after
    assert doc.undo()
    np.testing.assert_array_equal(doc.passability, before)
    assert doc.redo()
    np.testing.assert_array_equal(doc.passability, expected)
    result = doc.save()
    assert result.changed_planes == ("passability",)
    np.testing.assert_array_equal(MapDocument(doc.path).passability, expected)
    assert doc.undo()
    np.testing.assert_array_equal(doc.passability, before)
    assert doc.redo()
    np.testing.assert_array_equal(doc.passability, expected)


@pytest.mark.parametrize("refusal", ["not-river-track", "read-only-map", "plane-unavailable"])
def test_refusal_is_atomic(feature_map, refusal):
    doc, _ = feature_map
    index = river_track(doc)
    doc.undo()  # non-river, with a redo entry to preserve
    if refusal == "read-only-map":
        doc.heights = None
    elif refusal == "plane-unavailable":
        doc.passability = None
    before = state(doc)
    plane = None if doc.passability is None else doc.passability.copy()
    with pytest.raises(kernel.WriteRefusal) as caught:
        doc.apply_river_passability(index)
    assert caught.value.error_class == refusal
    assert state(doc) == before
    if plane is not None:
        np.testing.assert_array_equal(doc.passability, plane)


def test_fewer_than_three_points_is_noop(feature_map):
    doc, _ = feature_map
    index = river_track(doc)
    doc.delete_control_point(index, 2)
    before, plane = state(doc), doc.passability.copy()
    assert doc.apply_river_passability(index) is False
    assert state(doc) == before
    np.testing.assert_array_equal(doc.passability, plane)
