"""Brush and history checks run even when the the format kernel is absent."""

from types import SimpleNamespace

import numpy as np
import pytest

from tededit import brushes, kernel
from tededit.brushes import Brush, BrushRefused, weights
from tededit.document import MapDocument
from tededit.model import MapModel


@pytest.fixture
def make_document(monkeypatch, tmp_path):
    def make(heights=None, *, max_entries=200):
        if heights is None:
            heights = np.arange(81, dtype=np.int16).reshape(9, 9)*30
        heights = np.asarray(heights, dtype=np.int16)
        h, w = heights.shape
        model = MapModel(tmp_path / "numpy.ted", w, h, heights.astype(np.float32)*25/512,
                         np.zeros((h, w), dtype=np.uint8), np.ones((h, w), dtype=np.uint8)*73,
                         np.ones((h, w), dtype=np.uint16), tuple(f"L{i}" for i in range(64)))
        monkeypatch.setattr(kernel, "open_document", lambda *args: SimpleNamespace(
            original_bytes=b"synthetic", tree=None, model=model, heights=heights,
            height_scale=25/512, known_codes=frozenset((1, 2, 32, 128, 256)),
        ))
        return MapDocument(model.path, b"synthetic", max_entries=max_entries)
    return make


@pytest.mark.parametrize("shape", ["circle", "square"])
@pytest.mark.parametrize("falloff", ["constant", "linear", "smooth", "spherical"])
def test_weights_centre_edge_symmetry_clipping(shape, falloff):
    b = Brush(shape, 40, 1, falloff)
    r, c, w = weights(b, (80, 80), 9, 9)
    assert (r.start, r.stop, c.start, c.stop) == (2, 7, 2, 7)
    assert w.dtype == np.float32
    assert w[2, 2] == 1
    assert w[0, 2] == w[4, 2] == w[2, 0] == w[2, 4] == 0
    np.testing.assert_array_equal(w, w[::-1])
    np.testing.assert_array_equal(w, w[:, ::-1])
    np.testing.assert_array_equal(w, w.T)
    r2, c2, clipped = weights(b, (0, 0), 9, 9)
    assert (r2.start, r2.stop, c2.start, c2.stop) == (0, 3, 0, 3)
    np.testing.assert_array_equal(clipped, w[2:, 2:])
    assert weights(b, (-1000, -1000), 9, 9)[2].shape == (0, 0)
    assert weights(b, (1000, 1000), 9, 9)[2].shape == (0, 0)


@pytest.mark.parametrize("falloff, expected", [
    ("constant", 1), ("linear", .5), ("smooth", .5), ("spherical", np.sqrt(.75)),
])
def test_falloff_at_half_radius(falloff, expected):
    w = weights(Brush(radius=40, falloff=falloff), (40, 40), 5, 5)[2]
    assert w[2, 3] == pytest.approx(expected)
    if falloff == "smooth":
        w = weights(Brush(radius=80, falloff=falloff), (80, 80), 9, 9)[2]
        assert w[4, 7] == pytest.approx(.15625)


OPERATIONS = [
    (brushes.raise_height, {}, "heights"), (brushes.lower_height, {}, "heights"),
    (brushes.smooth, {}, "heights"), (brushes.flatten, {}, "heights"),
    (brushes.set_height, {"target": 0}, "heights"),
    (brushes.noise, {"seed": 77}, "heights"),
    (brushes.paint_texture_slot, {"slot": 3}, "layers"),
    (brushes.paint_passability, {"code": 256}, "passability"),
]


@pytest.mark.parametrize("operation, kwargs, name", OPERATIONS)
@pytest.mark.parametrize("centre", [(80, 80), (0, 0), (160, 160)])
def test_operations_only_change_weighted_cells(make_document, operation, kwargs, name, centre):
    initial = np.zeros((9, 9), dtype=np.int16)
    initial[4, 4], initial[0, 0], initial[8, 8] = 2000, 2000, 2000
    doc = make_document(initial)
    old = {p: getattr(doc, p).copy() for p in ("heights", "layers", "passability")}
    b = Brush(radius=55, strength=1, falloff="linear")
    r, c, w = weights(b, centre, 9, 9)
    mask = np.zeros((9, 9), dtype=bool)
    mask[r, c] = w > (.5 if name != "heights" else 0)
    changed = operation(doc, b, centre, **kwargs)
    actual = getattr(doc, name) != old[name]
    assert changed == np.count_nonzero(actual) > 0
    assert not np.any(actual & ~mask)
    for other in old.keys() - {name}:
        np.testing.assert_array_equal(getattr(doc, other), old[other])


def test_smooth_is_weighted_box_mean(make_document):
    a = np.zeros((5, 5), dtype=np.int16)
    a[2, 2] = 900
    doc = make_document(a)
    brushes.smooth(doc, Brush(radius=40, strength=.5, falloff="constant"), (40, 40))
    assert doc.heights[2, 2] == 500  # 900 + .5*(900/9 - 900)
    assert doc.heights[2, 1] == 50


def test_flatten_keeps_start_height_on_drag(make_document):
    doc = make_document()
    target = int(doc.heights[2, 2])
    doc.begin_stroke("Flatten")
    b = Brush(radius=21, strength=1, falloff="constant")
    brushes.flatten(doc, b, (40, 40))
    brushes.flatten(doc, b, (120, 120))
    doc.end_stroke()
    assert doc.heights[6, 6] == target
    assert doc.history.labels == ("Flatten",)


def test_noise_seed_and_window_independence(make_document):
    a, b, c = make_document(), make_document(), make_document()
    brush = Brush(radius=80, strength=20, falloff="linear")
    brushes.noise(a, brush, (80, 80), seed=17)
    brushes.noise(b, brush, (80, 80), seed=17)
    brushes.noise(c, brush, (80, 80), seed=18)
    np.testing.assert_array_equal(a.heights, b.heights)
    assert not np.array_equal(a.heights, c.heights)
    large = brushes._value_noise(slice(0, 9), slice(0, 9), 17)
    small = brushes._value_noise(slice(2, 5), slice(3, 7), 17)
    np.testing.assert_array_equal(small, large[2:5, 3:7])


def test_clamping_and_no_overflow(make_document):
    doc = make_document(np.array([[32767, -32768], [0, 0]]))
    b = Brush(radius=10, strength=100000, falloff="constant")
    brushes.raise_height(doc, b, (0, 0))
    brushes.lower_height(doc, b, (20, 0))
    assert doc.clamps == 2
    assert doc.heights[0].tolist() == [32767, -32768]
    brushes.set_height(doc, b, (0, 20), 1e6)
    assert doc.clamps == 3 and doc.heights[1, 0] == 32767


@pytest.mark.parametrize("slot", [-1, 64, True, 1.5])
def test_texture_slot_refused(make_document, slot):
    doc = make_document()
    with pytest.raises(BrushRefused):
        brushes.paint_texture_slot(doc, Brush(), (80, 80), slot)
    assert not doc.dirty


def test_empty_texture_refused(make_document):
    doc = make_document()
    doc.layer_names = ("",) + doc.layer_names[1:]
    with pytest.raises(BrushRefused, match="no texture name"):
        brushes.paint_texture_slot(doc, Brush(), (80, 80), 0)


@pytest.mark.parametrize("slot", [16, 40, 63])
def test_high_texture_slot_paints_and_undoes(make_document, slot):
    doc = make_document()
    before = doc.layers.copy()
    assert brushes.paint_texture_slot(doc, Brush(radius=10), (80, 80), slot) == 1
    assert doc.layers[4, 4] == slot
    assert doc.undo()
    np.testing.assert_array_equal(doc.layers, before)


@pytest.mark.parametrize("code", [4, 8, 0, 3, 65535, True, 2.0])
def test_passability_refused(make_document, code):
    doc = make_document()
    with pytest.raises(BrushRefused):
        brushes.paint_passability(doc, Brush(), (80, 80), code)
    assert not doc.dirty


def test_stroke_restores_exact_planes_and_only_stores_bounds(make_document):
    doc = make_document()
    before = doc._snapshots()
    calls = []
    doc.callbacks.append(lambda changed: calls.append(changed.dirty))
    doc.begin_stroke("Mixed drag")
    brush = Brush(radius=21, falloff="constant")
    for centre in ((40, 40), (60, 60), (80, 80)):
        brushes.raise_height(doc, brush, centre)
        brushes.paint_texture_slot(doc, brush, centre, 3)
        brushes.paint_passability(doc, brush, centre, 32)
    assert not doc.can_undo
    doc.end_stroke()
    after = doc._snapshots()
    assert doc.history.undo_label == "Mixed drag"
    assert len(doc.history._undo) == 1
    for change in doc.history._undo[0].planes.values():
        assert change.before.shape == change.after.shape == (5, 5)
    assert doc.undo() and not doc.dirty
    for p in before:
        np.testing.assert_array_equal(getattr(doc, p), before[p])
    assert doc.history.redo_label == "Mixed drag"
    assert doc.redo() and doc.dirty
    for p in after:
        np.testing.assert_array_equal(getattr(doc, p), after[p])
    assert len(calls) == 12      # 9 stamps, the closing change at end_stroke, undo, redo
    assert doc.undo()
    doc.begin_stroke("New drag")
    assert not doc.can_redo
    doc.end_stroke()


def test_noop_drag_and_memory_cap(make_document):
    doc = make_document(max_entries=2)
    b = Brush(radius=10, falloff="constant")
    start = doc.heights.copy()
    for i in range(3):
        doc.begin_stroke(str(i))
        brushes.raise_height(doc, b, (40, 40))
        doc.end_stroke()
    assert doc.history.labels == ("1", "2")
    assert doc.undo() and doc.undo() and not doc.undo()
    assert doc.heights[2, 2] != start[2, 2]
    zero = make_document(max_entries=0)
    brushes.raise_height(zero, b, (40, 40))
    assert zero.dirty and not zero.can_undo
    same = make_document()
    same.begin_stroke("Cancel out")
    brushes.raise_height(same, b, (40, 40))
    brushes.lower_height(same, b, (40, 40))
    assert not same.end_stroke() and not same.can_undo and not same.dirty


def test_readonly_light_and_viewer_snapshot(make_document):
    doc = make_document()
    with pytest.raises(ValueError):
        doc.light[0, 0] = 0
    with pytest.raises(ValueError):
        doc.light.setflags(write=True)
    model = doc.to_model()
    assert model.heights.dtype == np.float32
    np.testing.assert_array_equal(model.heights, doc.heights.astype(np.float32)*25/512)
    model.layers[0, 0] = 10
    assert doc.layers[0, 0] == 0


def test_no_edit_save_never_calls_kernel_or_touches_disk(make_document, monkeypatch):
    doc = make_document()
    doc.path.write_bytes(b"original")
    def unexpected(*args, **kwargs):
        pytest.fail("no-op save must not stage or install")
    monkeypatch.setattr(kernel, "stage_document", unexpected)
    monkeypatch.setattr(kernel, "install_document", unexpected)
    result = doc.save(recompute_lighting=True)
    assert not result.written and result.changed_planes == ()
    assert not result.lighting_recomputed and result.backup_path is None
    assert doc.path.read_bytes() == b"original"


@pytest.mark.parametrize("kwargs", [
    {"shape": "triangle"}, {"radius": 0}, {"radius": float("nan")},
    {"strength": -1}, {"strength": float("inf")}, {"falloff": "unknown"},
])
def test_invalid_brush(kwargs):
    with pytest.raises(ValueError):
        Brush(**kwargs)
