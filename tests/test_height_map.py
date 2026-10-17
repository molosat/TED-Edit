"""Height Map adapter and ordered document replay on synthetic kernel maps."""

import numpy as np
import pytest

from tededit import brushes, kernel
from tededit.brushes import Brush
from tededit.document import MapDocument
from test_document_save import make_map, fx
from test_map_transform import canvas_map
from editing_helpers import app, flat_map, hub, png_65x65, prompts  # noqa: F401


def test_png_of_other_size_asks_and_cancel_is_a_no_op(hub, flat_map, png_65x65, prompts):
    prompts.answers.append("No")
    assert hub.height.load_png(str(png_65x65)) is False
    assert prompts.asked[-1] == ("ask", "Resize map", "The image is 65 × 65; the map is 33 × 33. Resize the map to the image?")
    assert flat_map.history.labels == () and not flat_map.dirty


@pytest.fixture
def height_map(make_map):
    doc, raw = make_map(3, 2, lighting=True)
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    objects = tree.find_all((("c", 1), ("c", 0x102), ("c", 1)))[0]
    objects.body.children.extend(fmt.parse(fx.modern_object_record(
        11, 1234, (10, 10, 55), (0, 0, 30))).roots)
    raw = tree.to_bytes(use_cache=False)
    plane = np.array([[-512, 0, 512], [1024, 1536, 2048]], dtype=np.int16)
    raw = kernel.stage_document(raw, {"heights": plane})
    doc.path.write_bytes(raw)
    return MapDocument(doc.path), raw


def state(doc):
    return (doc.preview_bytes, doc.heights.shape, doc.heights.tobytes(), doc.objects,
            doc.light.tobytes(), doc._lit_heights.tobytes(), tuple(doc.pending_operations),
            doc.history.labels, doc.can_redo, doc.dirty, doc.lighting_stale)


def test_wrappers_orientation_and_export_shape(height_map):
    doc, raw = height_map
    hm = kernel.import_kernel_module("ted_heightmap")
    assert kernel.height_range(raw) == hm.height_range(raw) == (-25, 100)
    rows = [[0, 255, 0], [255, 0, 255]]
    operation = kernel.MapTransformOperation("heightmap_load", hmin=-25, hmax=50,
                                            red=bytes(np.array(rows, dtype=np.uint8).ravel()),
                                            red_width=3, red_height=2)
    result, deleted = kernel.stage_map_transform(raw, operation)
    assert result == hm.import_heights(raw, rows, -25, 50) and deleted == []
    opened = kernel.open_document(doc.path, result)
    np.testing.assert_array_equal(opened.heights, [[1024, -512, 1024], [-512, 1024, -512]])
    exported = kernel.export_heights(result)
    assert exported == rows == hm.export_heights(result)
    assert np.asarray(exported).shape == (doc.height, doc.width)
    assert all(0 <= red <= 255 for row in exported for red in row)
    assert hm.import_heights(result, exported, *kernel.height_range(result)) == result


def test_pixels_are_owned_by_immutable_intent(height_map):
    doc, _ = height_map
    red = np.array([[0, 255, 0], [255, 0, 255]], dtype=np.uint8)
    doc.load_height_map(red, -25, 50)
    operation = doc.pending_operations[-1]
    assert isinstance(operation.red, bytes) and operation.red == red.tobytes()
    assert (operation.red_width, operation.red_height) == (3, 2)
    red[:] = 42
    assert operation.red != red.tobytes()
    buffer = bytearray(operation.red)
    copied = kernel.MapTransformOperation("heightmap_load", red=buffer)
    buffer[0] = 42
    assert copied.red == operation.red


@pytest.mark.parametrize("kind", ["load", "recompute"])
def test_transform_objects_undo_redo_save_byte_parity(height_map, kind):
    doc, raw = height_map
    hm = kernel.import_kernel_module("ted_heightmap")
    before = state(doc)
    old_light, old_lit = doc.light.copy(), doc._lit_heights.copy()
    if kind == "load":
        rows = np.array([[0, 255, 85], [170, 0, 255]], dtype=np.uint8)
        expected = hm.import_heights(raw, rows, 100, 400)
        old_passability = doc.passability.copy()
        assert doc.load_height_map(rows, 100, 400) == (True, False)
        assert (doc.width, doc.height) == (3, 2)
        np.testing.assert_array_equal(doc.passability, old_passability)
        assert doc.load_height_map(rows, 100, 400) == (False, False)
    else:
        expected = hm.recompute_heights(raw, 100, 400)
        assert doc.recompute_height_map(100, 400)
        np.testing.assert_array_equal(doc.heights, [[2048, 3276, 4505], [5734, 6963, 8192]])
    assert doc.preview_bytes == expected
    assert doc.objects == kernel.open_document(doc.path, expected).model.objects
    assert doc.objects[0].position[2] != before[3][0].position[2]
    assert doc.objects[0].position[:2] == (10, 10)
    assert doc.objects[0].rotation == before[3][0].rotation
    np.testing.assert_array_equal(doc.light, old_light)
    np.testing.assert_array_equal(doc._lit_heights, old_lit)
    assert doc.lighting_stale and len(doc.history.labels) == 1
    after = state(doc)
    assert doc.undo() and state(doc)[:7] == before[:7] and not doc.dirty
    assert doc.redo() and state(doc) == after
    assert doc.save(recompute_lighting=False).written
    assert doc.path.read_bytes() == expected == MapDocument(doc.path).preview_bytes
    assert MapDocument(doc.path).objects == doc.objects
    assert doc.undo() and doc.heights.tobytes() == before[2] and doc.objects == before[3]
    assert doc.redo() and doc.preview_bytes == expected and not doc.dirty


def test_recompute_preserves_object_offset_above_ground(height_map):
    doc, _ = height_map
    # Ground at (10, 10) averages samples -512, 0, 1024, 1536: 25 world units.
    # The initial object is 30 above it. Map the terrain 25..150 (a +50 shift).
    doc.recompute_height_map(25, 150)
    assert doc.objects[0].position == (10, 10, 105)


@pytest.mark.parametrize("red", [
    np.zeros((2, 3, 1), dtype=np.uint8), np.zeros((1, 3), dtype=np.uint8),
    np.zeros((2, 1), dtype=np.uint8), np.zeros((0, 3), dtype=np.uint8),
    np.zeros(3, dtype=np.uint8), np.array(0), np.zeros((2, 3), dtype=float),
    np.zeros((2, 3), dtype=bool), np.full((2, 3), -1), np.full((2, 3), 256),
    [[0, 1], [0]],
])
def test_invalid_image_preserves_redo_and_all_state(height_map, red):
    doc, raw = height_map
    doc.recompute_height_map(100, 400)
    doc.undo()
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal) as caught:
        doc.load_height_map(red, 0, 1)
    assert caught.value.error_class == "invalid-image"
    assert state(doc) == before and doc.path.read_bytes() == raw


@pytest.mark.parametrize("width,height,pixels", [(0, 0, b""), (3, 2, b"\x00" * 5),
                                                  (3, 2, b"\x00" * 7), (1, 6, b"\x00" * 6)])
def test_operation_invalid_image_shape_is_wrapped(height_map, width, height, pixels):
    _, raw = height_map
    operation = kernel.MapTransformOperation("heightmap_load", red=pixels,
                                            red_width=width, red_height=height)
    with pytest.raises(kernel.WriteRefusal, match="invalid-image") as caught:
        kernel.stage_map_transform(raw, operation)
    assert caught.value.error_class == "heightmap-refused"


@pytest.mark.parametrize("shape", [(20, 33), (96, 70), (62, 62)])
def test_image_mismatch_resize_refresh_undo_redo_save(canvas_map, shape):
    doc, raw = canvas_map()
    before = state(doc)
    old_planes = {name: getattr(doc, name).copy() for name in ("heights", "layers", "passability")}
    rows = (np.arange(shape[0] * shape[1]).reshape(shape) % 256).astype(np.uint8)
    hm = kernel.import_kernel_module("ted_heightmap")
    expected = hm.import_heights(raw, rows, 0, 100)
    dimensions = tuple(31 * ((n - 2) // 31 + 1) + 1 for n in reversed(shape))
    resized = dimensions != (63, 63)
    assert doc.load_height_map(rows, 0, 100) == (True, resized)
    assert (doc.width, doc.height) == dimensions
    assert doc.heights.shape == doc.passability.shape == dimensions[::-1]
    assert np.all(doc.passability == 2)
    assert doc.preview_bytes == expected and len(doc.history.labels) == 1
    opened = kernel.open_document(doc.path, expected)
    np.testing.assert_array_equal(doc.heights, opened.heights)
    np.testing.assert_array_equal(doc.layers, opened.model.layers)
    assert doc.objects == opened.model.objects
    assert doc.objects[0].position[:2] == before[3][0].position[:2]
    assert doc.objects[0].position[2] != before[3][0].position[2]
    after = state(doc)
    assert doc.undo() and (doc.width, doc.height) == (63, 63)
    assert state(doc)[:7] == before[:7] and not doc.dirty
    for name, plane in old_planes.items():
        np.testing.assert_array_equal(getattr(doc, name), plane)
    assert doc.redo() and (doc.width, doc.height) == dimensions and state(doc) == after
    assert doc.save(recompute_lighting=False).written
    assert doc.path.read_bytes() == expected
    assert doc.undo() and doc.preview_bytes == raw and (doc.width, doc.height) == (63, 63)
    assert doc.redo() and doc.preview_bytes == expected and (doc.width, doc.height) == dimensions


def test_image_above_canvas_cap_refused_atomically(height_map):
    doc, _ = height_map
    doc.recompute_height_map(25, 150)
    doc.undo()
    before = state(doc)
    cap = kernel.import_kernel_module("ted_canvas").PATCH_CAP
    with pytest.raises(kernel.WriteRefusal, match="image-too-large") as caught:
        doc.load_height_map(np.zeros((2, 31 * cap + 2), dtype=np.uint8), 0, 100)
    assert caught.value.error_class == "heightmap-refused" and state(doc) == before


@pytest.mark.parametrize("kind", ["load", "recompute"])
def test_kernel_refusal_is_wrapped_and_atomic(height_map, kind):
    doc, _ = height_map
    doc.recompute_height_map(25, 150)
    doc.undo()
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal, match="height-out-of-range") as caught:
        if kind == "load":
            doc.load_height_map(np.full((2, 3), 255, dtype=np.uint8), 0, 2000)
        else:
            doc.recompute_height_map(0, 2000)
    assert caught.value.error_class == "heightmap-refused" and state(doc) == before


def test_range_includes_brush_and_current_stroke_without_state_change(height_map):
    doc, raw = height_map
    doc.begin_stroke("Raise")
    brushes.raise_height(doc, Brush(radius=100, strength=200, falloff="constant"), (20, 20))
    before = state(doc)
    expected = kernel.stage_operations(raw, doc.pending_operations)
    assert doc.preview_bytes == raw
    assert doc.height_range() == kernel.height_range(expected) == (175, 300)
    assert state(doc) == before and doc.history.stroke is not None
    doc.end_stroke()
    doc.undo()
    assert doc.height_range() == (-25, 100)


def test_brush_load_recompute_brush_order_at_save(height_map):
    doc, raw = height_map
    brushes.raise_height(doc, Brush(radius=25, strength=10), (20, 20))
    expected = kernel.stage_operations(raw, doc.pending_operations)
    rows = np.array([[0, 255, 0], [255, 0, 255]], dtype=np.uint8)
    hm = kernel.import_kernel_module("ted_heightmap")
    expected = hm.import_heights(expected, rows, 0, 50)
    doc.load_height_map(rows, 0, 50)
    expected = hm.recompute_heights(expected, -25, 100)
    doc.recompute_height_map(-25, 100)
    brushes.lower_height(doc, Brush(radius=25, strength=5), (20, 20))
    expected = kernel.stage_operations(expected, [doc.pending_operations[-1]])
    assert len(doc.history.labels) == 4
    assert doc.save().written and doc.path.read_bytes() == expected


@pytest.mark.parametrize("kind", ["load", "recompute"])
def test_active_stroke_and_space_refused(height_map, kind):
    doc, _ = height_map
    def command():
        if kind == "load":
            return doc.load_height_map(np.zeros((2, 3), dtype=np.uint8), 0, 50)
        return doc.recompute_height_map(0, 50)
    doc.begin_stroke("Active")
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal) as caught:
        command()
    assert caught.value.error_class == "active-stroke" and state(doc) == before
    doc.end_stroke()
    doc.kind = "space"
    before = state(doc)
    with pytest.raises(kernel.WriteRefusal) as caught:
        command()
    assert caught.value.error_class == "read-only-map" and state(doc) == before
