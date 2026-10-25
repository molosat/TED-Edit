"""Exact write-surface tests using only synthetic kernel fixture bytes."""

import struct
import sys

import numpy as np
import pytest

from tededit import brushes, kernel
from tededit.brushes import Brush
from tededit.document import MapDocument, SaveRefused

try:
    kernel_tools = kernel.locate_kernel()
except kernel.KernelNotFound as exc:
    pytest.skip(str(exc), allow_module_level=True)

sys.path.insert(0, str(kernel_tools / "tests"))
import ted_fixtures as fx


@pytest.fixture
def make_map(tmp_path):
    def make(width=7, height=5, *, lighting=False, names=None, kind=1):
        count = width*height
        samples = [(i*512) % 16000 - 8000 for i in range(count)]
        cells = [(h & 0xFFFF) | ((i % 16) << 16) | (((40 + i) % 256) << 24)
                 for i, h in enumerate(samples)]
        layers = fx.layer_list(fx.retail_like_names() if names is None else names)
        extra = fx.passability_chunk(([1, 2, 32, 128, 256, 4]*count)[:count])
        if lighting:
            props = b"".join((
                fx.mini(0, struct.pack("<I", width)), fx.mini(1, struct.pack("<I", height)),
                fx.mini(0x16, struct.pack("<I", 0)), fx.mini(0x15, struct.pack("<f", 0)),
                fx.mini(0x11, b"\x00"),
            ))
            grid = fx.chunk(0x101, fx.chunk(0, props) + layers
                            + fx.chunk(5, struct.pack(f"<{count}I", *cells)))
            env = fx.chunk(0x100, fx.chunk(4, fx.chunk(6,
                fx.mini(0x0B, struct.pack("<f", np.pi/2))
                + fx.mini(0x08, struct.pack("<f", 0))))
                + fx.chunk(8, fx.mini(0x25, struct.pack("<I", 0))))
            extra += env
        else:
            grid = fx.height_grid(width, height, cells=cells, layers=layers)
        raw = fx.land_map(grid=grid, extra_terrain=extra, kind=kind)
        path = tmp_path / "map.ted"
        path.write_bytes(raw)
        return MapDocument(path), raw
    return make


def mini_header_offset(raw, chunk_offset, mini_id):
    """The file offset of the first ``mini_id`` mini's header in the mini
    chunk at ``chunk_offset``, framed from the bytes (no kernel span)."""
    size = struct.unpack_from("<I", raw, chunk_offset + 4)[0] & 0x7FFFFFFF
    pos, end = chunk_offset + 8, chunk_offset + 8 + size
    while pos < end:
        if raw[pos] == mini_id:
            return pos
        pos += 2 + raw[pos + 1]
    raise AssertionError(f"no mini {mini_id:#x}")


def sample_offset(raw):
    m = kernel._modules()
    tree = m.format.parse(raw)
    return tree.find_all((("c", 1), ("c", 0x101), ("c", 5)))[0].src_span.offset+8


def assert_only_offsets(before, after, allowed):
    assert len(before) == len(after)
    actual = {i for i, (a, b) in enumerate(zip(before, after)) if a != b}
    assert actual and actual <= set(allowed)


@pytest.mark.parametrize("width,height", [(33, 33), (257, 257)])
def test_make_map_scales_with_bounded_high_byte(make_map, width, height):
    doc, raw = make_map(width, height, lighting=True)
    count = width * height
    cells = struct.unpack_from(f"<{count}I", raw, sample_offset(raw))
    assert doc.heights.shape == (height, width)
    assert [cell >> 24 for cell in cells] == [(40 + i) % 256 for i in range(count)]
    assert [cell & 0xFFFF for cell in cells] == [((i * 512) % 16000 - 8000) & 0xFFFF for i in range(count)]
    assert [(cell >> 16) & 0xFF for cell in cells] == [i % 16 for i in range(count)]


def test_open_bytes_and_exact_planes(make_map):
    doc, raw = make_map()
    other = MapDocument.from_bytes(raw, doc.path)
    assert other.original_bytes == raw and not other.dirty
    assert other.heights.dtype == np.int16
    assert other.layers.dtype == np.uint8 and other.passability.dtype == np.uint16
    assert other.passability.flags.c_contiguous
    np.testing.assert_array_equal(other.heights, doc.heights)
    assert other.errors == {}
    np.testing.assert_array_equal(other.to_model().heights, kernel.load_map(doc.path).heights)


def test_height_save_exact_and_backup_undo_after_save(make_map):
    doc, raw = make_map()
    initial = doc.heights.copy()
    brushes.raise_height(doc, Brush(radius=55, strength=25), (60, 40))
    expected = doc.heights.copy()
    result = doc.save()
    after = doc.path.read_bytes()
    off = sample_offset(raw)
    assert_only_offsets(raw, after, [off+4*i+b for i in range(doc.width*doc.height) for b in (0, 1)])
    assert result.written and result.changed_planes == ("heights",)
    assert result.cell_counts == {"heights": int(np.count_nonzero(initial != expected))}
    assert result.lighting_stale and not result.lighting_recomputed
    assert result.backup_path.suffix == ".bak" and result.backup_path.read_bytes() == raw
    m = kernel._modules()
    grid = m.terrain.read_height_grid(m.format.parse(after))
    np.testing.assert_array_equal(np.asarray(grid.s16_values).reshape(doc.height, doc.width), expected)
    assert not doc.dirty and doc.lighting_stale
    assert not doc.save().written
    assert doc.undo() and doc.dirty
    np.testing.assert_array_equal(doc.heights, initial)
    assert doc.redo() and not doc.dirty
    assert doc.undo()
    second = doc.save()
    assert second.backup_path != result.backup_path
    assert second.backup_path.read_bytes() == after
    assert doc.path.read_bytes() == raw


def test_texture_save_changes_only_byte_2(make_map):
    doc, raw = make_map()
    brushes.paint_texture_slot(doc, Brush(radius=55, falloff="constant"), (60, 40), 3)
    result = doc.save(backup=False)
    off = sample_offset(raw)
    assert_only_offsets(raw, doc.path.read_bytes(), [off+4*i+2 for i in range(doc.width*doc.height)])
    assert result.changed_planes == ("layers",) and result.backup_path is None
    assert not result.lighting_stale
    np.testing.assert_array_equal(kernel.load_map(doc.path).layers, doc.layers)


def test_passability_save_changes_only_transposed_chunk(make_map):
    doc, raw = make_map()
    before = doc.passability.copy()
    brushes.paint_passability(doc, Brush(radius=55, falloff="constant"), (60, 40), 256)
    result = doc.save()
    m = kernel._modules()
    node = m.format.parse(raw).find_all(m.passability.PASSABILITY_PATH)[0]
    selected = np.flatnonzero((before != doc.passability).T.ravel())
    allowed = [node.src_span.offset+8+4*int(i)+b for i in selected for b in range(4)]
    assert_only_offsets(raw, doc.path.read_bytes(), allowed)
    assert result.changed_planes == ("passability",)
    np.testing.assert_array_equal(kernel.load_map(doc.path).passability, doc.passability)


def test_mixed_save_and_followup_use_new_saved_baseline(make_map):
    doc, raw = make_map()
    b = Brush(radius=55, falloff="constant")
    doc.begin_stroke("All planes")
    brushes.raise_height(doc, b, (60, 40))
    brushes.paint_texture_slot(doc, b, (60, 40), 7)
    brushes.paint_passability(doc, b, (60, 40), 128)
    doc.end_stroke()
    result = doc.save()
    assert result.changed_planes == ("heights", "layers", "passability")
    loaded = kernel.load_map(doc.path)
    np.testing.assert_array_equal(loaded.heights, doc.to_model().heights)
    np.testing.assert_array_equal(loaded.layers, doc.layers)
    np.testing.assert_array_equal(loaded.passability, doc.passability)
    saved = doc.path.read_bytes()
    assert doc.original_bytes == saved
    brushes.paint_texture_slot(doc, b, (20, 20), 12)
    second = doc.save()
    off = sample_offset(saved)
    assert_only_offsets(saved, doc.path.read_bytes(), [off+4*i+2 for i in range(doc.width*doc.height)])
    assert second.changed_planes == ("layers",) and second.lighting_stale


@pytest.mark.parametrize("gate", ["differential_gate", "differential_gate_multi", "kernel_gate", "registry_gate"])
def test_gate_failure_preserves_file_and_document(make_map, monkeypatch, gate):
    doc, raw = make_map()
    brushes.raise_height(doc, Brush(), (60, 40))
    m = kernel._modules()
    def refuse(*args, **kwargs):
        raise m.terrain.TerrainRefusal("forced-gate", "test refusal")
    monkeypatch.setattr(m.sculpt, gate, refuse)
    with pytest.raises(SaveRefused) as caught:
        doc.save()
    assert caught.value.error_class == "forced-gate"
    assert doc.path.read_bytes() == doc.original_bytes == raw
    assert doc.dirty and not list(doc.path.parent.glob("*.bak"))


def test_lighting_calls_actual_kernel_bake_and_only_changes_declared_bytes(make_map, monkeypatch):
    doc, raw = make_map(5, 5, lighting=True)
    brushes.raise_height(doc, Brush(radius=35, strength=25), (40, 40))
    m = kernel._modules()
    bake = m.rotate.compute_terrain_shadows
    calls = []
    def spy(tree):
        calls.append(tree)
        return bake(tree)
    monkeypatch.setattr(m.rotate, "compute_terrain_shadows", spy)
    result = doc.save(recompute_lighting=True)
    assert len(calls) == 1
    assert result.lighting_recomputed and not result.lighting_stale
    assert not doc.lighting_stale
    off = sample_offset(raw)
    props = m.format.parse(raw).find_all((("c", 1), ("c", 0x101), ("c", 0)))[0]
    flag_at = mini_header_offset(raw, props.src_span.offset, 0x11) + 2
    after = doc.path.read_bytes()
    assert after[flag_at] == 1
    allowed = [off+4*i+b for i in range(25) for b in (0, 1, 3)] + [flag_at]
    assert_only_offsets(raw, after, allowed)
    np.testing.assert_array_equal(kernel.load_map(doc.path).light, doc.light)
    assert doc.undo() and doc.dirty and doc.lighting_stale


def test_lighting_kernel_refusal_does_not_install(make_map):
    doc, raw = make_map()  # rectangular, missing water/environment inputs
    brushes.raise_height(doc, Brush(), (60, 40))
    with pytest.raises(SaveRefused) as caught:
        doc.save(recompute_lighting=True)
    assert caught.value.error_class == "ValueError"
    assert doc.path.read_bytes() == raw and doc.dirty


def test_source_change_refuses_and_save_as_backs_up_destination(make_map, tmp_path):
    doc, raw = make_map()
    brushes.raise_height(doc, Brush(), (60, 40))
    doc.path.write_bytes(b"externally changed")
    with pytest.raises(SaveRefused, match="source-changed"):
        doc.save()
    assert doc.path.read_bytes() == b"externally changed"
    target = tmp_path / "copy.ted"
    target.write_bytes(b"previous target")
    result = doc.save(target)
    assert result.backup_path.read_bytes() == b"previous target"
    assert doc.path == target and not doc.dirty


def test_save_as_new_file_and_clamp_accounting(make_map, tmp_path):
    doc, raw = make_map()
    brushes.raise_height(doc, Brush(radius=10, strength=1e6), (0, 0))
    assert doc.clamps == 1
    result = doc.save(tmp_path / "new.ted")
    assert result.clamps == 1 and result.backup_path is None and doc.clamps == 0
    assert doc.heights[0, 0] == 32767


@pytest.mark.parametrize("plane, value, error", [
    ("layers", 64, "layer-slot-out-of-range"),
    ("passability", 4, "invalid-passability-code"),
    ("passability", 3, "invalid-passability-code"),
])
def test_direct_array_edits_cannot_bypass_authoring_constraints(make_map, plane, value, error):
    doc, raw = make_map()
    getattr(doc, plane)[0, 0] = value
    with pytest.raises(SaveRefused) as caught:
        doc.save()
    assert caught.value.error_class == error
    assert doc.path.read_bytes() == raw


def test_empty_slot_and_unverified_writer_refuse(make_map, monkeypatch):
    doc, raw = make_map(names=fx.retail_like_names((3, "")))
    doc.layers[0, 0] = 3
    with pytest.raises(SaveRefused, match="layer-slot-empty"):
        doc.save()
    assert doc.path.read_bytes() == raw
    doc, raw = make_map()
    brushes.raise_height(doc, Brush(), (60, 40))
    monkeypatch.setattr(kernel._modules().terrain, "TERRAIN_HEIGHT_WRITE_VERIFIED", False)
    with pytest.raises(SaveRefused, match="unverified|not verified"):
        doc.save()
    assert doc.path.read_bytes() == raw


@pytest.mark.parametrize("slot", [16, 40, 63])
def test_stage_high_named_slot_changes_only_layer_byte(make_map, slot):
    doc, raw = make_map()
    assert len(doc.layer_names) == 64 and doc.layer_names[slot]
    plane = doc.layers.copy()
    plane[0, 0] = slot
    staged = kernel.stage_document(raw, {"layers": plane})
    assert_only_offsets(raw, staged, [sample_offset(raw) + 2])
    reread = MapDocument.from_bytes(staged, doc.path)
    assert reread.layers[0, 0] == slot


def test_stage_high_unnamed_slot_refuses(make_map):
    doc, raw = make_map(names=fx.retail_like_names((40, "")))
    plane = doc.layers.copy()
    plane[0, 0] = 40
    with pytest.raises(kernel._modules().paint.LayerRefusal) as caught:
        kernel.stage_document(raw, {"layers": plane})
    assert caught.value.error_class == "layer-slot-empty"
    assert doc.path.read_bytes() == raw


def test_space_with_readable_terrain_still_refuses_edit_save(make_map):
    doc, raw = make_map(kind=2)
    brushes.raise_height(doc, Brush(), (60, 40))
    with pytest.raises(SaveRefused, match="terrain-unavailable"):
        doc.save()
    assert doc.path.read_bytes() == raw


@pytest.mark.parametrize("plane, operation, kwargs", [
    ("heights", brushes.raise_height, {}),
    ("layers", brushes.paint_texture_slot, {"slot": 3}),
    ("passability", brushes.paint_passability, {"code": 256}),
])
def test_only_changed_writer_and_cli_gate_order(make_map, monkeypatch, plane, operation, kwargs):
    doc, raw = make_map()
    operation(doc, Brush(), (60, 40), **kwargs)
    m = kernel._modules()
    events = []
    writer_modules = {"heights": m.terrain, "layers": m.terrain, "passability": m.passability}
    writers = {"heights": "write_height_grid", "layers": "write_layer_indices",
               "passability": "write_passability_grid"}
    def wrap(module, name, label):
        original = getattr(module, name)
        def spy(*args, **kwargs):
            events.append(label)
            return original(*args, **kwargs)
        monkeypatch.setattr(module, name, spy)
    for name, writer in writers.items():
        wrap(writer_modules[name], writer, name)
    wrap(m.sculpt, "differential_gate", "differential")
    wrap(m.sculpt, "kernel_gate", "kernel")
    registry_module = {"heights": m.sculpt, "layers": m.paint, "passability": m.passability}[plane]
    wrap(registry_module, "registry_gate", "registry")
    doc.save()
    assert events == [plane, "differential", "kernel", "registry"]


def test_lighting_differential_refuses_bake_overreach(make_map, monkeypatch):
    doc, raw = make_map(5, 5, lighting=True)
    brushes.raise_height(doc, Brush(radius=35), (40, 40))
    m = kernel._modules()
    bake = m.rotate.compute_terrain_shadows
    def corrupt(tree):
        bake(tree)
        node = tree.find_all((("c", 1), ("c", 0x101), ("c", 5)))[0]
        payload = bytearray(node.body.payload)
        payload[2] ^= 1  # texture is outside the lighting surface
        node.body.payload = bytes(payload)
    monkeypatch.setattr(m.rotate, "compute_terrain_shadows", corrupt)
    with pytest.raises(SaveRefused, match="differential-gate"):
        doc.save(recompute_lighting=True)
    assert doc.path.read_bytes() == raw
    assert not list(doc.path.parent.glob("*.bak"))


def test_height_edit_on_partial_map_and_active_stroke_refusal(tmp_path):
    path = tmp_path / "partial.ted"
    raw = fx.land_map(grid=fx.height_grid(3, 2))
    path.write_bytes(raw)
    doc = MapDocument(path)
    assert doc.passability is None and "texture" in doc.errors
    doc.begin_stroke("Raise")
    brushes.raise_height(doc, Brush(), (20, 20))
    with pytest.raises(SaveRefused, match="active-stroke"):
        doc.save()
    assert path.read_bytes() == raw
    doc.end_stroke()
    assert doc.save().changed_planes == ("heights",)


def test_editability_uses_header_and_known_code_names(make_map):
    doc, raw = make_map()
    assert doc.editable
    assert kernel.known_passability_codes() == dict(kernel._modules().passability.KNOWN_CODES)
    assert 4 not in kernel.known_passability_codes()
    doc, raw = make_map(kind=2)
    assert doc.heights is not None and not doc.editable


def test_unchanged_save_copy_runs_gates_and_adopts_path(make_map, tmp_path, monkeypatch):
    doc, raw = make_map()
    target = tmp_path / "copy.ted"
    calls = []
    original = kernel.stage_document
    def stage(source, planes, **kwargs):
        calls.append((source, planes))
        return original(source, planes, **kwargs)
    monkeypatch.setattr(kernel, "stage_document", stage)
    result = doc.save_copy(target)
    assert calls == [(raw, {})]
    assert result.written and result.changed_planes == () and result.backup_path is None
    assert doc.path == target and target.read_bytes() == raw and not doc.dirty


def test_unchanged_save_copy_refusal_leaves_target_and_source(make_map, tmp_path, monkeypatch):
    doc, raw = make_map()
    original_path = doc.path
    target = tmp_path / "copy.ted"
    target.write_bytes(b"existing target")
    def refuse(*args, **kwargs):
        raise kernel.WriteRefusal("synthetic-gate", "refused")
    monkeypatch.setattr(kernel, "stage_document", refuse)
    with pytest.raises(SaveRefused, match="synthetic-gate"):
        doc.save_copy(target)
    assert target.read_bytes() == b"existing target" and original_path.read_bytes() == raw
    assert doc.path == original_path and not list(tmp_path.glob("*.bak"))
