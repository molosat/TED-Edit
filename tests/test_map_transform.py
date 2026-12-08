"""Whole-map replay parity and integrated history on synthetic land maps."""

import json
import struct
from dataclasses import replace

import numpy as np
import pytest

from tededit import brushes, fields, kernel, sidecar
from tededit.brushes import Brush
from tededit.camera_bookmarks import BOOKMARKS_FORMAT
from tededit.document import MapDocument
from tededit.object_layers import Group
from test_document_save import make_map, fx
from test_features import helper


@pytest.fixture
def transform_map(make_map):
    doc, raw = make_map(14, 14, lighting=True)
    fmt = kernel.import_kernel_module("ted_format")
    tree = fmt.parse(raw)
    objects = tree.find_all((("c", 1), ("c", 0x102), ("c", 1)))[0]
    for oid, xy in ((11, (160, 160)), (12, (20, 20))):
        objects.body.children.extend(fmt.parse(fx.modern_object_record(
            oid, 1234, (*xy, 5), (0, 0, 30))).roots)
    terrain = tree.find_all((("c", 1), ("c", 0x101)))[0]
    decal = kernel.import_kernel_module("ted_decals").new_decal((20, 40, 0)).to_bytes()
    track = kernel.import_kernel_module("ted_tracks").new_track_record([(40, 60, 0), (60, 80, 0), (80, 100, 0)])
    for ident, payload in ((6, decal), (9, track)):
        terrain.body.children.extend(fmt.parse(fx.chunk(ident, payload, container_bit=True)).roots)
    zones = helper("test_ted_hint_zones")
    hints = zones.zone(zones.properties(1234, "Alpha", [("Base", 2.)]), cells=[(1, 2, 1)])
    tree.find_all((("c", 1),))[0].body.children.extend(fmt.parse(fx.chunk(0x10B, hints)).roots)
    tree.roots.extend(fmt.parse(fx.chunk(2, fx.team_entry(12, vec=(.0625, .0625)), container_bit=True)).roots)
    tree.roots.extend(fmt.parse(fx.chunk(3, struct.pack("<I2f", 1, 80., 100.))).roots)
    raw = tree.to_bytes(use_cache=False)
    doc.path.write_bytes(raw)
    return MapDocument(doc.path), raw


def direct(raw, kind, *args, **kwargs):
    tree = kernel.import_kernel_module("ted_format").parse(raw)
    report = getattr(kernel.import_kernel_module("ted_" + kind), kind + "_map")(tree, *args, **kwargs)
    return tree.to_bytes(use_cache=False), report


def snapshot(doc):
    return (doc.preview_bytes, tuple((name, plane.shape, plane.tobytes()) for name, plane in doc._snapshots().items()),
            (doc.light.shape, doc.light.tobytes(), doc._lit_heights.shape, doc._lit_heights.tobytes(),
             doc.width, doc.height), doc.objects, doc.decals, doc.tracks, doc.zones,
            fields.signature(doc), tuple(doc.pending_operations), doc.history.labels, doc.can_redo,
            doc.lighting_stale, doc.dirty)


@pytest.mark.parametrize("kind", ["shift", "rotate"])
def test_direct_parity_reload_undo_redo_save(transform_map, kind):
    doc, raw = transform_map
    before = snapshot(doc)
    if kind == "shift":
        expected, _ = direct(raw, kind, 3, -2)
        assert doc.shift_map(3, -2)
    else:
        expected, report = direct(raw, kind, 90.)
        assert doc.rotate_map(90.) == list(report.deleted_object_ids) == [12]
        assert not doc.lighting_stale
    assert doc.preview_bytes == expected and doc.dirty
    opened = kernel.open_document(doc.path, expected)
    for name, plane in (("heights", opened.heights), ("layers", opened.model.layers),
                        ("passability", opened.model.passability), ("light", opened.model.light)):
        np.testing.assert_array_equal(getattr(doc, name), plane)
    assert (doc.objects, doc.decals, doc.tracks, doc.zones) == (
        opened.model.objects, opened.model.decals, opened.model.tracks, opened.model.zones)
    after = snapshot(doc)
    assert len(doc.history.labels) == 1
    assert doc.undo() and doc.preview_bytes == raw
    # Undo introduces a redo entry; all edit state is otherwise exact.
    assert snapshot(doc)[:10] == before[:10]
    assert not doc.dirty
    assert doc.redo() and snapshot(doc) == after
    assert doc.save().written
    assert doc.path.read_bytes() == MapDocument(doc.path).preview_bytes == expected
    assert not doc.dirty
    assert doc.undo() and doc.preview_bytes == raw and doc.dirty
    assert doc.redo() and doc.preview_bytes == expected and not doc.dirty
    assert doc.undo() and doc.save().written
    assert doc.path.read_bytes() == raw


@pytest.mark.parametrize("command,category", [
    (lambda doc: doc.shift_map(17, 0), "shift-refused"),
    (lambda doc: doc.shift_map(0, -17), "shift-refused"),
    (lambda doc: doc.rotate_map(0), "rotate-refused"),
    (lambda doc: doc.rotate_map(360), "rotate-refused"),
])
def test_refusal_is_atomic_and_preserves_redo(transform_map, command, category):
    doc, raw = transform_map
    doc.shift_map(1, 0)
    doc.undo()
    before = snapshot(doc)
    with pytest.raises(kernel.WriteRefusal) as caught:
        command(doc)
    assert caught.value.error_class == category
    assert snapshot(doc) == before and doc.path.read_bytes() == raw


@pytest.mark.parametrize("tracks,decals", [(False, False), (True, False), (False, True), (True, True)])
def test_optional_overlay_translation(transform_map, tracks, decals):
    doc, raw = transform_map
    initial_tracks, initial_decals = doc.tracks, doc.decals
    expected, _ = direct(raw, "shift", 3, -2, with_tracks=tracks, with_decals=decals)
    assert doc.shift_map(3, -2, move_tracks=tracks, move_decals=decals)
    assert doc.preview_bytes == expected
    assert (doc.tracks != initial_tracks) == tracks
    assert (doc.decals != initial_decals) == decals
    doc.save()
    assert doc.path.read_bytes() == expected


def test_mixed_paint_shift_object_sequence(transform_map):
    doc, raw = transform_map
    brushes.paint_texture_slot(doc, Brush(radius=25), (80, 80), 7)
    painted = snapshot(doc)
    paint_ops = list(doc.pending_operations)
    expected = kernel.stage_operations(raw, paint_ops)
    expected, _ = direct(expected, "shift", 3, -2)
    assert doc.shift_map(3, -2)
    shifted = snapshot(doc)
    assert doc.undo() and snapshot(doc)[:10] == painted[:10]
    assert doc.redo() and snapshot(doc) == shifted
    doc.move_object(11, 180, 140)
    expected = kernel.stage_object_operations(expected, doc.pending_object_ops)
    assert doc.save().written
    assert doc.path.read_bytes() == expected == kernel.stage_operations(raw, doc.pending_operations)
    assert doc.undo() and doc.undo() and doc.undo()
    assert doc.preview_bytes == raw
    np.testing.assert_array_equal(doc.heights, kernel.open_document(doc.path, raw).heights)


def test_shift_and_save_keep_newer_bookmarks_with_bound_sidecar_data(
    transform_map: tuple[MapDocument, bytes],
) -> None:
    original, _ = transform_map
    raw_bookmarks: dict[str, object] = {"format": BOOKMARKS_FORMAT + 1, "items": ["future pose"]}
    sidecar_path = sidecar.path_for(original.path)
    sidecar_path.write_text(json.dumps({"format": sidecar.FORMAT, "bookmarks": raw_bookmarks}), encoding="utf-8")
    document = MapDocument(original.path)
    members: tuple[int, ...] = tuple(placed.objectid for placed in document.objects)
    groups: tuple[Group, ...] = (Group("Keep together", members),)
    assert document.set_sidecar(replace(document.sidecar, groups=groups), label="Group")
    assert document.shift_map(1, 1)
    assert sidecar.bound(document.sidecar)
    assert document.save().written
    assert json.loads(sidecar_path.read_text(encoding="utf-8"))["bookmarks"] == raw_bookmarks
    assert MapDocument(original.path).sidecar.groups == groups


def test_settings_and_height_edits_survive_transform_history(transform_map):
    doc, raw = transform_map
    doc.set_field("env.sun_z", {"env": 0}, 45.)
    brushes.raise_height(doc, Brush(radius=25, strength=10), (80, 80))
    before = snapshot(doc)
    doc.rotate_map(90)
    after = snapshot(doc)
    assert doc.undo() and snapshot(doc)[:10] == before[:10] and doc.lighting_stale
    assert doc.redo() and snapshot(doc) == after and not doc.lighting_stale
    doc.save()
    assert doc.path.read_bytes() == kernel.stage_operations(raw, doc.pending_operations)


@pytest.mark.parametrize("kind", ["shift", "rotate", "resize"])
def test_active_stroke_and_read_only_refused(transform_map, kind):
    doc, _ = transform_map
    command = {"shift": lambda: doc.shift_map(1, 0), "rotate": lambda: doc.rotate_map(90),
               "resize": lambda: doc.resize_map(2, 1)}[kind]
    doc.begin_stroke("Active")
    before = snapshot(doc)
    with pytest.raises(kernel.WriteRefusal, match="Finish the stroke") as caught:
        command()
    assert caught.value.error_class == "active-stroke" and snapshot(doc) == before
    doc.end_stroke()
    doc.kind = "space"
    before = snapshot(doc)
    with pytest.raises(kernel.WriteRefusal) as caught:
        command()
    # Resize now supports space; this relabelled land fixture reaches its kernel kind gate.
    expected_error: str = "resize-refused" if kind == "resize" else "read-only-map"
    assert caught.value.error_class == expected_error and snapshot(doc) == before


def test_zero_shift_keeps_redo_and_unstaged_paint(transform_map):
    doc, _ = transform_map
    doc.shift_map(1, 0)
    doc.undo()
    before = snapshot(doc)
    assert not doc.shift_map(0, 0) and snapshot(doc) == before
    brushes.paint_texture_slot(doc, Brush(radius=25), (80, 80), 7)
    before = snapshot(doc)
    assert not doc.shift_map(0, 0) and snapshot(doc) == before


@pytest.mark.parametrize("kind", ["shift", "rotate"])
def test_transform_after_saved_bake_restores_current_light(transform_map, kind):
    doc, _ = transform_map
    brushes.raise_height(doc, Brush(radius=25, strength=10), (80, 80))
    doc.save(recompute_lighting=True)
    before = snapshot(doc)
    if kind == "shift":
        doc.shift_map(3, -2)
    else:
        doc.rotate_map(90)
    after = snapshot(doc)
    assert doc.undo() and snapshot(doc)[:10] == before[:10] and not doc.dirty
    assert doc.redo() and snapshot(doc) == after


def test_shift_of_only_root_pairs_is_dirty_and_saves(tmp_path):
    raw = fx.land_map(grid=fx.height_grid(4, 4, cells=[0] * 16,
        layers=fx.layer_list(fx.retail_like_names())),
        extra_terrain=fx.passability_chunk([1] * 16) + fx.chunk(0x10B, b""))
    raw += fx.chunk(3, struct.pack("<I2f", 1, 80., 100.))
    path = tmp_path / "pairs.ted"
    path.write_bytes(raw)
    doc = MapDocument(path)
    assert doc.shift_map(1, 0) and doc.dirty and not doc._changes()
    expected, _ = direct(raw, "shift", 1, 0)
    assert doc.save().written and path.read_bytes() == expected
    assert doc.undo() and doc.dirty and doc.save().written and path.read_bytes() == raw


def test_direct_plane_changes_replay_before_transform(transform_map):
    doc, raw = transform_map
    doc.heights[2, 3] += 10
    before = snapshot(doc)
    expected = kernel.stage_document(raw, {"heights": doc.heights})
    expected, _ = direct(expected, "shift", 3, -2)
    doc.shift_map(3, -2)
    assert doc.preview_bytes == expected
    assert doc.undo() and snapshot(doc)[:10] == before[:10]
    assert doc.redo() and doc.save().written and doc.path.read_bytes() == expected


def test_multiple_transforms_keep_one_entry_each(transform_map):
    doc, raw = transform_map
    doc.shift_map(3, -2)
    shifted = snapshot(doc)
    doc.rotate_map(90)
    rotated = snapshot(doc)
    assert len(doc.history.labels) == 2
    assert doc.undo() and snapshot(doc)[:10] == shifted[:10]
    assert doc.undo() and doc.preview_bytes == raw and not doc.dirty
    assert doc.redo() and doc.redo() and snapshot(doc) == rotated
    assert doc.save().written
    assert doc.path.read_bytes() == kernel.stage_operations(raw, doc.pending_operations)


@pytest.fixture
def canvas_map(tmp_path):
    """Editor-law terrain with nonuniform planes, zones and a team object."""
    def make(width=63, height=63):
        count = width * height
        cells = [((i * 17 % 16000 - 8000) & 0xFFFF) | ((i % 16) << 16)
                 | (((40 + i) % 256) << 24) for i in range(count)]
        raw = fx.canvas_land_template(width, height, bounds=(40.,) * 4,
            cells=cells, codes=([1, 2, 32, 128, 256, 4] * count)[:count],
            records=(fx.modern_object_record(11, 1234, (160., 160., 5.), (0., 0., 30.)),
                     fx.modern_object_record(12, 1234, (900., 1100., 5.), (0., 0., 30.))),
            team_entries=(fx.team_entry(11, key=1234), fx.team_entry(12, key=1234)))
        fmt = kernel.import_kernel_module("ted_format")
        tree = fmt.parse(raw)
        layer = tree.find_all((("c", 1), ("c", 0x101), ("c", 2)))[0]
        layer.body = fmt.parse(fx.layer_list(fx.retail_like_names())).roots[0].body
        zones = helper("test_ted_hint_zones")
        hints = zones.zone(zones.properties(1234, "Alpha", [("Base", 2.)]), cells=[(50, 50, 1)])
        zone = tree.find_all((("c", 1), ("c", 0x10B)))[0]
        zone.body = fmt.parse(fx.chunk(0x10B, hints)).roots[0].body
        # Supply the lighting inputs used by the existing transform fixtures.
        props = tree.find_all((("c", 1), ("c", 0x101), ("c", 0)))[0]
        props.body.minis.extend(fmt.parse(fx.chunk(0, fx.mini(0x16, struct.pack("<I", 0))
            + fx.mini(0x15, struct.pack("<f", 0)) + fx.mini(0x11, b"\x00"))).roots[0].body.minis)
        env = fx.chunk(0x100, fx.chunk(4, fx.chunk(6,
            fx.mini(0x0B, struct.pack("<f", np.pi/2)) + fx.mini(0x08, struct.pack("<f", 0))))
            + fx.chunk(8, fx.mini(0x25, struct.pack("<I", 0))))
        tree.find_all((("c", 1), ("c", 0x100)))[0].body = fmt.parse(env).roots[0].body
        raw = tree.to_bytes(use_cache=False)
        path = tmp_path / "canvas.ted"
        path.write_bytes(raw)
        return MapDocument(path), raw
    return make


@pytest.mark.parametrize("patches", [(3, 2), (1, 1), (1, 3), (12, 1)])
def test_resize_direct_parity_shapes_history_and_save(canvas_map, patches):
    doc, raw = canvas_map()
    before = snapshot(doc)
    expected = kernel.import_kernel_module("ted_canvas").resize_land(raw, patches)
    assert doc.resize_map(*patches)
    assert doc.preview_bytes == expected and doc.dirty
    shape = (31 * patches[1] + 1, 31 * patches[0] + 1)
    opened = kernel.open_document(doc.path, expected)
    for name, plane in (("heights", opened.heights), ("layers", opened.model.layers),
                        ("passability", opened.model.passability), ("light", opened.model.light)):
        assert getattr(doc, name).shape == shape
        np.testing.assert_array_equal(getattr(doc, name), plane)
    assert doc._lit_heights.shape == shape and not doc.lighting_stale
    assert (doc.objects, doc.zones) == (before[3], before[6])
    assert doc.history.labels == ("Resize map",)
    after = snapshot(doc)
    assert doc.undo() and snapshot(doc)[:10] == before[:10] and not doc.dirty
    assert doc.redo() and snapshot(doc) == after
    assert doc.save().written and doc.path.read_bytes() == expected and not doc.dirty
    assert doc.undo() and doc.preview_bytes == raw and doc.heights.shape == (63, 63) and doc.dirty
    assert doc.redo() and doc.preview_bytes == expected and not doc.dirty
    assert doc.undo() and doc.save().written and doc.path.read_bytes() == raw


def test_same_size_resize_preserves_redo_and_unstaged_paint(canvas_map):
    doc, _ = canvas_map()
    doc.resize_map(3, 2)
    doc.undo()
    before = snapshot(doc)
    assert not doc.resize_map(2, 2) and snapshot(doc) == before
    brushes.paint_texture_slot(doc, Brush(radius=25), (80, 80), 7)
    before = snapshot(doc)
    assert not doc.resize_map(2, 2) and snapshot(doc) == before


def test_brush_resize_brush_replay_and_history(canvas_map):
    doc, raw = canvas_map()
    brushes.raise_height(doc, Brush(radius=25, strength=10), (80, 80))
    raised = snapshot(doc)
    brushes.paint_texture_slot(doc, Brush(radius=25), (120, 80), 7)
    painted = snapshot(doc)
    expected = kernel.stage_operations(raw, doc.pending_operations)
    expected = kernel.import_kernel_module("ted_canvas").resize_land(expected, (3, 1))
    assert doc.resize_map(3, 1) and doc.preview_bytes == expected and doc.lighting_stale
    resized = snapshot(doc)
    assert doc.undo() and snapshot(doc)[:10] == painted[:10]
    assert doc.undo() and snapshot(doc)[:10] == raised[:10]
    assert doc.redo() and doc.redo() and snapshot(doc) == resized
    brushes.paint_texture_slot(doc, Brush(radius=25), (1400, 80), 7)
    expected = kernel.stage_operations(expected, [doc.pending_operations[-1]])
    assert doc.save().written and doc.path.read_bytes() == expected
    assert doc.undo() and doc.undo() and doc.undo() and doc.undo()
    assert doc.preview_bytes == raw and not doc.lighting_stale
    np.testing.assert_array_equal(doc.heights, kernel.open_document(doc.path, raw).heights)


@pytest.mark.parametrize("kind", ["shift", "rotate"])
def test_resize_non_square_transform_refuses_atomically(canvas_map, kind):
    doc, _ = canvas_map()
    doc.resize_map(3, 1)
    before = snapshot(doc)
    args = (1, 0) if kind == "shift" else (90.,)
    with pytest.raises(ValueError) as direct_error:
        direct(doc.preview_bytes, kind, *args)
    with pytest.raises(kernel.WriteRefusal) as caught:
        getattr(doc, kind + "_map")(*args)
    assert caught.value.error_class == kind + "-refused"
    assert str(caught.value) == str(direct_error.value)
    assert snapshot(doc) == before


@pytest.mark.parametrize("patches", [(0, 1), (21, 1), (1, 0), (1, 21), (1.5, 1)])
def test_resize_kernel_refusal_message_and_atomicity(canvas_map, patches):
    doc, _ = canvas_map()
    doc.resize_map(3, 2)
    doc.undo()
    before = snapshot(doc)
    canvas = kernel.import_kernel_module("ted_canvas")
    with pytest.raises(canvas.CanvasRefusal) as direct_error:
        canvas.resize_land(doc.preview_bytes, patches)
    with pytest.raises(kernel.WriteRefusal) as caught:
        doc.resize_map(*patches)
    assert caught.value.error_class == "resize-refused"
    assert direct_error.value.error_class in str(caught.value)
    assert snapshot(doc) == before


def test_resize_refuses_non_editor_grid_and_space(transform_map):
    doc, raw = transform_map
    before = snapshot(doc)
    with pytest.raises(kernel.WriteRefusal) as caught:
        doc.resize_map(2, 1)
    assert caught.value.error_class == "resize-refused" and snapshot(doc) == before
    with pytest.raises(kernel.WriteRefusal) as caught:
        kernel.stage_map_transform(fx.canvas_space_template(), kernel.MapTransformOperation("resize"))
    assert caught.value.error_class == "resize-refused"


def test_resize_after_bake_restores_lighting_snapshot(canvas_map):
    doc, _ = canvas_map()
    brushes.raise_height(doc, Brush(radius=25, strength=10), (80, 80))
    doc.save(recompute_lighting=True)
    before = snapshot(doc)
    doc.resize_map(3, 1)
    after = snapshot(doc)
    assert doc.undo() and snapshot(doc)[:10] == before[:10] and not doc.dirty
    assert doc.redo() and snapshot(doc) == after


@pytest.mark.parametrize("patches", [(1, 1), (3, 3)])
def test_resize_save_with_bake_and_subsequent_edits(canvas_map, patches):
    doc, raw = canvas_map()
    brushes.raise_height(doc, Brush(radius=25, strength=10), (80, 80))
    expected = kernel.stage_operations(raw, doc.pending_operations)
    expected = kernel.import_kernel_module("ted_canvas").resize_land(expected, patches)
    doc.resize_map(*patches)
    expected = kernel.stage_document(expected, {}, recompute_lighting=True)
    assert doc.save(recompute_lighting=True).written
    assert doc.path.read_bytes() == expected and not doc.lighting_stale
    before = doc.heights.copy()
    brushes.paint_texture_slot(doc, Brush(radius=25), (120, 80), 7)
    expected = kernel.stage_operations(expected, [doc.pending_operations[-1]])
    assert doc.save().written and doc.path.read_bytes() == expected
    np.testing.assert_array_equal(doc.heights, before)
    assert doc.undo() and doc.undo() and doc.heights.shape == (63, 63)
    assert doc.redo() and doc.redo() and doc.heights.shape == (31 * patches[1] + 1, 31 * patches[0] + 1)
