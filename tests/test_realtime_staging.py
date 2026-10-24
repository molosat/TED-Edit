"""Real-time editing RT1: edits and saves reuse the parses they already hold.

Each test counts kernel work (parses, opens, decodes) rather than time, and
checks the bytes and the adopted state against the path it replaces."""
import gc
import sys

import numpy as np
import pytest

from editing_helpers import object_map, pad_map
from tededit import brushes, document, kernel
from tededit.brushes import Brush
from tededit.document import MapDocument
from test_document_save import make_map  # noqa: F401  (fixture)
from test_features import CALLS, FLAGS, build_feature_map
from test_settings import settings_map  # noqa: F401  (fixture)

sys.path.insert(0, str(kernel.locate_kernel() / "tests"))
import ted_fixtures as fx  # noqa: E402

KERNEL_MODULES = ("ted_format", "ted_edit", "ted_populate", "ted_family_edit", "ted_hint_zones",
                  "ted_marker_hints", "ted_build_pads", "ted_tracks", "ted_decals", "ted_sculpt",
                  "ted_terrain", "ted_passability", "ted_paint", "ted_objects", "ted_views")


@pytest.fixture
def parses(monkeypatch):
    """Every kernel ted_format.parse call (each module's own binding too)."""
    for name in KERNEL_MODULES:
        kernel.import_kernel_module(name)
    fmt = kernel.import_kernel_module("ted_format")
    original, calls = fmt.parse, []

    def counted(data, *args, **kwargs):          # parse(data, sealed=True) on newer kernels
        calls.append(len(data))
        return original(data, *args, **kwargs)
    for name, module in list(sys.modules.items()):
        if name.startswith("eaw_formats") and getattr(module, "parse", None) is original:
            monkeypatch.setattr(module, "parse", counted)
    return calls


@pytest.fixture
def opens(monkeypatch):
    calls = []
    original = kernel.open_document

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)
    monkeypatch.setattr(kernel, "open_document", counted)
    return calls


@pytest.fixture
def grid_reads(monkeypatch):
    terrain = kernel._modules().terrain
    original, calls = terrain.read_height_grid, []

    def counted(tree):
        calls.append(tree)
        return original(tree)
    monkeypatch.setattr(terrain, "read_height_grid", counted)
    monkeypatch.setattr(kernel, "_HEIGHT_GRID", (None, None))
    return calls


@pytest.fixture
def verified_behaviours(monkeypatch):
    monkeypatch.setattr(document, "MARKER_HINT_WRITES_VERIFIED", True)
    monkeypatch.setattr(document, "STARTING_OBJECT_WRITES_VERIFIED", True)


def assert_pristine(tree, raw):
    """``tree`` is still exactly the parse of ``raw``: it encodes ``raw`` and
    equals a fresh parse of it (a shared read-only tree no writer touched)."""
    assert tree.to_bytes(use_cache=False) == raw
    assert tree == kernel.import_kernel_module("ted_format").parse(raw)


def saved_document(tmp_path, doc, name="map.ted"):
    """``doc``'s map on disk, opened from there (Save's source check reads it)."""
    path = tmp_path / name
    path.write_bytes(doc.preview_bytes)
    return MapDocument.open(path)


# --- 1. The height-grid memo -------------------------------------------------

def test_the_height_grid_memo_matches_equal_content_from_another_parse(grid_reads, monkeypatch):
    doc = object_map()
    monkeypatch.setattr(kernel, "_HEIGHT_GRID", (None, None))   # forget the open's decode
    m = kernel._modules()
    again = m.format.parse(doc.preview_bytes)      # equal bytes, new payload objects
    source = m.terrain.read_height_grid(again)
    values = list(source.s16_values)
    values[40] += 7
    changed = m.terrain.write_height_grid(again, source, values)
    grid_reads.clear()
    grid = kernel._height_grid(doc.tree)
    cells = m.terrain._CELLS_PATH
    assert again.find_all(cells)[0].body.payload is not doc.tree.find_all(cells)[0].body.payload
    assert kernel._height_grid(again) is grid and len(grid_reads) == 1
    other = kernel._height_grid(changed)           # other heights: decoded afresh
    assert len(grid_reads) == 2 and other.s16_values[40] == grid.s16_values[40] + 7
    assert kernel._height_grid(doc.tree) is not grid and len(grid_reads) == 3


def test_the_first_move_after_an_open_or_a_save_decodes_no_height_grid(tmp_path, grid_reads):
    source = object_map()
    grid_reads.clear()
    doc = saved_document(tmp_path, source)
    assert len(grid_reads) == 1                    # the open's own decode
    grid_reads.clear()
    doc.move_objects({11: (30, 50), 12: (60, 70)})
    assert not grid_reads
    assert doc.save(backup=False).written          # the object-only save opens nothing
    doc.move_object(11, 40, 50)
    assert not grid_reads
    brushes.raise_height(doc, Brush(radius=25, strength=10, falloff="constant"), (80, 80))
    assert doc.save(backup=False).written          # new terrain: the save's open decodes it
    grid_reads.clear()
    doc.move_object(11, 50, 50)
    assert not grid_reads
    assert doc.object(11).position[2] == kernel.object_position(doc.tree, doc.heights, 50, 50, 0.)[2]


# --- 2. Feature edits ----------------------------------------------------------

FEATURE_ROWS = [row for row in CALLS if row[0] in (
    "move_decal", "add_control_point", "move_control_point", "set_track_width",
    "set_zone_parameters", "add_hint", "delete_zone")]


def _run_feature(doc, name, args, kwargs):
    assert getattr(doc, name)(*args, **kwargs)
    return doc.preview_bytes, (doc.decals, doc.tracks, doc.zones)


@pytest.mark.parametrize("name,args,kwargs", FEATURE_ROWS, ids=[row[0] for row in FEATURE_ROWS])
def test_feature_edits_plan_on_the_cached_parse_and_publish_the_read_back(
        settings_map, monkeypatch, parses, name, args, kwargs):  # noqa: F811
    doc, raw = build_feature_map(settings_map)
    edit = kernel.import_kernel_module("ted_edit")
    monkeypatch.setattr(edit, FLAGS[name], True)
    with monkeypatch.context() as patch:            # a kernel without tree reuse: the plain call
        patch.setattr(kernel, "_apply_edits_reuses_trees", lambda apply: False)
        expected = _run_feature(MapDocument.from_bytes(raw, doc.path), name, args, kwargs)
    before = doc.preview_bytes
    cached = kernel.parse_readonly(before)
    seen, apply = [], edit.apply_edits

    def traced(before, ops, kind="Unknown", *, before_tree=None, return_tree=False):
        result = apply(before, ops, kind, before_tree=before_tree, return_tree=return_tree)
        seen.append((before_tree, result[2] if return_tree else None))
        return result
    monkeypatch.setattr(edit, "apply_edits", traced)
    parses.clear()
    assert _run_feature(doc, name, args, kwargs) == expected
    [(before_tree, after_tree)] = seen
    assert before_tree is cached
    assert after_tree is not None and kernel.parse_readonly(doc.preview_bytes) is after_tree
    # The kernel's read-back is the only parse; it was three before RT1.
    assert len(parses) == 1
    assert_pristine(cached, before)                  # planning only read the shared tree
    assert_pristine(after_tree, doc.preview_bytes)


# --- 3. Marker Hint and Starting Object ----------------------------------------

def _reference_behaviours(before, ops):
    """The pre-RT1 staging: a fresh parse the writers mutate, then an encode."""
    writers = {"marker_hint": kernel.import_kernel_module("ted_marker_hints").set_marker_hint,
               "starting_object": kernel.import_kernel_module("ted_build_pads").set_starting_object}
    tree = kernel.import_kernel_module("ted_format").parse(before)
    try:
        for op in ops:
            writers[op.kind](tree, op.objectid, op.value[0])
    except ValueError as exc:
        return None, kernel.error_message(exc)
    return tree.to_bytes(), None


def _behaviour(kind, objectid, value, batch=None):
    return kernel.ObjectOperation(kind, objectid, (value,), batch=batch)


BEHAVIOUR_GROUPS = {
    "first-hint": [_behaviour("marker_hint", 12, "pointguard")],
    "replace-hint": [_behaviour("marker_hint", 11, "guard")],
    "starting-object": [_behaviour("starting_object", 11, 0x1234ABCD)],
    "one-call": [_behaviour("marker_hint", 12, "a", 1), _behaviour("marker_hint", 13, "b", 1),
                 _behaviour("starting_object", 11, 7, 1), _behaviour("marker_hint", 12, "c", 1)],
}


@pytest.mark.parametrize("group", list(BEHAVIOUR_GROUPS))
def test_behaviour_edits_write_a_private_record_and_publish_their_parse(verified_behaviours, parses, group):
    doc = pad_map(pads=(11,))
    doc = MapDocument.from_bytes(
        kernel.stage_object_operations(doc.preview_bytes, [_behaviour("marker_hint", 11, "pointguard")]),
        doc.path)
    before, ops = doc.preview_bytes, BEHAVIOUR_GROUPS[group]
    source = kernel.parse_readonly(before)
    expected, _ = _reference_behaviours(before, ops)
    parses.clear()
    assert doc._apply_objects(ops, "Behaviours")
    assert doc.preview_bytes == expected
    # One parse in all, of the written bytes: the roster and the next edit
    # reuse it (before RT1: a parse to write on, then the roster's own).
    assert len(parses) == 1
    parses.clear()
    kernel.parse_readonly(doc.preview_bytes)
    assert not parses
    assert_pristine(source, before)                         # the shared parse was not written
    assert_pristine(kernel.parse_readonly(doc.preview_bytes), doc.preview_bytes)
    assert doc.objects == kernel.object_roster(bytes(bytearray(doc.preview_bytes)))


@pytest.mark.parametrize("ops", [
    [_behaviour("marker_hint", 99, "missing")],
    [_behaviour("marker_hint", 12, "bad\0text")],
    [_behaviour("starting_object", 12, 5)],                     # 12 has no build pad
    [_behaviour("marker_hint", 12, "ok", 2), _behaviour("starting_object", 99, 5, 2)],
], ids=["missing-object", "invalid-text", "no-pad", "refusal-later-in-the-call"])
def test_behaviour_refusals_are_unchanged_and_leave_the_shared_parse(verified_behaviours, ops):
    doc = pad_map(pads=(11,))
    before = doc.preview_bytes
    source = kernel.parse_readonly(before)
    _, expected = _reference_behaviours(before, ops)
    with pytest.raises(kernel.WriteRefusal) as refusal:
        kernel.stage_object_operations(before, ops)
    assert str(refusal.value) == expected
    assert refusal.value.error_class == ops[-1].kind.replace("_", "-") + "-invalid"
    assert_pristine(source, before)


# --- 4. Save -----------------------------------------------------------------

def _adopted(doc):
    return (doc.objects, doc.decals, doc.tracks, doc.zones, doc.layer_names,
            None if doc.light is None else doc.light.tobytes())


def _opened(path):
    opened = kernel.open_document(path, path.read_bytes())
    model = opened.model
    return (model.objects, model.decals, model.tracks, model.zones, model.layer_names,
            None if model.light is None else model.light.tobytes())


def test_a_save_after_object_and_behaviour_edits_opens_and_parses_nothing(
        tmp_path, monkeypatch, verified_behaviours, parses, opens):
    doc = saved_document(tmp_path, pad_map(pads=(11, 12)))
    doc.move_object(11, 80, 80)
    doc.set_object_fields([12, 13], "health", .5)
    doc._apply_objects([_behaviour("marker_hint", 13, "pointguard")], "Hint")
    source, pending = doc.original_bytes, tuple(doc.pending_operations)
    gates, sculpt = [], kernel._modules().sculpt
    gate = sculpt.differential_gate_multi
    monkeypatch.setattr(sculpt, "differential_gate_multi",
                        lambda *args: (gates.append(args[2]), gate(*args))[1])
    collecting = []
    install = kernel.install_document
    monkeypatch.setattr(kernel, "install_document",
                        lambda *args, **kwargs: (collecting.append(gc.isenabled()), install(*args, **kwargs))[1])
    # The idle verifier's whole-file check of the locally staged edits
    # (RT3); a save that has to run it itself parses once more
    # (test_realtime_verify).
    assert doc.verify_now() == "verified"
    parses.clear(), opens.clear()
    assert doc.save(backup=False).written
    assert not opens and not parses
    assert doc.tree is kernel.parse_readonly(doc.preview_bytes)
    assert gates == [[]]                             # stage_document's whole-file proof still runs
    assert collecting == [False]                     # the save runs with the collector paused
    expected = kernel.stage_operations(source, pending)
    assert doc.path.read_bytes() == expected
    assert _adopted(doc) == _opened(doc.path)
    assert_pristine(doc.tree, expected)
    assert not doc.dirty
    tree = doc.tree
    assert doc.undo() and doc.dirty
    doc.move_object(12, 70, 70)                      # the next edit plans on the adopted tree
    assert_pristine(tree, expected)


def test_a_save_after_a_brush_opens_nothing_and_publishes_its_parse(tmp_path, parses, opens):
    doc = saved_document(tmp_path, object_map())
    doc.move_object(11, 80, 80)
    brushes.raise_height(doc, Brush(radius=25, strength=10, falloff="constant"), (80, 80))
    opens.clear()
    assert doc.save(backup=False).written
    # The staged terrain is new bytes, but only its samples changed (the
    # kernel's differential gates): the save adopts the stage's parse and
    # the document's own roster and features, opening nothing (RT4).
    assert not opens
    assert _adopted(doc) == _opened(doc.path)
    assert kernel.parse_readonly(doc.preview_bytes) is doc.tree
    tree, saved = doc.tree, doc.preview_bytes
    parses.clear()
    doc.move_object(12, 90, 90)                      # stages on that parse
    assert not parses                                # and, on the local path (RT3), parses nothing
    assert doc.verification == "pending"
    assert_pristine(tree, saved)


def test_terrain_planes_read_what_open_document_reads(make_map, tmp_path):
    u32 = fx.land_map(grid=fx.height_grid(8, 8, cells=[256 * i for i in range(64)],
                                          layers=fx.layer_list(fx.retail_like_names())),
                      extra_terrain=fx.passability_chunk([0x12345] + [1] * 63))
    sources = [make_map(7, 5)[1], make_map(6, 9, lighting=True)[1], object_map().preview_bytes,
               pad_map().preview_bytes, object_map("space").preview_bytes, u32]
    for raw in sources:
        opened = kernel.open_document(None, raw)
        planes = kernel.terrain_planes(raw)
        expected = document._opened_planes(opened)
        assert planes.keys() == expected.keys()
        for name, plane in expected.items():
            if plane is None:
                assert planes[name] is None, name
            else:
                assert planes[name].dtype == plane.dtype and np.array_equal(planes[name], plane), name
        if opened.model.kind == "land":
            assert kernel.layer_names(raw) == opened.model.layer_names
    assert kernel.terrain_planes(u32)["passability"] is None and kernel.terrain_planes(u32)["heights"] is not None
