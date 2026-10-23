"""Object-edit speed-ups give exactly the results of the paths they replace
(perf/object-edits): behaviour reads, staging, undo/redo, saved bytes,
notifications and refusals."""
import ast
import inspect
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from editing_helpers import object_map, pad_map, fake_provider
from tededit import kernel, templates
from tededit.document import MapDocument


def kernel_modules():
    return kernel._modules(), kernel.import_kernel_module("ted_format")


# --- Marker Hint and Starting Object reads ---------------------------------

def _kernel_read(name, raw, objectid):
    """The kernel reader's (value, refusal message) on a fresh parse."""
    module, reader = {"marker_hint": ("ted_marker_hints", "marker_hint"),
                      "starting_object": ("ted_build_pads", "starting_object")}[name]
    tree = kernel.import_kernel_module("ted_format").parse(raw)
    try:
        return getattr(kernel.import_kernel_module(module), reader)(tree, objectid), None
    except ValueError as exc:
        return None, str(exc)


def _document_read(doc, name, objectid):
    try:
        return getattr(doc, name)(objectid), None
    except ValueError as exc:
        return None, str(exc)


def _behaviour_tree():
    """Pads, hints and every refusal the readers know, in one object list:
    11 a pad with a hint, 12 a hint, 13 two hints, 14 a malformed hint,
    15 a malformed pad, 16 two pads, 17 and 18 share an id (19 duplicated)."""
    m, fmt = kernel_modules()
    hints = kernel.import_kernel_module("ted_marker_hints")
    tree = m.format.parse(pad_map(count=8, pads=(11, 15, 16)).preview_bytes)
    hints.set_marker_hint(tree, 11, "pointguard")
    hints.set_marker_hint(tree, 12, "")
    hints.set_marker_hint(tree, 13, "first")
    records = m.objects._object_records(tree)
    index = {m.objects._u32(m.objects._transform_minis(r), 0): r for r in records}
    first = next(c for c in index[13].body.children if c.type_id == 0x482)
    index[13].body.children.append(fmt.ChunkNode(0x482, first.raw_size_word, first.body, fmt.SrcSpan(0, 0)))
    index[14].body.children.append(fmt.ChunkNode(0x482, 0x80000003, fmt.RawBody(b"\0\0\0"), fmt.SrcSpan(0, 0)))
    pad = next(c for c in index[15].body.children if c.type_id == 0x476)
    pad.body = fmt.RawBody(pad.body.payload[:6])
    pad.raw_size_word = 0x80000000 | 6
    second = next(c for c in index[16].body.children if c.type_id == 0x476)
    index[16].body.children.append(fmt.ChunkNode(0x476, second.raw_size_word, second.body, fmt.SrcSpan(0, 0)))
    lists = tree.find_all(m.objects.OBJECT_LIST_PATH)
    lists[0].body.children.append(index[18])          # a second record with OBJECTID 18
    tree._source = None
    return tree.to_bytes()


@pytest.mark.parametrize("name", ["marker_hint", "starting_object"])
def test_behaviour_reads_match_the_kernel_readers(name):
    raw = _behaviour_tree()
    doc = MapDocument.from_bytes(raw, Path("behaviours.ted"))
    ids = sorted({obj.objectid for obj in doc.objects}) + [999, -1]
    reads = {oid: _document_read(doc, name, oid) for oid in ids}
    assert reads == {oid: _kernel_read(name, raw, oid) for oid in ids}
    # Every kind of answer is exercised: values, None, and refusals.
    assert any(value is not None for value, _ in reads.values())
    assert any(value is None and message is None for value, message in reads.values())
    messages = {message for _, message in reads.values() if message}
    assert any("multiple" in m for m in messages) and any("OBJECTID" in m for m in messages)
    assert len(messages) >= 3
    # Cached answers repeat, refusals included.
    assert {oid: _document_read(doc, name, oid) for oid in ids} == reads
    with pytest.raises(ValueError):
        getattr(doc, name)(18)


def test_behaviour_reads_refuse_every_id_on_an_unreadable_list():
    m, fmt = kernel_modules()
    tree = m.format.parse(object_map(count=3).preview_bytes)
    record = m.objects._object_records(tree)[1]
    record.body = fmt.RawBody(b"\x01\x02")            # no 0x4B0 transform
    record.raw_size_word = 0x80000002
    tree._source = None
    raw = tree.to_bytes()
    doc = MapDocument.from_bytes(raw, Path("unreadable.ted"))
    for name in ("marker_hint", "starting_object"):
        for oid in (11, 12, 13, 99):
            read = _document_read(doc, name, oid)
            assert read == _kernel_read(name, raw, oid) and read[1]


def test_behaviour_reads_follow_edits_undo_and_redo():
    doc = pad_map(count=4, pads=(11,))
    raw = doc.preview_bytes
    def reads():
        return {(name, oid): _document_read(doc, name, oid)
                for name in ("marker_hint", "starting_object") for oid in (11, 12, 13)}
    def expected():
        return {(name, oid): _kernel_read(name, doc.preview_bytes, oid)
                for name in ("marker_hint", "starting_object") for oid in (11, 12, 13)}
    assert reads() == expected()
    doc.set_object_fields([11, 12], "marker_hint", "objective")
    assert reads() == expected() and doc.marker_hint(12) == "objective"
    doc.set_object_fields([11], "starting_object", 0xAF40FB28)
    assert reads() == expected() and doc.starting_object(11) == 0xAF40FB28
    doc.undo()
    assert reads() == expected() and doc.starting_object(11) == 0
    doc.undo()
    assert doc.preview_bytes == raw and reads() == expected() and doc.marker_hint(12) is None
    doc.redo(); doc.redo()
    assert reads() == expected() and doc.marker_hint(11) == "objective"


# --- Staging: cached read-only parse, published read-back ------------------

def _reference_apply(before, tree, edits, kind):
    """The pre-change staging: ted_edit.apply_edits on its own fresh parses."""
    return kernel.import_kernel_module("ted_edit").apply_edits(before, edits, kind=kind)[0], None


# sha256 of ast.dump(ted_edit.apply_edits) as kernel._apply_object_edits
# was reviewed against it: kernel the reference revision (ted_edit.py last changed
# in the reference revision). The adapter copies apply_edits' orchestration; the helpers it
# calls are the kernel's own, so their changes reach it unchanged.
REVIEWED_APPLY_EDITS = "82a2048eef7da2d87105a5c71286ff93300392866478171b82009f955c41832d"


def _function_digest(function):
    import hashlib
    import textwrap
    node = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def test_the_reviewed_kernel_apply_edits_is_unchanged():
    """Any change to the kernel's apply_edits (a new gate, a raise, another
    argument) fails here until the TED-Edit copy is re-reviewed."""
    edit = kernel.import_kernel_module("ted_edit")
    assert _function_digest(edit.apply_edits) == REVIEWED_APPLY_EDITS, (
        "The kernel's ted_edit.apply_edits changed: re-review the TED-Edit staging copy "
        "(kernel._apply_object_edits, APPLY_EDITS_STEPS) against it, then update "
        "REVIEWED_APPLY_EDITS and the kernel commit named beside it.")


def _normal(value, depth=0):
    """A comparable form of a gate argument: bytes and trees by content,
    the shared before-view callable by kind, records by their fields."""
    import dataclasses
    import hashlib
    if depth > 12:
        return type(value).__name__
    if isinstance(value, (bytes, bytearray)):
        return ("bytes", hashlib.sha1(bytes(value)).hexdigest())
    if hasattr(value, "roots") and hasattr(value, "to_bytes"):
        return ("tree", hashlib.sha1(value.to_bytes(use_cache=False)).hexdigest())
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_normal(v, depth + 1) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((repr(k), _normal(v, depth + 1)) for k, v in value.items()))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (type(value).__name__,) + tuple(
            (f.name, _normal(getattr(value, f.name), depth + 1)) for f in dataclasses.fields(value))
    if callable(value):
        return "callable"
    return type(value).__name__


@pytest.mark.parametrize("kind", ["move", "rotate", "health", "delete", "same value"])
def test_adapter_runs_the_kernel_gates_in_order_with_the_same_arguments(kind, monkeypatch):
    """Record every gate apply_edits runs on a real edit, then the gates
    _apply_object_edits runs on the same edit: same order, same arguments."""
    edit = kernel.import_kernel_module("ted_edit")
    raw = object_map().preview_bytes
    tree = kernel.parse_readonly(raw)
    edits = [kernel.object_edit(op) for op in _ops(None)[kind]]
    calls = []
    for name in kernel.APPLY_EDITS_STEPS:
        original = getattr(edit, name, None)
        if original is None:          # kernel_gate is imported where it runs
            continue
        def record(*args, __name=name, __original=original, **kwargs):
            calls.append((__name, _normal(args), _normal(sorted(kwargs.items()))))
            return __original(*args, **kwargs)
        monkeypatch.setattr(edit, name, record)
    expected = edit.apply_edits(raw, edits, kind="land")[0]
    reference, calls[:] = list(calls), []
    staged, _ = kernel._apply_object_edits(raw, tree, edits, "land")
    assert staged == expected
    assert [call[0] for call in calls] == [call[0] for call in reference]
    assert calls == reference
    assert {call[0] for call in reference} >= {"plan_ops", "_derive_script_and_after",
                                                "verify_identity", "verify_readback"}


def _ops(doc):
    o = kernel.ObjectOperation
    return {
        "move": [o("move", 11, (80., 70., 0.)), o("move", 12, (95.5, 61.25, 0.))],
        "rotate": [o("rotate", 13, (3., 4., 77.))],
        "health": [o("field", 11, ("object.health", .25)), o("field", 14, ("object.health", .5))],
        "owner": [o("field", 12, ("object.owner", 3))],
        "delete": [o("delete", 12), o("delete", 15)],
        "same value": [o("field", 11, ("object.health", 1.0))],
    }


@pytest.mark.parametrize("kind", ["move", "rotate", "health", "owner", "delete", "same value"])
def test_staged_bytes_match_apply_edits(kind, monkeypatch):
    doc = object_map()
    raw = doc.preview_bytes
    ops = [kernel.ObjectOperation(op.kind, op.objectid, op.value, batch=1) for op in _ops(doc)[kind]]
    with monkeypatch.context() as patch:
        patch.setattr(kernel, "_apply_object_edits", _reference_apply)
        expected = kernel.stage_object_operations(raw, ops)
    tree = kernel.parse_readonly(raw)
    staged = kernel.stage_object_operations(raw, ops)
    assert staged == expected
    assert (staged is raw) == (kind == "same value")
    # The read-only parse planned on is untouched; the published read-back
    # parse is a faithful parse of the staged bytes.
    assert kernel.parse_readonly(raw) is tree and tree.to_bytes(use_cache=False) == raw
    published = kernel.parse_readonly(staged)
    assert published.to_bytes(use_cache=False) == staged
    fresh = kernel.import_kernel_module("ted_format").parse(staged)
    assert published.degradations == fresh.degradations and published.tail == fresh.tail
    assert kernel.object_roster(staged) == kernel.object_roster(bytes(staged))


@pytest.mark.parametrize("ops", [
    [kernel.ObjectOperation("field", 11, ("object.health", "lots"))],
    [kernel.ObjectOperation("field", 99, ("object.health", .5))],
    [kernel.ObjectOperation("delete", 99)],
    [kernel.ObjectOperation("move", 11, (math.nan, 0., 0.))],
    [kernel.ObjectOperation("field", 11, ("object.no_such_field", 1))],
    [kernel.ObjectOperation("delete", 11, batch=1), kernel.ObjectOperation("delete", 11, batch=1)],
], ids=["codec", "missing-field-target", "missing-delete", "non-finite", "unknown-field", "double-delete"])
def test_refusals_match_apply_edits(ops, monkeypatch):
    raw = object_map().preview_bytes
    def outcome():
        try:
            return "staged", kernel.stage_object_operations(raw, ops)
        except Exception as exc:
            return type(exc), str(exc)
    with monkeypatch.context() as patch:
        patch.setattr(kernel, "_apply_object_edits", _reference_apply)
        expected = outcome()
    assert outcome() == expected
    assert expected[0] != "staged"


def _session(doc, provider, steps):
    """Run steps; return per-step (bytes, roster, notifications) then the
    same after undoing and redoing everything, and the saved bytes."""
    seen = []
    doc.callbacks.append(lambda _: seen.append(1))
    states = []
    for step in steps:
        before = len(seen)
        step(doc, provider)
        states.append((doc.preview_bytes, doc.objects, len(seen) - before, doc.history.labels))
    for _ in doc.history.labels:
        doc.undo()
        states.append((doc.preview_bytes, doc.objects))
    while doc.can_redo:
        doc.redo()
        states.append((doc.preview_bytes, doc.objects))
    return states


STEPS = (
    lambda d, p: d.move_objects({11: (80, 80), 12: (100, 100), 13: (120, 64)}),
    lambda d, p: d.rotate_objects({13: 90., 14: 45.}),
    lambda d, p: d.set_object_fields([11, 12], "health", 45),
    lambda d, p: d.set_object_fields([11, 14], "owner", 3),
    lambda d, p: d.set_object_fields([12], "angle_x", 40),
    lambda d, p: d.set_object_fields([13], "reflection", True),
    lambda d, p: d.set_object_fields([12, 13], "marker_hint", "objective"),
    lambda d, p: d.place_objects(p, p.choices()[0], [(150, 150), (170, 150), (190, 150)]),
    lambda d, p: d.duplicate_objects(p, [11, 13]),
    lambda d, p: d.delete_objects([12, d.objects[-1].objectid]),
    lambda d, p: d.move_objects({14: (60, 90)}),
)


def test_document_edits_undo_redo_and_save_match_the_old_staging(tmp_path, monkeypatch):
    monkeypatch.setattr(templates, "IN_MAP_DUPLICATE_VERIFIED", True)
    raw = object_map().preview_bytes

    def run(name):
        doc = MapDocument.from_bytes(raw, tmp_path / f"{name}.ted")
        states = _session(doc, fake_provider(doc), STEPS)
        result = doc.save(tmp_path / f"{name}-saved.ted", backup=False)
        assert result.written
        return states, (tmp_path / f"{name}-saved.ted").read_bytes()

    with monkeypatch.context() as patch:
        patch.setattr(kernel, "_apply_object_edits", _reference_apply)
        expected = run("reference")
    actual = run("current")
    assert actual[1] == expected[1]
    assert len(actual[0]) == len(expected[0])
    for got, want in zip(*(actual[0], expected[0])):
        assert got == want
    # One notification per commit.
    assert all(state[2] == 1 for state in actual[0][:len(STEPS)])


# --- Terrain-following positions -------------------------------------------

def _reference_position(tree, heights, x, y):
    """The pre-change object_position: a fresh world-height grid per call."""
    from dataclasses import replace
    m = kernel._modules()
    grid = kernel._height_grid(tree)
    units = m.terrain.CELL_WORLD_UNITS
    x, y = max(0., min(float(x), (grid.width-1)*units)), max(0., min(float(y), (grid.height-1)*units))
    current = replace(grid, heights=tuple(float(v)*m.terrain.HEIGHT_SCALE for v in heights.ravel()))
    gx, gy = m.terrain.world_to_grid(current, x, y)
    return float(x), float(y), float(m.terrain.sample_height(current, gx, gy))


def test_object_position_follows_in_place_height_edits():
    doc = object_map()
    rng = np.random.default_rng(7)
    doc.heights[:] = rng.integers(-3000, 3000, doc.heights.shape, dtype=np.int16)
    points = [(float(x), float(y)) for x, y in rng.uniform(-50, 700, (12, 2))]
    # (100, 200) is cell (5, 10), inside the region edited below: its
    # height must follow every in-place edit, not the first one cached.
    inside = (100., 200.)
    points.append(inside)
    step = 37 * kernel._modules().terrain.HEIGHT_SCALE
    heights = []
    for _ in range(3):
        for x, y in points:
            assert kernel.object_position(doc.tree, doc.heights, x, y, 0.) == \
                _reference_position(doc.tree, doc.heights, x, y)
        heights.append(kernel.object_position(doc.tree, doc.heights, *inside, 0.)[2])
        # Brushes write the plane in place: the same array, new values.
        doc.heights[5:20, 3:9] += 37
    assert np.diff(heights) == pytest.approx([step, step])
    other = doc.heights.astype(np.int32)        # equal values, another dtype
    assert kernel.object_position(doc.tree, other, *points[0], 0.) == \
        _reference_position(doc.tree, other, *points[0])
