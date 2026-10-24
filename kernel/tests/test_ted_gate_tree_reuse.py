"""Terrain save gates can share the caller's parses (2026-10-23).

TED-Edit's save after one brush stroke ran the differential, kernel,
round-trip and registry gates, and each re-parsed its inputs: 13 parses of
a 5 MB map. Every gate now takes optional keyword-only trees, parses of
those bytes the caller holds, used only while they still represent the
bytes (``ted_format.parse_reusing``; test_ted_tree_reuse_validation pins
that a tree saying otherwise cannot change a verdict). A gate given its
trees parses nothing and decides exactly as it does without them;
``ted_sculpt.kernel_gate`` also stopped parsing each input a second time
for the population gate.
"""
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ted_fixtures  # noqa: E402
from eaw_formats import (  # noqa: E402
    ted_format, ted_paint, ted_passability, ted_populate, ted_sculpt, ted_terrain)
from eaw_formats.ted_format import CopyOnWrite, RawBody  # noqa: E402
from ted_fixtures import object_record, team_entry  # noqa: E402
from test_ted_edit_parse_reuse import _ParseRecorder, _structure  # noqa: E402

CELLS = (("c", 1), ("c", 0x101), ("c", 5))
OBJECTS = (("c", 1), ("c", 0x102))


def _map(width=4, height=3, *, layers=True, codes=None):
    n = width * height
    cells = [(0x70 << 24) | ((i % 3) << 16) | (i * 101 & 0xFFFF) for i in range(n)]
    grid = ted_fixtures.height_grid(
        width, height, cells=cells,
        layers=(ted_fixtures.layer_list(ted_fixtures.retail_like_names())
                if layers else None))
    if codes is None:
        codes = [(0x1, 0x2, 0x20)[i % 3] for i in range(n)]
    return ted_fixtures.land_map(
        object_record(1001, 0xAA, (10.0, 20.0, 0.0), (0.0, 0.0, 0.0)),
        grid=grid, extra_terrain=ted_fixtures.passability_chunk(codes),
        team_entries=(team_entry(1001),)) + b"tail"


def _rewrite(image, mutate):
    ted = ted_format.parse(image)
    mutate(ted)
    return ted.to_bytes(use_cache=False)


def _heights(original):
    ted = ted_format.parse(original)
    grid = ted_terrain.read_height_grid(ted)
    values = [(v + 7) if v < 30000 else v for v in grid.s16_values]
    staged = ted_terrain.write_height_grid(ted, grid, values).to_bytes(use_cache=False)
    selected = frozenset(i for i, (a, b) in enumerate(zip(grid.s16_values, values)) if a != b)
    return staged, selected, values


def _layers(original):
    ted = ted_format.parse(original)
    grid = ted_terrain.read_height_grid(ted)
    values = [(v + 1) % 4 for v in grid.layer_indices]
    return ted_terrain.write_layer_indices(ted, grid, values).to_bytes(use_cache=False)


def _codes(original):
    ted = ted_format.parse(original)
    pgrid = ted_passability.read_passability_grid(ted, ted_terrain.read_height_grid(ted))
    values = [0x100 if c == 0x1 else c for c in pgrid.codes]
    return ted_passability.write_passability_grid(ted, pgrid, values).to_bytes(use_cache=False)


def _flip(image, offset):
    data = bytearray(image)
    data[offset] ^= 1
    return bytes(data)


def _cells_offset(image):
    return ted_format.parse(image).find_all(CELLS)[0].src_span.offset + 8


def _differential(original, staged, **trees):
    _, selected, values = _heights(original)
    ted_sculpt.differential_gate(original, staged, selected, values, **trees)


def _multi(original, staged, **trees):
    _, selected, values = _heights(original)
    ted_sculpt.differential_gate_multi(
        original, staged, (ted_sculpt.Patch(selected, values, 0xFFFF),), **trees)


def _cases():
    original = _map()
    heights, _, _ = _heights(original)
    off = _cells_offset(original)
    degraded = _rewrite(heights, lambda t: setattr(
        t.find_all(OBJECTS)[0], "body", RawBody(b"broken")))
    resized = _map(5, 3, codes=[0x1] * 15)
    no_table = _map(layers=False)
    bad_code = _rewrite(original, lambda t: setattr(
        t.find_all(ted_passability.PASSABILITY_PATH)[0].body, "payload",
        struct.pack("<12I", *([0x3] * 12))))
    return [
        ("differential-pass", _differential, original, heights),
        ("differential-unselected", _differential, original, _flip(heights, off + 2)),
        ("differential-length", _differential, original, heights + b"x"),
        ("multi-pass", _multi, original, heights),
        ("multi-unselected", _multi, original, _flip(heights, off + 3)),
        ("kernel-pass", ted_sculpt.kernel_gate, original, heights),
        ("kernel-degraded", ted_sculpt.kernel_gate, original, degraded),
        ("sculpt-registry-pass", ted_sculpt.registry_gate, original, heights),
        ("sculpt-registry-dims", ted_sculpt.registry_gate, original, resized),
        ("paint-registry-pass", ted_paint.registry_gate, original, _layers(original)),
        ("paint-registry-table", ted_paint.registry_gate, original, no_table),
        ("passability-registry-pass", ted_passability.registry_gate, original, _codes(original)),
        ("passability-registry-heights", ted_passability.registry_gate, original, heights),
        ("passability-registry-code", ted_passability.registry_gate, original, bad_code),
        ("codes-registry-pass", ted_passability.codes_registry_gate, original, heights),
        ("codes-registry-dims", ted_passability.codes_registry_gate, original, resized),
    ]


CASES = _cases()
_TREE_KEYS = {
    _differential: ("original_tree",),
    _multi: ("original_tree",),
}


def _outcome(call):
    try:
        call()
    except ted_populate.PopulateRefusal as exc:
        return f"{exc.error_class}: {exc}"
    return "passed"


def _keys(gate):
    return _TREE_KEYS.get(gate, ("original_tree", "staged_tree"))


@pytest.mark.parametrize("label,gate,original,staged", CASES, ids=[c[0] for c in CASES])
def test_gate_with_trees_parses_nothing_and_decides_the_same(
        label, gate, original, staged, monkeypatch):
    expected = _outcome(lambda: gate(original, staged))
    assert expected.startswith("passed") == label.endswith("-pass"), expected
    trees = {"original_tree": ted_format.parse(original),
             "staged_tree": ted_format.parse(staged)}
    shapes = {key: _structure(tree) for key, tree in trees.items()}
    supplied = {key: trees[key] for key in _keys(gate)}
    recorder = _ParseRecorder(monkeypatch)
    if gate in _TREE_KEYS:
        # The helpers above parse to build their arguments; count the gate.
        _, selected, values = _heights(original)
        recorder.calls.clear()
        if gate is _differential:
            call = lambda: ted_sculpt.differential_gate(  # noqa: E731
                original, staged, selected, values, **supplied)
        else:
            call = lambda: ted_sculpt.differential_gate_multi(  # noqa: E731
                original, staged, (ted_sculpt.Patch(selected, values, 0xFFFF),), **supplied)
    else:
        call = lambda: gate(original, staged, **supplied)  # noqa: E731
    assert _outcome(call) == expected
    assert recorder.calls == []
    monkeypatch.undo()
    for key, tree in trees.items():
        assert _structure(tree) == shapes[key]
    assert trees["original_tree"].to_bytes(use_cache=True) == original
    assert trees["staged_tree"].to_bytes(use_cache=True) == staged


def test_sculpt_kernel_gate_parses_each_input_once(monkeypatch):
    original = _map()
    staged, _, _ = _heights(original)
    recorder = _ParseRecorder(monkeypatch)
    ted_sculpt.kernel_gate(original, staged)
    assert sorted(len(data) for data, _ in recorder.calls) == sorted(
        [len(original), len(staged)])
    original_tree = ted_format.parse(original)
    recorder.calls.clear()
    ted_sculpt.kernel_gate(original, staged, original_tree=original_tree)
    assert [data for data, _ in recorder.calls] == [staged]


@pytest.mark.parametrize("bad", ["other-bytes", "edited-writer-result", "not-a-tree"])
def test_a_tree_of_other_bytes_is_declined(bad, monkeypatch):
    original = _map()
    staged, _, _ = _heights(original)
    ted = ted_format.parse(original)
    grid = ted_terrain.read_height_grid(ted)
    tree = {
        "other-bytes": ted_format.parse(staged),
        "edited-writer-result": ted_terrain.write_height_grid(
            ted, grid, [v + 1 for v in grid.s16_values]),
        "not-a-tree": original,
    }[bad]
    recorder = _ParseRecorder(monkeypatch)
    reused = ted_format.parse_reusing(original, tree)
    assert reused is not tree and reused == ted_format.parse(original)
    assert [data for data, _ in recorder.calls[:1]] == [original]
    monkeypatch.undo()
    for gate in (ted_sculpt.kernel_gate, ted_sculpt.registry_gate,
                 ted_passability.registry_gate, ted_paint.registry_gate):
        assert _outcome(lambda: gate(original, staged, original_tree=tree)) == _outcome(
            lambda: gate(original, staged))


@pytest.mark.parametrize("make", ["copy-on-write", "writer-result"])
def test_a_copy_that_still_represents_the_bytes_is_used(make, monkeypatch):
    # Reuse is decided by what the tree is, not where it came from.
    original = _map()
    ted = ted_format.parse(original)
    grid = ted_terrain.read_height_grid(ted)
    tree = (CopyOnWrite(ted).tree if make == "copy-on-write"
            else ted_terrain.write_height_grid(ted, grid, list(grid.s16_values)))
    assert tree._source is None
    recorder = _ParseRecorder(monkeypatch)
    assert ted_format.parse_reusing(original, tree) is tree
    assert recorder.calls == []


def test_parse_reusing_accepts_an_equal_copy_and_parses_without_a_tree():
    original = _map()
    tree = ted_format.parse(original)
    assert ted_format.parse_reusing(bytes(bytearray(original)), tree) is tree
    fresh = ted_format.parse_reusing(original)
    assert fresh is not tree and fresh == tree


def _chain(original, planes, *, reuse):
    """TED-Edit's stage_document order (tededit/kernel.py) over the gates,
    with or without tree reuse. Returns the staged bytes."""
    tree = ted_format.parse(original)
    original_tree = tree
    before, height_selected, patches = original, set(), []
    for name in ("heights", "layers", "passability"):
        if name not in planes:
            continue
        grid = ted_terrain.read_height_grid(tree)
        values = planes[name]
        path = None
        if name == "heights":
            previous, mask, expected = grid.s16_values, 0xFFFF, values
            staged_tree = ted_terrain.write_height_grid(tree, grid, values)
            registry = ted_sculpt.registry_gate
        elif name == "layers":
            previous, mask = grid.layer_indices, 0x00FF0000
            expected = [v << 16 for v in values]
            staged_tree = ted_terrain.write_layer_indices(tree, grid, values)
            registry = ted_paint.registry_gate
        else:
            pgrid = ted_passability.read_passability_grid(tree, grid)
            previous, mask, expected = pgrid.codes, 0xFFFFFFFF, values
            path = ted_passability.PASSABILITY_PATH
            staged_tree = ted_passability.write_passability_grid(tree, pgrid, values)
            registry = ted_passability.registry_gate
        selected = frozenset(i for i, (a, b) in enumerate(zip(previous, values)) if a != b)
        staged = staged_tree.to_bytes(use_cache=False)
        kw = {"original_tree": tree} if reuse else {}
        ted_sculpt.differential_gate(before, staged, selected, expected,
                                     byte_mask=mask, chunk_path=path, **kw)
        parsed = ted_format.parse(staged)  # the one real round trip
        if reuse:
            kw["staged_tree"] = parsed
        ted_sculpt.kernel_gate(before, staged, **kw)
        assert parsed.to_bytes(use_cache=False) == staged
        registry(before, staged, **kw)
        if path is None:
            height_selected |= selected
        else:
            patches.append(ted_sculpt.Patch(selected, expected, mask, path))
        before, tree = staged, (parsed if reuse else ted_format.parse(staged))
    if height_selected:
        patches.append(ted_sculpt.Patch(
            frozenset(height_selected), ted_terrain.read_height_grid(tree).cells_u32,
            0x00FFFFFF))
    ted_sculpt.differential_gate_multi(
        original, before, patches, **({"original_tree": original_tree} if reuse else {}))
    return before


def test_save_chain_with_reuse_parses_each_staged_image_once(monkeypatch):
    original = _map()
    ted = ted_format.parse(original)
    grid = ted_terrain.read_height_grid(ted)
    planes = {
        "heights": [v + 3 for v in grid.s16_values],
        "layers": [(v + 2) % 4 for v in grid.layer_indices],
        "passability": [0x80 if c == 0x2 else c for c in
                        ted_passability.read_passability_grid(ted, grid).codes],
    }
    plain = _chain(original, planes, reuse=False)
    recorder = _ParseRecorder(monkeypatch)
    reused = _chain(original, planes, reuse=True)
    assert reused == plain
    # The original once, then each plane's staged bytes once.
    assert len(recorder.calls) == 1 + len(planes)
    assert len({data for data, _ in recorder.calls}) == len(recorder.calls)
