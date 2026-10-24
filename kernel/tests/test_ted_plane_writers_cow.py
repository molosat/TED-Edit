"""Terrain plane writers copy only their grid chunk's path (2026-10-23).

write_height_grid, write_layer_indices and write_passability_grid used to
``copy.deepcopy`` the whole tree: 1.5 s of a TED-Edit save after one brush
stroke on a 5 MB land map. They now own the c:1/c:101/c:5 (or c:1/c:10A)
path through CopyOnWrite and share every other node with their input.

Each test pins three things: the bytes equal the old deepcopy writer's;
the input tree is never touched (identity snapshot, equality with a fresh
parse, and ``to_bytes(use_cache=True)`` still the source); and the result
shares the untouched nodes instead of copying them.
"""
import copy
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ted_fixtures  # noqa: E402
from eaw_formats import ted_format, ted_passability, ted_terrain  # noqa: E402
from ted_fixtures import object_record, team_entry  # noqa: E402
from test_ted_edit_parse_reuse import _real_map, _structure  # noqa: E402

CELLS = (("c", 1), ("c", 0x101), ("c", 5))


def _fixture():
    width, height = 5, 4
    cells = [(0xA0 << 24) | ((i % 7) << 16) | (i * 37 & 0xFFFF)
             for i in range(width * height)]
    codes = [(0x1, 0x2, 0x20, 0x80, 0x100)[i % 5] for i in range(width * height)]
    return ted_fixtures.land_map(
        object_record(1001, 0xAA, (10.0, 20.0, 0.0), (0.0, 0.0, 0.0)),
        object_record(1002, 0xBB, (30.0, 40.0, 5.0), (0.0, 0.0, 45.0)),
        grid=ted_fixtures.height_grid(width, height, cells=cells),
        extra_terrain=ted_fixtures.passability_chunk(codes),
        team_entries=(team_entry(1001),))


SOURCES = ["fixture", "corellia", "muunilinst"]


def _source(name):
    return _fixture() if name == "fixture" else _real_map(name)


def _heights(grid):
    return [((v * 3 + 11) & 0xFFFF) - 0x10000 if (v * 3 + 11) & 0x8000
            else (v * 3 + 11) & 0xFFFF for v in grid.s16_values]


def _layers(grid):
    return [(v + 5) % 64 for v in grid.layer_indices]


def _codes(pgrid):
    cycle = sorted(ted_passability.KNOWN_CODES)
    return [cycle[(cycle.index(c) + 1) % len(cycle)] if c in cycle else c
            for c in pgrid.codes]


def _deepcopy_reference(ted, path, payload):
    """The writers' pre-2026-10-23 body: deep copy, then patch the payload."""
    out = copy.deepcopy(ted)
    node, = out.find_all(path)
    node.body.payload = payload
    return out.to_bytes(use_cache=False)


def _write(kind, ted):
    """(result tree, chunk path, expected payload) for one writer."""
    grid = ted_terrain.read_height_grid(ted)
    if kind == "heights":
        values = _heights(grid)
        out = ted_terrain.write_height_grid(ted, grid, values)
        payload = b"".join(struct.pack("<I", (c & 0xFFFF0000) | (v & 0xFFFF))
                           for c, v in zip(grid.cells_u32, values))
        return out, CELLS, payload
    if kind == "layers":
        values = _layers(grid)
        out = ted_terrain.write_layer_indices(ted, grid, values)
        payload = b"".join(struct.pack("<I", (c & 0xFF00FFFF) | (v << 16))
                           for c, v in zip(grid.cells_u32, values))
        return out, CELLS, payload
    pgrid = ted_passability.read_passability_grid(ted, grid)
    values = _codes(pgrid)
    out = ted_passability.write_passability_grid(ted, pgrid, values)
    return (out, ted_passability.PASSABILITY_PATH,
            struct.pack(f"<{len(values)}I", *values))


def _all_nodes(tree):
    out, stack = [], list(tree.roots)
    while stack:
        node = stack.pop()
        out.append(node)
        if isinstance(node.body, ted_format.ChunkBody):
            stack.extend(node.body.children)
    return out


@pytest.mark.parametrize("kind", ["heights", "layers", "passability"])
@pytest.mark.parametrize("source", SOURCES)
def test_writer_keeps_bytes_and_never_touches_its_input(kind, source):
    raw = _source(source)
    ted = ted_format.parse(raw)
    shape = _structure(ted)
    out, path, payload = _write(kind, ted)
    staged = out.to_bytes(use_cache=False)

    reference = ted_format.parse(raw)
    assert staged == _deepcopy_reference(reference, path, payload)
    node, = ted_format.parse(staged).find_all(path)
    assert node.body.payload == payload
    # The input: same objects, same values, still its source's parse.
    assert _structure(ted) == shape
    assert ted == ted_format.parse(raw)
    assert ted.to_bytes(use_cache=True) == raw
    assert ted.to_bytes(use_cache=False) == raw
    # The result has no stale cached source: both encodings agree.
    assert out.to_bytes(use_cache=True) == staged


@pytest.mark.parametrize("kind", ["heights", "layers", "passability"])
@pytest.mark.parametrize("source", SOURCES)
def test_writer_copies_only_its_chunk_path(kind, source):
    ted = ted_format.parse(_source(source))
    out, path, _ = _write(kind, ted)
    before = {id(n) for n in _all_nodes(ted)}
    copied = [n for n in _all_nodes(out) if id(n) not in before]
    # Exactly the chunks on the grid's path are new; nothing else is copied.
    assert sorted(n.type_id for n in copied) == sorted(ident for _, ident in path)
    target, = out.find_all(path)
    assert any(target is n for n in copied)
    assert out.roots is not ted.roots
    for mine, theirs in zip(out.roots, ted.roots):
        if mine.type_id != path[0][1]:
            assert mine is theirs


def test_writer_output_can_be_written_again_without_touching_the_first():
    """ted_stages chains the writers: heights, then layers, then passability."""
    raw = _fixture()
    ted = ted_format.parse(raw)
    shape = _structure(ted)
    heights, _, _ = _write("heights", ted)
    heights_bytes = heights.to_bytes(use_cache=False)
    heights_shape = _structure(heights)
    layers, _, _ = _write("layers", heights)
    both, _, _ = _write("passability", layers)
    assert _structure(heights) == heights_shape
    assert heights.to_bytes(use_cache=False) == heights_bytes
    assert _structure(ted) == shape
    assert ted.to_bytes(use_cache=True) == raw
    final = ted_format.parse(both.to_bytes(use_cache=False))
    grid = ted_terrain.read_height_grid(ted)
    expected = [(c & 0xFF000000) | (layer << 16) | (h & 0xFFFF) for c, h, layer
                in zip(grid.cells_u32, _heights(grid), _layers(grid))]
    assert list(ted_terrain.read_height_grid(final).cells_u32) == expected
    pgrid = ted_passability.read_passability_grid(ted, grid)
    assert list(ted_passability.read_passability_grid(final, grid).codes) == _codes(pgrid)


@pytest.mark.parametrize("kind", ["heights", "layers", "passability"])
def test_refusals_leave_the_input_untouched(kind):
    raw = _fixture()
    ted = ted_format.parse(raw)
    shape = _structure(ted)
    grid = ted_terrain.read_height_grid(ted)
    with pytest.raises(ted_terrain.TerrainRefusal):
        if kind == "heights":
            ted_terrain.write_height_grid(ted, grid, [70000] * len(grid.s16_values))
        elif kind == "layers":
            ted_terrain.write_layer_indices(ted, grid, [64] * len(grid.layer_indices))
        else:
            pgrid = ted_passability.read_passability_grid(ted, grid)
            ted_passability.write_passability_grid(ted, pgrid, [0x3] * len(pgrid.codes))
    assert _structure(ted) == shape
    assert ted.to_bytes(use_cache=True) == raw
