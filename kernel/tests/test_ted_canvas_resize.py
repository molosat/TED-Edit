"""Synthetic editor-resize coverage; no map or game assets are required."""
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ted_fixtures as fx  # noqa: E402
from eaw_formats import ted_canvas as tc, ted_populate, ted_terrain  # noqa: E402

TEAM_CRC = sorted(ted_populate.TEAM_ASSIGNABLE_CRCS)[0]
from eaw_formats.ted_format import ChunkBody, MiniBody, parse  # noqa: E402
from eaw_formats.ted_passability import read_passability_grid  # noqa: E402


def _template(width=63, height=63, **kwargs):
    cells = [((i % 251) << 24) | (i % 30000) for i in range(width * height)]
    raw = fx.canvas_land_template(
        width, height, cells=cells, rim=(2, 0x100),
        bounds=(40.0, 60.0, 80.0, 100.0),
        records=(fx.modern_object_record(
            1, TEAM_CRC, (600.0, 500.0, 0.0), (0.0, 0.0, 0.0)),),
        team_entries=(fx.team_entry(1, vec=(0.75, 0.875)),), **kwargs)
    ted = parse(raw)
    ted.find_all(tc.ZONES_PATH)[0].body.payload = b"\x01" * 8
    # Generic canvas normalizes this to m:2. Resize must preserve it.
    camera = ted.find_all(tc.CAMERA_PATH)[0]
    for mini in camera.body.minis if isinstance(camera.body, MiniBody) else ():
        if mini.mini_id == 0x16:
            mini.payload = struct.pack("<fff", 17.0, 23.0, 4.0)
    return ted.to_bytes(use_cache=False)


def _chunk(raw, path):
    node = parse(raw).find_all(path)[0]
    return raw[node.src_span.offset:node.src_span.offset + node.src_span.length]


def _minis(raw, path):
    return {mini.mini_id: mini.payload
            for mini in parse(raw).find_all(path)[0].body.minis}


def _walk_chunks(nodes, parent=()):
    for node in nodes:
        path = parent + (("c", node.type_id),)
        yield path, node
        if isinstance(node.body, ChunkBody):
            yield from _walk_chunks(node.body.children, path)


@pytest.mark.parametrize("patches", [(3, 3), (3, 2), (1, 1), (1, 3), (13, 1), (1, 13), (20, 20)])
def test_resize_preserves_origin_overlap_and_unrelated_bytes(patches):
    raw = _template()
    staged = tc.resize_land(raw, patches)
    width, height = (31 * p + 1 for p in patches)
    before, after = parse(raw), parse(staged)
    old = ted_terrain.read_height_grid(before)
    new = ted_terrain.read_height_grid(after)
    old_codes = read_passability_grid(before, old).codes
    new_codes = read_passability_grid(after, new).codes
    assert (new.width, new.height) == (width, height)
    for y in range(height):
        for x in range(width):
            overlap = x < old.width and y < old.height
            assert new.cells_u32[y * width + x] == (
                old.cells_u32[y * old.width + x] if overlap else tc.RESIZE_FILL_HEIGHT)
            assert new_codes[x * height + y] == (
                old_codes[x * old.height + y] if overlap else tc.RESIZE_FILL_CODE)

    for path in (tc.ZONES_PATH, tc.OBJECT_LIST_PATH, tc.CAMERA_PATH, tc.LAYERS_PATH):
        assert _chunk(staged, path) == _chunk(raw, path)
    # The editor recomputes team entries' position fractions for the new width.
    entry = parse(staged).find_all((("c", 2), ("c", 0x0B)))[0]
    fractions = {m.mini_id: m.payload for m in entry.body.minis}
    assert struct.unpack("<I", fractions[0x0C])[0] == 1
    assert struct.unpack("<f", fractions[0x0E])[0] == struct.unpack(
        "<f", struct.pack("<f", 600.0 / (20 * width)))[0]
    header = _minis(staged, tc.HEADER_PATH)
    assert struct.unpack("<f", header[0x10])[0] == 20 * width
    assert struct.unpack("<f", header[0x11])[0] == 20 * height
    dims = _minis(staged, tc.TERRAIN_DIMS_PATH)
    for mini_id, value in ((0, width), (1, height), (4, width * height)):
        assert struct.unpack("<I", dims[mini_id])[0] == value
    old_bounds = _minis(raw, tc.BOUNDS_PATH)
    bounds = _minis(staged, tc.BOUNDS_PATH)
    assert bounds[5] == old_bounds[5]
    assert struct.unpack("<fff", bounds[6]) == (
        20 * width - 80.0, 20 * height - 100.0, 0.0)

    # Independently whitelist all changed leaf payloads and minis, including
    # metadata that generic canvas minting would otherwise materialize.
    allowed_minis = {tc.HEADER_PATH: {0x10, 0x11},
                     tc.TERRAIN_DIMS_PATH: {0, 1, 4}, tc.BOUNDS_PATH: {6}}
    for path, node in _walk_chunks(before.roots):
        if path in allowed_minis:
            a, b = _minis(raw, path), _minis(staged, path)
            assert a.keys() == b.keys()
            assert {k: v for k, v in a.items() if k not in allowed_minis[path]} == {
                k: v for k, v in b.items() if k not in allowed_minis[path]}
        elif path not in (tc.CELLS_PATH, tc.PASSABILITY_PATH) and path[0] != ("c", 2):
            # Containers' derived lengths change, but their leaf bytes do not.
            if not isinstance(node.body, ChunkBody):
                assert _chunk(raw, path) == _chunk(staged, path)


def test_same_size_returns_original_bytes():
    raw = _template(header=(0x00, 0x01, 0x10, 0x11))
    assert tc.resize_land(raw, (2, 2)) is raw


def test_resize_does_not_materialize_missing_header_fields():
    raw = _template(header=(0x00, 0x01, 0x10, 0x11))
    staged = tc.resize_land(raw, (1, 1))
    assert _minis(raw, tc.HEADER_PATH).keys() == _minis(staged, tc.HEADER_PATH).keys()


@pytest.mark.parametrize("dims", [(40, 32), (32, 40), (31, 32)])
def test_refuses_source_dimensions_outside_editor_law(dims):
    with pytest.raises(tc.CanvasRefusal) as error:
        tc.resize_land(_template(*dims), (2, 2))
    assert error.value.error_class == "dims-not-editor-law"


def test_refuses_space_map():
    with pytest.raises(tc.CanvasRefusal) as error:
        tc.resize_land(fx.canvas_space_template(), (2, 2))
    assert error.value.error_class == "kind-mismatch"


@pytest.mark.parametrize("patches, error_class", [
    ((21, 1), "dims-out-of-range"), ((1, 21), "dims-out-of-range"),
    ((0, 1), "invalid-arguments"), ((-1, 1), "invalid-arguments"),
    ((1.5, 1), "invalid-arguments"), ((True, 1), "invalid-arguments"),
    ((1,), "invalid-arguments"), ("2x2", "invalid-arguments"),
])
def test_refuses_invalid_patch_counts(patches, error_class):
    with pytest.raises(tc.CanvasRefusal) as error:
        tc.resize_land(_template(), patches)
    assert error.value.error_class == error_class


def test_plain_grow_still_refuses_nonempty_zones():
    raw = _template()
    with pytest.raises(tc.CanvasRefusal, match="resize_land") as error:
        tc.validate_template(parse(raw), "land", "grow", raw=raw)
    assert error.value.error_class == "zone-list-present"


def test_resize_retains_grow_template_validation():
    raw = _template(camera="raw28")
    with pytest.raises(tc.CanvasRefusal) as error:
        tc.resize_land(raw, (1, 1))
    assert error.value.error_class == "template-invalid"


@pytest.mark.parametrize("patch_count", [13, 20])
def test_new_land_dimensions_accept_editor_limit_without_override(patch_count: int) -> None:
    raw: bytes = fx.canvas_land_template(63, 63)
    facts: tc.TemplateFacts = tc.validate_template(parse(raw), "land", "new", raw=raw)
    vertices: int = tc.PATCH_VERTICES * patch_count + 1
    assert tc.plan_land_dims(f"{patch_count}x{patch_count}", None, "new", facts) == (
        (vertices, vertices), (patch_count, patch_count))
