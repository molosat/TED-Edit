"""Capture-free regression gates for generated Petroglyph New templates."""
import hashlib
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_canvas as tc  # noqa: E402
from eaw_formats.ted_blank import build_new_land, build_new_space  # noqa: E402
from eaw_formats.ted_format import ChunkBody, MiniBody, RawBody, parse  # noqa: E402
from eaw_formats.ted_passability import read_passability_grid  # noqa: E402
from eaw_formats.ted_terrain import read_height_grid  # noqa: E402

# Derived from read-only editor captures on 2026-10-12, not from the generator.
LAND_SHA256 = "5bd793b8943060c165f3efbbb35f02307c97dce823eee6c8154c5f7e563e79a6"
SPACE_SHA256 = "b0f7466baab9f03bbdb771dbcc9f1c16a0ae7ac92e5d925eb85c220e6997504a"


@pytest.mark.parametrize("builder,length,digest", [
    (build_new_land, 201075, LAND_SHA256),
    (build_new_space, 874, SPACE_SHA256),
])
def test_editor_capture_digest(builder, length, digest):
    raw = builder()
    assert len(raw) == length
    assert hashlib.sha256(raw).hexdigest() == digest
    ted = parse(raw)
    assert not ted.degradations and ted.tail == b""
    assert ted.to_bytes(use_cache=False) == raw


@pytest.mark.parametrize("kind,builder", [("land", build_new_land), ("space", build_new_space)])
def test_validate_new_template(kind, builder):
    raw = builder()
    facts = tc.validate_template(parse(raw), kind, "new", raw=raw)
    assert facts.kind == kind and facts.mode == "new"
    assert facts.object_records == 0 and not facts.has_team_table
    assert facts.materialize == ()
    if kind == "land":
        assert facts.dims == (156, 156)
        assert facts.planes.height_low == 0 and facts.planes.layer == 0
        assert facts.planes.light_values == (0,)
        assert facts.planes.rim_width == 2 and facts.planes.rim_value == 2
        assert facts.planes.passability_histogram == {1: 23104, 2: 1232}
    else:
        assert facts.extent == (10000.0, 10000.0) and facts.planes is None


def _sole(ted, path):
    nodes = ted.find_all(path)
    assert len(nodes) == 1
    return nodes[0]


def test_land_planes_layers_and_empty_lists():
    ted = parse(build_new_land())
    for path in (tc.CELLS_PATH, tc.PASSABILITY_PATH):
        body = _sole(ted, path).body
        assert isinstance(body, RawBody) and len(body.payload) == 156 * 156 * 4
    heights = read_height_grid(ted)
    assert set(heights.cells_u32) == {0}
    passability = read_passability_grid(ted, heights)
    for x in range(156):
        for y in range(156):
            expected = 2 if min(x, y, 155 - x, 155 - y) < 2 else 1
            assert passability.codes[x * 156 + y] == expected
    layers = _sole(ted, tc.LAYERS_PATH).body
    assert isinstance(layers, ChunkBody) and len(layers.children) == 64
    for slot, layer in enumerate(layers.children):
        assert layer.type_id == 3 and isinstance(layer.body, MiniBody)
        minis = {m.mini_id: m.payload for m in layer.body.minis}
        assert len(minis) == 12
        assert minis[0x0C] == (b"W_512TemperateDirt00\x00" if slot == 0 else b"\x00")
        assert minis[0x13] == (b"W_512TemperateDirt00_B\x00" if slot == 0 else b"\x00")
        assert struct.unpack("<f", minis[0x07])[0] == (256.0 if slot == 0 else 100.0)
    objects = _sole(ted, tc.OBJECT_LIST_PATH).body
    assert isinstance(objects, ChunkBody) and objects.children == []
    zones = _sole(ted, tc.ZONES_PATH).body
    assert isinstance(zones, RawBody) and zones.payload == b""
    camera = _sole(ted, tc.CAMERA_PATH).body
    assert isinstance(camera, MiniBody)
    assert tuple((m.mini_id, len(m.payload)) for m in camera.minis) == tc.CAMERA_STREAM


def test_space_has_no_land_records():
    ted = parse(build_new_space())
    for path in (tc.TERRAIN_PATH, tc.PASSABILITY_PATH, tc.ZONES_PATH, tc.CAMERA_PATH):
        assert ted.find_all(path) == []
    objects = _sole(ted, tc.OBJECT_LIST_PATH).body
    assert isinstance(objects, ChunkBody) and objects.children == []
    camera = _sole(ted, tc.SPACE_CAMERA_PATH).body
    assert isinstance(camera, RawBody) and len(camera.payload) == tc.CAMERA_STREAM_BYTES


@pytest.mark.parametrize("dims,length", [((156, 156), 201075), ((249, 187), 378891)])
@pytest.mark.parametrize("light", ["ff", "replay"])
def test_mint_land_at_five_by_five_and_eight_by_six(dims, length, light):
    raw = build_new_land()
    result = tc.mint_canvas(raw, mode="new", kind="land", dims=dims, light=light)
    assert len(result.staged_bytes) == length
    facts = tc.validate_template(parse(result.staged_bytes), "land", "new", raw=result.staged_bytes)
    assert facts.dims == dims
    tc.canvas_differential_gate(raw, result.staged_bytes, result.sites)
    tc.readback_gate(result.staged_bytes, result)
    tc.template_invariants_gate(raw, result.staged_bytes, result)


def test_mint_space_at_four_thousand():
    raw = build_new_space()
    result = tc.mint_canvas(raw, mode="new", kind="space", extent=(4000.0, 4000.0))
    assert len(result.staged_bytes) == 874
    facts = tc.validate_template(parse(result.staged_bytes), "space", "new", raw=result.staged_bytes)
    assert facts.extent == (4000.0, 4000.0)
    tc.canvas_differential_gate(raw, result.staged_bytes, result.sites)
    tc.readback_gate(result.staged_bytes, result)
    tc.template_invariants_gate(raw, result.staged_bytes, result)
