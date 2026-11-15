"""Verify space extent writes against independent byte splices, without game assets."""
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ted_fixtures as fx  # noqa: E402
from eaw_formats import ted_canvas as tc  # noqa: E402
from eaw_formats.ted_format import ChunkBody, ChunkNode, MiniBody, MiniNode, TedFile, mini_span, parse  # noqa: E402

MINI_HEADER_BYTES = 2
SOURCE_EXTENT = (10000.0, 8000.0)
GROWN_EXTENT = (12000.0, 10000.0)
SHRUNK_EXTENT = (6000.0, 4000.0)
SOURCE_CORNERS = {
    0x04: (-5000.0, -4000.0, -777.0),
    0x05: (5000.0, 4000.0, 888.0),
    0x07: (-4700.0, -3500.0, -23.0),
    0x08: (4300.0, 3100.0, 29.0),
}
GROWN_CORNERS = {
    0x04: (-6000.0, -5000.0, -777.0),
    0x05: (6000.0, 5000.0, 888.0),
    0x07: (-5700.0, -4500.0, -23.0),
    0x08: (5300.0, 4100.0, 29.0),
}
SHRUNK_CORNERS = {
    0x04: (-3000.0, -2000.0, -777.0),
    0x05: (3000.0, 2000.0, 888.0),
    0x07: (-2700.0, -1500.0, -23.0),
    0x08: (2300.0, 1100.0, 29.0),
}


def _find_minis(ted: TedFile, path: tuple[tuple[str, int], ...]) -> dict[int, MiniNode]:
    node: ChunkNode = ted.find_all(path)[0]
    assert isinstance(node.body, MiniBody)
    return {mini.mini_id: mini for mini in node.body.minis}


def _template() -> bytes:
    ted: TedFile = parse(fx.canvas_space_template(SOURCE_EXTENT))
    bounds: dict[int, MiniNode] = _find_minis(ted, tc.BOUNDS_PATH)
    for mini_id, corner in SOURCE_CORNERS.items():
        bounds[mini_id].payload = struct.pack("<fff", *corner)
    # Existing objects and opaque carriers cannot be normalized by resize.
    records: ChunkNode = ted.find_all(tc.OBJECT_LIST_PATH)[0]
    populated: TedFile = parse(fx.land_map(fx.modern_object_record(
        1, 0xDEADBEEF, (400.0, -500.0, -60.0), (0.0, 0.0, 0.0))))
    records.body = populated.find_all(tc.OBJECT_LIST_PATH)[0].body
    return ted.to_bytes(use_cache=False) + fx.chunk(0x13, b"opaque sentinel")


@pytest.mark.parametrize("extent,corners", [
    (GROWN_EXTENT, GROWN_CORNERS), (SHRUNK_EXTENT, SHRUNK_CORNERS),
])
def test_resize_space_matches_only_six_exact_payload_splices(
    extent: tuple[float, float], corners: dict[int, tuple[float, float, float]],
) -> None:
    raw: bytes = _template()
    expected: bytearray = bytearray(raw)
    before: TedFile = parse(raw)
    replacements: dict[tuple[tuple[str, int], ...], dict[int, bytes]] = {
        tc.HEADER_PATH: {
            0x10: struct.pack("<f", extent[0]), 0x11: struct.pack("<f", extent[1])},
        tc.BOUNDS_PATH: {
            mini_id: struct.pack("<fff", *corner) for mini_id, corner in corners.items()},
    }
    for path, payloads in replacements.items():
        node: ChunkNode = before.find_all(path)[0]
        minis: dict[int, MiniNode] = _find_minis(before, path)
        for mini_id, payload in payloads.items():
            start: int = mini_span(node, minis[mini_id]).offset + MINI_HEADER_BYTES
            expected[start:start + len(payload)] = payload
    assert tc.resize_space(raw, extent) == bytes(expected)


def test_resize_space_same_extent_returns_original_object() -> None:
    raw: bytes = _template()
    assert tc.resize_space(raw, SOURCE_EXTENT) is raw


def test_resize_space_noop_preserves_inset_rounding() -> None:
    ted: TedFile = parse(_template())
    playable_min: MiniNode = _find_minis(ted, tc.BOUNDS_PATH)[0x07]
    playable_min.payload = struct.pack("<fff", 0.1, 0.1, -23.0)
    raw: bytes = ted.to_bytes(use_cache=False)
    assert tc.resize_space(raw, SOURCE_EXTENT) is raw


@pytest.mark.parametrize("extent,error_class", [
    ((0.0, 10000.0), "extent-invalid"),
    ((float("nan"), 10000.0), "extent-invalid"),
    ((float("inf"), 10000.0), "extent-invalid"),
    ((1e100, 10000.0), "extent-invalid"),
    ((0.1, 10000.0), "extent-invalid"),
    ((1e-40, 10000.0), "extent-invalid"),
    ((True, 10000.0), "invalid-arguments"),
    ((10000.0,), "invalid-arguments"),
    ([10000.0, 10000.0], "invalid-arguments"),
    ("12000x8000", "invalid-arguments"),
])
def test_resize_space_rejects_invalid_extent(extent: object, error_class: str) -> None:
    with pytest.raises(tc.CanvasRefusal) as error:
        tc.resize_space(_template(), extent)
    assert error.value.error_class == error_class


@pytest.mark.parametrize("mini_id,payload,message", [
    (0x04, struct.pack("<fff", -4999.0, -4000.0, 0.0), "agree exactly"),
    (0x05, b"short", "12-byte mini"),
    (0x07, struct.pack("<fff", float("nan"), 0.0, 0.0), "not finite"),
    (0x08, struct.pack("<fff", 6000.0, 3000.0, 0.0), "inside"),
])
def test_resize_space_refuses_invalid_bounds(
    mini_id: int, payload: bytes, message: str,
) -> None:
    ted: TedFile = parse(_template())
    _find_minis(ted, tc.BOUNDS_PATH)[mini_id].payload = payload
    raw: bytes = ted.to_bytes(use_cache=False)
    with pytest.raises(tc.CanvasRefusal, match=message):
        tc.resize_space(raw, GROWN_EXTENT)


@pytest.mark.parametrize("missing", [False, True])
def test_resize_space_refuses_ambiguous_bound_minis(missing: bool) -> None:
    ted: TedFile = parse(_template())
    node: ChunkNode = ted.find_all(tc.BOUNDS_PATH)[0]
    assert isinstance(node.body, MiniBody)
    if missing:
        node.body.minis = [mini for mini in node.body.minis if mini.mini_id != 0x07]
    else:
        node.body.minis.append(node.body.minis[0])
    with pytest.raises(tc.CanvasRefusal):
        tc.resize_space(ted.to_bytes(use_cache=False), GROWN_EXTENT)


@pytest.mark.parametrize("path", [tc.HEADER_PATH, tc.BOUNDS_PATH])
def test_resize_space_refuses_duplicate_chunks(path: tuple[tuple[str, int], ...]) -> None:
    ted: TedFile = parse(_template())
    duplicate: ChunkNode = ted.find_all(path)[0]
    if path == tc.HEADER_PATH:
        ted.roots.append(duplicate)
    else:
        assert isinstance(ted.roots[1].body, ChunkBody)
        ted.roots[1].body.children.append(duplicate)
    with pytest.raises(tc.CanvasRefusal):
        tc.resize_space(ted.to_bytes(use_cache=False), GROWN_EXTENT)


@pytest.mark.parametrize("missing", [False, True])
def test_resize_space_refuses_ambiguous_header_dimensions(missing: bool) -> None:
    ted: TedFile = parse(_template())
    node: ChunkNode = ted.find_all(tc.HEADER_PATH)[0]
    assert isinstance(node.body, MiniBody)
    if missing:
        node.body.minis = [mini for mini in node.body.minis if mini.mini_id != 0x10]
    else:
        node.body.minis.append(_find_minis(ted, tc.HEADER_PATH)[0x10])
    with pytest.raises(tc.CanvasRefusal):
        tc.resize_space(ted.to_bytes(use_cache=False), GROWN_EXTENT)


def test_resize_space_refuses_inset_clamping_with_capture_guidance() -> None:
    with pytest.raises(tc.CanvasRefusal, match="stock-editor shrink") as error:
        tc.resize_space(_template(), (1000.0, 1000.0))
    assert error.value.error_class == "extent-invalid"


def test_resize_space_refuses_team_table_with_capture_guidance() -> None:
    raw: bytes = _template() + fx.chunk(0x02, b"", container_bit=True)
    with pytest.raises(tc.CanvasRefusal, match="stock-editor resize capture"):
        tc.resize_space(raw, GROWN_EXTENT)


def test_resize_space_refuses_land_kind() -> None:
    with pytest.raises(tc.CanvasRefusal) as error:
        tc.resize_space(fx.canvas_land_template(63, 63), GROWN_EXTENT)
    assert error.value.error_class == "kind-mismatch"


def test_resize_space_refuses_land_only_carriers() -> None:
    ted: TedFile = parse(_template())
    land: TedFile = parse(fx.canvas_land_template(63, 63))
    assert isinstance(ted.roots[1].body, ChunkBody)
    ted.roots[1].body.children.append(land.find_all(tc.TERRAIN_PATH)[0])
    with pytest.raises(tc.CanvasRefusal, match="land-only"):
        tc.resize_space(ted.to_bytes(use_cache=False), GROWN_EXTENT)


def test_one_axis_resize_preserves_other_axis_float_bits() -> None:
    ted: TedFile = parse(_template())
    bounds: dict[int, MiniNode] = _find_minis(ted, tc.BOUNDS_PATH)
    source_min: tuple[float, float, float] = (0.1, -3500.0, -23.0)
    bounds[0x07].payload = struct.pack("<fff", *source_min)
    raw: bytes = ted.to_bytes(use_cache=False)
    after: TedFile = parse(tc.resize_space(raw, (SOURCE_EXTENT[0], GROWN_EXTENT[1])))
    actual: dict[int, MiniNode] = _find_minis(after, tc.BOUNDS_PATH)
    for mini_id in SOURCE_CORNERS:
        assert actual[mini_id].payload[:4] == bounds[mini_id].payload[:4]
