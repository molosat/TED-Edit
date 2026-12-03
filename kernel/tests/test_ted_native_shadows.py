"""Compare the optional native shadow plane with the NumPy reference.

Each comparison uses the same height payload and lighting inputs for both bakes.
"""

import math
import os
import random
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

import ted_fixtures as fixtures
from eaw_formats import _native, ted_format as tf, ted_rotate as rotate
from eaw_formats.meg_format import MegArchive, MegEntry
from test_ted_corpus import _archives_in, _ted_entries
from test_ted_native import _MAP_FIXTURES
from test_ted_rotate import map_bytes

np: ModuleType = pytest.importorskip("numpy")

_TERRAIN_PATH = (("c", 1), ("c", 0x101), ("c", 5))
_VERTEX_BYTES = 4
_LIGHT_BYTE = 3
_HEIGHT_STRIDE = 2  # Each vertex is two 16-bit words; the first holds height.
_WATER_HEIGHT_WORLD = 20.0
_WATER_OFF = 0
_WATER_ON = 1
_TILT_RADIANS = 0.25
_DIAGONAL_RADIANS = math.pi / 4
_AXIS_RADIANS = 0.0
_SPIKE_HEIGHT_SHORTS = 3000
_ROUGH_SEED = 241010
_DEFAULT_LIGHTING = (_WATER_OFF, _WATER_HEIGHT_WORLD, _DIAGONAL_RADIANS, _TILT_RADIANS)

LightingInputs = tuple[int, float, float, float]
SunVector = tuple[float, float, float]
NativeBake = Callable[[bytes, int, int, float, SunVector], bytes]


@pytest.fixture(scope="module")
def bake_native() -> NativeBake:
    if _native.native is None:
        pytest.skip("optional _ted_native unavailable or disabled; run kernel/native/ted_native/build.cmd")
    bake: NativeBake | None = getattr(_native.native, "bake_shadow_plane", None)
    if bake is None:
        pytest.skip("_ted_native has no shadow accelerator; rebuild with kernel/native/ted_native/build.cmd")
    return bake


def bake_numpy_plane(payload: bytes, side: int, lighting: LightingInputs) -> bytes:
    heights: np.ndarray = np.frombuffer(payload, dtype="<i2")[::_HEIGHT_STRIDE].reshape(side, side)
    result = bytearray(payload)
    rotate._light_numpy(np, result, heights.astype(np.int64), *lighting)
    return bytes(result[_LIGHT_BYTE::_VERTEX_BYTES])


def assert_plane_matches(payload: bytes, lighting: LightingInputs, bake_native: NativeBake) -> None:
    side: int = math.isqrt(len(payload) // _VERTEX_BYTES)
    mode, water, azimuth, tilt = lighting
    direction: SunVector = (
        math.cos(tilt) * math.sin(azimuth), -math.cos(tilt) * math.cos(azimuth), math.sin(tilt)
    )
    assert bake_native(payload, side, mode, water, direction) == bake_numpy_plane(payload, side, lighting)


def find_square_payload(tree: tf.TedFile) -> bytes | None:
    nodes: list[tf.ChunkNode | tf.MiniNode] = tree.find_all(_TERRAIN_PATH)
    if len(nodes) != 1 or not isinstance(nodes[0], tf.ChunkNode):
        return None
    body: tf.Body = nodes[0].body
    if not isinstance(body, tf.RawBody):
        return None
    payload: bytes = body.payload
    side: int = math.isqrt(len(payload) // _VERTEX_BYTES)
    # The production bake requires a nonempty square grid.
    return payload if side > 0 and len(payload) == _VERTEX_BYTES * side * side else None


@pytest.mark.parametrize("side", [1, 2, 13])
@pytest.mark.parametrize("mode", [_WATER_OFF, _WATER_ON], ids=["dry", "water"])
@pytest.mark.parametrize(
    ("azimuth", "tilt"),
    [pytest.param(_AXIS_RADIANS, _TILT_RADIANS, id="cell-border"),
     pytest.param(_DIAGONAL_RADIANS, _TILT_RADIANS, id="corner"),
     pytest.param(-_DIAGONAL_RADIANS, -_TILT_RADIANS, id="below-horizon"),
     pytest.param(_AXIS_RADIANS, 0.0, id="horizontal"),
     pytest.param(_DIAGONAL_RADIANS, math.pi / 2, id="overhead")],
)
def test_native_synthetic_planes(
    side: int, mode: int, azimuth: float, tilt: float, bake_native: NativeBake,
) -> None:
    count: int = side * side
    spike: list[int] = [0] * count
    spike[count // 2] = _SPIKE_HEIGHT_SHORTS
    rng: random.Random = random.Random(_ROUGH_SEED)
    planes: dict[str, list[int]] = {
        "flat": [0] * count,
        "spike": spike,
        "ramp": [row * _SPIKE_HEIGHT_SHORTS // side for row in range(side) for _ in range(side)],
        "rough": [rng.randint(-_SPIKE_HEIGHT_SHORTS, _SPIKE_HEIGHT_SHORTS) for _ in range(count)],
    }
    for name, heights in planes.items():
        payload: bytes | None = find_square_payload(tf.parse(map_bytes(side, heights)))
        assert payload is not None
        try:
            assert_plane_matches(payload, (mode, _WATER_HEIGHT_WORLD, azimuth, tilt), bake_native)
        except AssertionError as error:
            error.add_note(name)
            raise


def test_native_shared_fixture_planes(bake_native: NativeBake) -> None:
    # Shared format fixtures omit the bake's lighting minis. Supply one sun
    # direction while comparing their original height payloads.
    sources: dict[str, bytes] = {
        **_MAP_FIXTURES,
        "square-canvas": fixtures.canvas_land_template(63, 63),
        "square-movement": fixtures.movement_map(80, 80),
    }
    compared = 0
    for name, data in sources.items():
        payload: bytes | None = find_square_payload(tf.parse(data))
        if payload is None:
            continue
        try:
            assert_plane_matches(payload, _DEFAULT_LIGHTING, bake_native)
        except AssertionError as error:
            error.add_note(name)
            raise
        compared += 1
    assert compared, "no shared fixtures have square terrain grids"


@pytest.mark.parametrize("build_evidence", [
    fixtures.paint_evidence_docs, fixtures.passability_evidence_docs,
])
def test_native_evidence_fixture_planes(
    build_evidence: Callable[[Path], tuple[Path, Path, Path, object]],
    tmp_path: Path,
    bake_native: NativeBake,
) -> None:
    _, _, square_map, _ = build_evidence(tmp_path)
    payload: bytes | None = find_square_payload(tf.parse(square_map.read_bytes()))
    assert payload is not None
    assert_plane_matches(payload, _DEFAULT_LIGHTING, bake_native)


def assert_archive_planes_match(archive_path: Path, bake_native: NativeBake) -> int:
    archive: MegArchive
    entries: list[MegEntry]
    archive, entries = _ted_entries(archive_path)
    compared = 0
    for entry in entries:
        tree: tf.TedFile = tf.parse(archive.read(entry))
        payload: bytes | None = find_square_payload(tree)
        if payload is None:
            continue
        try:
            assert_plane_matches(payload, rotate._lighting_inputs(tree), bake_native)
        except AssertionError as error:
            error.add_note(f"{archive_path.name}: {entry.name}")
            raise
        compared += 1
    return compared


@pytest.mark.parametrize("data_fixture", ["eaw_data", "foc_data"])
def test_native_shipped_planes(
    data_fixture: str, request: pytest.FixtureRequest, bake_native: NativeBake,
) -> None:
    data_dir: Path = request.getfixturevalue(data_fixture)
    compared: int = sum(assert_archive_planes_match(path, bake_native) for path in _archives_in(data_dir))
    assert compared, f"no square terrain grids under {data_dir}"


def test_compute_shadows_uses_native_without_numpy(
    bake_native: NativeBake, monkeypatch: pytest.MonkeyPatch,
) -> None:
    side = 7
    tree: tf.TedFile = tf.parse(map_bytes(side, mode=_WATER_ON, water=_WATER_HEIGHT_WORLD,
                                         tilt=_TILT_RADIANS))
    payload: bytes | None = find_square_payload(tree)
    assert payload is not None
    expected: bytes = bake_numpy_plane(payload, side, rotate._lighting_inputs(tree))
    called = False

    def record_bake(raw: bytes, size: int, mode: int, water: float, sun: SunVector) -> bytes:
        nonlocal called
        called = True
        return bake_native(raw, size, mode, water, sun)

    monkeypatch.setattr(_native.native, "bake_shadow_plane", record_bake)
    monkeypatch.setattr(rotate, "_numpy", lambda: None)
    result: bytes | None = find_square_payload(rotate.compute_terrain_shadows(tree))
    assert called and result is not None
    assert result[_LIGHT_BYTE::_VERTEX_BYTES] == expected


@pytest.mark.skipif(os.environ.get("TED_NATIVE") != "0", reason="run with TED_NATIVE=0")
@pytest.mark.parametrize("has_numpy", [True, False], ids=["numpy", "python"])
def test_compute_shadows_without_native(has_numpy: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    side = 7
    tree: tf.TedFile = tf.parse(map_bytes(side, mode=_WATER_ON, water=_WATER_HEIGHT_WORLD,
                                         tilt=_TILT_RADIANS))
    payload: bytes | None = find_square_payload(tree)
    assert payload is not None
    expected: bytes = bake_numpy_plane(payload, side, rotate._lighting_inputs(tree))
    assert _native.native is None
    if not has_numpy:
        monkeypatch.setattr(rotate, "_numpy", lambda: None)
    result: bytes | None = find_square_payload(rotate.compute_terrain_shadows(tree))
    assert result is not None and result[_LIGHT_BYTE::_VERTEX_BYTES] == expected
