"""The vectorised shadow bake is byte-identical to the reference (2026-10-23).

compute_terrain_shadows (Tools > Compute Terrain Shadows, and the bake of a
TED-Edit save with lighting) marched one segment per vertex in pure Python:
1.7 s on a 5 MB land map. ted_rotate._light_numpy runs the same segments
for every vertex at once when numpy imports. The reference stays in the
module as ``_light_python``: it is the fallback without numpy, and these
tests pin the two against each other byte for byte, on seeded rough maps,
on terrain built to put rays exactly on cell borders and corners, at the
edge sun angles, with and without the water plane, and on retail maps.

``in_place=False`` bakes a copy-on-write tree and leaves the input alone, so
a save can bake the parse its gates share.
"""
import gc
import itertools
import math
import random
import struct
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_format, ted_rotate as rotate  # noqa: E402
from test_ted_edit_parse_reuse import _real_map, _structure  # noqa: E402
from test_ted_rotate import map_bytes  # noqa: E402

TERRAIN = (("c", 1), ("c", 0x101), ("c", 5))
PROPS = (("c", 1), ("c", 0x101), ("c", 0))


def _payload(heights, n):
    return b"".join(struct.pack("<hBB", h, (i * 7) % 256, 73)
                    for i, h in enumerate(heights[:n * n]))


def _bake_both(payload, n, lighting):
    ref, fast = bytearray(payload), bytearray(payload)
    rotate._light_python(ref, rotate._height_grid(payload, n), *lighting)
    heights = np.frombuffer(bytes(payload), dtype="<i2")[0::2].reshape(n, n)
    rotate._light_numpy(np, fast, heights.astype(np.int64), *lighting)
    return bytes(ref), bytes(fast)


def _patterns(n, rng):
    """Height planes (row-major, n*n) that exercise the traversal."""
    yield "rough", [rng.randint(-3000, 5000) for _ in range(n * n)]
    yield "flat", [0] * (n * n)
    # Plateaus whose world heights are exact multiples of the cell size, so
    # segments graze edges and corners exactly.
    yield "terraces", [((x // 2) * 1600 - (y % 3) * 800) for y in range(n) for x in range(n)]
    yield "spikes", [6000 if (x + 2 * y) % 5 == 0 else -200 for y in range(n) for x in range(n)]


SUN_Z = [0.0, math.pi / 4, math.pi / 2, math.pi, -math.pi / 2, -3 * math.pi / 4, 0.7, 2.8]
TILT = [0.0, 0.25, -0.2, math.pi / 2, -math.pi / 2, 1e-7]
WATER = [(0, 0.0), (1, 0.0), (1, 450.0), (1, -120.0)]


@pytest.mark.parametrize("sun_z,tilt", list(itertools.product(SUN_Z, TILT)))
def test_numpy_bake_equals_reference_on_synthetic_planes(sun_z, tilt):
    rng = random.Random(f"{sun_z}:{tilt}")
    checked = 0
    for n in (1, 2, 3, 6, 13):
        for k, (name, heights) in enumerate(_patterns(n, rng)):
            mode, water = WATER[(k + n) % len(WATER)]
            ref, fast = _bake_both(_payload(heights, n), n, (mode, water, sun_z, tilt))
            assert fast == ref, (n, name, mode, water)
            checked += 1
    assert checked == 20


class _Recorder:
    """A tracer that logs every candidate cell group and never stops a ray."""

    def __init__(self, n, p0, e):
        self.n, self.p0, self.e = n, p0, e
        self.cells = {}

    def group(self, rays, xs, ys, entry, end, shadowed):
        n = self.n
        for i, ray in enumerate(rays.tolist()):
            for cy in ys:
                for cx in xs:
                    x, y = int(cx[i]), int(cy[i])
                    if 0 <= x < n - 1 and 0 <= y < n - 1:
                        self.cells.setdefault(ray, []).append(
                            (x, y, float(entry[i]), float(end[i])))
        return np.zeros(len(rays), dtype=bool)


def _traversals(n, starts, directions):
    p0 = tuple(np.array(v, dtype=np.float64) for v in zip(*starts))
    e = tuple(np.array(v, dtype=np.float64) for v in zip(*directions))
    recorder = _Recorder(n, p0, e)
    rotate._march(np, recorder, np.arange(len(starts)), np.zeros(len(starts), dtype=bool))
    return [recorder.cells.get(i, []) for i in range(len(starts))]


@pytest.mark.parametrize("sun_z,tilt", [(0.0, 0.3), (math.pi / 4, 0.1), (math.pi / 2, -0.2),
                                        (2.8, 0.6), (-1.9, 0.0), (1e-13, 0.4)])
def test_traversal_visits_the_reference_cells_in_order(sun_z, tilt):
    # Every vertex's segment, as _light_python builds it: the same cells,
    # entry and exit parameters, in the same order, as _ray_cells, including
    # the start-only cells of border starts and both sides of border rays.
    n = 9
    d = (math.cos(tilt) * math.sin(sun_z), -math.cos(tilt) * math.cos(sun_z), math.sin(tilt))
    limit = (n - 1) * rotate.S
    starts, directions = [], []
    for y in range(n):
        for x in range(n):
            v = (x * rotate.S, y * rotate.S, 0.0)
            p0 = tuple(a + b for a, b in zip(v, d))
            if 0 <= p0[0] <= limit and 0 <= p0[1] <= limit:
                starts.append(p0)
                directions.append(tuple((a + 10000.0 * b) - c for a, b, c in zip(v, d, p0)))
    assert len(starts) > n
    got = _traversals(n, starts, directions)
    for start, direction, cells in zip(starts, directions, got):
        expected = list(rotate._ray_cells(start[0], start[1], direction[0], direction[1], n))
        assert cells == expected, (start, direction)


def test_traversal_of_border_corner_and_still_rays():
    # test_ted_rotate's DDA cases, plus starts on the map edge heading out.
    rays = [((1, 1), (100, 100)), ((40, 99), (0, -100)), ((40, 40), (0, 0)),
            ((99, 99), (-100, -100)), ((1, 1), (100, 100 + 1e-11)), ((100, 40), (30, 7)),
            ((100, 40), (0, 30)), ((0, 0), (-5, -5)), ((60, 20), (-60, 0)),
            ((20, 60), (40, -40))]
    starts = [(x, y, 0.0) for (x, y), _ in rays]
    directions = [(ex, ey, 0.0) for _, (ex, ey) in rays]
    for cells, ((x, y), (ex, ey)) in zip(_traversals(6, starts, directions), rays):
        assert cells == list(rotate._ray_cells(x, y, ex, ey, 6)), (x, y, ex, ey)


@pytest.mark.parametrize("sun_z,tilt", [(0, 0.15), (0, 0), (0, -0.3), (0.7, 0.45),
                                        (math.pi / 2, 0.1), (-1.9, 0.25), (2.8, -0.2),
                                        (0.4, math.pi / 2)])
def test_numpy_bake_equals_reference_on_seeded_rough_maps(sun_z, tilt):
    # The seeds and angles of test_ted_rotate's brute-force test, larger maps.
    rng = random.Random(241010)
    for n in (6, 9, 12, 31):
        heights = [rng.randint(-3000, 5000) for _ in range(n * n)]
        for mode, water in ((0, 0.0), (1, 900.0)):
            ref, fast = _bake_both(_payload(heights, n), n, (mode, water, sun_z, tilt))
            assert fast == ref, (n, mode)


@pytest.mark.parametrize("sun_z,tilt", [(0.0, 0.3), (math.pi / 4, 0.2), (1.1, 0.05)])
def test_fallback_without_numpy_gives_the_same_tree(monkeypatch, sun_z, tilt):
    rng = random.Random(7)
    raw = map_bytes(14, [rng.randrange(-500, 4000) for _ in range(196)], mode=1,
                    water=300, sun_z=sun_z, tilt=tilt, shadow_flag=0)
    fast = rotate.compute_terrain_shadows(ted_format.parse(raw)).to_bytes(use_cache=False)
    rotated_fast = ted_format.parse(raw)
    rotate.rotate_map(rotated_fast, 30)
    monkeypatch.setattr(rotate, "_numpy", lambda: None)
    slow = rotate.compute_terrain_shadows(ted_format.parse(raw)).to_bytes(use_cache=False)
    rotated_slow = ted_format.parse(raw)
    rotate.rotate_map(rotated_slow, 30)
    assert fast == slow
    assert rotated_fast.to_bytes(use_cache=False) == rotated_slow.to_bytes(use_cache=False)


@pytest.mark.parametrize("name", ["corellia", "muunilinst"])
def test_numpy_bake_equals_reference_on_retail_maps(name):
    tree = ted_format.parse(_real_map(name))
    payload = tree.find_all(TERRAIN)[0].body.payload
    n = math.isqrt(len(payload) // 4)
    lighting = rotate._lighting_inputs(tree)
    ref, fast = _bake_both(payload, n, lighting)
    assert fast == ref
    assert ref != payload  # the bake did something to compare


def _rough_map():
    rng = random.Random(23)
    return map_bytes(12, [rng.randrange(-500, 3500) for _ in range(144)], mode=1,
                     water=200, tilt=0.3, shadow_flag=0)


@pytest.mark.parametrize("name", ["fixture", "corellia"])
def test_copy_bake_leaves_the_input_untouched(name):
    raw = _rough_map() if name == "fixture" else _real_map(name)
    tree = ted_format.parse(raw)
    snapshot = _structure(tree)
    baked = rotate.compute_terrain_shadows(tree, in_place=False)
    assert baked is not tree
    assert _structure(tree) == snapshot
    assert tree == ted_format.parse(raw)
    assert tree.to_bytes(use_cache=True) == raw
    assert tree.to_bytes(use_cache=False) == raw
    expected = ted_format.parse(raw)
    assert rotate.compute_terrain_shadows(expected) is expected
    assert baked.to_bytes(use_cache=False) == expected.to_bytes(use_cache=False)
    assert baked._source is None


def test_copy_bake_owns_only_the_terrain_and_props_paths():
    tree = ted_format.parse(_rough_map())
    baked = rotate.compute_terrain_shadows(tree, in_place=False)
    flag = [m for m in baked.find_all(PROPS)[0].body.minis if m.mini_id == 0x11]
    source_flag = [m for m in tree.find_all(PROPS)[0].body.minis if m.mini_id == 0x11]
    assert flag[0].payload == b"\x01" and source_flag[0].payload == b"\x00"
    owned = {id(tree.find_all(TERRAIN)[0]), id(tree.find_all(PROPS)[0])}
    root, = tree.find_all((("c", 1),))
    terrain_parent, = tree.find_all((("c", 1), ("c", 0x101)))
    owned |= {id(root), id(terrain_parent)}
    shared = {id(node) for node in _walk(baked)} & {id(node) for node in _walk(tree)}
    original = {id(node) for node in _walk(tree)}
    assert shared == original - owned
    assert len(shared) > 5


def _walk(tree):
    stack = list(tree.roots)
    while stack:
        node = stack.pop()
        yield node
        children = getattr(node.body, "children", None)
        if children:
            stack.extend(children)


@pytest.mark.parametrize("in_place", [True, False])
def test_refusal_leaves_the_tree_and_cache(in_place):
    tree = ted_format.parse(map_bytes(9, shadow_flag=0))
    minis = tree.find_all(PROPS)[0].body.minis
    next(m for m in minis if m.mini_id == 0x11).payload = b"\x01\x00"
    before, cached = tree.to_bytes(), tree._source
    snapshot = _structure(tree)
    with pytest.raises(ValueError, match="shadow-valid flag"):
        rotate.compute_terrain_shadows(tree, in_place=in_place)
    assert tree.to_bytes() == before and tree._source is cached
    assert _structure(tree) == snapshot


def test_copy_bake_leaves_no_garbage():
    raw = _rough_map()
    rotate.compute_terrain_shadows(ted_format.parse(raw), in_place=False)  # warm up
    tree = ted_format.parse(raw)
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        baked = rotate.compute_terrain_shadows(tree, in_place=False)
        unreachable = gc.collect()
    finally:
        if enabled:
            gc.enable()
    assert baked is not tree
    assert unreachable == 0
