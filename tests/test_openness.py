"""The Openness layer's compute (Phase 8 X6, Decision 1), Qt-free."""

import inspect
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from tededit import balance, footprints, locomotion, openness
from editing_helpers import seated_map  # noqa: F401
from test_passreset import passreset_map  # noqa: F401
from test_map_transform import transform_map  # noqa: F401
from test_document_save import make_map  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
DIMS = (40.0, 40.0, -20.0, -20.0)


def sequential_chamfer(blocked):
    """A plainly sequential 3-4 chamfer, nested loops."""
    h, w = blocked.shape
    big = 10 ** 9
    d = [[0 if blocked[y, x] else big for x in range(w)] for y in range(h)]
    for y in range(h):
        for x in range(w):
            best = d[y][x]
            if y > 0:
                best = min(best, d[y - 1][x] + 3)
                if x > 0:
                    best = min(best, d[y - 1][x - 1] + 4)
                if x < w - 1:
                    best = min(best, d[y - 1][x + 1] + 4)
            if x > 0:
                best = min(best, d[y][x - 1] + 3)
            d[y][x] = best
    for y in range(h - 1, -1, -1):
        for x in range(w - 1, -1, -1):
            best = d[y][x]
            if y < h - 1:
                best = min(best, d[y + 1][x] + 3)
                if x > 0:
                    best = min(best, d[y + 1][x - 1] + 4)
                if x < w - 1:
                    best = min(best, d[y + 1][x + 1] + 4)
            if x < w - 1:
                best = min(best, d[y][x + 1] + 3)
            d[y][x] = best
    steps = np.array(d, dtype=np.float32)
    return np.minimum(steps / np.float32(3) * np.float32(20), np.float32(openness.MAX_DISTANCE))


def rows_of(doc):
    return [(o.objectid, o.type_crc, o.position[0], o.position[1], o.rotation[2], o.owner) for o in doc.objects]


@pytest.mark.parametrize("seed", range(5))
def test_chamfer_equals_the_sequential_reference(seed):
    mask = np.random.default_rng(seed).random((40, 40)) < 0.1
    got = openness.chamfer(mask)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, sequential_chamfer(mask))


def test_chamfer_distances():
    mask = np.zeros((41, 41), bool)
    mask[20, 20] = True
    d = openness.chamfer(mask)
    assert d[20, 20] == 0
    for y, x in ((19, 20), (21, 20), (20, 19), (20, 21)):
        assert d[y, x] == pytest.approx(20.0)
    assert d[21, 21] == pytest.approx(20 * 4 / 3, rel=1e-6)
    assert d[20, 30] == pytest.approx(200.0)
    assert (openness.chamfer(np.zeros((9, 9), bool)) == openness.MAX_DISTANCE).all()


def test_blocked_plane_class_footprint_and_bounds(passreset_map):
    doc, _ = passreset_map
    code = 0x80
    assert "ground-vehicle" in locomotion.blocked_classes(code)
    assert "ground-infantry" not in locomotion.blocked_classes(code)
    clear = next(c for c in locomotion.PASSABILITY_NAMES if not locomotion.blocked_classes(c))
    passability = np.full(doc.passability.shape, clear, doc.passability.dtype)
    passability[2:4, 2:4] = code
    shape = passability.shape
    none = np.zeros(shape, bool)
    infantry = openness.blocked_plane(passability, "ground-infantry", none, None)
    vehicle = openness.blocked_plane(passability, "ground-vehicle", none, None)
    assert not infantry[2:4, 2:4].any()
    assert vehicle[2:4, 2:4].all()
    assert not vehicle[5, 5]
    foot = none.copy()
    foot[8, 9] = True
    assert openness.blocked_plane(passability, "ground-vehicle", foot, None)[8, 9]
    bounded = openness.blocked_plane(passability, "ground-vehicle", none, ((100, 100), (500, 500)))
    assert bounded[0, 0]
    assert bounded[4, 4]                                      # (80, 80) is outside
    assert bounded[5, 5] == vehicle[5, 5]                     # (100, 100) is on the edge: inside
    assert bounded[12, 12] == vehicle[12, 12]                 # (240, 240) inside
    far = openness.blocked_plane(passability, "ground-vehicle", none, ((0, 0), (200, 200)))
    assert far[11, 5] and not far[10, 5]                      # y 220 outside, 200 on the edge
    assert (openness.blocked_plane(passability, "ground-vehicle", none, None) == vehicle).all()


def test_footprint_mask_matches_obstacle_cells(seated_map):
    doc = seated_map
    doc.obstacle_footprint = lambda crc: DIMS
    dims = {o.type_crc: DIMS for o in doc.objects}
    mask, unresolved = footprints.footprint_mask(rows_of(doc), dims, doc.heights.shape)
    assert mask.shape == doc.heights.shape and mask.dtype == bool
    ys, xs = np.nonzero(mask)
    assert {(int(x), int(y)) for x, y in zip(xs, ys)} == doc.obstacle_cells()
    assert unresolved == 0
    _, unresolved = footprints.footprint_mask(rows_of(doc) + [(99, 4242, 10.0, 10.0, 0.0, None)], dims,
                                              doc.heights.shape)
    assert unresolved == 1


def test_rgba_ramp_and_blocked_alpha():
    rgba = openness.ramp_rgba(np.array([[0.0, 400.0, 900.0, 60.0]], np.float32),
                              np.array([[False, False, False, True]]))
    assert tuple(rgba[0, 0]) == (200, 40, 30, 255)
    assert tuple(rgba[0, 1]) == (40, 160, 60, 255)
    assert tuple(rgba[0, 2]) == (40, 160, 60, 255)
    assert rgba[0, 3, 3] == 0
    passability = np.zeros((9, 9), np.uint16)
    result = openness.compute(passability, "hover", [], {}, ((0, 0), (80, 80)), None)
    blocked = result.blocked
    assert (result.rgba[blocked, 3] == 0).all()
    assert (result.rgba[~blocked, 3] == 255).all()


def test_mesh_skips_closed_blocks_and_caps_quads():
    distance = np.full((33, 33), 100.0, np.float32)
    blocked = np.zeros((33, 33), bool)
    blocked[:, :16] = True
    world = np.arange(33 * 33, dtype=np.float32).reshape(33, 33)
    vertices, indices = openness.openness_mesh(world, distance, blocked)
    assert len(vertices) and len(indices) == len(vertices) // 4 * 6
    xs = vertices[:, 0] / 20
    ys = vertices[:, 1] / 20
    # Every quad touches a crossable vertex: its right column is at least 16.
    quads = vertices.reshape(-1, 4, 6)
    assert (quads[:, :, 0].max(axis=1) / 20 >= 16).all()
    np.testing.assert_allclose(vertices[:, 2], world[ys.astype(int), xs.astype(int)] + openness.MESH_LIFT)
    full = openness.openness_mesh(np.zeros((513, 513), np.float32), np.full((513, 513), 50.0, np.float32),
                                  np.zeros((513, 513), bool))
    assert 0 < len(full[0]) // 4 <= openness.MESH_QUADS


def test_summary_names_the_class_and_matrix():
    passability = np.zeros((9, 9), np.uint16)
    result = openness.compute(passability, "ground-vehicle", [(1, 5, 80.0, 80.0, 0.0, 0)], {}, None, None)
    assert "Ground vehicle" in result.summary
    assert "by the measured passability matrix" in result.summary
    assert "within 60 units" in result.summary
    assert result.unresolved == 1 and "1 types still resolving" in result.summary
    assert result.cls == "ground-vehicle"


def test_compute_cost_offscreen():
    rng = np.random.default_rng(3)
    codes = sorted(balance.passable_codes("ground-vehicle"))
    passability = np.full((513, 513), codes[0], np.uint16)
    passability[rng.random((513, 513)) < 0.05] = 0xFFFF
    rows = [(i, 7, float(x), float(y), float(h), 0)
            for i, (x, y, h) in enumerate(zip(rng.uniform(0, 10240, 2000), rng.uniform(0, 10240, 2000),
                                              rng.uniform(0, 360, 2000)))]
    world = rng.random((513, 513)).astype(np.float32)
    times = []
    for _ in range(3):
        start = time.perf_counter()
        openness.compute(passability, "ground-vehicle", rows, {7: DIMS}, ((0, 0), (10240, 10240)), world)
        times.append(time.perf_counter() - start)
    assert statistics.median(times) <= 1.0


def test_no_unique_and_no_qt():
    assert "np.unique" not in inspect.getsource(openness)
    out = subprocess.run([sys.executable, "-c", "import sys; import tededit.openness; print('PySide6' in sys.modules)"],
                         capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert out.stdout.strip() == "False", out.stderr
