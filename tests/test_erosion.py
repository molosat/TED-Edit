"""Erosion's thermal and hydraulic passes and the shared Progress (Phase 8 X10), Qt-free."""

import dataclasses
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from generator_helpers import PIT, RIDGE_ROW, SCALE, SPIKE, ridge_heights
from tededit import erosion
from tededit.erosion import DEFAULTS, HYDRAULIC, THERMAL, ErosionParams
from tededit.progress import Cancelled, Progress

ROOT = Path(__file__).resolve().parents[1]
QT_FREE = ["tededit.progress", "tededit.erosion"]
L = 20.0                                    # the vertex spacing, world units


def ridge_world():
    return ridge_heights().astype(np.float64) * SCALE


def everywhere(world):
    return np.ones(world.shape, bool)


def run_thermal(world, editable, talus=30.0, iterations=50):
    return erosion.thermal(world, editable, talus, iterations, Progress(iterations))


def run_hydraulic(world, editable, rain=2.0, solubility=0.2, iterations=50):
    return erosion.hydraulic(world, editable, rain, solubility, iterations, Progress(iterations))


PASSES = {"thermal": run_thermal, "hydraulic": run_hydraulic}


def test_progress_steps_and_cancels():
    progress = Progress(3)
    assert (progress.done, progress.total) == (0, 3)
    for _ in range(3):
        progress.step()
    assert progress.done == 3
    assert not progress.cancelled()
    progress.cancel()
    assert progress.cancelled()
    with pytest.raises(Cancelled):
        progress.step()
    assert progress.done == 3


def test_thermal_conserves_and_settles():
    world = ridge_world()
    result = run_thermal(world, everywhere(world), talus=30.0, iterations=200)
    assert math.isclose(result.sum(), world.sum(), rel_tol=1e-9)
    assert np.isfinite(result).all()
    t = math.tan(math.radians(30.0))
    n, m = result.shape
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):        # every 8-neighbour pair once
        here = result[0:n - dy, max(0, -dx):m - max(0, dx)]
        there = result[dy:n, max(0, dx):m - max(0, -dx)]
        limit = L * math.hypot(dy, dx) * t + 0.5
        assert np.abs(here - there).max() <= limit, (dy, dx)
    assert result[SPIKE] < world[SPIKE]


def test_hydraulic_conserves_with_sediment():
    world = ridge_world()
    result = run_hydraulic(world, everywhere(world), rain=2.0, solubility=0.2, iterations=50)
    assert math.isclose(result.sum(), world.sum(), rel_tol=1e-9)
    assert np.isfinite(result).all()
    assert result[RIDGE_ROW].max() < world[RIDGE_ROW].max()
    assert result[PIT] > world[PIT]


GENTLE = np.random.default_rng(3).normal(0.0, 2.0, (17, 17))
FLAT = np.full((17, 17), 12.5)
TINY = np.full((3, 3), -4.0)
DEGENERATE = [
    ("flat thermal", run_thermal, FLAT, {}),
    ("flat hydraulic", run_hydraulic, FLAT, {}),
    ("rain 0", run_hydraulic, None, {"rain": 0.0}),
    ("solubility 0", run_hydraulic, None, {"solubility": 0.0}),
    ("talus 89 on gentle terrain", run_thermal, GENTLE, {"talus": 89.0}),
    ("3 x 3 thermal", run_thermal, TINY, {}),
    ("3 x 3 hydraulic", run_hydraulic, TINY, {}),
    ("nothing editable, thermal", run_thermal, None, {"editable": False}),
    ("nothing editable, hydraulic", run_hydraulic, None, {"editable": False}),
]


@pytest.mark.parametrize("name, run, world, kwargs", DEGENERATE, ids=[case[0] for case in DEGENERATE])
def test_degenerate_inputs_change_nothing(name, run, world, kwargs):
    world = ridge_world() if world is None else world.copy()
    kwargs = dict(kwargs)
    editable = np.full(world.shape, kwargs.pop("editable", True))
    before = world.copy()
    result = run(world, editable, **kwargs)
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result, before)
    np.testing.assert_array_equal(world, before)            # the input is not modified


@pytest.mark.parametrize("name", sorted(PASSES))
def test_frozen_vertices_keep_their_height(name):
    world = ridge_world()
    rows, cols = np.indices(world.shape)
    editable = (rows + cols) % 2 == 0
    result = PASSES[name](world, editable)
    np.testing.assert_array_equal(result[~editable], world[~editable])
    assert not np.array_equal(result[editable], world[editable])     # the pass did run


FLIPS = {
    "x": lambda a: a[:, ::-1],
    "y": lambda a: a[::-1, :],
    "both": lambda a: a[::-1, ::-1],
    "transpose": lambda a: a.T,
}


@pytest.mark.parametrize("flip", sorted(FLIPS))
@pytest.mark.parametrize("name", sorted(PASSES))
def test_passes_commute_with_mirrors(name, flip):
    world = ridge_world()
    run, mirror = PASSES[name], FLIPS[flip]
    direct = mirror(run(world, everywhere(world)))
    flipped_world = np.ascontiguousarray(mirror(world))
    mirrored = run(flipped_world, everywhere(flipped_world))
    np.testing.assert_allclose(mirrored, direct, rtol=0, atol=1e-9)


def small(n=9, seed=11):
    return np.random.default_rng(seed).normal(0.0, 30.0, (n, n))


def limits(n=9):
    """Heights at the int16 limits: a checkerboard of 32767 and -32768."""
    rows, cols = np.indices((n, n))
    return np.where((rows + cols) % 2 == 0, 32767.0, -32768.0)


def symmetric(n=17):
    """Terrain symmetric under the x flip, the y flip and the transpose."""
    w = np.random.default_rng(5).normal(0.0, 30.0, (n, n))
    w = w + w[:, ::-1]
    w = w + w[::-1, :]
    return w + w.T


EDGES = [
    ("talus 0", run_thermal, ridge_world, {"talus": 0.0}),
    ("thermal 1 iteration", run_thermal, ridge_world, {"iterations": 1}),
    ("hydraulic 1 iteration", run_hydraulic, ridge_world, {"iterations": 1}),
    ("thermal 1000 iterations", run_thermal, small, {"iterations": 1000}),
    ("hydraulic 2000 iterations", run_hydraulic, small, {"iterations": 2000}),
    ("solubility 1", run_hydraulic, ridge_world, {"solubility": 1.0}),
    ("thermal at the int16 limits, scale 1", run_thermal, limits, {}),
    ("hydraulic at the int16 limits, scale 1", run_hydraulic, limits, {}),
    ("thermal at the int16 limits, real scale", run_thermal, lambda: limits() * SCALE, {}),
    ("hydraulic at the int16 limits, real scale", run_hydraulic, lambda: limits() * SCALE, {}),
    ("thermal on symmetric terrain", run_thermal, symmetric, {}),
    ("hydraulic on symmetric terrain", run_hydraulic, symmetric, {}),
]


@pytest.mark.parametrize("name, run, make, kwargs", EDGES, ids=[case[0] for case in EDGES])
def test_edge_parameters_stay_finite_and_conserve(name, run, make, kwargs):
    world = make()
    result = run(world, everywhere(world), **kwargs)
    assert np.isfinite(result).all()
    assert not np.array_equal(result, world)                 # the pass did run
    # Relative to the total height magnitude: the int16-limit planes sum to near 0.
    assert abs(result.sum() - world.sum()) <= 1e-9 * np.abs(world).sum()
    if name.endswith("symmetric terrain"):
        for flip in FLIPS.values():
            np.testing.assert_allclose(flip(result), result, rtol=0, atol=1e-9)


class CancelAtLast(Progress):
    """Cancels from inside the last iteration's step."""

    def step(self):
        super().step()
        if self.done == self.total:
            self.cancel()


def call(name, world, progress, iterations):
    editable = everywhere(world)
    if name == "thermal":
        return erosion.thermal(world, editable, 30.0, iterations, progress)
    return erosion.hydraulic(world, editable, 2.0, 0.2, iterations, progress)


@pytest.mark.parametrize("name", sorted(PASSES))
def test_cancel_before_any_iteration(name):
    world = ridge_world()
    progress = Progress(5)
    progress.cancel()
    with pytest.raises(Cancelled):
        call(name, world, progress, 5)
    assert progress.done == 0
    late = CancelAtLast(5)
    with pytest.raises(Cancelled):
        call(name, world, late, 5)
    assert late.done == 5


def params(**changes):
    return dataclasses.replace(DEFAULTS, **changes)


REFUSALS = [
    (params(talus=89.5), "Talus angle must be between 0 and 89 degrees"),
    (params(talus=-0.5), "Talus angle must be between 0 and 89 degrees"),
    (params(talus=math.nan), "Talus angle must be between 0 and 89 degrees"),
    (params(iterations=0), "Iterations must be between 1 and 1000"),
    (params(iterations=1001), "Iterations must be between 1 and 1000"),
    (params(kind=HYDRAULIC, iterations=0), "Iterations must be between 1 and 2000"),
    (params(kind=HYDRAULIC, iterations=2001), "Iterations must be between 1 and 2000"),
    (params(iterations=2.5), "Iterations must be between 1 and 1000"),
    (params(iterations=True), "Iterations must be between 1 and 1000"),
    (params(rain=-1.0), "Rain must be between 0 and 100 world units per iteration"),
    (params(rain=100.5), "Rain must be between 0 and 100 world units per iteration"),
    (params(rain=math.inf), "Rain must be between 0 and 100 world units per iteration"),
    (params(solubility=1.5), "Solubility must be between 0 and 1"),
    (params(solubility=-0.1), "Solubility must be between 0 and 1"),
    (params(solubility=math.nan), "Solubility must be between 0 and 1"),
    (params(kind="Wind"), "Kind must be Thermal or Hydraulic"),
    (params(update_passability=1), "Update passability must be on or off"),
]
VALID = [
    params(iterations=1), params(iterations=1000), params(kind=HYDRAULIC, iterations=2000),
    params(talus=0.0), params(talus=89.0), params(rain=0.0), params(rain=100.0),
    params(solubility=0.0), params(solubility=1.0), params(update_passability=True),
    params(iterations=np.int64(5)), params(kind=HYDRAULIC, iterations=np.int32(2000)),
]


@pytest.mark.parametrize("value, message", REFUSALS, ids=[m + " " + repr(p) for p, m in REFUSALS])
def test_refusal_ranges(value, message):
    assert erosion.refusal(value) == message


@pytest.mark.parametrize("value", VALID + [DEFAULTS, erosion.default_for(THERMAL), erosion.default_for(HYDRAULIC)])
def test_valid_params_are_accepted(value):
    assert erosion.refusal(value) == ""


def test_defaults():
    assert DEFAULTS == ErosionParams(THERMAL, 50, 35.0, 1.0, 0.1, False)
    assert erosion.default_for(THERMAL) == DEFAULTS
    assert erosion.default_for(HYDRAULIC) == ErosionParams(HYDRAULIC, 100, 35.0, 1.0, 0.1, False)
    assert erosion.EVAPORATION == 0.5


def test_to_heights_clamps_and_counts():
    world = np.array([[40000.0, -40000.0, 1.0, 2.4], [32767.4, -32768.4, -2.6, 0.0]])
    heights, clamps = erosion.to_heights(world, 1.0)
    assert heights.dtype == np.int16
    np.testing.assert_array_equal(heights, [[32767, -32768, 1, 2], [32767, -32768, -3, 0]])
    assert clamps == 2
    old = np.random.default_rng(4).integers(-32768, 32768, (40, 40)).astype(np.int16)
    old[0, :2] = (-32768, 32767)
    back, clamps = erosion.to_heights(old.astype(np.float64) * SCALE, SCALE)
    np.testing.assert_array_equal(back, old)
    assert clamps == 0


class Timed(Progress):
    """Records the longest gap between two steps (one iteration's CPU time)."""

    def __init__(self, total):
        super().__init__(total)
        self.last = None
        self.longest = 0.0

    def step(self):
        now = time.thread_time()
        if self.last is not None:
            self.longest = max(self.longest, now - self.last)
        self.last = now
        super().step()


def test_large_map_guard_offscreen():
    """A CPU-time guard on a 513 x 513 map; the native test is the gate.
    This thread's CPU time, not wall time, so other processes on a loaded
    machine (the gate's parallel workers) cannot push it over the limits."""
    heights = np.random.default_rng(1).normal(0, 300, (513, 513)).astype(np.int16)
    world = heights.astype(np.float64) * SCALE
    editable = everywhere(world)
    runs = {
        "thermal": lambda p: erosion.thermal(world, editable, 30.0, 100, p),
        "hydraulic": lambda p: erosion.hydraulic(world, editable, 1.0, 0.1, 100, p),
    }
    limits = {"thermal": 10.0, "hydraulic": 20.0}
    for name, run in runs.items():
        totals, longest = [], []
        for _ in range(3):
            progress = Timed(100)
            start = time.thread_time()
            run(progress)
            totals.append(time.thread_time() - start)
            longest.append(progress.longest)
        assert statistics.median(totals) <= limits[name], (name, totals)
        assert statistics.median(longest) <= 0.150, (name, longest)


def test_import_loads_no_qt():
    code = f"import sys\nfor name in {QT_FREE!r}: __import__(name)\nprint('PySide6' in sys.modules)"
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"
