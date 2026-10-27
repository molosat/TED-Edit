"""Phase 8 M1 native budget: a masked or
protected brush stamp within the unmasked stamp + 2 ms, on the real map.

Run only native suites, without QT_QPA_PLATFORM, one native file per process
on a quiet machine, with TEDEDIT_REAL_MAP set to the approximately
5 MB land map. Times are GUI-thread CPU (QueryThreadCycleTime). Results
contain numbers only; the lead records them in the milestone's execution record.
"""
import json

import numpy as np

import pytest

from tededit.sidecar import ProtectRegion, Sidecar
from tededit.tools.hotswap_spike import percentile
from test_native_ui_modern import app, game_root, make_window  # noqa: F401
from test_native_tools import settled
from test_native_phase7 import cpu_ms, raise_window, series, settle_ui

pytestmark = pytest.mark.native_windows
RESULTS = {}
RADIUS = 100.0
MOVES = 20
SLACK_MS = 2.0


@pytest.fixture(scope="module", autouse=True)
def report_phase8():
    yield
    print("\nPHASE8_NATIVE_RESULTS " + json.dumps(RESULTS, indent=2))


@pytest.mark.native_timing
@pytest.mark.parametrize("case", ["mask", "mask_wide", "protect"])
def test_masked_and_protected_stamp_budget(make_window, game_root, tmp_path, case):
    """A Raise stroke of 20 moves at the quarter point, timed plain and then
    with the height mask (a height floor, slope at most 30 degrees, Clear
    only), with a wide height mask that admits about 90% of the stroke's
    vertices (a masked stamp that really writes), or with a protect region
    over the stroke's second half; each move
    timed as the routed stamp plus the layouts and the window's repaint,
    the 3D frames timed apart and reported. The masked median within the
    plain median + 2 ms."""
    window, view, hub = raise_window(make_window, game_root, tmp_path)
    doc = window.document
    rows, cols = doc.heights.shape
    gx, gy = (cols - 1) / 4.0, (rows - 1) / 4.0
    step = RADIUS / 4.0 / 20.0       # the stamp spacing, in vertices
    clock = cpu_ms()

    def timed_stroke():
        stamps, frames = [], []
        before = doc.heights.copy()
        hub.strokes.begin(gx, gy)
        settle_ui(window, view)
        for n in range(1, MOVES + 1):
            started = clock()
            hub.strokes.move(gx + n * step, gy)
            settle_ui(window, view, frame=False)
            done = clock()
            view.render()
            stamps.append(done - started)
            frames.append(clock() - done)
        hub.end_stroke()
        settled(window)
        written = int((doc.heights != before).sum())
        while doc.can_undo:
            window.undo()
        settled(window)
        return stamps, frames, written

    plain, plain_frames, plain_written = timed_stroke()
    if case == "mask":
        world = doc.heights * doc.height_scale
        assert hub.height.set("mask_height_min", float(world.min()) + 1.0)
        assert hub.height.set("mask_slope_max", 30.0)
        assert hub.height.set("mask_codes", frozenset({1}))
    elif case == "mask_wide":
        # The stroke's footprint, padded by the radius; a floor at its 10th
        # height percentile admits about 90% of the vertices it writes.
        pad = RADIUS / 20.0
        r0, r1 = int(gy - pad), int(gy + pad) + 1
        c0, c1 = int(gx - pad), int(gx + MOVES * step + pad) + 1
        area = doc.heights[max(r0, 0):r1, max(c0, 0):c1] * doc.height_scale
        assert hub.height.set("mask_height_min", float(np.percentile(area, 10)))
    else:
        x0 = (gx + MOVES * step / 2) * 20.0
        x1 = (gx + MOVES * step) * 20.0 + RADIUS
        y0, y1 = gy * 20.0 - 2 * RADIUS, gy * 20.0 + 2 * RADIUS
        assert doc.set_sidecar(Sidecar((ProtectRegion("bench", ((x0, y0), (x1, y0), (x1, y1), (x0, y1))),)),
                               label="Protect region")
    settled(window)
    masked, masked_frames, masked_written = timed_stroke()
    budget = percentile(plain, .5) + SLACK_MS
    result = dict(case=case, masked=series(masked), plain=series(plain), budget_ms=round(budget, 2),
                  masked_frame=series(masked_frames), plain_frame=series(plain_frames), moves=MOVES,
                  written=masked_written, plain_written=plain_written,
                  written_share=round(masked_written / max(plain_written, 1), 3))
    RESULTS[f"masked_stamp_ms[{case}]"] = result
    print(f"PHASE8 masked_stamp {result}", flush=True)
    if case == "mask_wide":
        assert result["written_share"] >= 0.8, result   # the masked stamp really writes
    assert percentile(masked, .5) <= budget, result
