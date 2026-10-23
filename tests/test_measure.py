"""The cursor readout and the Measure tool's arithmetic (W2), Qt-free."""

import math
from time import perf_counter

import numpy as np
import pytest

from tededit import measure, slope_rule
from tededit.terrain import sample_height

HS = 25 / 512
NAMES = ("grass", "rock", "")


def readout(heights, x, y, *, layers=None, passability=None, water=None):
    layers = np.zeros(heights.shape, np.uint8) if layers is None else layers
    passability = np.ones(heights.shape, np.uint16) if passability is None else passability
    return measure.readout(heights, HS, layers, NAMES, passability, water, x, y)


def plane(rise_per_vertex, shape=(33, 33), axis=1):
    steps = round(rise_per_vertex / HS)
    ramp = np.arange(shape[axis], dtype=np.int64) * steps
    values = np.tile(ramp, (shape[0], 1)) if axis == 1 else np.tile(ramp[:, None], (1, shape[1]))
    return values.astype(np.int16)


def test_readout_bilinear_height_and_raw():
    heights = plane(4.0)
    heights[10, 10] = 1000
    r = readout(heights, 205.0, 197.0, layers=np.full(heights.shape, 1, np.uint8))
    assert (r.ix, r.iy) == (10, 10) and (r.x, r.y) == (205.0, 197.0)
    assert r.raw == 1000
    assert r.height == pytest.approx(float(sample_height(heights, 205.0, 197.0)) * HS)
    assert r.slot == 1 and r.passability == 1


def test_readout_slope_and_steep_flag():
    flat = readout(np.zeros((33, 33), np.int16), 320.0, 320.0)
    assert flat.slope_deg == pytest.approx(0.0, abs=1e-6) and not flat.steep
    gentle = readout(plane(3.0), 320.0, 320.0)
    assert gentle.slope_deg == pytest.approx(math.degrees(math.atan(3 / 20)), abs=0.5) and not gentle.steep
    steep = plane(20.0)
    r = readout(steep, 320.0, 320.0)
    assert r.slope_deg == pytest.approx(45.0, abs=0.5) and r.steep
    assert r.steep == bool(slope_rule.steep_mask(steep, slice(16, 17), slice(16, 17))[0, 0])
    # The border band is Steep by Reset, not by the slope: the flag follows the slope.
    assert not readout(np.zeros((33, 33), np.int16), 0.0, 0.0).steep


def test_readout_water_depth_only_below_table():
    heights = np.full((33, 33), 82, np.int16)       # 4.0039 world units
    assert readout(heights, 100.0, 100.0, water=10.0).water_depth == pytest.approx(10.0 - 82 * HS)
    assert readout(heights, 100.0, 100.0, water=3.0).water_depth is None
    assert readout(heights, 100.0, 100.0, water=None).water_depth is None


def test_readout_outside_grid_is_none():
    heights = np.zeros((33, 33), np.int16)
    assert readout(heights, -11.0, 100.0) is None
    assert readout(heights, 100.0, 32 * 20 + 11.0) is None
    assert readout(heights, 32 * 20 + 9.0, 0.0) is not None


def test_format_readout_appends_new_fields_in_order():
    r = measure.Readout(3, 4, 60.0, 80.0, 31.2749, 640, 12.44, True, 0, 2, 3.2)
    assert measure.format_readout(r) == " | surface 31.27 | slope 12.4° | Steep by rule | water 3.20"
    r = measure.Readout(3, 4, 60.0, 80.0, 1.0, 20, 2.0, False, 0, 1, None)
    assert measure.format_readout(r) == " | surface 1.00 | slope 2.0°"


def test_readout_median_under_1ms_on_257():
    rng = np.random.default_rng(5)
    heights = rng.integers(-2000, 2000, size=(257, 257)).astype(np.int16)
    layers = rng.integers(0, 2, size=heights.shape).astype(np.uint8)
    passability = np.ones(heights.shape, np.uint16)
    points = rng.uniform(0, 256 * 20, size=(200, 2))
    readout(heights, 100.0, 100.0)    # first-use costs (the kernel table)
    times = []
    for x, y in points:
        start = perf_counter()
        measure.readout(heights, HS, layers, NAMES, passability, 5.0, float(x), float(y))
        times.append(perf_counter() - start)
    assert float(np.median(times)) <= 0.001, f"median {np.median(times) * 1000:.3f} ms"


# The Measure tool: horizontal and draped lengths, rise, grade, steepest slope.

def world_plane(rise_per_unit, shape=(33, 33)):
    """World heights rising ``rise_per_unit`` per world unit along x."""
    x = np.arange(shape[1], dtype=np.float64) * 20.0
    return np.tile(x * rise_per_unit, (shape[0], 1)).astype(np.float32)


def test_flat_segment_horizontal_equals_draped():
    m = measure.measure(((100.0, 100.0), (400.0, 500.0)), np.zeros((33, 33), np.float32))
    (segment,) = m.segments
    assert segment.horizontal == pytest.approx(500.0)
    assert segment.draped == pytest.approx(500.0)
    assert segment.rise == 0.0 and segment.grade == 0.0 and segment.max_slope_deg == pytest.approx(0.0)
    assert m.total == segment


def test_slope_segment_rise_grade_and_draped():
    heights = world_plane(1.0)
    m = measure.measure(((100.0, 100.0), (300.0, 100.0)), heights)
    (s,) = m.segments
    assert s.horizontal == pytest.approx(200.0)
    assert s.rise == pytest.approx(200.0)
    assert s.grade == pytest.approx(100.0)
    assert s.draped == pytest.approx(200.0 * math.sqrt(2), rel=0.005)
    assert s.max_slope_deg == pytest.approx(45.0, abs=0.01)
    down = measure.measure(((300.0, 100.0), (100.0, 100.0)), heights).segments[0]
    assert down.rise == pytest.approx(-200.0) and down.grade == pytest.approx(-100.0)


def test_polyline_totals_sum_segments():
    heights = world_plane(0.25)
    points = ((100.0, 100.0), (300.0, 100.0), (300.0, 400.0), (120.0, 330.0))
    m = measure.measure(points, heights)
    assert len(m.segments) == 3
    assert m.total.horizontal == pytest.approx(sum(s.horizontal for s in m.segments))
    assert m.total.draped == pytest.approx(sum(s.draped for s in m.segments))
    assert m.total.rise == pytest.approx(sum(s.rise for s in m.segments))
    assert m.total.grade == pytest.approx(100 * m.total.rise / m.total.horizontal)
    assert m.total.max_slope_deg == max(s.max_slope_deg for s in m.segments)


def test_single_point_is_zero():
    for points in ((), ((50.0, 60.0),)):
        m = measure.measure(points, np.zeros((33, 33), np.float32))
        assert m.segments == () and m.total == measure.SegmentStats(0.0, 0.0, 0.0, 0.0, 0.0)
    m = measure.measure(((50.0, 60.0), (50.0, 60.0)), world_plane(1.0))
    assert m.total.horizontal == 0.0 and m.total.grade == 0.0


def test_measure_text_gives_total_and_last_segment():
    heights = world_plane(0.5)
    one = measure.measure(((100.0, 100.0), (300.0, 100.0)), heights)
    assert measure.measure_text(one) == ("Measure: 200.0 units (10.0 cells), draped 223.6, rise +100.0, "
                                         "grade 50.0%, steepest 26.6°")
    two = measure.measure(((100.0, 100.0), (300.0, 100.0), (300.0, 300.0)), heights)
    # The total, then the complete last segment: all five values.
    assert measure.measure_text(two) == (
        "Measure: 400.0 units (20.0 cells), draped 423.6, rise +100.0, grade 25.0%, steepest 26.6° | "
        "last segment 200.0 units (10.0 cells), draped 200.0, rise +0.0, grade 0.0%, steepest 0.0°")
    assert measure.measure_text(measure.measure(((1.0, 1.0),), heights)) == ""


def test_segment_table_lists_every_segment_and_the_total():
    heights = world_plane(0.5)
    two = measure.measure(((100.0, 100.0), (300.0, 100.0), (300.0, 300.0)), heights)
    assert measure.TABLE_COLUMNS == ("Segment", "Length", "Cells", "Draped", "Rise", "Grade", "Steepest")
    assert measure.segment_table(two) == (
        ("1", "200.0", "10.0", "223.6", "+100.0", "50.0%", "26.6°"),
        ("2", "200.0", "10.0", "200.0", "+0.0", "0.0%", "0.0°"),
        ("Total", "400.0", "20.0", "423.6", "+100.0", "25.0%", "26.6°"))
    assert measure.segment_table(measure.measure(((1.0, 1.0),), heights)) == ()
