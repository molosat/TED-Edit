"""The fast whole-map slope rule and Reset Passability (slope codes only) (X2)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import brushes, kernel, slope_rule
from tededit.brushes import Brush
from tededit.document import MapDocument, RESET_SLOPES
from tededit.sidecar import ProtectRegion, Sidecar
from editing_helpers import (app, bumpy_map, flat_map, hub, read_only_map, reports,  # noqa: F401
                             make_map, prompts)
from test_map_transform import transform_map  # noqa: F401
from test_passreset import passreset_map  # noqa: F401

WHOLE = slice(0, 65), slice(0, 65)


@pytest.mark.parametrize("scale", [30, 300, 3000])
def test_steep_plane_equals_steep_mask(scale):
    h = np.random.default_rng(5).normal(0, scale, (65, 65)).astype(np.int16)
    expected = slope_rule.steep_mask(h, *WHOLE, border=False)
    assert (slope_rule.steep_plane(h) == expected).all()


def test_steep_band_covers_the_table():
    rng = np.random.default_rng(0)
    n = 400_000
    z = rng.uniform(0.85, 1.0, n)
    phi = rng.uniform(0.0, 2 * np.pi, n)
    r = np.sqrt(1.0 - z * z)
    directions = np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=1)
    table = slope_rule._constants()[2].astype(np.float64)
    limit = slope_rule._constants()[1]
    worst = 0.0
    for start in range(0, n, 20_000):
        part = directions[start:start + 20_000]
        picked = table[(part @ table.T).argmax(axis=1), 2]
        crossed = (picked < limit) != (part[:, 2] < limit)
        if crossed.any():
            worst = max(worst, float(np.abs(part[crossed, 2] - limit).max()))
    assert worst > 0.0
    assert worst < slope_rule.STEEP_BAND / 2


def _bumpy_codes():
    rng = np.random.default_rng(9)
    h = rng.normal(0, 400, (65, 65)).astype(np.int16)
    p = np.where(slope_rule.steep_mask(h, *WHOLE), 2, 1).astype(np.uint16)
    p[rng.random(p.shape) < 0.3] = 1     # some vertices disagree with the rule
    for code in (0x20, 0x80, 0x100, 0x4):
        p[rng.random(p.shape) < 0.05] = code
    return p, h


def test_reset_slope_codes_equals_reset_region():
    p, h = _bumpy_codes()
    result = slope_rule.reset_slope_codes(p, h)
    assert result.dtype == np.uint16
    np.testing.assert_array_equal(result, slope_rule.reset_region(p, h, *WHOLE))
    other = (p != 1) & (p != 2)
    np.testing.assert_array_equal(result[other], p[other])
    assert (result != p).any()


def _paint_codes(doc):
    brushes.paint_passability(doc, Brush(radius=25), (100, 100), 0x20)
    brushes.paint_passability(doc, Brush(radius=25), (180, 140), 0x100)


def test_diff_only_reset_matches_the_kernel_on_slope_codes(passreset_map):
    doc, _ = passreset_map
    copy = MapDocument(doc.path)
    _paint_codes(doc)
    _paint_codes(copy)
    original = doc.passability.copy()
    assert copy.reset_passability() is True
    kernel_result = copy.passability
    changed, kept = doc.reset_slope_passability()
    assert changed > 0 and kept == 0
    slope = (original == 1) | (original == 2)
    np.testing.assert_array_equal(doc.passability[slope], kernel_result[slope])
    np.testing.assert_array_equal(doc.passability[~slope], original[~slope])
    assert {0x20, 0x100} <= set(np.unique(doc.passability[~slope]).tolist())


def test_diff_only_reset_is_one_entry_and_undoable(passreset_map):
    doc, _ = passreset_map
    before = doc.passability.copy()
    entries = len(doc.history.labels)
    changed, _ = doc.reset_slope_passability()
    assert changed == int(np.count_nonzero(before != doc.passability)) > 0
    assert len(doc.history.labels) == entries + 1
    assert doc.history.labels[-1] == RESET_SLOPES == "Reset Passability (slope codes only)"
    assert doc.undo()
    np.testing.assert_array_equal(doc.passability, before)
    assert doc.redo()
    assert doc.reset_slope_passability() == (0, 0)
    assert len(doc.history.labels) == entries + 1


def test_diff_only_reset_honours_protection(passreset_map):
    doc, _ = passreset_map
    # Vertex (1, 1) is in the border band, so the rule makes it Steep.
    brushes.paint_passability(doc, Brush(radius=25), (20, 20), 1)
    assert doc.passability[1, 1] == 1
    corner = ((-10.0, -10.0), (50.0, -10.0), (50.0, 50.0), (-10.0, 50.0))
    doc.set_sidecar(Sidecar((ProtectRegion("Region 1", corner),)), label="Protect region")
    doc.save()
    changed, kept = doc.reset_slope_passability()
    assert doc.passability[1, 1] == 1
    assert kept >= 1
    assert changed > 0


def test_diff_only_reset_refusals(read_only_map, passreset_map):
    with pytest.raises(kernel.WriteRefusal):
        read_only_map.reset_slope_passability()
    doc, _ = passreset_map
    before = doc.passability.copy()
    doc.begin_stroke("Paint")
    with pytest.raises(kernel.WriteRefusal):
        doc.reset_slope_passability()
    doc.end_stroke()
    np.testing.assert_array_equal(doc.passability, before)
    assert not doc.dirty


def test_existing_reset_keeps_its_confirm(hub, flat_map):
    hub.prompts.answers = ["No"]
    before = flat_map.passability.copy()
    hub.registry.run("passability.reset")
    assert hub.prompts.asked and hub.prompts.asked[0][2].startswith("Replace every passability code")
    np.testing.assert_array_equal(flat_map.passability, before)
    assert not flat_map.dirty


def test_reset_slopes_command_reports_counts(hub, bumpy_map, reports):
    count = hub.registry.run("passability.reset_slopes")
    assert hub.prompts.asked == []
    assert count > 0
    assert reports[-1][1].startswith("Reset Passability (slope codes only): ")
    assert reports[-1][1] == f"{RESET_SLOPES}: {count} cells changed"
    assert hub.registry.run("passability.reset_slopes") == 0
    assert reports[-1][1] == f"{RESET_SLOPES}: no cells changed"


def test_steep_plane_equals_the_kernel_on_symmetric_ramps(tmp_path):
    """Quantisation ties: planar ramps along the axes and both diagonals
    give normals equidistant from symmetric table entries; slopes swept
    across the threshold put many of them inside the band. The fast rule
    matches the kernel's Reset there (review: tie coverage)."""
    from editing_helpers import make_editable_map
    from test_slope_rule import kernel_codes
    block, blocks = 8, 16
    size = block * blocks + 1
    iy, ix = np.mgrid[0:size, 0:size]
    by, bx = np.minimum(iy // block, blocks - 1), np.minimum(ix // block, blocks - 1)
    ly, lx = iy - by * block, ix - bx * block
    directions = ((1, 0), (0, 1), (1, 1), (1, -1))
    k = by * blocks + bx
    dx = np.array([d[0] for d in directions])[k % 4]
    dy = np.array([d[1] for d in directions])[k % 4]
    step = 20 + (k // 4) * 9                    # 20 .. 587 height units per vertex
    values = (step * (dx * lx + dy * ly)).astype(np.int16)
    doc = make_editable_map(tmp_path, values)
    expected = kernel_codes(doc) == 2
    inner = slice(2, size - 2), slice(2, size - 2)
    plane = slope_rule.steep_plane(values)
    nz = slope_rule._normals(values, slice(0, size), slice(0, size))[2]
    near = np.abs(nz - np.float32(slope_rule.nz_limit())) <= slope_rule.STEEP_BAND
    assert near[inner].sum() > 100
    assert plane[inner].any() and not plane[inner].all()
    np.testing.assert_array_equal(plane[inner], expected[inner])
