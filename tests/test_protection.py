"""Protect-region geometry and the whole-map transforms' changed count (X1, P8-K2)."""

import numpy as np

from tededit import protection
from tededit.sidecar import ProtectRegion


def test_mask_marks_vertices_inside_by_even_odd():
    bowtie = ((200.0, 200.0), (400.0, 400.0), (400.0, 200.0), (200.0, 400.0))
    mask = protection.protected_mask((ProtectRegion("b", bowtie),), (33, 33))
    assert mask.shape == (33, 33) and mask.dtype == bool
    assert mask[15, 11] and mask[15, 19]
    assert not mask[11, 15] and not mask[19, 15]
    assert not mask[0, 0]


def test_no_regions_is_none():
    assert protection.protected_mask((), (33, 33)) is None


def test_source_index_shift_resize_rotate():
    iy, ix = np.mgrid[0:33, 0:33]
    src_iy, src_ix, valid = protection.source_index("shift", (3, 0), (33, 33), (33, 33))
    # The kernel's shift wraps the grids (ted_shift: "Grids and hint cells wrap").
    assert (src_ix == (ix - 3) % 33).all() and (src_iy == iy).all() and valid.all()
    src_iy, src_ix, valid = protection.source_index("resize", None, (17, 17), (33, 33))
    assert (src_iy == iy).all() and (src_ix == ix).all()
    assert (valid == ((iy < 17) & (ix < 17))).all()
    src_iy, src_ix, valid = protection.source_index("rotate", 180.0, (33, 33), (33, 33))
    # The kernel rotates about n * 10 (330 for 33 vertices), so vertex 0 lands
    # at 660, past the bound, and vertex 1 at 640 takes the far corner.
    assert not valid[0, 0]
    assert (int(src_iy[1, 1]), int(src_ix[1, 1])) == (32, 32) and valid[1, 1]
    same = protection.source_index("reset_passability", None, (33, 33), (33, 33))
    assert (same[0] == iy).all() and (same[1] == ix).all() and same[2].all()


def test_changed_count_counts_invalid_sources_and_differences():
    shape = (4, 4)
    old = {"heights": np.zeros(shape, np.int16), "layers": np.zeros(shape, np.uint8),
           "passability": np.ones(shape, np.uint16)}
    new = {name: plane.copy() for name, plane in old.items()}
    new["layers"][1, 1] = 3
    mask = np.zeros(shape, bool)
    mask[0, 0] = mask[1, 1] = mask[2, 2] = True
    iy, ix = np.mgrid[0:4, 0:4]
    valid = np.ones(shape, bool)
    valid[2, 2] = False
    assert protection.changed_count(mask, old, new, (iy, ix, valid)) == 2
    assert protection.changed_count(None, old, new, (iy, ix, valid)) == 0
