"""The 3D views' compass (Phase 8 X8, M8 Decision 5), Qt-free: two arrows
from the bottom-left corner along world +x and +y, sized in pixels."""

import numpy as np
import pytest

from tededit import compass
from tededit.compass import COMPASS_CORNER, COMPASS_PIXELS
from tededit.d3d.camera import EditorCamera

W, H = 800, 600


def project(points, view, projection):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    clip = np.c_[points, np.ones(len(points))] @ view.astype(np.float64) @ projection.astype(np.float64)
    assert (clip[:, 3] > 0).all()
    return np.c_[(clip[:, 0] / clip[:, 3] + 1) * W / 2, (1 - clip[:, 1] / clip[:, 3]) * H / 2]


@pytest.mark.parametrize("yaw", [0.0, 90.0, 225.0])
@pytest.mark.parametrize("pitch", [30.0, 60.0])
def test_arrows_point_along_world_axes(yaw, pitch):
    camera = EditorCamera((320, 320, 0), pitch, yaw, 900)
    _, view, projection = camera.matrices(W, H)
    segments, colours = compass.segments(view, projection, W, H)
    assert segments.shape[1:] == (2, 3) and len(colours) == len(segments)
    assert colours[0] == 0xFFFF4040 and colours[1] == 0xFF40FF40
    target = np.asarray(camera.target, dtype=np.float64)
    for index, axis in ((0, (100.0, 0, 0)), (1, (0, 100.0, 0))):
        base, tip = project(segments[index], view, projection)
        assert base == pytest.approx((COMPASS_CORNER[0], H - COMPASS_CORNER[1]), abs=0.5)
        assert np.linalg.norm(tip - base) <= COMPASS_PIXELS + 0.5
        a, b = project((target, target + axis), view, projection)
        direction, expected = tip - base, b - a
        cos = direction @ expected / (np.linalg.norm(direction) * np.linalg.norm(expected))
        assert cos >= 0.99, (index, cos)
    # Each arrow lies on the ground plane through its base.
    assert segments[0, 0, 2] == pytest.approx(segments[0, 1, 2]) and segments[1, 0, 2] == pytest.approx(segments[1, 1, 2])


def test_axis_toward_the_view_shrinks():
    camera = EditorCamera((320, 320, 0), 5.0, 0.0, 900)        # looking along +y, nearly level
    _, view, projection = camera.matrices(W, H)
    segments, _ = compass.segments(view, projection, W, H)
    base, tip_y = project(segments[1], view, projection)
    _, tip_x = project(segments[0], view, projection)
    length = np.linalg.norm(tip_y - base)
    assert np.isfinite(length) and 0 < length < COMPASS_PIXELS
    assert np.linalg.norm(tip_x - base) == pytest.approx(COMPASS_PIXELS, abs=0.5)
