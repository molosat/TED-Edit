"""A greyscale brush image for the height brushes, and one stamp per click
(Phase 8 M7, verification criteria)."""

import math
import os
from time import monotonic
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QGroupBox

from tededit import brushes, grey_images, raster_import
from tededit.brush_outline import brush_outline
from tededit.brushes import Brush, BrushTip
from tededit.sidecar import ProtectRegion, Sidecar
from tededit.ui.main_window import MainWindow
from PySide6.QtWidgets import QApplication
from editing_helpers import app, fake_3d, flat_map, make_editable_map, make_window  # noqa: F401
from test_mirror_strokes import stroke
from test_ui_shaping import pixel, shape_window, shell, use  # noqa: F401
from test_viewport_input import mouse_move
from transfer_helpers import Host, collect, make_hub, run
from tests.png_helpers import png_bytes

TIP_KEYS = ("height.tip_enabled", "height.tip_angle", "height.tip_once")


def top_centre():
    values = np.zeros((3, 3), dtype=np.float32)
    values[0, 1] = 1.0
    return BrushTip(values, "top.png")


def weight_at(window, gx, gy):
    rows, cols, w = window
    if not (rows.start <= gy < rows.stop and cols.start <= gx < cols.stop):
        return 0.0
    return float(w[gy - rows.start, gx - cols.start])


def test_tip_weights_sample_and_rotate():
    brush = Brush(radius=40.0, tip=top_centre())
    window = brushes.tip_weights(brush, (320.0, 320.0), 33, 33)
    assert window[2].dtype == np.float32
    assert weight_at(window, 16, 18) == 1.0 and weight_at(window, 16, 14) == 0.0
    assert brushes.weights(brush, (320.0, 320.0), 33, 33)[2].tobytes() == window[2].tobytes()
    turned = Brush(radius=40.0, tip=top_centre(), tip_angle=90.0)
    window = brushes.tip_weights(turned, (320.0, 320.0), 33, 33)
    assert weight_at(window, 14, 16) == pytest.approx(1.0) and weight_at(window, 16, 18) == pytest.approx(0.0)
    white = Brush(radius=50.0, tip=BrushTip(np.ones((4, 4), np.float32), "w"), tip_angle=30.0)
    rows, cols, w = brushes.tip_weights(white, (320.0, 320.0), 33, 33)
    gy, gx = np.mgrid[rows, cols]
    dx, dy = gx * 20.0 - 320.0, gy * 20.0 - 320.0
    a = math.radians(30.0)
    u = (dx * math.cos(a) + dy * math.sin(a)) / 50.0
    v = (-dx * math.sin(a) + dy * math.cos(a)) / 50.0
    outside = (np.abs(u) > 1 + 1e-9) | (np.abs(v) > 1 + 1e-9)
    assert outside.any() and not w[outside].any() and np.all(w[~outside] == 1.0)


def test_tip_refuses_a_non_finite_angle():
    with pytest.raises(ValueError):
        Brush(tip=top_centre(), tip_angle=float("nan"))


def test_tip_mirror_images():
    brush = Brush(radius=60.0, tip=BrushTip(np.random.default_rng(1).random((5, 7)).astype(np.float32), "r"),
                  tip_angle=20.0)
    source = brushes.tip_weights(brush, (200.0, 300.0), 33, 33)
    rows, cols, weight, _canonical = brushes.mirrored_stamp(brush, (200.0, 300.0), 33, 33, "X")
    union = (rows, cols, weight)
    for gy in range(source[0].start, source[0].stop):
        for gx in range(source[1].start, source[1].stop):
            w = weight_at(source, gx, gy)
            assert weight_at(union, gx, gy) == w
            assert weight_at(union, 32 - gx, gy) == w


def test_raise_adds_strength_times_sample(flat_map):
    doc = flat_map
    white = Brush(radius=60.0, strength=100.0, tip=BrushTip(np.ones((4, 4), np.float32), "white"))
    brushes.raise_height(doc, white, (320.0, 320.0))
    assert doc.heights[16, 16] == np.rint(100.0 / doc.height_scale)
    before = doc.heights.copy()
    black = Brush(radius=60.0, strength=100.0, tip=BrushTip(np.zeros((4, 4), np.float32), "black"))
    brushes.raise_height(doc, black, (100.0, 100.0))
    assert np.array_equal(doc.heights, before)


def test_texture_and_passability_never_take_the_tip(flat_map):
    hub = make_hub(flat_map)
    hub.height.tip = BrushTip(np.ones((4, 4), np.float32), "w")
    hub.height.set("tip_enabled", True)
    assert hub.brush_for("Raise").tip is hub.height.tip
    assert hub.brush_for("Paint texture").tip is None and hub.brush_for("Paint passability").tip is None
    hub.height.set("tip_enabled", False)
    assert hub.brush_for("Raise").tip is None


def test_tip_honours_protect_and_mask(tmp_path):
    heights = np.zeros((33, 33), dtype=np.int16)
    heights[:, 20:] = 2000
    doc = make_editable_map(tmp_path, heights)
    doc.set_sidecar(Sidecar((ProtectRegion("R", ((260.0, 260.0), (340.0, 260.0), (340.0, 340.0),
                                                  (260.0, 340.0))),)), label="Protect region")
    doc.save()
    protected = doc.protected.copy()
    hub = make_hub(doc)
    hub.height.tip = BrushTip(np.ones((8, 8), np.float32), "w")
    hub.height.set("tip_enabled", True)
    hub.height.set("mask_height_max", 50.0)
    old = doc.heights.copy()
    stroke(hub, "Raise", [(16, 16), (18, 16)], radius=120.0, strength=10.0)
    changed = doc.heights != old
    assert changed.any()
    assert not (changed & protected).any() and not (changed & (old * doc.height_scale > 50.0)).any()


def test_outline_is_the_rotated_square(flat_map):
    brush = Brush(radius=60.0, tip=top_centre(), tip_angle=45.0)
    paths = brush_outline(flat_map.heights, (320.0, 320.0), brush)
    points = np.concatenate(paths)[:, :2] - (320.0, 320.0)
    assert np.max(np.hypot(points[:, 0], points[:, 1])) == pytest.approx(60.0 * math.sqrt(2), abs=1e-6)
    assert np.min(np.abs(points[:, 0])) < 1e-6        # a corner straight above the centre at 45°


def _png(tmp_path, values, name="tip.png"):
    path = tmp_path / name
    path.write_bytes(png_bytes(np.asarray(values), depth=8))
    return path


def test_load_in_background_and_stale(flat_map, tmp_path):
    host = Host()
    hub = make_hub(flat_map, host)
    found = collect(hub)
    big = np.full((600, 1000), 255)
    first = _png(tmp_path, np.zeros((4, 4)), "first.png")
    second = _png(tmp_path, big, "second.png")
    hub.prompts.paths.append(str(first))
    assert hub.height.load_tip() is True
    assert [job[0] for job in host.jobs] == ["transfer.tip_read"] and hub.height.tip is None
    hub.prompts.paths.append(str(second))
    hub.height.load_tip()
    old = host.take()
    run(old)
    assert hub.height.tip is None and not hub.height.get("tip_enabled") and found == []
    run(host.take())
    tip = hub.height.tip
    assert tip.values.shape == (150, 250) and tip.values.dtype == np.float32 and tip.name == "second.png"
    assert np.all(tip.values == 1.0) and hub.height.get("tip_enabled")
    assert found[-1][0] == "info" and "second.png" in found[-1][1]
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"nope")
    hub.prompts.paths.append(str(bad))
    hub.height.load_tip()
    run(host.take())
    assert hub.height.tip is tip and found[-1][0] == "error"


def test_tip_from_normalises_by_the_maximum():
    image = grey_images.GreyImage(np.array([[0, 65535], [32768, 13107]], dtype=np.uint16), 16, "t")
    tip = raster_import.tip_from(image)
    assert tip.values.dtype == np.float32 and tip.values[0, 1] == 1.0 and tip.values[0, 0] == 0.0
    assert tip.values[1, 1] == pytest.approx(0.2)


# -- window tests (both shells) -------------------------------------------------

def _load(window, monkeypatch, tmp_path, values=None):
    hub = window.controllers
    jobs = []
    monkeypatch.setattr(window, "run_background", lambda name, op, deliver: jobs.append((name, op, deliver)))
    hub.prompts.paths.append(str(_png(tmp_path, np.full((8, 8), 255) if values is None else values)))
    hub.prompts.choose_open = lambda *args: hub.prompts.paths.pop(0)
    window.command_actions["height.load_tip"].trigger()
    assert [name for name, *_ in jobs] == ["transfer.tip_read"]
    run(jobs.pop())
    return hub.height.tip


def _press_move_release(window, points):
    view = window.terrain_view
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, pixel(window, *points[0]))
    for x, y in points[1:]:
        point = pixel(window, x, y)
        view.input.move(mouse_move(point.x(), point.y(), Qt.LeftButton))
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, pixel(window, *points[-1]))


def test_one_stamp_per_click(shape_window, flat_map, monkeypatch, tmp_path):
    window, doc = shape_window, flat_map
    hub = window.controllers
    _load(window, monkeypatch, tmp_path)
    use(window, "Raise")
    hub.height.set("radius", 60.0)
    hub.height.set("strength", 5.0)
    hub.height.set("tip_once", True)
    path = [(200.0, 320.0), (260.0, 320.0), (320.0, 320.0), (380.0, 320.0)]
    _press_move_release(window, path[:1])             # a click: one stamp
    expected = doc.heights.copy()
    assert (expected != 0).any()
    doc.undo()
    _press_move_release(window, path)
    once = doc.heights != 0
    assert np.array_equal(doc.heights, expected)
    doc.undo()
    hub.height.set("tip_once", False)
    _press_move_release(window, path)
    assert (doc.heights != 0).sum() > once.sum()
    doc.undo()
    # Build up while held stamps nothing more with one stamp per click.
    hub.height.set("tip_once", True)
    hub.height.set("build_up", True)
    view = window.terrain_view
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, pixel(window, 320.0, 320.0))
    first = doc.heights.copy()
    view.input._hold_time = monotonic() - 1.0
    view.input.hold_timer.timeout.emit()
    assert np.array_equal(doc.heights, first)
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, pixel(window, 320.0, 320.0))
    hub.height.set("tip_once", False)
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, pixel(window, 320.0, 320.0))
    first = doc.heights.copy()
    view.input._hold_time = monotonic() - 1.0
    view.input.hold_timer.timeout.emit()
    assert not np.array_equal(doc.heights, first)
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, pixel(window, 320.0, 320.0))


def test_settings_hidden_until_loaded(
    shape_window: MainWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, app: QApplication,
) -> None:
    window = shape_window
    hub = window.controllers
    use(window, "Raise")
    reachable = window.shell.reachable()
    assert set(TIP_KEYS) <= reachable and "height.load_tip" in reachable
    for key in TIP_KEYS:
        assert hub.height.applicability(key.split(".", 1)[1]).hidden
    if window.shell.name == "modern":
        panel = window.shell.right_panel
        panel.show_controller("height", force=True)
        controls = panel.pages["height"][1]
        assert not set(TIP_KEYS) & set(controls)
        assert not [box for box in panel.pages["height"][0].findChildren(QGroupBox) if box.title() == "Brush image"]
    else:
        window.tools_dock.show()
        app.processEvents()
        assert window.tools_dock.findChild(QGroupBox, "brushImageGroup") is None
    _load(window, monkeypatch, tmp_path)
    for key in TIP_KEYS:
        assert not hub.height.applicability(key.split(".", 1)[1]).hidden
    if window.shell.name == "modern":
        controls = window.shell.right_panel.pages["height"][1]
        assert set(TIP_KEYS) <= set(controls)
        assert all(not controls[key].isHidden() for key in TIP_KEYS)
    else:
        group = window.tools_dock.findChild(QGroupBox, "brushImageGroup")
        assert group is not None and not group.isHidden()
    assert set(TIP_KEYS) <= window.shell.reachable()


def test_no_decode_at_the_press(shape_window, flat_map, monkeypatch, tmp_path):
    window, doc = shape_window, flat_map
    hub = window.controllers
    _load(window, monkeypatch, tmp_path)
    import PySide6.QtGui

    def refuse(*args, **kwargs):
        raise AssertionError("decoded at the press")
    monkeypatch.setattr(grey_images, "read_png", refuse)
    monkeypatch.setattr(PySide6.QtGui, "QImage", refuse)
    use(window, "Raise")
    hub.height.set("strength", 5.0)
    _press_move_release(window, [(320.0, 320.0)])
    assert (doc.heights != 0).any()
