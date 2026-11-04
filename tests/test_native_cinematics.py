"""Phase 5 native gates for the cinematic work (plan verification criteria; Decisions 3, 7,
8 and 18) on both renderers on the real map.

Run only native suites, without QT_QPA_PLATFORM, one native file per process
on a quiet machine, with TEDEDIT_REAL_MAP set to the approximately
5 MB land map. Results contain numbers only; the lead records them in the
spike document ("Phase 5 native results"). The per-move and per-tick budgets
are thread CPU of the GUI work alone (the render is excluded, as Decision 18
says); the wall times beside them are informational.
"""
import json
from time import perf_counter

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication, QFileDialog

from tededit.tga import read_tga
from tededit.tools.hotswap_spike import percentile
from tededit.ui.key_strip import TRACK_COLOURS
from test_native_ui_modern import app, game_root, make_window, switch, wait_for, presents_again  # noqa: F401
from test_native_objects import frame_image, near, yellow, _thread_cycles, _cycles_per_ms, send as send_view
from test_native_tools import (RENDERERS, ground_pixel, press_release, settled,   # noqa: F401
                               tools_window, use_tool)

pytestmark = pytest.mark.native_windows
RESULTS = {}
L, N = Qt.LeftButton, Qt.NoButton

# Decision 3 and Decision 18 budgets (ms). The drag budget is the Phase 4
# "cinematic key field edit" baseline (16 ms) plus 50 ms.
DRAG_PRESS_TO_RELEASE_MS = 66
DRAG_MOVE_CPU_MS = 4.0
TICK_CPU_MS = 8.0
STRIP_REPAINT_MS = 2.0               # thread CPU, median of STRIP_SAMPLES after STRIP_WARMUP renders
STRIP_WARMUP = 3
STRIP_SAMPLES = 21
CAPTURE_FRAMES_PER_SECOND = 2.0      # at 1024 x 768 on Direct3D9
PLAYBACK_FRAMES = 300
# A marker cross is one 8-connected blob of yellow pixels at least this big:
# its arms span 16 world units, tens of pixels in the view and at 320 x 200
# from a camera 70 units off its target; the real map's sand and ochre
# texels pass the yellow predicate as single pixels or a blob of 3.
CROSS_BLOB = 6


@pytest.fixture(scope="module", autouse=True)
def report_cinematics():
    yield
    print("\nPHASE5_NATIVE_CINEMATICS " + json.dumps(RESULTS, indent=2))


@pytest.fixture(params=RENDERERS)
def renderer(request):
    return request.param


def map_state(window):
    from test_native_editing import map_bytes
    doc = window.document
    return doc, map_bytes(doc), doc.history.labels, doc.dirty, doc.path


def cinematic_window(make_window, renderer, game_root, tmp_path, monkeypatch):
    """The real map in Modern's 3D view with the Cinematics tool, a new
    cinematic saved to its own path, the camera on the map's middle, and
    open_map disarmed (playback and capture must never reach it)."""
    window, view = tools_window(make_window, renderer, game_root, tmp_path)
    hub = window.controllers
    use_tool(window, "Cinematics")
    hub.cinematics.new()                                   # returns None; the document is the evidence
    assert hub.cinematics.document is not None and hub.session.cinematic_document is hub.cinematics.document
    path = tmp_path / "shot.tec"
    assert hub.cinematics.save_as(path)
    tec = hub.session.cinematic_document
    assert tec.path == path and not tec.dirty
    monkeypatch.setattr(window, "open_map", lambda *a, **k: pytest.fail("open_map called during cinematic work"))
    model = window.document.to_model()
    middle = (model.width * 10., model.height * 10.)
    assert hub.camera.centre_on(*middle)
    QApplication.processEvents()
    assert presents_again(view)
    return window, view, tec, middle


def planar_distance(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def device_resets(view):
    """Direct3D9's device reset count (None on OpenGL)."""
    renderer = getattr(view, "renderer", None)
    counter = getattr(renderer, "reset_count", None)
    return counter() if callable(counter) else None


def marker_point(view, c, kind, slot=0):
    marker = next(m for m in c.markers() if m.kind == kind and m.slot == slot)
    px, py = view.project(np.array([marker.position], dtype=float))[0]
    assert px == px and 40 < px < view.width() - 40 and 40 < py < view.height() - 40, marker
    return marker, QPointF(float(px), float(py))


def timed_drag(view, start, end, steps=6):
    """Press, moves and release sent back to back: the synchronous GUI work of
    the gesture (router, controller, overlay rebuild), without the frames the
    event loop presents afterwards. Returns (press-to-release ms, per-move
    thread CPU ms)."""
    rate = _cycles_per_ms()
    moves = []
    started = perf_counter()
    send_view(view, QEvent.MouseButtonPress, start, L, L)
    for i in range(1, steps + 1):
        point = QPointF(start.x() + (end.x() - start.x()) * i / steps, start.y() + (end.y() - start.y()) * i / steps)
        cycles = _thread_cycles()
        send_view(view, QEvent.MouseMove, point, N, L)
        moves.append((_thread_cycles() - cycles) / rate)
    send_view(view, QEvent.MouseButtonRelease, end, L, N)
    elapsed = (perf_counter() - started) * 1000
    QApplication.processEvents()
    return elapsed, moves


@pytest.mark.native_timing
def test_native_marker_drags_undo_and_save_reopen(make_window, renderer, game_root, tmp_path, monkeypatch):
    """I3 and I17 on each renderer: the first click seeds (Decision 2), a key
    marker drag and a current-camera marker drag with Auto Key Frame are one
    entry each within the Decision 3 budgets, the map never changes, undo
    returns the keys, and the saved .tec reopens with the dragged positions."""
    window, view, tec, middle = cinematic_window(make_window, renderer, game_root, tmp_path, monkeypatch)
    hub = window.controllers
    c = hub.cinematics
    results = RESULTS.setdefault(f"m5_{renderer}", {})
    before = map_state(window)

    # Seed: the camera key at the hit + (0, 0, 50), the target key at the hit + (0, 50, 0).
    press_release(view, [ground_pixel(view, *middle)])
    settled(window)
    assert c.has_path() and len(tec._undo) == 1
    seed = tec.key(0, 0).position
    assert seed[:2] == pytest.approx(middle, abs=1.) and seed[2] == pytest.approx(view.ground_height_at(*middle) + 50., abs=1.)
    assert tec.key(1, 0).position[:2] == pytest.approx((middle[0], middle[1] + 50.), abs=1.)

    # The key marker at frame 0: dragged 60 px to the right in one entry.
    marker, start = marker_point(view, c, "key")
    assert marker.row == 0
    elapsed, moves = timed_drag(view, start, QPointF(start.x() + 60., start.y()))
    settled(window)
    dragged = tec.key(0, 0).position
    assert planar_distance(dragged, seed) > 5. and len(tec._undo) == 2 and c.drag is None
    results["key_drag_press_to_release_ms"] = round(elapsed, 1)
    results["key_drag_move_cpu_ms_max"] = round(max(moves), 2)

    # A second key at frame 200, placed off the first (one entry): the current
    # camera marker at frame 100 is interpolated between the two, apart from
    # both key markers (a key marker under the cursor wins the pick). Auto
    # Key Frame on: the drop adds a key at frame 100 as one entry.
    with tec.transaction():
        tec.add_key(0, 200)
        tec.set_key_field(0, 1, "position", (dragged[0] + 300., dragged[1] + 300., dragged[2]))
    settled(window)
    assert len(tec._undo) == 3 and len(tec.slot(0).records) == 2
    assert c.set("auto_key", True) and c.set("frame", 100)
    QApplication.processEvents()
    marker, start = marker_point(view, c, "camera")
    assert marker.row is None
    held = tuple(marker.position)
    assert planar_distance(held, dragged) > 5. and planar_distance(held, tec.key(0, 1).position) > 5.
    elapsed, moves = timed_drag(view, start, QPointF(start.x(), start.y() + 40.))
    settled(window)
    assert len(tec._undo) == 4 and len(tec.slot(0).records) == 3 and c.drag is None
    added = tec.key(0, 1)
    assert added.frame == 100 and planar_distance(added.position, held) > 5.
    assert tec.key(0, 2).frame == 200
    results["camera_drag_press_to_release_ms"] = round(elapsed, 1)
    results["camera_drag_move_cpu_ms_max"] = round(max(moves), 2)
    assert map_state(window) == before

    # Save, undo everything, reopen: the file carries the dragged keys.
    assert c.save() and not tec.dirty
    assert tec.path.read_bytes() == tec.tec.to_bytes()
    while tec.can_undo:
        assert tec.undo()
    settled(window)
    assert not c.has_path() and tec.dirty
    assert c.open(tec.path)
    reopened = hub.session.cinematic_document
    assert reopened is not tec and reopened.key(0, 0).position == pytest.approx(dragged)
    assert reopened.key(0, 1).frame == 100 and len(reopened.slot(0).records) == 3
    assert map_state(window) == before
    gates = results.setdefault("gates", {})
    for name in ("key_drag", "camera_drag"):
        gates[f"{name}_press_to_release"] = results[f"{name}_press_to_release_ms"] <= DRAG_PRESS_TO_RELEASE_MS
        gates[f"{name}_move_cpu"] = results[f"{name}_move_cpu_ms_max"] <= DRAG_MOVE_CPU_MS
    assert all(gates.values()), results


@pytest.mark.native_timing
def test_native_playback_tick_budget_and_swap(make_window, renderer, game_root, tmp_path, monkeypatch):
    """I4 on each renderer: 300 frames of time-based playback on the real map
    with the ticks' GUI work within Decision 18's 8 ms of thread CPU at the
    95th percentile (the single-tick maximum is recorded, not gated: it is
    noise), the map identity, bytes, dirty state, path and history unchanged
    and open_map never called; a shell swap during playback pauses and
    resumes the clock."""
    window, view, tec, middle = cinematic_window(make_window, renderer, game_root, tmp_path, monkeypatch)
    hub = window.controllers
    c, clock = hub.cinematics, hub.cinematics.clock
    results = RESULTS.setdefault(f"m5_{renderer}", {})
    before = map_state(window)
    press_release(view, [ground_pixel(view, *middle)])
    tec.add_key(0, 200)                                   # a second camera key: the path moves
    tec.set_key_field(0, 1, "position", (middle[0] + 300., middle[1] + 300., tec.key(0, 0).position[2]))
    settled(window)
    assert c.set("start_frame", 0) and c.set("end_frame", 400)

    rate = _cycles_per_ms()
    ticks, original = [], clock.tick

    def timed_tick(elapsed_s):
        cycles, started = _thread_cycles(), perf_counter()
        result = original(elapsed_s)
        ticks.append(((_thread_cycles() - cycles) / rate, (perf_counter() - started) * 1000))
        return result
    monkeypatch.setattr(clock, "tick", timed_tick)

    frames = []
    hub.session.playback_changed.connect(lambda kind, frame: frames.append(frame) if kind == "cinematic" else None)
    assert hub.registry.run("cinematic.play") and clock.state == "playing"
    started = perf_counter()
    assert wait_for(lambda: c.get("frame") >= PLAYBACK_FRAMES, 30000), c.get("frame")
    wall = perf_counter() - started
    assert hub.registry.run("cinematic.pause") and clock.state == "paused"
    QApplication.processEvents()
    assert len(ticks) > 50 and frames and frames[-1] >= PLAYBACK_FRAMES
    assert all(b >= a for a, b in zip(frames, frames[1:]))           # monotonic while playing
    cpu = [t[0] for t in ticks]
    results["playback_ticks"] = len(ticks)
    results["playback_frames_per_second"] = round(PLAYBACK_FRAMES / wall, 1)
    results["tick_cpu_ms_max"] = round(max(cpu), 2)
    results["tick_cpu_ms_p95"] = round(percentile(cpu, .95), 2)
    results["tick_wall_ms_p95"] = round(percentile([t[1] for t in ticks], .95), 2)
    assert map_state(window) == before and window.document is before[0]

    # A swap during playback: paused for the transaction, playing again after.
    assert hub.registry.run("cinematic.play") and clock.state == "playing"
    frame = c.get("frame")
    assert switch(window, "legacy") == (True, "")
    assert clock.state == "playing"
    assert wait_for(lambda: c.get("frame") > frame, 5000)
    assert switch(window, "modern") == (True, "")
    assert clock.state == "playing"
    assert hub.registry.run("cinematic.stop") and clock.state == "stopped" and c.get("frame") == 0
    use_tool(window, "Height")                                       # leaving the tool: nothing reloads
    QApplication.processEvents()
    assert map_state(window) == before and window.document is before[0]
    results.setdefault("gates", {})["tick_cpu"] = results["tick_cpu_ms_p95"] <= TICK_CPU_MS
    assert results["gates"]["tick_cpu"], results


def flat_fraction(rgb):
    """The share of pixels carrying the frame's most common colour."""
    flat = rgb.reshape(-1, 3)
    colours, counts = np.unique(flat, axis=0, return_counts=True)
    return counts.max() / flat.shape[0]


def largest_yellow_blob(rgb):
    """The pixel count of the largest 8-connected group of yellow pixels: a
    cross (arms joined at its centre) is one group; scattered texels are not."""
    points = {(int(y), int(x)) for y, x in zip(*np.nonzero(yellow(np.asarray(rgb))))}
    largest = 0
    while points:
        stack, size = [points.pop()], 0
        while stack:
            y, x = stack.pop()
            size += 1
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    neighbour = (y + dy, x + dx)
                    if neighbour in points:
                        points.remove(neighbour)
                        stack.append(neighbour)
        largest = max(largest, size)
    return largest


def around(pixels, ratio, point, radius):
    """The frame's pixels within ``radius`` logical pixels of ``point``."""
    x, y, r = round(point.x() * ratio), round(point.y() * ratio), round(radius * ratio)
    return pixels[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]


@pytest.mark.native_timing
def test_native_capture_frames(make_window, renderer, game_root, tmp_path, monkeypatch):
    """I9 on each renderer: a 320 x 200 capture of frames 100..200 (End keeps
    a 100-frame span, I17) writes numbered TGAs that are not one flat colour,
    carry the terrain and no marker cross (no yellow blob of CROSS_BLOB
    pixels; the overlay test shows the view's cross is one), with no device
    reset and every document unchanged; on Direct3D9 a 1024 x 768 run
    reaches Decision 18's 2 frames per second."""
    window, view, tec, middle = cinematic_window(make_window, renderer, game_root, tmp_path, monkeypatch)
    hub = window.controllers
    c = hub.cinematics
    results = RESULTS.setdefault(f"m5_{renderer}", {})
    before = map_state(window)
    press_release(view, [ground_pixel(view, *middle)])
    settled(window)
    folder = tmp_path / "shots"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *_a, **_k: str(folder)))
    assert hub.registry.run("cinematic.choose_capture_folder") and c.get("capture_folder") == str(folder)
    assert c.set("capture_width", 320) and c.set("capture_height", 200) and c.set("capture_name", "Shot")
    assert c.set("start_frame", 100) and c.set("end_frame", 200)   # the 100-frame minimum span: 101 frames
    tec_bytes, dirty = tec.tec.to_bytes(), tec.dirty               # dirty already: the seed added keys
    resets = device_resets(view)
    messages = []
    c.capture_finished.connect(messages.append)
    assert hub.registry.run("cinematic.capture") and c.capture_job is not None
    assert wait_for(lambda: c.capture_job is None, 120000)
    assert messages and messages[-1] == f"Captured 101 frames to {folder}", messages
    names = sorted(p.name for p in folder.iterdir())
    assert names == [f"Shot{frame:05d}.tga" for frame in range(100, 201)]
    summary = []
    for name in names:
        image = read_tga(folder / name)
        assert image.shape == (200, 320, 4)
        rgb = image[..., :3].astype(int)
        summary.append((round(float(rgb.std()), 1), round(flat_fraction(rgb), 3), largest_yellow_blob(rgb)))
    results["capture_frames"] = summary
    for deviation, flat, blob in summary:
        assert deviation > 4. and flat < .5 and blob < CROSS_BLOB, summary
    assert c.get("frame") == 100 and tec.tec.to_bytes() == tec_bytes and tec.dirty == dirty   # back at the first frame, unchanged
    assert map_state(window) == before and window.document is before[0]
    results["capture_device_resets"] = (resets, device_resets(view))
    assert device_resets(view) == resets                             # no device reset (I9)
    assert presents_again(view)                                      # the view still presents

    # The Decision 18 rate at 1024 x 768 (gated on Direct3D9; recorded on
    # both): the first frames of the same run, then Stop cancels it (Decision 8).
    assert c.set("capture_width", 1024) and c.set("capture_height", 768)
    started = perf_counter()
    assert hub.registry.run("cinematic.capture") and c.capture_job is not None
    job = c.capture_job
    assert wait_for(lambda: job.written >= 4 or c.capture_job is None, 60000)
    elapsed, written = perf_counter() - started, job.written
    assert hub.registry.run("cinematic.stop") and c.capture_job is None
    assert written >= 4 and messages[-1] == f"Capture cancelled after {written} frames", messages
    rate = written / elapsed
    results["capture_1024x768_frames_per_second"] = round(rate, 2)
    assert sorted(p.name for p in folder.iterdir()) == names                 # overwritten in place, no extras
    if renderer == "Direct3D9":
        results.setdefault("gates", {})["capture_rate"] = rate >= CAPTURE_FRAMES_PER_SECOND
        assert results["gates"]["capture_rate"], results


def dark_blue(p):
    return (p[..., 2] > 150) & (p[..., 0] < 90) & (p[..., 1] < 110)


def white(p):
    return (p[..., 0] > 225) & (p[..., 1] > 225) & (p[..., 2] > 225)


@pytest.mark.native_timing
def test_native_overlay_pixels_look_through_and_strip(make_window, renderer, game_root, tmp_path, monkeypatch):
    """I3, I6 and I2 pixels and timing on each renderer: the current camera
    marker's yellow cross and the dark-blue camera path appear in the frame
    only once the path exists; look-through at frame 0 renders the terrain,
    never a white frame; the key strip repaints 200 keys within 2 ms of
    GUI-thread CPU at the median."""
    window, view, tec, middle = cinematic_window(make_window, renderer, game_root, tmp_path, monkeypatch)
    hub = window.controllers
    c = hub.cinematics
    results = RESULTS.setdefault(f"m5_{renderer}", {})
    plain, ratio = frame_image(window, view)
    press_release(view, [ground_pixel(view, *middle)])
    tec.add_key(0, 200)
    far = (middle[0] + 200., middle[1], tec.key(0, 0).position[2])
    tec.set_key_field(0, 1, "position", far)
    settled(window)
    assert c.set("frame", 0)
    QApplication.processEvents()
    _marker, cross = marker_point(view, c, "camera")
    first = tec.key(0, 0).position
    mid = view.project(np.array([((first[0] + far[0]) / 2, (first[1] + far[1]) / 2, first[2])], dtype=float))[0]
    path_point = QPointF(float(mid[0]), float(mid[1]))
    drawn, _ = frame_image(window, view)
    results["camera_cross_yellow"] = (near(plain, ratio, cross, 5, yellow), near(drawn, ratio, cross, 5, yellow))
    results["camera_path_blue"] = (near(plain, ratio, path_point, 3, dark_blue), near(drawn, ratio, path_point, 3, dark_blue))
    assert results["camera_cross_yellow"][1] > 0 == results["camera_cross_yellow"][0], results
    # The positive control for the capture test's shape predicate: the drawn
    # cross is one yellow blob of CROSS_BLOB pixels or more; the terrain
    # around the same point without it is not.
    results["camera_cross_blob"] = (largest_yellow_blob(around(plain, ratio, cross, 24)),
                                    largest_yellow_blob(around(drawn, ratio, cross, 24)))
    assert results["camera_cross_blob"][1] >= CROSS_BLOB > results["camera_cross_blob"][0], results
    assert results["camera_path_blue"][1] > 0 == results["camera_path_blue"][0], results

    # Look-through at frame 0: the terrain, not a white frame.
    assert c.set("look_through", True)
    QApplication.processEvents()
    through, _ = frame_image(window, view)
    results["look_through_white_fraction"] = round(float(white(through).mean()), 3)
    results["look_through_std"] = round(float(through.std()), 1)
    assert results["look_through_white_fraction"] < .5 and results["look_through_std"] > 4., results
    assert c.set("look_through", False)
    QApplication.processEvents()

    # The strip with 200 keys on the real window.
    panel = window.shell.right_panel
    panel.focus_details("cinematics"); QApplication.processEvents()
    strip = panel.controls["cinematics.keys"].key_strip
    assert strip.isVisible() and strip.width() > 100
    strip.set_keys(tuple(range(0, 600, 3)), TRACK_COLOURS[0])
    # Thread CPU of the paint, as Decision 18's other GUI budgets, after
    # STRIP_WARMUP untimed renders: the first render of the strip costs about
    # 30 ms (first use) and the second about 1.3 ms, and with five wall
    # samples that included them and the GIL waits on the renderer's
    # threads, the median swung from 0.6 to 2.9 ms over a 0.55 ms paint.
    rate = _cycles_per_ms()
    samples, walls = [], []
    for n in range(STRIP_WARMUP + STRIP_SAMPLES):
        image = QImage(strip.size(), QImage.Format.Format_RGB32)
        painter = QPainter(image)
        cycles, started = _thread_cycles(), perf_counter()
        strip.render(painter, QPoint())
        cpu, wall = (_thread_cycles() - cycles) / rate, (perf_counter() - started) * 1000
        painter.end()
        if n >= STRIP_WARMUP:
            samples.append(cpu)
            walls.append(wall)
    results["strip_repaint_ms_median"] = round(percentile(samples, .5), 2)
    results["strip_repaint_wall_ms_median"] = round(percentile(walls, .5), 2)
    results.setdefault("gates", {})["strip_repaint"] = results["strip_repaint_ms_median"] <= STRIP_REPAINT_MS
    assert results["gates"]["strip_repaint"], results
