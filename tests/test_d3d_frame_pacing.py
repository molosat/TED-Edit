"""Frame pacing of the D3D9 view, with a fake renderer and clock (no GPU, offscreen)."""

from time import perf_counter

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer
from PySide6.QtGui import QMouseEvent

from tededit.ui import d3d_view
from tededit.ui.d3d_view import (IDLE_PERIOD, INPUT_GAP_MS, INPUT_GAP_S, INTERACTION_HOLD, INTERACTIVE_PERIOD,
                                 MAX_FRAME_ESTIMATE, MAX_IDLE_GAP, D3DTerrainView, frame_gap)
from test_d3d_view_lifecycle import FakeRenderer, fake, view  # noqa: F401
from test_ui_smoke import app  # noqa: F401  (sets QT_QPA_PLATFORM=offscreen)


class Clock:
    def __init__(self):
        self.now = perf_counter()

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(d3d_view, "perf_counter", clock)
    return clock


def costly(view, clock, cost):
    """Each frame's scene work takes ``cost`` seconds of the fake clock."""
    def before_render(renderer):
        clock.now += cost
    view.before_render = before_render


def test_frame_gap_caps_idle_frames_and_leaves_idle_time():
    # Interactive: a frame every 16 ms, and the input gap after a frame that costs more.
    assert frame_gap(.005, True) == pytest.approx(INTERACTIVE_PERIOD - .005)
    assert frame_gap(.028, True) == pytest.approx(INPUT_GAP_S)
    # Idle: at most 30 fps, and half a costly frame's cost stays idle.
    assert frame_gap(.005, False) == pytest.approx(IDLE_PERIOD - .005)
    assert frame_gap(.028, False) == pytest.approx(.014)
    # A long frame (a map's first uploads) waits no more than MAX_IDLE_GAP.
    assert frame_gap(1., False) == MAX_IDLE_GAP


def test_idle_frames_wait_out_the_gap(view, clock):
    costly(view, clock, .028)
    view._interactive_until = 0.
    view.render()
    assert view._timer.isSingleShot() and view._timer.isActive()
    assert view._timer.interval() == 14
    assert view.next_frame_due() == pytest.approx(view._frame_start + .028 + .014)


def repeating_16_ms(timer):
    return timer.isActive() and not timer.isSingleShot() and timer.interval() == 16


def waiting_out_the_input_gap(timer: QTimer) -> bool:
    return timer.isActive() and timer.isSingleShot() and timer.interval() == INPUT_GAP_MS


def test_frame_requests_and_input_run_at_the_interactive_rate(view, clock, app):
    costly(view, clock, .028)
    view._interactive_until = 0.
    view.render()
    assert not view.interactive and view._timer.isSingleShot() and view._timer.interval() == 14
    view.request_frame()      # a camera move brings the pending idle frame forward to the input gap
    assert view.interactive and waiting_out_the_input_gap(view._timer)
    # A 28 ms frame overran the period: the next one waits the input gap, so a
    # timer tick already due cannot keep mouse moves out of the event loop.
    view.render()
    assert waiting_out_the_input_gap(view._timer)
    view.request_frame()
    assert waiting_out_the_input_gap(view._timer)
    view.render()
    assert waiting_out_the_input_gap(view._timer)
    assert view.next_frame_due() == pytest.approx(view._frame_start + .028 + INPUT_GAP_S)
    clock.now += INTERACTION_HOLD
    view.render()
    assert not view.interactive and view._timer.isSingleShot() and view._timer.interval() == 14
    position = QPointF(20, 20)
    app.sendEvent(view, QMouseEvent(QEvent.Type.MouseMove, position, view.mapToGlobal(position),
                                    Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
                                    Qt.KeyboardModifier.NoModifier))
    assert view.interactive and waiting_out_the_input_gap(view._timer)


def test_a_request_during_a_costly_frame_runs_the_next_one_after_the_input_gap(view, clock):
    view._interactive_until = 0.
    view._timer.stop()        # as inside the single-shot's timeout

    def before_render(renderer):
        clock.now += .028
        view.request_frame()  # a signal handler moves the camera mid-frame
    view.before_render = before_render
    view.render()
    assert waiting_out_the_input_gap(view._timer)
    view.render()
    assert waiting_out_the_input_gap(view._timer)


def test_a_held_gesture_stays_interactive(view, clock, monkeypatch):
    costly(view, clock, .028)
    view._interactive_until = 0.
    monkeypatch.setattr(view.input, "active", lambda: True)
    assert view.interactive
    for _ in range(3):
        view.render()
        assert waiting_out_the_input_gap(view._timer)
    clock.now += 5.           # no input events while the button is held still
    view.render()
    assert waiting_out_the_input_gap(view._timer)


def test_cheap_interactive_frames_keep_a_16_ms_period(view, clock):
    costly(view, clock, .004)
    view.request_frame()
    view.render()
    assert repeating_16_ms(view._timer)
    assert view.next_frame_due() == pytest.approx(view._frame_start + INTERACTIVE_PERIOD)


def test_a_cheap_frame_after_costly_ones_returns_to_the_16_ms_period(view, clock):
    costly(view, clock, .028)
    view.request_frame()
    view.render()
    assert waiting_out_the_input_gap(view._timer)
    costly(view, clock, .004)
    view.render()             # the frame before it overran: no repeating timer yet
    view.render()
    assert repeating_16_ms(view._timer)
    costly(view, clock, .028)
    view.render()             # an overrun on the repeating timer drops it for the gap
    assert waiting_out_the_input_gap(view._timer)


def test_a_restarted_renderer_never_repeats_at_0_ms(view, clock):
    view.request_frame()
    view.render()
    assert repeating_16_ms(view._timer)
    view.hide()
    view.show()               # _start_renderer arms an immediate frame
    assert view._timer.isSingleShot() and view._timer.interval() == 0


def test_a_request_while_hidden_is_interactive_when_shown(view, clock):
    costly(view, clock, .028)
    view.hide()
    view.request_frame()
    assert not view._timer.isActive()
    view.show()
    view.render()
    assert waiting_out_the_input_gap(view._timer)


def test_frame_requests_wait_for_a_shown_unsuspended_view(view, clock):
    view.suspend_rendering()
    view.request_frame()
    assert not view._timer.isActive()
    view.resume_rendering()
    assert view._timer.isActive()
    view.hide()
    view.request_frame()
    assert not view._timer.isActive()


def test_particle_worker_gets_the_frames_idle_time(app, fake, clock):
    terrain = D3DTerrainView()
    try:
        terrain.resize(200, 150)
        terrain.show()
        app.processEvents()

        class Particles:
            deadline = None
            def frame_begin(self): pass
            def frame_end(self, next_frame): Particles.deadline = next_frame
            def close(self): pass

        terrain._particles = Particles()
        terrain._interactive_until = 0.
        terrain._frame_cost = .028
        start = clock.now
        terrain._sync_frame(terrain.renderer)
        assert Particles.deadline == pytest.approx(start + .028 + .014)
        # A frame that rebuilt the device does not stretch the next window.
        terrain._frame_cost = 2.
        start = clock.now
        terrain._sync_frame(terrain.renderer)
        assert Particles.deadline == pytest.approx(start + MAX_FRAME_ESTIMATE + MAX_IDLE_GAP)
        terrain._particles = None
    finally:
        terrain.cleanup()
        terrain.close()
        terrain.deleteLater()
        app.processEvents()
