"""Freeze and thaw the moving parts of a real editor window so stills taken while frozen
are bit-identical: the 3D scene clock, the render readout, the thumbnail progress pill,
the cursor's hover, tooltips, toasts and the transient status message. The recipe is the
M0 spikes' (docs/testing/journeys-spikes.md, "Deterministic stills"). It composes no still
and checks no foreground.

The undo steps of a frozen window live in _frozen_scenes (module state, test-side only)
between freeze_scene and thaw_scene; frozen_scene() pairs the two in a with-block."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager

from PySide6.QtCore import QPoint, QRect
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QToolTip, QWidget

from tededit.ui import d3d_view
from tededit.ui.main_window import MainWindow

from .real_input import place_cursor

# Scene time shown while frozen: the view's clock plus this. The spikes froze at 5 s.
SCENE_CLOCK_OFFSET_SECONDS = 5.0
# The cursor parks this far inside the bottom-right corner of the window's screen.
CURSOR_PARK_MARGIN_PX = 10

_frozen_scenes: dict[int, ExitStack] = {}


def freeze_scene(window: MainWindow) -> None:
    """Stop every source of change in ``window``'s picture. If a step fails, the steps
    already taken are undone before the error propagates, so nothing stays frozen."""
    if id(window) in _frozen_scenes:
        raise RuntimeError("the scene is already frozen")
    with ExitStack() as undo_steps:
        _pin_scene_clock(window, undo_steps)
        _show_draw_count_only(window, undo_steps)
        _silence_thumbnail_progress(window, undo_steps)
        _park_cursor_off_window(window, undo_steps)
        _hide_tooltip_and_toasts(window, undo_steps)
        _clear_status_message(window)
        _frozen_scenes[id(window)] = undo_steps.pop_all()


def thaw_scene(window: MainWindow) -> None:
    """Undo freeze_scene, latest step first. Every undo step runs even if one fails."""
    undo_steps: ExitStack | None = _frozen_scenes.pop(id(window), None)
    if undo_steps is None:
        raise RuntimeError("the scene is not frozen")
    undo_steps.close()


@contextmanager
def frozen_scene(window: MainWindow) -> Iterator[None]:
    freeze_scene(window)
    try:
        yield
    finally:
        thaw_scene(window)


def _pin_scene_clock(window: MainWindow, undo_steps: ExitStack) -> None:
    # The 3D view reads scene time as d3d_view.monotonic() - view._clock (water and cloud
    # scroll, particles). Pinning it freezes the live frames too, not just the stills.
    view: QWidget | None = window.terrain_view
    view_clock_seconds: float | None = getattr(view, "_clock", None)
    if view_clock_seconds is None:
        return  # no Direct3D 9 view (the 2D map or OpenGL): nothing reads this clock
    original_clock: Callable[[], float] = d3d_view.monotonic
    pinned_seconds: float = view_clock_seconds + SCENE_CLOCK_OFFSET_SECONDS
    d3d_view.monotonic = lambda: pinned_seconds
    undo_steps.callback(setattr, d3d_view, "monotonic", original_clock)


def _show_draw_count_only(window: MainWindow, undo_steps: ExitStack) -> None:
    # The readout's "N draws · X ms" changes at every poll; the draw count alone holds still.
    if not window.render_stats_timer.isActive():
        return
    window.render_stats_timer.stop()
    undo_steps.callback(_restart_render_readout, window)
    frame_stats: Callable[[], tuple[float, float]] | None = getattr(window.terrain_view, "frame_stats", None)
    if frame_stats is None:
        window._show_render_stats("")  # as _poll_render_stats does for a view without statistics
        return
    draw_count, _frame_ms = frame_stats()
    window._show_render_stats(f"{int(draw_count)} draws")


def _restart_render_readout(window: MainWindow) -> None:
    window.render_stats_timer.start()
    window._poll_render_stats()


def _silence_thumbnail_progress(window: MainWindow, undo_steps: ExitStack) -> None:
    # Hiding the pill alone is not enough: the next progress signal shows it again.
    was_blocked: bool = window.thumbnail_manager.blockSignals(True)
    undo_steps.callback(window.thumbnail_manager.blockSignals, was_blocked)
    # Legacy has no pill; it shows thumbnail progress in its status bar instead.
    pill: QWidget | None = getattr(window.shell, "thumbnail_pill", None)
    if pill is not None:
        pill.hide()
    # The pill is not shown again on thaw: its next progress update decides (a finished
    # run would otherwise bring back a stale count).


def _park_cursor_off_window(window: MainWindow, undo_steps: ExitStack) -> None:
    screen_rect: QRect = window.screen().geometry()
    park_point: QPoint = screen_rect.bottomRight() - QPoint(CURSOR_PARK_MARGIN_PX, CURSOR_PARK_MARGIN_PX)
    if window.frameGeometry().contains(park_point):
        raise RuntimeError(f"the window covers the cursor park point {park_point}")
    undo_steps.callback(place_cursor, QCursor.pos())
    place_cursor(park_point)


def _hide_tooltip_and_toasts(window: MainWindow, undo_steps: ExitStack) -> None:
    QToolTip.hideText()
    toasts: QWidget | None = getattr(window.shell, "toasts", None)
    if toasts is None or not toasts.isVisible():
        return
    toasts.hide()
    undo_steps.callback(toasts.show)


def _clear_status_message(window: MainWindow) -> None:
    # Transient messages differ from run to run (Save's backup timestamp). Nothing is put
    # back: the next message shows as usual. The runner reads visible_text before freezing,
    # so the message is still scanned and available to proofs.
    window.statusBar().clearMessage()
