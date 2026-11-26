"""The real-input stroke gates' recorder and records (tests/test_native_strokes.py): the
GUI-thread time of each mouse move and of the frames that follow it. Kept out of the
native file because native files define no classes (tools/run_natives.py's source check)."""

from collections.abc import Callable
from time import perf_counter
from typing import Any, TypedDict

from PySide6.QtCore import QEvent

MILLISECONDS_PER_SECOND = 1000.0


class MoveFrameRecorder:
    """Times, on the GUI thread, every ViewportInput.move (a mouse move over the 3D
    view) and every frame: the window's UpdateRequest (Qt's repaint and composition,
    which for the OpenGL view includes its paintGL) and, for Direct3D 9, D3DView.render
    (the native child window presents on its own timer). A move's cost is its own
    handling plus the frames that start before the next move. Only outermost spans
    count, so a frame run inside a move is not counted twice. It also keeps the longest
    run of D3DView.render frames between two moves: frames that no input changed."""

    def __init__(self) -> None:
        self.is_recording: bool = False
        self._depth: int = 0
        self.move_costs_ms: list[float] = []   # one entry per move: the move plus its frames
        self.longest_view_frame_run_without_move: int = 0
        self._view_frames_since_move: int = 0

    def reset(self) -> None:
        self.move_costs_ms = []
        self.longest_view_frame_run_without_move = 0
        self._view_frames_since_move = 0

    def wrap_move(self, original: Callable[..., Any]) -> Callable[..., Any]:
        def timed_move(*args: Any) -> Any:
            return self._timed(original, args, is_move=True, is_view_frame=False)
        return timed_move

    def wrap_frame(self, original: Callable[..., Any]) -> Callable[..., Any]:
        def timed_frame(*args: Any) -> Any:
            return self._timed(original, args, is_move=False, is_view_frame=True)
        return timed_frame

    def wrap_window_event(self, original: Callable[..., Any]) -> Callable[..., Any]:
        def timed_event(window: Any, event: QEvent) -> Any:
            if event.type() != QEvent.Type.UpdateRequest:
                return original(window, event)
            return self._timed(original, (window, event), is_move=False, is_view_frame=False)
        return timed_event

    def _timed(self, original: Callable[..., Any], args: tuple[Any, ...], is_move: bool,
               is_view_frame: bool) -> Any:
        if not self.is_recording or self._depth:
            return original(*args)
        self._depth += 1
        started: float = perf_counter()
        try:
            return original(*args)
        finally:
            self._depth -= 1
            elapsed_ms: float = (perf_counter() - started) * MILLISECONDS_PER_SECOND
            if is_move:
                self.move_costs_ms.append(elapsed_ms)
                # A run counts only once a move closes it: the frames after the last
                # move, the release's settle, are not starved input.
                self.longest_view_frame_run_without_move = max(self.longest_view_frame_run_without_move,
                                                               self._view_frames_since_move)
                self._view_frames_since_move = 0
            elif self.move_costs_ms:
                # A frame before the stroke's first move belongs to no move.
                self.move_costs_ms[-1] += elapsed_ms
                self._view_frames_since_move += int(is_view_frame)


class StrokeRun(TypedDict):
    drag_ms: float                  # press to release, the cursor steps only
    pace_ratio: float               # drag_ms over the planned duration
    moves: int
    move_share_ratio: float         # moves over the drag's cursor steps, approach included
    longest_view_frame_run_without_move: int
    move_and_frame_median_ms: float
    move_and_frame_p90_ms: float
