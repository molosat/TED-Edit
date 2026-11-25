"""Real Windows input for journeys: SendInput clicks, keys and Unicode text, and a cursor
that travels on an eased path with a slight overshoot, as a person's hand does. Between
input events it runs the Qt event loop (QTimer-driven, never QTest.qWait), so the editor
keeps painting. Windows only. It decides nothing about targets (controls.py does)."""

from __future__ import annotations

import ctypes
import math
from ctypes import wintypes
from itertools import pairwise
from time import perf_counter

from PySide6.QtCore import QEasingCurve, QEventLoop, QPoint, QPointF, QTimer
from PySide6.QtGui import QCursor, QGuiApplication, QScreen
from PySide6.QtWidgets import QWidget

CURSOR_MOVE_MS = 450
# One cursor position per step of the eased path.
CURSOR_STEP_MS = 15
# OutBack easing; 0.6 overshoots the target by about 3% of the move before settling.
CURSOR_OVERSHOOT_AMOUNT = 0.6
CLICK_HOLD_MS = 60
CLICK_SETTLE_MS = 120
KEY_INTERVAL_MS = 30
FOREGROUND_SETTLE_MS = 200
MILLISECONDS_PER_SECOND = 1000.0

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

VK_MENU = 0x12
VK_ESCAPE = 0x1B
VK_F1 = 0x70
FUNCTION_KEY_COUNT = 12
MODIFIER_KEYS: dict[str, int] = {"ctrl": 0x11, "shift": 0x10, "alt": VK_MENU, "meta": 0x5B}
# Windows tells these keys from their numeric-keypad twins only by the extended flag.
EXTENDED_NAMED_KEYS: dict[str, int] = {
    "delete": 0x2E, "del": 0x2E, "insert": 0x2D, "home": 0x24, "end": 0x23,
    "pageup": 0x21, "pagedown": 0x22, "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
}
NAMED_KEYS: dict[str, int] = {
    "esc": VK_ESCAPE, "escape": VK_ESCAPE, "enter": 0x0D, "return": 0x0D, "tab": 0x09, "space": 0x20,
    "backspace": 0x08, **EXTENDED_NAMED_KEYS,
    # The brush size keys; these virtual keys are [ and ] on the US layout the journeys machine uses.
    "[": 0xDB, "]": 0xDD,
    **{f"f{number}": VK_F1 + number - 1 for number in range(1, FUNCTION_KEY_COUNT + 1)},
}
EXTENDED_KEYS: frozenset[int] = frozenset(EXTENDED_NAMED_KEYS.values())


class ForegroundRefused(OSError):
    """Windows would not make the editor the foreground window: an environment failure
    (another window holds the foreground lock), not an editor failure."""


# Declared here rather than through ctypes.windll.user32.GetForegroundWindow, whose default
# int return type turns a handle with the high bit set negative; a shared restype change
# would also alter that function for every other caller in the process.
_get_foreground_window = ctypes.WINFUNCTYPE(wintypes.HWND)(("GetForegroundWindow", ctypes.windll.user32))


class _MouseInput(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _KeyboardInput(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _InputUnion(ctypes.Union):
    # Windows' union also holds HARDWAREINPUT, which is smaller than MOUSEINPUT.
    _fields_ = [("mi", _MouseInput), ("ki", _KeyboardInput)]


class _Input(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _InputUnion)]


def run_events_for(duration_ms: int) -> None:
    """Let the event loop run for ``duration_ms``: Qt handles the input sent so far."""
    loop = QEventLoop()
    QTimer.singleShot(duration_ms, loop.quit)
    loop.exec()


def _send(inputs: list[_Input]) -> None:
    array = (_Input * len(inputs))(*inputs)
    sent: int = ctypes.windll.user32.SendInput(len(inputs), array, ctypes.sizeof(_Input))
    if sent != len(inputs):
        raise OSError(f"SendInput delivered {sent} of {len(inputs)} events (error {ctypes.GetLastError()})")


def _mouse_button(flags: int) -> _Input:
    event = _Input(type=INPUT_MOUSE)
    event.u.mi = _MouseInput(0, 0, 0, flags, 0, 0)
    return event


def _key(virtual_key: int, is_release: bool) -> _Input:
    flags: int = KEYEVENTF_KEYUP if is_release else 0
    if virtual_key in EXTENDED_KEYS:
        flags |= KEYEVENTF_EXTENDEDKEY
    event = _Input(type=INPUT_KEYBOARD)
    event.u.ki = _KeyboardInput(virtual_key, 0, flags, 0, 0)
    return event


def _unicode_unit(code_unit: int, is_release: bool) -> _Input:
    flags: int = KEYEVENTF_UNICODE | (KEYEVENTF_KEYUP if is_release else 0)
    event = _Input(type=INPUT_KEYBOARD)
    event.u.ki = _KeyboardInput(0, code_unit, flags, 0, 0)
    return event


def _screen_at(point: QPoint) -> QScreen:
    screen: QScreen | None = QGuiApplication.screenAt(point)
    if screen is None:
        raise ValueError(f"{point} is on no screen")
    return screen


def place_cursor(target: QPoint) -> None:
    """Put the cursor at ``target`` (Qt global, logical pixels) at once. Assumes one screen
    (or screens of equal scale): Qt's logical coordinates times the screen's
    devicePixelRatio are physical pixels only there; on a secondary screen with another
    scale the result is off. The journeys machine has one display at 100%."""
    ratio: float = _screen_at(target).devicePixelRatio()
    if not ctypes.windll.user32.SetCursorPos(round(target.x() * ratio), round(target.y() * ratio)):
        raise OSError(f"SetCursorPos({target}) failed (error {ctypes.GetLastError()})")


def move_cursor(target: QPoint, duration_ms: int) -> None:
    start = QPointF(QCursor.pos())
    end = QPointF(target)
    easing = QEasingCurve(QEasingCurve.Type.OutBack)
    easing.setOvershoot(CURSOR_OVERSHOOT_AMOUNT)
    step_count: int = max(1, duration_ms // CURSOR_STEP_MS)
    for step in range(1, step_count + 1):
        progress: float = easing.valueForProgress(step / step_count)
        place_cursor((start + (end - start) * progress).toPoint())
        run_events_for(CURSOR_STEP_MS)
    place_cursor(target)


def click(target: QPoint) -> None:
    move_cursor(target, CURSOR_MOVE_MS)
    _send([_mouse_button(MOUSEEVENTF_LEFTDOWN)])
    run_events_for(CLICK_HOLD_MS)
    _send([_mouse_button(MOUSEEVENTF_LEFTUP)])
    run_events_for(CLICK_SETTLE_MS)


def drag(points: list[QPoint], duration_ms: int) -> float:
    """Press at the first point, pass through the rest over ``duration_ms`` at an even
    speed along the polyline, release at the last. Returns how long the cursor steps
    took (ms): ``duration_ms`` when the GUI thread keeps up, more when handling a step
    delays the next one, since each step waits on a timer the same event loop serves."""
    if len(points) < 2:
        raise ValueError("a drag needs at least two points")
    move_cursor(points[0], CURSOR_MOVE_MS)
    _send([_mouse_button(MOUSEEVENTF_LEFTDOWN)])
    run_events_for(CLICK_HOLD_MS)
    step_count: int = max(1, duration_ms // CURSOR_STEP_MS)
    started_seconds: float = perf_counter()
    for step in range(1, step_count + 1):
        place_cursor(_point_along(points, step / step_count))
        run_events_for(CURSOR_STEP_MS)
    steps_ms: float = (perf_counter() - started_seconds) * MILLISECONDS_PER_SECOND
    _send([_mouse_button(MOUSEEVENTF_LEFTUP)])
    run_events_for(CLICK_SETTLE_MS)
    return steps_ms


def _point_along(points: list[QPoint], fraction: float) -> QPoint:
    """The point ``fraction`` (0-1) of the way along the polyline, by length."""
    lengths: list[float] = [math.hypot(end.x() - start.x(), end.y() - start.y()) for start, end in pairwise(points)]
    remaining: float = fraction * sum(lengths)
    for (start, end), length in zip(pairwise(points), lengths):
        if remaining <= length and length > 0:
            return (QPointF(start) + QPointF(end - start) * (remaining / length)).toPoint()
        remaining -= length
    return points[-1]


def parse_key_chord(sequence: str) -> tuple[list[int], int]:
    """``"Ctrl+Shift+L"`` as (modifier virtual keys, main virtual key)."""
    parts: list[str] = [part.strip().lower() for part in sequence.split("+")]
    modifiers: list[int] = []
    for part in parts[:-1]:
        if part not in MODIFIER_KEYS:
            raise ValueError(f"{sequence!r}: unknown modifier {part!r}")
        modifiers.append(MODIFIER_KEYS[part])
    main: str = parts[-1]
    if main in NAMED_KEYS:
        return modifiers, NAMED_KEYS[main]
    if len(main) == 1 and main.isascii() and main.isalnum():
        # Letter and digit virtual keys equal their upper-case ASCII codes.
        return modifiers, ord(main.upper())
    raise ValueError(f"{sequence!r}: unknown key {main!r}")


def press_keys(sequence: str) -> None:
    modifiers, main = parse_key_chord(sequence)
    presses: list[_Input] = [_key(key, False) for key in modifiers] + [_key(main, False)]
    releases: list[_Input] = [_key(main, True)] + [_key(key, True) for key in reversed(modifiers)]
    _send(presses)
    run_events_for(KEY_INTERVAL_MS)
    _send(releases)
    run_events_for(KEY_INTERVAL_MS)


def type_text(text: str) -> None:
    """Type ``text`` as Unicode key events, one character at a time."""
    encoded: bytes = text.encode("utf-16-le")
    code_units: list[int] = [int.from_bytes(encoded[index:index + 2], "little") for index in range(0, len(encoded), 2)]
    for code_unit in code_units:
        _send([_unicode_unit(code_unit, False), _unicode_unit(code_unit, True)])
        run_events_for(KEY_INTERVAL_MS)


def foreground_window_handle() -> int:
    return _get_foreground_window() or 0


def bring_window_to_foreground(window: QWidget) -> None:
    """Make ``window`` the foreground window with the keyboard out of menu-bar mode, or
    raise ForegroundRefused. The Alt tap only unlocks SetForegroundWindow: Windows lets a
    process take the foreground right after it sent input. The tap's key-up may still be
    delivered after the switch, putting the editor's menu bar in keyboard mode (the M0
    spikes saw focusWidget() become the QMenuBar), so an Esc follows, sent only once the
    editor is confirmed foreground so it never reaches another application."""
    hwnd: int = int(window.winId())
    _send([_key(VK_MENU, False), _key(VK_MENU, True)])
    if not ctypes.windll.user32.SetForegroundWindow(ctypes.c_void_p(hwnd)):
        raise ForegroundRefused("SetForegroundWindow refused the editor window")
    run_events_for(FOREGROUND_SETTLE_MS)
    if foreground_window_handle() != hwnd:
        raise ForegroundRefused("another window is in the foreground after SetForegroundWindow")
    _send([_key(VK_ESCAPE, False), _key(VK_ESCAPE, True)])
    run_events_for(FOREGROUND_SETTLE_MS)
