"""Saving through the editor's native "Save map as" dialog: the PowerShell UI Automation driver
(save_as_dialog.ps1) answers the dialog from another process, and an in-process deadline closes
a dialog still open after it, so a failed driver never leaves the run blocked in the dialog's
message loop. It chooses no path and proves nothing; the journey does both."""

from __future__ import annotations

import ctypes
import os
import subprocess
from collections.abc import Callable
from ctypes import wintypes
from pathlib import Path

from PySide6.QtCore import QObject, QTimer

from .run_record import MS_PER_SECOND
from .steps import wait_until

SAVE_AS_DRIVER = Path(__file__).with_name("save_as_dialog.ps1")
POWERSHELL_COMMAND: tuple[str, ...] = ("powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File")
SAVE_DIALOG_TITLE = "Save map as"
DIALOG_CLASS_NAME = "#32770"
# The driver gives up first and closes the dialog itself; the deadline is the backstop.
DRIVER_TIMEOUT_SECONDS = 30
DIALOG_DEADLINE_SECONDS = 45
DRIVER_EXIT_TIMEOUT_SECONDS = 10
WM_CLOSE = 0x0010
# Longer than the dialog class name and title it is compared with.
WINDOW_TEXT_CHARS = 64

# Its own user32 handle: argtypes set here must not change the functions other modules call.
_user32 = ctypes.WinDLL("user32")
# EnumWindows calls this for each top-level window; returning False stops the walk.
WindowVisitor = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
_user32.EnumWindows.argtypes = (WindowVisitor, wintypes.LPARAM)
_user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
_user32.GetClassNameW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
_user32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
_user32.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class DialogDeadline(QObject):
    """Closes this process's "Save map as" dialog if it is still open when the timer fires.
    Qt timers fire inside a native modal loop, so this runs while the dialog blocks the step."""

    def __init__(self, timeout_seconds: float) -> None:
        super().__init__()
        self.has_fired: bool = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._on_timer_timeout)
        self._timer.start(round(timeout_seconds * MS_PER_SECOND))

    def stop(self) -> None:
        self._timer.stop()

    def _on_timer_timeout(self) -> None:
        dialog: int | None = find_own_save_dialog()
        if dialog is None:
            return  # the dialog closed meanwhile: nothing is blocked
        self.has_fired = True
        _user32.PostMessageW(dialog, WM_CLOSE, 0, 0)


def find_own_save_dialog() -> int | None:
    """The handle of this process's open "Save map as" dialog. Walks every top-level window:
    FindWindowW returns only the first match, which may be another editor's dialog."""
    found_dialogs: list[int] = []

    def visit(window_handle: int, _parameter: int) -> bool:
        if is_own_save_dialog(window_handle):
            found_dialogs.append(window_handle)
            return False
        return True

    _user32.EnumWindows(WindowVisitor(visit), 0)
    return found_dialogs[0] if found_dialogs else None


def is_own_save_dialog(window_handle: int) -> bool:
    owner_process_id = wintypes.DWORD()
    _user32.GetWindowThreadProcessId(window_handle, ctypes.byref(owner_process_id))
    if owner_process_id.value != os.getpid():
        return False
    class_name = ctypes.create_unicode_buffer(WINDOW_TEXT_CHARS)
    _user32.GetClassNameW(window_handle, class_name, WINDOW_TEXT_CHARS)
    title = ctypes.create_unicode_buffer(WINDOW_TEXT_CHARS)
    _user32.GetWindowTextW(window_handle, title, WINDOW_TEXT_CHARS)
    return class_name.value == DIALOG_CLASS_NAME and title.value == SAVE_DIALOG_TITLE


def save_through_native_dialog(open_dialog: Callable[[], None], file_path: Path) -> None:
    """Run ``open_dialog`` (the click that opens Save As) while the driver saves to ``file_path``.
    Raises if the driver failed or the deadline had to close the dialog."""
    # Started before the click: the dialog's own message loop blocks the click until it closes.
    driver = subprocess.Popen([*POWERSHELL_COMMAND, str(SAVE_AS_DRIVER), "-EditorProcessId", str(os.getpid()),
                               "-FilePath", str(file_path), "-TimeoutSeconds", str(DRIVER_TIMEOUT_SECONDS)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = DialogDeadline(DIALOG_DEADLINE_SECONDS)
    try:
        open_dialog()
    finally:
        deadline.stop()
    if not wait_until(lambda: driver.poll() is not None, DRIVER_EXIT_TIMEOUT_SECONDS):
        driver.kill()
    _output, errors = driver.communicate()
    if driver.returncode != 0:
        raise RuntimeError(f"the Save As driver exited {driver.returncode}: {errors.strip()}")
    if deadline.has_fired:
        raise TimeoutError(f"the Save As dialog was still open after {DIALOG_DEADLINE_SECONDS} s and was closed")
