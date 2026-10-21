"""Cinematic TGA capture (Phase 5 Decision 8: I9, K40, K41).

A ``CaptureJob`` renders one frame per idle turn through the view's
offscreen path (``capture_frame``: no Present, no device reset) for every
frame from the first to the last, advancing the session's playback frame so
markers and actors follow, and writes ``<name><frame:05d>.tga``. Before the
first frame it checks the folder is writable; after the first frame it warns
about a flat image without aborting; a failed frame stops the run with the
count written. Esc in the viewport or Stop cancels.
"""

from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal

from .tga import write_tga
from .ui.timers import call_later

FLAT_FRAME = "First frame is one flat colour"


def writable_folder(folder):
    """Create ``folder`` if needed and prove a file can be written there;
    the reason it cannot, else None."""
    folder = Path(folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".tededit-capture-probe"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as exc:
        return exc.strerror or str(exc)
    return None


def is_flat(rgba):
    rgba = np.asarray(rgba)
    return rgba.size == 0 or bool((rgba.reshape(-1, rgba.shape[-1]) == rgba.reshape(-1, rgba.shape[-1])[0]).all())


class CaptureJob(QObject):
    progress = Signal(int, int)   # frames written, frames in the run
    finished = Signal(str)        # the outcome, as the status reports it

    def __init__(self, controller, view, folder, name, width, height, first, last, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.view = view
        self.folder = Path(folder)
        self.name = str(name)
        self.width, self.height = int(width), int(height)
        self.first, self.last = int(first), int(last)
        self.frame = self.first
        self.written = 0
        self.active = False
        self.message = ""

    @property
    def total(self):
        return max(0, self.last - self.first + 1)

    def start(self):
        reason = writable_folder(self.folder)
        if reason is not None:
            self._finish(f"Cannot write to {self.folder}: {reason}")
            return False
        self.active = True
        self.frame, self.written = self.first, 0
        call_later(0, self, self._step)
        return True

    def cancel(self):
        if self.active:
            self._finish(f"Capture cancelled after {self.written} frames")

    def _step(self):
        if not self.active:
            return
        try:
            self.controller.set("frame", self.frame)            # markers and actors follow (Decision 8)
            rgba = self.view.capture_frame(self.width, self.height, self.controller.sample())
            write_tga(self.folder / f"{self.name}{self.frame:05d}.tga", rgba)
        except Exception as exc:
            self._finish(f"Wrote {self.written} frames, then {exc}")
            return
        self.written += 1
        if self.written == 1 and is_flat(rgba):
            self.controller.report("notice", FLAT_FRAME)
        self.progress.emit(self.written, self.total)
        if self.frame >= self.last:
            self._finish(f"Captured {self.written} frames to {self.folder}")
            return
        self.frame += 1
        call_later(0, self, self._step)

    def _finish(self, message):
        self.active = False
        self.message = message
        if self.controller.document is not None:
            self.controller.set("frame", self.first)              # back to the start of the run
        self.finished.emit(message)
