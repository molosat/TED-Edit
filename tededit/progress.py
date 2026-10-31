"""Progress and cancel for a background generator job (Phase 8 X10), Qt-free.

The worker calls ``step()`` once per iteration (or per rule); the GUI thread
reads ``done`` and ``total`` to draw the bar and calls ``cancel()``. Nothing
else reads the cancel event."""

from __future__ import annotations

import threading
import time


class Cancelled(Exception):
    """Raised on the worker when the job was cancelled; it returns nothing."""


class Progress:
    def __init__(self, total: int):
        self.event = threading.Event()
        self.done = 0
        self.total = total

    def cancel(self) -> None:
        self.event.set()

    def cancelled(self) -> bool:
        return self.event.is_set()

    def step(self) -> None:
        """Raise ``Cancelled`` when cancelled, else count one step and yield
        the GIL so the GUI thread runs once per iteration."""
        if self.event.is_set():
            raise Cancelled()
        self.done += 1
        time.sleep(0)
