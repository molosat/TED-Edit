"""The parked-shell idle gate's records (tests/test_native_ui_modern.py):
an event counter for the parked shell's widgets and one measurement's result.
Kept out of the native file because native files define no classes
(tools/run_natives.py's source check)."""

from typing import TypedDict

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QWidget


class ParkedChurnCounter(QObject):
    """An application event filter counting Show, Hide and LayoutRequest
    events on the given widgets. At idle none of them should get any."""

    CHURN_EVENTS = (QEvent.Type.Show, QEvent.Type.Hide, QEvent.Type.LayoutRequest)

    def __init__(self, watched: set[QWidget]) -> None:
        super().__init__()
        self.watched: set[QWidget] = watched
        self.counts: dict[str, int] = {}

    def eventFilter(self, receiver: QObject, event: QEvent) -> bool:
        if event.type() in self.CHURN_EVENTS and receiver in self.watched:
            key: str = f"{event.type().name}:{type(receiver).__name__}"
            self.counts[key] = self.counts.get(key, 0) + 1
        return False


class IdleTurns(TypedDict):
    cpu_per_turn_ms: float
    wall_per_turn_ms: float
    parked_churn_events: dict[str, int]     # "Show:QTabBar" -> count
