"""Small agent status readout; the window owns connection state and Stop."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

INDICATOR_HEIGHT_PX = 18

if TYPE_CHECKING:
    from .main_window import MainWindow


class AgentIndicator(QWidget):
    def __init__(self, window: MainWindow, parent: QWidget) -> None:
        super().__init__(parent)
        self.window: MainWindow = window
        self.setObjectName("agentIndicator")
        # Status controls must not grow the row when connection state changes;
        # use a height that also fits Legacy's shorter status bar.
        self.setFixedHeight(INDICATOR_HEIGHT_PX)
        self.label: QLabel = QLabel(self)
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.stop_button: QPushButton = QPushButton("Stop agent", self)
        self.stop_button.setFixedHeight(INDICATOR_HEIGHT_PX)
        # Modern's QSS drops this button's vertical padding by name (a widget sheet would bypass the theme roots).
        self.stop_button.setObjectName("agentStopButton")
        layout: QHBoxLayout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.label)
        layout.addWidget(self.stop_button)
        self.stop_button.clicked.connect(self._on_stop_button_clicked)
        self.refresh()

    def _on_stop_button_clicked(self) -> None:
        self.window.stop_agent()

    def refresh(self) -> None:
        self.label.setText(f"Agent: {self.window._agent_tool_title}" if self.window._agent_tool_title else "Agent connected")
        self.setVisible(self.window._agent_connected)
