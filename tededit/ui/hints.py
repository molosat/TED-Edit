"""Persistent veteran hints: only tool activation and settings enter this path."""
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from .theme import apply_theme


HINTS = {
    "Height": ("Looking for the Height pane? Brush settings are in this bar. Open Tool details for "
               "Height Map (Min, Max, Recompute, PNG). Search any command with Ctrl+K."),
    "Texture": ("Looking for the Texture pane? Choose Draw, Sample or Fill in this bar. Open Tool details "
                "for material fields and Material Set Load/Save. Search any command with Ctrl+K."),
    "Passability": ("Looking for the Passability pane? The passability class and brush settings are in this bar. "
                    "Open Tool details for more settings. Search any command with Ctrl+K."),
    "Water": ("Looking for the Water pane? Water settings are in this bar and in Tool details. "
              "Search any command with Ctrl+K."),
    "Objects": "Looking for the Object pane? Types are in the browser below; fields are in Selection; Shift+click places.",
    "Decals": "Looking for the Decal pane? Shift+click places, the picker is in Tool Details, and Delete removes the selection.",
    "Tracks": "Looking for the Tracks pane? Ctrl+Shift+click starts a track and Shift+click adds points; Finish and Cancel are in the bar.",
    "AI Zones": "Looking for the AI Data pane? Brush and mode are in the bar; zones, hints and generation are in Tool Details. Shift+drag paints, Shift+middle-drag erases, Ctrl+click creates or moves a centre.",
    "Cinematics": "Looking for the Cinematic pane? Tracks, keys and the timeline are in Tool Details; replay events are under Replay Events.",
    "Environment": "Looking for the Scene pane? Environments are in the bar; every field group is in Tool Details.",
}


class HintBook:
    def __init__(self, settings):
        self.settings = settings

    def should_show(self, tool: str) -> bool:
        return (self.settings.value(f"hints/{tool}/count", 0, type=int) < 3
                and not self.settings.value(f"hints/{tool}/dismissed", False, type=bool))

    def shown(self, tool):
        key = f"hints/{tool}/count"
        self.settings.setValue(key, self.settings.value(key, 0, type=int) + 1)

    def dismiss(self, tool):
        self.settings.setValue(f"hints/{tool}/dismissed", True)

    def reset(self):
        self.settings.remove("hints")


HINT_MESSAGE_WIDTH = 380   # px a placed hint's message keeps when the view has room


class HintBubble(QFrame):
    def __init__(self, book, parent=None):
        super().__init__(parent, Qt.WindowType.ToolTip | Qt.WindowType.NoDropShadowWindowHint)
        self.book = book
        self.tool = ""
        # Where the bubble opens: a callable of the bubble's size (None before
        # it is sized) returning (global top-left, the widest it may be), or
        # None for under its parent's left edge.
        self.placement = None
        self.setObjectName("veteranHint")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setMaximumWidth(520)
        layout = QVBoxLayout(self)
        self.message = QLabel(self)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        buttons = QHBoxLayout()
        self.got_it = QPushButton("Got it", self)
        self.got_it.setObjectName("hintGotIt")
        self.dont_show_again = QPushButton("Don't show again", self)
        self.dont_show_again.setObjectName("hintDismiss")
        buttons.addWidget(self.got_it)
        buttons.addWidget(self.dont_show_again)
        layout.addLayout(buttons)
        self.got_it.clicked.connect(self.close_hint)
        self.dont_show_again.clicked.connect(self._dismiss)
        apply_theme(self)
        self.hide()

    def activate(self, tool):
        self.close_hint()
        if tool not in HINTS or not self.book.should_show(tool):
            return False
        self.tool = tool
        self.message.setText(HINTS[tool])
        self.book.shown(tool)
        place = self.placement(None) if self.placement is not None else None
        if place is not None:
            widest = max(200, min(520, place[1]))
            self.setMaximumWidth(widest)
            # Word wrap alone shrinks the label to its narrowest wrap; keep the
            # message readable when the view leaves room for it.
            self.message.setMinimumWidth(min(HINT_MESSAGE_WIDTH, widest - 24))
        self.adjustSize()
        anchor = self.parentWidget()
        if place is not None:
            self.move(self.placement(self.size())[0])
        elif anchor is not None:
            self.move(anchor.mapToGlobal(QPoint(12, anchor.height() + 4)))
        self.show()
        self.raise_()
        return True

    def close_hint(self):
        self.hide()

    def _dismiss(self):
        if self.tool:
            self.book.dismiss(self.tool)
        self.close_hint()

    def reset(self):
        self.book.reset()
        self.close_hint()
