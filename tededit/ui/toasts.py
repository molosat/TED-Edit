"""Shell-owned transient status messages. Parking clears pending expiry."""
from time import monotonic

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout

from .theme import apply_theme


class ToastHost(QFrame):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("toastHost")
        self.active = False
        self._entries = []
        self._labels = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)
        self.expiry = QTimer(self)
        self.expiry.setSingleShot(True)
        self.expiry.timeout.connect(self._expire)
        apply_theme(self)
        self.hide()

    @property
    def messages(self):
        return tuple(text for _, text in self._entries)

    def set_active(self, active):
        self.active = active
        self.setEnabled(active)
        if not active:
            self.expiry.stop()
            self._entries.clear()
            self._sync()

    def show_status(self, level, text):
        if not self.active or level not in ("warning", "error"):
            return
        self._entries = (self._entries + [(monotonic() + 4, str(text))])[-3:]
        self._sync()

    def _expire(self):
        now = monotonic()
        self._entries = [(until, text) for until, text in self._entries if until > now]
        self._sync()

    def _sync(self):
        for label in self._labels:
            self.layout().removeWidget(label)
            label.deleteLater()
        self._labels = []
        for _, text in self._entries:
            label = QLabel(text, self)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            label.setMaximumWidth(380)
            self.layout().addWidget(label)
            self._labels.append(label)
            apply_theme(label)
        self.setVisible(self.active and bool(self._entries))
        if self._entries:
            self.expiry.start(max(1, round((self._entries[0][0] - monotonic()) * 1000)))
        self.adjustSize()
        self.changed.emit()
