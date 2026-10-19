"""Shared Settings > Thumbnails page; manager choices always include kind."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QListWidget, QListWidgetItem,
                               QPushButton, QVBoxLayout, QWidget)
from .bindings import Links
from .theme import apply_theme


class ThumbnailSettingsPage(QWidget):
    def __init__(self, window, parent=None):
        super().__init__(parent)
        self.window, self.manager = window, window.thumbnail_manager
        self.links = Links()
        layout = QVBoxLayout(self)
        self.failures = QListWidget(self)
        self.failures.setSelectionMode(QAbstractItemView.ExtendedSelection)
        layout.addWidget(self.failures)
        buttons = QHBoxLayout()
        self.retry_selected_button = QPushButton("Retry selected", self)
        self.retry_all_button = QPushButton("Retry all", self)
        self.rebuild_button = QPushButton("Rebuild Thumbnails", self)
        for button in (self.retry_selected_button, self.retry_all_button, self.rebuild_button):
            buttons.addWidget(button)
        self.retry_selected_button.clicked.connect(self.retry_selected)
        self.retry_all_button.clicked.connect(self.retry_all)
        self.rebuild_button.clicked.connect(self.rebuild)
        layout.addLayout(buttons)
        self.links.connect(self.manager.card_ready, self.refresh)
        self.links.connect(self.manager.card_failed, self.refresh)
        self.links.connect(self.manager.progress, self.refresh)
        self.refresh()
        apply_theme(self)

    def refresh(self, *_):
        failures = self.manager.cache.failures()
        if failures == getattr(self, "_failures", None):
            return
        selected = {item.data(Qt.UserRole) for item in self.failures.selectedItems()}
        self._failures = failures
        self.failures.clear()
        for choice, reason in sorted(failures.items()):
            name, kind = choice
            item = QListWidgetItem(f"{name} · {kind} · {reason}", self.failures)
            item.setData(Qt.UserRole, choice)
            item.setToolTip(reason)
            item.setSelected(choice in selected)

    def retry_selected(self):
        self.manager.retry([item.data(Qt.UserRole) for item in self.failures.selectedItems()])

    def retry_all(self):
        return self.window.command_dispatcher.dispatch("thumbnails.retry_failed", parent=self)

    def rebuild(self):
        return self.window.command_dispatcher.dispatch("thumbnails.rebuild", parent=self)

    def release(self):
        self.links.release()
