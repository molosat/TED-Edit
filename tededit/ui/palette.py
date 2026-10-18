"""Window-owned command palette using the shared dispatcher in both shells."""
from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QFrame, QLabel, QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout

from .theme import apply_theme


class CommandPalette(QFrame):
    def __init__(self, window):
        super().__init__(window, Qt.WindowType.Popup | Qt.WindowType.NoDropShadowWindowHint)
        self.host = window
        self.setObjectName("commandPalette")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(self)
        self.query = QLineEdit(self)
        self.query.setObjectName("paletteQuery")
        self.query.setPlaceholderText("Search commands or textures…")
        self.results = QListWidget(self)
        self.results.setObjectName("paletteResults")
        self.reason = QLabel(self)
        self.reason.setObjectName("paletteReason")
        self.reason.setWordWrap(True)
        layout.addWidget(self.query)
        layout.addWidget(self.results)
        layout.addWidget(self.reason)
        self.query.textChanged.connect(self.refresh)
        self.query.installEventFilter(self)
        self.results.installEventFilter(self)
        self.results.itemActivated.connect(lambda item: self.run_entry(item.data(Qt.ItemDataRole.UserRole)))
        apply_theme(self)
        self.hide()

    def open(self):
        self.query.clear()
        self.reason.clear()
        self.refresh()
        width = min(600, max(300, self.host.width() - 80))
        self.resize(width, min(420, max(240, self.host.height() - 100)))
        centre = self.host.mapToGlobal(self.host.rect().center())
        self.move(centre.x() - self.width() // 2, centre.y() - self.height() // 2)
        self.show()
        self.raise_()
        self.activateWindow()
        self.query.setFocus(Qt.FocusReason.ShortcutFocusReason)
        return True

    def refresh(self, *_):
        self.results.clear()
        self.reason.clear()
        for entry in self.host.controllers.registry.search(self.query.text()):
            text = entry.label + (f"\n{entry.alias}" if entry.alias and entry.alias != entry.label else "")
            item = QListWidgetItem(text, self.results)
            item.setData(Qt.ItemDataRole.UserRole, entry)
        if self.results.count():
            self.results.setCurrentRow(0)

    def reason_text(self):
        return self.reason.text()

    def run_entry(self, entry):
        self.reason.clear()
        hub = self.host.controllers
        reports = []
        def capture(level, text):
            if level in ("warning", "error", "notice") and text:
                reports.append(text)
        controllers = tuple(hub.all())
        for controller in controllers:
            controller.status.connect(capture)
        try:
            if entry.kind == "texture":
                slot = next((choice for choice in hub.texture.choices("slot")
                             if str(choice.value) == entry.id), None)
                if slot is None or not slot.enabled:
                    self.reason.setText(slot.reason if slot else "This texture is no longer available")
                    return False
                # Check tool availability before changing even session selection.
                tool = next((choice for choice in hub.session_controller.choices("tool")
                             if choice.value == "Paint texture"), None)
                if tool is None or not tool.enabled:
                    self.reason.setText(tool.reason if tool and tool.reason else "Open an editable texture map")
                    return False
                success = hub.texture.set("slot", slot.value) and hub.session_controller.set("tool", "Paint texture")
            else:
                success = self.host.command_dispatcher.dispatch(entry.id, parent=self)
        except Exception as exc:
            from .. import kernel
            self.reason.setText(kernel.error_message(exc))
            return False
        finally:
            for controller in controllers:
                controller.status.disconnect(capture)
        if success is False or reports:
            self.reason.setText(reports[-1] if reports else "Command cancelled or unchanged")
            # A native file dialog can hide a Qt.Popup when it takes focus.
            # Cancellation/refusal restores the same query and selection.
            self.show()
            self.raise_()
            self.activateWindow()
            self.query.setFocus()
            return False
        self.hide()
        return True

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key == Qt.Key.Key_Escape:
                self.hide()
                return True
            if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                count = self.results.count()
                if count:
                    self.results.setCurrentRow((self.results.currentRow() + (1 if key == Qt.Key.Key_Down else -1)) % count)
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                item = self.results.currentItem()
                if item is not None:
                    self.run_entry(item.data(Qt.ItemDataRole.UserRole))
                return True
        return super().eventFilter(watched, event)
