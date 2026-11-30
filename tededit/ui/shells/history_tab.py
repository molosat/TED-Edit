"""Document-targeted undo cursor. All jumps pass through Session."""
from typing import TYPE_CHECKING

from PySide6.QtCore import QDynamicPropertyChangeEvent, QEvent, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QComboBox, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from ..theme.tokens import tokens

if TYPE_CHECKING:
    from ..bindings import Binder
    from ..main_window import MainWindow


class HistoryTab(QWidget):
    def __init__(self, window: "MainWindow", binder: "Binder", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.window, self.session = window, window.session
        self.scope = binder.scope(self)
        self.kind = self.session.target
        self._signature = None
        self._stale = False
        layout = QVBoxLayout(self)
        self.document_selector = QComboBox(self)
        self.entries = QListWidget(self)
        self.entries.setObjectName("modernHistoryEntries")
        self.document_selector.currentIndexChanged.connect(self.select_document)
        self.entries.itemClicked.connect(self.click_entry)
        self.entries.itemActivated.connect(self.click_entry)
        layout.addWidget(self.document_selector)
        layout.addWidget(self.entries)
        self.scope._links.connect(self.session.document_replaced, self.refresh_documents)
        self.scope._links.connect(self.session.document_edited, self.document_edited)
        self.scope._links.connect(self.session.history_changed, self.history_changed)
        self.scope._links.connect(self.session.target_changed, self.target_changed)
        # Phase 8 X8: the checkpoints list, built at the first checkpoint and
        # hidden while there is none (the tab's layout is unchanged until then).
        self.checkpoints = None
        self.scope._links.connect(window.controllers.checkpoints.changed, self.checkpoints_changed)
        self.refresh_documents()
        self.checkpoints_changed()      # a tab built after checkpoints exist (a fresh shell) lists them now

    def refresh_documents(self, *_):
        blocked = self.document_selector.blockSignals(True)
        self.document_selector.clear()
        for kind, label in (("map", "Map"), ("cinematic", "Cinematic"), ("replay", "Replay")):
            if self.session.document(kind) is not None:
                self.document_selector.addItem(label, kind)
        index = self.document_selector.findData(self.kind)
        self.document_selector.setCurrentIndex(index if index >= 0 else 0)
        self.kind = self.document_selector.currentData() or "map"
        self.document_selector.blockSignals(blocked)
        self.refresh()

    def target_changed(self, kind):
        # A parked shell blocks the selector's signals but keeps this link,
        # so follow the target here rather than through currentIndexChanged.
        index = self.document_selector.findData(kind)
        if index >= 0:
            blocked = self.document_selector.blockSignals(True)
            self.document_selector.setCurrentIndex(index)
            self.document_selector.blockSignals(blocked)
            self.kind = kind
            self.refresh()

    def select_document(self, *_):
        self.kind = self.document_selector.currentData() or "map"
        self.session.set_target(self.kind)
        self.refresh()

    def document_edited(self, kind, document):
        # Map samples notify before commit; only sequence documents need this.
        if kind in ("cinematic", "replay") and kind == self.kind:
            self.refresh()

    def history_changed(self, kind, document):
        if kind == self.kind:
            self.refresh()

    def showEvent(self, event):
        super().showEvent(event)
        if self._stale:
            self.refresh()

    def event(self, event: QEvent) -> bool:
        if isinstance(event, QDynamicPropertyChangeEvent) and event.propertyName() == b"tedThemeVariant":
            self._recolour_redo_entries()
        return super().event(event)

    def refresh(self, *_: object) -> None:
        # An inactive tab or a parked shell reads the history once, when shown.
        if not self.isVisible():
            self._stale = True
            return
        self._stale = False
        document = self.session.document(self.kind)
        history = getattr(document, "history", document)
        undo = getattr(history, "_undo", ())
        redo = getattr(history, "_redo", ())
        # Stack tips catch new commits at the history cap without reading labels.
        signature = (self.kind, id(document), len(undo), len(redo),
                     id(undo[-1]) if undo else None, id(redo[-1]) if redo else None)
        if signature == self._signature:
            return
        labels: list[str]
        cursor: int
        labels, cursor = self.session.history_entries(self.kind)
        self._signature = signature
        self.entries.clear()
        muted: QColor = self._redo_colour()
        for number in range(len(labels), 0, -1):
            label: str = labels[number - 1]
            item: QListWidgetItem = self._add_entry(label, number, cursor)
            if number > cursor:
                item.setForeground(muted)
        self._add_entry("Initial state", 0, cursor)

    def _redo_colour(self) -> QColor:
        variant: str = self.property("tedThemeVariant") or "dark"
        return QColor(tokens(variant).palette.text_muted)

    def _recolour_redo_entries(self) -> None:
        # Redo entries precede the cursor, so a theme swap can restyle them without re-reading history.
        muted: QColor = self._redo_colour()
        for row in range(self.entries.count()):
            item: QListWidgetItem = self.entries.item(row)
            if item.data(Qt.ItemDataRole.ForegroundRole) is None:
                return
            item.setForeground(muted)

    def _add_entry(self, label: str, index: int, cursor: int) -> QListWidgetItem:
        text: str = f"Current · {label}" if index == cursor else label
        item: QListWidgetItem = QListWidgetItem(text, self.entries)
        item.setData(Qt.ItemDataRole.UserRole, index)
        return item

    def checkpoints_changed(self, *_):
        controller = self.window.controllers.checkpoints
        if self.checkpoints is None:
            if not controller.items:
                return
            from ..checkpoint_list import CheckpointList
            self.checkpoints = CheckpointList(controller, self)
            self.scope.bind(self.checkpoints, "checkpoints.rows")
            self.checkpoints.bind_commands(self.scope)
            self.layout().addWidget(self.checkpoints)
        self.checkpoints.setVisible(bool(controller.items))

    def click_entry(self, item):
        self.jump_to(item.data(Qt.UserRole))

    def jump_to(self, index):
        if not self.session.jump(self.kind, index):
            self.window.controllers.session_controller.report("warning", "History jump refused while a stroke is open")
            return False
        self.session.set_target(self.kind)
        self.refresh()
        return True
