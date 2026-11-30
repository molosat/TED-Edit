"""Selection summary and the shared object field editor."""
from typing import TYPE_CHECKING

from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget
from ..bindings import Binder
from ..object_editors import ObjectPropertiesEditor

if TYPE_CHECKING:
    from ..main_window import MainWindow


class SelectionTab(QWidget):
    def __init__(self, window: "MainWindow", binder: Binder, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = window.controllers.objects
        self.scope = binder.scope(self)
        layout = QVBoxLayout(self)
        self.count = QLabel(self)
        self.primary_type = QLabel(self)
        self.primary_type.setWordWrap(True)
        layout.addWidget(self.count)
        layout.addWidget(self.primary_type)
        self.open_details = QPushButton(self)
        self.open_details.setObjectName("openToolDetails")
        self.open_details.hide()
        layout.addWidget(self.open_details)
        self.scroll: QScrollArea = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.editor = ObjectPropertiesEditor(self.scope, parent=self.scroll)
        self.scroll.setWidget(self.editor)
        layout.addWidget(self.scroll)
        self.scope._links.connect(window.session.selection_changed, self.refresh)
        self.scope._links.connect(self.controller.objects_changed, self.refresh)
        self.scope._links.connect(window.session.document_replaced, self.refresh)
        self.scope._links.connect(self.controller.availability_changed, self.refresh)
        self._stale = False
        self.refresh()

    def set_details_tool(self, tool_name: str) -> None:
        self.open_details.setText(f"Open {tool_name} details")

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if self._stale:
            self.refresh()

    def refresh(self, *_: object) -> None:
        if not self.isVisible():
            self._stale = True
            return
        self._stale = False
        ids = self.controller.selected_ids()
        self.scroll.setVisible(bool(ids))
        self.count.setVisible(bool(ids))
        self.count.setText(f"{len(ids)} selected")
        doc = self.controller.session.map_document
        self.open_details.setVisible(doc is not None and not ids)
        obj = self.controller._roster.get(ids[-1]) if ids and doc else None
        names = getattr(self.controller.provider, "names", {})
        self.primary_type.setText(names.get(obj.type_crc, f"0x{obj.type_crc:08X}") if obj else "Select an object to view its properties.")
