"""Selection summary and the shared object field editor."""
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget
from ...model import ObjectInfo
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
        self.primary_type.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.count)
        layout.addWidget(self.primary_type)
        self.open_details = QPushButton(self)
        self.open_details.setObjectName("openToolDetails")
        self.open_details.hide()
        layout.addWidget(self.open_details)
        self.scroll: QScrollArea = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.editor = ObjectPropertiesEditor(self.scope, parent=self.scroll, show_type=False)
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
        ids: tuple[int, ...] = self.controller.selected_ids()
        self.scroll.setVisible(bool(ids))
        self.count.setVisible(bool(ids))
        noun: str = "object" if len(ids) == 1 else "objects"
        self.count.setText(f"{len(ids)} {noun} selected")
        doc = self.controller.session.map_document
        self.open_details.setVisible(doc is not None and not ids)
        primary: ObjectInfo | None = self.controller._roster.get(ids[-1]) if ids else None
        if primary is None:
            self.primary_type.setText("Select an object to view its properties.")
            return
        names: dict[int, str] = getattr(self.controller.provider, "names", {})
        name: str = names.get(primary.type_crc, f"0x{primary.type_crc:08X}")
        self.primary_type.setText(f"Primary · {name}")
