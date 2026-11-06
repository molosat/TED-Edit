"""Selection summary and the shared object field editor."""
from PySide6.QtWidgets import QLabel, QScrollArea, QVBoxLayout, QWidget
from ..object_editors import ObjectPropertiesEditor


class SelectionTab(QWidget):
    def __init__(self, window, binder, parent=None):
        super().__init__(parent)
        self.controller = window.controllers.objects
        self.scope = binder.scope(self)
        layout = QVBoxLayout(self)
        self.count = QLabel(self)
        self.primary_type = QLabel(self)
        self.primary_type.setWordWrap(True)
        layout.addWidget(self.count)
        layout.addWidget(self.primary_type)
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

    def showEvent(self, event):
        super().showEvent(event)
        if self._stale:
            self.refresh()

    def refresh(self, *_):
        if not self.isVisible():
            self._stale = True
            return
        self._stale = False
        ids = self.controller.selected_ids()
        self.scroll.setVisible(bool(ids))
        self.count.setVisible(bool(ids))
        self.count.setText(f"{len(ids)} selected")
        doc = self.controller.session.map_document
        obj = self.controller._roster.get(ids[-1]) if ids and doc else None
        names = getattr(self.controller.provider, "names", {})
        self.primary_type.setText(names.get(obj.type_crc, f"0x{obj.type_crc:08X}") if obj else "Select an object to view its properties.")
