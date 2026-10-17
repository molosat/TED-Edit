"""Height Map panel: a view of the Height controller's Min/Max and commands."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QPushButton, QVBoxLayout

from .bindings import dock_context
from .command_dispatch import CommandDispatcher


class HeightMapPanel(QGroupBox):
    message = Signal(str)  # kept for callers; status now comes from the controller

    def __init__(self, parent=None, controllers=None, binder=None):
        super().__init__("Height Map", parent)
        self.controllers, self.binder = dock_context(parent, controllers, binder)
        self.binder = self.binder.scope(self)
        self.controller = self.controllers.height
        self.document = None
        self.minimum, self.maximum = QDoubleSpinBox(), QDoubleSpinBox()
        form = QFormLayout()
        for label, spin, key in (("Min", self.minimum, "height.height_min"),
                                 ("Max", self.maximum, "height.height_max")):
            spin.setDecimals(3)
            spin.setKeyboardTracking(False)
            form.addRow(label, spin)
            self.binder.bind(spin, key)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        self.load_button = QPushButton("Load...")
        self.recompute_button = QPushButton("Recompute")
        self.export_button = QPushButton("Export PNG...")
        for button in (self.load_button, self.recompute_button, self.export_button):
            layout.addWidget(button)
        self.binder.bind_command(self.load_button, "height.load_png", run=False)
        self.binder.bind_command(self.recompute_button, "height.recompute")
        self.binder.bind_command(self.export_button, "height.export_png", run=False)
        self.binder._links.connect(self.load_button.clicked, self.load)
        self.binder._links.connect(self.export_button.clicked, self.export)
        self.configure(self.controller.map_document)

    def release(self):
        self.binder.release()

    def configure(self, document):
        self.document = document
        self.refresh()

    def set_available(self):
        self.setEnabled(self.controller.height_map_available())

    def refresh(self):
        self.set_available()
        self.binder.refresh()  # show stored Min/Max; never derive them during shell construction

    def load(self, _checked=False):
        if not self.isEnabled():
            return False
        dispatcher = getattr(self.controllers.host, "command_dispatcher", None) or CommandDispatcher(self)
        return dispatcher.dispatch("height.load_png")

    def recompute(self, _checked=False):
        return self.controller.recompute() if self.isEnabled() else False

    def export(self, _checked=False):
        if not self.isEnabled():
            return False
        dispatcher = getattr(self.controllers.host, "command_dispatcher", None) or CommandDispatcher(self)
        return dispatcher.dispatch("height.export_png")
