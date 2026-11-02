"""The backdrop and planet helper's dialog (Phase 8 M9, Decision 7).

The type list (filled when the controller's worker delivers it), the four
number boxes (``NumberBox``: text that is no complete in-range number keeps
Place disabled), the type's read-only Scale_Factor and layer depth, the
position readout, Preview (the game camera and a ghost: view state only),
Place and Cancel. The controller does the work; the dialog reads its boxes.
"""

from __future__ import annotations

from PySide6.QtWidgets import (QComboBox, QDialogButtonBox, QFormLayout, QLabel, QPushButton,
                               QVBoxLayout)

from .. import space_backdrop
from .transfer_dialogs import NumberBox, _CheckedDialog, _buttons

READING = "Reading backdrop types..."
CAMERA_NOTE = ("Preview looks from -y toward +y at the game's space camera pitch, field of view and distance "
               "(OBSERVED, E9: the game camera at yaw 0 looks toward +y)")


class BackdropDialog(_CheckedDialog):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.previewing = False
        self.setWindowTitle("Place backdrop or planet")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.type_box = QComboBox()
        self.type_box.setObjectName("typeBox")
        self.type_box.setEnabled(False)
        form.addRow("Type", self.type_box)
        self.list_note = QLabel(READING)
        self.list_note.setWordWrap(True)
        form.addRow("", self.list_note)
        self.scale_label = QLabel("")
        self.depth_label = QLabel("")
        form.addRow("", self.scale_label)
        form.addRow("", self.depth_label)
        defaults = space_backdrop.DEFAULTS["planet"]
        self.bearing = self._box("bearingBox", -360.0, 360.0, defaults.bearing, 1)
        self.distance = self._box("distanceBox", 0.0, 2.0, defaults.distance, 2)
        self.offset = self._box("offsetBox", -12000.0, 2000.0, defaults.offset, 1)
        self.heading = self._box("headingBox", -360.0, 360.0, 0.0, 1)
        form.addRow("Bearing (degrees; 0 is +y, 90 is +x)", self.bearing)
        form.addRow("Distance (× playable half-extent)", self.distance)
        form.addRow("Offset (below or above the layer depth)", self.offset)
        form.addRow("Heading (degrees)", self.heading)
        layout.addLayout(form)
        self.readout = QLabel("")
        self.readout.setWordWrap(True)
        layout.addWidget(self.readout)
        note = QLabel(CAMERA_NOTE)
        note.setWordWrap(True)
        layout.addWidget(note)
        self.preview_button = QPushButton("Preview from game camera")
        self.preview_button.setAutoDefault(False)
        self.preview_button.clicked.connect(self._preview)
        layout.addWidget(self.preview_button)
        self.preview_note = QLabel("")
        self.preview_note.setObjectName("previewNote")
        self.preview_note.setWordWrap(True)
        layout.addWidget(self.preview_note)
        self.reason = QLabel()
        self.reason.setWordWrap(True)
        layout.addWidget(self.reason)
        self.buttons = _buttons(self, layout)
        ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setText("Place")
        ok.setDefault(True)
        self.type_box.currentIndexChanged.connect(self._type_changed)
        self._watch()
        for box, _label in self._boxes():
            box.changed.connect(self._values_changed)
        controller.types_changed.connect(self._types_delivered)
        self._listening = True
        self._types_delivered()

    def _box(self, name, minimum, maximum, value, decimals):
        box = NumberBox("decimal", minimum, maximum, value, decimals=decimals)
        box.setObjectName(name)
        return box

    def _boxes(self):
        return ((self.bearing, "Bearing"), (self.distance, "Distance"), (self.offset, "Offset"),
                (self.heading, "Heading"))

    # -- the list -----------------------------------------------------------------------

    def _types_delivered(self):
        types = self.controller.types()
        chosen = self.type_box.currentText()
        self.type_box.blockSignals(True)
        self.type_box.clear()
        for backdrop in types or ():
            self.type_box.addItem(backdrop.name)
        self.type_box.setEnabled(bool(types))
        if types is None:
            failure = self.controller.failure
            self.list_note.setText(f"Backdrop types could not be read: {failure}" if failure else READING)
        else:
            unknown = self.controller.unknown_count()
            notes = [] if types else ["The game XML lists no background space types"]
            if unknown:
                notes.append(f"{unknown} types with an unreadable In_Background or Layer_Z_Adjust are not listed")
            self.list_note.setText("; ".join(notes))
            index = self.type_box.findText(chosen)
            if index >= 0:
                self.type_box.setCurrentIndex(index)
        # Signals stay blocked through the restore: _type_changed would reset the boxes.
        self.type_box.blockSignals(False)
        # A re-delivery that keeps the chosen type keeps the values typed for it.
        self._show_type(reset=self.type_box.currentText() != chosen)

    def _type_changed(self, *_):
        self._show_type(reset=True)

    def _show_type(self, *, reset):
        backdrop = self.controller.backdrop(self.type_box.currentText()) if self.type_box.count() else None
        if backdrop is None:
            self.scale_label.setText("")
            self.depth_label.setText("")
        else:
            scale = "not set" if backdrop.scale_factor is None else f"{backdrop.scale_factor:g}"
            self.scale_label.setText(f"Scale_Factor {scale} (XML, read-only)")
            self.depth_label.setText(f"Layer depth {backdrop.layer_z_adjust:g}")
            defaults = space_backdrop.defaults_for(backdrop.name)
            for box, value in ((self.bearing, defaults.bearing), (self.distance, defaults.distance),
                               (self.offset, defaults.offset)) if reset else ():
                box.blockSignals(True)
                box.setValue(value)
                box.blockSignals(False)
        self._update()
        self._values_changed()

    # -- the values -----------------------------------------------------------------------

    def reason_now(self) -> str:
        if self.controller.types() is None or not self.type_box.count():
            return "Wait for the backdrop types" if not self.controller.failure else self.list_note.text()
        return self.input_reason()

    def values(self) -> tuple[str, float, float, float, float] | None:
        if self.reason_now():
            return None
        return (self.type_box.currentText(), self.bearing.value(), self.distance.value(), self.offset.value(),
                self.heading.value())

    def _values_changed(self, *_):
        values = self.values()
        if values is None:
            self.readout.setText("")
            if self.previewing:
                self.controller.clear_ghost()
            return
        try:
            _backdrop, (x, y, z), _heading = self.controller.placement_for(values)
        except space_backdrop.BackdropRefusal as exc:
            self.readout.setText(str(exc))
            if self.previewing:
                self.controller.clear_ghost()
            return
        self.readout.setText(f"Position ({x:.0f}, {y:.0f}, {z:.0f})")
        if self.previewing:
            self.controller.preview(values, pose=False)   # the ghost moves; the camera stays where the user has it

    def _preview(self):
        values = self.values()
        if values is None:
            return
        shown = self.controller.preview(values)
        self.preview_note.setText("" if shown else self.controller.preview_reason)
        self.previewing = shown or self.previewing

    # -- closing ----------------------------------------------------------------------------

    def accept(self):
        self._update()
        values = self.values()
        if values is None:
            return
        if self.controller.place(values) is None:
            return                          # refused: reported, nothing changed; the dialog stays
        super().accept()

    def reject(self):
        self.controller.cancel()
        super().reject()

    def release(self):
        """Stop following the controller's list (the dialog is closing)."""
        if self._listening:
            self._listening = False
            self.controller.types_changed.disconnect(self._types_delivered)

    def done(self, result):
        self.release()
        super().done(result)
