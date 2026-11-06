"""Classic page projections and embedded editors reuse shared controller transactions.
Only explicit selections mutate drafts; refreshing these controls never edits a map.
"""

from __future__ import annotations

from ast import literal_eval
from typing import TYPE_CHECKING

from PySide6.QtCore import QRect, QSignalBlocker, Qt
from PySide6.QtGui import QColor, QFocusEvent, QPainter, QPaintEvent
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QPushButton, QVBoxLayout, QWidget)

from ...controllers.schema import Applicability, ValueState
from ...features import connection_types
from ... import space_props
from ..bindings import Links
from ..object_editors import ObjectPropertiesEditor
from ..scatter_editors import OptionalNumber
from .float_spin import DISPLAY_DECIMAL_PLACES, ClassicFloatSpin

if TYPE_CHECKING:
    from ...brushes import Brush
    from ...controllers import Controllers
    from ...controllers.features import ZonesController
    from ...controllers.objects import ObjectsController
    from ...document import MapDocument
    from ...features import ZoneInfo
    from ...model import ObjectInfo
    from ..bindings import _BindingScope
    from ..shells.legacy import LegacyShell

BRUSH_GLYPH_SIZE_PX = 32
BRUSH_GLYPH_INSET_PX = 4
LIST_HEIGHT_PX = 96
OBJECT_COORDINATE_LIMIT_WORLD_UNITS = 1e8


class ClassicOptionalNumber(OptionalNumber):
    float_spin_class: type[ClassicFloatSpin] = ClassicFloatSpin


class ClassicPositionEdit(QLineEdit):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._stored = ""
        self._shown = ""

    def binding_value(self) -> str:
        return self._stored if self.text() == self._shown else self.text()

    def matches_value(self, value: object) -> bool:
        return self.text() == self._shown and value == self._stored

    def set_binding_value(self, value: str) -> None:
        self._stored = value
        # The shared controller holds incomplete typed drafts too. Do not
        # format them mid-gesture or reset the cursor on their echo signal.
        if self.hasFocus() and self.isModified():
            self._shown = self.text()
            return
        try:
            coordinates: object = literal_eval(value) if value else ()
        except (SyntaxError, ValueError):
            coordinates = None
        is_coordinates: bool = isinstance(coordinates, (tuple, list)) and all(
            isinstance(coordinate, (int, float)) for coordinate in coordinates)
        self._shown = (", ".join(f"{coordinate:.{DISPLAY_DECIMAL_PLACES}f}" for coordinate in coordinates)
                       if is_coordinates else value)
        if self.text() != self._shown:
            self.setText(self._shown)

    def focusOutEvent(self, event: QFocusEvent) -> None:
        super().focusOutEvent(event)
        with QSignalBlocker(self):
            self.set_binding_value(self._stored)
            self.setModified(False)


class ClampCheckBox(QCheckBox):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setTristate(True)

    def binding_value(self) -> int | None:
        return None if self.checkState() is Qt.CheckState.PartiallyChecked else int(self.isChecked())

    def set_binding_value(self, value: int | None) -> None:
        self.setCheckState(Qt.CheckState.PartiallyChecked if value is None else
                           Qt.CheckState.Checked if value else Qt.CheckState.Unchecked)

    def set_value_state(self, state: ValueState) -> None:
        if state is not ValueState.CONCRETE:
            self.setCheckState(Qt.CheckState.PartiallyChecked)

    def nextCheckState(self) -> None:
        # Partial is a display state, never a third value in the user's cycle.
        self.setCheckState(Qt.CheckState.Unchecked if self.isChecked() and
                           self.checkState() is not Qt.CheckState.PartiallyChecked else Qt.CheckState.Checked)


class BrushGlyph(QWidget):
    def __init__(self, shell: LegacyShell, parent: QWidget) -> None:
        super().__init__(parent)
        self.shell: LegacyShell = shell
        self.setFixedSize(BRUSH_GLYPH_SIZE_PX, BRUSH_GLYPH_SIZE_PX)

    def paintEvent(self, _event: QPaintEvent) -> None:
        hub: Controllers = self.shell.window.controllers
        brush: Brush | None = hub.brush_for(hub.tool())
        shape: str = brush.shape if brush is not None else hub.height.get("shape")
        painter: QPainter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().base())
        painter.setBrush(QColor(self.palette().text().color()))
        rect: QRect = self.rect().adjusted(BRUSH_GLYPH_INSET_PX, BRUSH_GLYPH_INSET_PX,
                                    -BRUSH_GLYPH_INSET_PX, -BRUSH_GLYPH_INSET_PX)
        if shape == "square":
            painter.drawRect(rect)
        else:
            painter.drawEllipse(rect)
        painter.end()


class TextureResource(QWidget):
    def __init__(self, shell: LegacyShell, parent: QWidget) -> None:
        super().__init__(parent)
        self.shell: LegacyShell = shell
        self.name: QLineEdit = QLineEdit(self)
        self.name.setReadOnly(True)
        self.choose: QPushButton = QPushButton("...", self)
        layout: QHBoxLayout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.name)
        layout.addWidget(self.choose)
        self.dialog: QDialog | None = None

    def choose_name(self) -> str | None:
        # The existing catalog is already indexed; opening a picker needs no I/O.
        document: MapDocument | None = self.shell.window.session.map_document
        # No game installation (or an index still loading) leaves the catalog empty;
        # map layer names and editable text still allow choosing a resource.
        names: set[str] = set(getattr(self.shell.window.game_data, "texture_catalog", ()) or ())
        if document is not None:
            names.update(filter(None, document.layer_names))
        dialog: QDialog = QDialog(self)
        self.dialog = dialog
        dialog.setWindowTitle("Available Resources")
        layout: QVBoxLayout = QVBoxLayout(dialog)
        choices: QComboBox = QComboBox(dialog)
        choices.setEditable(True)
        choices.addItems(sorted(names))
        choices.setCurrentText(self.name.text())
        layout.addWidget(choices)
        buttons: QDialogButtonBox = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog)
        self._register_dialog_handlers(buttons, dialog)
        layout.addWidget(buttons)
        selected: str | None = choices.currentText() if dialog.exec() == QDialog.DialogCode.Accepted else None
        self.dialog = None
        dialog.deleteLater()
        return selected

    def _register_dialog_handlers(self, buttons: QDialogButtonBox, dialog: QDialog) -> None:
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)


class ZoneList(QListWidget):
    def __init__(self, controller: ZonesController, key: str, scope: _BindingScope, parent: QWidget) -> None:
        super().__init__(parent)
        self.controller: ZonesController = controller
        self.key: str = key
        self._links: Links = Links()
        self.setFixedHeight(LIST_HEIGHT_PX)
        scope.register_editor(key, self)
        self._register_handlers()
        self.refresh()

    def _register_handlers(self) -> None:
        self._links.connect(self.currentRowChanged, self._on_list_current_row_changed)

    def _on_list_current_row_changed(self, row: int) -> None:
        if row >= 0 and self.key != "zones.connections":
            self.controller.set(self.key.split(".", 1)[1], row)

    def refresh(self) -> None:
        record: ZoneInfo | None = self.controller.current()
        labels: list[str] = []
        selected = -1
        if self.key == "zones.record":
            labels = [zone.name or "(unnamed)" for zone in self.controller.records()]
            selected = self.controller.record
        elif self.key == "zones.hints" and record is not None:
            labels = [f"{token}: {value:.{DISPLAY_DECIMAL_PLACES}f}" for token, value in record.hints]
            selected = self.controller.hint
        elif self.key == "zones.connections" and record is not None:
            names: dict[int, str] = {zone.zone_id: zone.name for zone in self.controller.records()}
            types: dict[int, str] = connection_types()
            for target, code in record.connections:
                kind: str = ", ".join(name for bit, name in types.items() if code & bit)
                unknown_bits: int = code & ~sum(types)
                if unknown_bits or not kind:
                    kind = ", ".join(filter(None, (kind, f"Unknown (0x{unknown_bits:X})")))
                labels.append(f"{names.get(target) or f'Unknown zone {target}'} ({kind})")
        with QSignalBlocker(self):
            if labels != [self.item(row).text() for row in range(self.count())]:
                self.clear()
                self.addItems(labels)
            self.setCurrentRow(selected)
        # Connections are a read-only view even when writes are unavailable.
        # Record/hint selectors retain the shared selector gates and reasons.
        if self.key == "zones.connections":
            return
        state: Applicability = self.controller.selector_applicability(self.key.split(".", 1)[1])
        self.setEnabled(state.enabled)
        if self.statusTip() != state.reason:
            self.setStatusTip(state.reason)

    def release(self) -> None:
        self._links.release()


class ClassicObjectProperties(ObjectPropertiesEditor):
    def __init__(self, shell: LegacyShell, scope: _BindingScope, parent: QWidget) -> None:
        # Use the shared frozen-draft implementation without its Modern theme.
        from ..docks import ObjectPropertiesMixin

        QWidget.__init__(self, parent)
        self.shell: LegacyShell = shell
        ObjectPropertiesMixin.__init__(self, shell.window, shell.window.controllers, scope)
        self._signature: tuple[tuple[object, ...], tuple[object, ...]] | None = None
        self._stale = False
        self._register_handlers()
        self.refresh()

    def _register_handlers(self) -> None:
        controller: ObjectsController = self.controller
        self.binder._links.connect(controller.session.selection_changed, self.refresh)
        self.binder._links.connect(controller.objects_changed, self.refresh)
        self.binder._links.connect(controller.hidden_changed, self.refresh)
        self.binder._links.connect(controller.session.document_replaced, self.refresh)
        self.binder._links.connect(controller.availability_changed, self.refresh)

    @staticmethod
    def _spin(parent: QWidget) -> ClassicFloatSpin:
        spin: ClassicFloatSpin = ClassicFloatSpin(parent)
        spin.setRange(-OBJECT_COORDINATE_LIMIT_WORLD_UNITS, OBJECT_COORDINATE_LIMIT_WORLD_UNITS)
        return spin

    def _set_properties_body(self, body: QWidget) -> None:
        from .pages import OBJECT_PROPERTY_ROWS

        form: QFormLayout = body.layout()
        for row in range(form.rowCount()):
            caption: QLabel | None = form.itemAt(row, QFormLayout.ItemRole.LabelRole).widget() if (
                form.itemAt(row, QFormLayout.ItemRole.LabelRole) is not None) else None
            if caption is not None:
                caption.setText(OBJECT_PROPERTY_ROWS.get(caption.text(), caption.text()))
        # The relative mode already has its own Advanced row; ids/team remain
        # available in Properties and would duplicate the original page's fields.
        for control in (self.relative, self.identity, self.team):
            form.setRowVisible(control, False)
        self.layer_adjust: QLabel = QLabel(body)
        form.insertRow(form.getWidgetPosition(self.z)[0] + 1, "Object Type Z Layer Adjust", self.layer_adjust)
        super()._set_properties_body(body)

    def refresh(self, *_events: object) -> None:
        is_shell_inactive: bool = self.shell._parked or self.shell.window.interface_switcher.pending is not None
        if not self.isVisible() or is_shell_inactive:
            self._signature = None
            self._stale = True
            return
        super().refresh()
        document: MapDocument | None = self.controller.session.map_document
        selected_ids: tuple[int, ...] = self._displayed_target.objectids
        primary: ObjectInfo | None = None
        if document is not None and selected_ids:
            primary = document.object(selected_ids[-1])
        adjust: float | None = space_props.layer_depth(document, primary.type_crc) if primary is not None else None
        caption = ""
        if adjust is not None:
            caption = f"{adjust:.{DISPLAY_DECIMAL_PLACES}f}"
        elif primary is not None:
            caption = "Unknown"
        if self.layer_adjust.text() != caption:
            self.layer_adjust.setText(caption)
