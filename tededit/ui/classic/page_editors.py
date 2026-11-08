"""Classic page projections and embedded editors reuse shared controller transactions.
Only explicit selections mutate drafts; refreshing these controls never edits a map.
"""

from __future__ import annotations

from ast import literal_eval
from typing import TYPE_CHECKING

from PySide6.QtCore import QModelIndex, QRect, QRectF, QSize, QSignalBlocker, Qt
from PySide6.QtGui import QColor, QFocusEvent, QPainter, QPaintEvent, QPen, QImage
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QVBoxLayout, QWidget, QTreeWidget, QTreeWidgetItem, QHeaderView, QStyledItemDelegate, QStyleOptionViewItem, QStyle)

from ...controllers.schema import Applicability, ValueState
from ...features import connection_types
from ... import space_props
from ..bindings import Links
from ..object_editors import ObjectPropertiesEditor
from ..scatter_editors import OptionalNumber
from .float_spin import DISPLAY_DECIMAL_PLACES, ClassicFloatSpin
from .template_layout import (CONNECTION_TYPE_WIDTH_PX,
    HINT_HEADER_HEIGHT_PX, ZONE_ROW_HEIGHT_PX, ZONE_ROW_PITCH_PX, ZONE_SWATCH_BEVEL_PX, READOUT_FACE_COLOUR,
    DECAL_CELL_SIZE_PX, DECAL_SELECTION_WIDTH_PX, CAPTURE_SCALE_RATIO)
from .decal_picker import ClassicDecalPicker as AtlasDecalPicker

if TYPE_CHECKING:
    from ...controllers.features import ZonesController
    from ...controllers.objects import ObjectsController
    from ...document import MapDocument
    from ...features import ZoneInfo
    from ...model import ObjectInfo
    from ..bindings import _BindingScope
    from ..shells.legacy import LegacyShell

BRUSH_GLYPH_SIZE_PX = 32
BRUSH_GLYPH_INSET_PX = 4
# The audited brush resource is irregular; a repeating stipple changes its silhouette.
BRUSH_BITMAP_ROWS: tuple[str, ...] = (
    "0000111111110000000011110000",
    "0000111111110000000011110000",
    "0000111111110000000011110000",
    "0000111111110000000011110000",
    "1111000000000000111100001111",
    "1111000000000000111100001111",
    "1111000000000000111100001111",
    "1111000000000000111100001111",
    "1111000000000000111100001111",
    "1111000000000000111100001111",
    "1111000000000000111100001111",
    "1111000000000000111100001111",
    "0000111111110000000011110000",
    "0000111111110000000011110000",
    "0000111111110000000011110000",
    "0000111111110000000011110000",
    "1111111100000000000011110000",
    "1111111100000000000011110000",
    "1111111100000000000011110000",
    "1111111100000000000011110000",
    "1111000011110000111100001111",
    "1111000011110000111100001111",
    "1111000011110000111100001111",
    "1111000011110000111100001111",
    "1111000011110000111111110000",
    "1111000011110000111111110000",
    "1111000011110000111111110000",
    "1111000011110000111111110000",
    "1111111100000000000011111111",
    "1111111100000000000011111111",
    "1111111100000000000011111111",
    "1111111100000000000011111111",
)
HINT_NAME_WIDTH_PX = round(111 / 1.5)
CONNECTION_TAB_PITCH_PX = round(72 / 1.5)
LIST_TEXT_INSET_PX = 2
READOUT_TEXT_INSET_PX = 4
LIST_HEIGHT_PX = 96
HINT_VALUE_WIDTH_PX = round(80 / 1.5)
READOUT_EDGE_WIDTH_PX = 1 / 1.5
READOUT_EDGE_COLOUR = "#ededed"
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
        self._stored: int | None = None
        self.setTristate(False)
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)

    def binding_value(self) -> int | None:
        return self._stored

    def set_binding_value(self, value: int | None) -> None:
        self._stored = value
        self.setChecked(bool(value))

    def set_value_state(self, state: ValueState) -> None:
        if state is not ValueState.CONCRETE:
            self._stored = None
            self.setChecked(False)

    def nextCheckState(self) -> None:
        # Partial is a display state, never a third value in the user's cycle.
        self._stored = int(not self.isChecked())
        self.setChecked(bool(self._stored))


class BrushGlyph(QWidget):
    def __init__(self, shell: LegacyShell, parent: QWidget) -> None:
        super().__init__(parent)
        self.shell: LegacyShell = shell
        self.setFixedSize(BRUSH_GLYPH_SIZE_PX, BRUSH_GLYPH_SIZE_PX)

    def paintEvent(self, _event: QPaintEvent) -> None:
        # Keep the original bitmap footprint while Qt scales it to the display.
        painter: QPainter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().window())
        scale_ratio: float = self.devicePixelRatioF()
        pattern: QRectF = QRectF(0, 0, round(len(BRUSH_BITMAP_ROWS[0]) * scale_ratio / CAPTURE_SCALE_RATIO) / scale_ratio,
            round(len(BRUSH_BITMAP_ROWS) * scale_ratio / CAPTURE_SCALE_RATIO) / scale_ratio)
        pattern.moveCenter(QRectF(self.rect()).center())
        pattern.moveLeft(round(pattern.left() * scale_ratio) / scale_ratio)
        pattern.moveTop(round(pattern.top() * scale_ratio) / scale_ratio)
        bitmap: QImage = QImage(len(BRUSH_BITMAP_ROWS[0]), len(BRUSH_BITMAP_ROWS), QImage.Format.Format_ARGB32)
        bitmap.fill(Qt.GlobalColor.transparent)
        for row, bits in enumerate(BRUSH_BITMAP_ROWS):
            for column, bit in enumerate(bits):
                if bit == "1":
                    bitmap.setPixelColor(column, row, QColor("black"))
        painter.drawImage(pattern, bitmap)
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


class ZoneRowDelegate(QStyledItemDelegate):
    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        height_px: int = round((index.row() + 1) * ZONE_ROW_PITCH_PX) - round(index.row() * ZONE_ROW_PITCH_PX)
        return QSize(super().sizeHint(option, index).width(), height_px)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        view: ZoneList = self.parent()
        if view.key != "zones.connections":
            super().paint(painter, option, index)
            return
        row_option: QStyleOptionViewItem = QStyleOptionViewItem(option)
        self.initStyleOption(row_option, index)
        kind: str = row_option.text
        row_option.text = ""
        view.style().drawControl(QStyle.ControlElement.CE_ItemViewItem, row_option, painter, view)
        painter.save()
        painter.setFont(row_option.font)
        painter.setPen(QColor("black"))
        text_rectangle: QRect = option.rect.adjusted(LIST_TEXT_INSET_PX, 0, 0, 0)
        painter.drawText(text_rectangle, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, kind)
        tab_count: int = 1 + row_option.fontMetrics.horizontalAdvance(kind) // CONNECTION_TAB_PITCH_PX
        text_rectangle.setLeft(text_rectangle.left() + tab_count * CONNECTION_TAB_PITCH_PX)
        target: str = index.siblingAtColumn(1).data() or ""
        painter.drawText(text_rectangle, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, target)
        painter.restore()


class ZoneList(QTreeWidget):
    def __init__(self, controller: ZonesController, key: str, scope: _BindingScope, parent: QWidget) -> None:
        super().__init__(parent)
        self.controller: ZonesController = controller
        self.key: str = key
        self._links: Links = Links()
        self.setRootIsDecorated(False)
        self.setColumnCount(1 if key == "zones.record" else 2)
        self.setHeaderHidden(key != "zones.hints")
        if key == "zones.hints":
            self.setHeaderLabels(("Name", "Value"))
            self.header().setFixedHeight(HINT_HEADER_HEIGHT_PX)
            self.header().setStretchLastSection(False)
            self.setColumnWidth(1, HINT_VALUE_WIDTH_PX)
        self.setColumnWidth(0, HINT_NAME_WIDTH_PX if key == "zones.hints" else CONNECTION_TYPE_WIDTH_PX)
        self.header().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.setItemDelegate(ZoneRowDelegate(self))
        self.setUniformRowHeights(False)
        self.setFixedHeight(LIST_HEIGHT_PX)
        scope.register_editor(key, self)
        self._register_handlers()
        self.refresh()

    def _register_handlers(self) -> None:
        self._links.connect(self.currentItemChanged, self._on_list_current_item_changed)

    def _on_list_current_item_changed(self, current: QTreeWidgetItem | None, _previous: QTreeWidgetItem | None) -> None:
        row: int = self.indexOfTopLevelItem(current)
        if row >= 0 and self.key != "zones.connections":
            self.controller.set(self.key.split(".", 1)[1], row)

    def refresh(self) -> None:
        record: ZoneInfo | None = self.controller.current()
        rows: list[tuple[str, ...]] = []
        selected = -1
        if self.key == "zones.record":
            rows = [(zone.name or "(unnamed)",) for zone in self.controller.records()]
            selected = self.controller.record
        elif self.key == "zones.hints" and record is not None:
            rows = [(token, f"{value:.{DISPLAY_DECIMAL_PLACES}f}") for token, value in record.hints]
            selected = self.controller.hint
        elif self.key == "zones.connections" and record is not None:
            names: dict[int, str] = {zone.zone_id: zone.name for zone in self.controller.records()}
            types: dict[int, str] = connection_types()
            for target, code in record.connections:
                kind: str = ", ".join(name for bit, name in types.items() if code & bit)
                unknown_bits: int = code & ~sum(types)
                if unknown_bits or not kind:
                    kind = ", ".join(filter(None, (kind, f"Unknown (0x{unknown_bits:X})")))
                rows.append((kind, names.get(target) or f"Unknown zone {target}"))
        with QSignalBlocker(self):
            existing: list[tuple[str, ...]] = [tuple(self.topLevelItem(row).text(column)
                for column in range(self.columnCount())) for row in range(self.topLevelItemCount())]
            if rows != existing:
                self.clear()
                for columns in rows:
                    item: QTreeWidgetItem = QTreeWidgetItem(list(columns))
                    item.setSizeHint(0, QSize(0, ZONE_ROW_HEIGHT_PX))
                    self.addTopLevelItem(item)
                    if self.key == "zones.connections":
                        self.setFirstColumnSpanned(self.indexOfTopLevelItem(item), QModelIndex(), True)
            self.setCurrentRow(selected)
        if self.key == "zones.connections":
            return
        state: Applicability = self.controller.selector_applicability(self.key.split(".", 1)[1])
        self.setEnabled(state.enabled)
        if self.statusTip() != state.reason:
            self.setStatusTip(state.reason)

    # Existing callers use the list selection API; the view now supplies columns.
    def setCurrentRow(self, row: int) -> None:
        self.setCurrentItem(self.topLevelItem(row) if row >= 0 else None)

    def currentRow(self) -> int:
        return self.indexOfTopLevelItem(self.currentItem())

    def count(self) -> int:
        return self.topLevelItemCount()

    def item(self, row: int) -> QTreeWidgetItem:
        return self.topLevelItem(row)

    def release(self) -> None:
        self._links.release()


class ZoneColourSwatch(QWidget):
    def __init__(self, controller: ZonesController, parent: QWidget) -> None:
        super().__init__(parent)
        self.controller: ZonesController = controller

    def refresh(self) -> None:
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        zone: ZoneInfo | None = self.controller.current()
        colour: QColor = QColor(READOUT_FACE_COLOUR)
        if zone is not None and zone.colour is not None:
            colour = QColor.fromRgbF(*zone.colour)
        painter: QPainter = QPainter(self)
        # Filling the bevel bands avoids an uncovered outer row at 150 percent.
        bounds: QRectF = QRectF(self.rect())
        painter.fillRect(bounds, QColor("white"))
        painter.fillRect(QRectF(0, 0, bounds.width(), ZONE_SWATCH_BEVEL_PX), QColor("#696969"))
        painter.fillRect(QRectF(0, 0, ZONE_SWATCH_BEVEL_PX, bounds.height()), QColor("#696969"))
        painter.fillRect(QRectF(0, 0, bounds.width(), READOUT_EDGE_WIDTH_PX), QColor("#a0a0a0"))
        painter.fillRect(QRectF(0, 0, READOUT_EDGE_WIDTH_PX, bounds.height()), QColor("#a0a0a0"))
        painter.fillRect(bounds.adjusted(ZONE_SWATCH_BEVEL_PX, ZONE_SWATCH_BEVEL_PX,
            -ZONE_SWATCH_BEVEL_PX, -ZONE_SWATCH_BEVEL_PX), colour)
        painter.end()


class ClassicDecalPicker(AtlasDecalPicker):
    def cell_at(self, x: float, y: float) -> tuple[int, int] | None:
        from ...controllers.features import ATLAS_CELLS

        column: int = int(x // DECAL_CELL_SIZE_PX)
        row: int = int(y // DECAL_CELL_SIZE_PX)
        return (column, row) if 0 <= column < ATLAS_CELLS and 0 <= row < ATLAS_CELLS else None

    def paintEvent(self, _event: QPaintEvent) -> None:
        # The original runtime picker has no atlas bitmap; its cells remain black.
        painter: QPainter = QPainter(self)
        painter.fillRect(self.rect(), QColor("black"))
        column: int = self.controller.get("column") or 0
        row: int = self.controller.get("row") or 0
        inset_px: float = DECAL_SELECTION_WIDTH_PX / 2
        painter.setPen(QPen(QColor("#00ff00"), DECAL_SELECTION_WIDTH_PX))
        painter.drawRect(QRectF(column * DECAL_CELL_SIZE_PX + inset_px, row * DECAL_CELL_SIZE_PX + inset_px,
            DECAL_CELL_SIZE_PX - DECAL_SELECTION_WIDTH_PX, DECAL_CELL_SIZE_PX - DECAL_SELECTION_WIDTH_PX))
        painter.end()


class ObjectNameReadout(QLabel):
    def paintEvent(self, _event: QPaintEvent) -> None:
        painter: QPainter = QPainter(self)
        painter.fillRect(self.rect(), QColor(READOUT_FACE_COLOUR))
        # Fractional strokes cover exactly one physical pixel at capture scale.
        inset_px: float = READOUT_EDGE_WIDTH_PX / 2
        frame: QRectF = QRectF(self.rect()).adjusted(inset_px, inset_px, -inset_px, -inset_px)
        painter.setPen(QPen(QColor("white"), READOUT_EDGE_WIDTH_PX))
        painter.drawLine(frame.topLeft(), frame.topRight())
        painter.drawLine(frame.topLeft(), frame.bottomLeft())
        painter.setPen(QPen(QColor(READOUT_EDGE_COLOUR), READOUT_EDGE_WIDTH_PX))
        painter.drawLine(frame.bottomLeft(), frame.bottomRight())
        painter.drawLine(frame.topRight(), frame.bottomRight())
        painter.setPen(QColor("black" if self.isEnabled() else "#808080"))
        painter.drawText(self.rect().adjusted(READOUT_TEXT_INSET_PX, 0, -READOUT_TEXT_INSET_PX, 0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.text())
        painter.end()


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
        from .pages import OBJECT_PROPERTY_IDS, PAGE_BY_ID
        from .template_layout import template_rectangle

        form: QFormLayout = body.layout()
        form.setEnabled(False)
        self.layer_adjust: QLabel = QLabel(body)
        # The mixin refreshes this attribute; replacing the passive label keeps its data path.
        self.type_name = ObjectNameReadout(self)
        controls: dict[str, QWidget] = {"type_name": self.type_name, "x": self.x, "y": self.y,
            "z": self.z, "layer_adjust": self.layer_adjust, **self.editors}
        for label in body.findChildren(QLabel):
            label.hide()
        body.setParent(self)
        body.hide()
        # Reparent intact editors: their frozen drafts and signal connections survive.
        for name, identity in OBJECT_PROPERTY_IDS.items():
            control: QWidget = controls[name]
            control.setParent(self)
            control.setProperty("originalControlId", identity)
            control.setGeometry(template_rectangle(PAGE_BY_ID["objects"].dialog_id, identity))
            control.show()
            if isinstance(control, QCheckBox):
                from ...object_fields import field_for
                control.setText(field_for(name).label)
        self.template_controls: dict[str, QWidget] = controls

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
