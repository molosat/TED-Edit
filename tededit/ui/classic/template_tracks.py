"""Original cinematic tab geometry around the existing selected-key editors.
Widgets retain their table indexes and pending-edit callbacks when temporarily moved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QAbstractSpinBox, QBoxLayout, QComboBox, QGridLayout, QLabel,
    QLayout, QLineEdit, QPushButton, QWidget, QGroupBox, QSizePolicy)

from ..bindings import Links
from .template_layout import convert_rectangle, FONT_SIZE_PT, UNAVAILABLE_REASON
from .template_rectangles import DIALOGS
from .float_spin import ClassicFloatSpin, SPIN_FONT_SIZE_PT

if TYPE_CHECKING:
    from ..cinematics import CinematicsEditor
    from ..events_dock import EventsEditor
    from .pane import ClassicPage

EVENTS_TAB_DIALOG_ID = 159
FOG_KEYS_DIALOG_ID = 163
FOG_COLOUR_CONTROL_ID = 1057
TAB_DIALOG_IDS = (157, 158, EVENTS_TAB_DIALOG_ID, 160, 161, 162, FOG_KEYS_DIALOG_ID)
CAMERA_TAB_DIALOG_ID = 157
TARGET_TAB_DIALOG_ID = 158
POSITION_TAB_DIALOG_IDS: frozenset[int] = frozenset((CAMERA_TAB_DIALOG_ID, TARGET_TAB_DIALOG_ID))
KEY_FIELDS: dict[int, tuple[tuple[int, str, int | None], ...]] = {
    157: ((1233, "frame", None), (1234, "transition", None), (1235, "tension", None),
          (1236, "ease_in", None), (1237, "ease_out", None), (1238, "position", 0),
          (1239, "position", 1), (1240, "position", 2), (1243, "index", None)),
    158: ((1247, "frame", None), (1248, "transition", None), (1165, "tension", None),
          (1249, "ease_in", None), (1250, "ease_out", None), (1251, "position", 0),
          (1252, "position", 1), (1253, "position", 2), (1148, "index", None)),
    160: ((1016, "frame", None), (1170, "transition", None), (1020, "value", None),
          (1021, "ease_in", None), (1022, "ease_out", None)),
    161: ((1016, "frame", None), (1170, "transition", None), (1019, "value", None),
          (1021, "ease_in", None), (1022, "ease_out", None)),
    162: ((1016, "frame", None), (1021, "duration", None), (1020, "frequency", None),
          (1023, "up_down", None), (1024, "left_right", None), (1025, "ease_in", None), (1026, "ease_out", None)),
    163: ((1016, "frame", None), (1170, "transition", None), (1231, "vector3", 0),
          (1232, "vector3", 1), (1021, "ease_in", None), (1022, "ease_out", None)),
}
EVENT_FIELDS: dict[int, str] = {1016: "current_frame", 1208: "type_combo", 1164: "x", 1012: "y",
                                1013: "z", 1213: "target", 1209: "hard_point_choices"}


@dataclass
class EditorHome:
    widget: QWidget
    parent: QWidget
    layout: QLayout | None
    index: int
    grid_position: tuple[int, int, int, int] | None
    font: QFont


def find_widget_layout(layout: QLayout | None, widget: QWidget) -> QLayout | None:
    if layout is None:
        return None
    if layout.indexOf(widget) >= 0:
        return layout
    for index in range(layout.count()):
        nested: QLayout | None = find_widget_layout(layout.itemAt(index).layout(), widget)
        if nested is not None:
            return nested
    return None


class CinematicTemplatePage(QWidget):
    def __init__(self, page: ClassicPage, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAutoFillBackground(True)
        self.page: ClassicPage = page
        self.dialog_id = TAB_DIALOG_IDS[0]
        self.controls: dict[int, QWidget] = {}
        self.decorations: list[QWidget] = []
        self.homes: list[EditorHome] = []
        self._links: Links = Links()
        self._signature: tuple[int, int, int, int, bool] | None = None
        self._button_sources: dict[QPushButton, QPushButton] = {}

    def restore_editors(self) -> None:
        for home in self.homes:
            if not shiboken6.isValid(home.widget):
                continue
            home.widget.setParent(home.parent)
            home.widget.setFont(home.font)
            if isinstance(home.layout, QGridLayout):
                home.layout.addWidget(home.widget, *home.grid_position)
            elif isinstance(home.layout, QBoxLayout):
                home.layout.insertWidget(home.index, home.widget)
            home.widget.show()
        self.homes.clear()
        self._signature = None

    def refresh(self, index: int, editor: CinematicsEditor | EventsEditor) -> bool:
        table_row: int = editor.table.currentRow()
        # The original XYZ controls show object-relative offsets only while linked (pass20 section 5).
        is_linked: bool = (TAB_DIALOG_IDS[index] in POSITION_TAB_DIALOG_IDS and table_row >= 0
            and editor.document.slot(editor.slot_id).records[table_row].index != -1)
        signature: tuple[int, int, int, int, bool] = (index, id(editor), table_row, id(editor.document), is_linked)
        if signature == self._signature and all(shiboken6.isValid(home.widget) for home in self.homes):
            self._refresh_button_states()
            return False
        # Only a changed template needs the expensive descendant policy setup.
        editor.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        for control in editor.findChildren(QWidget):
            control.setMinimumWidth(0)
            control.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.restore_editors()
        self._signature = signature
        self.dialog_id = TAB_DIALOG_IDS[index]
        self._links.release()
        for widget in self.decorations:
            widget.hide()
            widget.deleteLater()
        self.decorations.clear()
        self.controls.clear()
        self._button_sources.clear()
        for template in DIALOGS[self.dialog_id]:
            control: QWidget
            if template.is_group:
                control = QGroupBox(template.caption, self)
                control.lower()
            elif template.kind == "Static" and template.caption:
                control = QLabel(template.caption, self)
            elif template.kind == "Button":
                control = QPushButton(template.caption, self)
            elif template.kind == "ComboBox":
                control = QComboBox(self)
            elif template.kind == "PGSpeedSpin":
                control = ClassicFloatSpin(self)
            else:
                control = QLineEdit(self)
            control.setGeometry(convert_rectangle(template))
            control.setFont(QFont("MS Shell Dlg", SPIN_FONT_SIZE_PT if isinstance(control, QAbstractSpinBox) else FONT_SIZE_PT))
            control.setProperty("originalControlId", template.id)
            control.show()
            self.decorations.append(control)
            if not template.is_group and not (template.kind == "Static" and template.caption):
                self.controls[template.id] = control
                control.setEnabled(False)
                QWidget.setToolTip(control, UNAVAILABLE_REASON)
        if self.dialog_id == EVENTS_TAB_DIALOG_ID:
            widgets: dict[int, QWidget] = {identity: getattr(editor, name) for identity, name in EVENT_FIELDS.items()}
        else:
            widgets = {}
            for identity, name, axis in KEY_FIELDS[self.dialog_id]:
                if is_linked and name == "position":
                    name = "vector3"
                if table_row >= 0 and (name, axis) in editor.columns:
                    widgets[identity] = editor.table.cellWidget(table_row, editor.columns.index((name, axis)))
        for identity, widget in widgets.items():
            if widget is not None:
                self._place_editor(identity, widget)
        if self.dialog_id == FOG_KEYS_DIALOG_ID:
            editor.fog_colour.setFixedSize(self.controls[FOG_COLOUR_CONTROL_ID].size())
            self._place_editor(FOG_COLOUR_CONTROL_ID, editor.fog_colour)
        self._register_handlers(editor)
        return True

    def _place_editor(self, identity: int, widget: QWidget) -> None:
        parent: QWidget = widget.parentWidget()
        layout: QLayout | None = find_widget_layout(parent.layout(), widget)
        index: int = layout.indexOf(widget) if layout is not None else -1
        grid_position: tuple[int, int, int, int] | None = layout.getItemPosition(index) if isinstance(layout, QGridLayout) else None
        self.homes.append(EditorHome(widget, parent, layout, index, grid_position, QFont(widget.font())))
        placeholder: QWidget = self.controls[identity]
        widget.setParent(self)
        widget.setGeometry(placeholder.geometry())
        widget.setFont(QFont("MS Shell Dlg", SPIN_FONT_SIZE_PT if isinstance(widget, QAbstractSpinBox) else FONT_SIZE_PT))
        if isinstance(widget, QAbstractSpinBox):
            widget.setAlignment(Qt.AlignmentFlag.AlignCenter)
        widget.setProperty("originalControlId", identity)
        widget.show()
        placeholder.hide()
        self.controls[identity] = widget

    def _register_handlers(self, editor: CinematicsEditor | EventsEditor) -> None:
        buttons: list[QPushButton] = [widget for widget in self.controls.values() if isinstance(widget, QPushButton)]
        for button in buttons:
            if button is getattr(editor, "fog_colour", None):
                continue
            source: QPushButton = editor.add_button if button.text() == "Add" else editor.delete_button
            if button.text().startswith("Link"):
                source = editor.link_button
            self._button_sources[button] = source
            self._links.connect(button.clicked, source.click)
        self._refresh_button_states()

    def _refresh_button_states(self) -> None:
        for button, source in self._button_sources.items():
            button.setEnabled(source.isEnabled())
            button.setToolTip(source.toolTip())

    def release(self) -> None:
        self.restore_editors()
        self._links.release()
