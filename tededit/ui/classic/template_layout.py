"""Place Legacy controls from audited dialog units, with inline TED-Edit rows.
The generated table keeps resource parsing outside interface swaps and page visits.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from PySide6.QtCore import QRect, QSize
from PySide6.QtGui import QFont, QRegion
from PySide6.QtWidgets import QAbstractButton, QLabel, QGroupBox, QWidget

from .template_rectangles import ControlTemplate, DIALOGS

if TYPE_CHECKING:
    from .pane import ClassicPage, PageRow

HORIZONTAL_PX_PER_DU = 6 / 4
VERTICAL_PX_PER_DU = 13 / 8
PANE_WIDTH_PX = 278
FONT_SIZE_PT = 8
COMBO_HEIGHT_DU = 14
EXTRA_ROW_HEIGHT_PX = 28
EXTRA_LABEL_WIDTH_PX = 156
EXTRA_FIELD_X_PX = 174
EXTRA_FIELD_WIDTH_PX = 90
GROUP_MARGIN_PX = 12
GROUP_INSET_PX = 3
CINEMATIC_TABS_TOP_PX = 138
CINEMATIC_TABS_HEIGHT_PX = 354
GROUP_WIDTH_PX = PANE_WIDTH_PX - 2 * GROUP_INSET_PX
WATER_BUMP_HEADING_CONTROL_ID = 1151
WATER_WAVE_HEADING_CONTROL_ID = 1152
TRACK_INSTRUCTIONS_PREFIX = "Ctrl + Shift"
UNAVAILABLE_REASON = "Not available in TED-Edit"


def convert_rectangle(control: ControlTemplate) -> QRect:
    # Win32 combo templates include the drop-down height, not the closed field.
    height_du: int = COMBO_HEIGHT_DU if control.kind == "ComboBox" else control.height_du
    return QRect(round(control.x_du * HORIZONTAL_PX_PER_DU), round(control.y_du * VERTICAL_PX_PER_DU),
                 round(control.width_du * HORIZONTAL_PX_PER_DU), round(height_du * VERTICAL_PX_PER_DU))


@cache
def _dialog_rectangles(dialog_id: int) -> dict[int, QRect]:
    return {control.id: convert_rectangle(control) for control in DIALOGS[dialog_id]}


def template_rectangle(dialog_id: int, control_id: int) -> QRect:
    # Callers resize the minimap placeholder, so never expose the cached rectangle.
    return QRect(_dialog_rectangles(dialog_id)[control_id])


class TemplateLayout:
    def __init__(self, page: ClassicPage, body: QWidget) -> None:
        self.page: ClassicPage = page
        self.body: QWidget = body
        self.controls: tuple[ControlTemplate, ...] = DIALOGS[page.spec.dialog_id]
        self.statics: list[tuple[QWidget, QRect]] = []
        self.captions: list[tuple[QLabel, QRect]] = []
        self.group_rectangles: dict[str, QRect] = {}
        self.row_rectangles: dict[QWidget, QRect] = {}
        self.row_groups: dict[QWidget, str] = {}
        self.control_captions: dict[int, QLabel] = {}
        body.setFont(QFont("MS Shell Dlg", FONT_SIZE_PT))
        for control in self.controls:
            rectangle: QRect = convert_rectangle(control)
            if control.is_group:
                self.group_rectangles[control.caption] = rectangle
            elif control.kind == "Static" and control.caption:
                if page.spec.id == "tracks" and control.caption.startswith(TRACK_INSTRUCTIONS_PREFIX):
                    # The instructions widget replaces this static and needs its full template area.
                    self.group_rectangles[""] = rectangle
                    continue
                label: QLabel = QLabel(control.caption, body)
                label.setObjectName(f"templateStatic_{control.id}")
                self.captions.append((label, rectangle))
                if page.spec.id == "water" and control.id in (WATER_BUMP_HEADING_CONTROL_ID, WATER_WAVE_HEADING_CONTROL_ID):
                    page.water_headings["bump" if control.id == WATER_BUMP_HEADING_CONTROL_ID else "water"] = label
        if page.spec.id == "cinematics":
            self.group_rectangles[""] = QRect(0, CINEMATIC_TABS_TOP_PX, PANE_WIDTH_PX, CINEMATIC_TABS_HEIGHT_PX)
        for caption, rectangle in self.group_rectangles.items():
            if caption not in {group.label for group in page.spec.groups}:
                group: QGroupBox = QGroupBox(caption, body)
                self.statics.append((group, rectangle))

    def place_row(self, row: PageRow, group_name: str) -> None:
        self.row_groups[row.control] = group_name
        if row.spec.widget_id in ("cinematic_tracks", "track_instructions"):
            self.row_rectangles[row.control] = self.group_rectangles[""]
            return
        if row.spec.widget_id == "object_properties":
            self.row_rectangles[row.control] = QRect(0, 0, PANE_WIDTH_PX, 0)
            return
        if row.spec.control_id is None:
            return
        rectangle: QRect = template_rectangle(self.page.spec.dialog_id, row.spec.control_id)
        if row.spec.widget_id == "height_preview":
            from .height_preview import PREVIEW_SIZE_PX
            # The original sizes this SS_NOTIFY placeholder to its minimap at runtime.
            rectangle.setSize(QSize(PREVIEW_SIZE_PX, PREVIEW_SIZE_PX))
        if row.spec.widget_id == "slot_grid":
            from .slot_grid import CELL_SIZE_PX, SLOT_COLUMN_COUNT
            # The runtime picker is square; its template leaves room before Load/Save.
            rectangle.setHeight(CELL_SIZE_PX * SLOT_COLUMN_COUNT)
        self.row_rectangles[row.control] = rectangle
        if row.label is None:
            template: ControlTemplate = next(control for control in self.controls if control.id == row.spec.control_id)
            if template.kind == "Button" and isinstance(row.control, QAbstractButton):
                if template.caption:
                    row.control.setText(template.caption)
                return
        if row.spec.control_id in self.control_captions:
            # Tool-specific bindings occupy one original control and share its static caption.
            if row.label is not None:
                row.label.hide()
            row.label = self.control_captions[row.spec.control_id]
            return
        candidates: list[tuple[QLabel, QRect]] = [(label, rect) for label, rect in self.captions
            if label.text().rstrip(": ") == row.spec.label.rstrip(": ")]
        if not candidates:
            if row.label is not None:
                row.label.setProperty("templateCaption", False)
                row.label.hide()
            return
        label, caption_rectangle = min(candidates, key=lambda item: abs(item[1].top() - rectangle.top()))
        self.captions.remove((label, caption_rectangle))
        # Swatches inherit QPushButton but their captions are separate statics.
        # One-line template statics also keep trailing punctuation from wrapping
        # below the original caption rectangle, unlike generic row labels.
        row.label = label
        self.control_captions[row.spec.control_id] = label
        label.setBuddy(row.control)
        label.setProperty("templateCaption", label.text())
        self.statics.append((label, caption_rectangle))

    def apply(self) -> None:
        shifts: list[tuple[int, int]] = []
        bottom_px = 0
        for group_index, spec in enumerate(self.page.spec.groups):
            group: QGroupBox = self.page.groups[spec.label]
            if spec.show_when is not None and self.page.pane.shell.window.controllers.tool() not in spec.show_when:
                continue
            original: QRect | None = self.group_rectangles.get(spec.label)
            rows: list[PageRow] = [row for row in self.page.rows if self.row_groups.get(row.control) == spec.label]
            is_inserted: bool = original is None
            if original is None:
                following: QRect | None = next((self.group_rectangles[group.label]
                    for group in self.page.spec.groups[group_index + 1:] if group.label in self.group_rectangles), None)
                anchor_px: int = following.top() if following is not None else bottom_px
                original = QRect(GROUP_INSET_PX, anchor_px, GROUP_WIDTH_PX, GROUP_MARGIN_PX)
                shift_px = sum(amount for threshold, amount in shifts if anchor_px >= threshold)
            else:
                shift_px = sum(amount for threshold, amount in shifts if original.top() >= threshold)
            rectangle: QRect = original.translated(0, shift_px)
            next_top_px: int = rectangle.bottom() + 1
            for row in rows:
                if row.control in self.row_rectangles:
                    next_top_px += self._place_mapped_row(row, rectangle, shift_px, shifts)
                    continue
                if row.control.isHidden():
                    continue
                height_px: int = max(EXTRA_ROW_HEIGHT_PX, row.control.minimumSizeHint().height())
                row.control.setGeometry(EXTRA_FIELD_X_PX, next_top_px, EXTRA_FIELD_WIDTH_PX, height_px)
                if row.label is not None:
                    row.label.setGeometry(GROUP_MARGIN_PX, next_top_px, EXTRA_LABEL_WIDTH_PX, height_px)
                next_top_px += height_px
            added_height_px: int = next_top_px - rectangle.bottom() - 1
            rectangle.setHeight(rectangle.height() + added_height_px)
            group.setGeometry(rectangle)
            group.lower()
            if is_inserted:
                shifts.append((original.top(), rectangle.height()))
            elif added_height_px:
                shifts.append((original.bottom(), added_height_px))
            bottom_px = max(bottom_px, rectangle.bottom() + GROUP_MARGIN_PX)
        for label, original in (*self.statics, *self.captions):
            shift_px = sum(amount for threshold, amount in shifts if original.top() >= threshold)
            label.setGeometry(original.translated(0, shift_px))
            bottom_px = max(bottom_px, label.geometry().bottom() + GROUP_MARGIN_PX)
            if isinstance(label, QGroupBox):
                label.lower()
        self.body.setMinimumSize(PANE_WIDTH_PX, bottom_px)

    def _place_mapped_row(self, row: PageRow, group_rectangle: QRect, shift_px: int,
                          shifts: list[tuple[int, int]]) -> int:
        row.control.setGeometry(self.row_rectangles[row.control].translated(0, shift_px))
        if row.spec.widget_id == "object_properties":
            self._place_object_properties(row, shifts)
        if row.spec.widget_id != "cinematic_tracks":
            return 0
        height_px: int = max(group_rectangle.height(), row.control.minimumSizeHint().height())
        row.control.resize(PANE_WIDTH_PX, height_px)
        return height_px - group_rectangle.height()

    def _place_object_properties(self, row: PageRow, shifts: list[tuple[int, int]]) -> None:
        from .pages import OBJECT_PROPERTY_IDS

        row.control.setGeometry(0, 0, PANE_WIDTH_PX, self.group_rectangles["Selected Object"].bottom() + sum(amount for _threshold, amount in shifts))
        mask: QRegion = QRegion()
        for name, identity in OBJECT_PROPERTY_IDS.items():
            control: QWidget = row.control.template_controls[name]
            original: QRect = template_rectangle(self.page.spec.dialog_id, identity)
            shift_px: int = sum(amount for threshold, amount in shifts if original.top() >= threshold)
            control.setGeometry(original.translated(0, shift_px))
            mask |= QRegion(control.geometry())
        row.control.setMask(mask)
