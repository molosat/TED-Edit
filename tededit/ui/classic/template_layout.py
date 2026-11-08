"""Place Legacy controls from audited dialog units, with trailing TED-Edit rows.
The generated table keeps resource parsing outside interface swaps and page visits.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QFont, QRegion
from PySide6.QtWidgets import QAbstractButton, QLabel, QGroupBox, QWidget

from .template_rectangles import ControlTemplate, DIALOGS

if TYPE_CHECKING:
    from .pane import ClassicPage, PageRow

# LF9 measurements are physical pixels in the 150 percent captures.
CAPTURE_SCALE_RATIO = 1.5
NUMERIC_ROW_PITCH_CAPTURE_PX = 38
NUMERIC_ROW_PITCH_DU = 16
HORIZONTAL_PX_PER_DU = 6 / 4
VERTICAL_PX_PER_DU = NUMERIC_ROW_PITCH_CAPTURE_PX / CAPTURE_SCALE_RATIO / NUMERIC_ROW_PITCH_DU
# Dock separation and the viewport surround also consume horizontal space.
PANE_DOCK_CHROME_CAPTURE_PX = 8
PANE_FOOTPRINT_PX = round((287 - PANE_DOCK_CHROME_CAPTURE_PX) / CAPTURE_SCALE_RATIO)
NUMERIC_FIELD_HEIGHT_PX = round(34 / CAPTURE_SCALE_RATIO)
COMBO_CLOSED_HEIGHT_PX = round(27 / CAPTURE_SCALE_RATIO)
TEXTURE_CELL_WIDTH_PX = 48 / CAPTURE_SCALE_RATIO
TEXTURE_CELL_HEIGHT_PX = 44.5 / CAPTURE_SCALE_RATIO
TEXTURE_IMAGE_WIDTH_PX = 40 / CAPTURE_SCALE_RATIO
TEXTURE_IMAGE_HEIGHT_PX = 37 / CAPTURE_SCALE_RATIO
TEXTURE_GRID_HEIGHT_PX = round(356 / CAPTURE_SCALE_RATIO)
TEXTURE_SELECTION_WIDTH_PX = 4 / CAPTURE_SCALE_RATIO
DECAL_CELL_SIZE_PX = 64 / CAPTURE_SCALE_RATIO
DECAL_SELECTION_WIDTH_PX = 1 / CAPTURE_SCALE_RATIO
BRUSH_PATTERN_WIDTH_PX = round(28 / CAPTURE_SCALE_RATIO)
BRUSH_PATTERN_HEIGHT_PX = round(32 / CAPTURE_SCALE_RATIO)
TREE_ROW_PITCH_PX = 22 / CAPTURE_SCALE_RATIO
TREE_ROW_HEIGHT_PX = round(TREE_ROW_PITCH_PX)
TREE_BRANCH_SIZE_PX = round(13 / CAPTURE_SCALE_RATIO)
ZONE_ROW_PITCH_PX = 19 / CAPTURE_SCALE_RATIO
ZONE_ROW_HEIGHT_PX = round(ZONE_ROW_PITCH_PX)
CONNECTION_TYPE_WIDTH_PX = round(144 / CAPTURE_SCALE_RATIO)
HINT_HEADER_HEIGHT_PX = round(26 / CAPTURE_SCALE_RATIO)
ZONE_SWATCH_WIDTH_PX = round(138 / CAPTURE_SCALE_RATIO)
ZONE_SWATCH_HEIGHT_PX = round(30 / CAPTURE_SCALE_RATIO)
ZONE_SWATCH_BEVEL_PX = round(3 / CAPTURE_SCALE_RATIO)
CINEMATIC_TAB_WIDTH_PX = round(206 / CAPTURE_SCALE_RATIO)
CINEMATIC_TAB_ROW_COUNT = 3
CINEMATIC_TAB_ROW_HEIGHT_PX = round(25 / CAPTURE_SCALE_RATIO)
CINEMATIC_TAB_LEFT_PX = round(68 / CAPTURE_SCALE_RATIO)
CINEMATIC_TAB_TOP_PX = round(137 / CAPTURE_SCALE_RATIO)
CINEMATIC_EDITOR_VISIBLE_HEIGHT_PX = round(274 / CAPTURE_SCALE_RATIO)
CINEMATIC_STRIP_WIDTH_PX = round(56 / CAPTURE_SCALE_RATIO)
CINEMATIC_BEVEL_WIDTH_PX = round(3 / CAPTURE_SCALE_RATIO)
TIMELINE_THUMB_WIDTH_PX = round(23 / CAPTURE_SCALE_RATIO)
TIMELINE_THUMB_HEIGHT_PX = round(15 / CAPTURE_SCALE_RATIO)
READOUT_FACE_COLOUR = "#f0f0f0"
PANE_WIDTH_PX = 278
FONT_SIZE_PT = 8
COMBO_HEIGHT_DU = 14
EXTRA_ROW_HEIGHT_PX = 28
EXTRA_LABEL_WIDTH_PX = 156
EXTRA_FIELD_X_PX = 174
EXTRA_FIELD_WIDTH_PX = 90
GROUP_MARGIN_PX = 12
GROUP_INSET_PX = 3
CINEMATIC_TABS_TOP_PX = CINEMATIC_TAB_TOP_PX
CINEMATIC_TABS_HEIGHT_PX = CINEMATIC_TAB_ROW_HEIGHT_PX * CINEMATIC_TAB_ROW_COUNT + CINEMATIC_EDITOR_VISIBLE_HEIGHT_PX
GROUP_WIDTH_PX = PANE_WIDTH_PX - 2 * GROUP_INSET_PX
WATER_BUMP_HEADING_CONTROL_ID = 1151
WATER_WAVE_HEADING_CONTROL_ID = 1152
TRACK_INSTRUCTIONS_PREFIX = "Ctrl + Shift"
UNAVAILABLE_REASON = "Not available in TED-Edit"
TEMPLATE_CAPTION_OVERRIDES: dict[tuple[str, int], str] = {
    ("texture", 1067): "Tilt",
    ("environment", 1010): "Tilt",
    ("environment", 1013): "Tilt Angle",
    ("environment", 1016): "Tilt Angle",
}


def is_blank_template_group(page_id: str, group_label: str) -> bool:
    # The original Zones page has no group frame or caption around AI Zone Editing.
    return (page_id == "zones") and (group_label == "AI Zone Editing")


def convert_rectangle(control: ControlTemplate) -> QRect:
    # Win32 combo templates include the drop-down height, not the closed field.
    height_px: int = round(control.height_du * VERTICAL_PX_PER_DU)
    if control.kind == "ComboBox":
        height_px = COMBO_CLOSED_HEIGHT_PX
    elif control.kind == "PGSpeedSpin":
        height_px = NUMERIC_FIELD_HEIGHT_PX
    return QRect(round(control.x_du * HORIZONTAL_PX_PER_DU), round(control.y_du * VERTICAL_PX_PER_DU),
                 round(control.width_du * HORIZONTAL_PX_PER_DU), height_px)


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
                from .pages import EXTRA_TEMPLATE_CAPTIONS
                if control.caption in EXTRA_TEMPLATE_CAPTIONS.get(page.spec.id, ()):
                    continue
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
        if row.spec.template_extra:
            return
        if row.spec.widget_id in ("cinematic_tracks", "track_instructions"):
            self.row_rectangles[row.control] = self.group_rectangles[""]
            return
        if row.spec.widget_id == "object_properties":
            self.row_rectangles[row.control] = QRect(0, 0, PANE_WIDTH_PX, 0)
            return
        if row.spec.control_id is None:
            return
        rectangle: QRect = template_rectangle(self.page.spec.dialog_id, row.spec.control_id)
        if row.spec.widget_id == "zone_colour":
            rectangle.setSize(QSize(ZONE_SWATCH_WIDTH_PX, ZONE_SWATCH_HEIGHT_PX))
        if row.spec.widget_id == "cinematic_key_strip":
            rectangle.setWidth(CINEMATIC_STRIP_WIDTH_PX)
        if row.spec.widget_id == "height_preview":
            from .height_preview import PREVIEW_WIDTH_PX, PREVIEW_HEIGHT_PX
            # The original sizes this SS_NOTIFY placeholder to its minimap at runtime.
            rectangle.setSize(QSize(PREVIEW_WIDTH_PX, PREVIEW_HEIGHT_PX))
        if row.spec.widget_id == "slot_grid":
            rectangle.setHeight(TEXTURE_GRID_HEIGHT_PX)
        self.row_rectangles[row.control] = rectangle
        if row.label is None:
            template: ControlTemplate = next(control for control in self.controls if control.id == row.spec.control_id)
            if template.kind == "Button" and isinstance(row.control, QAbstractButton):
                if template.caption and row.key != "tracks.texture":
                    row.control.setText(template.caption)
                    return
        if row.spec.control_id in self.control_captions:
            # Tool-specific bindings occupy one original control and share its static caption.
            if row.label is not None:
                row.label.hide()
            row.label = self.control_captions[row.spec.control_id]
            return
        caption_match: str = "U Scroll" if row.key == "tracks.u_scroll" else row.spec.label
        candidates: list[tuple[QLabel, QRect]] = [(label, rect) for label, rect in self.captions
            if label.text().rstrip(": ") == caption_match.rstrip(": ")]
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
        original_caption: str = label.text()
        if row.key == "tracks.u_scroll":
            original_caption = "U"
        else:
            original_caption = TEMPLATE_CAPTION_OVERRIDES.get(
                (self.page.spec.id, row.spec.control_id), original_caption)
        label.setProperty("templateCaption", original_caption)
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
                header_height_px: int = 0 if spec.show_when is not None else GROUP_MARGIN_PX
                original = QRect(GROUP_INSET_PX, anchor_px, GROUP_WIDTH_PX, header_height_px)
                # bottom_px already includes earlier extras; only template anchors need shifts.
                shift_px = (sum(amount for threshold, amount in shifts if anchor_px >= threshold)
                    if following is not None else 0)
            else:
                shift_px = sum(amount for threshold, amount in shifts if original.top() >= threshold)
            rectangle: QRect = original.translated(0, shift_px)
            next_top_px: int = rectangle.bottom() + 1
            for row in rows:
                if row.control in self.row_rectangles:
                    self._place_mapped_row(row, rectangle, shift_px, shifts)
                    continue
                if row.control.isHidden():
                    continue
                height_px: int = max(EXTRA_ROW_HEIGHT_PX, row.control.minimumSizeHint().height())
                if row.spec.widget_id == "cinematic_extras":
                    row.control.setGeometry(GROUP_MARGIN_PX, next_top_px, PANE_WIDTH_PX - 2 * GROUP_MARGIN_PX, height_px)
                else:
                    row.control.setGeometry(EXTRA_FIELD_X_PX, next_top_px, EXTRA_FIELD_WIDTH_PX, height_px)
                if row.label is not None:
                    row.label.setGeometry(GROUP_MARGIN_PX, next_top_px, EXTRA_LABEL_WIDTH_PX, height_px)
                next_top_px += height_px
            added_height_px: int = next_top_px - rectangle.bottom() - 1
            rectangle.setHeight(rectangle.height() + added_height_px)
            group.setGeometry(rectangle)
            # Blank template regions position content; they are not group frames.
            if not spec.label or is_blank_template_group(self.page.spec.id, spec.label):
                group.hide()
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
            if self.page.spec.id == "cinematics" and isinstance(label, QLabel):
                # Win32 statics cover the overlapping tab lettering in the original.
                if label.text() in ("Start Frame", "End Frame"):
                    label.setAutoFillBackground(True)
                label.raise_()
            if isinstance(label, QGroupBox):
                label.lower()
        if self.page.spec.id == "cinematics":
            # The original strip occludes tabs, while the Camera editor covers the strip.
            from .cinematic import CinematicTracks

            host: CinematicTracks = self.page.controls["cinematics.slot"][0]
            self.page.controls["cinematic_key_strip"][0].raise_()
            host.template_page.setParent(self.body)
            host.template_page.move(host.x() + CINEMATIC_TAB_LEFT_PX, host.y() + CINEMATIC_TAB_ROW_HEIGHT_PX * CINEMATIC_TAB_ROW_COUNT)
            host.template_page.raise_()
            host.template_page.show()
        if "TED-Edit" in self.page.groups:
            extra_group: QGroupBox = self.page.groups["TED-Edit"]
            extra_group.resize(extra_group.width(), bottom_px - extra_group.y())
        self.body.setMinimumSize(PANE_WIDTH_PX, bottom_px)

    def _place_mapped_row(self, row: PageRow, group_rectangle: QRect, shift_px: int,
                          shifts: list[tuple[int, int]]) -> None:
        row.control.setGeometry(self.row_rectangles[row.control].translated(0, shift_px))
        if row.spec.widget_id == "track_instructions":
            row.control.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            row.control.setWordWrap(False)
        if row.spec.widget_id == "object_properties":
            self._place_object_properties(row, shifts)
        if row.spec.widget_id != "cinematic_tracks":
            return
        row.control.resize(PANE_WIDTH_PX, group_rectangle.height())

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
