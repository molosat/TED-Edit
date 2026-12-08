"""Provide Modern viewport hint copy and its action buttons.
The shell owns tool state and handles the actions.
"""

from dataclasses import dataclass
from enum import Enum, auto

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QPushButton, QWidget

from ...controllers.features import ZONE_MODE_STATUS
from ...controllers.shaping import MASK_TIP
from ...controllers.terrain import MASK_POLYGON_TOOL, POLYGON_FILLS, POLYGON_TIP
from ..theme.widgets import ElidedLabel
from .context_bar import HINTS


PILL_MAX_WIDTH_PX = 560
BRUSH_HINTS: dict[str, str] = {
    "Raise": "Drag to raise the ground. Ctrl lowers.",
    "Lower": "Drag to lower the ground.",
    "Smooth": "Drag to smooth bumps.",
    "Flatten": "Drag to flatten to the height under the first click.",
    "Set height": "Drag to set the ground to the chosen height.",
    "Noise": "Drag to roughen the ground.",
    "Terrace": "Drag to cut terraces.",
}
SHAPE_TOOLS_WITH_ENDPOINTS = ("Ramp", "Plateau")
TOOL_HINTS: dict[str, str] = {
    "Stamp": "Click to stamp.",
    "Path": "Click points along the path.",
    "Paint texture": "Pick a slot, then drag on the map.",
    "Paint passability": "Drag to paint passability. Middle-drag erases.",
}
OBJECT_HINTS: dict[str, str] = {
    "Select": "Click or drag to select",
    "Place": "Click to place · Shift+wheel changes type",
    "Eyedropper": "Click an object to sample its type",
    "Ruler": "Click two points to measure · Esc clears",
    "Spline": "Click to add points · Enter places · Esc cancels",
}
SCATTER_HINTS: dict[str, str] = {
    "Brush": "Drag to scatter",
    "Ring": "Click centre and edge · Enter places · Esc cancels",
    "Polygon": "Click corners · Enter places · Esc cancels",
    "Rectangle": "Drag opposite corners · Enter places · Esc cancels",
}
POLYGON_HINTS: dict[str, str] = {
    MASK_POLYGON_TOOL: MASK_TIP,
    **dict.fromkeys(POLYGON_FILLS.values(), POLYGON_TIP),
}
DRAFT_HINT = "Enter applies, Backspace removes the last point."
TRACK_DRAFT_HINT = "Click to add points · Enter finishes · Esc cancels"


class PillMode(Enum):
    HIDDEN = auto()
    DONE = auto()
    DRAFT = auto()


@dataclass(frozen=True)
class HintState:
    text: str
    mode: PillMode


def describe_hint(
    tool: str,
    objects_mode: str,
    chosen_type: str,
    is_draft_pending: bool,
    refusal: str,
    *,
    scatter_shape: str = "Brush",
    zone_mode: str = "",
) -> HintState:
    if refusal:
        return HintState(refusal, PillMode.DONE)
    if tool in POLYGON_HINTS:
        return HintState(POLYGON_HINTS[tool], PillMode.DRAFT if is_draft_pending else PillMode.DONE)
    if is_draft_pending:
        return HintState(TRACK_DRAFT_HINT if tool == "Tracks" else DRAFT_HINT, PillMode.DRAFT)
    if tool == "Select" and objects_mode == "Select":
        return HintState("", PillMode.HIDDEN)
    if tool in BRUSH_HINTS:
        return HintState(BRUSH_HINTS[tool], PillMode.DONE)
    if tool in SHAPE_TOOLS_WITH_ENDPOINTS:
        return HintState(f"Click where the {tool.lower()} starts, then where it ends.", PillMode.DONE)
    if tool in TOOL_HINTS:
        return HintState(TOOL_HINTS[tool], PillMode.DONE)
    is_placing: bool = tool == "Place" and objects_mode in ("", "Place")
    if is_placing and chosen_type:
        return HintState(f"Click to place {chosen_type}.", PillMode.DONE)
    if is_placing:
        return HintState(OBJECT_HINTS["Place"], PillMode.DONE)

    # A local import avoids a cycle when ModernShell imports the pill.
    from .modern import ENTRY_CONTROLLERS

    controller_id: str = ENTRY_CONTROLLERS.get(tool, tool)
    if controller_id == "zones":
        return HintState(ZONE_MODE_STATUS.get(zone_mode, HINTS["zones"]), PillMode.DONE)
    if controller_id == "objects" or tool == "Place":
        if objects_mode == "Scatter":
            return HintState(SCATTER_HINTS[scatter_shape], PillMode.DONE)
        return HintState(OBJECT_HINTS.get(objects_mode, ""), PillMode.DONE)
    return HintState(HINTS.get(controller_id, ""), PillMode.DONE)


class HintPill(QFrame):
    # emitted on click; ModernShell listens
    done_clicked = Signal()
    # emitted on click; ModernShell listens
    apply_clicked = Signal()
    # emitted on click; ModernShell listens
    cancel_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("hintPill")
        self.setMaximumWidth(PILL_MAX_WIDTH_PX)

        row: QHBoxLayout = QHBoxLayout(self)
        self.text: ElidedLabel = ElidedLabel(self)
        self.text.setObjectName("hintPillText")
        row.addWidget(self.text, 1)

        self.done: QPushButton = QPushButton("Done  Esc", self)
        self.apply: QPushButton = QPushButton("Apply  Enter", self)
        self.cancel: QPushButton = QPushButton("Cancel  Esc", self)
        self.done.setObjectName("hintPillDone")
        self.apply.setObjectName("hintPillApply")
        self.cancel.setObjectName("hintPillCancel")
        for button in (self.done, self.apply, self.cancel):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            row.addWidget(button)

        self._register_handlers()
        self.show_state(HintState("", PillMode.HIDDEN))

    def _register_handlers(self) -> None:
        self.done.clicked.connect(self.done_clicked)
        self.apply.clicked.connect(self.apply_clicked)
        self.cancel.clicked.connect(self.cancel_clicked)

    def show_state(self, state: HintState) -> None:
        self.text.setText(state.text)
        self.text.setVisible(bool(state.text))
        is_draft: bool = state.mode is PillMode.DRAFT
        self.done.setVisible(state.mode is PillMode.DONE)
        self.apply.setVisible(is_draft)
        self.cancel.setVisible(is_draft)
        self.setVisible(state.mode is not PillMode.HIDDEN)
