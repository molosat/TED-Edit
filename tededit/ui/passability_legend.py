"""The passability legend with the classes each code blocks (Phase 8 X2):
Modern's Layers tab shows it below the layer form; Legacy's Layers dock
shows the same rows in its own legend."""

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ..locomotion import legend_rows
from ..raster import PASSABILITY_COLOURS


def legend_label(text, colour=None, tooltip=None, parent=None):
    """A legend row: a colour bar beside the text, or plain (wrapped) text."""
    label = QLabel(text, parent)
    if colour is not None:
        r, g, b = colour
        label.setStyleSheet(f"border-left: 12px solid rgb({r},{g},{b}); padding-left: 5px;")
    else:
        label.setWordWrap(True)
    label.setToolTip(tooltip or text)
    return label


def passability_rows():
    """(text, colour or None, tooltip) per legend row."""
    return tuple((row.text, None if row.code is None else tuple(int(c) for c in PASSABILITY_COLOURS[row.code][:3]),
                  row.tooltip) for row in legend_rows())


class PassabilityLegend(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("passabilityLegend")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for text, colour, tooltip in passability_rows():
            layout.addWidget(legend_label(text, colour, tooltip, self))
