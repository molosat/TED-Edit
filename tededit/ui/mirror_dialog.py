"""Mirror map half (Phase 7 W4, J13): the mode, the source side, the seam
and Team_NN renumbering, with the object counts stated before it runs."""

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QSpinBox, QVBoxLayout,
)

from .. import symmetry

MODE_LABELS = {"X": "X (left ↔ right)", "Y": "Y (top ↔ bottom)", "Diagonal": "Diagonal (x ↔ y)",
               "180°": "180° (rotate about the centre)", "4-way": "4-way (X and Y)"}
SOURCE_LABELS = {"left": "Left half", "right": "Right half", "bottom": "Bottom half", "top": "Top half",
                 "top-left": "Top-left triangle", "bottom-right": "Bottom-right triangle"}
BOUNDS_WARNING = ("The playable bounds are not symmetric about the grid centre: the mirrored half "
                  "will not match the playable area")


def _plural(count, one, many):
    return f"{count} {one if count == 1 else many}"


def source_label(mode, source):
    if mode == "4-way":
        return f"{source.capitalize()} quadrant"
    return SOURCE_LABELS.get(source, source)


class MirrorDialog(QDialog):
    def __init__(self, document, parent=None):
        super().__init__(parent)
        self.document = document
        self.setWindowTitle("Mirror Map Half")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.mode = QComboBox()
        for mode in symmetry.HALF_SOURCES:
            self.mode.addItem(MODE_LABELS[mode], mode)
            usable, reason = symmetry.available(mode, document.width, document.height)
            if not usable:
                item = self.mode.model().item(self.mode.count() - 1)
                item.setEnabled(False)
                item.setToolTip(reason)
        self.source = QComboBox()
        self.seam = QSpinBox()
        self.seam.setRange(0, 16)
        self.seam.setValue(4)
        self.seam.setSuffix(" vertices")
        self.seam.setToolTip("Smooth the heights this many vertices either side of each axis (0 leaves the seam)")
        self.renumber = QCheckBox("Renumber Team_NN types")
        self.renumber.setChecked(True)
        self.renumber.setToolTip("Copies of Team_NN markers become the next teams (needs the game XML)")
        form.addRow("Mirror", self.mode)
        form.addRow("Copy from", self.source)
        form.addRow("Seam smoothing", self.seam)
        layout.addLayout(form)
        layout.addWidget(self.renumber)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.not_mirrored = QLabel(
            "Not mirrored: " + ", ".join(symmetry.NOT_MIRRORED)
            + ". Start positions follow from the Team markers at save. Props turn; they are not flipped.")
        self.not_mirrored.setWordWrap(True)
        layout.addWidget(self.not_mirrored)
        self.warning = QLabel(BOUNDS_WARNING)
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("color: #c06000;")
        layout.addWidget(self.warning)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.source.currentIndexChanged.connect(self._update)
        self._mode_changed()

    def set_choice(self, mode, source):
        self.mode.setCurrentIndex(self.mode.findData(mode))
        self.source.setCurrentIndex(self.source.findData(source))
        self._update()

    def values(self):
        return {"mode": self.mode.currentData(), "source": self.source.currentData(),
                "seam": self.seam.value(), "renumber": self.renumber.isChecked()}

    def _mode_changed(self, _index=None):
        mode = self.mode.currentData()
        self.source.blockSignals(True)
        self.source.clear()
        for source in symmetry.HALF_SOURCES.get(mode, ()):
            self.source.addItem(source_label(mode, source), source)
        self.source.blockSignals(False)
        self._update()

    def _update(self, _index=None):
        doc, mode, source = self.document, self.mode.currentData(), self.source.currentData()
        reason = symmetry.check_half(mode, source, doc.width, doc.height)
        ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setEnabled(not reason)
        ok.setToolTip(reason)
        if reason:
            self.summary.setText(reason)
            self.warning.setVisible(False)
            return
        plan = doc.mirror_plan(mode, source)
        text = (f"{_plural(len(plan.deleted), 'object', 'objects')} on the other side will be deleted; "
                f"{_plural(plan.sources, 'object', 'objects')} will be copied as "
                f"{_plural(len(plan.copies), 'copy', 'copies')}.")
        if plan.off_grid:
            text += f" {_plural(plan.off_grid, 'copy falls', 'copies fall')} off the map and will be skipped."
        self.summary.setText(text + " One Undo restores everything.")
        self.warning.setVisible(not doc.mirror_bounds_symmetric(mode))
