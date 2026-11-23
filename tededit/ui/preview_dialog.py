"""Review the exact map preview image and its destination before exporting; with
a Rendered image (or the reason there is none) the reviewer picks Rendered or
Flat, and a space map offers Rendered only. It does not render or write anything;
MainWindow's exports do both."""

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QRadioButton,
                               QVBoxLayout, QWidget)

THUMBNAIL_SIZE_PX = 384


class PreviewDialog(QDialog):
    def __init__(self, rgba: np.ndarray | None, path: Path, parent: QWidget | None = None, *,
                 rendered_rgba: np.ndarray | None = None, rendered_unavailable: str = "",
                 flat_unavailable: str = "") -> None:
        """rgba is the Flat image, or None with flat_unavailable as the reason
        (then rendered_rgba must be given)."""
        super().__init__(parent)
        self.setWindowTitle("Export map preview")
        self._flat_rgba: np.ndarray | None = rgba
        self._rendered_rgba: np.ndarray | None = rendered_rgba
        layout = QVBoxLayout(self)
        self._thumbnail = QLabel()
        self._thumbnail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._thumbnail)
        self.rendered_choice = QRadioButton("Rendered")
        self.flat_choice = QRadioButton("Flat")
        layout.addLayout(self._build_switch(rendered_unavailable, flat_unavailable))
        self.rendered_choice.toggled.connect(self._on_rendered_choice_toggled)
        # The TGA map preview has no Rendered source, so it keeps the plain dialog.
        has_switch: bool = rendered_rgba is not None or bool(rendered_unavailable)
        self.rendered_choice.setVisible(has_switch)
        self.flat_choice.setVisible(has_switch)
        self._show_thumbnail()
        destination = QLabel(str(path))
        destination.setWordWrap(True)
        destination.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(destination)
        self.replace = QCheckBox("Replace the existing map preview")
        self.replace.setVisible(path.exists())
        layout.addWidget(self.replace)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("Export")
        buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(not path.exists())
        self.replace.toggled.connect(buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _build_switch(self, rendered_unavailable: str, flat_unavailable: str) -> QHBoxLayout:
        """Rendered is the default when it exists; otherwise it is greyed out
        with the reason as its tooltip and Flat is chosen. A missing Flat is
        greyed out the same way."""
        switch = QHBoxLayout()
        switch.addWidget(self.rendered_choice)
        switch.addWidget(self.flat_choice)
        switch.addStretch()
        if self._rendered_rgba is None:
            self.rendered_choice.setEnabled(False)
            self.rendered_choice.setToolTip(rendered_unavailable)
            self.flat_choice.setChecked(True)
        else:
            self.rendered_choice.setChecked(True)
        if self._flat_rgba is None:
            self.flat_choice.setEnabled(False)
            self.flat_choice.setToolTip(flat_unavailable)
        return switch

    def _on_rendered_choice_toggled(self, _checked: bool) -> None:
        self._show_thumbnail()

    def _show_thumbnail(self) -> None:
        pixels: np.ndarray = np.ascontiguousarray(self.image)
        height, width = pixels.shape[:2]
        image = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_RGBA8888).copy()
        self._thumbnail.setPixmap(QPixmap.fromImage(image).scaled(
            THUMBNAIL_SIZE_PX, THUMBNAIL_SIZE_PX,
            Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    @property
    def image(self) -> np.ndarray:
        """The chosen source's RGBA array, the one to export."""
        if self.rendered_choice.isChecked():
            assert self._rendered_rgba is not None, "Rendered is checked only when a Rendered image was given"
            return self._rendered_rgba
        assert self._flat_rgba is not None, "Flat is checked only when a Flat image was given"
        return self._flat_rgba

    @property
    def overwrite(self) -> bool:
        return self.replace.isChecked()
