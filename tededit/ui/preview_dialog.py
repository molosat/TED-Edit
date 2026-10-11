"""Review the exact lobby image and its destination before exporting."""

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QLabel, QVBoxLayout


class PreviewDialog(QDialog):
    def __init__(self, rgba, path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export lobby preview")
        layout = QVBoxLayout(self)
        data = np.ascontiguousarray(rgba)
        h, w = data.shape[:2]
        image = QImage(data.data, w, h, data.strides[0], QImage.Format.Format_RGBA8888).copy()
        preview = QLabel()
        preview.setPixmap(QPixmap.fromImage(image).scaled(384, 384,
                          Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(preview)
        destination = QLabel(str(path))
        destination.setWordWrap(True)
        destination.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(destination)
        self.replace = QCheckBox("Replace the existing lobby preview")
        self.replace.setVisible(path.exists())
        layout.addWidget(self.replace)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("Export")
        buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(not path.exists())
        self.replace.toggled.connect(buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @property
    def overwrite(self):
        return self.replace.isChecked()
