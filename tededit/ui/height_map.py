"""Height Map panel; PNG decoding/encoding stays outside the format kernel."""

from pathlib import Path

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtGui import QImage, qAlpha, qRed
from PySide6.QtWidgets import (QDoubleSpinBox, QFileDialog, QFormLayout,
                             QGroupBox, QPushButton, QVBoxLayout)

from .. import kernel


class HeightMapPanel(QGroupBox):
    message = Signal(str)

    def __init__(self, parent=None):
        super().__init__("Height Map", parent)
        self.document = None
        self.minimum, self.maximum = QDoubleSpinBox(), QDoubleSpinBox()
        form = QFormLayout()
        for label, spin in (("Min", self.minimum), ("Max", self.maximum)):
            spin.setDecimals(3)
            spin.setKeyboardTracking(False)
            form.addRow(label, spin)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        self.load_button = QPushButton("Load...")
        self.recompute_button = QPushButton("Recompute")
        self.export_button = QPushButton("Export PNG...")
        for button in (self.load_button, self.recompute_button, self.export_button):
            layout.addWidget(button)
        self.load_button.clicked.connect(self.load)
        self.recompute_button.clicked.connect(self.recompute)
        self.export_button.clicked.connect(self.export)
        self.configure(None)

    def configure(self, document):
        self.document = document
        self.refresh()

    def set_available(self):
        doc = self.document
        self.setEnabled(bool(doc is not None and doc.editable and doc.kind == "land"
                             and doc.history.stroke is None))

    def refresh(self):
        self.set_available()
        doc = self.document
        if doc is None or not doc.editable or doc.kind != "land":
            for spin in (self.minimum, self.maximum):
                spin.setValue(0)
            return
        try:
            limits = doc.height_range()
        except Exception as exc:
            self.message.emit(kernel.error_message(exc))
            return
        for spin, value in zip((self.minimum, self.maximum), limits):
            spin.setRange(-32768 * doc.height_scale, 32767 * doc.height_scale)
            spin.setValue(float(value))

    def load(self, _checked=False):
        if not self.isEnabled():
            return False
        path, _ = QFileDialog.getOpenFileName(self, "Load height map", "", "PNG images (*.png)")
        if not path:
            return False
        try:
            # Qt can down-convert some 16-bit PNGs, so check the source IHDR
            # as well as the decoded format before extracting 8-bit qRed.
            with Path(path).open("rb") as source:
                header = source.read(25)
            image = QImage(path)
            if image.isNull():
                raise kernel.WriteRefusal("invalid-image", "Could not decode the height map PNG")
            if ((header[:8] == b"\x89PNG\r\n\x1a\n" and len(header) == 25 and header[24] == 16)
                    or image.format() in (QImage.Format.Format_Grayscale16,
                                          QImage.Format.Format_RGBX64,
                                          QImage.Format.Format_RGBA64,
                                          QImage.Format.Format_RGBA64_Premultiplied)):
                raise kernel.WriteRefusal("invalid-image", "Height maps require 8-bit channels; 16-bit images are unsupported")
            red = np.empty((image.height(), image.width()), dtype=np.uint8)
            for y in range(image.height()):
                for x in range(image.width()):
                    pixel = image.pixel(x, y)
                    if qAlpha(pixel) != 255:
                        raise kernel.WriteRefusal("invalid-image", "Height maps must be opaque; the PNG contains non-opaque alpha")
                    red[y, x] = qRed(pixel)
            changed, resized = self.document.load_height_map(red, self.minimum.value(), self.maximum.value())
            if resized:
                self.message.emit(f"Height map loaded; map resized to {self.document.width} x "
                                  f"{self.document.height} vertices to fit the image; "
                                  "passability reset to Steep")
            else:
                self.message.emit("Height map loaded" if changed else "Height map unchanged")
            return changed
        except Exception as exc:
            self.message.emit(kernel.error_message(exc))
            return False

    def recompute(self, _checked=False):
        if not self.isEnabled():
            return False
        try:
            changed = self.document.recompute_height_map(self.minimum.value(), self.maximum.value())
            self.message.emit("Height map recomputed" if changed else "Height map unchanged")
            return changed
        except Exception as exc:
            self.message.emit(kernel.error_message(exc))
            return False

    def export(self, _checked=False):
        if not self.isEnabled():
            return False
        path, _ = QFileDialog.getSaveFileName(self, "Export height map", "", "PNG images (*.png)")
        if not path:
            return False
        try:
            doc = self.document
            current, opened = doc._replay_operations()
            if not np.array_equal(doc.heights, opened.heights):
                current = kernel.stage_document(current, {"heights": doc.heights})
            red = np.asarray(kernel.export_heights(current), dtype=np.uint8)
            rgb = np.repeat(red[:, :, None], 3, axis=2)
            image = QImage(rgb.data, red.shape[1], red.shape[0], rgb.strides[0],
                           QImage.Format.Format_RGB888).copy()
            if not image.save(path, "PNG"):
                raise kernel.WriteRefusal("image-write-failed", "Could not write the height map PNG")
            self.message.emit(f"Height map exported: {path}")
            return True
        except Exception as exc:
            self.message.emit(kernel.error_message(exc))
            return False
