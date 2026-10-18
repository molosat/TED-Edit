"""Deterministic Modern chrome references, kept outside the checkout.

Run ``python -m tededit.tools.golden --update`` on the reference machine.
The manifest travels with source; PNGs and diagnostic diffs stay local.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication, QFrame, QWidget

from .ui_font import FontUnavailable, real_ui_font

MANIFEST = Path(__file__).resolve().parents[2] / "tests" / "golden" / "modern_shell.json"
SCENES = ("height", "texture", "passability", "water", "height_details_unpinned",
          "height_details_pinned", "palette_over", "chips_minimap", "hint", "minimum_overflow")
UPDATE_MESSAGE = "run tededit.tools.golden --update"


def reference_dir() -> Path:
    root = os.environ.get("LOCALAPPDATA")
    if not root:
        raise RuntimeError("LOCALAPPDATA is required for local golden references")
    return Path(root) / "TED-Edit" / "golden"


def capture(widget: QWidget) -> QImage:
    """Capture chrome plus visible, externally owned popups in widget coordinates."""
    image = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    painter = QPainter(image)
    origin = widget.mapToGlobal(QPoint())
    for popup in QApplication.topLevelWidgets():
        owner = popup.parent()
        while owner is not None and owner is not widget:
            owner = owner.parent()
        if popup is widget or not popup.isVisible() or owner is None:
            continue
        position = popup.mapToGlobal(QPoint()) - origin
        painter.drawImage(position, popup.grab().toImage())
    painter.end()
    return image


def _pixels(image: QImage) -> np.ndarray:
    converted = image.convertToFormat(QImage.Format.Format_RGBA8888)
    return np.frombuffer(converted.constBits(), np.uint8).reshape(
        converted.height(), converted.bytesPerLine())[:, :converted.width()*4].reshape(
            converted.height(), converted.width(), 4).copy()


def compare(image: QImage, reference: QImage, *, channel_tolerance: int = 8,
            max_fraction: float = .005) -> tuple[bool, float]:
    """Fraction of pixels with any channel outside tolerance (including alpha)."""
    if not 0 <= channel_tolerance <= 255 or not 0 <= max_fraction <= 1:
        raise ValueError("Invalid image comparison tolerance")
    if image.isNull() or reference.isNull() or image.size() != reference.size():
        return False, 1.
    difference = np.abs(_pixels(image).astype(np.int16)-_pixels(reference).astype(np.int16))
    fraction = float(np.mean(np.any(difference > channel_tolerance, axis=2)))
    return fraction <= max_fraction, fraction


def _block_stats(values: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of each block, keeping partial edge blocks."""
    starts_y, starts_x = np.arange(0, values.shape[0], block), np.arange(0, values.shape[1], block)
    def sums(array):
        return np.add.reduceat(np.add.reduceat(array, starts_y, axis=0), starts_x, axis=1)
    counts = np.outer(np.diff(np.append(starts_y, values.shape[0])), np.diff(np.append(starts_x, values.shape[1])))
    mean = sums(values) / counts
    return mean, np.sqrt(np.maximum(sums(values*values) / counts - mean*mean, 0))


def overlay_compare(actual: QImage, expected: QImage, *, block: int = 4, tolerance: float = 10,
                    texture: float = 8, shift: int = 1, max_line: float = .75,
                    max_fraction: float = .15) -> tuple[bool, float]:
    """Compare a native overlay's screen grab with its own render.

    Windows draws on-screen text with ClearType and its own glyph rasterization
    at fractional scales, grab() draws greyscale glyphs, and a native child at
    a fractional device offset can sit half a pixel away from its render, so
    per-pixel comparison flags every text edge. This compares 4x4 device-pixel
    blocks at the single best whole-image offset within one pixel. A block
    differs when its mean luminance moves by ``tolerance`` or its luminance
    deviation moves by ``texture`` and by over half its own deviation (smooth
    minimap shading replaced by textured terrain keeps a similar mean).
    Rasterization noise is scattered; covering or losing part of a group
    differs along whole block rows or columns. It fails when any interior row
    or column of blocks (edge blocks may lose a device row at 125-150%) differs
    in ``max_line`` of its blocks, or when ``max_fraction`` of all blocks
    differ. Returns (passed, worst line fraction). Over 128 real groups at
    100-200% the worst line was 0.55 (dense toast text at 150%); 12-pixel and
    quarter covers and missing groups, flat or textured, failed on every
    group with visible content and on smooth minimap-like content. Placement
    is not judged here: compare window rectangles for that."""
    if actual.isNull() or expected.isNull() or actual.size() != expected.size():
        return False, 1.
    def luminance(image):
        return _pixels(image).astype(float)[..., :3] @ np.array((.299, .587, .114))
    values, reference = luminance(actual), luminance(expected)
    height, width = values.shape
    if height <= 2*shift or width <= 2*shift:
        return False, 1.
    reference_mean, reference_deviation = _block_stats(reference[shift:height-shift, shift:width-shift], block)
    best = None
    for dy in range(-shift, shift+1):
        for dx in range(-shift, shift+1):
            mean, deviation = _block_stats(values[shift+dy:height-shift+dy, shift+dx:width-shift+dx], block)
            moved = np.abs(deviation-reference_deviation)
            differs = ((np.abs(mean-reference_mean) > tolerance) |
                       ((moved > texture) & (moved > .5*np.maximum(deviation, reference_deviation))))
            if best is None or differs.mean() < best.mean():
                best = differs
    interior = best[1:-1, 1:-1] if min(best.shape) > 2 else best
    line = float(max(interior.mean(axis=1).max(), interior.mean(axis=0).max())) if interior.size else 0.
    return line < max_line and float(best.mean()) <= max_fraction, line


def reference_image(name: str, entry: dict, directory: Path | None = None) -> QImage:
    """A missing reference is distinct from a stale/corrupt one."""
    if directory is None:
        try:
            directory = reference_dir()
        except RuntimeError as exc:
            raise FileNotFoundError(UPDATE_MESSAGE) from exc
    path = directory / (name+".png")
    if not path.is_file():
        raise FileNotFoundError(UPDATE_MESSAGE)
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"{name}: reference SHA-256 mismatch; {UPDATE_MESSAGE}")
    image = QImage(str(path))
    if image.isNull() or [image.width(), image.height()] != entry["size"]:
        raise ValueError(f"{name}: reference size mismatch; {UPDATE_MESSAGE}")
    return image


class _Viewport(QFrame):
    """No graphics context, asset IO or first-present timing in golden scenes."""
    failed = Signal(str)
    first_presented = Signal(float)
    native_window_replaced = Signal(int)
    native_window_generation = 0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background: #252d32;")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.rendering_suspended = False
        self.camera = None

    def __getattr__(self, name):
        if name.startswith("set_"):
            return lambda *args, **kwargs: None
        raise AttributeError(name)

    def editing_capabilities(self):
        return frozenset(("pick_terrain", "stroke", "brush_ring"))

    def expect_first_present(self):
        QTimer.singleShot(0, lambda: self.first_presented.emit(0.))

    def suspend_rendering(self):
        self.rendering_suspended = True

    def resume_rendering(self):
        self.rendering_suspended = False

    def cancel_gestures(self):
        pass

    def cleanup(self):
        pass


@contextmanager
def scene(name: str):
    """Build each scene from fresh settings; no dependence on prior captures.

    Empty-document chrome is intentional: it needs no local game or map data.
    The minimap uses a fixed swatch in place of its asynchronous worker result.
    """
    if name not in SCENES:
        raise ValueError(f"Unknown golden scene: {name}")
    from tededit.ui import main_window
    from tededit.ui.hints import HINTS
    app = QApplication.instance() or QApplication([])
    with real_ui_font() as font, tempfile.TemporaryDirectory(prefix="tededit-golden-") as temporary:
        settings = QSettings(str(Path(temporary)/"settings.ini"), QSettings.Format.IniFormat)
        settings.setValue("terrainRenderer", "OpenGL")
        with patch.object(main_window, "QSettings", lambda *args: settings), \
                patch.object(main_window, "find_game_roots", lambda: []), \
                patch.object(main_window, "create_terrain_view", _Viewport), \
                patch.dict(os.environ, {"TEDEDIT_AUTOSAVE_DIR": str(Path(temporary)/"autosave")}):
            window = main_window.MainWindow()
            try:
                window.setFont(font)
                window.setWindowTitle("TED-Edit golden")
                window.resize(1024 if name == "minimum_overflow" else 1280,
                              768 if name == "minimum_overflow" else 800)
                window.show()
                window._replace_shell("modern")
                shell = window.shell
                tool = name if name in ("height", "texture", "passability", "water") else "height"
                shell.show_entry(tool.title())
                shell.hint.close_hint()
                shell.minimap.debounce.stop()
                shell.minimap.image = QImage(256, 256, QImage.Format.Format_RGBA8888)
                shell.minimap.image.fill(QColor("#57664f"))
                if name.startswith("height_details"):
                    shell.right_panel.focus_details("height")
                    shell.right_panel.pin(name.endswith("_pinned"))
                if name == "palette_over":
                    window.controllers.registry.run("palette.open")
                    window.command_palette.query.setText("over")
                if name == "hint":
                    shell.hint.book.reset()
                    shell.hint.activate("Height")
                    assert shell.hint.message.text() == HINTS["Height"]
                window.statusBar().clearMessage()
                shell.status.set_segment("message", "Ready")
                for _ in range(3):
                    app.processEvents()
                shell.context_bar._overflow()
                for widget in (window, *window.findChildren(QWidget)):
                    widget.setFont(font)
                    widget.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, False)
                    widget.setAttribute(Qt.WidgetAttribute.WA_AlwaysShowToolTips, False)
                    if widget.hasFocus():
                        widget.clearFocus()
                app.processEvents()
                size = (1024, 768) if name == "minimum_overflow" else (1280, 800)
                window.resize(*size)
                app.processEvents()
                assert (window.width(), window.height()) == size
                assert window.shell is shell and window.shell.name == "modern"
                if name == "palette_over":
                    palette = window.command_palette
                    palette.move(window.mapToGlobal(window.rect().center())-palette.rect().center())
                    assert palette.isVisible() and palette.query.text() == "over"
                if name == "hint":
                    assert shell.hint.isVisible()
                shell.context_bar._overflow()
                yield window
            finally:
                window._detach_tasks()
                window._detach_document()
                window.autosave.close()
                window.close()
                window.deleteLater()
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
                app.processEvents()


def _main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--update", action="store_true")
    action.add_argument("--diff", choices=SCENES, metavar="NAME")
    args = parser.parse_args(argv)
    directory = reference_dir()
    directory.mkdir(parents=True, exist_ok=True)
    if args.update:
        entries = {}
        for name in SCENES:
            with scene(name) as window:
                image = capture(window)
            path = directory/(name+".png")
            if not image.save(str(path), "PNG"):
                raise OSError(f"Unable to save golden scene {name}")
            entries[name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "size": [image.width(), image.height()]}
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps(entries, indent=2)+"\n", encoding="utf-8")
        print(f"Updated {len(entries)} golden scenes")
    else:
        entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
        reference = reference_image(args.diff, entries[args.diff])
        with scene(args.diff) as window:
            actual = capture(window)
        if actual.size() != reference.size():
            raise ValueError("Cannot diff images with different sizes")
        pixels = np.abs(_pixels(actual).astype(np.int16)-_pixels(reference).astype(np.int16)).astype(np.uint8)
        pixels[:, :, 3] = 255
        diff = QImage(pixels.data, actual.width(), actual.height(), pixels.strides[0],
                      QImage.Format.Format_RGBA8888).copy()
        if not diff.save(str(directory/(args.diff+"-diff.png")), "PNG"):
            raise OSError("Unable to save diff image")
        print(f"Diff written for {args.diff}; changed fraction {compare(actual, reference)[1]:.6f}")
    return 0


def main(argv=None) -> int:
    try:
        return _main(argv)
    except FontUnavailable as exc:
        print(f"Skipped golden capture: {exc}")
        return 0


if __name__ == "__main__":
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_SCALE_FACTOR"] = "1"
    raise SystemExit(main())
