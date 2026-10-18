"""Explicit, temporary fonts for golden captures and isolated layout checks."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys

from PySide6.QtGui import QFont, QFontDatabase, QFontMetrics
from PySide6.QtWidgets import QApplication


class FontUnavailable(RuntimeError):
    pass


@contextmanager
def real_ui_font():
    """Restore both the application font and font database after the check."""
    app = QApplication.instance() or QApplication([])
    if sys.platform == "win32":
        windir = os.environ.get("WINDIR")
        candidates = [Path(windir) / "Fonts" / "segoeui.ttf"] if windir else []
    else:
        candidates = [Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                      Path("/System/Library/Fonts/Supplemental/Arial.ttf")]
    font_id = -1
    for path in candidates:
        if path.is_file():
            font_id = QFontDatabase.addApplicationFont(str(path))
            if font_id >= 0:
                break
    if font_id < 0:
        raise FontUnavailable("FONT_UNAVAILABLE: layout checks require a real font file "
                              "(Windows: WINDIR/Fonts/segoeui.ttf)")
    previous = app.font()
    symbol_id = -1
    try:
        if sys.platform == "win32" and windir:
            symbol_path = Path(windir) / "Fonts" / "seguisym.ttf"
            if symbol_path.is_file():
                symbol_id = QFontDatabase.addApplicationFont(str(symbol_path))
            if symbol_id < 0:
                raise FontUnavailable("FONT_UNAVAILABLE: UI symbols require WINDIR/Fonts/seguisym.ttf")
        families = QFontDatabase.applicationFontFamilies(font_id)
        if not families:
            raise FontUnavailable("FONT_UNAVAILABLE: registered font has no families")
        font = QFont(families[0], 9)
        if not all(QFontMetrics(font).inFont(c) for c in "Brush Height Map 0123456789"):
            raise FontUnavailable("FONT_UNAVAILABLE: registered font lacks UI glyphs")
        app.setFont(font)
        yield font
    finally:
        app.setFont(previous)
        if symbol_id >= 0:
            QFontDatabase.removeApplicationFont(symbol_id)
        QFontDatabase.removeApplicationFont(font_id)
