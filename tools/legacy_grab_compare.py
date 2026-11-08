"""Capture the assembled Legacy shell with isolated settings; never saves a map.
Run with python -m tools.legacy_grab_compare --map MAP --output DIRECTORY.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from uuid import uuid4
from unittest.mock import patch

CAPTURE_SCALE_RATIO = 1.5
WINDOW_WIDTH_CAPTURE_PX = 2560
WINDOW_HEIGHT_CAPTURE_PX = 1400
SETTLE_MS = 250
PAGE_IDS = ("texture", "height", "water", "environment", "objects", "zones", "decals", "tracks", "cinematics")


def capture(map_path: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    # Inherit the output folder's ACL; mode-0700 temp folders deny sandbox workers on Windows.
    # Keep the isolated profile so native cache workers can finish at process exit.
    profile: Path = output / f"profile-{uuid4().hex}"
    profile.mkdir()
    for name, child in (("LOCALAPPDATA", "local"), ("APPDATA", "roaming"),
                        ("TEDEDIT_USER_LIBRARY", "library"), ("TEDEDIT_AUTOSAVE_DIR", "autosave"),
                        ("TEDEDIT_GOLDEN_DIR", "golden")):
        os.environ[name] = str(Path(profile) / child)
    os.environ.update(QT_QPA_PLATFORM="windows", QT_SCALE_FACTOR=str(CAPTURE_SCALE_RATIO),
                      TEDEDIT_THUMBNAIL_BACKEND="fake")
    for override in ("QT_FONT_DPI", "QT_SCREEN_SCALE_FACTORS", "QT_AUTO_SCREEN_SCALE_FACTOR"):
        os.environ.pop(override, None)
    from PySide6.QtCore import QPoint, QSettings
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMenu
    from tededit.document import MapDocument
    from tededit.ui import main_window

    application: QApplication = QApplication.instance() or QApplication([])
    settings: QSettings = QSettings(str(Path(profile) / "settings.ini"), QSettings.Format.IniFormat)
    with patch.object(main_window, "QSettings", return_value=settings), patch.object(main_window, "find_game_roots", return_value=[]):
        window: main_window.MainWindow = main_window.MainWindow()
        window.settings.setValue("interface", "legacy")
        window.apply_saved_interface()
        window.resize(round(WINDOW_WIDTH_CAPTURE_PX / CAPTURE_SCALE_RATIO), round(WINDOW_HEIGHT_CAPTURE_PX / CAPTURE_SCALE_RATIO))
        window.show()
        window.show_document(MapDocument.open(map_path))
        QTest.qWait(SETTLE_MS)
        for page_id in PAGE_IDS:
            window.shell.tool_pane.select_page(page_id)
            QTest.qWait(SETTLE_MS)
            window.statusBar().clearMessage()
            assert window.grab().save(str(output / f"{page_id}.png")), output / f"{page_id}.png"
        window.shell.tool_pane.select_page("objects")
        QTest.qWait(SETTLE_MS)
        window.statusBar().clearMessage()
        assert window.grab().save(str(output / "main_window.png")), output / "main_window.png"
        assert window.statusBar().grab().save(str(output / "statusbar.png")), output / "statusbar.png"
        for name in ("file", "edit", "view", "tools", "help"):
            menu: QMenu = getattr(window, f"{name}_menu")
            anchor: QPoint = window.menuBar().actionGeometry(menu.menuAction()).bottomLeft()
            menu.popup(window.menuBar().mapToGlobal(anchor))
            QTest.qWait(SETTLE_MS)
            assert menu.grab().save(str(output / f"menu_{name}.png")), output / f"menu_{name}.png"
            menu.close()
        window.close()
        application.processEvents()



def compare_captures(reference_root: Path, output: Path) -> None:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QImage, QPainter

    reference_names: dict[str, str] = {
        "main_window": "main_window", "statusbar": "statusbar",
        "texture": "mode_texture", "height": "mode_height", "water": "mode_water",
        "environment": "mode_environment", "objects": "mode_objects", "zones": "mode_aidata",
        "decals": "mode_decal", "tracks": "mode_tracks", "cinematics": "mode_cinematic",
        **{f"menu_{name}": f"menu_{name}" for name in ("file", "edit", "view", "tools", "help")},
    }
    comparisons: Path = output / "comparisons"
    comparisons.mkdir(exist_ok=True)
    for surface, reference_name in reference_names.items():
        reference_path: Path = reference_root / reference_name / "original.png"
        original: QImage = QImage(str(reference_path))
        current: QImage = QImage(str(output / f"{surface}.png"))
        if original.isNull() or current.isNull():
            raise ValueError(f"Cannot compare {surface}: {reference_path}")
        # Keep source pixels untouched: reference crops have different origins and sizes.
        current.setDevicePixelRatio(1)
        original.setDevicePixelRatio(1)
        pair: QImage = QImage(original.width() + current.width(), max(original.height(), current.height()), QImage.Format.Format_RGB32)
        pair.fill(Qt.GlobalColor.gray)
        painter: QPainter = QPainter(pair)
        painter.drawImage(QPoint(), original)
        painter.drawImage(QPoint(original.width(), 0), current)
        painter.end()
        destination: Path = comparisons / f"{surface}.png"
        assert pair.save(str(destination)), destination

def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path)
    arguments: argparse.Namespace = parser.parse_args()
    capture(arguments.map, arguments.output.resolve())
    if arguments.reference_root is not None:
        compare_captures(arguments.reference_root, arguments.output.resolve())


if __name__ == "__main__":
    main()
