"""Shared Modern toolbar invariant, including parked Legacy and unrelated bars.
These assertions inspect presentation only; they do not change shell state.
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMainWindow, QToolBar


def assert_modern_has_no_toolbars(window: QMainWindow) -> None:
    for bar in window.findChildren(QToolBar):
        assert bar.isHidden(), bar.objectName()
        assert window.toolBarArea(bar) == Qt.ToolBarArea.NoToolBarArea, bar.objectName()
