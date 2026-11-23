"""What the editor holds after a journey step, as JSON values for journey.json: the map's
content hash, undo labels, selection, interface, page, title, the saved file's hash and every
visible text (the supervisor's identity scan reads it). It proves nothing; steps do."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QLabel,
    QLineEdit,
    QMenu,
    QStatusBar,
    QTabBar,
    QWidget,
)

from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow
from tededit.ui.shells import Shell
from tededit.ui.shells.modern import ModernShell
from tededit.ui.theme.widgets import StatusStrip

DOCUMENT_PLANE_NAMES: tuple[str, ...] = ("heights", "layers", "passability")


def snapshot_state(window: MainWindow) -> dict[str, object]:
    """``saved_file_sha256`` is present only once the open map has a file on disk."""
    document: MapDocument | None = window.document
    shell: Shell = window.shell
    state: dict[str, object] = {
        "document_sha256": document_sha256(document) if document is not None else None,
        "undo_labels": list(document.history.labels) if document is not None else [],
        "selection_ids": sorted(window.session.selection),
        "interface": shell.name,
        # Modern names its page by rail entry; Legacy's pages follow the tool.
        "page": shell.entry if isinstance(shell, ModernShell) else window.controllers.tool(),
        "window_title": window.windowTitle(),
        "visible_text": collect_visible_text(window),
    }
    if document is not None and document.path is not None and Path(document.path).is_file():
        state["saved_file_sha256"] = hashlib.sha256(Path(document.path).read_bytes()).hexdigest()
    return state


def document_sha256(document: MapDocument) -> str:
    """The open map's content: its object and field preview plus the terrain planes, which
    brush strokes change without restaging the preview."""
    digest = hashlib.sha256(document.preview_bytes or b"")
    for plane_name in DOCUMENT_PLANE_NAMES:
        plane: np.ndarray | None = getattr(document, plane_name)
        if plane is not None:
            digest.update(plane.tobytes())
    return digest.hexdigest()


def collect_visible_text(window: MainWindow) -> list[str]:
    """Every text a viewer can read in the window and its open popups and dialogs."""
    texts: list[str] = [window.windowTitle()]
    top_levels: list[QWidget] = [widget for widget in QApplication.topLevelWidgets()
                                 if widget.isVisible() and widget is not window]
    for root in (window, *top_levels):
        for widget in (root, *root.findChildren(QWidget)):
            if widget.isVisible():
                texts.extend(text for text in widget_texts(widget) if text)
    return texts


def widget_texts(widget: QWidget) -> list[str]:
    if isinstance(widget, (QLabel, QAbstractButton, QLineEdit)):
        return [widget.text()]
    if isinstance(widget, QComboBox):
        return [widget.currentText()]
    if isinstance(widget, QStatusBar):
        return [widget.currentMessage()]
    if isinstance(widget, StatusStrip):
        # Modern's status row paints its segments (message, paths, counts) with no label widgets.
        return list(widget.segments.values())
    if isinstance(widget, QTabBar):
        return [widget.tabText(index) for index in range(widget.count())]
    if isinstance(widget, QMenu):
        return [widget.title(), *(action.text() for action in widget.actions())]
    return []
