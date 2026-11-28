"""Observe asset browser thumbnail paints from widget construction onward."""

from pathlib import Path
from time import perf_counter

from PySide6.QtWidgets import QWidget

from tededit.ui.asset_browser import AssetBrowser
from tededit.ui.main_window import MainWindow


class PaintObservedBrowser(AssetBrowser):
    def __init__(self, window: MainWindow, parent: QWidget | None = None) -> None:
        super().__init__(window, parent)
        self.painted_paths: dict[tuple[str, str], str] = {}
        self.first_paint_seconds: float | None = None
        self.first_paint_confirmed_path: Path | None = None
        self._register_handlers()

    def _register_handlers(self) -> None:
        self.type_thumbnail_painted.connect(self._on_type_thumbnail_painted)

    def _on_type_thumbnail_painted(self, name: str, kind: str, path: str) -> None:
        if self.first_paint_seconds is None:
            self.first_paint_seconds = perf_counter()
            self.first_paint_confirmed_path = self.window.thumbnail_manager.path(name, kind)
        self.painted_paths[(name, kind)] = path
