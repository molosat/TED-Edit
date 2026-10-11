"""Read-only map window, opening actions, and cursor readout."""

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QDragEnterEvent, QDropEvent, QKeySequence
from PySide6.QtWidgets import QFileDialog, QMainWindow, QMessageBox

from ..kernel import error_message, load_map
from ..model import MapModel
from ..raster import (PASSABILITY_NAMES, RGBA, composite, elevation_ramp, grid_to_world,
                      hillshade, layer_rgba, light_rgba, passability_rgba)
from .docks import LayersDock, ObjectsDock
from .map_view import MapView


class MainWindow(QMainWindow):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("TED-Edit")
        self.resize(1100, 750)
        self.setAcceptDrops(True)
        self.settings = QSettings("tededit", "tededit")
        self.model: MapModel | None = None
        self._rasters: dict[str, RGBA] = {}
        self.view = MapView(self)
        self.setCentralWidget(self.view)
        self.layers_dock = LayersDock(self)
        self.objects_dock = ObjectsDock(self)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.layers_dock)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.objects_dock)
        self.layers_dock.changed.connect(self.update_layers)
        self.objects_dock.selected.connect(self.view.select_object)
        self.view.object_selected.connect(self.objects_dock.select_row)
        self.view.cursor_moved.connect(self.update_readout)
        file_menu = self.menuBar().addMenu("&File")
        open_action = QAction("&Open…", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.choose_map)
        file_menu.addAction(open_action)
        self.recent_menu = file_menu.addMenu("Recent files")
        self._refresh_recent()
        file_menu.addSeparator()
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)
        view_menu = self.menuBar().addMenu("&View")
        fit_action = QAction("&Fit", self)
        fit_action.setShortcut("F")
        fit_action.triggered.connect(self.view.fit)
        view_menu.addAction(fit_action)
        view_menu.addAction(self.layers_dock.toggleViewAction())
        view_menu.addAction(self.objects_dock.toggleViewAction())
        self.statusBar().showMessage("Open a .ted map")

    def choose_map(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open map", "", "TED maps (*.ted *.TED)")
        if path:
            self.open_map(path)

    def open_map(self, path: str | Path) -> bool:
        try:
            model = load_map(path)
        except Exception as exc:
            QMessageBox.critical(self, "Map load failed", error_message(exc))
            return False
        self.show_model(model)
        recent = self._recent_paths()
        name = str(Path(path).resolve())
        self.settings.setValue("recentFiles", [name] + [p for p in recent if p != name][:9])
        self._refresh_recent()
        if model.errors:
            # Partial loads are normal (space maps have no heightfield): report without blocking.
            details = "; ".join(f"{layer}: {message}" for layer, message in model.errors.items())
            self.statusBar().showMessage(f"Some layers are unavailable. {details}")
        return True

    def show_model(self, model: MapModel) -> None:
        self.model = model
        self._rasters = {}
        if model.heights is not None:
            shade = hillshade(model.heights)
            self._rasters["height"] = light_rgba(np.rint(shade * 255).astype(np.uint8))
            colour = elevation_ramp(model.heights)
            colour[..., :3] = np.rint(colour[..., :3] * shade[..., None]).astype(np.uint8)
            self._rasters["elevation"] = colour
        for key, values, render in (("light", model.light, light_rgba),
                                    ("texture", model.layers, layer_rgba),
                                    ("passability", model.passability, passability_rgba)):
            if values is not None:
                self._rasters[key] = render(values)
        self.view.show_model(model)
        self.layers_dock.configure(model)
        self.objects_dock.configure(model)
        self.setWindowTitle(f"{model.path.name} — TED-Edit")
        self.update_layers()
        self.view.fit()
        self.statusBar().showMessage(self.layers_dock.notice.text() or f"{model.width} × {model.height} vertices")

    def update_layers(self) -> None:
        if self.model is None:
            return
        planes = []
        for key in ("height", "light", "texture", "passability"):
            visible, opacity = self.layers_dock.state(key)
            raster_key = "elevation" if key == "height" and self.layers_dock.elevation.isChecked() else key
            if visible and raster_key in self._rasters:
                planes.append((self._rasters[raster_key], opacity))
        if planes:
            rgba = composite(planes)
        else:
            rgba = np.zeros((self.model.height, self.model.width, 4), dtype=np.uint8)
        self.view.set_raster(rgba)
        self.view.set_objects_visible(*self.layers_dock.state("objects"))

    def update_readout(self, gx: float, gy: float) -> None:
        model = self.model
        if model is None:
            return
        ix, iy = math.floor(gx + 0.5), math.floor(gy + 0.5)
        x, y = grid_to_world(gx, gy)
        parts = [f"grid {ix} {iy}", f"world {x:.1f} {y:.1f}"]
        if 0 <= ix < model.width and 0 <= iy < model.height:
            if model.heights is not None:
                parts.append(f"height {model.heights[iy, ix]:.3f}")
            if model.layers is not None:
                slot = int(model.layers[iy, ix])
                name = model.layer_names[slot] if slot < len(model.layer_names) else "unknown"
                parts.append(f"layer {slot} {name or '(unnamed)'}")
            if model.passability is not None:
                code = int(model.passability[iy, ix])
                parts.append(f"passability 0x{code:X} {PASSABILITY_NAMES.get(code, 'Unknown')}")
        else:
            parts.append("No terrain sample")
        self.statusBar().showMessage(" | ".join(parts))

    def _recent_paths(self) -> list[str]:
        value = self.settings.value("recentFiles", [])
        return [value] if isinstance(value, str) else list(value or [])

    def _refresh_recent(self) -> None:
        self.recent_menu.clear()
        paths = self._recent_paths()
        self.recent_menu.setEnabled(bool(paths))
        for path in paths:
            action = self.recent_menu.addAction(path)
            action.triggered.connect(lambda _checked=False, p=path: self.open_map(p))

    @staticmethod
    def _drop_paths(event: QDragEnterEvent | QDropEvent) -> list[Path]:
        return [Path(url.toLocalFile()) for url in event.mimeData().urls()
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() == ".ted"]

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._drop_paths(event):
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = self._drop_paths(event)
        if paths:
            self.open_map(paths[0])
            event.acceptProposedAction()
