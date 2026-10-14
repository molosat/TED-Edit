import os
"""Run with py -3.12 -m tededit.tools.d3d_spike MAP.ted."""

import argparse
import ctypes
from pathlib import Path
import sys

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QApplication, QLabel, QMainWindow, QPlainTextEdit,
                               QSplitter, QVBoxLayout, QWidget)

from ..d3d.renderer import DLL_PATH, RendererError
from ..document import MapDocument
from ..gamedata import GameData, find_game_roots, texture_path
from ..terrain import build_mesh
from ..ui.d3d_view import D3DView

EFFECT_PATH = "DATA/ART/SHADERS/TERRAIN/TERRAINRENDERBAKED.FXO"


class SpikeWindow(QMainWindow):
    def __init__(self, mesh, effect_bytes, texture_bytes, texture_name, root):
        super().__init__()
        self.exit_code = 0
        self._effect_bytes, self._texture_bytes = effect_bytes, texture_bytes
        self._mesh = mesh
        self._bindings = {}
        self._effect = None
        self.setWindowTitle("TED-Edit D3D9 / game FXO spike")
        self.resize(1200, 800)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)
        self.view = D3DView()
        splitter.addWidget(self.view)
        panel = QWidget()
        splitter.addWidget(panel)
        layout = QVBoxLayout(panel)
        source = QLabel(f"Game: {root}\nEffect: {EFFECT_PATH}\nLayer 0: {texture_name}")
        source.setWordWrap(True)
        layout.addWidget(source)
        self.technique = QLabel("Technique: waiting for native device")
        self.fps = QLabel("Presented FPS: waiting")
        self.status = QLabel("Waiting for first show")
        self.status.setWordWrap(True)
        layout.addWidget(self.technique)
        layout.addWidget(self.fps)
        layout.addWidget(self.status)
        self.parameters = QPlainTextEdit()
        self.parameters.setReadOnly(True)
        layout.addWidget(self.parameters)
        self.overlay_report = QLabel()
        self.overlay_report.setWordWrap(True)
        layout.addWidget(self.overlay_report)
        layout.addWidget(QLabel("Left drag: orbit\nMouse wheel: zoom"))
        splitter.setSizes([850, 350])
        self.overlay = QLabel("Qt QLabel overlay test", self.view)
        if os.environ.get("TEDEDIT_SPIKE_NO_OVERLAY"):
            self.overlay.hide()
        # Give the label its own paintable HWND above the D3D HWND.
        self.overlay.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        self.overlay.setStyleSheet("background: #fff0a0; color: #201800; padding: 6px;")
        self.overlay.adjustSize()
        self.overlay.move(12, 12)
        self.overlay.raise_()
        self.overlay.setVisible(not os.environ.get("TEDEDIT_SPIKE_NO_OVERLAY"))
        self.view.frame_bounds(mesh.bounds)
        self.view.initialize_renderer = self._initialize
        self.view.before_render = self._camera
        self.view.failed.connect(self._fatal)
        self.view.frame_rate.connect(lambda fps: self.fps.setText(f"Presented FPS: {fps:.1f}"))
        self.view.frame_status.connect(self.status.setText)
        self._overlay_timer = QTimer(self)
        self._overlay_timer.setInterval(1000)
        self._overlay_timer.timeout.connect(self._inspect_overlay)
        self._overlay_timer.start()

    def _bind(self, renderer, method, key, value):
        # An unavailable parameter need only be attempted once, even for the camera.
        previous = self._bindings.get(key)
        if previous is not None and previous.startswith("FAILED"):
            return
        try:
            getattr(renderer, method)(self._effect, key, value)
            state = "OK"
        except RendererError as exc:
            # A pending reset is transient; allow the next frame to retry.
            if exc.status == -4:
                return
            state = f"FAILED ({exc.status}): {exc}"
            print(f"Parameter {key}: {state}", file=sys.stderr)
        self._bindings[key] = state
        if state != previous:
            self.parameters.setPlainText("Parameter bindings (semantic first, then name):\n\n" +
                "\n".join(f"{key}: {state}" for key, state in sorted(self._bindings.items())))

    def _initialize(self, renderer):
        self._effect = renderer.load_effect(self._effect_bytes)
        name = renderer.effect_technique(self._effect)
        self.technique.setText(f"Technique: {name}")
        print(f"Chosen technique: {name}")
        texture = renderer.load_texture(self._texture_bytes)
        mesh = renderer.set_mesh(self._mesh.vertices[:, :3], self._mesh.vertices[:, 3:6],
            np.full(len(self._mesh.vertices), 0xFFFFFFFF, dtype=np.uint32), self._mesh.indices)
        self.view.draw_list = [(self._effect, mesh)]
        self._bind(renderer, "set_texture", "diffuseTexture", texture)
        self._bind(renderer, "set_vector", "diffuseTexU", (0.01, 0, 0, 0))
        self._bind(renderer, "set_vector", "diffuseTexV", (0, 0.01, 0, 0))
        self._bind(renderer, "set_matrix", "WORLD", np.eye(4, dtype=np.float32))
        # Distance-fog affine form: saturate(distance * scale + bias) = 0.
        self._bind(renderer, "set_float_array", "FOG_VALS", (0, 0))
        self._camera(renderer)
        self._inspect_overlay()

    def _camera(self, renderer):
        eye, view, projection = self.view.camera_matrices()
        vp = view @ projection
        for key, matrix in (("VIEW", view), ("PROJECTION", projection), ("WORLDVIEW", view),
                            ("VIEWPROJECTION", vp), ("WORLDVIEWPROJECTION", vp)):
            self._bind(renderer, "set_matrix", key, matrix)
        self._bind(renderer, "set_vector", "EYE_POSITION", (*eye, 1))

    def _inspect_overlay(self):
        view_hwnd, label_hwnd = int(self.view.winId()), int(self.overlay.winId())
        parent_matches = "unavailable"
        if sys.platform == "win32":
            get_parent = ctypes.WinDLL("user32", use_last_error=True).GetParent
            get_parent.argtypes, get_parent.restype = [ctypes.c_void_p], ctypes.c_void_p
            parent_matches = str(get_parent(label_hwnd) == view_hwnd)
        self.overlay_report.setText(
            f"Overlay Qt visible: {self.overlay.isVisible()}\n"
            f"Native view HWND: 0x{view_hwnd:X}\nNative QLabel HWND: 0x{label_hwnd:X}\n"
            f"Win32 parent is D3D view: {parent_matches}\n"
            "Pixel visibility and stacking over D3D are unverified; inspect the yellow label.")

    def _fatal(self, message):
        self.exit_code = 1
        self.status.setText(message)
        print(f"D3D spike failed: {message}", file=sys.stderr, flush=True)
        # Fail the command as well as showing diagnostics in stderr.
        QTimer.singleShot(0, self.close)

    def closeEvent(self, event):
        self._overlay_timer.stop()
        self.view.cleanup()
        super().closeEvent(event)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path, help="Land .ted map")
    args = parser.parse_args(argv)
    # Check before touching the kernel or game installation so the common failure is clear.
    if not DLL_PATH.is_file():
        print(f"D3D spike: missing {DLL_PATH}. Build native\\tedrender\\build.cmd first "
              "with VS 2022 x64 Build Tools and the June 2010 DirectX SDK.", file=sys.stderr)
        return 1
    try:
        model = MapDocument.from_bytes(args.map.read_bytes(), path=args.map).to_model()
        if model.heights is None:
            raise ValueError("The spike requires a land map with a heightfield")
        mesh = build_mesh(model)
        if not mesh.indices.size:
            raise ValueError("The heightfield needs at least two rows and two columns")
        roots = find_game_roots()
        if not roots:
            raise FileNotFoundError("No game installation found; set TEDEDIT_GAME to its root")
        data = GameData(roots[0])
        name = model.layer_names[0] if model.layer_names else ""
        if not name:
            raise ValueError("Terrain layer 0 has no colour texture name")
        path = texture_path(data, name)
        if path is None:
            raise FileNotFoundError(f"Cannot resolve terrain layer 0 colour texture: {name}")
        effect_bytes, texture_bytes = data.read(EFFECT_PATH), data.read(path)
        print(f"Game: {roots[0]}\nLayer 0: {path}\nTerrain: {len(mesh.vertices)} vertices")
        app = QApplication.instance() or QApplication([sys.argv[0]])
        if app.platformName().lower() in ("offscreen", "minimal"):
            raise RuntimeError("D3D9 requires Qt's Windows platform; unset QT_QPA_PLATFORM")
        window = SpikeWindow(mesh, effect_bytes, texture_bytes, path, roots[0])
        window.show()
        qt_status = app.exec()
        return window.exit_code or qt_status
    except Exception as exc:
        print(f"D3D spike failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
