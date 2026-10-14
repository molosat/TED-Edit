"""Exercise the CLI's shared setup and QImage output without a native device."""

import argparse
import numpy as np
import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QWidget

from tededit.tools import render_capture
from test_d3d_scene import FakeRenderer
from test_ui_smoke import app


def test_capture_uses_shared_scene_on_hidden_widget(app, monkeypatch, tmp_path):
    from test_ui_smoke import synthetic_model
    root = tmp_path / "game"
    shader = root / "Data/Art/Shaders/Terrain/TerrainRenderBaked.fxo"
    shader.parent.mkdir(parents=True)
    shader.write_bytes(b"effect")
    texture = root / "Data/Art/Textures/texture0.dds"
    texture.parent.mkdir(parents=True)
    texture.write_bytes(b"raw texture")
    source = tmp_path / "map.ted"
    source.write_bytes(b"synthetic input")
    dll = tmp_path / "tedrender.dll"
    dll.write_bytes(b"only existence is needed for the fake")
    output = tmp_path / "out.png"
    monkeypatch.setattr(render_capture, "DLL_PATH", dll)
    monkeypatch.setattr(QApplication, "platformName", lambda *args: "windows")
    model = synthetic_model()
    document = type("Document", (), {"to_model": lambda self: model})()
    monkeypatch.setattr(render_capture.MapDocument, "from_bytes", lambda *args, **options: document)
    widgets, renderers = [], []
    class HiddenWidget(QWidget):
        def __init__(self):
            super().__init__()
            widgets.append(self)
        def show(self):
            pytest.fail("Capture must not show its device window")
    class CaptureRenderer(FakeRenderer):
        def __init__(self, hwnd, width, height):
            super().__init__()
            renderers.append(self)
            assert hwnd and width == 80 and height == 60
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.closed = True
        def capture(self, width, height, draws):
            assert draws and not widgets[0].isVisible()
            return np.full((height, width, 4), (10, 20, 30, 255), dtype=np.uint8)
    monkeypatch.setattr(render_capture, "QWidget", HiddenWidget)
    monkeypatch.setattr(render_capture, "Renderer", CaptureRenderer)
    assert render_capture.main([str(source), "--game", str(root), "--out", str(output),
        "--width", "80", "--height", "60", "--camera", "34,70,50,60,7,460", "--fov", "55"]) == 0
    image = QImage(str(output))
    assert image.width() == 80 and image.height() == 60
    assert image.pixelColor(0, 0).getRgb() == (10, 20, 30, 255)
    assert renderers[0].closed and not widgets[0].isVisible()
    assert any(key == "WORLDVIEWPROJECTION" for effect, key in renderers[0].values)


def test_capture_camera_argument():
    camera = render_capture.camera_argument("34,70,50,60,7,460")
    assert camera.pitch_deg == 34 and camera.yaw_deg == 70 and camera.distance == 460
    assert render_capture.camera_argument("map") == "map"
    with pytest.raises(argparse.ArgumentTypeError, match="pitch,yaw"):
        render_capture.camera_argument("34,70,50")
