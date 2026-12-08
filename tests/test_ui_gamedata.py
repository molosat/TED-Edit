"""Exercise worker threads and lazy 3D textures without requiring OpenGL."""

import os
import struct
from types import SimpleNamespace

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6", reason="Offscreen UI tests require PySide6")
from PySide6.QtCore import QElapsedTimer, QSettings, QThread
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QWidget

from tededit.d3d.overlays import FocusRings
from tededit.gamedata import type_crc
from tededit.ui import background, main_window
from tededit.ui.main_window import MainWindow
from test_ui_smoke import synthetic_model
from test_dds import colour_block, dds


class FakeTerrain(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.models = []
        self.images = {}
        self.overlay = None
        self.opacity = None
        self.objects_visible = True
        self.light_visible = True

    def set_model(self, model):
        self.models.append(model)

    def set_textures(self, images):
        self.images = images

    def set_overlay(self, rgba, opacity):
        self.overlay, self.opacity = rgba, opacity

    def set_show_objects(self, value):
        self.objects_visible = value

    def set_show_light(self, value):
        self.light_visible = value

    def set_focus_rings(self, rings: FocusRings | None) -> None:
        pass  # MainWindow hands every new 3D view the layer focus rings


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def settings(monkeypatch, tmp_path):
    result = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(main_window, "QSettings", lambda *args: result)
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [])
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user"))
    return result


def wait_until(predicate):
    timer = QElapsedTimer()
    timer.start()
    while not predicate() and timer.elapsed() < 5000:
        QTest.qWait(10)
    assert predicate(), "Background task did not deliver its result"


def test_startup_index_is_background_and_settings_folder_wins(app, settings, monkeypatch, tmp_path):
    detected, selected = tmp_path / "detected", tmp_path / "selected"
    detected.mkdir()
    selected.mkdir()
    settings.setValue("gameFolder", str(selected))
    monkeypatch.setattr(main_window, "find_game_roots", lambda: [detected])
    threads, roots = [], []
    def index(root):
        threads.append(QThread.currentThread())
        roots.append(root)
        return SimpleNamespace(root=root, list=lambda pattern: []), {0xABCD: "Stormtrooper"}
    monkeypatch.setattr(main_window, "index_install", index)
    monkeypatch.setattr(main_window, "build_object_templates", lambda root, names: {})
    window = MainWindow()
    window.show_model(synthetic_model())
    assert "Indexing" in window.progress.text()
    wait_until(lambda: window.objects_dock.table.item(0, 1).text() == "Stormtrooper")
    assert roots == [selected] and threads[0] != app.thread()
    assert window.view.markers[0].toolTip().endswith("Stormtrooper")
    wait_until(lambda: not window.progress.text())
    another = tmp_path / "another"
    another.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(another))
    window.choose_game_folder()
    wait_until(lambda: window.game_data is not None)
    assert settings.value("gameFolder") == str(another)
    window.close()


def test_lazy_texture_decode_and_passability_drape(app, settings, monkeypatch, tmp_path):
    from dataclasses import replace
    root = tmp_path / "game"
    textures = root / "Data/Art/Textures"
    textures.mkdir(parents=True)
    xml = root / "Data/XML"
    xml.mkdir()
    (xml / "Objects.xml").write_text('<Objects><Unit Name="Synthetic_Type"/></Objects>')
    (textures / "texture0.dds").write_bytes(dds(colour_block(values=(0,) * 16)))
    (textures / "unused.dds").write_bytes(dds(colour_block(values=(0,) * 16)))
    header = bytearray(18)
    header[2] = 2
    struct.pack_into("<HHBB", header, 12, 1, 1, 24, 0x20)
    (textures / "texture1.tga").write_bytes(bytes(header) + bytes((30, 20, 10)))
    decode_threads = []
    for name in ("decode_dds", "decode_tga"):
        decoder = getattr(background, name)
        def record(raw, decoder=decoder):
            decode_threads.append(QThread.currentThread())
            return decoder(raw)
        monkeypatch.setattr(background, name, record)
    monkeypatch.setattr(main_window, "create_terrain_view", FakeTerrain)
    window = MainWindow()
    snapshot = synthetic_model()
    snapshot.layers[0, 0] = 0  # Both named textures are actually used.
    names = list(snapshot.layer_names) + [""] * (64 - len(snapshot.layer_names))
    names[40] = "unused"
    window.show_model(replace(snapshot, layer_names=tuple(names)))
    window.set_game_folder(root)
    wait_until(lambda: window.game_data is not None)
    assert window.type_names[type_crc("Synthetic_Type")] == "Synthetic_Type"
    assert decode_threads == [] and window.terrain_view is None
    window.view_host.show_workspace("3d")
    wait_until(lambda: set(window.terrain_view.images) == {0, 1})
    view = window.terrain_view
    assert len(decode_threads) == 2 and all(thread != app.thread() for thread in decode_threads)
    np.testing.assert_array_equal(view.images[0][0, 0], (255, 0, 0, 255))
    np.testing.assert_array_equal(view.images[1][0, 0], (10, 20, 30, 255))
    assert view.overlay is None
    assert not view.light_visible
    window.layers_dock.checkboxes["light"].setChecked(True)
    assert view.light_visible
    window.layers_dock.checkboxes["passability"].setChecked(True)
    np.testing.assert_array_equal(view.overlay, window._rasters["passability"])
    window.layers_dock.sliders["passability"].setValue(70)
    assert view.opacity == 0.7
    window.layers_dock.checkboxes["passability"].setChecked(False)
    assert view.overlay is None
    window.layers_dock.checkboxes["objects"].setChecked(False)
    assert not view.objects_visible
    window.view_host.show_workspace("2d")
    window.view_host.show_workspace("3d")
    assert len(decode_threads) == 2
    window.close()


def test_old_install_and_map_results_are_ignored(app, settings, monkeypatch, tmp_path):
    jobs = []
    monkeypatch.setattr(MainWindow, "_start_task", lambda self, key, operation: jobs.append(key))
    monkeypatch.setattr(main_window, "create_terrain_view", FakeTerrain)
    window = MainWindow()
    window.show_model(synthetic_model())
    window.set_game_folder(tmp_path / "old")
    old = jobs[-1]
    window.set_game_folder(tmp_path / "new")
    current = jobs[-1]
    window._task_finished(old, (SimpleNamespace(root=tmp_path / "old", list=lambda pattern: []), {1: "old"}))
    assert window.type_names == {} and window.game_data is None
    window._task_finished(current, (SimpleNamespace(root=tmp_path / "new", list=lambda pattern: []), {1: "new"}))
    assert window.type_names == {1: "new"}
    window.view_host.show_workspace("3d")
    old_texture = jobs[-1]
    window.show_model(synthetic_model())
    new_texture = jobs[-1]
    assert old_texture != new_texture
    window._task_finished(old_texture, ({3: np.zeros((1, 1, 4), np.uint8)}, []))
    assert window.terrain_view.images == {}
    window._task_finished(new_texture, ({4: np.zeros((1, 1, 4), np.uint8)}, []))
    assert set(window.terrain_view.images) == {4}
    # Painting a new slot changes the texture job even within the same map.
    window.model.layers[0, 0] = 40
    window._request_textures()
    painted_texture = jobs[-1]
    assert painted_texture != new_texture and 40 in painted_texture[3]
    window._task_finished(painted_texture, ({40: np.zeros((1, 1, 4), np.uint8)}, []))
    window._task_finished(new_texture, ({4: np.zeros((1, 1, 4), np.uint8)}, []))
    assert set(window.terrain_view.images) == {40}
    window.close()


def test_texture_catalog_reaches_open_document(app, settings, monkeypatch, tmp_path):
    jobs = []
    monkeypatch.setattr(MainWindow, "_start_task", lambda self, key, operation: jobs.append(key))
    monkeypatch.setattr(main_window, "create_terrain_view", FakeTerrain)
    window = MainWindow()
    window.document = SimpleNamespace(texture_catalog=None)
    window.set_game_folder(tmp_path / "game")
    listing = SimpleNamespace(root=tmp_path / "game", texture_catalog=frozenset({"w_a_b"}),
                              track_textures=("W_A_B.tga",))
    window._task_finished(jobs[-1], (listing, {}))
    assert window.texture_catalog == frozenset({"w_a_b"})
    assert window.document.texture_catalog == window.texture_catalog
    window.set_game_folder(tmp_path / "other")
    assert window.texture_catalog is None and window.document.texture_catalog is None
    window.document = None
    window.close()


def test_mod_selection_mounts_data_and_clear_restores_base(app, settings, monkeypatch, tmp_path):
    root, mod = tmp_path / "game", tmp_path / "mod"
    for folder, name in ((root, "Base_Type"), (mod, "Mod_Type")):
        xml = folder / "Data/XML/Units.xml"
        xml.parent.mkdir(parents=True)
        xml.write_text(f'<Objects><Unit Name="{name}"/></Objects>')
    monkeypatch.setattr(main_window, "build_object_templates", lambda root, names, **options: {})
    monkeypatch.setattr(main_window, "build_xml_catalogue", lambda root, **options: SimpleNamespace(names=()))
    window = MainWindow()
    window.set_game_folder(root)
    wait_until(lambda: not window.progress.text())
    assert type_crc("Base_Type") in window.type_names
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(mod))
    window.mod_folder_action.trigger()
    wait_until(lambda: not window.progress.text())
    assert window.game_data.mods == (mod.resolve(),)
    assert type_crc("Mod_Type") in window.type_names and type_crc("Base_Type") not in window.type_names
    assert str(mod) in window.statusBar().currentMessage()
    window.clear_mod_folder_action.trigger()
    wait_until(lambda: not window.progress.text())
    assert not settings.contains("modFolder") and window.game_data.mods == ()
    assert type_crc("Base_Type") in window.type_names
    window.close()


def test_raw_texture_hook_resolves_mod_layer_zero_without_decoding(app, settings, monkeypatch, tmp_path):
    root, mod = tmp_path / "game", tmp_path / "mod"
    for folder, payload in ((root, b"base DDS"), (mod, b"mod DDS")):
        texture = folder / "Data/Art/Textures/texture0.dds"
        texture.parent.mkdir(parents=True)
        texture.write_bytes(payload)
    class RawTerrain(FakeTerrain):
        raw_texture_slots = (0,)
        def set_game_data(self, data):
            self.data = data
        def set_texture_bytes(self, images):
            self.images = images
    monkeypatch.setattr(main_window, "create_terrain_view", RawTerrain)
    monkeypatch.setattr(background, "decode_dds", lambda raw: pytest.fail("Native terrain must receive original bytes"))
    settings.setValue("modFolder", str(mod))
    window = MainWindow()
    # No painted sample uses slot 0, but the baked base pass still needs it.
    window.show_model(synthetic_model())
    window.set_game_folder(root)
    wait_until(lambda: window.game_data is not None)
    window.view_host.show_workspace("3d")
    wait_until(lambda: bool(window.terrain_view.images))
    assert window.terrain_view.images == {0: b"mod DDS"}
    assert window.terrain_view.data is window.game_data
    window.close()


def test_raw_hook_loads_all_used_colour_normal_and_cloud_bytes(app, settings, monkeypatch, tmp_path):
    root, mod = tmp_path / "game", tmp_path / "mod"
    for folder, prefix in ((root, b"base"), (mod, b"mod")):
        for name in ("texture1", "normal1", "texture7", "normal7", "cloud"):
            texture = folder / f"Data/Art/Textures/{name}.dds"
            texture.parent.mkdir(parents=True, exist_ok=True)
            texture.write_bytes(prefix + name.encode())
    names = {1: "texture1", (1, "normal"): "normal1", 7: "texture7", (7, "normal"): "normal7", "cloud": "cloud"}
    class RawTerrain(FakeTerrain):
        raw_texture_slots = (1, 7)
        def raw_texture_names(self, model, document):
            return names
        def set_game_data(self, data):
            self.data = data
        def set_texture_bytes(self, images):
            self.images = images
    monkeypatch.setattr(main_window, "create_terrain_view", RawTerrain)
    monkeypatch.setattr(background, "decode_dds", lambda raw: pytest.fail("D3D receives original bytes"))
    settings.setValue("modFolder", str(mod))
    window = MainWindow()
    window.show_model(synthetic_model())
    window.set_game_folder(root)
    wait_until(lambda: window.game_data is not None)
    window.view_host.show_workspace("3d")
    wait_until(lambda: len(window.terrain_view.images) == 5)
    assert window.terrain_view.images == {key: b"mod"+name.encode() for key, name in names.items()}
    window.close()


def test_a_game_switch_forgets_the_previous_install_s_parsed_xml(app, settings, monkeypatch, tmp_path):
    forgotten = []
    monkeypatch.setattr(MainWindow, "_start_task", lambda self, key, operation: None)
    monkeypatch.setattr(main_window, "create_terrain_view", FakeTerrain)
    monkeypatch.setattr(main_window, "forget_parsed_xml", lambda: forgotten.append(True))
    window = MainWindow()
    count = len(forgotten)
    window.set_game_folder(tmp_path / "other")
    assert len(forgotten) == count + 1
    window.set_game_folder(tmp_path / "other")            # the same install again keeps its parse
    assert len(forgotten) == count + 1
