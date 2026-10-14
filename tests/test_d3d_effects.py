"""Effect lookup/replacement checks use generated files and no native DLL."""

import pytest
from PySide6.QtCore import QElapsedTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from tededit.d3d.effects import EffectLibrary
from tededit.gamedata import GameData
from test_gamedata import install, loose, manifest, meg, pack


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("folder", ["", "Terrain/", "Engine/"])
def test_effect_search_roots_and_extensions(tmp_path, app, folder):
    root = install(tmp_path)
    loose(root, f"Data/Art/Shaders/{folder}MeshGloss.fxo", b"chosen")
    library = EffectLibrary(GameData(root))
    for name in ("MeshGloss.fx", "MeshGloss.FXO", "MeshGloss"):
        result = library.resolve(name)
        assert result == (b"chosen", f"DATA/ART/SHADERS/{folder.upper()}MESHGLOSS.FXO", True)
    with pytest.raises(FileNotFoundError):
        library.resolve("Absent.fx")


@pytest.mark.parametrize("folders", [("", "Terrain/", "Engine/"), ("Terrain/", "Engine/")])
def test_effect_candidate_order(tmp_path, app, folders):
    root = install(tmp_path)
    for folder in folders:
        loose(root, f"Data/Art/Shaders/{folder}TerrainRenderBaked.fxo", folder.encode() or b"root")
    library = EffectLibrary(GameData(root))
    result = library.resolve("TerrainRenderBaked.fx")
    assert result.path == f"DATA/ART/SHADERS/{folders[0].upper()}TERRAINRENDERBAKED.FXO"


def test_effect_highest_layer_for_each_candidate(tmp_path, app):
    root = install(tmp_path)
    mod = tmp_path / "mod"
    loose(root, "Data/Art/Shaders/TerrainRenderBaked.fxo", b"base root")
    loose(root, "Data/Art/Shaders/Terrain/TerrainRenderBaked.fxo", b"base terrain")
    loose(mod, "Data/Art/Shaders/Terrain/TerrainRenderBaked.fxo", b"mod terrain")
    # The search tries root first, selecting its winning layer, before terrain.
    assert EffectLibrary(GameData(root, mods=[mod])).resolve("TerrainRenderBaked.fx").data == b"base root"
    loose(mod, "Data/Art/Shaders/TerrainRenderBaked.fxo", b"mod root")
    library = EffectLibrary(GameData(root, mods=[mod]))
    assert library.resolve("TerrainRenderBaked.fx").data == b"mod root"


def test_packed_effect_is_not_watched(tmp_path, app, meg):
    root = install(tmp_path)
    mod = tmp_path / "mod"
    loose(root, "Data/Art/Shaders/MeshGloss.fxo", b"base loose")
    pack(mod, meg, "shaders.meg", [(r"DATA\ART\SHADERS\MeshGloss.fxo", b"mod packed")])
    manifest(mod, "shaders.meg")
    library = EffectLibrary(GameData(root, mods=[mod]))
    assert library.resolve("MeshGloss.fx") == (b"mod packed", "DATA/ART/SHADERS/MESHGLOSS.FXO", False)
    assert library._watcher.files() == []


def wait_until(predicate):
    timer = QElapsedTimer()
    timer.start()
    while not predicate() and timer.elapsed() < 5000:
        QTest.qWait(20)
    assert predicate(), "QFileSystemWatcher did not observe the replacement"


def test_loose_effect_reload_readds_replaced_file(tmp_path, app):
    root = install(tmp_path)
    path = loose(root, "Data/Art/Shaders/Terrain/MeshGloss.fxo", b"before")
    library = EffectLibrary(GameData(root))
    library.resolve("MeshGloss.fx")
    changes = []
    library.changed.connect(changes.append)
    replacement = path.with_suffix(".temporary")
    replacement.write_bytes(b"replacement")
    # Windows can briefly hold the file while the watcher/antivirus starts.
    timer = QElapsedTimer()
    timer.start()
    while True:
        try:
            replacement.replace(path)
            break
        except PermissionError:
            if timer.elapsed() >= 5000:
                raise
            QTest.qWait(20)
    wait_until(lambda: bool(changes) and str(path) in library._watcher.files())
    assert library.resolve("MeshGloss.fx").data == b"replacement"
    changes.clear()
    path.write_bytes(b"second edit")
    wait_until(lambda: bool(changes))
    assert changes[-1] == "MeshGloss.fx"
    assert library.resolve("MeshGloss.fx").data == b"second edit"


def test_loose_effect_deleted_then_recreated_is_watched(tmp_path, app):
    root = install(tmp_path)
    path = loose(root, "Data/Art/Shaders/MeshGloss.fxo", b"before")
    library = EffectLibrary(GameData(root))
    library.resolve("MeshGloss.fx")
    changes = []
    library.changed.connect(changes.append)
    path.unlink()
    wait_until(lambda: bool(changes))
    with pytest.raises(FileNotFoundError):
        library.resolve("MeshGloss.fx")
    changes.clear()
    path.write_bytes(b"after")
    wait_until(lambda: bool(changes) and str(path) in library._watcher.files())
    assert library.resolve("MeshGloss.fx").data == b"after"
