"""Retail launch and installation checks using fake game folders."""

import os
from pathlib import Path
import subprocess

import pytest

from tededit import testgame


@pytest.fixture
def game(tmp_path):
    root = tmp_path / "game"
    (root / "Data").mkdir(parents=True)
    (root / "swfoc.exe").write_bytes(b"dummy")
    return root


def test_executable_priority_and_missing(game):
    fallback = game / "StarWarsG.exe"
    fallback.write_bytes(b"dummy")
    assert testgame.game_executable(game) == game / "swfoc.exe"
    (game / "swfoc.exe").unlink()
    assert testgame.game_executable(game) == fallback
    fallback.unlink()
    with pytest.raises(ValueError, match="No swfoc.exe or StarWarsG.exe"):
        testgame.game_executable(game)


@pytest.mark.parametrize("slot", ["", "_MP_LAND_", "UTAPAU", "_MP_LAND_X.TED",
                                  "../_MP_LAND_X", "_MP_LAND_A/B", "_MP_OTHER_X", "_MP_LAND_X\n"])
def test_invalid_slot(game, tmp_path, slot):
    with pytest.raises(ValueError, match="Slot"):
        testgame.install_test_map(tmp_path / "missing.ted", game, game / "Mods/Test", slot)
    assert not (game / "Mods").exists()


@pytest.mark.parametrize("folder", [".", "Data", "Data/Art/Maps", "Data/../Data/child"])
def test_refuse_game_directories(game, tmp_path, folder):
    with pytest.raises(ValueError, match="mod folder"):
        testgame.install_test_map(tmp_path / "missing.ted", game, game / folder, "_MP_LAND_X")


@pytest.mark.parametrize("slot", ["_mp_land_utapau", "_mp_space_ryloth"])
def test_atomic_install(game, tmp_path, monkeypatch, slot):
    source = tmp_path / "saved.ted"
    source.write_bytes(bytes(range(256)))
    mod = game / "Mods/Test"
    target = mod / "Data/Art/Maps" / f"{slot.upper()}.TED"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"old")
    replace = os.replace
    calls = []
    def observed(temporary, destination):
        assert Path(temporary).parent == target.parent
        assert target.read_bytes() == b"old"
        calls.append(destination)
        replace(temporary, destination)
    monkeypatch.setattr(testgame.os, "replace", observed)
    assert testgame.install_test_map(source, game, mod, slot) == target
    assert calls == [target]
    assert target.read_bytes() == source.read_bytes()
    assert list(target.parent.iterdir()) == [target]


def test_failed_replace_preserves_slot(game, tmp_path, monkeypatch):
    source = tmp_path / "saved.ted"
    source.write_bytes(b"new")
    mod = game / "Mods/Test"
    target = testgame.install_test_map(source, game, mod, "_MP_LAND_X")
    source.write_bytes(b"changed")
    def fail(*args):
        raise OSError("replace failed")
    monkeypatch.setattr(testgame.os, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        testgame.install_test_map(source, game, mod, "_MP_LAND_X")
    assert target.read_bytes() == b"new"
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize("windowed", [True, False])
@pytest.mark.parametrize("internal", [True, False])
def test_arguments(game, tmp_path, internal, windowed):
    mod = game / "Mods/Test Mod" if internal else tmp_path / "external mod"
    argv, cwd = testgame.launch_arguments(game, mod, windowed)
    value = "Mods\\Test Mod" if internal else str(mod.resolve()).replace("/", "\\")
    assert argv == [str(game / "swfoc.exe"), f"MODPATH={value}"] + (["WINDOWED"] if windowed else [])
    assert cwd == game


def test_slot_names():
    class FakeData:
        def list(self, pattern):
            assert pattern == "DATA/ART/MAPS/_MP_LAND_*.TED"
            return ["DATA/ART/MAPS/_MP_LAND_Z.TED", "DATA/ART/MAPS/_mp_land_a.ted",
                    "DATA/ART/MAPS/_MP_LAND_A.TED", "DATA/ART/MAPS/_MP_SPACE_X.TED"]
    assert testgame.slot_names(FakeData(), "land") == ["_MP_LAND_A", "_MP_LAND_Z"]
    assert testgame.slot_names(None, "space") == []
    class BrokenData:
        def list(self, pattern):
            raise OSError("unavailable")
    assert testgame.slot_names(BrokenData(), "space") == []


def test_launch_injection(game):
    calls = []
    process = object()
    def popen(argv, **kwargs):
        calls.append((argv, kwargs))
        return process
    assert testgame.launch(game, game / "Mods/Test", True, popen=popen) is process
    argv, options = calls[0]
    assert argv[-1] == "WINDOWED" and options["cwd"] == game
    if os.name == "nt":
        assert options["creationflags"] == subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        assert options["start_new_session"]


def test_install_never_copies_the_sidecar(game, tmp_path):
    from tededit import sidecar
    source = tmp_path / "saved.ted"
    source.write_bytes(b"map")
    sidecar.write(sidecar.path_for(source), sidecar.Sidecar(
        (sidecar.ProtectRegion("a", ((0.0, 0.0), (40.0, 0.0), (0.0, 40.0))),)))
    target = testgame.install_test_map(source, game, game / "Mods/Test", "_MP_LAND_X")
    assert list(target.parent.glob("*.tededit.json")) == []
    assert [p.name for p in target.parent.iterdir()] == [target.name]
