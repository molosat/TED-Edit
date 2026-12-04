# Covers GC test mod setup and the generated infantry XML without launching the game.
"""Check the attacker roster and fog override, including installation with shipped data."""

import importlib.util
import os
import tempfile
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

import pytest

TOOL_PATH: Path = Path(__file__).resolve().parents[1] / "tools" / "gc_test_mod.py"
REVEAL_TAG = "<Land_FOW_Reveal_Range>10000</Land_FOW_Reveal_Range>"
MIN_STORMTROOPER_COMPANIES = 4


@pytest.fixture(scope="module")
def gc_test_mod() -> ModuleType:
    spec: ModuleSpec | None = importlib.util.spec_from_file_location("gc_test_mod", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reveal_inserts_range_into_stormtrooper_block(gc_test_mod: ModuleType) -> None:
    infantry_xml = (
        '<GroundInfantry Name="Stormtrooper"><Max_Speed>1</Max_Speed></GroundInfantry>'
        '<GroundInfantry Name="Rebel_Trooper"></GroundInfantry>'
    )
    revealed_xml: str = gc_test_mod.reveal_attacker_infantry(infantry_xml)

    assert revealed_xml.count(REVEAL_TAG) == 1
    assert REVEAL_TAG in revealed_xml.split("</GroundInfantry>", 1)[0]
    assert '<GroundInfantry Name="Rebel_Trooper"></GroundInfantry>' in revealed_xml


def test_reveal_replaces_existing_range(gc_test_mod: ModuleType) -> None:
    infantry_xml = (
        '<GroundInfantry Name="Stormtrooper"><Land_FOW_Reveal_Range>300</Land_FOW_Reveal_Range></GroundInfantry>'
    )
    revealed_xml: str = gc_test_mod.reveal_attacker_infantry(infantry_xml)

    assert REVEAL_TAG in revealed_xml
    assert "300" not in revealed_xml


def test_reveal_refuses_missing_stormtrooper(gc_test_mod: ModuleType) -> None:
    with pytest.raises(ValueError):
        gc_test_mod.reveal_attacker_infantry('<GroundInfantry Name="Rebel_Trooper"></GroundInfantry>')


def test_attacker_forces_land_infantry_first(gc_test_mod: ModuleType) -> None:
    forces: tuple[str, ...] = gc_test_mod.ATTACKER_FORCES
    assert forces[:2] == ("Star_Destroyer", "Star_Destroyer")
    assert forces[2] == "Imperial_Stormtrooper_Squad"
    assert forces.count("Imperial_Stormtrooper_Squad") >= MIN_STORMTROOPER_COMPANIES


def test_install_writes_reveal_override(
    gc_test_mod: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    configured: str | None = os.environ.get("TEDEDIT_GAME_ROOT")
    if configured is None or not (Path(configured) / "Data").is_dir():
        pytest.skip("Set TEDEDIT_GAME_ROOT to check the installed infantry XML override")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    ted_path: Path = tmp_path / "test.ted"
    ted_path.write_bytes(b"test map")

    mod_folder: Path = gc_test_mod.install_gc_test_mod(Path(configured), ted_path, "Tatooine")

    override_path: Path = mod_folder / "Data" / "XML" / "GroundInfantry.xml"
    assert REVEAL_TAG in override_path.read_text(encoding="latin-1")
