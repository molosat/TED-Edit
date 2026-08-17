import os
from dataclasses import dataclass
from pathlib import Path
import pytest


@dataclass(frozen=True)
class ScaleInput:
    project: str | None
    manifest: str | None
    game: str | None


def select_semantic_scale_input(environ) -> ScaleInput:
    project = environ.get("EAW_SEMANTIC_SCALE_PROJECT")
    manifest = environ.get("EAW_SEMANTIC_SCALE_MANIFEST")
    if bool(project) == bool(manifest):
        if project:
            pytest.fail("set only one semantic scale input")
        pytest.skip(
            "set EAW_SEMANTIC_SCALE_PROJECT or EAW_SEMANTIC_SCALE_MANIFEST")
    game = environ.get("EAW_SEMANTIC_SCALE_GAME")
    if project and game not in {"eaw", "foc"}:
        pytest.fail("set EAW_SEMANTIC_SCALE_GAME to eaw or foc for a project root")
    return ScaleInput(project, manifest, game)


@pytest.fixture(scope="session")
def semantic_scale_input() -> ScaleInput:
    return select_semantic_scale_input(os.environ)

_DEFAULT = r"C:\Program Files (x86)\Steam\steamapps\common\Star Wars Empire at War"

@pytest.fixture(scope="session")
def install() -> Path:
    root = Path(os.environ.get("EAW_INSTALL", _DEFAULT))
    if not root.exists():
        pytest.skip(f"EaW install not found at {root} (set EAW_INSTALL)")
    return root

@pytest.fixture(scope="session")
def foc_data(install: Path) -> Path:
    d = install / "corruption" / "Data"
    if not d.exists():
        pytest.skip("FoC corruption/Data not found")
    return d

@pytest.fixture(scope="session")
def eaw_data(install: Path) -> Path:
    d = install / "GameData" / "Data"
    if not d.exists():
        pytest.skip("EaW GameData/Data not found")
    return d
