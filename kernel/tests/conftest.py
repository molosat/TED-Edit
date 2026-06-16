import os
from pathlib import Path
import pytest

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
