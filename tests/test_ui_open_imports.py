"""Opening a map pays for no first-use import on the GUI thread."""

import os
import subprocess
import sys

import pytest

from test_ui_shells import app, fake_3d, make_window  # noqa: F401
from test_document_save import make_map  # noqa: F401  (fixture)


@pytest.mark.skipif(os.environ.get("TEDEDIT_OPEN_IMPORTS_CHILD") != "1", reason="run by a fresh subprocess")
def test_open_map_leaves_numpy_ma_unimported_child(make_window, make_map, monkeypatch):
    from tededit.camera_math import overhead
    from tededit.controllers import camera
    # A real map carries its camera; one without has its first pose framed
    # from a terrain mesh (terrain.compact_slot_remap's np.unique).
    monkeypatch.setattr(camera, "map_camera", overhead)
    window = make_window()
    doc, _ = make_map(14, 14, lighting=True)
    assert "numpy.ma" not in sys.modules, "imported before the open: the check below would prove nothing"
    assert window.open_map(doc.path)
    assert "numpy.ma" not in sys.modules


def test_open_map_leaves_numpy_ma_unimported(tmp_path):
    # np.unique tests np.ma.is_masked, and its first call imports numpy.ma:
    # about 20 ms in the editor's process, which the layer legend's slot
    # count added to every first open (D3D9 or OpenGL) on the real map.
    # Only a fresh process shows it; this suite's other tests import it.
    env = dict(os.environ, TEDEDIT_OPEN_IMPORTS_CHILD="1", PYTHONIOENCODING="utf-8")
    env.pop("PYTEST_ADDOPTS", None)     # an outer run's -n or -k must not reach the child
    env.pop("PYTEST_PLUGINS", None)     # nor a plugin that imports numpy.ma before the open
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
                             __file__ + "::test_open_map_leaves_numpy_ma_unimported_child",
                             "--basetemp", str(tmp_path / "child")],
                            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_legend_slot_count_matches_unique():
    import numpy as np
    from tededit.ui.docks import _slots_used
    grid = np.random.default_rng(3).choice(np.array([0, 4, 9, 255], np.uint8), size=(33, 17))
    assert _slots_used(grid) == {int(v) for v in np.unique(grid)} == {0, 4, 9, 255}
    assert _slots_used(np.zeros((2, 2), np.uint8)) == {0}
    assert _slots_used(np.array([[3, 1], [1, 3]], np.int32)) == {1, 3}
