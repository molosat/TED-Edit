"""The Terrace height brush (X1)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from tededit import brushes
from tededit.document import MapDocument
from tededit.ui.classic.pane import ClassicPage, ToolPane
from tededit.ui.main_window import MainWindow
from tededit.brushes import Brush
from tededit.seeded import rng_for
from tededit.sidecar import ProtectRegion, Sidecar
from editing_helpers import (app, fake_3d, make_window, make_map, flat_map, make_editable_map,  # noqa: F401
                             selected_document)
from test_mirror_strokes import hub_for, stroke
from test_ui_shaping import shape_window, shell  # noqa: F401

HS = 25 / 512


@pytest.fixture
def slope_map(tmp_path):
    """World heights rising 0 to 640 along x (33 x 33)."""
    heights = np.tile(np.round(np.arange(33) * 20 / HS).astype(np.int16), (33, 1))
    return make_editable_map(tmp_path, heights)


def levels(step=50.0, jitter=0.0, seed=1):
    return brushes.terrace_levels(step, jitter, rng_for(seed, 0), HS)


def test_terrace_snaps_to_levels_without_jitter(slope_map):
    doc = slope_map
    before = doc.heights.copy()
    brush = Brush("square", 200.0, 1.0, "constant")
    assert brushes.terrace(doc, brush, (320.0, 320.0), levels=levels(), step=50.0, corner=0.0)
    touched = before != doc.heights
    assert touched.any()
    world = doc.heights[touched] * HS
    assert (np.abs(world - np.round(world / 50.0) * 50.0) <= HS).all()


def test_corner_one_keeps_midpoints(tmp_path):
    heights = np.zeros((33, 33), dtype=np.int16)
    heights[:, :16] = round(25 / HS)          # halfway between the levels 0 and 50
    heights[:, 16:] = round(50 / HS)          # on a level
    doc = make_editable_map(tmp_path, heights)
    before = doc.heights.copy()
    brush = Brush("square", 300.0, 1.0, "constant")
    brushes.terrace(doc, brush, (320.0, 320.0), levels=levels(), step=50.0, corner=1.0)
    assert (np.abs(doc.heights.astype(int) - before) <= 1).all()


def test_jitter_is_seeded_and_stable_across_strokes():
    k0, a = levels(jitter=0.6, seed=7)
    k0b, b = levels(jitter=0.6, seed=7)
    assert k0 == k0b and np.array_equal(a, b)
    _, c = levels(jitter=0.6, seed=8)
    assert not np.array_equal(a, c)
    assert (np.abs(a) <= 0.6 * 50 / 2).all()
    code = ("from tededit import brushes; from tededit.seeded import rng_for; "
            "print(repr(brushes.terrace_levels(50.0, 0.6, rng_for(7, 0), 25/512)[1][:5].tolist()))")
    other = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": "123"})
    assert eval(other.stdout) == a[:5].tolist()


def test_terrace_is_one_entry_per_stroke_labelled_terrace(slope_map):
    hub = hub_for(slope_map)
    stroke(hub, "Terrace", [(10, 10), (14, 10), (18, 10)], radius=80.0, strength=1.0)
    assert slope_map.history.labels == ("Terrace",)
    hub.height.set("terrace_jitter", 0.5)
    stroke(hub, "Terrace", [(10, 20), (18, 20)], radius=80.0, strength=1.0)
    assert slope_map.history.labels == ("Terrace", "Terrace")


def test_terrace_respects_mask_protection_and_mirror(slope_map):
    doc = slope_map
    doc.set_sidecar(Sidecar((ProtectRegion("a", ((0.0, 0.0), (200.0, 0.0), (200.0, 640.0), (0.0, 640.0))),)),
                    label="Protect region")
    hub = hub_for(doc)
    hub.height.set("mask_height_max", 500.0)
    hub.session_controller.set("mirror", "X")
    before = doc.heights.copy()
    stroke(hub, "Terrace", [(8, 16), (8, 17)], radius=200.0, strength=1.0, terrace_step=70.0)
    changed = before != doc.heights
    assert changed.any()
    assert not changed[doc.protected].any()
    assert not changed[before * HS > 500.0].any()
    assert changed[:, 17:].any()          # the mirrored image changed the right half


def test_terrace_reachable_in_both_shells(
    shape_window: MainWindow, flat_map: MapDocument, app: QApplication, shell: str,
) -> None:
    window = shape_window
    keys = {"height.terrace_step", "height.terrace_jitter", "height.terrace_corner", "height.terrace_seed",
            "height.terrace_reroll"}
    assert window.controllers.session_controller.set("tool", "Terrace")
    app.processEvents()
    assert keys <= window.shell.reachable(), keys - window.shell.reachable()
    operations = [c.value for c in window.controllers.height.choices("operation")]
    assert operations[operations.index("Noise") + 1] == "Terrace"
    if shell == "legacy":
        names = list(window.tools_dock.buttons)
        assert names[names.index("Noise") + 1] == "Terrace"
        pane: ToolPane = window.shell.tool_pane
        page: ClassicPage = pane.pages["height"]
        assert pane.current_page_id == "height" and page.groups["Terrace"].isVisibleTo(window)
        for key in keys:
            assert all(control.isVisibleTo(window) for control in page.controls[key]), key
        assert window.controllers.session_controller.set("tool", "Raise")
        assert not page.groups["Terrace"].isVisibleTo(window)


def test_reroll_changes_the_seed(flat_map):
    hub = hub_for(flat_map)
    seed = hub.height.get("terrace_seed")
    assert hub.height.terrace_reroll()
    assert hub.height.get("terrace_seed") != seed
