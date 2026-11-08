"""Mask filter controls in both shells and the greyed brush preview (X1)."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import statistics
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from tededit.controllers.protect import MASK_PREVIEW_POINTS
from tededit.document import MapDocument
from tededit.ui.classic.pane import ToolPane
from tededit.ui.main_window import MainWindow
from tededit.d3d import overlays
from editing_helpers import (app, fake_3d, make_window, make_map, flat_map, bumpy_map,  # noqa: F401
                             make_editable_map, selected_document)
from test_ui_shaping import shape_window, shell  # noqa: F401
from test_ui_interface_switch import switch
from test_mirror_strokes import hub_for, stroke

FAMILIES = ("height", "texture", "passability")
NAMES = ("mask_height_min", "mask_height_max", "mask_slope_min", "mask_slope_max", "mask_slots",
         "mask_codes", "mask_zones", "mask_polygon", "mask_invert", "mask_polygon_draw", "mask_polygon_clear")


def colours(rows):
    return rows[:, 3].view(np.uint32)


def test_mask_settings_reachable_in_both_shells(shape_window, flat_map, app, shell):
    window = shape_window
    hub = window.controllers
    for family, tool in (("height", "Raise"), ("texture", "Paint texture"), ("passability", "Paint passability")):
        assert hub.session_controller.set("tool", tool)
        app.processEvents()
        reachable = window.shell.reachable()
        missing = {f"{family}.{name}" for name in NAMES} - reachable
        assert not missing, (shell, missing)


def test_mask_polygon_drawn_in_2d_and_3d(shape_window, flat_map, app):
    """Draw mask polygon routes the gesture to both views; the stored
    polygon is outlined in 2D and 3D for its family's tools (row 1.7)."""
    from tededit.controllers.terrain import MASK_POLYGON_TOOL
    window = shape_window
    hub = window.controllers
    assert hub.session_controller.set("tool", "Raise")
    app.processEvents()
    assert hub.height.mask_polygon_draw()
    app.processEvents()
    assert window.view.object_tool == MASK_POLYGON_TOOL
    assert window.terrain_view._tool == MASK_POLYGON_TOOL
    square = ((100.0, 100.0), (400.0, 100.0), (400.0, 400.0), (100.0, 400.0))
    for point in square:
        hub.shape.add_point(*point)
    assert hub.shape.apply()
    app.processEvents()
    assert window.view.object_tool == "Raise"
    outline = (square + (square[0],),)
    assert window.view._feature_overlays.mask_polygon == outline
    assert window.terrain_view._feature_overlays.mask_polygon == outline
    rows = overlays.feature_overlay_lines(window.terrain_view._feature_overlays)
    assert (colours(rows) == overlays.MASK_POLYGON).any()
    assert hub.session_controller.set("tool", "Paint texture")      # another family's mask: no outline
    app.processEvents()
    assert window.view._feature_overlays.mask_polygon == ()
    assert hub.session_controller.set("tool", "Plateau")             # the height mask serves Plateau
    app.processEvents()
    assert window.view._feature_overlays.mask_polygon == outline
    assert hub.height.mask_polygon_clear()
    app.processEvents()
    assert window.view._feature_overlays.mask_polygon == ()


@pytest.mark.parametrize("shell", ["legacy"])
def test_legacy_mask_group_follows_the_family(
    shape_window: MainWindow, flat_map: MapDocument, app: QApplication,
) -> None:
    window: MainWindow = shape_window
    pane: ToolPane = window.shell.tool_pane
    # LF-D1 keeps masks inline with the brush family they constrain.
    for page_id, tool, family in (("height", "Raise", "height"), ("texture", "Paint texture", "texture"),
                                  ("height", "Ramp", "height"),
                                  ("texture", "Paint passability", "passability"), ("objects", "Select", "")):
        pane.page_actions[page_id].trigger()
        assert window.controllers.session_controller.set("tool", tool)
        app.processEvents()
        shown: set[str] = {
            row.key for page in pane.pages.values() for row in page.rows
            if any(row.key.startswith(owner + ".mask_") for owner in FAMILIES)
            and row.control.isVisibleTo(window)
        }
        expected: set[str] = {f"{family}.{name}" for name in NAMES} if family else set()
        assert shown == expected, tool
        for row in pane.pages[page_id].rows:
            if row.key in expected:
                assert row.label is not None and row.label.isVisibleTo(window), row.key
    # LF-D1 as built in LF8: TED-Edit extras sit in one TED-Edit group after the original groups.
    for page_id, group_name in (("height", "TED-Edit"), ("texture", "TED-Edit")):
        assert "Advanced" not in pane.pages[page_id].groups
        for row in pane.pages[page_id].rows:
            if ".mask_" in row.key:
                assert pane.pages[page_id].template_layout.row_groups[row.control] == group_name, row.key


@pytest.mark.parametrize("shell", ["legacy"])
def test_choice_set_drops_vanished_slots(shape_window, flat_map, app):
    window = shape_window
    doc = window.document
    hub = window.controllers
    dock = window.tools_dock
    dock.buttons["Raise"].click()
    app.processEvents()
    from tededit.ui.scatter_editors import ChoiceChecklist
    checklist = dock.findChild(ChoiceChecklist, "height.mask_slots")
    assert 3 in checklist.checks
    checklist.checks[3].setChecked(True)
    assert hub.height.get("mask_slots") == frozenset({3})
    doc.layer_names = [("" if slot == 3 else name) for slot, name in enumerate(doc.layer_names)]
    hub.height.request_refresh()
    window.flush_chrome()
    app.processEvents()
    assert 3 not in checklist.checks
    stroke(hub, "Raise", [(10, 10), (12, 10)], radius=60.0, strength=20.0)


@pytest.mark.parametrize("shell", ["legacy", "modern"])
def test_masked_points_grey_in_2d_and_3d(shape_window, bumpy_map, app):
    window = shape_window
    hub = window.controllers
    assert hub.session_controller.set("tool", "Raise")
    hub.height.set("radius", 100.0)
    window.update_readout(16, 16)
    assert window.view._feature_overlays.masked == ()
    hub.height.set("mask_height_max", 10.0)
    window.update_readout(16, 16)
    masked = window.view._feature_overlays.masked
    assert masked and (320.0, 320.0) in masked and (340.0, 320.0) in masked
    assert window.terrain_view._feature_overlays.masked == masked
    rows = overlays.feature_overlay_lines(window.terrain_view._feature_overlays)
    assert (colours(rows) == overlays.GREY).sum() == 4 * len(masked)
    hub.height.set("mask_height_max", None)
    window.update_readout(16, 16)
    assert window.view._feature_overlays.masked == ()


def test_masked_preview_hover_cost(tmp_path):
    rng = np.random.default_rng(1)
    doc = make_editable_map(tmp_path, rng.integers(-2000, 2000, (257, 257)).astype(np.int16))
    hub = hub_for(doc)
    hub.session_controller.set("tool", "Raise")
    hub.height.set("radius", 200.0)
    hub.height.set("mask_height_max", 0.0)
    hub.height.set("mask_slope_max", 30.0)
    protect = hub.protect
    times = []
    for i in range(100):
        start = time.perf_counter()
        protect.hover(1000.0 + 20 * (i % 50), 2000.0 + 20 * (i // 50))
        times.append((time.perf_counter() - start) * 1000)
    assert statistics.median(times) <= 2.0, statistics.median(times)
    points = protect.masked_points()
    assert 0 < len(points) <= MASK_PREVIEW_POINTS
    protect.hover(1000.0 + 20 * 49, 2020.0)
    assert protect.masked_points() is points            # a cache hit: no new tuple
