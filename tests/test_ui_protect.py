"""The Protect tool, the protect regions list and the outlines (X1), in both shells."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from tededit.controllers.session_controller import SHAPE_UNAVAILABLE
from tededit.d3d import overlays
from tededit.document import MapDocument
from editing_helpers import (app, fake_3d, make_window, make_map, flat_map, read_only_map,  # noqa: F401
                             make_editable_map, selected_document)
from test_ui_shaping import (shape_window, shell, click, key, pixel, use, statuses,  # noqa: F401
                             object_map_space)
from test_viewport_input import mouse_move
from test_mirror_strokes import hub_for

CORNERS = ((200, 200), (440, 200), (440, 440))


def colours(rows):
    return rows[:, 3].view(np.uint32)


def planes(doc):
    return doc.heights.tobytes(), doc.layers.tobytes(), doc.passability.tobytes()


def test_protect_polygon_enter_adds_a_region_in_one_entry(shape_window, flat_map):
    window, doc, shape = shape_window, flat_map, shape_window.controllers.shape
    found = statuses(window)
    before = planes(doc)
    use(window, "Protect")
    for x, y in CORNERS:
        click(window, x, y)
    key(window, Qt.Key_Enter)
    assert len(doc.sidecar.protect) == 1 and len(doc.sidecar.protect[0].polygon) == 3
    assert doc.history.labels[-1] == "Protect region"
    assert doc.sidecar_dirty and not doc.map_dirty and planes(doc) == before
    assert any("Protect region added" in text for _level, text in found)
    assert not shape.pending()


def test_protect_lasso_and_esc(shape_window, flat_map):
    window, doc, shape = shape_window, flat_map, shape_window.controllers.shape
    view = window.terrain_view
    use(window, "Protect")
    for x, y in CORNERS:
        click(window, x, y)
    key(window, Qt.Key_Escape)
    assert doc.sidecar.protect == () and not doc.dirty and doc.history.labels == ()
    QTest.mousePress(view, Qt.LeftButton, Qt.ShiftModifier, pixel(window, 200, 200))
    for x, y in ((440, 200), (440, 440), (200, 440), (200, 210)):
        point = pixel(window, x, y)
        view.input.move(mouse_move(point.x(), point.y(), Qt.LeftButton, Qt.ShiftModifier))
    QTest.mouseRelease(view, Qt.LeftButton, Qt.ShiftModifier, pixel(window, 200, 210))
    assert len(shape.points) > 60 and not shape.lasso
    key(window, Qt.Key_Return)
    assert len(doc.sidecar.protect) == 1 and doc.history.labels == ("Protect region",)
    assert doc.protected[16, 16]


def test_degenerate_protect_refused_with_status(shape_window, flat_map):
    window, doc = shape_window, flat_map
    found = statuses(window)
    use(window, "Protect")
    click(window, 200, 200)
    click(window, 400, 200)
    window.controllers.registry.run("shape.apply")
    assert any(level == "warning" and "three distinct corners" in text for level, text in found)
    assert doc.sidecar.protect == () and doc.history.labels == ()


def test_delete_and_delete_all_are_undoable(flat_map):
    hub = hub_for(flat_map)
    doc = flat_map
    protect = hub.protect
    assert protect.add(((100, 100), (300, 100), (300, 300)))
    assert protect.add(((400, 400), (500, 400), (500, 500)))
    assert [r.name for r in doc.sidecar.protect] == ["Region 1", "Region 2"]
    assert protect.region_texts()[0].startswith("Region 1: 3 corners, ")
    protect.select(0)
    assert protect.delete()
    assert [r.name for r in doc.sidecar.protect] == ["Region 2"]
    assert doc.history.labels[-1] == "Delete protect region"
    hub.prompts.answers = ["Yes"]
    assert protect.clear()
    assert doc.sidecar.protect == () and doc.history.labels[-1] == "Delete protect regions"
    doc.undo()
    assert [r.name for r in doc.sidecar.protect] == ["Region 2"]
    doc.undo()
    assert len(doc.sidecar.protect) == 2


def test_outlines_in_2d_and_3d_follow_the_layer_toggle(shape_window, flat_map):
    window = shape_window
    hub = window.controllers
    hub.protect.add(((100, 100), (300, 100), (300, 300)))
    outlines = window.view._feature_overlays.protect
    assert len(outlines) == 1 and outlines[0][0] == outlines[0][-1]
    assert window.terrain_view._feature_overlays.protect == outlines
    rows = overlays.feature_overlay_lines(window.terrain_view._feature_overlays)
    assert (colours(rows) == overlays.PROTECT).any()
    hub.view.set("protect_visible", False)
    assert window.view._feature_overlays.protect == ()
    rows = overlays.feature_overlay_lines(window.terrain_view._feature_overlays)
    assert not (colours(rows) == overlays.PROTECT).any()
    hub.view.set("protect_visible", True)


@pytest.mark.parametrize("shell", ["legacy"])
def test_outlines_follow_undo_redo_and_open(shape_window, flat_map):
    window, doc = shape_window, flat_map
    hub = window.controllers
    hub.protect.add(((100, 100), (300, 100), (300, 300)))
    assert window.view._feature_overlays.protect
    doc.undo()
    assert window.view._feature_overlays.protect == ()
    doc.redo()
    assert len(window.view._feature_overlays.protect) == 1
    doc.save()
    assert window.open_map(doc.path)
    assert len(window.view._feature_overlays.protect) == 1
    assert window.document.sidecar.protect == doc.sidecar.protect


def test_protect_reachable_in_both_shells(shape_window, flat_map, app, shell):
    window = shape_window
    keys = {"protect.regions", "protect.draw", "protect.delete", "protect.clear", "view.protect_visible"}
    assert keys <= window.shell.reachable(), keys - window.shell.reachable()
    hub = window.controllers
    operations = [c.value for c in hub.height.choices("operation")]
    assert operations[-5:] == ["Ramp", "Plateau", "Stamp", "Protect", "Path"]    # Path (X4) after Protect
    if shell == "legacy":
        names = list(window.tools_dock.buttons)
        assert names[names.index("Plateau") + 1 : names.index("Plateau") + 3] == ["Stamp", "Protect"]


def test_protect_ignores_live_mirror(flat_map):
    hub = hub_for(flat_map)
    hub.session_controller.set("mirror", "X")
    hub.session_controller.set("tool", "Protect")
    shape = hub.shape
    for corner in ((100.0, 100.0), (200.0, 100.0), (200.0, 200.0)):
        shape.add_point(*corner)
    assert shape.preview().images == ()
    assert shape.apply()
    assert len(flat_map.sidecar.protect) == 1
    assert flat_map.sidecar.protect[0].polygon == ((100.0, 100.0), (200.0, 100.0), (200.0, 200.0))


@pytest.mark.parametrize("shell", ["legacy"])
def test_read_only_and_space_maps_disable_protect_with_reason(make_window, read_only_map, app, shell):
    from test_ui_shells import FakeTerrainView  # noqa: F401
    window = make_window()
    for doc in (read_only_map, MapDocument.from_bytes(object_map_space())):
        window.show_document(doc)
        app.processEvents()
        session = window.controllers.session_controller
        choice = next(c for c in session.choices("tool") if c.value == "Protect")
        assert not choice.enabled and choice.reason == SHAPE_UNAVAILABLE
        assert not session.set("tool", "Protect")
        assert window.controllers.registry.state("protect.draw").enabled is False
        assert not window.controllers.protect.add(((0, 0), (40, 0), (0, 40)))
