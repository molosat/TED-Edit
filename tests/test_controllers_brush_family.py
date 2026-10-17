"""Family memory, placement metadata and the actual Legacy brush controls."""
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from editing_helpers import (app, fake_3d, make_window, flat_map, hub, legacy_window,
                             changed_cells, cells_within)  # noqa: F401


def test_family_brushes_survive_tool_switch(hub):
    hub.session_controller.set("tool", "Raise"); hub.height.set("radius", 50.0)
    hub.session_controller.set("tool", "Paint texture"); hub.texture.set("radius", 10.0)
    hub.session_controller.set("tool", "Raise")
    assert hub.height.get("radius") == 50.0 and hub.texture.get("radius") == 10.0
    assert hub.brush_for("Paint texture").radius == 10.0 and hub.brush_for("Lower").radius == 50.0
    assert hub.brush_for("Select") is None


def test_stroke_uses_the_family_brush(hub, flat_map):
    hub.texture.set("radius", 20.0); hub.height.set("radius", 200.0)
    hub.session_controller.set("tool", "Paint texture")
    before = flat_map.layers.copy(); hub.texture.set("slot", 2)
    hub.strokes.begin(10, 10); hub.end_stroke()
    assert changed_cells(flat_map, before) and changed_cells(flat_map, before) <= cells_within(10, 10, 20.0)


def test_bracket_commands_resize_the_active_family(hub):
    hub.session_controller.set("tool", "Paint passability"); before = hub.height.get("radius")
    hub.registry.run("brush.larger")
    assert hub.passability.get("radius") == 125.0 and hub.height.get("radius") == before


def test_legacy_tools_dock_binds_the_active_family(legacy_window):
    legacy_window.controllers.session_controller.set("tool", "Paint texture")
    assert "texture.radius" in legacy_window.binder.widgets


@pytest.mark.parametrize("tool,family", [("Raise", "height"), ("Paint texture", "texture"),
                                        ("Paint passability", "passability")])
def test_family_controls_update_real_map_ring(legacy_window, tool, family):
    w = legacy_window
    w.controllers.session_controller.set("tool", tool)
    spin = w.tools_dock.radius
    spin.lineEdit().selectAll(); QTest.keyClicks(spin.lineEdit(), "42")
    QTest.keyClick(spin, Qt.Key_Return)
    w.tools_dock.shape.setCurrentIndex(w.tools_dock.shape.findData("square"))
    assert w.view._brush.radius == 42 and w.view._brush.shape == "square"
    assert getattr(w.controllers, family).get("radius") == 42


def test_operation_tracks_legacy_height_buttons_and_remembers(hub):
    hub.session_controller.set("tool", "Smooth")
    assert hub.height.get("operation") == "Smooth"
    hub.session_controller.set("tool", "Paint texture")
    assert hub.height.get("operation") == "Smooth"
    hub.height.set("operation", "Lower")
    assert hub.tool() == "Lower"
