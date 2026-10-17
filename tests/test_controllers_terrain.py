"""Terrain controllers, the active tool and the stroke engine."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import brushes, kernel
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.session import Session
from test_document_save import make_map  # noqa: F401
from test_map_transform import transform_map  # noqa: F401
from test_passreset import passreset_map  # noqa: F401
from test_ui_editor import app, window  # noqa: F401


@pytest.fixture
def terrain_hub(app, make_map):
    doc, _ = make_map(14, 14, lighting=True)
    hub = Controllers(Session(), prompts=Prompts())
    hub.session.set_document("map", doc)
    hub.configure_tools(doc, kernel.known_passability_codes())
    return hub, doc


def test_tool_choices_gate_the_brush_settings(terrain_hub, monkeypatch):
    hub, doc = terrain_hub
    session, height = hub.session_controller, hub.height
    choices = {choice.value: choice for choice in session.choices("tool")}
    assert choices["Raise"].enabled and choices["Select"].enabled and not choices["Place"].enabled
    assert session.tool_tooltip("Decals").startswith("Select to inspect. ")
    assert height.applicability("radius").enabled and not height.applicability("target").enabled
    session.set("tool", "Set height")
    assert hub.tool() == "Set height"
    assert height.applicability("target").enabled and not height.applicability("seed").enabled
    session.set("tool", "Decals")
    assert not height.applicability("radius").enabled
    session.set("recompute_lighting", True)
    hub.configure_tools(None, {})
    monkeypatch.setattr(hub.objects, "can_place", lambda: True)  # even a live placement catalogue cannot enable a disabled panel
    assert session.get("tool") == "Select" and session.get("recompute_lighting") is False
    assert hub.texture.choices("slot") == () and hub.texture.get("slot") is None
    assert hub.session.map_document is doc
    assert all(not choice.enabled for choice in session.choices("tool") if choice.value not in ("Select", "Cinematics"))
    assert next(c for c in session.choices("tool") if c.value == "Cinematics").enabled
    assert all(c.map_document is None for c in (hub.height, hub.texture, hub.passability, hub.water, session))
    hub.configure_tools(doc, kernel.known_passability_codes())
    assert hub.texture.choices("slot") and hub.height.map_document is doc


def test_stroke_engine_makes_one_undo_entry(terrain_hub):
    hub, doc = terrain_hub
    hub.session_controller.set("tool", "Raise")
    hub.height.set("radius", 45.0)
    hub.height.set("strength", 25.0)
    hub.strokes.begin(3, 2)
    assert hub.strokes.active and doc.history.stroke is not None and hub.pending_window is None
    hub.strokes.move(6, 2)
    hub.end_stroke()
    assert doc.history.labels == ("Raise",) and not hub.strokes.active and doc.dirty


def test_refused_brush_ends_the_stroke_and_reports(terrain_hub, monkeypatch):
    hub, doc = terrain_hub
    hub.session_controller.set("tool", "Raise")

    def refuse(*args, **kwargs):
        raise brushes.BrushRefused("plane-unavailable", "Synthetic refusal")
    monkeypatch.setattr(brushes, "raise_height", refuse)
    hub.strokes.begin(3, 2)
    assert not hub.strokes.active and doc.history.stroke is None
    assert hub.prompts.asked[-1][:2] == ("error", "Brush refused")


def test_brush_size_commands_clamp(terrain_hub):
    hub, _ = terrain_hub
    hub.height.set("radius", 100.0)
    hub.registry.run("brush.larger")
    assert hub.height.get("radius") == 125.0
    hub.registry.run("brush.smaller")
    assert hub.height.get("radius") == 100.0
    hub.height.set("radius", 1.0)
    hub.registry.run("brush.smaller")
    assert hub.height.get("radius") == 1.0


def test_passability_reset_confirms_and_counts(app, passreset_map):
    doc, _ = passreset_map
    hub = Controllers(Session(), prompts=Prompts())
    hub.session.set_document("map", doc)
    messages = []
    hub.passability.status.connect(lambda level, text: messages.append(text))
    before = doc.passability.copy()
    assert hub.registry.run("passability.reset") is None and not doc.dirty
    assert "painted codes" in hub.prompts.asked[-1][2]
    hub.prompts.answers.append("Yes")
    count = hub.registry.run("passability.reset")
    assert count == int(np.count_nonzero(before != doc.passability)) > 0
    assert messages[-1] == f"Reset Passability: {count} cells changed" and hub.pending_window is None


def test_tools_dock_is_a_view_of_the_controllers(window, make_map):
    doc, _ = make_map(14, 14, lighting=True)
    window.show_document(doc)
    session, height = window.controllers.session_controller, window.controllers.height
    window.tools_dock.set_tool("Raise")
    assert session.get("tool") == "Raise" and window.tools_dock.tool == "Raise"
    assert not window.tools_dock.target.isEnabled()
    session.set("tool", "Set height")
    assert window.tools_dock.buttons["Set height"].isChecked() and window.tools_dock.target.isEnabled()
    window.tools_dock.radius.setValue(45)
    assert height.get("radius") == 45.0 and window.tools_dock.brush().radius == 45.0
    height.set("strength", 2.5)
    assert window.tools_dock.strength.value() == 2.5
    window.lighting_action.setChecked(True)
    assert session.get("recompute_lighting") and window.tools_dock.recompute_lighting.isChecked()
    window.tools_dock.recompute_lighting.setChecked(False)
    assert not window.lighting_action.isChecked()


def test_height_map_reconstruction_does_not_reset_user_range(window, make_map):
    from tededit.ui.bindings import Binder
    from tededit.ui.height_map import HeightMapPanel
    doc, _ = make_map(14, 14, lighting=True)
    window.show_document(doc)
    height = window.controllers.height
    assert height.set("height_min", -123.0) and height.set("height_max", 456.0)
    binder = Binder(window.controllers.registry)
    panel = HeightMapPanel(window, controllers=window.controllers, binder=binder)
    try:
        panel.configure(doc)
        panel.refresh()
        window.tools_dock.configure(doc, kernel.known_passability_codes())
        assert (height.get("height_min"), height.get("height_max")) == (-123.0, 456.0)
        assert (panel.minimum.value(), panel.maximum.value()) == (-123.0, 456.0)
        brushes.raise_height(doc, brushes.Brush(radius=45, strength=25), (60, 40))
        assert (height.get("height_min"), height.get("height_max")) == tuple(round(float(v), 3) for v in doc.height_range())
    finally:
        binder.release()
        panel.deleteLater()
