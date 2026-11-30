"""M3 review regressions and optional hidden-shell idle preparation."""
from time import perf_counter
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QWidget

from tededit import fields, kernel
from tededit.controllers import Controllers
from tededit.session import Session
from tededit.ui.bindings import Binder
from tededit.ui.controls import build_control
from tededit.ui.shells.chips import CameraChips, LayerMenu, LAYER_SUPPORT
from tededit.ui.shells.modern import ModernShell
from test_ui_interface_switch import switch
from test_ui_shells import app, fake_3d, make_window, make_map, map_window, type_pending  # noqa: F401
from editing_helpers import material_map, settings_map  # noqa: F401


def test_material_refusal_restores_value_and_reports_to_status_and_toast(make_window, material_map, app):
    window = make_window()
    doc, _ = material_map
    window.show_document(doc)
    assert switch(window, app, "modern") == (True, "")
    shell = window.shell
    assert shell.activate_entry("Texture")
    bundle = shell.right_panel.controls["texture.layer_material"]
    name = "terrain.layer_texture_scale"
    editor = bundle.editors[name]
    original = fields.read_value(doc, name, editor.displayed_target)
    before = doc.preview_bytes, tuple(doc.history.labels)
    type_pending(editor.spins[0], "1e39")
    editor.spins[0].editingFinished.emit()
    assert (doc.preview_bytes, tuple(doc.history.labels)) == before
    assert editor.value(pending=True) == original
    assert name not in bundle._dirty_fields
    assert bundle.prepare_pending() == []
    assert "refused" in window.statusBar().currentMessage()
    assert shell.toasts.messages[-1] == window.statusBar().currentMessage()


def test_switch_reveals_hidden_lazy_details_draft(map_window, app):
    window = map_window
    assert switch(window, app, "modern") == (True, "")
    shell = window.shell
    assert shell.activate_entry("Height")
    panel = shell.right_panel
    radius = panel.controls["height.radius"]
    radius.inner.selectAll()
    QTest.keyClicks(radius.inner, "-")
    assert shell.activate_entry("Texture")
    panel.pin(True)
    panel.tabs.setCurrentWidget(panel.layers)
    assert not radius.isVisible()
    ok, reason = switch(window, app, "legacy")
    assert not ok and "Radius" in reason
    assert window.shell is shell
    assert panel.controls is panel.pages["height"][1]
    assert panel.tabs.currentWidget() is panel.details
    assert radius.isVisible() and radius.inner.hasFocus()
    assert radius.inner.text() == "-"
    point = radius.inner.mapTo(panel.scroll.viewport(), radius.inner.rect().center())
    assert panel.scroll.viewport().rect().contains(point)


def test_composite_range_tracks_map_bounds_without_replacing_draft(app, make_map):
    hub = Controllers(Session())
    root, binder = QWidget(), Binder(hub.registry)
    control = build_control(binder.scope(root), "height.height_min", hub.height.setting("height_min"), root)
    doc, _ = make_map(14, 14, lighting=True)
    hub.session.set_document("map", doc)
    hub.configure_tools(doc, kernel.known_passability_codes())
    assert (control.minimum, control.maximum) == hub.height.setting("height_min").bounds(hub.height)
    control.set_text("-")
    control.set_binding_range(0, 1)  # stale composite bounds, as on an old document
    binder.refresh()
    assert (control.minimum, control.maximum) == hub.height.setting("height_min").bounds(hub.height)
    assert control.text() == "-" and control.capture_draft("height.height_min").error
    control.clear_draft()
    binder.refresh()
    assert control.slider is not None
    QTest.keyClick(control.slider, Qt.Key.Key_End)
    assert hub.height.get("height_min") == pytest.approx(hub.height.get("height_max"))
    assert control.maximum == hub.height.setting("height_min").bounds(hub.height)[1]
    binder.release()
    root.deleteLater()


def test_layer_chips_use_installed_adapter_despite_saved_preference(map_window):
    hub = map_window.controllers
    hub.session_controller.set("renderer", "Direct3D9")
    # The GL adapter supports only these generic toggles. The saved preference
    # deliberately remains D3D, exactly as after automatic renderer fallback.
    installed = SimpleNamespace(set_show_objects=lambda *_: None, set_overlay=lambda *_: None)
    chips = LayerMenu(hub, renderer=lambda: installed)
    for key in LAYER_SUPPORT:
        assert not chips.items[key].isEnabled(), key
        assert "installed renderer" in chips.items[key].toolTip()
    assert chips.items["objects"].isEnabled()
    installed = SimpleNamespace(**{method: lambda *_: None for method in LAYER_SUPPORT.values()})
    hub.session_controller.set("renderer", "OpenGL")
    chips.refresh()
    assert chips.items["wireframe"].isEnabled()
    chips.deleteLater()


def test_camera_chips_stay_exclusive_after_noop_or_refusal(map_window, monkeypatch):
    camera = map_window.controllers.camera
    chips = CameraChips(map_window.controllers)
    chips.buttons[camera.get("mode")].click()
    assert sum(button.isChecked() for button in chips.buttons.values()) == 1
    chips.buttons["Overhead"].click()
    assert camera.get("mode") == "Overhead" and chips.buttons["Overhead"].isChecked()
    monkeypatch.setattr(camera, "set", lambda *_: False)
    chips.buttons["Perspective"].click()
    assert chips.buttons["Overhead"].isChecked()
    assert sum(button.isChecked() for button in chips.buttons.values()) == 1
    chips.deleteLater()
