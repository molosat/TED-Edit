"""Named brush presets in both shells (Phase 8 X8, M8 Decisions 1-2): saved
from Tools > Brush presets, applied from a lazy Presets group, the library
read at idle, a read-only file never rewritten."""

import hashlib
import json
import os
from collections.abc import Callable

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QGroupBox

from tededit import brush_presets
from tededit.document import MapDocument
from tededit.ui.main_window import MainWindow
from tededit.controllers.base import Prompts
from tededit.ui import main_window
from tededit.ui.shells import right_panel
from editing_helpers import app, fake_3d, make_window, flat_map  # noqa: F401
from test_ui_interface_switch import switch

FAMILY_KEYS = ("height.preset", "texture.preset", "passability.preset")


@pytest.fixture(params=["legacy", "modern"])
def shell(request):
    return request.param


@pytest.fixture
def window(
    make_window: Callable[[], MainWindow], app: QApplication, shell: str, flat_map: MapDocument,
) -> MainWindow:
    window = make_window()
    window.show_document(flat_map)
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    window.controllers.prompts = Prompts()
    assert window.controllers.session_controller.set("tool", "Raise")
    if shell == "legacy":
        window.tools_dock.show()
    app.processEvents()
    return window


def statuses(window):
    found = []
    for controller in window.controllers.all():
        controller.status.connect(lambda level, text: found.append((level, text)))
    return found


def document_state(doc):
    return hashlib.sha256(doc.preview_bytes).hexdigest(), doc.history.entries(), doc.dirty


def on_disk():
    path = brush_presets.path_of()
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def preset_combo(window, family):
    key = f"{family}.preset"
    if window.shell.name == "modern":
        panel = window.shell.right_panel
        panel.show_controller(family, force=True)
        control = panel.pages[family][1].get(key)
        return getattr(control, "combo", control)        # Modern's searchable choice wraps its combo
    group = window.tools_dock.findChild(QGroupBox, f"presetsGroup_{family}")
    return None if group is None else group.findChild(QComboBox, key)


def save_preset(window, name):
    window.controllers.prompts.answers.append(name)
    window.command_actions["presets.save"].trigger()


def test_save_and_apply_through_the_ui(window, app):
    hub, doc = window.controllers, window.document
    height = hub.height
    assert height.set("radius", 37.0) and height.set("strength", 2.5) and height.set("mask_slope_max", 30.0)
    before = document_state(doc)
    save_preset(window, "Steep")
    stored = on_disk()
    assert [p["name"] for p in stored["presets"]] == ["Steep"]
    assert stored["presets"][0]["values"]["radius"] == 37.0
    assert hub.presets.names("height") == ("Steep",)
    height.set("radius", 5.0); height.set("strength", 0.5); height.set("mask_slope_max", 90.0)
    app.processEvents()
    combo = preset_combo(window, "height")
    assert combo is not None
    target = combo.lineEdit() if combo.isEditable() else combo
    target.setFocus()
    QTest.keyClicks(target, "Steep")
    QTest.keyClick(target, Qt.Key_Return)
    app.processEvents()
    assert height.get("preset") == "Steep"
    assert (height.get("radius"), height.get("strength"), height.get("mask_slope_max")) == (37.0, 2.5, 30.0)
    assert document_state(doc) == before


def test_presets_group_is_lazy(window, app):
    hub = window.controllers
    reachable = window.shell.reachable()
    assert set(FAMILY_KEYS) <= reachable
    assert {"presets.save", "presets.delete"} <= set(window.command_actions)
    if window.shell.name == "modern":
        assert right_panel.lazy_pending(hub.height, hub.height.setting("preset"))
    assert preset_combo(window, "height") is None
    save_preset(window, "Steep")
    app.processEvents()
    assert not right_panel.lazy_pending(hub.height, hub.height.setting("preset"))
    combo = preset_combo(window, "height")
    assert combo is not None and combo.findText("Steep") >= 0
    if window.shell.name == "legacy":
        assert window.tools_dock.findChild(QGroupBox, "presetsGroup_height").isVisibleTo(window.tools_dock)
    assert set(FAMILY_KEYS) <= window.shell.reachable()


def test_preset_with_unknown_code_refuses_whole(window, app):
    hub = window.controllers
    assert 0x7F not in hub.passability.codes
    preset = brush_presets.Preset("Odd", "passability", (
        ("shape", json.dumps("square")), ("radius", json.dumps(55.0)), ("mask_codes", json.dumps([0x7F])),
        ("mask_slope_max", json.dumps(20.0))))
    brush_presets.save(brush_presets.Presets((preset,)))
    hub.presets.load_library()
    found = statuses(window)
    before = hub.passability.values()
    assert not hub.passability.set("preset", "Odd")
    assert hub.passability.values() == before
    assert any("0x7F" in text for _, text in found), found


def test_passability_preset_has_no_strength(window):
    hub = window.controllers
    assert hub.session_controller.set("tool", "Paint passability")
    save_preset(window, "Walls")
    values = on_disk()["presets"][0]["values"]
    assert on_disk()["presets"][0]["family"] == "passability"
    assert "strength" not in values and "falloff" not in values and "radius" in values


def test_read_only_library_disables_save(window, app):
    path = brush_presets.path_of()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'{"format": 2, "presets": []}')
    window.controllers.presets.load_library()
    window.flush_chrome()
    app.processEvents()
    action = window.command_actions["presets.save"]
    assert not action.isEnabled() and "newer TED-Edit" in action.toolTip()
    window.controllers.prompts.answers.append("X")
    window.controllers.presets.save()
    assert path.read_bytes() == b'{"format": 2, "presets": []}'


def test_save_outside_a_family_is_unavailable(window, app):
    hub = window.controllers
    hub.session_controller.set("tool", "Select")
    window.flush_chrome()
    app.processEvents()
    assert not window.command_actions["presets.save"].isEnabled()
    assert not hub.presets.save() and on_disk() is None


def test_replace_asks_and_delete_picks_a_name(window, app):
    hub = window.controllers
    save_preset(window, "Steep")
    hub.height.set("radius", 80.0)
    hub.prompts.answers.extend(["steep", "Cancel"])
    hub.presets.save()
    assert on_disk()["presets"][0]["values"]["radius"] != 80.0
    hub.prompts.answers.extend(["STEEP", "Replace"])
    hub.presets.save()
    assert [(p["name"], p["values"]["radius"]) for p in on_disk()["presets"]] == [("STEEP", 80.0)]
    hub.prompts.answers.extend(["STEEP", "Delete"])
    assert hub.presets.delete()
    assert on_disk()["presets"] == [] and hub.presets.names("height") == ()


def test_replace_keeps_a_newer_editors_fields(window, app):
    """replacing a preset under its name merges the known
    fields into the stored record; unknown values and item keys survive."""
    hub = window.controllers
    save_preset(window, "Steep")
    data = on_disk()
    data["presets"][0]["values"]["mask_future"] = [1, 2]
    data["presets"][0]["author"] = "newer build"
    brush_presets.path_of().write_text(json.dumps(data), encoding="utf-8")
    hub.presets.load_library()
    hub.height.set("radius", 80.0)
    hub.prompts.answers.extend(["Steep", "Replace"])
    assert hub.presets.save()
    item, = on_disk()["presets"]
    assert item["values"]["radius"] == 80.0
    assert item["values"]["mask_future"] == [1, 2] and item["author"] == "newer build"


def test_library_read_at_idle_not_at_build(make_window, app, monkeypatch):
    calls = []
    original = brush_presets.load
    monkeypatch.setattr(brush_presets, "load", lambda path=None: calls.append(path) or original(path))
    built = []
    init = main_window.MainWindow.__init__

    def counted(self, *args, **kwargs):
        init(self, *args, **kwargs)
        built.append(len(calls))
    monkeypatch.setattr(main_window.MainWindow, "__init__", counted)
    make_window()
    app.processEvents()
    assert built == [0] and len(calls) == 1


@pytest.mark.parametrize("answer", ["Replace", "Cancel"])
def test_qt_prompts_answer_named_buttons(app, monkeypatch, answer):
    """Replace and Delete are not standard buttons: the window's prompts
    show them by name (profiles and prefabs ask with Replace too)."""
    from PySide6.QtWidgets import QInputDialog, QMessageBox
    from tededit.ui.prompts import QtPrompts

    def run(box):
        next(button for button in box.buttons() if button.text() == answer).click()
        return 0
    monkeypatch.setattr(QMessageBox, "exec", run)
    prompts = QtPrompts(None)
    assert prompts.ask("Save brush preset", "Replace preset A?", buttons=("Replace", "Cancel"),
                       default="Cancel") == answer
    monkeypatch.setattr(QInputDialog, "getItem", lambda *args: (args[3][args[4]], True))
    assert prompts.choose("Delete brush preset", "Preset", ("A", "B"), "B") == "B"
