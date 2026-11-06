"""The shared keyboard/pointer inventory and its exclusive UI owners."""
from dataclasses import replace
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QLineEdit, QPlainTextEdit, QTextEdit
from tededit.controllers.schema import SchemaError
from tededit.ui.classic.pane import ToolPane
from editing_helpers import app, fake_3d, make_window, flat_map, hub, legacy_window, settings_map, land_map  # noqa: F401


@pytest.fixture
def registry(hub):
    from tededit.templates import TemplateChoice
    hub.objects.set("placement_type",TemplateChoice("TYPE","index"))
    return hub.registry


def test_section_3_1_bindings_and_no_conflicts(registry):
    b = registry.bindings()
    assert ("camera.overhead", "global") in b["Ctrl+D"] and ("objects.duplicate", "global") in b["Ctrl+J"]
    assert ("view.toggle_passability", "global") in b["Ctrl+P"]
    assert not any(cid == "file.new_space" for pairs in b.values() for cid, _ in pairs)
    assert ("rail.1", "viewport") in b["1"] and registry.conflicts() == []
    for key, cid in (("[", "brush.smaller"), ("]", "brush.larger"), ("Home", "camera.home")):
        assert (cid, "viewport") in b[key]
    # D2, D3, D5, D6 and C4-C6: the editor's View shortcuts, the clipboard aliases and the moved extras.
    for key, cid in (("Ctrl+W", "view.toggle_wireframe"), ("Ctrl+H", "view.toggle_objects"),
                     ("Ctrl+I", "view.toggle_water"), ("Ctrl+F", "view.toggle_fog"),
                     ("Shift+Del", "objects.cut"), ("Ctrl+Ins", "objects.copy"), ("Shift+Ins", "objects.paste")):
        assert (cid, "global") in b[key], key
    for key, cid in (("Q", "objects.rotate_left"), ("E", "objects.rotate_right")):
        assert (cid, "viewport") in b[key], key


def test_tool_hotkeys_ctrl_f1_to_f4(registry):
    """A13: the editor's Texture / Height / Scene / Object hotkeys, as global commands."""
    b = registry.bindings()
    for key, cid in (("Ctrl+F1", "tool.texture"), ("Ctrl+F2", "tool.height"),
                     ("Ctrl+F3", "tool.environment"), ("Ctrl+F4", "tool.objects")):
        assert (cid, "global") in b[key], key
    assert registry.conflicts() == []


def test_palette_search_reaches_file_clipboard_and_about_commands(registry):
    """A10: the standard toolbar's commands are one palette search away."""
    for text, cid in (("Open", "file.open"), ("Save", "file.save"), ("New Land", "file.new_land"),
                      ("Cut", "objects.cut"), ("Copy", "objects.copy"), ("Paste", "objects.paste"),
                      ("About", "help.about")):
        found = [entry.id for entry in registry.search(text) if entry.kind == "command"]
        assert cid in found, (text, found)


def lookup(registry, tool, buttons=(), mods=(), trigger="pointer", key=None, scope="viewport"):
    return registry.lookup_gesture(tool=tool, trigger=trigger, buttons=frozenset(buttons), key=key,
                                   modifiers=frozenset(mods), scope=scope, mode="Place" if tool == "Place" else "Select")


@pytest.mark.parametrize("mods", [(), ("Ctrl",), ("Ctrl", "Shift", "Alt")])
def test_gesture_lookup_and_precedence(registry, mods):
    for tool, expected in (("Raise", "height.smooth"), ("Paint passability", "passability.paint_middle"),
                           ("Select", "camera.orbit_middle")):
        assert lookup(registry, tool, ("MMB",), mods).id == expected
    assert lookup(registry, "Place", mods=("Shift",), trigger="wheel").id == "objects.cycle_placement"
    assert lookup(registry, "Raise", mods=("Shift",), trigger="wheel").id == "camera.zoom"
    assert lookup(registry, "Select", ("RMB",)).id == "camera.pan"
    assert lookup(registry, "Select", ("RMB",), ("Ctrl",)).id == "camera.orbit_right"
    assert lookup(registry, "Select", ("RMB",)).id == "camera.pan"
    assert lookup(registry, "Raise", ("LMB",), scope="global") is None
    assert lookup(registry, "Raise", ("LMB",), scope="text") is None


@pytest.mark.parametrize("tool", ["Raise", "Lower", "Smooth", "Flatten", "Set height", "Noise"])
def test_disjoint_height_binding_identity_and_shared_operation(registry, tool):
    plain = lookup(registry, tool, ("LMB",))
    ctrl = lookup(registry, tool, ("LMB",), ("Ctrl",))
    assert plain.operation_id == "height.primary"
    if tool in ("Raise", "Lower"):
        assert plain.id == "height.primary_raise_lower" and (ctrl.id, ctrl.operation_id) == ("height.invert", "height.invert")
    else:
        assert (ctrl.id, ctrl.operation_id) == ("height.primary_other", "height.primary")
    assert lookup(registry, "Paint texture", ("LMB",), ("Ctrl",)).id == "terrain.primary"


def test_gesture_conflict_diagnostics_and_schema_errors(registry):
    row = lookup(registry, "Raise", ("LMB",))
    with pytest.raises(SchemaError): registry.add_gesture(row)
    with pytest.raises(SchemaError): registry.add_gesture(replace(row, id="bad", command_id="missing"))
    registry.add_gesture(replace(row, id="overlap"))
    assert any(row.id in s and "overlap" in s for s in registry.gesture_conflicts())
    with pytest.raises(SchemaError): lookup(registry, "Raise", ("LMB",))


def test_explicit_priority_override_is_unambiguous(registry):
    row = lookup(registry, "Raise", ("LMB",))
    registry.add_gesture(replace(row, id="override", priority=21))
    assert lookup(registry, "Raise", ("LMB",)).id == "override" and registry.conflicts() == []


def test_camera_and_palette_commands_are_live(hub, reports=None):
    for cid in ("camera.overhead", "camera.home", "camera.perspective", "camera.game"):
        assert hub.registry.state(cid).enabled
    for cid in ("palette.open",):
        state = hub.registry.state(cid)
        assert state.enabled
        assert not hub.registry.run(cid)


def test_legacy_text_entry_keeps_viewport_keys(legacy_window, app):
    w = legacy_window; calls = []; original = w.controllers.registry.run
    def run(cid, **kw):
        calls.append(cid); return original(cid, **kw)
    w.controllers.registry.run = run
    field = w.tools_dock.radius.lineEdit(); tool = w.controllers.tool()
    field.setFocus(); field.selectAll(); QTest.keyClicks(field, "12[]")
    QTest.keyClick(field, Qt.Key_Home)
    assert w.controllers.tool() == tool and field.cursorPosition() == 0
    assert not any(cid.startswith(("rail.", "brush.", "camera.")) for cid in calls)


@pytest.mark.parametrize("tool,family", [("Raise", "height"), ("Paint texture", "texture"),
                                        ("Paint passability", "passability"), ("Select", "height")])
def test_legacy_map_brackets_resize_active_family(legacy_window, app, tool, family):
    w, h = legacy_window, legacy_window.controllers
    h.session_controller.set("tool", tool)
    before = {name: h.by_id(name).get("radius") for name in ("height", "texture", "passability")}
    calls = []
    original = h.registry.run
    def run(cid, **kw):
        calls.append(cid)
        return original(cid, **kw)
    h.registry.run = run
    w.view.setFocus(); app.processEvents()
    assert w.view.hasFocus() and not w.view_host.three_d_active()
    assert not w.command_actions["brush.larger"].isEnabled()
    QTest.keyClick(w.view, Qt.Key_BracketRight)
    assert calls == ["brush.larger"]
    for name, value in before.items():
        assert h.by_id(name).get("radius") == (value * 1.25 if name == family else value)
    QTest.keyClick(w.view, Qt.Key_BracketLeft)
    assert calls == ["brush.larger", "brush.smaller"]
    assert all(h.by_id(name).get("radius") == value for name, value in before.items())


@pytest.mark.parametrize("kind", ["brush", "material", "line", "plain", "rich", "combo"])
def test_brackets_in_text_fields_never_resize(legacy_window, app, kind):
    w, h = legacy_window, legacy_window.controllers
    h.session_controller.set("tool", "Paint texture")
    if kind == "brush":
        field = w.tools_dock.radius.lineEdit()
    elif kind == "material":
        field = w.settings_dock.editors["terrain.layer_color"].line
    elif kind == "combo":
        from PySide6.QtWidgets import QComboBox
        combo = QComboBox(w)
        combo.setEditable(True); combo.show()
        field = combo.lineEdit()
    else:
        field = {"line": QLineEdit, "plain": QPlainTextEdit, "rich": QTextEdit}[kind](w)
        field.show()
    before = tuple(h.by_id(name).get("radius") for name in ("height", "texture", "passability"))
    calls = []
    original = h.registry.run
    def run(cid, **kw):
        calls.append(cid)
        return original(cid, **kw)
    h.registry.run = run
    field.setFocus(); app.processEvents()
    QTest.keyClicks(field, "[]")
    assert not any(cid.startswith("brush.") for cid in calls)
    assert tuple(h.by_id(name).get("radius") for name in ("height", "texture", "passability")) == before


def test_viewport_owner_contains_only_renderer_and_survives_replacement(legacy_window, app):
    w = legacy_window; owner = w.view_host.shortcut_owner(); parent = owner.parentWidget()
    for chrome in (w.view, w.tabs.tabBar(), w.tools_dock, *w.view_host.frame.regions.values()):
        assert chrome is not owner and not owner.isAncestorOf(chrome)
    child = QLabel("replacement"); previous = w.view_host.set_3d_widget(child)
    assert owner is w.view_host.shortcut_owner() and owner.parentWidget() is parent
    assert owner.isAncestorOf(child) and w.view_host.widget_3d() is child
    for cid in ("rail.1", "brush.larger", "camera.home"):
        action = w.command_actions[cid]
        assert action in owner.actions() and action not in w.actions()
        assert action.shortcutContext() == Qt.WidgetWithChildrenShortcut
    w.view_host.set_3d_widget(previous)


def test_height_alias_restores_legacy_operation_and_toggle_commands(legacy_window):
    h = legacy_window.controllers
    h.session_controller.set("tool", "Smooth"); h.registry.run("tool.texture"); h.registry.run("tool.height")
    assert h.tool() == "Smooth"
    old = h.view.get("passability_visible"); h.registry.run("view.toggle_passability")
    assert h.view.get("passability_visible") is not old


@pytest.mark.parametrize("tool", ["Water", "Environment", "Cinematics"])
def test_session_tools_without_legacy_buttons(legacy_window, land_map, app, tool):
    from test_ui_interface_switch import switch
    w = legacy_window; keys = set(w.tools_dock.buttons); h = w.controllers
    for _ in range(2):
        assert h.session_controller.set("tool", tool)
        assert h.tool() == tool and h.for_tool(tool) is not None
        assert not any(b.isChecked() for b in w.tools_dock.buttons.values())
        assert switch(w, app, "modern")[0] and switch(w, app, "legacy")[0]
        assert h.tool() == tool and set(w.tools_dock.buttons) == keys
        assert not any(b.isChecked() for b in w.tools_dock.buttons.values())
        pane: ToolPane = w.shell.tool_pane
        expected_page: str = {"Water": "water", "Environment": "environment", "Cinematics": "cinematics"}[tool]
        assert pane.current_page_id == expected_page and pane.isVisibleTo(w)
        assert pane.stack.currentWidget() is pane.pages[expected_page]
        assert w.cinematics_dock.isHidden() and w.settings_dock.isHidden()


def test_placement_choices_filter_disabled_wrap_and_do_not_edit(hub, flat_map):
    from types import SimpleNamespace
    from tededit.templates import TemplateChoice
    values = tuple(TemplateChoice(name, "in-map", i) for i, name in enumerate(("A", "B", "C", "D")))
    class Provider:
        def choices(self): return values
        def enabled(self, value): return value.name != "B"
    hub.host = SimpleNamespace(template_provider=Provider())
    hub.objects.can_place = lambda: True
    hub.session_controller.set("tool", "Place")
    h = hub.objects; h.set("placement_type", values[0])
    before = flat_map.preview_bytes, flat_map.history.labels, flat_map.dirty
    for direction, expected in ((1, values[2]), (1, values[3]), (1, values[0]), (-1, values[3])):
        assert h.cycle_placement(direction) and h.get("placement_type") == expected
    assert not h.cycle_placement(0)
    h.set("type_search", " C "); assert [c.value for c in h.placement_choices()] == [values[2]]
    assert h.cycle_placement(1) and not h.cycle_placement(1)
    h.set("type_search", "B"); assert not h.placement_choices()[0].enabled and h.placement_choices()[0].reason
    assert not h.cycle_placement(1)
    h.set("type_search", "missing"); assert not h.cycle_placement(-1)
    assert (flat_map.preview_bytes, flat_map.history.labels, flat_map.dirty) == before


def test_mode_aware_gesture_schema(hub):
    row = lookup(hub.registry,"Raise",("LMB",))
    hub.registry.add_gesture(replace(row,id="mode-specific",modes=frozenset({"Ruler"}),priority=100))
    for mode, expected in (("Ruler","mode-specific"),("Place",row.id)):
        assert hub.registry.lookup_gesture(tool="Raise",trigger="pointer",buttons=frozenset({"LMB"}),key=None,
            modifiers=frozenset(),scope="viewport",mode=mode).id == expected


@pytest.mark.parametrize("has_type",[False,True])
def test_object_gesture_rows_never_overlap(hub,has_type):
    from tededit.templates import TemplateChoice
    if has_type: hub.objects.set("placement_type",TemplateChoice("TYPE","index"))
    from itertools import product
    rows = [r for r in hub.registry.gestures() if r.id.startswith("objects.") and (r.command_id is None or r.operation_id in ("objects.rotate_left", "objects.rotate_right"))]
    assert {"objects.pick","objects.drag","objects.marquee","objects.select_type","objects.place",
            "objects.place_line","objects.eyedropper","objects.scatter","objects.ruler",
            "objects.cycle_placement"} <= {r.operation_id for r in rows}
    assert all(r.modes is not None for r in rows)
    for tool,mode,trigger,buttons,mods in product(("Select","Place"), ("Select","Place","Eyedropper","Scatter","Ruler"),
            {r.trigger for r in rows}, {r.buttons for r in rows},
            [frozenset(m for m,on in zip(("Ctrl","Shift","Alt"),bits) if on) for bits in product((False,True),repeat=3)]):
        hub.registry.lookup_gesture(tool=tool,mode=mode,trigger=trigger,buttons=buttons,key=None,modifiers=mods,scope="viewport")
    assert not hub.registry.gesture_conflicts()


def test_rotation_and_add_list_registry_conflict(hub):
    from tededit.templates import TemplateChoice
    hub.objects.set("placement_type",TemplateChoice("TYPE","index"))
    for key,cid in (("Q","objects.rotate_left"),("E","objects.rotate_right")):
        assert (cid,"viewport") in hub.registry.bindings()[key]
    for tool,mode in (("Place","Place"),("Select","Select")):
        row = hub.registry.lookup_gesture(tool=tool,mode=mode,trigger="wheel",buttons=frozenset(),key=None,
             modifiers=frozenset({"Shift"}),scope="viewport")
        assert row.operation_id == "objects.cycle_placement"
    assert not hub.registry.gesture_conflicts()


def test_object_keys_preserve_text_editing(legacy_window,app):
    from editing_helpers import object_map
    w=legacy_window;doc=object_map();w.show_document(doc);w.controllers.objects.select([11])
    field=w.placement_dock.search;field.setText("word");field.setFocus();field.selectAll();app.processEvents()
    raw=doc.preview_bytes
    QTest.keyClick(field,Qt.Key_Delete,Qt.ShiftModifier)
    assert field.text() == "" and doc.preview_bytes == raw and not doc.history.labels
    QTest.keyClicks(field,"qe")
    assert field.text() == "qe" and doc.preview_bytes == raw and not doc.history.labels


def test_cycle_gesture_needs_placement_type(hub):
    for tool, mode in (("Select","Select"),("Place","Place")):
        entry=hub.registry.lookup_gesture(tool=tool,mode=mode,trigger="wheel",buttons=frozenset(),
            key=None,modifiers=frozenset({"Shift"}),scope="viewport")
        assert entry.operation_id == "camera.zoom"
