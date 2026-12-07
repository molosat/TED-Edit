"""Prefabs in both shells (X5, G35): the cursor ghost in every view, a click
places, R and Shift+R turn the ghost with the pointer still, the ghost
repaints only its box, arming warms the ghost path, and the panels."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest
from PySide6.QtCore import QByteArray, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtTest import QTest

from tededit import kernel, prefabs
from tededit.prefabs import Library, Prefab, PrefabObject
from editing_helpers import app, fake_3d, make_window, object_map, seated_map  # noqa: F401
from test_prefab_controller import provider_with
from test_ui_shaping import shape_window, shell, pixel as pixel_3d  # noqa: F401
import test_ui_objects_2d as two_d
from test_ui_objects_2d import rig  # noqa: F401
from test_viewport_input import mouse_move

crc = kernel.import_kernel_module("crc").eaw_crc32
TRIO = Prefab("Trio", "land", tuple(PrefabObject("PROP_A", x, 0.0, 0.0, (0.0, 0.0, 30.0))
                                    for x in (-20.0, 0.0, 20.0)))


def library(*items):
    prefabs.save(Library(items or (TRIO,)))


def armed(window, name="Trio", *types):
    hub = window.controllers
    window.template_provider = provider_with(window.document, "PROP_A", *types)
    hub.prefabs.reload()
    hub.prefabs.set("prefab", name)
    assert hub.registry.run("prefabs.place") and hub.prefabs.armed()
    return hub


def hover_3d(window, x, y):
    point = pixel_3d(window, x, y)
    window.terrain_view.input.move(mouse_move(point.x(), point.y(), Qt.NoButton))


def move_2d(rig, x, y):
    two_d.event(rig, QMouseEvent.Type.MouseMove, x, y)


def headings(overlays):
    return [h for _c, _p, h in overlays.prefab_ghosts]


def test_prefab_ghosts_in_2d(rig):
    window, doc, hub, view = rig
    library()
    armed(window)
    move_2d(rig, 300, 300)
    ghosts = view._object_overlays.prefab_ghosts
    assert len(ghosts) == 3 and {g[0] for g in ghosts} == {crc("PROP_A")}
    assert view._object_overlays.ghost is None and view._object_overlays.mirror_ghosts == ()
    view.viewport().repaint()      # drawForeground draws them


def test_prefab_ghosts_in_3d(shape_window, seated_map, monkeypatch):
    from tededit.d3d import objects_scene
    from tededit.d3d.overlays import ghost_list, object_overlay_lines
    window = shape_window
    library()
    armed(window)
    view = window.terrain_view
    hover_3d(window, 320, 320)
    state = view._object_overlays
    assert len(state.prefab_ghosts) == 3
    assert set(state.prefab_ghosts) <= set(ghost_list(state))
    object_overlay_lines(state, ghost_marker=True)          # the GL view's overlay path
    placed = []

    class Scene:
        def __init__(self, renderer, effects): pass
        def set_opacity(self, opacity): pass
        def set_assets(self, assets): pass
        def set_lighting(self, lighting): pass
        def set_ghosts(self, ghosts): placed.append(tuple(ghosts))
        def sync(self, camera, width, height): pass
        def sync_preview(self, width, height): pass
        def clear(self): pass

    monkeypatch.setattr(objects_scene, "GhostScene", Scene)
    view._ghost_scene = None
    view._sync_ghost(view.camera, 640, 480)
    assert placed and set(state.prefab_ghosts) <= set(placed[-1])


def test_click_places_and_esc_disarms(rig):
    window, doc, hub, view = rig
    library()
    armed(window)
    move_2d(rig, 300, 300)
    two_d.click(rig, 300, 300)
    assert doc.history.labels == ("Place prefab",) and len(doc.objects) == 9
    assert hub.prefabs.armed()
    two_d.key(rig, Qt.Key_Escape)
    assert not hub.prefabs.armed()
    assert view._object_overlays.prefab_ghosts == ()


def test_r_with_the_pointer_still_turns_the_ghost(rig):
    window, doc, hub, view = rig
    library()
    armed(window)
    move_2d(rig, 300, 300)
    before = headings(view._object_overlays)
    assert hub.registry.run("objects.rotate")        # R (a window shortcut)
    assert headings(view._object_overlays) == pytest.approx([(h + 15) % 360 for h in before])
    from PySide6.QtWidgets import QApplication
    for _ in range(3):
        QApplication.processEvents()                 # the actions follow availability at idle
    action = window.command_actions["prefabs.rotate_quarter"]
    assert action.shortcut().toString() == "Shift+R" and action.isEnabled()
    action.trigger()                                  # Shift+R
    assert headings(view._object_overlays) == pytest.approx([(h + 105) % 360 for h in before])
    assert doc.history.labels == ()


def test_ghost_repaints_only_its_box(rig, monkeypatch):
    window, doc, hub, view = rig
    library()
    armed(window)
    move_2d(rig, 300, 300)
    viewport = view.viewport()
    calls = []
    real = viewport.update
    monkeypatch.setattr(viewport, "update", lambda *args: calls.append(args) or real(*args))
    move_2d(rig, 320, 300)
    assert calls and all(args for args in calls), calls


def test_first_move_after_arming_is_warm(shape_window, seated_map, monkeypatch, app):
    window = shape_window
    view = window.terrain_view
    warmed = []
    monkeypatch.setattr(type(view), "warm_ghost_types", lambda self, crcs: warmed.append(tuple(crcs)))
    library()
    hub = armed(window)
    for _ in range(5):
        app.processEvents()
    assert warmed == [(crc("PROP_A"),)]
    resolved = []
    provider = window.template_provider
    resolve = provider.resolve
    monkeypatch.setattr(provider, "resolve", lambda choice: resolved.append(choice) or resolve(choice))
    hover_3d(window, 300, 320)
    assert len(view._object_overlays.prefab_ghosts) == 3 and resolved == []
    assert hub.prefabs.armed()


def test_thumbnail_and_icons(rig):
    from tededit.ui.prefab_panel import prefab_icon
    window, doc, hub, view = rig
    data = window.prefab_thumbnail((11, 12, 13))
    assert data.startswith(b"\x89PNG")
    image = QImage.fromData(data, "PNG")
    assert (image.width(), image.height()) == (prefabs.THUMBNAIL, prefabs.THUMBNAIL)
    assert not prefab_icon(prefabs.STARTERS[0]).isNull()
    assert not prefab_icon(Prefab("Bad", "land", TRIO.objects, thumbnail=b"junk")).isNull()


def test_save_from_the_window_keeps_a_thumbnail(rig):
    window, doc, hub, view = rig
    hub.objects.select((11, 12, 13))
    assert hub.prefabs.save_selection("Trio")
    (saved,) = prefabs.load()[0].prefabs
    assert saved.thumbnail is not None and saved.thumbnail.startswith(b"\x89PNG")


def test_panels_reachable_in_both_shells(make_window, app, shell):
    from test_ui_interface_switch import switch
    from tededit.ui.object_menu import object_context_menu
    from tededit.ui.prefab_panel import PrefabPanel
    window = make_window(); doc = object_map(); window.show_document(doc); app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    hub = window.controllers
    keys = {key for key, _ in hub.registry.commands() if key.startswith("prefabs.")} | {"prefabs.prefab"}
    assert keys <= window.shell.reachable(), keys - window.shell.reachable()
    assert hub.registry.command("prefabs.rotate_quarter")[1].shortcut == ("Shift+R",)
    assert hub.registry.conflicts() == []
    edit = next(a.menu() for a in window.menuBar().actions() if a.text() == "&Edit")
    if window.shell.name == "legacy":
        edit = window.shell.classic_menus.ted_edit_menus["edit"]
    texts = [a.text() for a in edit.actions()]
    assert texts.index("Ungroup") < texts.index("Save selection as prefab...") < texts.index("Layers")
    menu = object_context_menu(window, window)
    assert "Save selection as prefab..." in [a.text() for a in menu.actions()]
    menu.deleteLater()
    if shell == "modern":
        browser = window.shell.browser
        assert "Prefabs" in browser.chips
        browser.set_chip("Prefabs")
        assert browser.stack.currentWidget() is browser.prefab_panel
        assert isinstance(browser.prefab_panel, PrefabPanel)
        browser.set_chip("Uncategorised")
        assert browser.stack.currentWidget() is browser.view
    else:
        dock = window.findChild(type(window.shell.docks["prefabs"]), "prefabsDock")
        assert dock is window.shell.docks["prefabs"] and dock.isHidden()     # the View menu shows it
        dock.show(); app.processEvents()
        assert window.shell.docks["placement"] in window.tabifiedDockWidgets(dock)


def test_starters_listed_first(make_window, app):
    from tededit.ui.prefab_panel import PrefabPanel
    library()
    window = make_window(); doc = object_map(); window.show_document(doc)
    for _ in range(3):
        app.processEvents()
    panel = window.shell.docks["prefabs"].panel
    assert isinstance(panel, PrefabPanel)
    assert panel.names() == [*(p.name for p in prefabs.STARTERS), "Trio"]


def test_placing_a_new_type_keeps_the_prefab_armed(rig):
    # The first placement of a type the map lacked refreshes the window's
    # catalogue (the same game data): the prefab stays armed, and the next
    # click places the prefab again, never a single object.
    window, doc, hub, view = rig
    new = Prefab("New", "land", tuple(PrefabObject("PROP_NEW", x, 0.0, 0.0, (0.0, 0.0, 30.0))
                                      for x in (-20.0, 20.0)))
    library(new)
    armed(window, "New", "PROP_NEW")
    move_2d(rig, 300, 300)
    two_d.click(rig, 300, 300)
    assert doc.history.labels == ("Place prefab",) and hub.prefabs.armed()
    count = len(doc.objects)
    move_2d(rig, 500, 500)
    two_d.click(rig, 500, 500)
    assert doc.history.labels == ("Place prefab", "Place prefab") and len(doc.objects) == count + 2
    assert hub.prefabs.armed()
    doc.undo()
    doc.undo()                       # the type leaves the map again
    assert len(doc.objects) == count - 2 and hub.prefabs.armed()


def test_hidden_m5_widgets_are_built_at_first_show_not_walked_by_theme_switches(make_window, app):
    """D10's theme switch walks and re-polishes hidden widgets too: the
    Prefabs chip's panel and the outliner's layer filter (a combo and its
    popup) are built when first shown, then bound and themed, never earlier."""
    from test_ui_interface_switch import switch
    from tededit.ui.prefab_panel import PrefabPanel
    library()
    window = make_window(); doc = object_map(); window.show_document(doc); app.processEvents()
    assert switch(window, app, "modern") == (True, "")
    shell, session = window.shell, window.controllers.session_controller
    browser, panel = shell.browser, shell.right_panel
    outliner = panel.outliner
    assert not outliner.isVisible()
    assert browser.prefab_panel is None and outliner.layer_filter is None
    assert session.set("theme", "light"); app.processEvents()
    assert browser.prefab_panel is None and outliner.layer_filter is None
    assert {"prefabs.prefab", "prefabs.place"} <= shell.reachable()
    browser.set_chip("Prefabs"); app.processEvents()
    built = browser.prefab_panel
    assert isinstance(built, PrefabPanel) and browser.stack.currentWidget() is built
    assert built.property("tedThemeVariant") == "light"
    assert "prefabs.prefab" in shell.binder.widgets and "prefabs.place" in shell.binder.triggers
    assert built.names()[-1] == "Trio"
    window.controllers.prefabs.set("prefab", "Trio"); app.processEvents()
    assert built.binding_value() == "Trio"                     # the binder drives the late panel
    browser.set_chip("Uncategorised"); browser.set_chip("Prefabs")
    assert browser.prefab_panel is built                       # built once
    panel.tabs.setCurrentWidget(outliner); app.processEvents()
    combo = outliner.layer_filter
    assert combo is not None and combo.objectName() == "outlinerLayerFilter"
    assert combo.property("tedThemeVariant") == "light" and combo.itemText(0) == "All layers"
    assert outliner.layout().indexOf(combo) == 1                # between the search and the tree
    assert session.set("theme", "dark"); app.processEvents()


def test_the_prefabs_dock_joins_place_type_when_first_shown(make_window, app):
    """Native minimap gate: tabbed with Place type at install while hidden,
    the Prefabs dock added a tab group whose strip every interface switch
    showed and hid again. It joins Place type's group when first shown."""
    from PySide6.QtWidgets import QTabBar
    window = make_window(); doc = object_map(); window.show_document(doc); app.processEvents()
    dock, placement = window.shell.docks["prefabs"], window.shell.docks["placement"]

    def strips(window):
        bars = window.findChildren(QTabBar, options=Qt.FindChildOption.FindDirectChildrenOnly)
        return sorted(tuple(bar.tabText(i) for i in range(bar.count())) for bar in bars if bar.count() and bar.isVisibleTo(window))
    assert dock.isHidden() and not window.prefabs_placed
    assert strips(window) == []   # All optional Classic docks start hidden.
    dock.show(); app.processEvents()
    assert placement in window.tabifiedDockWidgets(dock)
    dock.hide(); window.removeDockWidget(dock)
    window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
    dock.show(); app.processEvents()
    assert placement not in window.tabifiedDockWidgets(dock)     # later shows leave it where it was put
    other = make_window(); other.show_document(object_map()); app.processEvents()
    other.restoreState(other.saveState()); app.processEvents()
    assert not any("Place type" in texts for texts in strips(other))   # a restore adds no strip either


def startup_with(make_window, app, arrange):
    """A window whose stored layout (QSettings windowState) comes from a
    first window arranged by ``arrange(window, docks)``; the second window
    restores it at startup (MainWindow._restore_layout)."""
    first = make_window(); first.show_document(object_map()); app.processEvents()
    arrange(first, first.shell.docks); app.processEvents()
    first._save_layout()
    window = make_window(); window.show_document(object_map()); app.processEvents()
    assert window.layout_restored[1]
    return window, window.shell.docks["prefabs"], window.shell.docks["placement"]


def test_a_restored_prefabs_placement_survives_first_and_later_shows(make_window, app):
    """the first show tabbed the Prefabs dock with
    Place type even when a restored layout had placed it, at startup too,
    and for a hidden split inside the left area. A layout saved with the
    dock placed carries the flag, and no show moves it."""
    left, right = Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea

    def placed(area, shown, split=False):
        def arrange(window, docks):
            dock = docks["prefabs"]
            dock.show(); app.processEvents()             # first show: grouped with Place type
            dock.hide(); window.removeDockWidget(dock)
            if split:
                window.splitDockWidget(docks["tools"], dock, Qt.Orientation.Horizontal)
            else:
                window.addDockWidget(area, dock)
            dock.setVisible(shown)
        return arrange

    for area, shown, split in ((left, True, False), (right, False, False), (left, False, True)):
        window, dock, placement = startup_with(make_window, app, placed(area, shown, split))
        assert window.prefabs_placed
        for _ in range(2):                                  # first show, then a hide and a show
            dock.hide(); app.processEvents()
            dock.show(); app.processEvents()
            assert not window.tabifiedDockWidgets(dock) and window.dockWidgetArea(dock) == area
        assert window.shell.restore_layout(window.shell.save_layout())
        dock.hide(); app.processEvents(); dock.show(); app.processEvents()
        assert not window.tabifiedDockWidgets(dock)


def test_a_layout_from_before_m5_keeps_the_default_grouping(make_window, app):
    """A stored layout saved before M5 is a raw Qt state with no Prefabs
    entry and no envelope: it restores, carries no placed flag, and the
    dock's first show joins Place type."""
    from tededit.ui.main_window import WINDOW_STATE_VERSION
    first = make_window(); first.show_document(object_map()); app.processEvents()
    first.shell.docks["prefabs"].setObjectName("notInThisBuild")   # a build without the dock
    raw = first.saveState(WINDOW_STATE_VERSION)
    assert not bytes(raw).startswith(first.LAYOUT_MAGIC)
    first.settings.setValue("windowState", raw)
    window = make_window(); window.show_document(object_map()); app.processEvents()
    assert window.layout_restored[1] is True and not window.prefabs_placed
    dock, placement = window.shell.docks["prefabs"], window.shell.docks["placement"]
    dock.show(); app.processEvents()
    assert placement in window.tabifiedDockWidgets(dock)


def test_interface_switches_before_the_first_show_keep_the_default_grouping(make_window, app):
    """Each interface switch saves the layout, and Qt saves every installed
    dock, shown or not. Placed is a flag carried in the layout, set at the
    first show: switches (and a restart) before it leave the default."""
    from test_ui_interface_switch import switch
    window = make_window(); window.show_document(object_map()); app.processEvents()
    for shell in ("modern", "legacy", "modern", "legacy"):
        assert switch(window, app, shell) == (True, "")
    assert not window.prefabs_placed
    assert window.split_layout(window.settings.value("windowState"))[0] is False
    window._save_layout()
    restarted = make_window(); restarted.show_document(object_map()); app.processEvents()
    assert restarted.layout_restored[1] and not restarted.prefabs_placed
    for each in (window, restarted):
        dock, placement = each.shell.docks["prefabs"], each.shell.docks["placement"]
        dock.show(); app.processEvents()
        assert placement in each.tabifiedDockWidgets(dock) and each.prefabs_placed
    assert switch(window, app, "modern") == (True, "")
    assert window.split_layout(window.settings.value("windowState"))[0] is True   # the switch saved it


def test_a_failed_restore_clears_a_stale_placed_flag_through_a_switch(make_window, app):
    """after a startup restore failed, a switch saved the
    default layout and left a stale placed flag in the store, so the next
    start skipped the default grouping. The flag travels in the layout."""
    from tededit.ui import main_window
    from test_ui_interface_switch import switch
    store = main_window.QSettings("tededit", "tededit")         # the test's temporary store (conftest)
    store.setValue("windowState", layout_envelope(1, b"not a Qt state"))   # valid envelope, unreadable state
    store.setValue("prefabsDockPlaced", True)                  # the key an earlier build kept
    store.sync()
    window = make_window(); window.show_document(object_map()); app.processEvents()
    assert window.layout_restored[1] is False and not window.prefabs_placed
    assert switch(window, app, "modern") == (True, "")          # persists the default layout
    restarted = make_window(); restarted.show_document(object_map()); app.processEvents()
    assert restarted.layout_restored[1] and not restarted.prefabs_placed
    dock, placement = restarted.shell.docks["prefabs"], restarted.shell.docks["placement"]
    dock.show(); app.processEvents()
    assert placement in restarted.tabifiedDockWidgets(dock)


def test_a_shell_snapshot_carries_the_placement_into_an_unplaced_window(make_window, app):
    """the shell's save_layout carried only Qt state, so a
    custom layout restored into a window whose dock was never placed was
    regrouped by the next show."""
    first = make_window(); first.show_document(object_map()); app.processEvents()
    docks = first.shell.docks
    docks["prefabs"].show(); app.processEvents()
    docks["prefabs"].hide(); first.removeDockWidget(docks["prefabs"])
    first.splitDockWidget(docks["tools"], docks["prefabs"], Qt.Orientation.Horizontal)
    app.processEvents()
    snapshot = first.shell.save_layout()
    window = make_window(); window.show_document(object_map()); app.processEvents()
    assert not window.prefabs_placed
    assert window.shell.restore_layout(snapshot); app.processEvents()
    dock = window.shell.docks["prefabs"]
    for _ in range(2):
        dock.show(); app.processEvents()
        assert not window.tabifiedDockWidgets(dock) and window.prefabs_placed
        dock.hide(); app.processEvents()


def layout_envelope(flag, payload, *, version=2, length=None, crc=None):
    """A stored legacy layout built independently of MainWindow: magic,
    version, flag, payload length and CRC-32 (little-endian), payload."""
    import struct
    import zlib
    length = len(payload) if length is None else length
    crc = zlib.crc32(payload) if crc is None else crc
    return QByteArray(b"TEDEditLayout" + struct.pack("<BBII", version, flag, length, crc) + payload)


def test_the_unchanged_layout_shortcut_takes_the_snapshot_flag(make_window, app):
    """restoring the window's own Qt state takes the
    shortcut (no restoreState); it must still take the snapshot's flag."""
    from tededit.ui.main_window import WINDOW_STATE_VERSION
    window = make_window(); window.show_document(object_map()); app.processEvents()
    window.shell.docks["prefabs"].show(); app.processEvents()
    assert window.prefabs_placed
    state = bytes(window.saveState(WINDOW_STATE_VERSION))
    calls = []
    real = type(window).restoreState
    window.restoreState = lambda *args: calls.append(args) or real(window, *args)
    assert window.shell.restore_layout(layout_envelope(0, state))
    assert not calls and window.prefabs_placed is False
    assert window.shell.restore_layout(layout_envelope(1, state))
    assert not calls and window.prefabs_placed is True


def damaged_layouts(valid):
    """Each way an envelope can fail: bad flag bytes, truncation at several
    points, a length or checksum that does not match the payload."""
    import struct
    import zlib
    magic = b"TEDEditLayout"
    head = len(magic) + struct.calcsize("<BBII")
    payload = bytes(valid)[head:]
    cases = {f"flag {flag!r}": layout_envelope(flag, payload) for flag in (2, 0x30, 0x31, 0x78, 0xFF)}
    cases.update({f"version {v}": layout_envelope(0, payload, version=v) for v in (1, 3)})
    for cut in (len(magic), len(magic) + 1, len(magic) + 2, len(magic) + 4, len(magic) + 8, head,
                head + len(payload) // 2, head + len(payload) - 1):
        cases[f"cut at {cut}"] = QByteArray(bytes(valid)[:cut])
    cases["length +1"] = layout_envelope(0, payload, length=len(payload) + 1)
    cases["length -1"] = layout_envelope(0, payload, length=len(payload) - 1)
    cases["trailing byte"] = QByteArray(bytes(valid) + b"\x00")
    cases["crc"] = layout_envelope(0, payload, crc=zlib.crc32(payload) ^ 1)
    flipped = bytearray(payload); flipped[len(flipped) // 2] ^= 0x01
    cases["payload byte"] = QByteArray(bytes(valid)[:head] + bytes(flipped))
    return cases


def test_a_damaged_layout_envelope_is_refused_whole(make_window, app, monkeypatch):
    """a truncated envelope restored and applied its flag,
    and a flag byte other than 0 or 1 read as false. Anything carrying the
    magic that does not validate is refused before Qt sees it, through
    restoreState and the shell (its shortcut too): the live layout and the
    placed flag stay."""
    from tededit.ui.main_window import WINDOW_STATE_VERSION
    window = make_window(); window.show_document(object_map()); app.processEvents()
    docks = window.shell.docks
    valid = window.shell.save_layout()                  # unplaced, the default arrangement
    assert window.split_layout(valid)[0] is False
    docks["prefabs"].show(); app.processEvents()
    docks["prefabs"].hide(); window.removeDockWidget(docks["prefabs"])
    window.splitDockWidget(docks["tools"], docks["prefabs"], Qt.Orientation.Horizontal)
    app.processEvents()
    live = bytes(window.saveState(WINDOW_STATE_VERSION))
    assert window.prefabs_placed
    same_state = bytes(window.shell.save_layout())      # valid, and the shortcut's case
    cases = damaged_layouts(valid)
    cases.update({f"shortcut {name}": data for name, data in damaged_layouts(same_state).items()})
    from PySide6.QtWidgets import QMainWindow
    reached, qt_restore = [], QMainWindow.restoreState
    monkeypatch.setattr(QMainWindow, "restoreState", lambda self, *args: reached.append(args) or qt_restore(self, *args))
    for name, data in cases.items():
        assert window.split_layout(data) is None or not bytes(data).startswith(window.LAYOUT_MAGIC), name
        assert window.restoreState(data, WINDOW_STATE_VERSION) is False, name
        assert window.shell.restore_layout(data) is False, name
        app.processEvents()
        assert bytes(window.saveState(WINDOW_STATE_VERSION)) == live and window.prefabs_placed, name
    assert not reached                                  # every case carries the magic: Qt never saw one
    monkeypatch.undo()
    assert window.shell.restore_layout(valid) and window.prefabs_placed is False   # the valid one does restore
