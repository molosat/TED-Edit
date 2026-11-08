"""The tactical camera preview in the views (Phase 8 M11 verification criteria, Decision
9; Review Focus 1, 2 and 4): View > Camera's entries in both shells, the
Opening camera submenu, the 3D input routed to the preview (wheel, orbit
and pan drags, held arrows; Alt+wheel stays a brush change), Esc after a
generator preview, the 2D outline and the Modern minimap's footprint, the
shell switch and the viewport resize. Both shells and both renderers'
fakes (as test_ui_d3d_wiring builds them); every step through QTest, real
events or the menu actions."""

import gc
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from dataclasses import replace
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QAction, QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu, QApplication, QGraphicsPolygonItem
import shiboken6

from tededit import camera_math, tactical
from tededit.camera_math import ORBIT_DEG_PER_PX, same_pose
from tededit.d3d.camera import EditorCamera
from tededit.controllers.tactical import ENDED, FOREIGN
from tededit.tactical import TacticalState, tactical_camera, view_footprint
from editing_helpers import TerrainPickingD3DView, app, fake_3d, make_window  # noqa: F401
from gameplay_helpers import gameplay_map, record, space_gameplay_map, space_provider_for
from test_ui_d3d_wiring import CpuGL
from test_ui_interface_switch import switch
from test_ui_shaping import shell  # noqa: F401
from test_ui_tactical import doc_state, settings_keys, statuses

CAMERA = EditorCamera((320, 320, 0), 80, 0, 900)
CAMERA_ENTRIES = ["Perspective", "Overhead", "Game camera", "Home"]
TACTICAL_ENTRIES = ["Tactical preview", "Next opening camera", "Opening camera"]


def starts_map(*, starts=True, path="views.ted"):
    """Two starts: Team 00 with a spawn marker (OBSERVED), Team 01 with its
    base marker only (THEORY)."""
    objects = [record(10, "Team_00_Base_Position_Marker", (200., 200., 0.)),
               record(11, "Team_00_Spawn_Point_Marker", (220., 180., 0.)),
               record(12, "Team_01_Base_Position_Marker", (460., 460., 0.))] if starts else []
    return gameplay_map(objects, path=path)


@pytest.fixture(params=("d3d", "gl"))
def renderer(request):
    return request.param


def build_rig(make_window, app, shell, renderer, monkeypatch, doc):
    from tededit.ui import d3d_view, main_window
    from test_d3d_view_lifecycle import FakeRenderer
    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    monkeypatch.setattr(main_window, "create_terrain_view", TerrainPickingD3DView if renderer == "d3d" else CpuGL)
    window = make_window()
    monkeypatch.setattr(window, "_check_terrain_context", lambda: None)
    window.show_document(doc)
    window.view_host.show_workspace("3d")
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    assert window.terrain_view is not None, window.renderer_failure
    window.terrain_view.camera = CAMERA
    app.processEvents()
    hub = window.controllers
    return SimpleNamespace(window=window, doc=doc, hub=hub, tac=hub.tactical, app=app, shell=shell,
                           renderer=renderer, monkeypatch=monkeypatch)


def close_rig(rig):
    window = rig.window
    window._retire_terrain_input()
    if window.terrain_view is not None:
        window.terrain_view.cleanup()


@pytest.fixture
def rig(make_window, app, shell, renderer, monkeypatch):
    built = build_rig(make_window, app, shell, renderer, monkeypatch, starts_map())
    yield built
    close_rig(built)


@pytest.fixture
def space_rig(make_window, app, shell, renderer, monkeypatch):
    built = build_rig(make_window, app, shell, renderer, monkeypatch, space_gameplay_map())
    yield built
    close_rig(built)


def camera_menu(window):
    menu: QMenu = (window.shell.classic_menus.ted_edit_menus["view"]
            if window.shell.name == "legacy" else window.view_menu)
    return next(action.menu() for action in menu.actions() if action.text() == "Camera")


def texts(menu):
    return [action.text() for action in menu.actions() if not action.isSeparator()]


def show_menu(window, menu):
    """The submenu shown (aboutToShow rebuilds it) and closed again."""
    menu.popup(window.mapToGlobal(QPoint(40, 40)))
    QApplication.processEvents()
    actions = [action for action in menu.actions()]
    menu.close()
    QApplication.processEvents()
    return actions


def view3d(rig):
    return rig.window.terrain_view


def focus_3d(rig):
    rig.window.view_host.show_workspace("3d")
    rig.app.processEvents()
    view = view3d(rig)
    view.setFocus(Qt.MouseFocusReason)
    rig.app.processEvents()
    assert view.hasFocus()
    return view


def esc_3d(rig):
    QTest.keyClick(focus_3d(rig), Qt.Key_Escape)
    rig.app.processEvents()


def send_wheel(view, delta, mods=Qt.NoModifier):
    at = QPointF(view.width() / 2, view.height() / 2)
    QApplication.sendEvent(view, QWheelEvent(at, at, QPoint(), delta, Qt.NoButton, mods, Qt.NoScrollPhase, False))


def drag(view, button, mods, start, end):
    """A press, one move with the button held and a release, through the widget."""
    QTest.mousePress(view, button, mods, start)
    point = QPointF(end)
    QApplication.sendEvent(view, QMouseEvent(QMouseEvent.Type.MouseMove, point, view.mapToGlobal(point),
                                             Qt.NoButton, button, mods))
    QTest.mouseRelease(view, button, mods, end)


def hold_arrow(view, key, ctrl=False, seconds=0.1):
    """An arrow held for ``seconds``: the hold timer's tick fired explicitly."""
    mods = Qt.ControlModifier if ctrl else Qt.NoModifier
    if ctrl:
        QTest.keyPress(view, Qt.Key_Control)
    QTest.keyPress(view, key, mods)
    assert view.input.arrow_timer.isActive()
    view.input._arrow_time = monotonic() - seconds
    view.input._arrows()
    QTest.keyRelease(view, key, mods)
    if ctrl:
        QTest.keyRelease(view, Qt.Key_Control)
    assert not view.input.arrow_timer.isActive()


def moved_away(hub):
    pose = replace(hub.camera.current(), yaw_deg=33.0, distance=640.0)
    pose.target = pose.target + np.array((40.0, -30.0, 0.0))
    hub.camera.set_pose(pose)
    return hub.camera.current()


def posed(rig):
    tac = rig.tac
    return tactical_camera(tac._state, tac.table(), rig.doc)


def check_posed(rig):
    assert same_pose(rig.hub.camera.current(), posed(rig))
    assert same_pose(view3d(rig).camera, posed(rig))


def footprint_item(window):
    return window.view._view_footprint_item


def scene_points(polygon):
    return [(x / 20, -y / 20) for x, y in polygon]


def item_points(item):
    shape = item.polygon()
    return [(shape.at(i).x(), shape.at(i).y()) for i in range(shape.count())]


# --- View > Camera ---

def test_reachable_from_the_view_menu(make_window, app, shell):
    from PySide6.QtWidgets import QPushButton
    from tededit.ui.shells.right_panel import HIDDEN_COMMANDS, tool_commands
    window = make_window()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    hub = window.controllers
    menu = camera_menu(window)
    assert texts(menu) == CAMERA_ENTRIES + TACTICAL_ENTRIES          # the existing order unchanged
    actions = menu.actions()
    assert actions[4].isSeparator()                                  # a separator after Home
    assert actions[5] is window.command_actions["tactical.preview"] and actions[5].isCheckable()
    assert actions[6] is window.command_actions["tactical.next_opening"]
    assert actions[7].menu() is window.opening_menu
    for command_id in ("tactical.preview", "tactical.next_opening"):
        assert command_id in HIDDEN_COMMANDS and command_id in window.shell.reachable()
        assert all(command_id not in tool_commands(hub.registry, controller.id) for controller in hub.all())
        assert window.command_actions[command_id].shortcuts() == []  # no hotkey (P8-Q5)
        assert not window.command_actions[command_id].isEnabled()    # no map
        assert hub.registry.state(command_id).reason == "Open a map"
    empty = show_menu(window, window.opening_menu)                   # no map: not "No starts" (M11 minor)
    assert [action.text() for action in empty] == ["Open a map"] and not empty[0].isEnabled()
    if shell == "modern":
        chips = window.shell.camera_chips
        assert list(chips.buttons) == ["Perspective", "Overhead", "Game camera"]
        # The camera modes and the one Layers drop-down (M1); no tactical chip.
        assert set(chips.findChildren(QPushButton)) == {*chips.buttons.values(), chips.layers_button}
    window.show_document(starts_map())
    app.processEvents()
    for command_id in ("tactical.preview", "tactical.next_opening"):
        assert window.command_actions[command_id].isEnabled()
    window.command_actions["tactical.preview"].trigger()            # through the menu action
    assert hub.tactical.active() and window.command_actions["tactical.preview"].isChecked()
    window.command_actions["tactical.preview"].trigger()
    assert not hub.tactical.active() and not window.command_actions["tactical.preview"].isChecked()
    window.command_actions["tactical.next_opening"].trigger()
    assert hub.tactical.active() and hub.tactical._opening == "team:00"
    assert window.command_actions["tactical.preview"].isChecked()


def test_opening_submenu(rig):
    window, tac = rig.window, rig.tac
    before = doc_state(rig.doc)
    submenu = window.opening_menu
    labels = [opening.label for opening in tac.openings()]
    assert labels == ["Team 00: spawn marker 11", "Team 01: base marker 12 (THEORY)"]
    shown = show_menu(window, submenu)
    assert [action.text() for action in shown] == labels
    assert [action.data() for action in shown] == ["team:00", "team:01"]
    assert all(action.isCheckable() and not action.isChecked() for action in shown)
    shown[1].trigger()                                               # the menu's triggered slot
    assert tac.active() and tac._opening == "team:01"
    assert tac._state == TacticalState(460.0, 460.0, 0.0, 1.0)
    assert window.command_actions["tactical.preview"].isChecked()
    again = show_menu(window, submenu)
    assert [action.isChecked() for action in again] == [False, True]
    assert not any(shiboken6.isValid(action) for action in shown)    # the earlier show's actions are gone
    history = [again]
    for _ in range(5):
        history.append(show_menu(window, submenu))
    gc.collect()
    for earlier in history[:-1]:
        assert not any(shiboken6.isValid(action) for action in earlier)
    assert len(submenu.findChildren(QAction)) == 2 + 1               # two openings and the menu's own action
    assert doc_state(rig.doc) == before
    window.show_document(starts_map(starts=False, path="empty.ted"))
    rig.app.processEvents()
    empty = show_menu(window, submenu)
    assert [action.text() for action in empty] == ["No starts on this map"]
    assert not empty[0].isEnabled()


# --- Input (Review Focus 4) ---

def test_wheel_orbit_and_arrows_route_in_the_preview(rig):
    hub, tac = rig.hub, rig.tac
    view = focus_3d(rig)
    before, keys = doc_state(rig.doc), settings_keys(rig.window)
    assert tac.set_preview(True)
    step = tac.table().wheel_step
    send_wheel(view, QPoint(0, 120))
    assert tac._state.zoom == pytest.approx(1.0 - step)
    check_posed(rig)
    for _ in range(3):                                               # Windows' partial deltas
        send_wheel(view, QPoint(0, 40))
    assert tac._state.zoom == pytest.approx(1.0 - 2 * step)
    check_posed(rig)
    for _ in range(40):                                              # past the near end: clamps
        send_wheel(view, QPoint(0, 120))
    assert tac._state.zoom == 0.0 and posed(rig).pitch_deg == pytest.approx(27.0)
    check_posed(rig)
    for _ in range(40):
        send_wheel(view, QPoint(0, -120))
    assert tac._state.zoom == 1.0 and posed(rig).pitch_deg == pytest.approx(55.0)
    centre = QPoint(view.width() // 2, view.height() // 2)
    state = tac._state
    for button, mods in ((Qt.RightButton, Qt.ControlModifier), (Qt.MiddleButton, Qt.NoModifier)):
        drag(view, button, mods, centre, centre + QPoint(0, 60))     # vertical orbit: the pitch is locked
        assert tac.active() and tac._state == state
        check_posed(rig)
    drag(view, Qt.RightButton, Qt.ControlModifier, centre, centre + QPoint(50, 0))
    assert tac._state == replace(state, yaw_deg=pytest.approx(state.yaw_deg + 50 * ORBIT_DEG_PER_PX))
    check_posed(rig)
    state = tac._state
    drag(view, Qt.RightButton, Qt.NoModifier, centre, centre + QPoint(30, 20))      # pan
    assert (tac._state.x, tac._state.y) != (state.x, state.y)
    assert (tac._state.yaw_deg, tac._state.zoom) == (state.yaw_deg, state.zoom)
    check_posed(rig)
    for key in (Qt.Key_Left, Qt.Key_Up):
        state = tac._state
        hold_arrow(view, key)
        assert (tac._state.x, tac._state.y) != (state.x, state.y) and tac._state.yaw_deg == state.yaw_deg
        check_posed(rig)
    state, moves, footprints = tac._state, [], []                    # two held arrows: one move per tick
    real = hub.camera.set_pose
    hub.camera.set_pose = lambda pose: (moves.append(pose), real(pose))[1]

    def heard():
        footprints.append(tac._shown)
    tac.footprint_changed.connect(heard)
    try:
        QTest.keyPress(view, Qt.Key_Left)
        QTest.keyPress(view, Qt.Key_Up)
        view.input._arrow_time = monotonic() - 0.1
        view.input._arrows()
        QTest.keyRelease(view, Qt.Key_Up)
        QTest.keyRelease(view, Qt.Key_Left)
    finally:
        tac.footprint_changed.disconnect(heard)
        del hub.camera.set_pose
    assert len(moves) == 1 and len(footprints) == 1
    assert tac._state.yaw_deg == state.yaw_deg and tac._state.zoom == state.zoom
    assert (tac._state.x, tac._state.y) != (state.x, state.y)
    check_posed(rig)
    state = tac._state
    hold_arrow(view, Qt.Key_Up, ctrl=True)                           # Ctrl+Up would pitch: locked
    assert tac._state == state
    hold_arrow(view, Qt.Key_Left, ctrl=True)
    assert tac._state.yaw_deg != state.yaw_deg and (tac._state.x, tac._state.y) == (state.x, state.y)
    check_posed(rig)
    assert hub.session_controller.set("tool", "Raise")               # Alt+wheel: a brush change (P8-D10 b)
    hub.height.set("strength", 2.0)
    state = tac._state
    view = focus_3d(rig)
    send_wheel(view, QPoint(120, 0), Qt.AltModifier)
    assert hub.height.get("strength") == pytest.approx(2.5)
    assert tac.active() and tac._state == state
    assert doc_state(rig.doc) == before and settings_keys(rig.window) == keys
    assert tac.toggle() and not tac.active()

    # With the preview off, the same input moves the camera as before.
    assert hub.session_controller.set("tool", "Select")
    view = focus_3d(rig)
    pose = view.camera
    send_wheel(view, QPoint(0, 120))
    assert same_pose(view.camera, camera_math.zoom(pose, 1.0))
    pose = view.camera
    drag(view, Qt.RightButton, Qt.ControlModifier, centre, centre + QPoint(0, 60))
    assert same_pose(view.camera, camera_math.orbit(pose, 0, 60)) and view.camera.pitch_deg != pose.pitch_deg
    pose = view.camera
    drag(view, Qt.RightButton, Qt.NoModifier, centre, centre + QPoint(30, 20))
    assert same_pose(view.camera, camera_math.pan(pose, 30, 20, view.view_size()[0]))
    pose = view.camera
    hold_arrow(view, Qt.Key_Up, ctrl=True)
    assert view.camera.pitch_deg != pose.pitch_deg
    assert not tac.active() and same_pose(hub.camera.current(), view.camera)


# --- Esc (Review Focus 1) ---

def test_esc_ends_and_keeps_the_pinned_esc(rig, tmp_path):
    hub, tac, window = rig.hub, rig.tac, rig.window
    pose = moved_away(hub)
    before = doc_state(rig.doc)
    assert tac.set_preview(True)
    esc_3d(rig)
    assert not tac.active() and same_pose(hub.camera.current(), pose) and same_pose(view3d(rig).camera, pose)
    assert footprint_item(window) is None or not footprint_item(window).isVisible()
    assert doc_state(rig.doc) == before

    # With no preview, Esc under Place still drops the ghost.
    assert hub.session_controller.set("tool", "Place")
    hub.objects.placement.choice = 0x1234
    hub.objects.placement.ghost = (320.0, 320.0, 0.0)
    esc_3d(rig)
    assert hub.objects.placement.ghost is None and not tac.active()
    assert hub.session_controller.set("tool", "Select")

    # A shown erosion preview ends first; the tactical preview stays on.
    from generator_helpers import generator_map, jobs
    from test_ui_generator_views import THERMAL
    doc = generator_map(tmp_path)
    window.show_document(doc)
    rig.app.processEvents()
    found = jobs(window, rig.monkeypatch)
    gen = hub.generators
    assert gen.set_erosion_params(THERMAL)
    assert gen.set_preview("erosion", True)
    from generator_helpers import Jobs
    assert Jobs.deliver(found.take("erosion"))
    assert gen.preview("erosion") is not None
    pose = hub.camera.current()
    assert tac.set_preview(True)
    esc_3d(rig)
    assert gen.preview("erosion") is None and tac.active()
    esc_3d(rig)
    assert not tac.active() and same_pose(hub.camera.current(), pose)


# --- The outline (Review Focus 1) ---

def test_outline_in_2d_and_on_the_minimap(rig):
    from tededit.ui.map_view import VIEW_FOOTPRINT_Z
    from tededit.ui.minimap import frustum_polygon
    window, tac, hub = rig.window, rig.tac, rig.hub
    minimap = window.shell.minimap if rig.shell == "modern" else None
    assert tac.set_preview(True)
    footprint = tac.footprint()
    assert footprint.polygon
    item = footprint_item(window)
    assert isinstance(item, QGraphicsPolygonItem) and item.isVisible() and item.scene() is window.view.scene()
    assert item.zValue() == VIEW_FOOTPRINT_Z == 19.5
    assert item.pen().isCosmetic() and item.pen().widthF() == 1.5 and item.pen().color().name() == "#eedd89"
    assert item.brush().style() == Qt.BrushStyle.NoBrush and item.acceptedMouseButtons() == Qt.MouseButton.NoButton
    assert item_points(item) == pytest.approx(scene_points(footprint.polygon))
    if minimap is not None:
        assert minimap._camera_polygon() == list(footprint.polygon)
    tac.zoom(2)                                                      # a step moves both outlines
    footprint = tac.footprint()
    assert item_points(item) == pytest.approx(scene_points(footprint.polygon))
    if minimap is not None:
        assert minimap._camera_polygon() == list(footprint.polygon)
    tac.toggle()
    assert not item.isVisible()
    if minimap is not None:
        rig.app.processEvents()
        snapshot = minimap.snapshot
        assert minimap._camera_polygon() == frustum_polygon(minimap.camera, *minimap._pane_size(),
                                                            snapshot.heights, snapshot.bounds)
    assert tac.set_preview(True) and item.isVisible()
    window._show_snapshot(rig.doc.to_model())                        # a full resync clears the 2D scene
    assert tac.active() and footprint_item(window) is not item and footprint_item(window).isVisible()
    assert item_points(footprint_item(window)) == pytest.approx(scene_points(tac.footprint().polygon))
    window.show_document(starts_map(path="other.ted"))               # a map switch
    rig.app.processEvents()
    assert not tac.active()
    assert footprint_item(window) is None
    assert not [shown for shown in window.view.scene().items()
                if isinstance(shown, QGraphicsPolygonItem) and shown.zValue() == VIEW_FOOTPRINT_Z]
    if minimap is not None:
        assert minimap._camera_polygon() != []
    window.show_model(window.document.to_model() if window.document else rig.doc.to_model())
    window._push_tactical()
    assert footprint_item(window) is None or not footprint_item(window).isVisible()


# --- The shell switch (Review Focus 1) ---

def test_shell_switch_and_theme(rig):
    window, tac, hub = rig.window, rig.tac, rig.hub
    seen = statuses(hub)
    pose = moved_away(hub)
    before = doc_state(rig.doc)
    assert tac.set_preview(True)
    window.command_actions["theme.light"].trigger()                  # a theme switch keeps it
    rig.app.processEvents()
    assert tac.active()
    window.command_actions["theme.dark"].trigger()
    rig.app.processEvents()
    assert tac.active()
    other = "legacy" if rig.shell == "modern" else "modern"
    assert switch(window, rig.app, other) == (True, "")
    assert not tac.active()
    assert ("info", "Tactical preview ended (interface switch)") in seen
    assert same_pose(hub.camera.current(), pose) and same_pose(view3d(rig).camera, pose)
    assert footprint_item(window) is None or not footprint_item(window).isVisible()
    assert not window.command_actions["tactical.preview"].isChecked()
    assert doc_state(rig.doc) == before


# --- The resize (Review Focus 2) ---

def test_resize_updates_the_outline(rig):
    window, tac = rig.window, rig.tac
    view = view3d(rig)
    assert tac.set_preview(True)
    emitted = []
    window.view_host.viewport_changed.connect(lambda: emitted.append(view.view_size()))
    first = tac.footprint()
    width = view.view_size()
    window.resize(window.width() + 300, window.height())
    rig.app.processEvents()
    assert emitted and view.view_size() != width
    assert tac._size() == view.view_size()
    expected = view_footprint(tac._state, tac.table(), rig.doc, view.view_size())
    # The 2D outline followed the resize before anything read the footprint.
    assert item_points(footprint_item(window)) == pytest.approx(scene_points(expected.polygon))
    footprint = tac.footprint()
    assert footprint == expected
    assert footprint.polygon != first.polygon
    spread = lambda points: max(x for x, _ in points) - min(x for x, _ in points)   # noqa: E731
    assert spread(footprint.polygon) > spread(first.polygon)                   # wider pane, wider view
    assert item_points(footprint_item(window)) == pytest.approx(scene_points(footprint.polygon))


# --- Review Focus 1: the remaining real-input ends and keeps (final review 5, 6) ---

def ended_texts(seen):
    return [text for _level, text in seen if text.startswith(ENDED)]


def assert_cleared(rig):
    """The preview is off and shows nothing: no footprint, no 2D outline, and
    the Modern minimap back on the free camera's own frustum."""
    from tededit.ui.minimap import frustum_polygon
    window, tac = rig.window, rig.tac
    assert not tac.active() and tac.footprint() is None and tac.camera() is None
    item = footprint_item(window)
    assert item is None or not item.isVisible()
    assert not window.command_actions["tactical.preview"].isChecked()
    if rig.shell == "modern":
        rig.app.processEvents()
        minimap = window.shell.minimap
        snapshot = minimap.snapshot
        assert minimap._camera_polygon() == frustum_polygon(minimap.camera, *minimap._pane_size(),
                                                            snapshot.heights, snapshot.bounds)


def assert_shown(rig):
    """The preview is on and both outlines show its footprint."""
    window, tac = rig.window, rig.tac
    footprint = tac.footprint()
    assert tac.active() and footprint.polygon
    item = footprint_item(window)
    assert item is not None and item.isVisible()
    assert item_points(item) == pytest.approx(scene_points(footprint.polygon))
    if rig.shell == "modern":
        rig.app.processEvents()
        assert window.shell.minimap._camera_polygon() == list(footprint.polygon)


def test_backdrop_preview_ends_and_cancel_restores(space_rig):
    """The backdrop helper's Preview moves the camera: the tactical preview
    ends (with a restore, before the helper keeps its pose) and the helper's
    pose is shown; Cancel then returns the pose held before the tactical
    preview, without Hor+ (final review 1)."""
    from PySide6.QtWidgets import QDialogButtonBox
    from test_ui_backdrop import Rig as BackdropRig, click, preview_pose
    rig = space_rig
    window, hub, tac, doc = rig.window, rig.hub, rig.tac, rig.doc
    provider = space_provider_for(doc, xml=True)
    window.template_provider = provider
    hub.objects.provider = provider
    window._update_actions()
    helper = BackdropRig(window, doc, rig.monkeypatch)
    pose = moved_away(hub)
    before = doc_state(doc)
    assert tac.set_preview(True)
    assert_shown(rig)
    seen = statuses(hub)
    poses = []
    hub.camera.pose_requested.connect(poses.append)
    got = {}

    def script(dialog):
        helper.deliver_all()
        click(dialog.preview_button)
        got["pose"] = hub.camera.current()
        got["view"] = view3d(rig).camera
        assert_cleared(rig)
        click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))

    helper.open(rig.monkeypatch, script)
    assert ended_texts(seen) == [ENDED]
    assert poses and same_pose(poses[0], pose)                       # the restore came before the helper's move
    assert same_pose(got["pose"], preview_pose(window)) and same_pose(got["view"], got["pose"])
    final = hub.camera.current()
    assert same_pose(final, pose) and not final.hor_plus and same_pose(view3d(rig).camera, pose)
    assert_cleared(rig)
    assert doc_state(doc) == before


def test_reset_map_camera_is_a_foreign_move(rig):
    """A view's reset_map_camera moves the camera: the preview ends without
    restoring, the view's pose kept."""
    hub, tac = rig.hub, rig.tac
    pose = moved_away(hub)
    before = doc_state(rig.doc)
    assert tac.set_preview(True)
    assert_shown(rig)
    seen = statuses(hub)
    view = view3d(rig)
    view.reset_map_camera()
    rig.app.processEvents()
    assert ended_texts(seen) == [f"{ENDED} ({FOREIGN})"]
    final = hub.camera.current()
    assert same_pose(final, view.camera) and not same_pose(final, pose) and not final.hor_plus
    assert_cleared(rig)
    assert doc_state(rig.doc) == before


def test_minimap_and_alt_middle_click_recentre(rig):
    """A real Modern minimap click and a real 2D Alt+middle-click re-centre
    the preview (its yaw and zoom kept) and never end it."""
    from test_ui_alt_keys import click_2d, to_2d
    window, hub, tac = rig.window, rig.hub, rig.tac
    before = doc_state(rig.doc)
    assert tac.set_preview(True) and tac.zoom(1) and tac.orbit(40, 0)
    seen = statuses(hub)
    if rig.shell == "modern":
        minimap = window.shell.minimap
        minimap.set_active(True)
        rig.app.processEvents()
        bounds = minimap.snapshot.bounds
        assert bounds is not None
        state = tac._state
        at = QPoint(minimap.width() // 4, minimap.height() // 4)
        QTest.mouseClick(minimap, Qt.LeftButton, Qt.NoModifier, at)
        rig.app.processEvents()
        x = bounds[0] + at.x() / minimap.width() * (bounds[2] - bounds[0])
        y = bounds[3] - at.y() / minimap.height() * (bounds[3] - bounds[1])
        assert tac.active() and (tac._state.x, tac._state.y) == pytest.approx((x, y))
        assert (tac._state.yaw_deg, tac._state.zoom) == (state.yaw_deg, state.zoom)
        check_posed(rig)
        assert_shown(rig)
    assert hub.session_controller.set("tool", "Raise")              # an Alt family: Alt+middle-click centres
    to_2d(window, rig.app)
    state = tac._state
    click_2d(window, 520, 520, Qt.AltModifier, Qt.MiddleButton)
    rig.app.processEvents()
    assert tac.active() and (tac._state.x, tac._state.y) == pytest.approx((520, 520), abs=20)
    assert (tac._state.x, tac._state.y) != (state.x, state.y)
    assert (tac._state.yaw_deg, tac._state.zoom) == (state.yaw_deg, state.zoom)
    check_posed(rig)
    assert_shown(rig)
    assert ended_texts(seen) == []
    assert doc_state(rig.doc) == before


def test_space_hold_is_inert(rig):
    """A real Space hold (press and release) changes nothing while the
    preview is on."""
    hub, tac = rig.hub, rig.tac
    view = focus_3d(rig)
    assert tac.set_preview(True) and tac.zoom(1)
    seen = statuses(hub)
    camera, state = hub.camera.current(), tac._state
    QTest.keyPress(view, Qt.Key_Space)
    rig.app.processEvents()
    assert tac.active() and tac._state == state and same_pose(hub.camera.current(), camera)
    assert same_pose(view.camera, camera) and hub.camera.get("mode") != "Game camera"
    QTest.keyRelease(view, Qt.Key_Space)
    rig.app.processEvents()
    assert tac.active() and tac._state == state and same_pose(hub.camera.current(), camera)
    assert same_pose(view.camera, camera)
    assert ended_texts(seen) == []
    assert_shown(rig)


def test_esc_in_2d_ends_then_keeps_the_pinned_esc(rig):
    """Esc in the 2D view ends the preview with a restore (the executor's
    ruling); a second Esc reaches the pinned 2D behaviour (it drops a Place
    ghost)."""
    window, hub, tac = rig.window, rig.hub, rig.tac
    pose = moved_away(hub)
    before = doc_state(rig.doc)
    assert tac.set_preview(True)
    seen = statuses(hub)
    window.view_host.show_workspace("2d")
    rig.app.processEvents()
    view = window.view
    view.setFocus(Qt.MouseFocusReason)
    rig.app.processEvents()
    QTest.keyClick(view, Qt.Key_Escape)
    rig.app.processEvents()
    assert ended_texts(seen) == [ENDED]
    assert same_pose(hub.camera.current(), pose) and same_pose(view3d(rig).camera, pose)
    assert_cleared(rig)
    assert hub.session_controller.set("tool", "Place")
    hub.objects.placement.choice = 0x1234
    hub.objects.placement.ghost = (320.0, 320.0, 0.0)
    view.setFocus(Qt.MouseFocusReason)
    QTest.keyClick(view, Qt.Key_Escape)
    rig.app.processEvents()
    assert hub.objects.placement.ghost is None and not tac.active()
    assert hub.session_controller.set("tool", "Select")
    assert doc_state(rig.doc) == before


def test_renderer_switch_ends_with_a_restore(rig):
    """A renderer switch ends the preview with a restore and its reason
    (final review 5)."""
    window, hub, tac = rig.window, rig.hub, rig.tac
    pose = moved_away(hub)
    before = doc_state(rig.doc)
    assert tac.set_preview(True)
    seen = statuses(hub)
    window.set_terrain_renderer("Direct3D9" if rig.renderer == "gl" else "OpenGL")
    rig.app.processEvents()
    assert ended_texts(seen) == [f"{ENDED} (renderer switch)"]
    assert same_pose(hub.camera.current(), pose)
    assert window.terrain_view is not None and same_pose(view3d(rig).camera, pose)
    assert_cleared(rig)
    assert doc_state(rig.doc) == before


# --- Cold entry ---

def build_cold_rig(make_window, app, shell, renderer, monkeypatch, doc):
    """A fresh window still on the 2D tab: its 3D view never shown, so the
    view's lazy document setup has not run yet."""
    from tededit.ui import d3d_view, main_window
    from test_d3d_view_lifecycle import FakeRenderer
    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    monkeypatch.setattr(main_window, "create_terrain_view", TerrainPickingD3DView if renderer == "d3d" else CpuGL)
    window = make_window()
    monkeypatch.setattr(window, "_check_terrain_context", lambda: None)
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
        window.view_host.show_workspace("2d")
        app.processEvents()
    window.show_document(doc)
    app.processEvents()
    # Still on 2D, the document never uploaded to a 3D view (the modern
    # switch may already have built one).
    assert window.view_host.current_workspace() == "2d" and window._terrain_dirty
    assert getattr(window, "_camera_document", None) is doc
    hub = window.controllers
    return SimpleNamespace(window=window, doc=doc, hub=hub, tac=hub.tactical, app=app, shell=shell,
                           renderer=renderer, monkeypatch=monkeypatch)


@pytest.fixture
def cold_rig(make_window, app, shell, renderer, monkeypatch):
    built = build_cold_rig(make_window, app, shell, renderer, monkeypatch, starts_map())
    yield built
    close_rig(built)


def _enter_preview(rig):
    return rig.tac.set_preview(True)


def _enter_next_opening(rig):
    return rig.tac.next_opening()


def _enter_opening_menu(rig):
    shown = show_menu(rig.window, rig.window.opening_menu)
    shown[1].trigger()                                               # the menu's triggered slot
    return rig.tac.active()


@pytest.mark.parametrize("enter", [_enter_preview, _enter_next_opening, _enter_opening_menu],
                         ids=["preview", "next_opening", "opening_menu"])
def test_cold_entry_keeps_the_preview_and_esc_restores(cold_rig, enter):
    """Entering before the first 3D visit: the 3D view's lazy setup runs
    first, so it never ends the preview; Esc restores the pre-entry pose."""
    rig = cold_rig
    hub, tac = rig.hub, rig.tac
    pose = hub.camera.current()
    assert not pose.hor_plus
    before = doc_state(rig.doc)
    seen = statuses(hub)
    assert enter(rig) is True
    rig.app.processEvents()
    assert tac.active() and ended_texts(seen) == []
    assert rig.window.view_host.current_workspace() == "3d" and rig.window.terrain_view is not None
    assert same_pose(hub.camera.current(), tactical_camera(tac._state, tac.table(), rig.doc))
    check_posed(rig)
    assert_shown(rig)
    esc_3d(rig)
    assert not tac.active() and ended_texts(seen) == [ENDED]
    final = hub.camera.current()
    assert same_pose(final, pose) and not final.hor_plus and same_pose(view3d(rig).camera, pose)
    assert_cleared(rig)
    assert doc_state(rig.doc) == before


def test_upload_after_an_end_never_restores_a_tactical_pose(rig):
    """The upload path's retained pose: an end between its capture and its
    restore (a reset ending the preview as a foreign move) never re-applies
    the tactical camera."""
    window, hub, tac = rig.window, rig.hub, rig.tac
    before = doc_state(rig.doc)
    assert tac.set_preview(True)
    view = view3d(rig)
    original = view.set_document

    reset = []

    def resetting(document):                  # a fresh document setup: the view resets its camera
        original(document)
        view.reset_map_camera()
        reset.append(replace(view.camera))

    rig.monkeypatch.setattr(view, "set_document", resetting)
    window._terrain_dirty = True
    window._sync_terrain()
    rig.app.processEvents()
    assert not tac.active()
    final = hub.camera.current()
    assert not final.hor_plus and not view.camera.hor_plus
    assert len(reset) == 1 and same_pose(final, reset[0])        # the mover's pose kept, nothing re-applied
    assert same_pose(final, view.camera)
    assert_cleared(rig)
    assert doc_state(rig.doc) == before


@pytest.fixture
def c12_rig(make_window, app, shell, renderer, monkeypatch):
    """A start in the far corner of wide bounds: Check map flags it (C12)."""
    wide = ((0., 0.), (2000., 2000.))
    doc = gameplay_map([record(10, "Team_00_Base_Position_Marker", (1900., 1900., 0.)),
                        record(20, "Team_01_Base_Position_Marker", (300., 300., 0.))], bounds=wide)
    built = build_rig(make_window, app, shell, renderer, monkeypatch, doc)
    yield built
    close_rig(built)


def test_c12_finding_click_centres_and_never_resurrects_the_preview(c12_rig):
    """A C12 row click (the Check panel's only jump) centres the camera: it
    re-centres an active preview and, after an end, moves the restored
    editor camera without re-applying a tactical pose."""
    from test_ui_check import panel_of, run_check
    rig = c12_rig
    window, hub, tac = rig.window, rig.hub, rig.tac
    rig.monkeypatch.setattr(window, "ensure_occupancy", lambda: True)
    findings = run_check(window)
    c12 = [finding for finding in findings if finding.rule == "C12" and finding.severity == "warning"]
    assert c12 and c12[0].objectids == (10,)
    panel = panel_of(window)
    panel.show_findings()
    item = next(panel.list.topLevelItem(i) for i in range(panel.list.topLevelItemCount())
                if panel.list.topLevelItem(i).data(0, Qt.UserRole) is c12[0])
    before = doc_state(rig.doc)
    pose = moved_away(hub)
    seen = statuses(hub)
    assert tac.show_opening("team:01")
    panel.list.itemClicked.emit(item, 0)                             # the panel's row click
    rig.app.processEvents()
    assert tac.active() and ended_texts(seen) == [] and tac.opening() is None
    assert (tac._state.x, tac._state.y) == pytest.approx((640.0, 640.0))       # clamped to the heights
    check_posed(rig)
    assert tac.end() and same_pose(hub.camera.current(), pose)
    panel.list.itemClicked.emit(item, 0)
    rig.app.processEvents()
    final = hub.camera.current()
    assert not tac.active() and not final.hor_plus and final.far == pose.far
    assert (final.pitch_deg, final.yaw_deg, final.distance) == (pose.pitch_deg, pose.yaw_deg, pose.distance)
    assert tuple(final.target[:2]) == pytest.approx((640.0, 640.0))
    assert same_pose(view3d(rig).camera, final) and not view3d(rig).camera.hor_plus
    assert_cleared(rig)
    assert doc_state(rig.doc) == before


def test_surface_emitting_the_tactical_pose_after_an_end_is_adopted_without_hor_plus(rig):
    """CameraController._adopt keeps the same rule as set_pose: a surface
    handing back the tactical camera after an end is adopted, and shown, in
    the editor's projection; the preview stays off."""
    hub, tac = rig.hub, rig.tac
    pose = moved_away(hub)
    before = doc_state(rig.doc)
    assert tac.set_preview(True)
    tactical_pose = tac.camera()
    assert tactical_pose.hor_plus and tac.end()
    seen = statuses(hub)
    view = view3d(rig)
    view.camera = tactical_pose                                      # the surface emits orbit_changed
    rig.app.processEvents()
    adopted = hub.camera.current()
    assert not tac.active() and ended_texts(seen) == []
    assert not adopted.hor_plus and (adopted.fov_deg, adopted.near, adopted.far) == (pose.fov_deg, pose.near, pose.far)
    assert (adopted.pitch_deg, adopted.yaw_deg, adopted.distance) == (
        tactical_pose.pitch_deg, tactical_pose.yaw_deg, tactical_pose.distance)
    assert same_pose(view.camera, adopted) and not view.camera.hor_plus
    assert_cleared(rig)
    assert doc_state(rig.doc) == before
