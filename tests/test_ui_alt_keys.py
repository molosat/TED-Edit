"""Alt keys under the height, texture and passability tools (Phase 8 X8,
P8-D10 a and b): Alt+click picks the value under the cursor in 2D and 3D,
Alt+wheel changes strength and Alt+Shift+wheel size instead of zooming, and
Alt+middle-click centres the 2D camera. Every other tool keeps its keys."""

import hashlib
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from tededit.camera_math import same_pose
from tededit.controllers.terrain import FAMILY_ALT_TIP, wheel_notches
from tededit.document import MapDocument
from tededit import kernel
from editing_helpers import (selected_record, app, fake_3d, make_window, make_editable_map, fake_provider,  # noqa: F401
                             map_with_locked_slot, material_map, settings_map, object_map)
from test_ui_shaping import shape_window, shell, click, use, pixel, HS  # noqa: F401

CODE = 32                    # Water: a known code, not the map's default


@pytest.fixture
def alt_map(tmp_path):
    """A 50-unit high spot over x, y 480-560 painted with slot 2, and one
    Water vertex at (520, 520)."""
    heights = np.zeros((33, 33), dtype=np.int16)
    heights[24:29, 24:29] = round(50 / HS)
    layers = np.zeros((33, 33), dtype=np.int16)
    layers[24:29, 24:29] = 2
    crc = kernel.import_kernel_module("crc").eaw_crc32
    records = [selected_record(11 + i, crc("PROP_A"), (40 + i * 20, 60, 0), (3, 4, 15), 0) for i in range(2)]
    doc = make_editable_map(tmp_path, heights, layers=layers, objects=records)
    doc.passability[26, 26] = CODE
    return doc


@pytest.fixture
def window(make_window, monkeypatch, app, shell, alt_map):
    """test_ui_shaping's shape_window on ``alt_map``: real CPU camera and
    picking in the 3D view (only GPU work replaced)."""
    from tededit.d3d.camera import EditorCamera
    from tededit.ui import d3d_view, main_window
    from editing_helpers import TerrainPickingD3DView
    from test_d3d_view_lifecycle import FakeRenderer
    from test_ui_interface_switch import switch
    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    monkeypatch.setattr(main_window, "create_terrain_view", TerrainPickingD3DView)
    window = make_window()
    monkeypatch.setattr(window, "_check_terrain_context", lambda: None)
    window.show_document(alt_map)
    window.view_host.show_workspace("3d")
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    assert window.terrain_view is not None, window.renderer_failure
    window.terrain_view.camera = EditorCamera((320, 320, 0), 80, 0, 900)
    yield window
    window._retire_terrain_input()
    if window.terrain_view is not None:
        window.terrain_view.cleanup()


def state(doc):
    return hashlib.sha256(doc.preview_bytes).hexdigest(), doc.history.entries(), doc.dirty


def statuses(window):
    found = []
    for controller in window.controllers.all():
        controller.status.connect(lambda level, text: found.append((level, text)))
    return found


def to_2d(window, app):
    window.view_host.show_workspace("2d")
    app.processEvents()
    window.view.fit()
    app.processEvents()


def view_pixel(window, x, y):
    view = window.view
    return view.mapFromScene(view.grid_to_scene(x / 20, y / 20))


def click_2d(window, x, y, mods=Qt.AltModifier, button=Qt.LeftButton):
    QTest.mouseClick(window.view.viewport(), button, mods, view_pixel(window, x, y))


def wheel_event(delta, mods, at=QPointF(200, 200)):
    return QWheelEvent(at, at, QPoint(), delta, Qt.NoButton, mods, Qt.NoScrollPhase, False)


def send_wheel(window, view, delta, mods):
    target = window.view.viewport() if view == "2d" else window.terrain_view
    if view == "3d":
        window.terrain_view.setFocus()
    QApplication.sendEvent(target, wheel_event(delta, mods))


def camera_state(window, view):
    if view == "2d":
        return window.view.transform().m11()
    return window.terrain_view.camera


def same_camera(view, a, b):
    return a == b if view == "2d" else same_pose(a, b)


def use_place(window):
    hub = window.controllers
    window.template_provider = fake_provider(window.document)
    hub.objects.set("placement_type", hub.objects.provider.choices()[0])


def choose(window, tool, mode=None):
    use_tool = window.controllers.session_controller.set("tool", tool)
    assert use_tool
    if mode is not None:
        family = "texture" if tool == "Paint texture" else "passability"
        assert window.controllers.by_id(family).set("mode", mode)


PICKS = [  # (tool, mode, setting, expected)
    ("Raise", None, ("height", "target"), 50.0),
    ("Set height", None, ("height", "target"), 50.0),
    ("Paint texture", "Draw", ("texture", "slot"), 2),
    ("Paint texture", "Fill", ("texture", "slot"), 2),
    ("Paint texture", "Polygon", ("texture", "slot"), 2),
    ("Paint passability", "Draw", ("passability", "code"), CODE),
    ("Paint passability", "Polygon", ("passability", "code"), CODE),
]


@pytest.mark.parametrize("view", ["3d", "2d"])
@pytest.mark.parametrize("tool, mode, setting, expected", PICKS)
def test_alt_click_picks_in_2d_and_3d(window, app, view, tool, mode, setting, expected):
    hub, doc = window.controllers, window.document
    choose(window, tool, mode)
    controller = hub.by_id(setting[0])
    if setting[1] == "slot":
        controller.set("slot", 0)
    if setting[1] == "code":
        controller.set("code", 1)
    if view == "2d":
        to_2d(window, app)
    before_camera = hub.camera.current()
    before_2d = camera_state(window, "2d")
    before = state(doc)
    shape_before = hub.shape.preview()
    if view == "3d":
        window.terrain_view.setFocus()
        click(window, 520, 520, Qt.AltModifier)
    else:
        click_2d(window, 520, 520)
    app.processEvents()
    value = controller.get(setting[1])
    assert value == pytest.approx(expected, abs=0.01), (tool, mode, view)
    if mode is not None:
        assert controller.get("mode") == mode
    if setting[0] == "height":
        assert hub.height.get("operation") == tool
    assert state(doc) == before
    assert doc.history.stroke is None and not hub.strokes.active
    assert hub.shape.preview() == shape_before               # no polygon corner added
    assert same_pose(hub.camera.current(), before_camera)
    if view == "2d":
        assert camera_state(window, "2d") == before_2d


def test_pick_refusals(window, app, alt_map):
    hub, doc = window.controllers, alt_map
    found = statuses(window)
    names = list(doc.layer_names)

    def unnamed():
        names[2] = ""
        doc.layer_names = tuple(names)
        return lambda: setattr(doc, "layer_names", tuple(original_names))

    def unknown_code():
        doc.passability[26, 26] = 0x40
        return lambda: doc.passability.__setitem__((26, 26), CODE)

    def plane_error(key):
        def setup():
            doc.errors[key] = "unreadable"
            return lambda: doc.errors.pop(key)
        return setup
    original_names = tuple(names)
    rows = [  # (family, x, y, setup, reason)
        ("height", -100.0, 300.0, None, "Point at the terrain"),
        ("texture", 300.0, 900.0, None, "Point at the terrain"),
        ("height", 520.0, 520.0, plane_error("height"), "The height plane is unreadable"),
        ("texture", 520.0, 520.0, plane_error("texture"), "The texture plane is unreadable"),
        ("passability", 520.0, 520.0, plane_error("passability"), "The passability plane is unreadable"),
        ("texture", 520.0, 520.0, unnamed, "Slot 2 has no name"),
        ("passability", 520.0, 520.0, unknown_code, "Code 0x40 is not a known passability code"),
    ]
    for family, x, y, setup, reason in rows:
        undo = setup() if setup is not None else None
        controller = hub.by_id(family)
        values = {name: hub.by_id(name).values() for name in ("height", "texture", "passability")}
        found.clear()
        assert controller.pick(x, y) is False, (family, reason)
        assert any(reason in text for _, text in found), (reason, found)
        assert {name: hub.by_id(name).values() for name in values} == values, reason
        if undo is not None:
            undo()


def test_pick_locked_slot(shape_window, app, map_with_locked_slot):
    from editing_helpers import LOCKED
    hub, doc = shape_window.controllers, map_with_locked_slot
    found = statuses(shape_window)
    doc.layers[1, 1] = LOCKED
    assert hub.texture.locked(LOCKED)
    assert hub.texture.pick(20.0, 20.0)
    assert hub.texture.get("slot") == LOCKED
    assert any("locked" in text for _, text in found), found


def test_pick_ignores_objects(make_window, app):
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    window.template_provider = fake_provider(doc)
    app.processEvents()
    hub = window.controllers
    obj = doc.objects[0]
    x, y = obj.position[0], obj.position[1]
    expected = int(doc.layers[round(y / 20), round(x / 20)])
    assert hub.session_controller.set("tool", "Paint texture")
    hub.texture.set("slot", (expected + 1) % 4)
    window.view_host.show_workspace("2d")
    window.view.fit()
    app.processEvents()
    click_2d(window, x, y)
    assert hub.texture.get("slot") == expected
    assert hub.session.selection == ()


def test_pick_on_a_space_map_refuses(make_window, app):
    window = make_window()
    doc = object_map("space")
    window.show_document(doc)
    app.processEvents()
    found = statuses(window)
    before = window.controllers.height.values()
    assert window.controllers.height.pick(0.0, 0.0) is False
    assert window.controllers.height.values() == before
    assert found and "land map" in found[-1][1]


WHEELS = [  # (delta events, modifiers, what changes)
    ([QPoint(0, 120)], Qt.AltModifier, "strength"),
    ([QPoint(120, 0)], Qt.AltModifier, "strength"),           # Qt's Windows plugin turns Alt+wheel horizontal
    ([QPoint(0, 15)] * 8, Qt.AltModifier, "strength"),        # a high-resolution wheel
    ([QPoint(0, 120)], Qt.AltModifier | Qt.ShiftModifier, "radius"),
    ([QPoint(120, 0)], Qt.AltModifier | Qt.ShiftModifier, "radius"),
    ([QPoint(0, 15)] * 8, Qt.AltModifier | Qt.ShiftModifier, "radius"),
]


@pytest.mark.parametrize("view", ["3d", "2d"])
@pytest.mark.parametrize("deltas, mods, changed", WHEELS)
def test_alt_wheel_strength_and_size(window, app, view, deltas, mods, changed):
    hub = window.controllers
    use(window, "Raise")
    hub.height.set("strength", 2.0)
    hub.height.set("radius", 40.0)
    if view == "2d":
        to_2d(window, app)
    before = camera_state(window, view)
    for delta in deltas:
        send_wheel(window, view, delta, mods)
    app.processEvents()
    expected = {"strength": 2.0, "radius": 40.0}
    expected[changed] *= 1.25
    assert hub.height.get("strength") == pytest.approx(expected["strength"])
    assert hub.height.get("radius") == pytest.approx(expected["radius"])
    assert same_camera(view, camera_state(window, view), before)


@pytest.mark.parametrize("view", ["3d", "2d"])
@pytest.mark.parametrize("tool", ["Select", "Place", "Ramp"])
def test_wheel_outside_families_unchanged(window, app, view, tool):
    hub = window.controllers
    use_place(window)
    use(window, tool)
    strength, radius = hub.height.get("strength"), hub.height.get("radius")
    if view == "2d":
        to_2d(window, app)
    zooms = []
    for mods in (Qt.NoModifier, Qt.AltModifier):
        if view == "2d":
            window.view.fit()
        else:
            window.terrain_view.camera = window.terrain_view.camera.__class__((320, 320, 0), 80, 0, 900)
        before = camera_state(window, view)
        send_wheel(window, view, QPoint(0, 120), mods)
        after = camera_state(window, view)
        zooms.append((before, after))
    assert not same_camera(view, *zooms[0])
    assert same_camera(view, zooms[0][0], zooms[1][0]) and same_camera(view, zooms[0][1], zooms[1][1])
    assert (hub.height.get("strength"), hub.height.get("radius")) == (strength, radius)


def test_shift_wheel_under_place_still_cycles(window, app):
    hub = window.controllers
    use_place(window)
    use(window, "Place")
    choices = hub.objects.provider.choices()
    to_2d(window, app)
    send_wheel(window, "2d", QPoint(0, 120), Qt.ShiftModifier)
    assert hub.objects.get("placement_type") != choices[0]


@pytest.mark.parametrize("view", ["3d", "2d"])
def test_passability_alt_wheel_reports_no_strength(window, app, view):
    hub = window.controllers
    use(window, "Paint passability")
    hub.passability.set("radius", 40.0)
    if view == "2d":
        to_2d(window, app)
    found = statuses(window)
    before = camera_state(window, view)
    for _ in range(3):
        send_wheel(window, view, QPoint(0, 120), Qt.AltModifier)
    assert [text for _, text in found] == ["Paint passability has no strength"]
    assert same_camera(view, camera_state(window, view), before)
    send_wheel(window, view, QPoint(0, 120), Qt.AltModifier | Qt.ShiftModifier)
    assert hub.passability.get("radius") == pytest.approx(50.0)


def test_alt_mmb_centres_2d_under_families(window, app):
    hub = window.controllers
    use(window, "Raise")
    to_2d(window, app)
    before = state(window.document)
    click_2d(window, 520, 520, Qt.AltModifier, Qt.MiddleButton)
    assert hub.camera.current().target[:2] == pytest.approx((520, 520), abs=20)
    assert window.view._pan_position is None
    assert state(window.document) == before
    # Plain MMB still pans.
    pos = view_pixel(window, 320, 320)
    QTest.mousePress(window.view.viewport(), Qt.MiddleButton, Qt.NoModifier, pos)
    assert window.view._pan_position is not None
    QTest.mouseRelease(window.view.viewport(), Qt.MiddleButton, Qt.NoModifier, pos)


@pytest.mark.parametrize("tool", ["Select", "Place"])
def test_e11_kept_outside_families(window, app, tool):
    hub = window.controllers
    use_place(window)
    use(window, tool)
    to_2d(window, app)
    before = state(window.document)
    click_2d(window, 200, 200)
    assert hub.camera.current().target[:2] == pytest.approx((200, 200), abs=20)
    assert state(window.document) == before


def test_gesture_rows_do_not_conflict(window):
    registry = window.controllers.registry
    assert registry.gesture_conflicts() == []
    lookup = dict(trigger="pointer", buttons=frozenset({"LMB"}), key=None, scope="viewport")
    assert registry.lookup_gesture(tool="Fill texture", modifiers=frozenset({"Alt"}), **lookup).id == "terrain.pick"
    assert registry.lookup_gesture(tool="Fill texture", modifiers=frozenset(), **lookup).id == "shape.point"
    # As in 2D, Alt with Ctrl or Shift still picks (review: 3D painted an inverted stroke).
    for tool in ("Raise", "Paint texture", "Fill texture"):
        for extra in ("Ctrl", "Shift"):
            assert registry.lookup_gesture(tool=tool, modifiers=frozenset({"Alt", extra}),
                                           **lookup).id == "terrain.pick", (tool, extra)
    wheel = dict(trigger="wheel", buttons=frozenset(), key=None, scope="viewport")
    assert registry.lookup_gesture(tool="Raise", modifiers=frozenset({"Alt"}), **wheel).id == "brush.strength_wheel"
    assert registry.lookup_gesture(tool="Raise", modifiers=frozenset({"Alt", "Shift"}),
                                   **wheel).id == "brush.size_wheel"
    assert registry.lookup_gesture(tool="Select", modifiers=frozenset({"Alt"}), **wheel).id == "camera.zoom"


def test_tool_tips_state_the_alt_keys(window):
    from tededit.ui.hints import HINTS
    session = window.controllers.session_controller
    for tool in ("Raise", "Set height", "Paint texture", "Paint passability"):
        assert FAMILY_ALT_TIP in session.tool_tooltip(tool), tool
    assert session.tool_tooltip("Raise") == FAMILY_ALT_TIP
    assert FAMILY_ALT_TIP not in (session.tool_tooltip("Select") or "")
    assert "Alt" not in HINTS["Height"]


@pytest.mark.parametrize("rest, delta, expected", [
    (0, 120, (1, 0)), (0, -120, (-1, 0)), (0, 15, (0, 15)), (105, 15, (1, 0)), (0, 240, (2, 0)),
    (-105, -15, (-1, 0)), (0, 40, (0, 40)), (80, 40, (1, 0)),
    # A reversal drops the other way's remainder (review: 60 then -120 lost the notch).
    (60, -15, (0, -15)), (60, -120, (-1, 0)), (-45, 120, (1, 0)),
])
def test_wheel_notches(rest, delta, expected):
    assert wheel_notches(rest, delta) == expected


@pytest.mark.parametrize("view", ["3d", "2d"])
@pytest.mark.parametrize("mods", [Qt.AltModifier, Qt.AltModifier | Qt.ShiftModifier])
def test_alt_wheel_leaves_the_menu_bar_alone(window, app, view, mods):
    """Alt pressed, the wheel turned, Alt released: Qt's menu bar would take
    the release as Alt navigation (seen natively, Open question Q3: the
    first menu active and the focus on the menu bar, so the next Alt+wheel
    in 3D was dropped). The view's Alt+wheel ends that navigation."""
    from PySide6.QtWidgets import QStyleFactory
    bar = window.menuBar()
    style = QStyleFactory.create("Windows")          # a style with menu-bar Alt navigation, as on Windows
    bar.setStyle(style)
    use(window, "Raise")
    window.controllers.height.set("strength", 2.0)
    if view == "2d":
        to_2d(window, app)
        target = window.view.viewport()
        window.view.setFocus()
    else:
        target = window.terrain_view
        target.setFocus()
    app.processEvents()
    focused = QApplication.focusWidget()
    QTest.keyPress(target, Qt.Key_Alt, Qt.AltModifier)
    send_wheel(window, view, QPoint(0, 120), mods)
    QTest.keyRelease(target, Qt.Key_Alt, mods & ~Qt.AltModifier)
    app.processEvents()
    assert bar.activeAction() is None
    assert QApplication.focusWidget() is focused
    expected = {"strength": 2.5} if mods == Qt.AltModifier else {}
    if expected:
        assert window.controllers.height.get("strength") == pytest.approx(2.5)
    # A bare Alt press and release still reaches the menu bar.
    QTest.keyPress(target, Qt.Key_Alt, Qt.AltModifier)
    QTest.keyRelease(target, Qt.Key_Alt, Qt.NoModifier)
    app.processEvents()
    assert bar.activeAction() is not None
    QTest.keyClick(bar, Qt.Key_Escape)


# the 2D view holds at most one gesture. A press while
# one is held closes it through its normal path (a stroke finishes, as a
# pan entered mid-stroke always did), and each gesture ends on its own
# button's release, whichever button is released first.
GESTURES = {                         # name: (button, modifiers)
    "stroke": (Qt.LeftButton, Qt.NoModifier),
    "pan": (Qt.MiddleButton, Qt.NoModifier),
    "right pan": (Qt.RightButton, Qt.NoModifier),
    "centre": (Qt.MiddleButton, Qt.AltModifier),
    "pick": (Qt.LeftButton, Qt.AltModifier),
}
PAIRS = [(a, b) for a in GESTURES for b in GESTURES if GESTURES[a][0] != GESTURES[b][0]]


def gesture_state(view):
    return dict(stroke=view._drawing, pan=view._pan_position is not None, centring=bool(view._centring))


def expected_state(name):
    return dict(stroke=name == "stroke", pan=name in ("pan", "right pan"), centring=name in ("centre", "pick"))


@pytest.mark.parametrize("first_released", ["first", "second"])
@pytest.mark.parametrize("first, second", PAIRS)
def test_2d_holds_one_gesture_and_each_ends_on_its_own_button(window, app, first, second, first_released):
    hub, view = window.controllers, window.view
    use(window, "Raise")
    hub.height.set("strength", 5.0)
    to_2d(window, app)
    signals = []
    view.stroke_started.connect(lambda *a: signals.append("started"))
    view.stroke_moved.connect(lambda *a: signals.append("moved"))
    view.stroke_finished.connect(lambda: signals.append("finished"))
    port = view.viewport()
    at = view_pixel(window, 320, 320)
    QTest.mousePress(port, *GESTURES[first], at)
    assert gesture_state(view) == expected_state(first)
    QTest.mousePress(port, *GESTURES[second], view_pixel(window, 340, 320))
    assert gesture_state(view) == expected_state(second)          # the first was closed
    assert signals.count("started") == signals.count("finished") + (second == "stroke")
    order = (first, second) if first_released == "first" else (second, first)
    QTest.mouseRelease(port, GESTURES[order[0]][0], GESTURES[order[0]][1], at)
    if order[0] == first:
        assert gesture_state(view) == expected_state(second)      # not ended by the other button
    QTest.mouseRelease(port, GESTURES[order[1]][0], GESTURES[order[1]][1], at)
    assert gesture_state(view) == expected_state("none")
    assert view._gesture_button is None
    assert signals.count("started") == signals.count("finished")
    assert window.document.history.stroke is None                 # deferred rebuilds can resume
    before = (list(signals), view.horizontalScrollBar().value(), view.verticalScrollBar().value())
    for x in (360, 400, 440):
        QTest.mouseMove(port, view_pixel(window, x, 360))
    assert (signals, view.horizontalScrollBar().value(), view.verticalScrollBar().value()) == before


@pytest.mark.parametrize("first_released", ["stroke", "centre"])
def test_alt_mmb_mid_stroke_finishes_the_stroke_once(window, app, first_released):
    """The review's sequence: a left stroke, Alt+MMB, then the two releases
    in either order; the stroke is one history step and nothing paints after."""
    hub, view = window.controllers, window.view
    use(window, "Raise")
    hub.height.set("strength", 5.0)
    to_2d(window, app)
    doc, port = window.document, view.viewport()
    steps = len(doc.history.entries()[0])
    QTest.mousePress(port, Qt.LeftButton, Qt.NoModifier, view_pixel(window, 520, 520))
    QTest.mouseMove(port, view_pixel(window, 530, 520))
    QTest.mousePress(port, Qt.MiddleButton, Qt.AltModifier, view_pixel(window, 200, 200))
    assert doc.history.stroke is None and not view._drawing
    assert hub.camera.current().target[:2] == pytest.approx((200, 200), abs=20)
    releases = [(Qt.LeftButton, Qt.NoModifier), (Qt.MiddleButton, Qt.AltModifier)]
    for button, mods in (releases if first_released == "stroke" else releases[::-1]):
        QTest.mouseRelease(port, button, mods, view_pixel(window, 200, 200))
    after = state(doc)
    assert len(doc.history.entries()[0]) == steps + 1     # the stroke, once
    QTest.mouseMove(port, view_pixel(window, 100, 100))
    assert state(doc) == after and doc.history.stroke is None


PAIRS_3D = [(a, b) for a in ("stroke", "pan", "right pan") for b in ("stroke", "pan", "right pan")
            if GESTURES[a][0] != GESTURES[b][0]]


@pytest.mark.parametrize("first_released", ["first", "second"])
@pytest.mark.parametrize("first, second", PAIRS_3D)
def test_3d_holds_one_gesture_and_each_ends_on_its_own_button(window, app, first, second, first_released):
    """The 3D router's shape (ViewportInput: one ``_button``, a press while
    it is held finishes it, only its release ends it), checked as in 2D."""
    hub, view = window.controllers, window.terrain_view
    use(window, "Raise")
    hub.height.set("strength", 5.0)
    view.setFocus()
    signals = []
    view.stroke_started.connect(lambda *a: signals.append("started"))
    view.stroke_finished.connect(lambda: signals.append("finished"))
    at = pixel(window, 320, 320)
    QTest.mousePress(view, *GESTURES[first], at)
    QTest.mousePress(view, *GESTURES[second], pixel(window, 340, 320))
    assert view.input._button == GESTURES[second][0]
    # Only the second can be open (under Raise MMB is a smoothing stroke in 3D).
    assert signals.count("started") == signals.count("finished") + view.input._stroke
    order = (first, second) if first_released == "first" else (second, first)
    QTest.mouseRelease(view, GESTURES[order[0]][0], GESTURES[order[0]][1], at)
    if order[0] == first:
        assert view.input._button == GESTURES[second][0]
    QTest.mouseRelease(view, GESTURES[order[1]][0], GESTURES[order[1]][1], at)
    assert view.input._button is None and not view.input._stroke
    assert signals.count("started") == signals.count("finished")
    assert window.document.history.stroke is None


# every interruption of a held 2D gesture goes through the
# view's one close path. A changed stroke commits once; nothing paints after.

def start_stroke(window, app):
    """A Raise stroke held over the high spot, moved once; returns the undo
    count before it."""
    hub, view = window.controllers, window.view
    use(window, "Raise")
    hub.height.set("strength", 5.0)
    to_2d(window, app)
    steps = len(window.document.history.entries()[0])
    view.setFocus()
    QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, view_pixel(window, 520, 520))
    QTest.mouseMove(view.viewport(), view_pixel(window, 540, 520))
    assert view._drawing and window.document.history.stroke is not None
    return steps


def assert_closed_once(window, steps):
    """One undo entry for the changed stroke, nothing held, and no paint or
    pan from later buttonless moves."""
    view, doc = window.view, window.document
    assert doc.history.stroke is None
    assert len(doc.history.entries()[0]) == steps + 1
    assert view._gesture_button is None and not view._holding()
    after = (state(doc), view.horizontalScrollBar().value(), view.verticalScrollBar().value())
    for x in (300, 360, 420):
        view.mouseMoveEvent(QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(view_pixel(window, x, 300)),
                                        QPointF(), Qt.NoButton, Qt.NoButton, Qt.NoModifier))
    assert (state(doc), view.horizontalScrollBar().value(), view.verticalScrollBar().value()) == after


def test_the_palette_taking_the_release_closes_the_stroke(window, app):
    """The review's sequence: paint, Ctrl+K, release in the palette, dismiss,
    move over the map."""
    steps = start_stroke(window, app)
    window.open_palette()
    palette = window.command_palette
    QTest.mouseRelease(palette, Qt.LeftButton, Qt.NoModifier, QPoint(5, 5))
    palette.hide()
    app.processEvents()
    QTest.mouseMove(window.view.viewport(), view_pixel(window, 300, 300))
    assert_closed_once(window, steps)


def test_focus_out_closes_the_stroke(window, app):
    from PySide6.QtGui import QFocusEvent
    steps = start_stroke(window, app)
    QApplication.sendEvent(window.view, QFocusEvent(QFocusEvent.Type.FocusOut, Qt.PopupFocusReason))
    assert_closed_once(window, steps)
    QTest.mouseRelease(window.view.viewport(), Qt.LeftButton, Qt.NoModifier, view_pixel(window, 540, 520))
    assert_closed_once(window, steps)                   # the late release changes nothing


def test_window_deactivation_closes_the_stroke(window, app):
    from PySide6.QtCore import QEvent
    steps = start_stroke(window, app)
    QApplication.sendEvent(window.view, QEvent(QEvent.Type.WindowDeactivate))
    assert_closed_once(window, steps)
    QTest.mouseRelease(window.view.viewport(), Qt.LeftButton, Qt.NoModifier, view_pixel(window, 540, 520))


def test_a_buttonless_move_after_a_lost_release_closes_the_stroke(window, app):
    """The backstop: the owning button is up, its release never came."""
    view = window.view
    steps = start_stroke(window, app)
    before = state(window.document)
    view.mouseMoveEvent(QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(view_pixel(window, 600, 520)),
                                    QPointF(), Qt.NoButton, Qt.NoButton, Qt.NoModifier))
    assert state(window.document)[0] == before[0]       # the move did not paint
    assert_closed_once(window, steps)
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, view_pixel(window, 540, 520))


@pytest.mark.parametrize("gesture", ["stroke", "pan"])
def test_a_map_switch_mid_gesture_ends_it(window, app, gesture):
    import editing_helpers
    view, old = window.view, window.document
    if gesture == "stroke":
        steps = start_stroke(window, app)
    else:
        to_2d(window, app)
        QTest.mousePress(view.viewport(), Qt.MiddleButton, Qt.NoModifier, view_pixel(window, 320, 320))
        assert view._pan_position is not None and view._gesture_button == Qt.MiddleButton
    other = editing_helpers.object_map()
    window.show_document(other)
    app.processEvents()
    assert view._gesture_button is None and not view._holding()
    if gesture == "stroke":
        assert old.history.stroke is None and len(old.history.entries()[0]) == steps + 1
    before = (state(other), view.horizontalScrollBar().value(), view.verticalScrollBar().value())
    QTest.mouseMove(view.viewport(), view_pixel(window, 400, 300))
    QTest.mouseMove(view.viewport(), view_pixel(window, 200, 200))
    assert (state(other), view.horizontalScrollBar().value(), view.verticalScrollBar().value()) == before
    button = Qt.LeftButton if gesture == "stroke" else Qt.MiddleButton
    QTest.mouseRelease(view.viewport(), button, Qt.NoModifier, view_pixel(window, 200, 200))
    assert state(other) == before[0] and other.history.stroke is None


def test_a_stroke_closed_by_the_controllers_drops_its_owner(window, app):
    """The controllers end the stroke while LMB is still down (a command or
    a refusal): the view holds no gesture and no owner, and the late release
    changes nothing."""
    steps = start_stroke(window, app)
    window.controllers.end_stroke()
    assert_closed_once(window, steps)
    QTest.mouseRelease(window.view.viewport(), Qt.LeftButton, Qt.NoModifier, view_pixel(window, 540, 520))
    assert_closed_once(window, steps)
