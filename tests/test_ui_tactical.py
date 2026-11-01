"""The tactical camera preview controller (Phase 8 M11 verification criteria, Decisions 7
and 8; X11, E8, E9; Review Focus 1, 2 and 4): entering poses the game
camera at the current target, every navigation step keeps what the camera
lock allows, every end restores the pose held before entering (a foreign
move keeps the mover's), the footprint is computed once per change of
exactly its inputs, and nothing writes the map, its stored camera or a
setting."""

import hashlib
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import camera_math, tactical
from tededit.camera_math import game_pose, game_table, overhead, same_pose
from tededit.controllers.tactical import ENDED, FOREIGN, GONE, NO_STARTS, OPEN_MAP
from tededit.d3d.camera import LookThroughCamera, map_camera, normalize_yaw
from tededit.tactical import Footprint, TacticalState, tactical_camera
from editing_helpers import app, fake_3d, make_window  # noqa: F401
from gameplay_helpers import gameplay_map, record, space_gameplay_map
from test_tactical import LAND, data, xml
from test_ui_interface_switch import switch

LOOK_THROUGH = "Leave cinematic look-through to move the camera"


def base(nn, objectid, x, y):
    return record(objectid, f"Team_{nn:02d}_Base_Position_Marker", (x, y, 0.))


def spawn(nn, objectid, x, y):
    return record(objectid, f"Team_{nn:02d}_Spawn_Point_Marker", (x, y, 0.))


def sloped():
    """Heights rising along x: a pan's z must be re-sampled."""
    return np.tile((np.arange(33) * 40).astype(np.int16), (33, 1))


def land_map(*, starts=True, heights=None, path="tactical.ted"):
    objects = [base(0, 10, 200, 200), spawn(0, 11, 220, 180),
               base(1, 12, 460, 460), spawn(1, 13, 440, 470)] if starts else []
    return gameplay_map(objects, heights=heights, path=path)


def space_map(*, starts=True):
    objects = [base(0, 20, -1000, -1000), spawn(0, 21, -1100, -900),
               base(1, 22, 1000, 1000), spawn(1, 23, 1050, 900)] if starts else []
    return space_gameplay_map(objects)


def pose_key(camera):
    if camera is None:
        return None
    return tuple(np.asarray(getattr(camera, name)).tolist() for name in camera.__dataclass_fields__)


def doc_state(doc):
    return (hashlib.sha256(doc.preview_bytes).hexdigest(), tuple(doc.history.labels), doc.dirty,
            pose_key(map_camera(doc)))


def settings_keys(window):
    settings = window.settings
    return {key: settings.value(key) for key in settings.allKeys()
            if any(word in key.lower() for word in ("camera", "tactical", "pose"))}


def open_window(make_window, app, doc):
    window = make_window()
    if doc is not None:
        window.show_document(doc)
    app.processEvents()
    return window, window.controllers


def statuses(hub):
    entries = []
    for controller in hub.all():
        controller.status.connect(lambda level, text: entries.append((level, text)))
    return entries


def moved_away(hub):
    """A pose distinct from the window's opening one, so a restore is visible."""
    pose = replace(hub.camera.current(), yaw_deg=33.0, distance=640.0)
    pose.target = pose.target + np.array((40.0, -30.0, 0.0))
    hub.camera.set_pose(pose)
    return hub.camera.current()


def posed(hub, doc):
    tac = hub.tactical
    return tactical_camera(tac._state, tac.table(), doc)


@pytest.mark.parametrize("kind", ["land", "space"])
def test_enter_and_leave_restore_and_write_nothing(make_window, app, kind):
    doc = land_map() if kind == "land" else space_map()
    window, hub = open_window(make_window, app, doc)
    tac = hub.tactical
    pose = moved_away(hub)
    before, keys = doc_state(doc), settings_keys(window)
    window.view_host.show_workspace(0)
    assert hub.registry.state("tactical.preview").enabled
    hub.registry.run("tactical.preview")                         # the command toggles it on
    assert tac.active()
    expected = tactical_camera(TacticalState(float(pose.target[0]), float(pose.target[1]), pose.yaw_deg, 1.0),
                               tac.table(), doc)
    camera = hub.camera.current()
    assert same_pose(camera, expected) and same_pose(tac.camera(), expected)
    assert camera.hor_plus and camera.pitch_deg == pytest.approx(55.0 if kind == "land" else 50.0)
    assert window.view_host.current_workspace() == 1             # ruling Q3
    assert doc_state(doc) == before
    assert tac.toggle() is True and not tac.active()
    assert same_pose(hub.camera.current(), pose) and not hub.camera.current().hor_plus
    window._save_layout()
    assert doc_state(doc) == before and settings_keys(window) == keys


def test_navigation_is_locked(make_window, app):
    """Review Focus 4: the zoom clamps to 0..1, the pitch never follows a
    drag or an arrow, a pan keeps x and y and re-samples z."""
    doc = land_map(heights=sloped())
    window, hub = open_window(make_window, app, doc)
    tac = hub.tactical
    before = doc_state(doc)
    assert tac.set_preview(True)

    def check():
        assert same_pose(hub.camera.current(), posed(hub, doc)) and same_pose(tac.camera(), posed(hub, doc))

    assert tac._state.zoom == 1.0
    assert tac.zoom(1) and tac.zoom(1) and tac.zoom(1)
    assert tac._state.zoom == 0.0 and not tac.zoom(1)
    camera = hub.camera.current()
    assert camera.pitch_deg == pytest.approx(27.0) and camera.distance == pytest.approx(170.0)
    check()
    assert tac.zoom(-5) and tac._state.zoom == 1.0
    assert hub.camera.current().pitch_deg == pytest.approx(55.0)
    check()

    state = tac._state
    assert not tac.orbit(0, 40) and tac._state == state
    check()
    assert tac.orbit(40, 0)
    assert tac._state == replace(state, yaw_deg=normalize_yaw(state.yaw_deg + 40 * camera_math.ORBIT_DEG_PER_PX))
    check()

    for notches in (5, -5):                                      # pan at zoom 0, then zoom 1
        tac.zoom(notches)
        state, camera = tac._state, tac.camera()
        moved = camera_math.pan(camera, 30, -20, 800)
        assert tac.pan(30, -20, 800)
        assert (tac._state.x, tac._state.y) == pytest.approx(tuple(moved.target[:2]))
        assert (tac._state.yaw_deg, tac._state.zoom) == (state.yaw_deg, state.zoom)
        assert hub.camera.current().target[2] != pytest.approx(moved.target[2])   # z re-sampled
        check()

    state = tac._state
    assert tac.arrow("Left", True, 0.2)
    assert tac._state == replace(state, yaw_deg=tac._state.yaw_deg) and tac._state.yaw_deg != state.yaw_deg
    check()
    state = tac._state
    assert not tac.arrow("Up", True, 0.2) and tac._state == state   # Ctrl+Up would pitch: locked
    assert tac.arrow("Left", False, 0.2)
    assert (tac._state.yaw_deg, tac._state.zoom) == (state.yaw_deg, state.zoom)
    check()
    assert doc_state(doc) == before


def test_openings_in_the_preview(make_window, app):
    doc = land_map()
    window, hub = open_window(make_window, app, doc)
    tac = hub.tactical
    seen = statuses(hub)
    before, pose = doc_state(doc), hub.camera.current()
    assert tac.show_opening("team:00")
    assert tac.active() and tac._state == TacticalState(220.0, 180.0, 0.0, 1.0)
    assert same_pose(hub.camera.current(), posed(hub, doc))
    opening = tac.openings()[0]
    footprint = tac.footprint()
    text = seen[-1][1]
    assert opening.label in text and "OBSERVED (E9)" in text
    assert f"{footprint.inside:.0%} of the view inside the playable bounds" in text
    assert text.startswith(f"Opening camera, {opening.label}: distance 460, pitch 55, yaw 0 (OBSERVED (E9)); ")

    keys = [item.key for item in tac.openings()]
    assert keys == ["team:00", "team:01"]
    shown = []
    for _ in range(len(keys) + 1):
        assert tac.next_opening()
        shown.append(tac._opening)
    assert shown == ["team:01", "team:00", "team:01"]           # cycles and wraps

    state = tac._state
    assert not tac.show_opening("team:07")
    assert seen[-1] == ("warning", GONE) and tac.active() and tac._state == state
    assert doc_state(doc) == before
    assert tac.toggle() and same_pose(hub.camera.current(), pose)

    empty = land_map(starts=False, path="empty.ted")
    window.show_document(empty)
    app.processEvents()
    before, pose = doc_state(empty), hub.camera.current()
    assert not tac.next_opening()
    assert seen[-1] == ("warning", NO_STARTS) and not tac.active()
    assert doc_state(empty) == before and same_pose(hub.camera.current(), pose)


def _look_through(window, hub, app):
    hub.registry.run("cinematic.toggle_look_through")
    app.processEvents()
    assert hub.cinematics.get("look_through")


ENDS = {
    "escape": lambda w, h, a, other: h.tactical.escape(),
    "shell switch": lambda w, h, a, other: switch(w, a, "modern") == (True, ""),
    "overhead": lambda w, h, a, other: h.camera.overhead(),
    "home": lambda w, h, a, other: h.camera.home(),
    "perspective": lambda w, h, a, other: h.camera.perspective(),
    "game": lambda w, h, a, other: h.camera.game(),
    "look-through": lambda w, h, a, other: _look_through(w, h, a),
    "map switch": lambda w, h, a, other: w.show_document(other["doc"]),
    "foreign move": lambda w, h, a, other: h.camera.set_pose(other["pose"]),
}


# The reason each end reports (Decision 7): "Tactical preview ended" plus " ({reason})".
REASONS = {"shell switch": "interface switch", "look-through": "cinematic look-through",
           "map switch": "map switch", "foreign move": FOREIGN}


@pytest.mark.parametrize("case", list(ENDS))
def test_ends_table(make_window, app, case):
    """Review Focus 1: every end clears the preview and its footprint once;
    explicit ends restore the pose held before entering, a map switch
    leaves the new map's pose and a foreign move leaves the mover's."""
    doc, other_doc = land_map(), land_map(starts=False, path="other.ted")
    window, hub = open_window(make_window, app, other_doc)
    other_pose = hub.camera.current()                            # the other map's own pose
    window.show_document(doc)
    app.processEvents()
    if case == "look-through":
        hub.registry.run("cinematic.new")
    tac = hub.tactical
    saved = moved_away(hub)
    before = doc_state(doc)
    assert tac.set_preview(True)
    assert tac.footprint() is not None
    seen = statuses(hub)
    footprints, poses = [], []
    tac.footprint_changed.connect(lambda: footprints.append(True))
    hub.camera.pose_requested.connect(poses.append)
    foreign = replace(saved, yaw_deg=-70.0, distance=900.0)
    other = {"doc": other_doc, "pose": foreign}
    assert ENDS[case](window, hub, app, other) is not False
    app.processEvents()
    assert not tac.active() and tac.footprint() is None and tac.camera() is None
    assert len(footprints) == 1
    assert doc_state(doc) == before
    ended = [text for _level, text in seen if text.startswith(ENDED)]
    reason = REASONS.get(case)
    assert ended == [f"{ENDED} ({reason})" if reason else ENDED]
    final = hub.camera.current()
    if case == "map switch":
        assert same_pose(final, other_pose)
        assert not any(same_pose(pose, saved) for pose in poses)   # the old map's pose is never requested
        return
    if case == "foreign move":
        assert same_pose(final, foreign) and len(poses) == 1      # never restored
        return
    assert poses and same_pose(poses[0], saved)                  # the restore comes first
    if case == "overhead":
        assert same_pose(final, overhead(doc)) and same_pose(hub.camera._perspective_pose, saved)
    elif case == "game":
        table = game_table(window.game_data, False)
        assert same_pose(final, game_pose(saved, table)) and same_pose(hub.camera._saved, saved)
    else:
        assert same_pose(final, saved)


@pytest.mark.parametrize("kind", ["space", "land"])
def test_space_hold_is_inert_and_centre_routes(make_window, app, kind):
    """Review Focus 1: Space held while the preview is on changes nothing; a
    re-centre (the minimap, Alt+middle-click) moves the tactical target and
    keeps the preview, its yaw and its zoom."""
    doc = land_map() if kind == "land" else space_map()
    window, hub = open_window(make_window, app, doc)
    tac = hub.tactical
    assert tac.set_preview(True) and tac.zoom(1) and tac.orbit(50, 0)
    camera = hub.camera.current()
    hub.camera.hold_game(True)
    assert tac.active() and same_pose(hub.camera.current(), camera)
    hub.camera.hold_game(False)
    assert tac.active() and same_pose(hub.camera.current(), camera)
    state = tac._state
    x, y = (300.0, 250.0) if kind == "land" else (400.0, 700.0)
    assert hub.camera.centre_on(x, y)
    assert tac.active() and tac._state == replace(state, x=x, y=y)
    assert same_pose(hub.camera.current(), posed(hub, doc))
    # Outside the map: the camera's clamp (its one owner) applies first. A
    # space map's extent is centred on (0, 0): its negative half is on the map.
    far = (99999.0, -500.0)
    assert hub.camera.centre_on(*far)
    clamped = (640.0, 0.0) if kind == "land" else (doc.space_extent[0] / 2, -500.0)
    assert tac.active() and (tac._state.x, tac._state.y) == pytest.approx(clamped)
    assert same_pose(hub.camera.current(), posed(hub, doc))
    if kind == "space":
        width, height = doc.space_extent
        assert hub.camera.centre_on(-99999.0, -99999.0)
        assert tac.active() and (tac._state.x, tac._state.y) == pytest.approx((-width / 2, -height / 2))
        assert hub.camera.centre_on(-1000.0, -1200.0)
        assert (tac._state.x, tac._state.y) == pytest.approx((-1000.0, -1200.0))
        assert tac.toggle() and not tac.active()
        assert hub.camera.centre_on(-1100.0, -900.0)               # the free camera's clamp is the same one
        assert tuple(hub.camera.current().target[:2]) == pytest.approx((-1100.0, -900.0))


def test_footprint_key_is_exactly_its_inputs(make_window, app, monkeypatch):
    """Review Focus 2: the footprint is computed once per change of exactly
    its inputs and always equals view_footprint of the current key."""
    doc = land_map()
    window, hub = open_window(make_window, app, doc)
    tac = hub.tactical
    real = tactical.view_footprint
    calls = []

    def counted(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(tactical, "view_footprint", counted)
    assert tac.set_preview(True)
    assert len(calls) == 1
    tac.footprint(), tac.footprint()
    assert len(calls) == 1

    def raise_stamp():
        hub.session_controller.set("tool", "Raise")
        assert hub.strokes.begin(16, 16)
        hub.end_stroke()

    widget = window.view_host.widget_3d()

    def resize():
        widget.view_size = lambda: (1024, 400)
        tac.viewport_changed()

    def switch_game():
        window.game_data = data(xml(land={**LAND, "Distance_Max": "520.0",
                                          "Distance_Spline": "0.0 170.0, 0.3, 220.0, 1.0, 520.0"}))
        tac.game_changed()
        assert tac.table().distance_max == 520.0

    def follows_game_data():
        # The table is keyed on the host's game_data object itself (is).
        window.game_data = data(xml(land={**LAND, "Distance_Max": "480.0",
                                          "Distance_Spline": "0.0 170.0, 0.3, 220.0, 1.0, 480.0"}))
        assert tac.table().distance_max == 480.0
        tac.game_changed()

    def theme():
        session = hub.session_controller
        assert session.set("theme", "light" if session.get("theme") != "light" else "dark")
        app.processEvents()

    once = {
        "raise": raise_stamp,
        "undo": lambda: hub.session.undo("map"),
        "redo": lambda: hub.session.redo("map"),
        "bounds": lambda: doc.set_field("map.playable_max", None, (500.0, 500.0, 0.0)),
        "size": resize,
        "game": switch_game,
        "game data object": follows_game_data,
        "zoom": lambda: tac.zoom(1),
        "opening": lambda: tac.show_opening("team:00"),
        "another opening": lambda: tac.show_opening("team:01"),
    }
    for name, action in once.items():
        count, revision = len(calls), doc.revision
        action()
        app.processEvents()
        assert tac.active(), name
        shown = tac.footprint()
        tac.footprint()
        assert len(calls) == count + 1, name
        assert shown == real(tac._state, tac.table(), doc, tac._size()), name
        assert same_pose(hub.camera.current(), posed(hub, doc)), name    # the target z follows the terrain
        if name in ("raise", "undo", "redo", "bounds"):
            assert doc.revision != revision, name
    assert tac._size() == (1024, 400)
    assert tac.toggle() is True and not tac.active()
    seen = statuses(hub)
    count = len(calls)
    assert tac.show_opening("team:01")                           # entering straight into the opening
    assert len(calls) == count + 1
    assert [text for _level, text in seen if text.startswith(("Tactical preview:", "Opening camera"))]         == [text for _level, text in seen if text.startswith("Opening camera")] and len(seen) == 1
    assert tac.footprint() == real(tac._state, tac.table(), doc, tac._size()) and len(calls) == count + 1
    for name, action in {"theme": theme, "selection": lambda: hub.session.set_selection((11,))}.items():
        count = len(calls)
        action()
        app.processEvents()
        tac.footprint()
        assert len(calls) == count and tac.active(), name


def test_failed_footprint_shows_nothing_and_reports_once(make_window, app, monkeypatch):
    """A failed footprint shows nothing and reports once per (reason,
    document, table, size), not once per state: a navigation step at the
    same reason says nothing new (the EaW land spline's pitch 17 reaches the
    horizon for every step near zoom 0). Ending the preview forgets them."""
    doc = land_map()
    window, hub = open_window(make_window, app, doc)
    tac = hub.tactical
    seen = statuses(hub)
    failing, game_data = {"reason": "boom"}, window.game_data
    monkeypatch.setattr(tactical, "view_footprint", lambda *args: Footprint((), None, failing["reason"]))

    def reported(word):
        return len([entry for entry in seen if entry[0] == "warning" and word in entry[1]])

    assert tac.set_preview(True)
    assert tac.footprint().polygon == () and reported("boom") == 1
    tac.footprint()
    tac.viewport_changed()
    assert reported("boom") == 1                                 # the same key reports once
    assert tac.zoom(1) and tac.pan(30, -20, 800) and tac.orbit(40, 0) and tac.arrow("Left", False, 0.2)
    assert hub.camera.centre_on(300.0, 250.0)
    doc.set_field("map.playable_max", None, (500.0, 500.0, 0.0))  # an edit: the same document
    app.processEvents()
    assert tac.active() and tac.footprint().polygon == () and reported("boom") == 1   # new states: nothing new
    failing["reason"] = "bang"                                   # a new reason reports
    assert tac.zoom(1)
    assert tac.footprint().polygon == () and reported("bang") == 1
    failing["reason"] = "boom"
    assert tac.zoom(-1) and reported("boom") == 1                # already said at this size and table
    widget = window.view_host.widget_3d()
    widget.view_size = lambda: (1024, 400)                       # a new size reports
    tac.viewport_changed()
    assert reported("boom") == 2
    window.game_data = data(xml(land={**LAND, "Distance_Max": "520.0",
                                      "Distance_Spline": "0.0 170.0, 0.3, 220.0, 1.0, 520.0"}))
    tac.game_changed()                                           # a new table reports
    assert tac.active() and reported("boom") == 3
    assert tac.toggle() is True and tac.toggle() is True        # ending forgets: re-entered, it reports
    assert tac.footprint().polygon == () and reported("boom") == 4
    window.game_data = game_data                                 # the stand-in holds no install for a map open
    other = land_map(path="other.ted")                           # a new document reports
    window.show_document(other)
    app.processEvents()
    assert tac.set_preview(True) and reported("boom") == 5


def test_refused_preview_stays_unchecked_in_the_menu(make_window, app):
    """A refused View > Camera > Tactical preview (look-through on) leaves
    the menu entry unchecked."""
    window, hub, doc, _action, text = _look_through_on(make_window, app)
    seen = statuses(hub)
    action = window.command_actions["tactical.preview"]
    before = doc_state(doc)
    try:
        assert action.isEnabled() and not action.isChecked()
        action.trigger()
        app.processEvents()
        assert ("warning", text) in seen
        assert not hub.tactical.active() and not action.isChecked()
    finally:
        hub.camera._surface = None
    assert doc_state(doc) == before


def _no_map(make_window, app):
    window, hub = open_window(make_window, app, None)
    return window, hub, None, lambda: hub.tactical.set_preview(True), OPEN_MAP


def _look_through_on(make_window, app):
    doc = land_map()
    window, hub = open_window(make_window, app, doc)
    hub.camera._surface = SimpleNamespace(effective_camera=LookThroughCamera((0, -10, 0), (0, 0, 0)))
    return window, hub, doc, lambda: hub.tactical.set_preview(True), LOOK_THROUGH


def _unknown_key(make_window, app):
    doc = land_map()
    window, hub = open_window(make_window, app, doc)
    return window, hub, doc, lambda: hub.tactical.show_opening("team:09"), GONE


def _no_starts(make_window, app):
    doc = land_map(starts=False)
    window, hub = open_window(make_window, app, doc)
    return window, hub, doc, hub.tactical.next_opening, NO_STARTS


REFUSALS = {"no map": _no_map, "look-through on": _look_through_on,
            "unknown opening": _unknown_key, "no starts": _no_starts}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_refusals_change_nothing(make_window, app, case):
    window, hub, doc, action, text = REFUSALS[case](make_window, app)
    seen = statuses(hub)
    before = doc_state(doc) if doc is not None else None
    pose = hub.camera.current()
    try:
        assert action() is False
    finally:
        hub.camera._surface = None
    assert ("warning", text) in seen
    assert not hub.tactical.active() and hub.tactical.footprint() is None
    assert same_pose(hub.camera.current(), pose)
    if doc is not None:
        assert doc_state(doc) == before


def test_game_camera_values_follow_the_table(make_window, app):
    """Decision 2 and ruling Q1: the Game camera at the corrected
    full zoom-out, in the editor's own projection."""
    doc = land_map()
    window, hub = open_window(make_window, app, doc)
    assert hub.camera.game()
    camera = hub.camera.current()
    assert camera.pitch_deg == pytest.approx(55.0) and camera.distance == pytest.approx(460.0)
    assert not camera.hor_plus


@pytest.mark.parametrize("kind", ["land", "space"])
def test_end_reports_its_reason(make_window, app, kind):
    from tededit.d3d.camera import SPACE_FAR, SPACE_NEAR
    doc = land_map() if kind == "land" else space_map()
    window, hub = open_window(make_window, app, doc)
    seen = statuses(hub)
    tac = hub.tactical
    assert tac.set_preview(True)
    assert seen[-1][1].startswith(f"Tactical preview: {kind.capitalize()} camera at distance ")
    hub.camera.set_pose(replace(hub.camera.current(), yaw_deg=10.0))
    assert ("info", f"{ENDED} ({FOREIGN})") in seen
    camera = hub.camera.current()                                # the mover's pose, in the editor's projection
    near, far = (1.0, 60000.0) if kind == "land" else (SPACE_NEAR, SPACE_FAR)
    assert camera.yaw_deg == 10.0 and not camera.hor_plus and camera.fov_deg == 55.0
    assert (camera.near, camera.far) == (near, far)
    assert not tac.end() and not tac.escape()                    # nothing to end


def test_opening_key_is_set_when_state_changes(make_window, app):
    """The menu syncs from state_changed: entering at an opening from off
    emits it with the opening's key already set (and once)."""
    window, hub = open_window(make_window, app, land_map())
    tac = hub.tactical
    seen = []
    tac.state_changed.connect(lambda: seen.append((tac.active(), tac._opening)))
    assert tac.show_opening("team:01")
    assert seen == [(True, "team:01")]
    assert tac.next_opening()
    assert seen[-1] == (True, "team:00")
    assert tac.toggle()
    assert seen[-1] == (False, None)


# --- the fallback is said (P2), the opening forgotten on a move ---

def _missing(path):
    raise FileNotFoundError(path)


FALLBACKS = {
    "no game data": (None, " (built-in camera values: no game data)"),
    "failing read": (SimpleNamespace(read=_missing),
                     " (built-in camera values: TACTICALCAMERAS.XML: unreadable (FileNotFoundError))"),
    "from the file": (data(xml()), ""),
}


@pytest.mark.parametrize("case", list(FALLBACKS))
def test_statuses_say_built_in_camera_values(make_window, app, case):
    """Entering, choosing an opening and a game change while on: each status
    ends with tactical.built_in_note, C12's wording, when the table fell back
    to the built-in values; none does when it came from the file."""
    game_data, note = FALLBACKS[case]
    doc = land_map()
    window, hub = open_window(make_window, app, doc)
    window.game_data = game_data
    hub.tactical.game_changed()
    tac = hub.tactical
    assert tactical.built_in_note(tac.table()) == note
    before = doc_state(doc)
    seen = statuses(hub)
    assert tac.set_preview(True)
    entered = seen[-1][1]
    assert entered.startswith("Tactical preview: Land camera at distance 460, pitch 55; ")
    assert entered.endswith("of the view inside the playable bounds" + note)
    assert tac.show_opening("team:01")
    chosen = seen[-1][1]
    assert chosen.startswith("Opening camera, Team 01: spawn marker 13: distance 460")
    assert chosen.endswith("of the view inside the playable bounds" + note)
    del seen[:]
    hub.tactical.game_changed()                                  # the same game read again: a re-pose
    assert tac.active()
    assert [text for _level, text in seen] == [
        f"Tactical preview: Land camera at distance 460, pitch 55; "
        f"{tac.footprint().inside:.0%} of the view inside the playable bounds{note}"]
    assert doc_state(doc) == before
    if note:
        assert "built-in" not in tactical.built_in_note(tactical.table(data(xml()), False))


def test_game_change_while_on_says_the_new_table(make_window, app):
    """A game change while on re-poses under the new table and reports it,
    with the built-in note only while the table falls back."""
    doc = land_map()
    window, hub = open_window(make_window, app, doc)
    tac = hub.tactical
    assert tac.set_preview(True)
    seen = statuses(hub)
    window.game_data = data(xml())
    tac.game_changed()
    assert seen[-1][0] == "info" and seen[-1][1].startswith("Tactical preview: Land camera at distance 460")
    assert "built-in" not in seen[-1][1]
    window.game_data = SimpleNamespace(read=_missing)
    tac.game_changed()
    assert seen[-1][1].endswith(" (built-in camera values: TACTICALCAMERAS.XML: unreadable (FileNotFoundError))")
    assert tac.active() and same_pose(hub.camera.current(), posed(hub, doc))
    tac.end()
    del seen[:]
    tac.game_changed()                                           # off: nothing to say
    assert [text for _level, text in seen if text.startswith("Tactical preview")] == []


@pytest.mark.parametrize("move", ["pan", "orbit", "arrow", "zoom", "centre_on"])
def test_navigating_away_forgets_the_opening_and_next_continues(make_window, app, move):
    """opening() is None once navigated away from the shown opening (the
    submenu no longer checks it); Next opening camera continues from the
    last shown opening."""
    window, hub = open_window(make_window, app, land_map())
    tac = hub.tactical
    seen = []
    assert tac.show_opening("team:00") and tac.opening() == "team:00"
    tac.state_changed.connect(lambda: seen.append(tac.opening()))
    moved = {"pan": lambda: tac.pan(30, 20, 800), "orbit": lambda: tac.orbit(40, 0),
             "arrow": lambda: tac.arrow("Left", False, 0.2), "zoom": lambda: tac.zoom(1),
             "centre_on": lambda: hub.camera.centre_on(300.0, 300.0)}[move]()
    assert moved and tac.active()
    assert tac.opening() is None and seen == [None]              # the menu syncs once
    assert tac.next_opening() and tac.opening() == "team:01"     # continues from team:00
    assert tac.next_opening() and tac.opening() == "team:00"
    tac.end()
    assert tac.next_opening() and tac.opening() == "team:00"     # off: Next starts again


FAILED = Footprint(((0.0, 0.0), (10.0, 0.0), (10.0, 10.0)), None, "")


@pytest.mark.parametrize("case", ["geometry unavailable", "bounds missing", "share known"])
def test_status_tells_missing_geometry_from_missing_bounds(make_window, app, monkeypatch, case):
    """an unknown share is "no playable bounds" only when the map
    stores none; a footprint that cannot be computed on a map with bounds
    says the view footprint is unavailable, with its reason (entering and an
    opening alike)."""
    doc = land_map()
    window, hub = open_window(make_window, app, doc)
    tac = hub.tactical
    seen = statuses(hub)
    shown, expected = {
        "geometry unavailable": (Footprint((), None, "the view reaches the horizon"),
                                 "no view footprint (the view reaches the horizon)"),
        "bounds missing": (replace(FAILED, reason=tactical.NO_BOUNDS), "no playable bounds"),
        "share known": (replace(FAILED, inside=0.25), "25% of the view inside the playable bounds"),
    }[case]
    monkeypatch.setattr(tactical, "view_footprint", lambda *args: shown)
    assert tac.set_preview(True)
    assert tac.show_opening("team:00")
    infos = [text for level, text in seen if level == "info"]
    entered = [text for text in infos if text.startswith("Tactical preview:")]
    opened = [text for text in infos if text.startswith("Opening camera")]
    assert len(entered) == 1 and len(opened) == 1
    for text in entered + opened:
        assert text.split("; ", 1)[1].startswith(expected), text   # the built-in note may follow
        if case != "bounds missing":
            assert "no playable bounds" not in text, text


def test_openings_follow_the_faction_list(make_window, app):
    """G2: the preview reads the one opening owner with the loaded faction
    list; a catalogue change re-reads it, and a team whose only spawn
    marker is not Neutral opens at the map camera. Nothing is written."""
    from gameplay_helpers import FACTIONS, catalogue
    doc = gameplay_map([base(0, 10, 200, 200), record(11, "Team_00_Spawn_Point_Marker", (220., 180., 0.), owner=0)],
                       camera=(300., 310., 0.), camera_yaw=70.)
    window, hub = open_window(make_window, app, doc)
    tac = hub.tactical
    before = doc_state(doc)
    [opening] = tac.openings()
    assert opening.anchor_role == "spawn"            # no faction list yet: the owner is not judged (R1)
    window.template_provider.xml = catalogue()
    window._refresh_templates()
    app.processEvents()
    assert tac._factions() == tuple(FACTIONS)
    [opening] = tac.openings()
    assert (opening.anchor_role, opening.confidence) == ("camera", "OBSERVED (E2 a) when the spawn markers are owned by another faction than the team's player; THEORY for its own faction")
    seen = statuses(hub)
    assert tac.show_opening("team:00")
    assert (tac._state.x, tac._state.y, tac._state.yaw_deg, tac._state.zoom) == pytest.approx((300., 310., 0., 1.))
    assert seen[-1][1].startswith("Opening camera, Team 00: map camera (no Neutral spawn marker): distance 460, "
                                  "pitch 55, yaw 0 (OBSERVED (E2 a) when the spawn markers are owned by another faction than the team's player; THEORY for its own faction); ")
    assert tac.toggle()
    assert doc_state(doc) == before
