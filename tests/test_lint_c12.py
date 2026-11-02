"""Check map rule C12 (Phase 8 X11, Decision 10): a start whose opening view
lies less than half inside the playable bounds, measured on the one
footprint (tactical.view_footprint at CHECK_SIZE) under the game camera
table of the map's kind; silent without starts, skipped with its reason
without bounds or a footprint, and stale after a game switch."""
import json
import time
from types import SimpleNamespace

import pytest

from editing_helpers import app, fake_3d, make_window  # noqa: F401
from gameplay_helpers import gameplay_map, provider_for, record, space_gameplay_map
from tededit import cli, headless, lint, tactical
from tededit.tactical import (CHECK_SIZE, LAND_BUILTIN, MIN_INSIDE, SPACE_BUILTIN, Footprint, distance_at, openings,
                              pitch_at, view_footprint)
from tededit.templates import TemplateProvider
from test_tactical import LAND, data, xml

WIDE = ((0., 0.), (2000., 2000.))
THEORY_BASE = "THEORY (E9: no spawn marker and no stored map camera, base marker used)"
NO_UNITS = "the team gets no starting units"


def base(nn, objectid, x, y, **kw):
    return record(objectid, f"Team_{nn:02d}_Base_Position_Marker", (x, y, 0.), **kw)


def spawn(nn, objectid, x, y, **kw):
    return record(objectid, f"Team_{nn:02d}_Spawn_Point_Marker", (x, y, 0.), **kw)


def c12(document, table=None):
    return lint.check_map(document, None, rules=("C12",), tactical_table=table)


def views(found):
    """C12's view findings, without the no-starting-units notes (G2)."""
    return tuple(f for f in found if NO_UNITS not in f.message)


def far_table(distance=700.):
    """A TACTICALCAMERAS.XML land table zoomed further out than the shipped one."""
    return data(xml(dict(LAND, Distance_Max=f"{distance:.1f}",
                         Distance_Spline=f"0.0 170.0, 0.3, 220.0, 1.0, {distance:.1f}")))


# (make, objects, flagged: {anchor: share is below half}) over land and space.
CASES = {
    "land middle": (lambda o: gameplay_map(o, bounds=WIDE), [base(0, 10, 1000, 1000), spawn(0, 11, 1000, 1000)],
                    {11: False}),
    "land corner": (lambda o: gameplay_map(o, bounds=WIDE), [base(0, 10, 1900, 1900), spawn(0, 11, 1900, 1900)],
                    {11: True}),
    "land base fallback": (lambda o: gameplay_map(o, bounds=WIDE), [base(0, 10, 100, 1900)], {10: True}),
    "space middle": (space_gameplay_map, [base(0, 10, 0, 0), spawn(0, 11, 0, 0)], {11: False}),
    "space corner": (space_gameplay_map, [base(0, 10, -1900, -1900), spawn(0, 11, -1900, -1900)], {11: True}),
    # The view straddles the bounds' right edge at its axis: exactly half.
    "space exactly half": (lambda o: space_gameplay_map(o, bounds=((-2000., -2000.), (0., 2000.))),
                           [base(0, 10, 0, 0)], {10: False}),
    "two starts, one flagged": (lambda o: gameplay_map(o, bounds=WIDE),
                                [base(0, 10, 1000, 1000), base(1, 20, 1900, 1900), spawn(1, 21, 1900, 1900)],
                                {10: False, 21: True}),
}


@pytest.mark.parametrize("case", CASES)
def test_flags_below_half(case):
    """Review Focus 5: the share is the footprint's, the rule is "less than
    half", the finding names the start, the share, the view and the camera."""
    make, objects, expected = CASES[case]
    document = make(objects)
    table = SPACE_BUILTIN if document.kind == "space" else LAND_BUILTIN
    found = views(c12(document))
    by_anchor = {}
    for op in openings(document, table):
        fp = view_footprint(op.state, table, document, CHECK_SIZE)
        by_anchor[op.anchor_objectid] = (op, fp)
        assert (fp.inside < MIN_INSIDE) == expected[op.anchor_objectid]
    assert set(by_anchor) == set(expected)
    if case == "space exactly half":
        assert by_anchor[10][1].inside == 0.5
    flagged = [anchor for anchor, below in expected.items() if below]
    assert [f.objectids for f in found] == [(anchor,) for anchor in flagged]
    for finding, anchor in zip(found, flagged):
        op, fp = by_anchor[anchor]
        assert finding.rule == "C12" and finding.severity == "warning" and not finding.skipped
        assert finding.confidence == op.confidence
        assert finding.position == (op.state.x, op.state.y)
        d, p = distance_at(table, op.state.zoom), pitch_at(table, op.state.zoom)
        assert finding.message.startswith(
            f"{op.label}: only {fp.inside:.0%} of the opening view lies inside the playable bounds "
            f"(a 16:9 view at distance {d:.0f}, pitch {p:.0f})")
    if case == "land corner":
        assert found[0].message.startswith("Team 00: spawn marker 11: only 34% of the opening view")
        assert "(a 16:9 view at distance 460, pitch 55)" in found[0].message
    if case == "land base fallback":
        assert found[0].confidence == THEORY_BASE
    if case == "space corner":
        assert "(a 16:9 view at distance 1900, pitch 50)" in found[0].message


def test_silent_and_skips(monkeypatch):
    """Review Focus 5: no starts says nothing (C5 reports them); no bounds,
    unreadable bounds and a footprint that cannot be computed each say why,
    and the other starts are still judged."""
    assert c12(gameplay_map([record(5, "Prop_Rock", (5., 5., 0.))], bounds=WIDE)) == ()
    assert c12(space_gameplay_map([])) == ()
    assert c12(gameplay_map([record(5, "Prop_Rock", (5., 5., 0.))], bounds=None)) == ()   # before the bounds

    found = c12(gameplay_map([base(0, 10, 100, 100)], bounds=None))
    assert [(f.severity, f.message, f.unreadable) for f in found] == [
        ("info", "Team 00 has no spawn marker: the team gets no starting units (OBSERVED, E9 a, E2 a)", False),
        ("info", "Skipped: the map stores no playable bounds", False)]

    unreadable = gameplay_map([base(0, 10, 100, 100)], bounds=WIDE)

    def refuse():
        raise ValueError("corner chunk truncated")

    monkeypatch.setattr(unreadable, "playable_bounds", refuse)
    found = views(c12(unreadable))
    assert len(found) == 1 and found[0].unreadable and found[0].severity == "info"
    assert found[0].message.startswith("Skipped: the playable bounds are unreadable (")
    assert "corner chunk truncated" in found[0].message

    document = gameplay_map([base(0, 10, 1900, 1900), base(1, 20, 1850, 1850)], bounds=WIDE)
    real = tactical.view_footprint

    def failing(state, table, doc, size):
        if (state.x, state.y) == (1900., 1900.):
            return Footprint((), None, "the view reaches the horizon")
        return real(state, table, doc, size)

    monkeypatch.setattr(tactical, "view_footprint", failing)
    found = views(c12(document))
    assert [(f.severity, f.objectids) for f in found] == [("info", (10,)), ("warning", (20,))]
    assert found[0].message == ("Skipped: Team 00's opening view could not be computed "
                                "(the view reaches the horizon) (built-in camera values: no game data)")
    assert found[0].skipped and found[1].message.startswith("Team 01: base marker 20 (THEORY): only ")


def test_built_in_values_are_said(monkeypatch):
    """Review Focus 5: with no game data every opening's message (the
    warning and the "could not be computed" info) says the camera values
    are the built-in ones and why; with a table read from a file none does."""
    land = gameplay_map([base(0, 10, 1900, 1900), base(1, 20, 100, 1900), base(2, 30, 1850, 1850)], bounds=WIDE)
    space = space_gameplay_map([base(0, 10, -1900, -1900)])
    real = tactical.view_footprint

    def failing(state, table, doc, size):
        if (state.x, state.y) == (1850., 1850.):
            return Footprint((), None, "the view reaches the horizon")
        return real(state, table, doc, size)

    monkeypatch.setattr(tactical, "view_footprint", failing)
    for document in (land, space):
        found = views(c12(document))
        assert found and all(f.message.endswith("(built-in camera values: no game data)") for f in found)
    assert [f.severity for f in views(c12(land))] == ["warning", "warning", "info"]
    unreadable_file = tactical.table(data(b"not xml"), False)
    found = views(c12(land, unreadable_file))
    assert [f.severity for f in found] == ["warning", "warning", "info"]
    assert all(f.message.endswith("(built-in camera values: TACTICALCAMERAS.XML: not XML)") for f in found)
    from_file = tactical.table(data(xml()), False)
    assert from_file.source == "TACTICALCAMERAS.XML"
    found = views(c12(land, from_file))
    assert [f.severity for f in found] == ["warning", "warning", "info"]
    assert not any("built-in" in f.message for f in found)
    assert all(f.message.endswith("(a 16:9 view at distance 460, pitch 55)") for f in found[:2])
    assert found[2].message == ("Skipped: Team 02's opening view could not be computed "
                                "(the view reaches the horizon)")


def test_game_switch_makes_findings_stale(make_window, app, monkeypatch):
    """Review Focus 5: a game switch makes the shown findings stale (the
    camera table is one of Check map's inputs); a rerun uses the new table."""
    from test_ui_check import open_check, run_check
    window = make_window()
    open_check(window, app, gameplay_map([base(0, 10, 1900, 1900), base(1, 20, 100, 100)], bounds=WIDE), "legacy")
    controller = window.controllers.gameplay
    findings = run_check(window)
    before = [f for f in views(findings) if f.rule == "C12"]
    assert before and all("distance 460" in f.message and "built-in" in f.message for f in before)
    assert not controller.check_stale
    # The stand-in game data holds no install to read obstacle footprints from.
    monkeypatch.setattr(window, "ensure_occupancy", lambda: True)
    window.game_data = far_table()
    window.controllers.tactical.game_changed()
    assert controller.check_stale
    after = [f for f in views(run_check(window)) if f.rule == "C12"]
    assert not controller.check_stale
    assert after and all("distance 700" in f.message and "built-in" not in f.message for f in after)
    # The table is compared by value: an equal table read again is no change.
    window.game_data = far_table()
    window.controllers.tactical.game_changed()
    inputs = controller._check_inputs()
    assert inputs.values == controller._check_inputs_shown.values


def test_table_is_a_check_input(make_window, app, monkeypatch):
    """The table itself is in Check map's inputs: a new table under the same
    game data object makes the findings stale."""
    from test_ui_check import open_check, run_check
    window = make_window()
    open_check(window, app, gameplay_map([base(0, 10, 1900, 1900)], bounds=WIDE), "legacy")
    controller = window.controllers.gameplay
    run_check(window)
    assert not controller.check_stale
    real = tactical.table
    monkeypatch.setattr(tactical, "table", lambda gamedata, space: real(far_table(), space))
    window.controllers.tactical._table = None
    controller.inputs_changed()
    assert controller.check_stale


def test_cli_includes_c12(tmp_path, capsys, monkeypatch):
    """Review Focus 5: ``lint`` runs C12 last in RULES, its table from --game."""
    assert lint.RULES[-1] == "C12" and lint.TITLES["C12"] == "Opening camera"
    assert lint.CONFIDENCE["C12"] == "OBSERVED (E8, E9)"
    assert lint.RULE_INPUTS["C12"] == ("frame", "objects", "height")
    path = tmp_path / "corner.ted"
    path.write_bytes(gameplay_map([base(0, 10, 1900, 1900), spawn(0, 11, 1900, 1900)], bounds=WIDE).preview_bytes)
    code = cli.main(["lint", str(path), "--json"])
    out = json.loads(capsys.readouterr().out)
    rows = [f for f in out["findings"] if f["rule"] == "C12"]
    assert code == 0 and len(rows) == 1
    assert rows[0]["severity"] == "warning" and rows[0]["title"] == "Opening camera"
    assert rows[0]["confidence"] == "OBSERVED (E9)" and rows[0]["objectids"] == [11]
    assert rows[0]["message"].endswith("(built-in camera values: no game data)")
    # --game: the table comes from the game data _game loads.
    game = SimpleNamespace(data=far_table(), names={}, catalogue=None, mod=None)
    monkeypatch.setattr(cli, "_game", lambda args: game)
    monkeypatch.setattr(headless, "attach_game", lambda document, g: None)
    monkeypatch.setattr(headless, "provider_for", lambda document, g: TemplateProvider(document))
    cli.main(["lint", str(path), "--json", "--game", str(tmp_path)])
    rows = [f for f in json.loads(capsys.readouterr().out)["findings"] if f["rule"] == "C12"]
    assert len(rows) == 1 and "distance 700" in rows[0]["message"] and "built-in" not in rows[0]["message"]


def test_rule_cost_guard_offscreen():
    """C12 over 8 starts on a 513 x 513 map stays within 50 ms of this
    thread's CPU time (the mean of 5 runs: CPU time, not wall, so a loaded
    ``-n 4`` machine does not flake it; the mean, since Windows counts thread
    time in clock ticks). An offscreen guard only: the native test is the gate."""
    objects = []
    for team in range(8):
        x, y = 300. + team * 1200., 10240. - 100.       # each by the far edge: every start is flagged
        objects += [base(team, 100 + team * 10, x, y), spawn(team, 101 + team * 10, x + 20, y + 20)]
    document = gameplay_map(objects, size=513, bounds=((0., 0.), (10240., 10240.)))
    assert len(openings(document, LAND_BUILTIN)) == 8
    runs, spent = 5, 0.0
    for _ in range(runs):
        ctx = lint.Context(document, None)
        start = time.thread_time()
        found = lint.run_rule(ctx, "C12")
        spent += time.thread_time() - start
        assert len(found) == 8 and all(f.severity == "warning" for f in found)
    assert spent / runs * 1000 <= 50, spent / runs * 1000


def test_no_starting_units_note():
    """G2 (ruling, 2026-11-01): a team start with no usable spawn
    marker gets C12's info note, OBSERVED (E9 a, E2 a); its opening is at
    the map's stored camera, and both findings select the base marker."""
    camera = (1000., 1000., 0.)
    document = gameplay_map([base(0, 10, 300, 300), base(1, 20, 1900, 1900)], bounds=WIDE, camera=camera)
    found = c12(document)
    assert [(f.severity, f.objectids, f.confidence, f.message, f.position) for f in found] == [
        ("info", (10,), "OBSERVED (E9 a, E2 a)",
         "Team 00 has no spawn marker: the team gets no starting units (OBSERVED, E9 a, E2 a)", (1000., 1000.)),
        ("info", (20,), "OBSERVED (E9 a, E2 a)",
         "Team 01 has no spawn marker: the team gets no starting units (OBSERVED, E9 a, E2 a)", (1000., 1000.))]
    # A non-Neutral spawn marker counts as none once the faction list is known (E2 a).
    owned = gameplay_map([base(0, 10, 300, 300), spawn(0, 11, 1900, 1900, owner=0)], bounds=WIDE, camera=camera)
    found = lint.check_map(owned, provider_for(owned), rules=("C12",))
    assert [(f.severity, f.objectids) for f in found] == [("info", (10,))]
    assert found[0].message.startswith("Team 00 has no Neutral spawn marker")
    # Without the faction list the owner is not judged: the corner spawn marker anchors and is flagged.
    assert [(f.severity, f.objectids) for f in c12(owned)] == [("warning", (11,))]
    # A view at the map camera that is mostly outside is flagged on the base marker.
    corner = gameplay_map([base(0, 10, 300, 300)], bounds=WIDE, camera=(1990., 1990., 0.))
    note, view = c12(corner)
    assert note.severity == "info" and view.severity == "warning" and view.objectids == (10,)
    assert view.message.startswith("Team 00: map camera (no spawn marker): only ")
    assert view.confidence == "OBSERVED (E9 a, E2 a)"
