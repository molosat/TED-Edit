"""Arrival guide lines (Phase 8 M9 verification criteria, Decision 3): the segment test,
the guides from the SPAWN rows and the playable centre. Qt-free."""
import pytest

from tededit import gameplay, space_guides
from tededit.gameplay import Kind, Row
from tededit.space_guides import Guide, Hazard


@pytest.mark.parametrize("start, end, circle, expected", [
    ((0, 0), (1000, 0), (500, 100, 100), True),       # tangent
    ((0, 0), (1000, 0), (500, 100, 99), False),
    ((0, 0), (1000, 0), (1100, 0, 50), False),        # beyond the end
    ((0, 0), (1000, 0), (-30, 0, 40), True),          # contains the start
    ((0, 0), (0, 0), (30, 0, 40), True),              # zero length: the point's distance
    ((0, 0), (0, 0), (50, 0, 40), False),
])
def test_crosses_table(start, end, circle, expected):
    assert space_guides.crosses(start, end, *circle) is expected


def test_guides_only_from_spawn_rows():
    def row(oid, kind, x, y):
        return Row(oid, kind, f"type{oid}", None, None, (float(x), float(y), 0.0))
    rows = [row(1, Kind.START, -1500, 0), row(2, Kind.SPAWN, -1800, 0), row(3, Kind.DEFENDER, 0, 1500),
            row(4, Kind.SLOT, 0, -1500), row(5, Kind.MINING, 100, 100), row(6, Kind.TEAM, 200, 0),
            row(7, Kind.PAD, 300, 0), row(8, Kind.CAPTURE, 400, 0), row(9, Kind.SPAWN, 0, 1800)]
    assert {r.kind for r in rows} == set(gameplay.SPACE_KINDS)
    hazards = (Hazard(20, "Asteroid Huge", -900, 0, 280, "blocking"),
               Hazard(21, "Asteroid Field Large", -300, 0, 700, "damaging"),
               Hazard(22, "Asteroid Small", 0, 900, 30, "blocking"),
               Hazard(23, "Asteroid Small", 2000, 2000, 30, "blocking"))
    centre = (0.0, 0.0)
    found = space_guides.guides(rows, hazards, centre)
    assert found == (Guide(2, (-1800.0, 0.0), centre, (20,), (21,)),
                     Guide(9, (0.0, 1800.0), centre, (22,), (21,)))
    assert [g.state for g in found] == ["blocking", "blocking"]
    assert space_guides.guides(rows[:1], hazards, centre) == ()
    clear = space_guides.guides([row(2, Kind.SPAWN, 1800, 1800)], hazards[:1], centre)
    assert clear[0].state == "clear" and clear[0].blocking == clear[0].damaging == ()


def test_centre_of():
    assert space_guides.centre_of(((-1000., -500.), (3000., 1500.)), (5000., 5000.)) == (1000., 500.)
    assert space_guides.centre_of(None, (5000., 5000.)) == (0., 0.)
    assert space_guides.centre_of(None, None) == (0., 0.)


def test_overlay_and_circle():
    assert space_guides.overlay(gameplay.MarkerReport((), {}, None, 0, ())) is None
    hazards = (Hazard(20, "Asteroid Huge", -900, 0, 280, "blocking"),
               Hazard(23, "Asteroid Small", 2000, 2000, 30, "blocking"))
    guide = Guide(2, (-1800.0, 0.0), (0.0, 0.0), (20,), ())
    report = gameplay.MarkerReport((), {}, None, 0, (), kind="space", guides=(guide,), hazards=hazards)
    overlay = space_guides.overlay(report)
    assert overlay.guides == (guide,) and overlay.crossed == hazards[:1]
    assert overlay != space_guides.overlay(report)          # equal by identity only
    points = space_guides.circle(hazards[0])
    assert len(points) == space_guides.CIRCLE_SEGMENTS + 1 and tuple(points[0]) == tuple(points[-1])
    assert abs(points[16][0] - -900) < 1e-6 and abs(points[16][1] - 280) < 1e-6
