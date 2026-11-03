"""Arrival guide lines on space maps (Phase 8 M9, Decision 3; X9, E10).

One straight line from each spawn or entry point (the marker report's
SPAWN rows) to the playable centre, and the asteroid objects it crosses:
impassable by the XML flag (blocking) or an asteroid field (damaging). The
hazard kind is `space_props.hazard`'s, read per type through
`gameplay.TypeTable.space`; the rows are the one classifier's. In game (E10,
FoC space, the design notes): a Nebulon-B and a corvette
ordered straight through an `Asteroid Huge` went round it, 295 to 400 from
its centre (outside its 280 `Space_Obstacle_Radius`), at z 0, -140 and -1140,
so rocks block at those depths (OBSERVED in FoC; other depths untested); a
`Fake Asteroid Field Large_NonPassable` at z 0 was skirted the same way. An
asteroid field does not block (a corvette crossed one), but a ship with
`ASTEROID_FIELD_DAMAGE` (the Nebulon-B) lost shield and hull only while moving
inside one, none while sitting still, and was routed round it (OBSERVED in FoC
for the Nebulon-B). The texts say so, and say "in FoC" because the warnings
also run on EaW maps.

`marker_report` computes the guides on space, so they share its cache key.
Qt-free (P7-D9).
"""
from dataclasses import dataclass
import math

import numpy as np

CIRCLE_SEGMENTS = 64
BLOCKING, DAMAGING, UNKNOWN = "blocking", "damaging", "unknown"
# The line and circle colours (2D "#rrggbb"; the 3D views use the same RGB).
# "unknown" is a line with no flagged cross on a map where some objects'
# flags are unknown: never shown clear (Review Focus 4).
COLOURS = {"clear": "#60c0ff", DAMAGING: "#ffb000", BLOCKING: "#ff4040", UNKNOWN: "#a0a0a0"}


@dataclass(frozen=True)
class Hazard:
    objectid: int
    name: str
    x: float
    y: float
    radius: float
    kind: str          # "blocking" or "damaging"


@dataclass(frozen=True)
class Guide:
    objectid: int
    start: tuple
    end: tuple
    blocking: tuple = ()
    damaging: tuple = ()

    @property
    def state(self):
        """"blocking" with any blocking cross, "damaging" with a damaging
        cross only, else "clear": the line's colour key."""
        return BLOCKING if self.blocking else DAMAGING if self.damaging else "clear"


@dataclass(frozen=True, eq=False)
class ArrivalOverlay:
    """What the views draw; equal by identity, like BalanceOverlay."""
    guides: tuple
    crossed: tuple     # the Hazards any guide crosses, in object order
    unknown: int = 0   # the report's hazards_unknown

    def state_of(self, guide):
        """The one colour key of a drawn guide (2D and 3D): its own state,
        except that a line crossing nothing flagged is "unknown", not
        "clear", while some objects' flags are unknown."""
        state = guide.state
        return UNKNOWN if state == "clear" and self.unknown else state


def centre_of(bounds, extent=None):
    """The playable rectangle's centre, else the space extent's, (0, 0)."""
    if bounds is not None:
        (x0, y0), (x1, y1) = bounds
        return ((float(x0) + float(x1)) / 2, (float(y0) + float(y1)) / 2)
    return (0.0, 0.0)       # the space extent is centred on the origin


def crosses(start, end, x, y, r):
    """Whether the circle (x, y, r) touches the segment start-end: the
    point-to-segment distance is at most r. A zero-length segment uses the
    point's own distance."""
    ax, ay = float(start[0]), float(start[1])
    dx, dy = float(end[0]) - ax, float(end[1]) - ay
    length = dx * dx + dy * dy
    t = 0.0 if length == 0 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / length))
    return math.hypot(ax + t * dx - x, ay + t * dy - y) <= r


def guides(rows, hazards, centre):
    """One Guide per SPAWN row of ``rows``, in row order, from its position
    to ``centre``, with the ids of the hazards it crosses by kind."""
    from .gameplay import Kind
    end = (float(centre[0]), float(centre[1]))
    found = []
    for row in rows:
        if row.kind is not Kind.SPAWN:
            continue
        start = (float(row.position[0]), float(row.position[1]))
        hit = [h for h in hazards if crosses(start, end, h.x, h.y, h.radius)]
        found.append(Guide(row.objectid, start, end, tuple(h.objectid for h in hit if h.kind == BLOCKING),
                           tuple(h.objectid for h in hit if h.kind == DAMAGING)))
    return tuple(found)


def overlay(report):
    """The ArrivalOverlay of a marker report, None without guides."""
    found = getattr(report, "guides", ())
    if not found:
        return None
    ids = {oid for guide in found for oid in (*guide.blocking, *guide.damaging)}
    return ArrivalOverlay(tuple(found), tuple(h for h in getattr(report, "hazards", ()) if h.objectid in ids),
                          getattr(report, "hazards_unknown", 0))


def circle(hazard, segments=CIRCLE_SEGMENTS):
    """The closed outline of a hazard's radius: ``segments`` + 1 world (x, y)
    points, the last equal to the first."""
    angles = np.linspace(0.0, 2 * np.pi, segments + 1)
    points = np.c_[hazard.x + hazard.radius * np.cos(angles), hazard.y + hazard.radius * np.sin(angles)]
    points[-1] = points[0]
    return points
