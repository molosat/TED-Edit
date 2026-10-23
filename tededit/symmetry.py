"""Mirror images, headings and Team_NN renumbering (Phase 7 W4, Decisions 10-11).

The mirror axis is the grid centre (cx, cy) = ((width-1)·10, (height-1)·10),
where every per-vertex plane maps exactly onto itself: vertex ix maps to
width-1-ix, iy to height-1-iy, and on a square map the diagonal swaps them.
Headings follow §0: 0 faces +y, counter-clockwise positive (90 faces -x).
"""

from dataclasses import dataclass

import numpy as np

MODES = ("Off", "X", "Y", "Diagonal", "180°", "4-way")
DIAGONAL_REASON = "Diagonal mirror needs a square map"
GRID_REASON = "Mirror needs a map with a terrain grid"
CELL = 20.0
# More than one vertex off the grid centre: the bounds are not symmetric.
BOUNDS_TOLERANCE = CELL
MAX_TEAMS = 8

# The rule of each image, in image order (index 1, 2, 3).
RULES = {"X": ("X",), "Y": ("Y",), "Diagonal": ("Diagonal",), "180°": ("180°",),
         "4-way": ("X", "Y", "180°")}


def rules(mode):
    """The image rules of ``mode`` in image order; () for Off."""
    if mode not in MODES:
        raise ValueError(f"unknown mirror mode {mode!r}")
    return RULES.get(mode, ())


def image_count(mode):
    return len(rules(mode))


def centre(width, height):
    return (width - 1) * CELL / 2, (height - 1) * CELL / 2


def available(mode, width, height):
    """(usable, reason): Diagonal needs a square map; every mode a grid."""
    if mode not in MODES:
        return False, f"Unknown mirror mode {mode}"
    if mode == "Off":
        return True, ""
    if not width or not height or width < 2 or height < 2:
        return False, GRID_REASON
    if mode == "Diagonal" and width != height:
        return False, DIAGONAL_REASON
    return True, ""


def map_point(rule, x, y, width, height):
    cx, cy = centre(width, height)
    if rule == "X":
        return 2 * cx - x, y
    if rule == "Y":
        return x, 2 * cy - y
    if rule == "Diagonal":
        return y - cy + cx, x - cx + cy
    if rule == "180°":
        return 2 * cx - x, 2 * cy - y
    raise ValueError(f"unknown mirror rule {rule!r}")


def on_grid(x, y, width, height):
    return 0.0 <= x <= (width - 1) * CELL and 0.0 <= y <= (height - 1) * CELL


def position_key(x, y):
    """The key live mirror compares positions by: an image on a position
    the gesture already places is skipped (6 decimals of a world unit)."""
    return round(float(x), 6), round(float(y), 6)


def images(mode, x, y, width, height):
    """((x', y', image_index), ...) of the point's mirrored images, the
    identity excluded; an image off the grid is dropped. Index k (1-based)
    names the rule ``rules(mode)[k-1]``."""
    result = []
    for k, rule in enumerate(rules(mode), 1):
        mx, my = map_point(rule, float(x), float(y), width, height)
        if on_grid(mx, my, width, height):
            result.append((mx, my, k))
    return tuple(result)


def image_points(mode, points, width, height):
    """Every image of a polyline, all its points mapped (no dropping): the
    outline of a mirrored shape, which the grid clips when it writes."""
    return tuple(tuple(map_point(rule, float(x), float(y), width, height) for x, y in points)
                 for rule in rules(mode))


def mirror_heading(mode, image_index, h):
    """The heading of image ``image_index`` of an object facing ``h``:
    X -> 360-h, Y -> 180-h, Diagonal -> 270-h, 180° -> h+180, mod 360."""
    rule = rules(mode)[image_index - 1]
    value = {"X": 360.0 - h, "Y": 180.0 - h, "Diagonal": 270.0 - h, "180°": h + 180.0}[rule]
    return value % 360.0


def axes(mode, width, height):
    """The mirror axes as world segments ((x0, y0), (x1, y1)) across the grid."""
    xmax, ymax = (width - 1) * CELL, (height - 1) * CELL
    cx, cy = centre(width, height)
    vertical, horizontal = ((cx, 0.0), (cx, ymax)), ((0.0, cy), (xmax, cy))
    return {"Off": (), "X": (vertical,), "Y": (horizontal,), "Diagonal": (((0.0, 0.0), (xmax, ymax)),),
            "180°": (vertical, horizontal), "4-way": (vertical, horizontal)}[mode]


def bounds_offset(bounds, width, height, mode="4-way"):
    """How far (world units) the playable bounds ``((x0, y0), (x1, y1))`` are
    from mirroring onto themselves under ``mode``: half the largest corner
    difference between the rectangle and its image (for X, the distance of
    the bounds' x centre from cx). Above BOUNDS_TOLERANCE they are not
    symmetric."""
    if bounds is None or mode == "Off":
        return 0.0
    (x0, y0), (x1, y1) = bounds
    cx, cy = centre(width, height)
    offset = 0.0
    for rule in rules(mode):
        if rule in ("X", "180°"):
            offset = max(offset, abs((x0 + x1) / 2 - cx))
        if rule in ("Y", "180°"):
            offset = max(offset, abs((y0 + y1) / 2 - cy))
        if rule == "Diagonal":
            offset = max(offset, abs(x0 - y0) / 2, abs(x1 - y1) / 2)
    return float(offset)


def bounds_symmetric(bounds, width, height, mode="4-way"):
    return bounds_offset(bounds, width, height, mode) <= BOUNDS_TOLERANCE


def bounds_axes(mode, bounds, width, height):
    """The playable bounds' own centre lines (world segments) when they are
    not symmetric about the grid centre under ``mode``, else ()."""
    if bounds is None or mode == "Off" or bounds_symmetric(bounds, width, height, mode):
        return ()
    (x0, y0), (x1, y1) = (tuple(map(float, corner)) for corner in bounds)
    bx, by = (x0 + x1) / 2, (y0 + y1) / 2
    lines = []
    for rule in rules(mode):
        if rule in ("X", "180°"):
            lines.append(((bx, y0), (bx, y1)))
        if rule in ("Y", "180°"):
            lines.append(((x0, by), (x1, by)))
        if rule == "Diagonal":
            d = min(x1 - x0, y1 - y0) / 2
            lines.append(((bx - d, by - d), (bx + d, by + d)))
    return tuple(dict.fromkeys(lines))


@dataclass(frozen=True)
class MirrorOverlay:
    """Live mirror as the views draw it (view state, equal by value): the
    mode, the grid size, the axes and, when the playable bounds are not
    symmetric about them, the bounds' own centre lines."""
    mode: str
    width: int
    height: int
    axes: tuple = ()
    bounds_axes: tuple = ()

    def images(self, x, y):
        return images(self.mode, x, y, self.width, self.height)


def overlay(mode, width, height, bounds=None):
    """The MirrorOverlay of ``mode`` on a ``width`` x ``height`` grid, or None
    when the mirror is off or unavailable there."""
    if mode == "Off" or not available(mode, width, height)[0]:
        return None
    return MirrorOverlay(mode, int(width), int(height), axes(mode, width, height),
                         bounds_axes(mode, bounds, width, height))


# -- grid windows --------------------------------------------------------------

def vertex_map(rule, rows, cols, width, height):
    """The image of a window (rows, cols slices) and how to remap an array
    of its shape: (rows', cols', transform)."""
    r0, r1, c0, c1 = rows.start, rows.stop, cols.start, cols.stop
    if rule == "X":
        return rows, slice(width - c1, width - c0), lambda a: a[:, ::-1]
    if rule == "Y":
        return slice(height - r1, height - r0), cols, lambda a: a[::-1, :]
    if rule == "180°":
        return slice(height - r1, height - r0), slice(width - c1, width - c0), lambda a: a[::-1, ::-1]
    if rule == "Diagonal":
        return cols, rows, lambda a: a.T
    raise ValueError(f"unknown mirror rule {rule!r}")


def mirrored_windows(mode, rows, cols, arrays, width, height):
    """The window and each image: ((rows, cols, arrays), ...), the identity
    first, every array of a window remapped exactly (vertex for vertex)."""
    result = [(rows, cols, tuple(arrays))]
    for rule in rules(mode):
        r, c, transform = vertex_map(rule, rows, cols, width, height)
        result.append((r, c, tuple(transform(np.asarray(a)) for a in arrays)))
    return tuple(result)


def union(windows):
    """The bounding rows and cols slices of several (rows, cols, ...) windows."""
    rows = slice(min(w[0].start for w in windows), max(w[0].stop for w in windows))
    cols = slice(min(w[1].start for w in windows), max(w[1].stop for w in windows))
    return rows, cols


# -- Team_NN renumbering ---------------------------------------------------------

def team_renumber(source_teams, images):
    """{(source team i, image k): new team} for k = 1 ... ``images``, by the
    spec's rule (copy of team i in image k is team k·|T| + i), or the reason
    renumbering is refused."""
    teams = sorted(set(int(t) for t in source_teams))
    if not teams:
        return {}
    if teams != list(range(len(teams))):
        listed = ", ".join(f"{t:02d}" for t in teams)
        return f"the source teams ({listed}) are not 00 to {len(teams) - 1:02d}"
    if (images + 1) * len(teams) > MAX_TEAMS:
        return (f"{(images + 1) * len(teams)} teams would exceed the {MAX_TEAMS} a map can hold")
    return {(i, k): k * len(teams) + i for k in range(1, images + 1) for i in teams}


def renumbered_types(names, mapping, exists):
    """{(source name, image k): target name} for every Team_NN source type
    name under ``mapping`` (team_renumber's dict), or the reason when a
    target type is missing (``exists(name) -> bool``)."""
    from .gameplay import team_of, team_type
    result, missing = {}, []
    for name in names:
        team = team_of(name)
        if team is None:
            continue
        for (i, k), new in mapping.items():
            if i != team:
                continue
            target = team_type(name, new)
            if not exists(target):
                missing.append(target)
            result[(name, k)] = target
    if missing:
        return f"{sorted(set(missing))[0]} is not in the loaded catalogue"
    return result


# -- Mirror map half -------------------------------------------------------------

# The source side of each mode, in the 2D map's frame (+y is up: "bottom" is
# low y). Diagonal names the triangles either side of x = y; 4-way names a
# quadrant.
HALF_SOURCES = {"X": ("left", "right"), "Y": ("bottom", "top"), "Diagonal": ("top-left", "bottom-right"),
                "180°": ("left", "right", "bottom", "top"),
                "4-way": ("bottom-left", "bottom-right", "top-left", "top-right")}
NOT_MIRRORED = ("AI zones and hints", "tracks", "decals", "cinematics", "lighting", "water", "the header")


def check_half(mode, source, width, height):
    """'' when Mirror map half can run ``mode`` from ``source``, else why not."""
    if mode not in HALF_SOURCES:
        return f"Choose a mirror mode ({', '.join(HALF_SOURCES)})"
    usable, reason = available(mode, width, height)
    if not usable:
        return reason
    if source not in HALF_SOURCES[mode]:
        return f"The {mode} mirror copies from the {' or '.join(HALF_SOURCES[mode])} side"
    return ""


def in_source(mode, source, x, y, width, height, *, closed=True):
    """Whether world points lie on the source side. ``closed`` includes the
    points on the axis that map onto the source (the vertices and objects
    Mirror map half keeps); open is strictly inside it."""
    cx, cy = centre(width, height)
    dx, dy = np.asarray(x, dtype=np.float64) - cx, np.asarray(y, dtype=np.float64) - cy
    if mode == "4-way":
        a = -dx if "left" in source else dx
        b = -dy if "bottom" in source else dy
        return (a >= 0) & (b >= 0) if closed else (a > 0) & (b > 0)
    if mode == "Diagonal":
        d = dy - dx if source == "top-left" else dx - dy
        return d >= 0 if closed else d > 0
    across = source in ("left", "right")
    s = -1.0 if source in ("left", "bottom") else 1.0
    a = s * (dx if across else dy)
    if not closed:
        return a > 0
    if mode == "180°":
        # The dividing line maps onto itself reversed: half of it is source.
        tie = s * dy >= 0 if across else -s * dx >= 0
        return (a > 0) | ((a == 0) & tie)
    return a >= 0


def source_vertices(mode, source, width, height):
    """(source iy, source ix, target mask): for every vertex, the vertex
    Mirror map half copies it from (itself on the source side), so every
    plane mirrors exactly; the target mask is the vertices it overwrites."""
    iy, ix = np.mgrid[0:height, 0:width]
    keep = in_source(mode, source, ix * CELL, iy * CELL, width, height, closed=True)
    sy, sx = iy.copy(), ix.copy()
    assigned = keep.copy()
    for rule in rules(mode):
        my = height - 1 - iy if rule in ("Y", "180°") else ix if rule == "Diagonal" else iy
        mx = width - 1 - ix if rule in ("X", "180°") else iy if rule == "Diagonal" else ix
        take = ~assigned & keep[my, mx]
        sy[take], sx[take] = my[take], mx[take]
        assigned |= take
    if not assigned.all():
        raise ValueError("the mirror images do not cover the grid")
    return sy, sx, ~keep


def seam_band(mode, source, width, height, seam):
    """The vertices within ``seam`` vertices of the axes Mirror map half
    copies across (bool, the grid's shape)."""
    if seam <= 0:
        return np.zeros((height, width), bool)
    iy, ix = np.mgrid[0:height, 0:width]
    cx, cy = centre(width, height)
    dx, dy, s = ix * CELL - cx, iy * CELL - cy, seam * CELL
    if mode == "Diagonal":
        return np.abs(dy - dx) <= s * np.sqrt(2.0)
    if mode == "4-way":
        return (np.abs(dx) <= s) | (np.abs(dy) <= s)
    across = mode == "X" or (mode == "180°" and source in ("left", "right"))
    return np.abs(dx) <= s if across else np.abs(dy) <= s


def point_images(mode, x, y, width, height):
    """((x', y', image index), ...) of a point under every rule of ``mode``,
    none dropped (Mirror map half's copies of source objects)."""
    return tuple((*map_point(rule, float(x), float(y), width, height), k) for k, rule in enumerate(rules(mode), 1))
