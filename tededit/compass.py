"""The 3D views' compass (Phase 8 X8, M8 Decision 5), Qt-free: two arrows
from a point near the view's bottom-left corner along world +x (red) and +y
(green) on the ground plane, with "X" and "Y" stroke glyphs at the tips.

Computed from a frame's own matrices, in the row-vector convention of
CameraSurface.project (``p @ view @ projection``, depth 0..1), so each view
draws it with the depth test off as its last lines (microseconds)."""

from __future__ import annotations

import numpy as np

COMPASS_CORNER = (44, 44)       # pixels from the bottom-left corner
COMPASS_PIXELS = 30             # an arrow across the view is this long on screen
COMPASS_DEPTH = 200.0           # world units from the near plane along the corner's ray
X_COLOUR, Y_COLOUR = 0xFFFF4040, 0xFF40FF40
GLYPH_SCALE = 0.3               # glyph size, in arrow lengths
GLYPH_GAP = 0.3                 # glyph centre beyond the tip, in arrow lengths


def _screen(point, matrix, width, height):
    clip = np.append(point, 1.0) @ matrix
    if clip[3] <= 1e-9:
        return None
    return np.array(((clip[0] / clip[3] + 1) * width / 2, (1 - clip[1] / clip[3]) * height / 2))


def _unproject(px, py, depth, inverse, width, height):
    ndc = np.array((2 * px / width - 1, 1 - 2 * py / height, depth, 1.0))
    point = ndc @ inverse
    return point[:3] / point[3]


def _ray(px, py, inverse, width, height):
    near = _unproject(px, py, 0.0, inverse, width, height)
    far = _unproject(px, py, 1.0, inverse, width, height)
    return near, (far - near) / np.linalg.norm(far - near)


def _on_ground(px, py, base, inverse, matrix, width, height):
    """The point under screen (px, py) on the horizontal plane through
    ``base``; where that plane is not in front, the point at ``base``'s depth."""
    start, direction = _ray(px, py, inverse, width, height)
    if abs(direction[2]) > 1e-9:
        t = (base[2] - start[2]) / direction[2]
        if t > 0:
            point = start + direction * t
            if (np.append(point, 1.0) @ matrix)[3] > 0:
                return point
    clip = np.append(base, 1.0) @ matrix
    return _unproject(px, py, clip[2] / clip[3], inverse, width, height)


def _glyph(letter, centre, right, up, size):
    half = size / 2
    corners = {"tl": centre - right * half + up * half, "tr": centre + right * half + up * half,
               "bl": centre - right * half - up * half, "br": centre + right * half - up * half}
    if letter == "X":
        return ((corners["tl"], corners["br"]), (corners["tr"], corners["bl"]))
    return ((corners["tl"], centre), (corners["tr"], centre), (centre, centre - up * half))


def key(view, projection, width, height):
    """Everything ``segments`` reads, hashable: a view keeps its built
    compass while this is unchanged, so a frame of a still camera neither
    recomputes nor uploads it."""
    return (np.asarray(view, dtype=np.float64).tobytes(), np.asarray(projection, dtype=np.float64).tobytes(),
            float(width), float(height))


def segments(view, projection, width, height, *, corner=COMPASS_CORNER, size=COMPASS_PIXELS):
    """(float32 (n, 2, 3) world segments, uint32 (n,) ARGB colours): the +x
    arrow first, then +y, then the glyph strokes.

    Each arrow points the way its axis runs on screen at the view's centre,
    ``size`` pixels long for an axis across the view and shorter as the axis
    turns toward or away from the eye; its ends lie on the horizontal plane
    through the base, so it reads as lying on the ground."""
    matrix = np.asarray(view, dtype=np.float64) @ np.asarray(projection, dtype=np.float64)
    inverse = np.linalg.inv(matrix)
    origin = np.array((float(corner[0]), float(height - corner[1])))
    start, ray = _ray(*origin, inverse, width, height)
    base = start + ray * COMPASS_DEPTH
    centre_start, centre_ray = _ray(width / 2, height / 2, inverse, width, height)
    centre = centre_start + centre_ray * COMPASS_DEPTH
    depth = (np.append(centre, 1.0) @ matrix)[3]
    # World units that span ``size`` pixels across the view at that depth.
    length = size * depth / (abs(float(projection[0][0])) * width / 2)
    view = np.asarray(view, dtype=np.float64)
    right, up = view[:3, 0], view[:3, 1]
    at_centre = _screen(centre, matrix, width, height)
    lines, colours, glyphs = [], [], []
    for axis, colour, letter in (((1.0, 0.0, 0.0), X_COLOUR, "X"), ((0.0, 1.0, 0.0), Y_COLOUR, "Y")):
        axis = np.asarray(axis)
        step = 1e-3
        shift = (_screen(centre + axis * length * step, matrix, width, height) - at_centre) / step
        if np.linalg.norm(shift) > size:
            shift *= size / np.linalg.norm(shift)
        tip = _on_ground(*(origin + shift), base, inverse, matrix, width, height)
        lines.append((base, tip))
        colours.append(colour)
        unit = shift / max(np.linalg.norm(shift), 1e-9)
        label = _on_ground(*(origin + shift + unit * size * (GLYPH_GAP + GLYPH_SCALE / 2)), base, inverse, matrix,
                           width, height)
        glyphs += [(stroke, colour) for stroke in _glyph(letter, label, right, up, length * GLYPH_SCALE)]
    lines += [stroke for stroke, _ in glyphs]
    colours += [colour for _, colour in glyphs]
    return np.asarray(lines, dtype=np.float32), np.asarray(colours, dtype=np.uint32)
