"""The game's tactical camera (E8, X11): its table from TACTICALCAMERAS.XML. Qt-free.

OBSERVED (M11 research, the design notes): the game reads
DATA/XML/TACTICALCAMERAS.XML only. Land pitch and distance follow
Pitch_Spline and Distance_Spline over one zoom fraction (27 deg at 170 zoomed
in, 55 deg at 460 zoomed out); space keeps pitch 50 over 200..1900.

Also the posed game camera (tactical_camera), the opening cameras at the
last usable spawn marker in object order, else the map's stored camera
(openings, E9 and E2 a) and the view's footprint on z = 0
(view_footprint), the one owner of each.
"""
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace

import numpy as np

PATH = "DATA/XML/TACTICALCAMERAS.XML"
_MAX_DISTANCE = 60000.  # EDITOR_DISTANCE_RANGE's top: no camera goes further.
_PITCH_RANGE = (0., 80.)  # EDITOR_PITCH_RANGE: the view cannot pose outside it.


@dataclass(frozen=True)
class TacticalTable:
    """One mode of the game camera; splines are ((zoom, value), ...), zoom ascending."""

    kind: str
    fov: float
    distance_min: float
    distance_max: float
    distance_spline: tuple
    pitch_spline: tuple
    wheel_step: float
    min_height: float
    follows_terrain: bool
    near: float
    far: float
    source: str


# A built-in table's source: BUILT_IN + why + ")" (C12 and the preview say it).
BUILT_IN = "built-in ("


def built_in_note(table) -> str:
    """The suffix " (built-in camera values: why)" when ``table`` holds the
    built-in values, else "": the one wording C12 and the preview's
    statuses append."""
    source = table.source
    if not source.startswith(BUILT_IN):
        return ""
    return f" (built-in camera values: {source[len(BUILT_IN):].removesuffix(')')})"


# The FoC file's values (report E8).
LAND_BUILTIN = TacticalTable(
    "land", 55., 170., 460., ((0., 170.), (.3, 220.), (1., 460.)),
    ((0., 27.), (.35, 45.), (1., 55.), (1.1, 55.)), 100. / 290., 20., True, 10., 7000.,
    BUILT_IN + "no game data)")
SPACE_BUILTIN = TacticalTable(
    "space", 55., 200., 1900., ((0., 200.), (1., 1900.)), ((0., 50.), (1., 50.)),
    500. / 1700., 0., False, 10., 7000., BUILT_IN + "no game data)")


class _Unreadable(ValueError):
    """The mode's fields break the strict read; the message is the reason."""


def _number(fields, key):
    text = fields.get(key.casefold())
    if text is None:
        raise _Unreadable(f"no {key}")
    try:
        value = float(text)
    except ValueError:
        raise _Unreadable(f"{key} is not a number") from None
    if not math.isfinite(value):
        raise _Unreadable(f"{key} is not finite")
    return value


def _spline(fields, key):
    text = fields.get(key.casefold())
    if text is None:
        raise _Unreadable(f"no {key}")
    # The shipped text mixes commas and whitespace: "0.0,27.0, 0.35,45.0, 1.0, 55.0, 1.1,55".
    parts = [part for part in re.split(r"[\s,]+", text) if part]
    try:
        values = [float(part) for part in parts]
    except ValueError:
        raise _Unreadable(f"{key} holds something that is not a number") from None
    if not values or len(values) % 2:
        raise _Unreadable(f"{key} needs (zoom, value) pairs")
    if not all(math.isfinite(value) for value in values):
        raise _Unreadable(f"{key} is not finite")
    pairs = tuple(zip(values[::2], values[1::2]))
    zooms = [zoom for zoom, _ in pairs]
    if any(b <= a for a, b in zip(zooms, zooms[1:])):
        raise _Unreadable(f"{key} zooms are not ascending")
    if zooms[0] > 0 or zooms[-1] < 1:
        raise _Unreadable(f"{key} does not cover zoom 0 to 1")
    return pairs


def _mode(root, name):
    for node in root.iter():
        if not isinstance(node.tag, str) or node.tag.casefold() != "tacticalcamera":
            continue
        names = [value for attribute, value in node.attrib.items() if attribute.casefold() == "name"]
        if names and names[0].strip().casefold() == name.casefold():
            fields = {}
            for child in node:
                if isinstance(child.tag, str):
                    fields.setdefault(child.tag.casefold(), (child.text or "").strip())
            return fields
    raise _Unreadable(f"no {name}")


def _parse(fields, kind):
    distance_min = _number(fields, "Distance_Min")
    distance_max = _number(fields, "Distance_Max")
    if not 0 < distance_min < distance_max <= _MAX_DISTANCE:
        raise _Unreadable(f"Distance_Min {distance_min:g} and Distance_Max {distance_max:g} "
                          f"break 0 < min < max <= {_MAX_DISTANCE:g}")
    if fields.get("use_splines", "").casefold() in ("yes", "true", "1"):
        distance_spline = _spline(fields, "Distance_Spline")
        pitch_spline = _spline(fields, "Pitch_Spline")
    else:
        pitch = _number(fields, "Pitch_Default")
        distance_spline = ((0., distance_min), (1., distance_max))
        pitch_spline = ((0., pitch), (1., pitch))
    if any(not _PITCH_RANGE[0] <= value <= _PITCH_RANGE[1] for _, value in pitch_spline):
        raise _Unreadable("a pitch lies outside 0-80")
    if any(not 0 < value <= _MAX_DISTANCE for _, value in distance_spline):
        raise _Unreadable(f"a Distance_Spline distance lies outside 0-{_MAX_DISTANCE:g}")
    fov = _number(fields, "Fov_Default")
    if not 0 < fov < 180:
        raise _Unreadable(f"Fov_Default {fov:g} lies outside (0, 180)")
    per_notch = _number(fields, "Distance_Per_Mouse_Unit")
    if per_notch <= 0:
        raise _Unreadable("Distance_Per_Mouse_Unit is not positive")
    near, far = _number(fields, "Near_Clip"), _number(fields, "Far_Clip")
    if not 0 < near < far:
        raise _Unreadable(f"Near_Clip {near:g} and Far_Clip {far:g} break 0 < near < far")
    min_height = _number(fields, "Min_Height_Above_Terrain") if "min_height_above_terrain" in fields else 0.
    follows = _number(fields, "Location_Follows_Terrain") == 1
    return TacticalTable(kind, fov, distance_min, distance_max, distance_spline, pitch_spline,
                         per_notch / (distance_max - distance_min), min_height, follows, near, far,
                         "TACTICALCAMERAS.XML")


def table(gamedata, space) -> TacticalTable:
    """The game camera of the map's kind, read strictly: any doubt about the
    mode's fields gives the whole built-in table, whose source names why.
    Never raises (it runs in the game-load callback and in UI slots): any
    exception from the read or the parse is a reason too."""
    builtin = SPACE_BUILTIN if space else LAND_BUILTIN
    if gamedata is None:
        return builtin
    try:
        try:
            content = gamedata.read(PATH)
        except Exception as exc:  # noqa: BLE001 - OSError, the kernel's MegError, ...: a reason
            raise _Unreadable(f"unreadable ({type(exc).__name__})") from None
        try:
            root = ET.fromstring(content)
        except LookupError:
            raise _Unreadable("unknown encoding") from None
        except (ET.ParseError, TypeError, ValueError):
            raise _Unreadable("not XML") from None
        return _parse(_mode(root, "Space_Mode" if space else "Land_Mode"), builtin.kind)
    except _Unreadable as exc:
        reason = str(exc)
    except Exception as exc:  # noqa: BLE001 - whatever else the parse raises is a reason
        reason = f"unreadable ({type(exc).__name__})"
    return replace(builtin, source=f"{BUILT_IN}TACTICALCAMERAS.XML: {reason})")


def _at(spline, zoom):
    zooms, values = zip(*spline)
    return float(np.interp(float(np.clip(zoom, 0., 1.)), zooms, values))


def pitch_at(table, zoom) -> float:
    """The pitch at a zoom fraction (0 zoomed in, 1 zoomed out), piecewise
    linear on the spline: the ends are OBSERVED, the curve between them is
    THEORY (the game's Spline_Steps curve was not measured)."""
    return _at(table.pitch_spline, zoom)


def distance_at(table, zoom) -> float:
    """The distance at a zoom fraction, as pitch_at."""
    return _at(table.distance_spline, zoom)


# --- The posed camera (Decision 4) ---

@dataclass(frozen=True)
class TacticalState:
    """Where the game camera looks: the target x/y, the yaw (0 looks +y) and
    the zoom fraction (1 is Distance_Max, 0 Distance_Min)."""

    x: float
    y: float
    yaw_deg: float
    zoom: float


def _ground(document, x, y):
    """The terrain under (x, y) in world units, edges clamped; 0 without heights."""
    from . import terrain
    heights = getattr(document, "heights", None)
    if heights is None:
        return 0.
    return terrain.sample_height(heights, x, y) * document.height_scale


def tactical_camera(state, table, document):
    """The game camera at ``state``: the target on the terrain when the
    table follows it (else z = 0), the table's pitch and distance at the
    zoom, its FOV and clips, Hor+ (E8). When the eye would sit less than
    ``min_height`` above the terrain under it, the target rises by the
    deficit (THEORY: the clamp was not tested in game)."""
    from .d3d.camera import EditorCamera, editor_camera_eye
    x, y = float(state.x), float(state.y)
    z = _ground(document, x, y) if table.follows_terrain else 0.
    pitch, distance = pitch_at(table, state.zoom), distance_at(table, state.zoom)
    if table.min_height > 0:
        eye = editor_camera_eye((x, y, z), pitch, state.yaw_deg, distance)
        deficit = table.min_height - (eye[2] - _ground(document, eye[0], eye[1]))
        if deficit > 0:
            z += float(deficit)
    return EditorCamera((x, y, z), pitch, float(state.yaw_deg), distance, fov_deg=table.fov,
                        near=table.near, far=table.far, hor_plus=True)


# --- Openings (Decision 5; gameplay.start_markers matches the markers) ---

@dataclass(frozen=True)
class Opening:
    """One start's opening camera: ``key`` the start's key, ``start_label``
    its label ("Team 00"), ``label`` the UI label, the anchor marker's id
    (None at the map camera) and role ("spawn", "camera", "base" or
    "starbase"), the confidence and the state; ``start_objectid`` the
    start's base marker or starbase; ``units_note`` and its confidence when
    the team gets no starting units (a team start with no usable spawn
    marker), else ""."""

    key: str
    start_label: str
    label: str
    anchor_objectid: int | None
    anchor_role: str
    confidence: str
    state: TacticalState
    start_objectid: int | None = None
    units_note: str = ""
    units_confidence: str = ""


_NOUNS = {"spawn": "spawn marker", "base": "base marker", "starbase": "starbase", "camera": "map camera",
          "point": "reinforcement point"}
# Ruling G2 (2026-11-01): E9 a (no spawn marker) and E2 a (only non-Neutral ones), FoC land.
MAP_CAMERA = "OBSERVED (E9 a, E2 a)"
MAP_CAMERA_SPACE = "THEORY on space (E9 a and E2 a were run on land)"
MAP_CAMERA_CAMPAIGN = "THEORY on a campaign map (E9 a and E2 a were run on skirmish maps)"
# E2 a owned the spawn markers by the other side; session 1 (2026-11-02) by the team's own faction: the same.
MAP_CAMERA_OWNED = "OBSERVED (E2 a), whichever faction owns them"
# In-game session 2 (2026-11-02): EaW space Hoth opened at the Rebel Player_0 marker (E9 b); on EaW land a
# faction's first player used only the Player_0 markers its faction owns, the last in file order (E2 c).
EAW_PLAYER_0 = "OBSERVED (E9 b, E2 c)"
# Ruling (2026-11-03): on EaW land E2 c saw the starting units arrive at the owner's last Player_0
# marker, not a human player's camera; the camera there is extrapolated from E9 b on space.
EAW_PLAYER_0_LAND = ("partly OBSERVED (E2 c: the starting units arrive at the owner's last Player_0 marker; "
                     "the camera there THEORY, from E9 b on space)")
# In-game session 2 (E2 c, EaW land skirmish): a start whose owner owns no Player_0 marker got no starting
# units and opened at the stored map camera; session 3 saw the same on EaW space skirmish (on space the
# label is gameplay.EAW_SPACE_CONFIDENCE); campaign maps and corrupt markers are THEORY
# (gameplay.eaw_no_units, the rule the eaw-player-0 warning shares).
EAW_MAP_CAMERA = "OBSERVED (E2 c)"


def _finite(marker):
    return math.isfinite(marker.x) and math.isfinite(marker.y)


def map_target(document):
    """The map's stored camera target (x, y): ``camera.target`` read
    through the field registry; None when it is absent, unreadable or not
    finite. Never raises (it runs in UI slots and Check map)."""
    from .fields import read_field
    try:
        value = read_field(document, "camera.target").value
        x, y = float(value[0]), float(value[1])
    except Exception:  # noqa: BLE001 - absent (None), ambiguous or a broken record: no stored camera
        return None
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def openings(document, factions=None) -> tuple:
    """Every start's opening (E9), at yaw 0 and zoom 1 (the camera table's
    Distance_Max, applied where the state is shown): the last usable spawn
    marker in object order (``gameplay.spawn_usable`` with the faction
    list's Neutral, E2 a); a team start with none opens at the map's stored
    camera target (ruling G2: OBSERVED, E9 a and E2 a, on FoC land)
    and notes that the team gets no starting units; without a stored camera,
    the base marker (THEORY). The EaW layout opens at the last Player_0
    spawn marker its owner owns (in-game session 2: the camera OBSERVED on
    EaW space skirmish, E9 b; on EaW land the starting units' arrival there
    OBSERVED, E2 c, the camera THEORY); with none, at the stored camera
    target with the note that the player gets no starting units (OBSERVED,
    E2 c, on EaW land skirmish and, in-game session 3, EaW space skirmish;
    THEORY on campaign maps and for non-finite markers), else its starbase
    or start object (THEORY), by
    ``gameplay.eaw_no_units``, which the eaw-player-0 warning shares. Every
    case not seen in game is THEORY and says why.
    The opening needs no camera table: starts are grouped by owner and
    Player_N index only, never by a camera value.
    A marker whose position is not finite is skipped (a corrupt map never
    raises in a UI slot); a start left with nothing finite has no opening."""
    from . import gameplay
    neutral = gameplay.neutral_index(factions)
    space = getattr(document, "kind", "land") == "space"
    target = None
    target_read = False
    found = []
    for entry in gameplay.start_markers(document, factions):
        team = entry.layout == "team"
        finite = [marker for marker in entry.spawns if _finite(marker)]
        usable = [marker for marker in finite if not team or gameplay.spawn_usable(marker.owner, neutral)]
        unused = len(usable) < len(finite)          # some finite spawn markers are not Neutral
        reasons = []
        units_note = units_confidence = ""
        why = ""
        if usable:
            anchor, role = usable[-1], "spawn"
            if unused:
                # Session 3 saw this in one layout only (an Empire marker first in file order, two Neutral
                # after it: the camera and units at the last Neutral one); other layouts are not run.
                reasons.append("some spawn markers not Neutral, last Neutral one used")
        else:
            if team:
                why = ("no Neutral spawn marker" if unused
                       else "no finite spawn marker" if len(finite) < len(entry.spawns) else "no spawn marker")
                if space:
                    said, units_confidence = "THEORY on space: E9 a and E2 a were run on land", MAP_CAMERA_SPACE
                elif entry.campaign:
                    said = "THEORY on a campaign map: E9 a and E2 a were run on skirmish maps"
                    units_confidence = MAP_CAMERA_CAMPAIGN
                elif unused:
                    said = "OBSERVED, E2 a, whichever faction owns them"
                    units_confidence = MAP_CAMERA_OWNED
                else:
                    said, units_confidence = "OBSERVED, E9 a, E2 a", MAP_CAMERA
            if not target_read:
                target, target_read = map_target(document), True
            if team:
                units_note = f"{entry.label} has {why}: the team gets no starting units ({said})"
                if target is not None:
                    anchor, role = None, "camera"
                    if space:
                        reasons.append("map camera tested on land only")
                elif _finite(entry.start):
                    anchor, role = entry.start, "base"
                    reasons.append(f"{why} and no stored map camera, base marker used")
                else:
                    continue
            else:
                # The one EaW fallback rule, shared with the eaw-player-0 warning.
                fallback = gameplay.eaw_no_units(entry, space=space, has_camera=target is not None)
                why, said, units_confidence = fallback.why, fallback.said, fallback.confidence
                reasons.extend(fallback.placement_theory)
                units_note = f"{entry.label} has {why}: the player gets no starting units ({said})"
                if fallback.placement == "camera":
                    anchor, role = None, "camera"
                elif fallback.placement:
                    anchor, role = entry.start, fallback.placement
                else:
                    continue
        if entry.layout == "eaw" and (reasons or entry.campaign):
            reasons.append("EaW layout")
        if entry.campaign:
            reasons.append("campaign map")
        if reasons:
            confidence = f"THEORY (E9: {'; '.join(reasons)})"
        elif role == "camera" and not team:
            confidence = gameplay.EAW_SPACE_CONFIDENCE if space else EAW_MAP_CAMERA
        elif role == "camera":
            confidence = MAP_CAMERA_OWNED if unused else MAP_CAMERA
        elif entry.layout == "eaw":
            confidence = EAW_PLAYER_0 if space else EAW_PLAYER_0_LAND
        else:
            confidence = "OBSERVED (E9)"
        if anchor is None:
            label, objectid, state = f"{entry.label}: map camera ({why})", None, TacticalState(*target, 0.0, 1.0)
        else:
            label, objectid = f"{entry.label}: {_NOUNS[role]} {anchor.objectid}", anchor.objectid
            state = TacticalState(anchor.x, anchor.y, 0.0, 1.0)
        found.append(Opening(entry.key, entry.label, label + (" (THEORY)" if reasons else ""), objectid, role,
                             confidence, state, entry.start.objectid, units_note, units_confidence))
    return tuple(found)


# --- The z = 0 view footprint (Decision 6) ---

CHECK_SIZE = (1920, 1080)  # C12's view: 16:9 (THEORY: the player's screen varies).
MIN_INSIDE = 0.5  # C12 flags an opening view less than half inside (ruling).
NO_BOUNDS = "the map stores no playable bounds"


class FootprintError(ValueError):
    """The view has no footprint on z = 0; the message is the reason."""


def footprint_polygon(camera, width, height):
    """The view's footprint on the plane z = 0, as the game's minimap draws
    it (E8): the viewport corners far-left, far-right, near-right, near-left
    cast from the eye. Raises FootprintError when there is none."""
    eye = np.asarray(camera.eye, dtype=np.float64)
    if not eye[2] > 0:
        raise FootprintError("the camera is not above the plane z = 0")
    _, view, projection = camera.matrices(width, height)
    try:
        inverse = np.linalg.inv(view.astype(np.float64) @ projection.astype(np.float64))
    except np.linalg.LinAlgError:
        raise FootprintError("the view cannot be inverted") from None
    polygon = []
    for x, y in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        point = np.array((x, y, 0., 1.)) @ inverse
        ray = point[:3] / point[3] - eye
        if not ray[2] < 0:
            raise FootprintError("the view reaches the horizon")
        hit = eye - eye[2] / ray[2] * ray
        polygon.append((float(hit[0]), float(hit[1])))
    return tuple(polygon)


def clip_to_rect(polygon, bounds):
    """Sutherland-Hodgman clip of ``polygon`` to ``bounds`` (x0, y0, x1, y1);
    moved unchanged from minimap._clip."""
    for axis, limit, sign in ((0, bounds[0], 1), (0, bounds[2], -1),
                              (1, bounds[1], 1), (1, bounds[3], -1)):
        source, polygon = polygon, []
        if not source:
            break
        previous = np.asarray(source[-1])
        for point in map(np.asarray, source):
            inside = sign*(point[axis]-limit) >= 0
            before = sign*(previous[axis]-limit) >= 0
            if inside != before:
                t = (limit-previous[axis])/(point[axis]-previous[axis])
                polygon.append(tuple(previous+t*(point-previous)))
            if inside:
                polygon.append(tuple(point))
            previous = point
    return polygon


def polygon_area(polygon) -> float:
    """The absolute shoelace area."""
    if len(polygon) < 3:
        return 0.
    xs, ys = np.asarray(polygon, dtype=np.float64).T
    return float(abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))) / 2)


def inside_fraction(polygon, playable) -> float:
    """The share of ``polygon``'s area inside ``playable`` ((x0, y0), (x1,
    y1)), its corners taken as min and max; 0 for an empty polygon."""
    (ax, ay), (bx, by) = playable
    area = polygon_area(polygon)
    if area <= 0:
        return 0.
    clipped = clip_to_rect(list(polygon), (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)))
    return polygon_area(clipped) / area


@dataclass(frozen=True)
class Footprint:
    """The view footprint: the z = 0 polygon (empty when there is none), the
    share inside the playable bounds (None when unknown) and why not."""

    polygon: tuple
    inside: float | None
    reason: str


def view_footprint(state, table, document, size) -> Footprint:
    """The one footprint of the tactical view at ``size`` (width, height):
    the 2D map, the minimap, the preview status and C12 read it. Never
    raises: a missing footprint or missing bounds comes back as the reason."""
    try:
        polygon = footprint_polygon(tactical_camera(state, table, document), *size)
    except FootprintError as exc:
        return Footprint((), None, str(exc))
    try:
        playable = document.playable_bounds()
    except Exception:  # noqa: BLE001 - a refused bounds read is "no bounds" here
        playable = None
    if playable is None:
        return Footprint(polygon, None, NO_BOUNDS)
    return Footprint(polygon, inside_fraction(polygon, playable), "")
