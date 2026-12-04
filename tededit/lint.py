"""Check map (Phase 7 W6): the rules C1-C10 over one map (Decision 15),
C11, the symmetry checker (Phase 8 X6), while a live mirror mode is set,
C12, each start's opening camera view (Phase 8 X11), and C13-C15,
the campaign entry, ground reachability and reinforcement caps.

``check_map`` reads the current map, its settings preview and the loaded
catalogue and returns findings; it changes nothing. Each finding names its
rule, severity ("error", "warning" or "info"), confidence (OBSERVED or
THEORY, as the spec's rule table labels it), message, objects and world
position. A rule that cannot run says so in an info finding whose message
starts "Skipped" and gives the reason.

Qt-free; the Check panel runs it as a background task.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import balance, gameplay, kernel, paths, sidecar, symmetry, symmetry_check, tactical
from .slope_rule import CLEAR

if TYPE_CHECKING:
    from .document import MapDocument
    from .model import ObjectInfo

CAMPAIGN_RULES = ("C13", "C14", "C15")
RULES = ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12", *CAMPAIGN_RULES)
SEVERITIES = ("error", "warning", "info")
BURIED_TOLERANCE = 5.0     # setting check_buried_tolerance's default (units)
FLOATING_LIMIT = 50.0      # C2: higher above the ground than this is an info finding
WATER = 0x20               # the code apply_river_passability writes
_CAP_SUFFIX = "_CAP"
# C14 checks the markers units must walk to. Shipped campaign maps (76 checked) leave structure slots and build pads
# off the entry's ground component, raised in walled yards or on blocked structure ground, so those are not checked.
CAMPAIGN_REACHABILITY_KINDS = ("defender_position", "bunker")

TITLES = {
    "C1": "Outside the playable bounds",
    "C2": "Buried or floating",
    "C3": "Type not in the game XML",
    "C4": "Owner",
    "C5": "Start markers",
    "C6": "Unreachable",
    "C7": "AI zone without connections",
    "C8": "River without water",
    "C9": "Lighting stale",
    "C10": "Lobby preview",
    "C11": "Symmetry",
    "C12": "Opening camera",
    "C13": "Attacker entry",
    "C14": "Unreachable from the entry",
    "C15": "Campaign markers",
}

CONFIDENCE = {
    "C1": "OBSERVED (geometry); effect THEORY",
    "C2": "THEORY",
    "C3": "OBSERVED; load effect OBSERVED for one prop type, other classes THEORY (E6)",
    "C4": "OBSERVED",               # owned past the faction list; the owner warnings carry their own (E2)
    "C5": "as the Gameplay panel (W6)",   # each finding carries its warning's own
    "C6": "OBSERVED (graph)",
    "C7": "OBSERVED",
    "C8": "OBSERVED",
    "C9": "OBSERVED",
    "C10": "OBSERVED",
    "C11": "OBSERVED (geometry)",
    "C12": "OBSERVED (E8, E9)",     # each warning carries its opening's own
    "C13": "OBSERVED",
    "C14": "OBSERVED (graph)",
    "C15": "OBSERVED (in game)",
}

Cancelled = balance.Cancelled


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str
    confidence: str
    message: str
    objectids: tuple = ()
    position: tuple | None = None    # world (x, y), None for a map-wide finding
    # The rule could not read an input the map should hold (malformed), so
    # the map was not checked: never an intentional skip or an absent feature.
    unreadable: bool = False

    @property
    def place(self):
        """Where the finding is, as the panel shows it."""
        if self.position is not None:
            x, y = self.position
            return f"{x:.0f}, {y:.0f}"
        return "Map"

    @property
    def skipped(self):
        return self.message.startswith("Skipped")


def _skipped(rule, reason):
    return Finding(rule, "info", CONFIDENCE.get(rule, "OBSERVED"), f"Skipped: {reason}")


def _unreadable(rule, reason):
    return Finding(rule, "info", CONFIDENCE.get(rule, "OBSERVED"), f"Skipped: {reason}", unreadable=True)


INPUT_LABELS = {"objects": "the object list", "height": "the heightfield", "passability": "the passability grid",
                "frame": "the map's frame (its kind, world size or outer extent)"}
TERRAIN_INPUTS = ("height", "passability")
# The document inputs each rule reads before anything else; a read error in
# one means the rule cannot check the map. "frame" (the kind, world size and
# outer extent) is an input of every rule that places anything in the world.
# C7, C8, C10 and C11 judge their own further inputs (zones, tracks, the
# mirror mode first). The loader's other keys and their consumers are in
# the M6 plan's a review record.
RULE_INPUTS = {"C1": ("frame", "objects"), "C2": ("frame", "objects", "height"), "C3": ("objects",),
               "C4": ("objects",), "C5": ("objects",), "C6": ("frame", "objects", "height", "passability"),
               "C8": ("frame", "passability"), "C12": ("frame", "objects", "height"),
               "C13": ("objects",), "C14": ("frame", "objects", "passability"), "C15": ("objects",)}


def input_unreadable(document, *keys):
    """Why one of ``keys`` (the document's read-error keys) cannot be read,
    "" when all read: the object list on any map, the terrain planes on land
    only off space maps (a space map has none, which is not an error; an
    unknown kind is never taken for space)."""
    errors = getattr(document, "errors", None) or {}
    space = getattr(document, "kind", "land") == "space"
    for key in keys:
        error = errors.get(key)
        if error and (not space or key not in TERRAIN_INPUTS):
            return f"{INPUT_LABELS[key]} is unreadable ({error})"
    return ""


def _object_finding(rule, severity, confidence, message, objects):
    objects = tuple(objects)
    first = objects[0] if objects else None
    return Finding(rule, severity, confidence, message, tuple(o.objectid for o in objects),
                   None if first is None else (float(first.position[0]), float(first.position[1])))


def _inside(bounds, x, y):
    (x0, y0), (x1, y1) = bounds
    return min(x0, x1) <= x <= max(x0, x1) and min(y0, y1) <= y <= max(y0, y1)


class Context:
    """One check's inputs; what several rules read is read once."""

    def __init__(self, document, provider, *, types=None, marker=None, mod_root=None, tolerance=BURIED_TOLERANCE,
                 cancelled=lambda: False, mirror="Off", symmetry_tolerance=symmetry_check.OBJECT_TOLERANCE,
                 symmetry_height_tolerance=symmetry_check.HEIGHT_TOLERANCE, tactical_table=None):
        self.document, self.provider = document, provider
        self.kind = getattr(document, "kind", "land")
        # C12's game camera; None is the built-in one of the map's kind.
        if tactical_table is None:
            tactical_table = tactical.table(None, self.kind == "space")
        self.tactical_table = tactical_table
        self.types = gameplay.TypeTable(provider, self.kind) if types is None else types
        self._marker = marker
        self.mod_root, self.tolerance, self.cancelled = mod_root, tolerance, cancelled
        self.mirror = mirror
        self.symmetry_tolerance, self.symmetry_height_tolerance = symmetry_tolerance, symmetry_height_tolerance

    @property
    def marker(self):
        if self._marker is None:
            self._marker = gameplay.marker_report(self.document, self.provider, types=self.types)
        return self._marker

    def check(self):
        if self.cancelled():
            raise Cancelled()


def _c1(ctx):
    try:
        bounds = ctx.document.playable_bounds()
    except Exception as exc:
        return [_unreadable("C1", f"the playable bounds are unreadable ({kernel.error_message(exc)})")]
    if bounds is None:
        return [_skipped("C1", "the map stores no playable bounds")]
    out = []
    for obj in ctx.document.objects:
        x, y = obj.position[:2]
        if not _inside(bounds, x, y):
            out.append(_object_finding("C1", "warning", CONFIDENCE["C1"],
                                       f"Object {obj.objectid} lies outside the playable bounds", (obj,)))
    return out


def _c2(ctx):
    document = ctx.document
    if ctx.kind != "land" or document.heights is None:
        return [_skipped("C2", "only land objects sit on the ground")]
    from .templates import is_flying_type, layer_z_adjust
    xml = ctx.types.xml
    adjusts = {}
    flying_by_crc: dict[int, bool] = {}

    def is_flying(type_crc: int) -> bool:
        if type_crc not in flying_by_crc:
            name: str | None = ctx.types.lookup(type_crc)[0]
            flying_by_crc[type_crc] = xml is not None and name is not None and is_flying_type(xml, name)
        return flying_by_crc[type_crc]

    def adjust(type_crc):
        if type_crc not in adjusts:
            name = ctx.types.lookup(type_crc)[0]
            value = None
            if xml is not None and name is not None:
                try:
                    value = layer_z_adjust(xml, name)
                except Exception:
                    value = None
            adjusts[type_crc] = value
        return adjusts[type_crc]
    out = []
    tolerance = ctx.tolerance
    objects = document.objects
    grounds = ground_heights(document, [obj.position[:2] for obj in objects])
    deck_offsets: dict[int, float] = _measure_bridge_deck_offsets(document)
    for index, obj in enumerate(objects):
        if index % 256 == 0:
            ctx.check()
        if obj.objectid in deck_offsets:
            out.extend(_judge_bridge_deck(obj, deck_offsets[obj.objectid], tolerance))
            continue
        # every agent-placed bird read 50 below; fliers never sit on the ground (templates.FLYING_MOVEMENT_CLASS).
        if is_flying(obj.type_crc):
            continue
        z = obj.position[2]
        base = grounds[index]
        known = adjust(obj.type_crc)
        offset = z - base - (known or 0.)
        unknown = "" if known is not None else " (Layer_Z_Adjust unknown without the type in the game XML: taken as 0)"
        if offset < -tolerance:
            out.append(_object_finding("C2", "warning", CONFIDENCE["C2"],
                                       f"Object {obj.objectid} sits {-offset:.1f} below the ground plus its "
                                       f"Layer_Z_Adjust (tolerance {tolerance:g}){unknown}", (obj,)))
        elif offset > FLOATING_LIMIT:
            out.append(_object_finding("C2", "info", CONFIDENCE["C2"],
                                       f"Object {obj.objectid} floats {offset:.1f} above the ground plus its "
                                       f"Layer_Z_Adjust{unknown}", (obj,)))
    return out


def _measure_bridge_deck_offsets(document: "MapDocument") -> dict[int, float]:
    """Each place_bridge deck's walk surface over the higher ground at its two ends, where its graded abutments
    carry it, by object id. place_bridge sets a bridge's z to its deck less the walk height, so judging the object's
    z against the ground under it buries every walkable bridge. Editor-made maps record
    no decks, so C2 judges them as before."""
    # Lint also runs on bare synthetic map views that carry no sidecar, as _read_bridged_river_view allows.
    extra: tuple[tuple[str, str], ...] = getattr(getattr(document, "sidecar", None), "extra", ())
    if not any(key == sidecar.AGENT_BRIDGE_DECKS_KEY for key, _ in extra):
        return {}
    # Loaded only here: the agent package takes seconds to import, which a map without deck records never pays.
    from .agent import bridge_decks
    offsets: dict[int, float] = {}
    for deck in bridge_decks.find_recorded_decks(document):
        half_span: np.ndarray = np.asarray(deck.direction) * deck.span_world * bridge_decks.HALF_RATIO
        deck_ends: list[np.ndarray] = [np.asarray(deck.midpoint) - half_span, np.asarray(deck.midpoint) + half_span]
        offsets[deck.object_id] = deck.surface_world - float(ground_heights(document, deck_ends).max())
    return offsets


def _judge_bridge_deck(bridge: "ObjectInfo", deck_offset_world: float, tolerance: float) -> list[Finding]:
    """C2 for a recorded bridge: its deck buried in or floating over its abutments, by the same limits as any object."""
    if deck_offset_world < -tolerance:
        return [_object_finding("C2", "warning", CONFIDENCE["C2"],
                                f"Bridge {bridge.objectid}'s deck sits {-deck_offset_world:.1f} below its abutments "
                                f"(tolerance {tolerance:g})", (bridge,))]
    if deck_offset_world > FLOATING_LIMIT:
        return [_object_finding("C2", "info", CONFIDENCE["C2"],
                                f"Bridge {bridge.objectid}'s deck floats {deck_offset_world:.1f} above its abutments",
                                (bridge,))]
    return []


def ground_heights(document, points):
    """object_fields.ground_height for many (x, y) at once: the bilinear
    terrain height of the four cells around each point."""
    from .terrain import CELL_SIZE
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    heights = document.heights
    h, w = heights.shape
    gx = np.clip(points[:, 0] / CELL_SIZE, 0, w - 1)
    gy = np.clip(points[:, 1] / CELL_SIZE, 0, h - 1)
    ix, iy = gx.astype(np.intp), gy.astype(np.intp)
    jx, jy = np.minimum(ix + 1, w - 1), np.minimum(iy + 1, h - 1)
    tx, ty = gx - ix, gy - iy
    scale = document.height_scale
    c00 = heights[iy, ix].astype(np.float32) * scale
    c10 = heights[iy, jx].astype(np.float32) * scale
    c01 = heights[jy, ix].astype(np.float32) * scale
    c11 = heights[jy, jx].astype(np.float32) * scale
    return (1 - ty) * ((1 - tx) * c00 + tx * c10) + ty * ((1 - tx) * c01 + tx * c11)


def _c3(ctx):
    xml = ctx.types.xml
    if xml is None:
        return [_skipped("C3", "no game XML is loaded, so no type can be looked up")]
    known = ctx.types.catalogue_crcs()
    missing = {}
    for obj in ctx.document.objects:
        if obj.type_crc not in known:
            missing.setdefault(obj.type_crc, []).append(obj)
    out = []
    for type_crc, objects in missing.items():
        name = ctx.types.lookup(type_crc)[0]
        label = f"{name} (0x{type_crc:08X})" if name else f"0x{type_crc:08X}"
        count = len(objects)
        out.append(_object_finding("C3", "warning", CONFIDENCE["C3"],
                                   f"Type {label} is not in the loaded game XML: {count} object"
                                   f"{'s' if count != 1 else ''}. The game loaded a skirmish with an "
                                   f"unknown prop type without crashing (one case, 2026-10-23); other "
                                   f"classes are untested (E6)", objects))
    return out


# The owner warnings the marker report gives without a faction list.
FACTION_FREE_OWNER_CODES = ("eaw-player-0",)


def _c4(ctx):
    """An owner past the faction list (error), then the marker classifier's
    owner warnings (ruling G1: a non-Neutral Team marker, a
    non-Neutral Team spawn marker, a faction-owned reinforcement point or
    pad on a FoC land map; E2 c: an EaW-layout start whose owner owns no
    Player_0 spawn marker), each with its own confidence. Without the game
    XML the faction checks are Skipped; the EaW warning, which needs no
    faction list, is still listed."""
    factions = ctx.types.factions
    marker = ctx.marker
    by_id = {obj.objectid: obj for obj in ctx.document.objects}
    if factions is None:
        # The EaW-layout warning needs no faction list (start_markers matches by type CRC): kept.
        out = [_skipped("C4", "no game XML is loaded, so the faction list is unknown")]
        for warning in marker.warnings:
            if warning.code in FACTION_FREE_OWNER_CODES:
                objects = [by_id[oid] for oid in warning.objectids if oid in by_id]
                out.append(_object_finding("C4", "warning", warning.confidence, warning.message, objects))
        return out
    out = []
    for row in marker.rows:
        obj = by_id.get(row.objectid)
        if obj is None or row.owner is None:
            continue
        if row.owner >= len(factions):
            out.append(_object_finding(
                "C4", "error", CONFIDENCE["C4"],
                f"{row.name} ({row.objectid}) is owned by player {row.owner}, past the {len(factions)} "
                f"factions of the game data", (obj,)))
    for warning in marker.warnings:
        if warning.code in gameplay.OWNER_CODES:
            objects = [by_id[oid] for oid in warning.objectids if oid in by_id]
            out.append(_object_finding("C4", "warning", warning.confidence, warning.message, objects))
    return out


C5_CODES = ("start-gap", "start-duplicate", "player-count", gameplay.TEAM_REINFORCEMENT_CODE,
            "team-station", "team-spawn", "spawn-without-start",     # on space (M9 Decision 1)
            "arrival-blocked", "arrival-damaging")                   # on space (M9 Decision 3)


def _c5(ctx):
    marker = ctx.marker
    by_id = {obj.objectid: obj for obj in ctx.document.objects}
    out = []
    for warning in (*marker.warnings, *gameplay.find_team_reinforcement_gaps(marker)):
        if warning.code not in C5_CODES:
            continue      # owners and bounds are C4 and C1
        objects = [by_id[oid] for oid in warning.objectids if oid in by_id]
        out.append(_object_finding("C5", "warning", warning.confidence, warning.message, objects))
    return out


def _labels(mask):
    """4-connected component labels of ``mask`` [iy, ix] (-1 where closed)."""
    height, width = mask.shape
    labels = np.full(mask.shape, -1, dtype=np.int32)
    flat_mask = mask.ravel()
    flat_labels = labels.ravel()
    current = 0
    for start in np.flatnonzero(flat_mask):
        if flat_labels[start] >= 0:
            continue
        stack = [int(start)]
        flat_labels[start] = current
        while stack:
            p = stack.pop()
            iy, ix = divmod(p, width)
            for q, ok in ((p - 1, ix > 0), (p + 1, ix < width - 1), (p - width, iy > 0), (p + width, iy < height - 1)):
                if ok and flat_mask[q] and flat_labels[q] < 0:
                    flat_labels[q] = current
                    stack.append(q)
        current += 1
    return labels


def _reaches(mask, labels, region, vertex, component):
    """Is ``vertex`` connected to the open ``component`` over the open
    vertices plus the object's own released cells ``region`` (the balance
    report's layer for a search to it)? A path may enter the region, cross
    other open components and enter it again: the region's cells and the
    open components they touch are the graph."""
    height, width = mask.shape
    region = {cell for cell in region if not mask[cell[1], cell[0]]}
    touching = {}        # region cell -> the open labels next to it
    by_label = {}        # open label -> the region cells next to it
    for ix, iy in region:
        found = set()
        for nx, ny in ((ix - 1, iy), (ix + 1, iy), (ix, iy - 1), (ix, iy + 1)):
            if 0 <= nx < width and 0 <= ny < height and mask[ny, nx]:
                found.add(int(labels[ny, nx]))
        touching[(ix, iy)] = found
        for label in found:
            by_label.setdefault(label, []).append((ix, iy))
    seen_labels, seen_cells, stack = set(), set(), []

    def visit_label(label):
        if label not in seen_labels:
            seen_labels.add(label)
            stack.extend(by_label.get(label, ()))

    if mask[vertex[1], vertex[0]]:
        visit_label(int(labels[vertex[1], vertex[0]]))
    elif vertex in region:
        stack.append(vertex)
    while stack:
        if component in seen_labels:
            return True
        cell = stack.pop()
        if cell in seen_cells:
            continue
        seen_cells.add(cell)
        for label in touching[cell]:
            visit_label(label)
        ix, iy = cell
        for neighbour in ((ix - 1, iy), (ix + 1, iy), (ix, iy - 1), (ix, iy + 1)):
            if neighbour in region and neighbour not in seen_cells:
                stack.append(neighbour)
    return component in seen_labels


def _c6(ctx):
    document = ctx.document
    if ctx.kind == "space":
        return [_skipped("C6", "space maps have no passability grid")]
    if getattr(document, "passability", None) is None:
        return [_skipped("C6", "the map stores no passability grid")]
    cls = balance.DEFAULT_CLASS
    inputs = balance.prepare(document, ctx.provider, cls, types=ctx.types, marker=ctx.marker)
    if not inputs.starts or inputs.starts[0][0] != 0:
        # Spec C6 measures from start 0; another team never stands in for it.
        return [_skipped("C6", "Team_00 has no base marker, so there is no start 0 to measure reachability from")]
    ctx.check()
    codes_ok = balance.crossable(inputs.passability, cls)
    base = codes_ok & ~(inputs.block_count > 0)
    height, width = base.shape

    def released(oid):
        return frozenset((ix, iy) for ix, iy in inputs.own.get(oid, ())
                         if 0 <= ix < width and 0 <= iy < height and codes_ok[iy, ix]
                         and inputs.block_count[iy, ix] == 1)
    team0, oid0, x0, y0 = inputs.starts[0]
    mask = base.copy()
    for ix, iy in released(oid0):
        mask[iy, ix] = True
    source = balance.attach(mask, x0, y0)
    by_id = {obj.objectid: obj for obj in document.objects}
    label = balance.class_label(cls)
    if source is None:
        obj = by_id.get(oid0)
        return [_object_finding("C6", "warning", CONFIDENCE["C6"],
                                f"Team_{team0:02d}'s start has no crossable vertex within "
                                f"{balance.ATTACH_RADIUS:g} units ({label})", (obj,) if obj else ())]
    labels = _labels(mask)
    ctx.check()
    component = labels[source[1], source[0]]
    kinds = {oid: kind for oid, kind, *_ in inputs.targets}
    teams = {oid: team for team, oid, *_ in inputs.starts}
    spawn_teams: dict[int, int] = {row.objectid: row.team for row in ctx.marker.rows
                                   if gameplay.TEAM_SPAWN_PATTERN.match(row.name)}
    spawns: list[tuple[int, float, float]] = [(row.objectid, *row.position[:2]) for row in ctx.marker.rows
                                              if row.objectid in spawn_teams]
    out = []
    for oid, x, y in [(oid, x, y) for _t, oid, x, y in inputs.starts[1:]] + [(oid, x, y) for oid, _k, x, y in
                                                                              inputs.targets] + spawns:
        # Starting squads appear at the spawn marker itself, so attaching it within balance.ATTACH_RADIUS would pass
        # one standing on a Steep knoll beside open ground.
        if oid in spawn_teams and not _is_on_crossable_vertex(codes_ok, x, y):
            obj = by_id.get(oid)
            out.append(_object_finding("C6", "warning", CONFIDENCE["C6"],
                                       f"Team_{spawn_teams[oid]:02d} spawn marker {oid} stands on ground its squads "
                                       f"cannot cross ({label})", (obj,) if obj else ()))
            continue
        cells = released(oid)
        vertex = balance.attach(mask, x, y, cells)
        reached = vertex is not None and _reaches(mask, labels, cells, vertex, component)
        if reached:
            continue
        if oid in teams:
            what = f"Team_{teams[oid]:02d}'s start"
        elif oid in spawn_teams:
            what = f"Team_{spawn_teams[oid]:02d} spawn marker {oid}"
        else:
            what = f"{gameplay.KIND_LABELS[kinds[oid]]} {oid}"
        obj = by_id.get(oid)
        out.append(_object_finding("C6", "warning", CONFIDENCE["C6"],
                                   f"{what} is not reachable from Team_{team0:02d}'s start ({label})",
                                   (obj,) if obj else ()))
    return out


def _is_on_crossable_vertex(codes_ok: np.ndarray, x: float, y: float) -> bool:
    """Is the terrain vertex nearest world (x, y) crossable? False off the map."""
    if not np.isfinite((x, y)).all():
        return False
    ix: int = round(x / balance.STEP)
    iy: int = round(y / balance.STEP)
    height, width = codes_ok.shape
    return 0 <= ix < width and 0 <= iy < height and bool(codes_ok[iy, ix])


def _c7(ctx):
    document = ctx.document
    error = (getattr(document, "errors", None) or {}).get("zones")
    if error:
        return [_unreadable("C7", f"the AI zones are not readable ({error})")]
    zones = getattr(document, "zones", None)
    if zones is None:
        return [_skipped("C7", "the map stores no AI zone list")]
    out = []
    for index, zone in enumerate(zones):
        if zone.connections:
            continue
        name = zone.name or f"zone {index}"
        centre = zone.centre
        out.append(Finding("C7", "warning", CONFIDENCE["C7"], f"AI zone {name} has no connections", (),
                           None if centre is None else (float(centre[0]), float(centre[1]))))
    return out


def _c8(ctx):
    document = ctx.document
    if ctx.kind == "space":
        return [_skipped("C8", "space maps have no rivers or passability")]
    if getattr(document, "passability", None) is None:
        return [_skipped("C8", "the map stores no passability grid")]
    error = (getattr(document, "errors", None) or {}).get("tracks")
    if error:
        return [_unreadable("C8", f"the tracks are not readable ({error})")]
    if getattr(document, "tracks", None) is None:
        return [_skipped("C8", "the map stores no track list")]
    from . import fields
    try:
        tracks = kernel.import_kernel_module("ted_tracks").read_tracks(fields.view(document).ted).tracks
    except Exception as exc:
        return [_unreadable("C8", f"the tracks are not readable ({kernel.error_message(exc)})")]
    river = kernel.import_kernel_module("ted_river_passability")
    passability = document.passability
    height, width = passability.shape
    bridged: BridgedRiverView | None = _read_bridged_river_view(document)
    wet_level_world: float | None = _read_wet_river_level_world(document)
    out = []
    for index, track in enumerate(tracks):
        if track.properties.track_type != 2:
            continue
        try:
            cells = _river_cells(river, track, width, height)
        except Exception as exc:
            out.append(Finding("C8", "info", CONFIDENCE["C8"],
                               f"Skipped river track {index}: its cells are not readable "
                               f"({kernel.error_message(exc)})", unreadable=True))
            continue
        if not cells:
            continue
        rows, columns = np.asarray(cells, dtype=np.intp).T
        if bridged is not None:
            # A live deck's causeway, its skirt too, is raised ground on purpose: units cross the river there.
            off_causeway: np.ndarray = ~bridged.causeway_cells[rows, columns]
            rows, columns = rows[off_causeway], columns[off_causeway]
        dry = passability[rows, columns] != WATER
        judged_count, judged_cells, remedy = len(cells), "ribbon cells", "Apply river passability writes it"
        if wet_level_world is not None:
            # Where carve_path planned the water, the water is the river, not the ribbon: it codes the ground under
            # its table, and shipped ribbons stand over the table on banks coded by slope.
            is_under = document.heights[rows, columns].astype(np.float64) * document.height_scale < wet_level_world
            dry &= is_under
            judged_count, judged_cells = int(is_under.sum()), "ribbon cells under the water table"
            remedy = "carve_path River writes it; undo and carve again"
        count = int(dry.sum())
        if count:
            x, y = float(columns[dry].mean()) * sidecar.CELL, float(rows[dry].mean()) * sidecar.CELL
            out.append(Finding("C8", "warning", CONFIDENCE["C8"],
                               f"River track {index}: {count} of {judged_count} {judged_cells} lack the Water code "
                               f"({remedy})", (), (x, y)))
        if bridged is not None:
            out.extend(_judge_bridged_ribbon(index, rows, columns, passability, bridged))
    return out


def _read_wet_river_level_world(document: "MapDocument") -> float | None:
    """The rendered water table on a map whose sidecar stores a River path with the River track (one carve_path
    planned water for); None elsewhere, so editor-made maps keep the ribbon rule. A draped stream on a map with no
    table stands over no water: -inf, so none of its ribbon is judged (shipped Dantooine's ribbon is 91% Clear)."""
    stored_paths: tuple[paths.StoredPath, ...] = getattr(getattr(document, "sidecar", None), "paths", ())
    if not any(path.recipe.track == paths.RIVER_TRACK for path in stored_paths):
        return None
    # Loaded only here: the agent package takes seconds to import, which a map without a stored River never pays.
    from .agent import reference
    from .agent.draped_streams import is_draped_stream
    level_world: float | None = reference.read_water_level_world(document)
    if level_world is None and any(is_draped_stream(path.recipe) for path in stored_paths):
        return -np.inf
    return level_world


@dataclass(frozen=True)
class BridgedRiverView:
    """What C8 also reads on a map whose sidecar holds place_bridge deck records (an agent-built map). Editor-made
    maps hold none, so C8 judges them exactly as before."""
    causeway_cells: np.ndarray        # vertices under a live recorded deck or its causeway's falloff skirt
    heights_world: np.ndarray
    water_level_world: float | None   # None while water does not render


def _read_bridged_river_view(document: "MapDocument") -> BridgedRiverView | None:
    extra: tuple[tuple[str, str], ...] = getattr(getattr(document, "sidecar", None), "extra", ())
    if not any(key == sidecar.AGENT_BRIDGE_DECKS_KEY for key, _ in extra):
        return None
    # Loaded only here: the agent package takes seconds to import, which a map without deck records never pays.
    from .agent import bridge_decks, reference, tools_terrain
    causeway_cells: np.ndarray = np.zeros(document.heights.shape, dtype=bool)
    for deck in bridge_decks.find_recorded_decks(document):
        # the skirt rows beside two decks stood over the water table, 15 false dry-ribbon cells.
        causeway_cells |= tools_terrain.find_causeway_region(document, deck)
    return BridgedRiverView(causeway_cells,
                            document.heights.astype(np.float64) * document.height_scale,
                            reference.read_water_level_world(document))


def _judge_bridged_ribbon(index: int, rows: np.ndarray, columns: np.ndarray, passability: np.ndarray,
                          bridged: BridgedRiverView) -> list[Finding]:
    """A river's off-deck ribbon cells that are dry ground on an agent-built map: standing over the water table, or
    Clear."""
    findings: list[Finding] = []
    named: tuple[tuple[np.ndarray, str], ...] = (
        (passability[rows, columns] == CLEAR, "are Clear with no bridge deck over them, a crossing no bridge "
                                              "stands on"),)
    if bridged.water_level_world is not None:
        is_above: np.ndarray = bridged.heights_world[rows, columns] > bridged.water_level_world
        named += ((is_above, f"stand above the water table at {bridged.water_level_world:g}, dry ground under the "
                             "river"),)
    for flagged, reason in named:
        count: int = int(flagged.sum())
        if not count:
            continue
        position: tuple[float, float] = (float(columns[flagged].mean()) * sidecar.CELL,
                                         float(rows[flagged].mean()) * sidecar.CELL)
        findings.append(Finding("C8", "warning", CONFIDENCE["C8"],
                                f"River track {index}: {count} ribbon cells off its bridges {reason}", (), position))
    return findings


def _c9(ctx):
    if getattr(ctx.document, "lighting_stale", False):
        return [Finding("C9", "warning", CONFIDENCE["C9"],
                        "The lighting bake is stale: the heights changed since it was baked")]
    return []


def _c10(ctx):
    document = ctx.document
    if ctx.mod_root is None:
        return [_skipped("C10", "no mod folder is set, so there is no lobby preview path")]
    if getattr(document, "path", None) is None:
        return [_skipped("C10", "the map has no file name yet (save it first)")]
    from .preview import preview_path
    try:
        path = preview_path(document, ctx.mod_root)
    except ValueError as exc:
        return [_skipped("C10", kernel.error_message(exc))]
    if path.exists():
        return []
    return [Finding("C10", "info", CONFIDENCE["C10"],
                    f"No lobby preview at {path} (the game reads it by the map's file name)")]


_RIVER_CELLS = {}      # (track bytes, width, height) -> cells, the last few tracks read


def _river_cells(river, track, width, height):
    """river_cells_for_track, kept by the track's bytes (~80 ms a river
    on a large map, so an unchanged river is not walked again)."""
    key = (track.chunk.to_bytes(), width, height)
    cells = _RIVER_CELLS.get(key)
    if cells is None:
        cells = tuple(river.river_cells_for_track(track, width, height))
        if len(_RIVER_CELLS) >= 16:
            _RIVER_CELLS.pop(next(iter(_RIVER_CELLS)))
        _RIVER_CELLS[key] = cells
    return cells


def _c11(ctx):
    """Symmetry under the live mirror mode: nothing while it is Off (so
    Check map's output is C1-C10's), every object counted, hidden ones too."""
    mode = ctx.mirror
    if mode == "Off":
        return []
    document = ctx.document
    heights = getattr(document, "heights", None)
    unreadable = input_unreadable(document, "frame", "objects")
    if unreadable:
        return [_unreadable("C11", unreadable)]       # the frame first: an unknown kind is never space
    if ctx.kind == "space":
        return [_skipped("C11", "space maps have no mirror grid")]
    unreadable = input_unreadable(document, "height")
    if unreadable:
        return [_unreadable("C11", unreadable)]
    if heights is None:
        return [_unreadable("C11", "the heightfield is unreadable")]       # a land map always has one
    height, width = heights.shape
    usable, reason = symmetry.available(mode, width, height)
    if not usable:
        return [_skipped("C11", reason)]
    objects = {}
    rows = []
    for obj in document.objects:
        name = ctx.types.lookup(obj.type_crc)[0]
        objects[obj.objectid] = (obj, name)
        rows.append((obj.objectid, symmetry_check.match_key(name, obj.type_crc),
                     float(obj.position[0]), float(obj.position[1])))
    ctx.check()
    report = symmetry_check.compute(heights, getattr(document, "layers", None), rows, mode,
                                    object_tolerance=ctx.symmetry_tolerance,
                                    height_tolerance=ctx.symmetry_height_tolerance)
    ctx.check()
    confidence = CONFIDENCE["C11"]
    out = []
    for objectid, _k in report.unmatched:
        obj, name = objects[objectid]
        label = name or f"Type 0x{obj.type_crc:08X}"
        out.append(_object_finding("C11", "warning", confidence,
                                   f"{label} ({objectid}) has no mirrored counterpart within "
                                   f"{ctx.symmetry_tolerance:g} units ({mode} mirror)", (obj,)))
    if report.uncertain:
        out.append(Finding("C11", "info", confidence,
                           f"{len(report.uncertain)} objects of types with no name were not compared: another "
                           f"team's Team_NN object may be their image (load the game data)",
                           tuple(report.uncertain)))
    patches = symmetry_check.terrain_patches(report, symmetry.HALF_SOURCES[mode][0])
    for count, (x, y) in patches[:symmetry_check.MAX_TERRAIN_FINDINGS]:
        out.append(Finding("C11", "warning", confidence,
                           f"{count} vertices around ({x:.0f}, {y:.0f}) differ from their {mode} mirror image "
                           f"(heights by more than {ctx.symmetry_height_tolerance} steps, or slots)", (),
                           (float(x), float(y))))
    extra = len(patches) - symmetry_check.MAX_TERRAIN_FINDINGS
    if extra > 0:
        out.append(Finding("C11", "info", confidence,
                           f"{extra} more patches differ (the Symmetry differences layer shows every vertex)"))
    return out


def _c12(ctx):
    """Each start's opening view (E9) at CHECK_SIZE under the game camera
    (E8): a warning when less than MIN_INSIDE of it lies inside the playable
    bounds. A start the opening says gets no starting units (ruling
    G2: no usable spawn marker; E2 c: an EaW start with no Player_0 marker)
    has an info note first, bounds or not.
    Silent without starts (C5 reports them)."""
    document, table = ctx.document, ctx.tactical_table
    found = tactical.openings(document, ctx.types.factions)
    if not found:
        return []
    notes = {}
    for op in found:
        if op.units_note:
            ids = () if op.start_objectid is None else (op.start_objectid,)
            notes[op.key] = Finding("C12", "info", op.units_confidence, op.units_note, ids,
                                    (float(op.state.x), float(op.state.y)))
    try:
        bounds = document.playable_bounds()
    except Exception as exc:
        return [*notes.values(),
                _unreadable("C12", f"the playable bounds are unreadable ({kernel.error_message(exc)})")]
    if bounds is None:
        return [*notes.values(), _skipped("C12", tactical.NO_BOUNDS)]
    # Every opening's message ends with it when the camera values are the built-in ones.
    built_in = tactical.built_in_note(table)
    out = []
    for op in found:
        ctx.check()
        if op.key in notes:
            out.append(notes[op.key])
        state = op.state
        footprint = tactical.view_footprint(state, table, document, tactical.CHECK_SIZE)
        position = (float(state.x), float(state.y))
        # An opening at the map camera has no anchor object: its findings select the start.
        anchor = op.anchor_objectid if op.anchor_objectid is not None else op.start_objectid
        ids = () if anchor is None else (anchor,)
        if not footprint.polygon or footprint.inside is None:
            out.append(Finding("C12", "info", op.confidence,
                               f"Skipped: {op.start_label}'s opening view could not be computed "
                               f"({footprint.reason})" + built_in, ids, position))
            continue
        inside = footprint.inside
        if inside < tactical.MIN_INSIDE:
            d, p = tactical.distance_at(table, state.zoom), tactical.pitch_at(table, state.zoom)
            out.append(Finding("C12", "warning", op.confidence,
                               f"{op.label}: only {inside:.0%} of the opening view lies inside the playable bounds "
                               f"(a 16:9 view at distance {d:.0f}, pitch {p:.0f})" + built_in, ids, position))
    return out


def _attacker_entries(document: "MapDocument") -> list["ObjectInfo"]:
    entry_crc: int = kernel.import_kernel_module("crc").eaw_crc32(gameplay.ENTRY_NAME)
    return [placed for placed in document.objects if placed.type_crc == entry_crc]


def _campaign_destinations(ctx: Context) -> Iterator[tuple["ObjectInfo", str]]:
    crc = kernel.import_kernel_module("crc").eaw_crc32
    # Known marker CRCs work even when no game XML or name catalogue is loaded.
    known_names: dict[int, str] = {
        crc(name): name for name in (
            *(gameplay.GC_MARKER_TYPES[kind] for kind in CAMPAIGN_REACHABILITY_KINDS),
            "Reinforcement_Point", *gameplay.REINFORCEMENT_CAP_TYPES, *gameplay.FACTION_POINT_NAMES,
        )
    }
    for placed in ctx.document.objects:
        known_name: str | None = known_names.get(placed.type_crc)
        if known_name is not None:
            yield placed, known_name
            continue
        name: str | None = ctx.types.lookup(placed.type_crc)[0]
        # Team_NN_Reinforcement_Point markers belong to the skirmish layout, so the campaign rules skip them.
        if name and name.upper().startswith(gameplay.REINFORCEMENT_PREFIX):
            yield placed, name


def _c13(ctx: Context) -> list[Finding]:
    entries: list["ObjectInfo"] = _attacker_entries(ctx.document)
    if len(entries) == 1:
        return []
    return [_object_finding("C13", "error", CONFIDENCE["C13"],
                            f"Expected exactly one {gameplay.ENTRY_NAME}, found {len(entries)}", entries)]


def _c14(ctx: Context) -> list[Finding]:
    entries: list["ObjectInfo"] = _attacker_entries(ctx.document)
    if len(entries) != 1:
        # C13 reports why there is no unique origin for the reachability check.
        return []
    passability: np.ndarray | None = ctx.document.passability
    if passability is None:
        return [_skipped("C14", "the map stores no passability grid")]
    destinations: list[tuple["ObjectInfo", str]] = list(_campaign_destinations(ctx))
    if not destinations:
        return []

    mask: np.ndarray = balance.crossable(passability, balance.DEFAULT_CLASS)
    source: tuple[int, int] | None = balance.attach(mask, *entries[0].position[:2])
    labels: np.ndarray | None = None
    component = -1
    if source is not None:
        labels = _labels(mask)
        component = int(labels[source[1], source[0]])
    ctx.check()
    findings: list[Finding] = []
    for placed, name in destinations:
        x_world, y_world = placed.position[:2]
        message: str = f"{name} at ({x_world:g}, {y_world:g}) is unreachable from the attacker entry"
        if labels is not None:
            vertex: tuple[int, int] | None = balance.attach(mask, x_world, y_world)
            if vertex is not None and _reaches(mask, labels, (), vertex, component):
                continue
        else:
            message += f" (no crossable vertex within {balance.ATTACH_RADIUS:g} world units of the entry)"
        findings.append(_object_finding("C14", "error", CONFIDENCE["C14"], message, (placed,)))
    return findings


def _c15(ctx: Context) -> list[Finding]:
    findings: list[Finding] = []
    # The game reads the reinforcement cap from the type name (generic or faction, Plus1 to Plus10), so only a type
    # without the _Cap suffix has none.
    for placed, name in _campaign_destinations(ctx):
        type_name: str = name.upper()
        if type_name.startswith(gameplay.REINFORCEMENT_PREFIX) and not type_name.endswith(_CAP_SUFFIX):
            findings.append(_object_finding("C15", "warning", CONFIDENCE["C15"],
                                           f"{name} has no recognized campaign reinforcement cap", (placed,)))
    return findings


CHECKS = {"C1": _c1, "C2": _c2, "C3": _c3, "C4": _c4, "C5": _c5, "C6": _c6, "C7": _c7, "C8": _c8,
          "C9": _c9, "C10": _c10, "C11": _c11, "C12": _c12, "C13": _c13, "C14": _c14, "C15": _c15}


def check_map(document, provider, *, mod_root=None, rules=RULES, cancelled=lambda: False, types=None,
              marker=None, tolerance=BURIED_TOLERANCE, mirror="Off",
              symmetry_tolerance=symmetry_check.OBJECT_TOLERANCE,
              symmetry_height_tolerance=symmetry_check.HEIGHT_TOLERANCE, tactical_table=None):
    """The findings of ``rules`` on ``document`` (Decision 15), in rule
    order. ``types`` (a gameplay.TypeTable) and ``marker`` (its marker
    report) may be passed already read; ``tolerance`` is C2's
    check_buried_tolerance; ``mirror`` and the two symmetry tolerances are
    C11's; ``tactical_table`` is C12's game camera (None: the built-in one
    of the map's kind). Raises Cancelled when ``cancelled()`` turns true."""
    ctx = Context(document, provider, types=types, marker=marker, mod_root=mod_root, tolerance=tolerance,
                  cancelled=cancelled, mirror=mirror, symmetry_tolerance=symmetry_tolerance,
                  symmetry_height_tolerance=symmetry_height_tolerance, tactical_table=tactical_table)
    findings = []
    for rule in ordered(rules):
        findings.extend(run_rule(ctx, rule))
    return tuple(findings)


def ordered(rules):
    """``rules`` in RULES order; an unknown rule is refused."""
    unknown = [rule for rule in rules if rule not in CHECKS]
    if unknown:
        raise ValueError(f"Unknown check rule {unknown[0]}")
    return [rule for rule in RULES if rule in rules]


def run_rule(ctx, rule):
    """The findings of one rule (the Check panel runs one per idle turn)."""
    ctx.check()
    # Space campaign maps hold a Defending Forces Position but never an attacker entry; the campaign rules are land's.
    is_land_campaign: bool = ctx.kind != "space" and gameplay.campaign_map(ctx.document)
    if rule in CAMPAIGN_RULES and not is_land_campaign:
        return []
    reason = input_unreadable(ctx.document, *RULE_INPUTS.get(rule, ()))
    if reason:
        return [_unreadable(rule, reason)]
    try:
        return list(CHECKS[rule](ctx))
    except Cancelled:
        raise
    except Exception as exc:     # one rule failing never hides the others
        return [Finding(rule, "info", CONFIDENCE.get(rule, "OBSERVED"),
                        f"Skipped: the rule failed ({kernel.error_message(exc)})")]


def summary(findings):
    """"2 errors, 3 warnings, 1 info" (skipped rules count as info)."""
    counts = [sum(1 for f in findings if f.severity == severity) for severity in SEVERITIES]
    return (f"{counts[0]} error{'s' if counts[0] != 1 else ''}, "
            f"{counts[1]} warning{'s' if counts[1] != 1 else ''}, {counts[2]} info")


def sort_key(finding):
    """Errors, then warnings, then info; rule order within a severity."""
    return (SEVERITIES.index(finding.severity), RULES.index(finding.rule))
