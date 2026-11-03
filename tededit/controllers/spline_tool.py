"""The Objects Spline mode (W3): props along a centripetal Catmull-Rom.

Clicks add control points, a drag on a point moves it and Ctrl+click on a
point removes it; Enter (or the Apply command) places every previewed
object as one undo entry, "Place along spline", and Esc cancels.

The preview is rebuilt when its inputs change (the points, the settings, the
map), never per hover, and never calls the kernel. ``prepare`` reads what it
needs (the map's editability, terrain, passability and playable bounds; each
type's footprint and default interval) into retained inputs: at idle in the
Spline mode and after the game data or the template catalogue changes, when
a type is chosen and after each map edit. ``_preview`` generates the plan
and the overlay from those alone.
Fixed height (the wall mode, QoL backlog row 3.1a) places every object at
one world z, the typed Height or else the terrain under the first control
point, instead of the terrain under each object; on land only.
Random choices (jitter, random headings, palette types) come from
``seeded.rng_for(spline_seed, gesture)``, the gesture numbered when the
first point is placed, so the preview is exactly what Enter places.
"""

import math
import zlib

import numpy as np

from ..document import footprint_refusal
from .. import kernel, seeded, splines, symmetry
from ..gameplay import team_of
from ..palette import Palette
from ..placement_tools import cell_free, footprint_cells, world_cell
from .object_tools import SplineOverlay

MODE = "Spline"
LABEL = "Place along spline"
HEADING_MODES = {"Along tangent": "tangent", "Random": "random", "Fixed": "fixed"}
CURVE_SAMPLES = 16
LIFT = 2.0
HANDLE_PIXELS = 12


def type_crc(choice):
    """A choice's type crc without the kernel (as the hover ghost reads it)."""
    if choice.type_crc is not None:
        return choice.type_crc
    return zlib.crc32(choice.name.upper().encode("ascii")) & 0xffffffff


class SplinePlan:
    """What Enter places: positions, headings and types, plus the counts the
    status reports."""

    def __init__(self, positions=(), headings=(), choices=(), dropped=0, skipped=0, step=None,
                 fallback=False, missing=0, mirrored=0, team=0, refusal="", z=None):
        self.refusal = refusal     # why Skip occupied cannot judge the cells (an unknown footprint)
        self.z = z                 # Fixed height: every object's world z; None follows the terrain
        self.positions, self.headings, self.choices = tuple(positions), tuple(headings), tuple(choices)
        self.dropped, self.skipped, self.missing = dropped, skipped, missing
        self.step, self.fallback = step, fallback
        self.mirrored, self.team = mirrored, team    # live mirror (W4): images placed, Team_NN skipped


class SplineTool:
    def __init__(self, controller):
        self.c = controller
        self.points = []           # world (x, y) control points
        self.hover = None          # the control point under the cursor (set by the routers)
        self.dragging = None       # the control point being dragged
        self.gesture = None        # the document gesture number, taken at the first point
        self._document = None      # the document the spline was started on
        self._overlay = None
        self._plan = SplinePlan()
        self._map = None           # (key, MapInputs): terrain, passability, blocked cells, bounds
        self._footprints = {}      # type crc -> raw footprint state (previews only)
        self._footprints_revision = None   # the document's footprint revision they were read at
        self._catalogue = None     # the game data and catalogue the footprints were read from
        self._choices = None       # (key, {upper name: TemplateChoice})
        self._editable = None      # (key, the map's objects are editable)
        self._edits = 0            # map edits and replacements seen (the retained inputs' epoch)
        self._idle = False         # an idle prepare is scheduled
        self._stale = False        # inputs changed under a drag; the preview is rebuilt when it ends
        self.applying = False

    # -- state ---------------------------------------------------------------

    def pending(self):
        return bool(self.points)

    def overlay(self):
        return self._overlay

    def plan(self):
        return self._plan

    def _active_document(self):
        """The map document when its objects can be edited; the answer is
        retained until the next map edit or replacement."""
        doc = self.c.session.map_document
        if doc is None:
            return None
        key = (id(doc), self._edits)
        if self._editable is None or self._editable[0] != key:
            self._editable = (key, doc.objects_editable)
        return doc if self._editable[1] else None

    def map_edited(self):
        """Any map edit (undo and redo of other edits included): the preview
        follows the terrain and the objects as they now are."""
        self._edits += 1
        if self.points and not self.applying and self.dragging is None:
            self.update()
        else:
            if self.points and self.dragging is not None:
                self._stale = True
            self.schedule_prepare()

    def map_replaced(self):
        """Another document: nothing retained from the last one is reused."""
        self._edits += 1
        self._map = self._editable = self._choices = None
        self._footprints = {}
        self.schedule_prepare()

    def types_changed(self):
        """The map's types changed: its map-source choices are read again
        (footprints belong to the catalogue, not the map)."""
        self._choices = None
        if self.points:
            self.update()
        else:
            self.schedule_prepare()

    def _catalogue_state(self):
        provider = self.c.provider
        return (getattr(self.c.host, "game_data", None), provider,
                *(getattr(provider, name, None) for name in ("xml", "index", "game", "names")))

    def _catalogue_current(self):
        state = self._catalogue
        return state is not None and all(a is b for a, b in zip(state, self._catalogue_state()))

    def catalogue_changed(self):
        """The host's game data or template catalogue may have changed (names,
        templates or the XML catalogue loaded): the footprints, palette types
        and blocked cells read from the old one are dropped and read again at
        idle, before the next gesture."""
        if self._catalogue_current():
            return
        self._drop_catalogue()
        self.schedule_prepare()

    def _drop_catalogue(self):
        self._catalogue = self._catalogue_state()
        self._footprints = {}
        self._choices = self._map = None

    def footprints_changed(self):
        """The host delivered footprints: the retained states and blocked
        cells are read again at idle, and a pending preview follows."""
        self._footprints, self._map = {}, None
        self.schedule_prepare()

    # -- retained inputs -----------------------------------------------------

    def schedule_prepare(self):
        """Read the retained inputs at the next idle turn (Spline mode only),
        so the first point's preview finds them ready."""
        if self._idle or self.c.get("mode") != MODE:
            return
        from ..ui.timers import call_later
        self._idle = True
        call_later(0, self.c, self._idle_prepare)

    def _idle_prepare(self):
        self._idle = False
        if self.c.get("mode") != MODE or self.applying:
            return
        try:
            self.prepare()
            if self.points:
                # A pending preview follows a catalogue that arrived; a dragged
                # one when the drag ends (the drag owns its per-move updates).
                if self.dragging is None:
                    self.update()
                else:
                    self._stale = True
        except Exception:
            pass  # an unreadable map reports when a point is placed (prepare runs again)

    def prepare(self, doc=None):
        """Read everything the preview needs from the document, the game data
        and the kernel into retained inputs; a no-op when they are current.
        Never called from preview generation (``_preview``)."""
        doc = self._active_document() if doc is None else doc
        if doc is None:
            return
        if not self._catalogue_current():
            self._drop_catalogue()            # a catalogue change nobody announced
        self._inputs(doc)
        candidates = []
        choice = self.c.get("placement_type")
        if choice is not None:
            candidates.append(choice)
            if self.c.provider is not None:
                self.c.line_step(choice)      # the default interval (Interval 0)
        pal = self.c.get("palette")
        if pal:
            catalogue = self._palette_choices()
            candidates.extend(catalogue[name.upper()] for name in pal.names if name.upper() in catalogue)
        for candidate in candidates:
            self._footprint(doc, type_crc(candidate))

    # -- gestures ------------------------------------------------------------

    def add_point(self, x, y):
        if not self.points:
            # The map's editability is read once, when the spline starts.
            doc = self._active_document()
            if doc is None:
                self.c.report("warning", "Open a map whose objects can be edited")
                return False
            self._document = doc
            self.gesture = doc.next_gesture()
        elif self._document is not self.c.session.map_document:
            self.cancel(quiet=True)
            return self.add_point(x, y)
        self.points.append((float(x), float(y)))
        self.update()
        return True

    def remove_point(self, index):
        if index is None or not 0 <= index < len(self.points) or self.dragging is not None:
            return False
        self.points.pop(index)
        self.hover = None
        if not self.points:
            return self.cancel(quiet=True) or True
        self.update()
        return True

    def remove_last(self):
        return self.remove_point(len(self.points) - 1) if self.points else False

    def begin_drag(self, index):
        if index is None or not 0 <= index < len(self.points):
            return False
        self.dragging = index
        return True

    def drag_to(self, x, y):
        if self.dragging is None:
            return False
        self.points[self.dragging] = (float(x), float(y))
        self.update()
        return True

    def end_drag(self):
        index, self.dragging = self.dragging, None
        self._refresh_stale()
        return index is not None

    def cancel_drag(self):
        """A drag cancelled from outside (focus loss): the point stays where
        it was dragged to; the spline stays pending."""
        self.dragging = None
        self._refresh_stale()

    def _refresh_stale(self):
        if self._stale and self.points:
            self.update()

    def cancel(self, quiet=False):
        had = bool(self.points) or self._overlay is not None
        self.points = []
        self.hover = self.dragging = self.gesture = self._document = None
        self._plan = SplinePlan()
        self._map = None
        if self._overlay is not None:
            self._overlay = None
            self.c.spline_changed.emit()
        if had:
            self.c.request_refresh()
            if not quiet:
                self.c.report("info", "Spline cancelled")
        self.schedule_prepare()      # ready for the next first point (Spline mode only)
        return had

    # -- preview -------------------------------------------------------------

    def _inputs(self, doc):
        """The document reads the preview needs, once per map edit (prepare)."""
        key = (id(doc), self._edits, id(doc.objects), doc.footprint_revision())
        if self._map is not None and self._map[0] == key:
            return self._map[1]
        land = doc.kind == "land" and doc.heights is not None
        if land:
            world = doc.heights.astype(np.float32) * doc.height_scale
            h, w = doc.heights.shape
            extent = (0.0, 0.0, (w - 1) * 20.0, (h - 1) * 20.0)
            bounds = doc.playable_bounds()
            # MapDocument.obstacle_cells over the retained footprints: a map
            # edit reads only the footprints of types new to the session. A
            # failed one leaves the cells unknown: Skip occupied refuses.
            blocked, refusal = set(), ""
            try:
                for obj in doc.objects:
                    dims = self._retained(doc, obj.type_crc) if obj.type_crc is not None else None
                    if dims:
                        blocked.update(footprint_cells(*obj.position[:2], obj.rotation[2], *dims))
            except kernel.WriteRefusal as exc:
                blocked, refusal = set(), kernel.error_message(exc)
        else:
            world, bounds, blocked, refusal = None, None, set(), ""
            extent = _space_extent(doc)
        inputs = dict(land=land, world=world, extent=extent, bounds=bounds, blocked=frozenset(blocked),
                      passability=doc.passability, refusal=refusal)
        self._map = (key, inputs)
        return inputs

    def _footprint(self, doc, crc):
        """The type's raw footprint state, read once per footprint revision
        (prepare warms it; it never raises): the preview's state only."""
        revision = doc.footprint_revision()
        if self._footprints_revision != revision:
            self._footprints, self._footprints_revision = {}, revision
        if crc not in self._footprints:
            self._footprints[crc] = doc.footprint_state(crc) if doc.kind == "land" else None
        return self._footprints[crc]

    def _retained(self, doc, crc):
        """The type's footprint for the preview: the retained state, a failed
        one refused with the document's reason. Never staged on: apply reads
        the current states through MapDocument.known_footprint."""
        state = self._footprint(doc, crc)
        refusal = footprint_refusal(crc, state)
        if refusal is not None:
            raise refusal
        return state

    def _palette_choices(self):
        provider = self.c.provider
        key = (id(provider), self.c._map_types)
        if self._choices is None or self._choices[0] != key:
            found = {}
            if provider is not None:
                for choice in provider.choices():
                    if provider.enabled(choice):
                        found.setdefault(choice.name.upper(), choice)
            self._choices = (key, found)
        return self._choices[1]

    def _types(self, rng, count):
        """The type of each position (None where it has none) and the count missing."""
        if self.c.get("spline_types") == "Palette":
            pal = self.c.get("palette") or Palette(())
            if not pal:
                return [None] * count, count
            catalogue = self._palette_choices()
            names = pal.choose(rng, count)
            choices = [catalogue.get(name.upper()) for name in names]
            return choices, sum(choice is None for choice in choices)
        choice = self.c.get("placement_type")
        if choice is None or self.c.provider is None or not self.c.provider.enabled(choice):
            return [None] * count, count
        return [choice] * count, 0

    def _compute(self, doc):
        c = self.c
        distinct = len({p for p in self.points})
        if distinct < 2:
            return SplinePlan()
        interval = c.get("spline_interval")
        fallback = False
        if interval <= 0:
            interval, fallback = c.line_step(c.get("placement_type"))
        rng = seeded.rng_for(c.get("spline_seed"), self.gesture or 0)
        mode = HEADING_MODES[c.get("spline_heading")]
        offset = c.get("spline_heading_offset")
        raw = splines.spline_positions(self.points, interval, jitter_along=c.get("spline_jitter_along"),
                                       jitter_across=c.get("spline_jitter_across"), heading_mode=mode,
                                       heading_offset=offset, fixed_heading=offset, rng=rng)
        choices, missing = self._types(rng, len(raw))
        inputs = self._inputs(doc)
        skip = c.get("spline_skip_occupied") and inputs["land"] and inputs["passability"] is not None
        if skip and inputs["refusal"]:
            return SplinePlan(step=interval, fallback=fallback, refusal=inputs["refusal"])
        try:
            plan = self._plan_positions(doc, inputs, raw, choices, skip, interval, fallback, missing)
        except kernel.WriteRefusal as exc:       # a placed type's footprint is unknown
            return SplinePlan(step=interval, fallback=fallback, refusal=kernel.error_message(exc))
        plan.z = self._fixed_height(inputs)
        return plan

    def _fixed_height(self, inputs):
        """The Fixed height z (row 3.1a): the typed Height, else the terrain
        under the first control point, as binary32; None when off or on space."""
        c = self.c
        if not c.get("spline_fixed_height") or not inputs["land"] or not self.points:
            return None
        height = c.get("spline_height")
        if height is None:
            height = float(self._ground(inputs, self.points[:1])[0])
        return float(np.float32(height))

    def _plan_positions(self, doc, inputs, raw, choices, skip, interval, fallback, missing):
        c = self.c
        x0, y0, x1, y1 = inputs["extent"]
        blocked = set(inputs["blocked"]) if skip else None
        positions, headings, kept = [], [], []
        dropped = skipped = 0
        mode, mirrored, team = c.mirror_mode(), 0, 0
        if mode != "Off":
            # A Team_NN type places once under live mirror (W4), chosen before
            # Skip occupied so the free-cell test judges that one position:
            # the current type at the first control point (the press), a
            # palette's Team_NN type at its first sample. Its other samples
            # are dropped and counted.
            once, placed = [], set()
            for (x, y, heading), choice in zip(raw, choices):
                if choice is None or team_of(choice.name) is None:
                    once.append(((x, y, heading), choice))
                    continue
                team += 1
                if choice.name.upper() not in placed:
                    placed.add(choice.name.upper())
                    if c.get("spline_types") != "Palette":
                        x, y = (float(v) for v in self.points[0])
                    once.append(((x, y, heading), choice))
            raw, choices = [r for r, _c in once], [k for _r, k in once]
        for (x, y, heading), choice in zip(raw, choices):
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                dropped += 1          # off the map: dropped, never moved onto the edge
                continue
            if choice is None:
                continue
            if skip:
                if not cell_free(*world_cell(x, y), inputs["passability"], blocked, inputs["bounds"]):
                    skipped += 1
                    continue
                dims = self._retained(doc, type_crc(choice))
                if dims:
                    # Earlier points block later ones (Cell Snap's occupancy).
                    blocked.update(footprint_cells(x, y, float(np.float32(heading)), *dims))
            positions.append((x, y))
            headings.append(heading)
            kept.append(choice)
        # Live mirror (W4): every kept position's images, after the curve's
        # own (which mirroring leaves as they are), each through the same
        # free-cell test with everything placed before it blocking it.
        if mode != "Off" and doc.width and doc.height:
            # As single placement (ObjectsController.mirror_images): an image
            # on any position the gesture places, original or image (an axis
            # position, 4-way's coinciding images, a symmetric curve), is
            # skipped; the originals are always kept.
            seen = {symmetry.position_key(x, y) for x, y in positions}
            for (x, y), heading, choice in list(zip(positions, headings, kept)):
                if team_of(choice.name) is not None:
                    continue
                for mx, my, k in symmetry.images(mode, x, y, doc.width, doc.height):
                    key = symmetry.position_key(mx, my)
                    if key in seen:
                        continue
                    seen.add(key)
                    angle = symmetry.mirror_heading(mode, k, heading)
                    if skip:
                        if not cell_free(*world_cell(mx, my), inputs["passability"], blocked, inputs["bounds"]):
                            skipped += 1
                            continue
                        dims = self._retained(doc, type_crc(choice))
                        if dims:
                            blocked.update(footprint_cells(mx, my, float(np.float32(angle)), *dims))
                    positions.append((mx, my))
                    headings.append(angle)
                    kept.append(choice)
                    mirrored += 1
        return SplinePlan(positions, headings, kept, dropped, skipped, interval, fallback, missing,
                          mirrored, team)

    def update(self):
        doc = self._document if self._document is self.c.session.map_document else None
        overlay = None
        self._stale = False
        if self.points and doc is not None:
            self.prepare(doc)                 # a no-op unless an input changed
            overlay = self._preview(doc)
        else:
            self._plan = SplinePlan()
        if overlay != self._overlay:
            self._overlay = overlay
            self.c.spline_changed.emit()
        if self.dragging is None:
            # A point drag changes no command's availability: no refresh per move.
            self.c.request_refresh()

    def _preview(self, doc):
        """Preview generation: the plan and the overlay from the points, the
        settings and the retained inputs only (no kernel, no game data)."""
        self._plan = self._compute(doc)
        return self._draw(doc, self._plan)

    def _ground(self, inputs, xy):
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if inputs["world"] is None or not len(xy):
            return np.zeros(len(xy))
        from ..terrain import sample_heights
        return np.asarray(sample_heights(inputs["world"], xy[:, 0], xy[:, 1]), dtype=np.float64)

    def _draw(self, doc, plan):
        inputs = self._inputs(doc)
        points = np.asarray(self.points, dtype=np.float64).reshape(-1, 2)
        curve = splines.catmull_rom(self.points, CURVE_SAMPLES)
        z_points = self._ground(inputs, points) + LIFT
        z_curve = self._ground(inputs, curve) + LIFT
        ground = (np.full(len(plan.positions), plan.z) if plan.z is not None
                  else self._ground(inputs, plan.positions))
        ghosts = tuple((type_crc(choice), tuple(float(np.float32(v)) for v in (x, y, z)),
                        float(np.float32(heading)))
                       for (x, y), z, heading, choice in zip(plan.positions, ground, plan.headings, plan.choices))
        return SplineOverlay(points=tuple((float(x), float(y), float(z)) for (x, y), z in zip(points, z_points)),
                             curve=tuple((float(x), float(y), float(z)) for (x, y), z in zip(curve, z_curve)),
                             ghosts=ghosts, lift=LIFT)

    def status_text(self):
        plan = self._plan
        if not self.points:
            return ""
        if len(set(self.points)) < 2:
            return "Spline: click the next point (Enter places, Backspace removes the last, Esc cancels)"
        if plan.refusal:
            return f"Spline: Skip occupied cannot judge the cells: {plan.refusal}"
        text = f"Spline: {len(plan.positions)} objects"
        if plan.step is not None:
            text += f" every {plan.step:.1f} units"
        if plan.z is not None:
            text += f" at height {plan.z:.1f}"
        if plan.dropped:
            text += f"; {plan.dropped} off the map dropped"
        if plan.skipped:
            text += f"; {plan.skipped} on occupied cells skipped"
        if plan.missing:
            text += ("; the palette is empty or has types the map cannot place"
                     if self.c.get("spline_types") == "Palette" else "; choose a type to place")
        if plan.mirrored:
            text += f" ({plan.mirrored} mirrored)"
        if plan.team:
            text += "; Team_NN types are placed once: live mirror skipped their images"
        return text

    # -- commit --------------------------------------------------------------

    def apply(self):
        c = self.c
        doc = self._active_document()
        if doc is None or doc is not self._document:
            c.report("warning", "Open a map whose objects can be edited")
            return False
        if self.dragging is not None:
            return False
        if len(set(self.points)) < 2:
            c.report("warning", "Spline not placed: a spline needs two distinct points")
            return False
        if c.active():
            c.report("warning", "Finish the current edit first")
            return False
        # Never commit a plan built from inputs older than the current ones:
        # rebuild it from the retained inputs (as the preview would be).
        self.update()
        plan = self._plan
        if plan.refusal:
            c.report("error", f"Spline not placed: {plan.refusal}")
            return False
        if (c.get("spline_skip_occupied") and doc.kind == "land" and doc.heights is not None
                and doc.passability is not None):
            # Staging: every footprint the plan consulted
            # (the map's objects' and the placed types'), as the document
            # now has it; never the preview's retained states.
            try:
                for crc in ({obj.type_crc for obj in doc.objects if obj.type_crc is not None}
                            | {type_crc(choice) for choice in plan.choices}):
                    doc.known_footprint(crc)
            except kernel.WriteRefusal as exc:
                c.report("error", f"Spline not placed: {kernel.error_message(exc)}")
                return False
        if not plan.positions:
            reason = ("choose a type to place" if plan.missing and c.get("spline_types") != "Palette"
                      else "add types to the palette" if plan.missing
                      else "every position is off the map or occupied")
            c.report("warning", f"Spline not placed: {reason}")
            return False
        hub = c.hub
        begin = getattr(hub.host, "_begin_shell_refresh", None)
        token = begin() if callable(begin) else None
        self.applying = True
        try:
            ids = c._edit(lambda: doc.place_objects(c.provider, plan.choices[0], plan.positions,
                                                    headings=plan.headings, choices=plan.choices, label=LABEL,
                                                    z=plan.z))
            if ids:
                c.select(ids)
                self.cancel(quiet=True)
        finally:
            self.applying = False
            if token is not None:
                hub.host._end_shell_refresh(token)
        if not ids:
            return False
        text = f"Placed {len(ids)} objects along the spline"
        if plan.z is not None:
            text += f" at height {plan.z:.1f}"
        if plan.dropped:
            text += f"; {plan.dropped} off the map dropped"
        if plan.skipped:
            text += f"; {plan.skipped} on occupied cells skipped"
        c.report("info", text)
        return True


def _space_extent(doc):
    try:
        bounds = doc.playable_bounds()
        if bounds is not None:
            (x0, y0), (x1, y1) = bounds
            return (x0, y0, x1, y1)
    except Exception:
        pass  # an unsupported bounds record uses the space extent
    extent = getattr(doc, "space_extent", None)
    if extent is not None:
        width, height = extent
        return (-width / 2, -height / 2, width / 2, height / 2)
    return (-math.inf, -math.inf, math.inf, math.inf)


def reroll(seed):
    """A new seed from the old one, deterministically (never an unseeded stream)."""
    return zlib.crc32(f"{int(seed)}:reroll".encode()) & 0x7fffffff
