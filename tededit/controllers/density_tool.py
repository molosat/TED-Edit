"""The Scatter mode's Density fill (W5, Phase 7 verification criteria).

A press starts a stroke that stamps at the brush step (radius / 4, as the
terrain brushes), never on the Rate fill's timer. Each stamp fills the brush
disc up to the density with the palette's types (``scatter.density_points``):
palette objects already there count, the minimum spacing holds against them
and every new object, and the filters judge each point. Release places every
previewed object as one undo entry, "Scatter objects". With Ctrl (the brushes'
invert) the stroke erases instead: release deletes the palette members under
the stamps as one entry, "Erase scatter". Reapply deletes, over the selection
or the whole map, the palette members that now break the filters or the
spacing (the older object stays), as one entry "Reapply scatter".

The palette is the weighted palette (W3); while it is empty the current type
alone is scattered (and erased). Erasing needs only the palette's names: an
object is a member by its type CRC, whether or not its template can be
placed here.

Under live mirror a stamp samples its canonical disc: of the stamp centre and
its images, the one with the lowest position key. A candidate drawn there is
kept when any of its positions (the candidate and its images) passes the
filters, the spacing and the free cells on its own side, and every passing
position is placed; the target counts the candidates with an eligible
position. So the result does not depend on which side is pressed.

Preview and commit are one computation: the stroke keeps its stamp centres,
and its placements are a function of those centres, the gesture's seeded
stream (``seeded.rng_for(scatter_seed, gesture)``), the settings, the live
mirror and the retained map inputs. A stamp extends the retained result;
when any input changed (a setting, Mirror, the palette, the catalogue, a
map edit, Undo or Redo) every stamp is replayed from the start, and release
never places a result older than its inputs.

The retained inputs (the map's editability, the ground and footprint
occupancy, the palette's types and footprints, the roster) are read by
``prepare``: at idle in the Density fill, after a map edit or replacement,
a catalogue change or a type or palette choice. Stamps and replays read none
of it from the kernel or the game data: when an input changes under a held
stroke and needs a read, the read and the replay wait for the next idle turn
(release reads at once rather than place a stale result).

On a space map the Depth setting (M9 Decision 4) chooses each object's z.
"Zero", the default, is the path above, byte for byte: z = 0, nothing drawn
or passed. "Layer depth" places each object at its type's Layer_Z_Adjust
(``space_props.layer_depth``, retained by ``prepare`` in ``_depths``) plus
an offset drawn from the gesture's own "z" stream
(``seeded.rng_for_stream``), one uniform per placement in placement order:
the brush stream is untouched, so x, y, heading and type do not change.

The Ring and Polygon shapes (M9 Decision 6) fill an area instead of a
stroke. Clicks shape a pending field (``field_points``: a ring's centre and
edge point, or a polygon's corners); the pending field is a Stroke with no
stamp centres and its ``shape`` set. Its fill is one ``scatter.area_points``
call, always computed at idle (after a click, a handle drag's end,
Backspace, or any input change), and Enter places it through ``end()``'s
rules: a stale result is replayed first, never placed. A handle drag moves
the outline only. A tool, mode, fill or shape change, a map replacement or
a catalogue change cancels the field; focus loss ends a drag and keeps it.
"""

import math

import numpy as np

from .. import kernel, object_ops, scatter, seeded, space_props, symmetry
from ..gameplay import team_of
from ..palette import Palette
from ..document import footprint_refusal
from ..placement_tools import footprint_cells
from .object_tools import FieldOverlay
from .spline_tool import type_crc

MODE, FILL = "Scatter", "Density"
LABEL, ERASE_LABEL, REAPPLY_LABEL = "Scatter objects", "Erase scatter", "Reapply scatter"
# The settings a density stroke's result depends on.
INPUTS = ("scatter_density", "scatter_spacing", "scatter_random_heading", "scatter_max_slope",
          "scatter_height_min", "scatter_height_max", "scatter_codes", "scatter_skip_occupied",
          "scatter_seed", "scatter_radius", "palette", "placement_type",
          "scatter_depth", "scatter_z_min", "scatter_z_max", "scatter_shape", "scatter_ring_inner")
TEAM_NOTE = "Team_NN types are placed once: live mirror skipped their images"
# The Z spread (M9 Decision 4, E10): an impassable rock this far off its
# layer is placed, with a note: in FoC a rock 1000 below its layer still
# blocked pathing (in-game E10 run); other offsets are untested.
LAYER_DEPTH = "Layer depth"
IMPASSABLE_OFFSET = 500.0
DEPTH_UNKNOWN = "Layer depth needs the game XML for: "
EMPTY_SPREAD = "The Z spread is empty (its minimum is above its maximum)"
# Ring and Polygon fills (M9 Decision 6).
FIELD_SHAPES = ("Ring", "Polygon")
RING_EDGE = "Click the ring's outer edge"
RING_RADIUS = "A ring needs an outer radius above 0"
POLYGON_CORNERS = "A polygon needs 3 corners"
POLYGON_AREA = "The polygon encloses no area"
INCOMPLETE = (RING_EDGE, POLYGON_CORNERS)    # still being clicked: said at Enter only
BRUSH_ERASE = "Erase uses the Brush shape"
FIELD_HANDLE_PIXELS = 12


class Stroke:
    """One density press-drag-release: its stamp centres and their result."""

    def __init__(self, document, gesture, press, erase):
        self.document, self.gesture, self.press, self.erase = document, gesture, tuple(press[:2]), erase
        self.centres = []          # world (x, y) of each stamp, in order
        self.position = np.asarray(press[:2], dtype=float)
        self.distance = 0.0        # travel since the last stamp, as StrokeEngine.move
        self.key = None            # the inputs the result was computed from
        self.catalogue = None      # and the catalogue state
        self.field = False         # a pending Ring or Polygon field (no stamp centres)
        self.shape = None          # its scatter.Ring or PolygonShape, when complete
        self.reset()

    def reset(self):
        self.placements = []       # (x, y, heading, choice)
        self.zs = []               # Layer depth: each placement's z (binary32) ...
        self.offsets = []          # ... and its offset from the type's layer depth
        self.zrng = None           # Layer depth: the gesture's "z" stream
        self.ghosts = []
        self.erased = {}           # objectid -> None, in stamp order (Erase)
        self.rng = self.index = self.ground = self.palette = None
        self.live = None           # the palette less the Team_NN types already drawn (Mirror)
        self.members = ()          # the palette's names (Erase)
        self.refused = ""          # why the current inputs cannot scatter
        self.seen, self.teams = set(), set()
        self.mirrored = self.off = self.team = 0


class DensityTool:
    def __init__(self, controller):
        self.c = controller
        self.stroke = None
        self._map = None           # (key, inputs): ground, roster
        self._footprints = {}      # type crc -> raw footprint state (previews only)
        self._footprints_revision = None   # the document's footprint revision they were read at
        self._catalogue = None     # the game data and catalogue the footprints were read from
        self._choices = None       # (key, {upper name: TemplateChoice})
        self._editable = None      # (key, the map's objects are editable)
        self._edits = 0            # map edits and replacements seen
        # Layer depth (M9): type crc -> its Layer_Z_Adjust (None: unknown) and
        # hazard, read by prepare for (document, kind) under the current
        # catalogue; dropped with the catalogue and on a map replacement.
        self._depths = {}
        self._hazards = {}
        self._depths_for = None
        self._idle = False
        self._replay = False       # a held stroke's replay waits for idle
        self.applying = False      # a release is committing the stroke
        # The pending Ring or Polygon field (M9): its points, the handle
        # under the cursor (set by the routers) and the one being dragged.
        self.field_points = []
        self.field_hover = None
        self.field_dragging = None

    # -- state ---------------------------------------------------------------

    def active(self):
        return self.c.get("mode") == MODE and self.c.get("scatter_fill") == FILL

    def _active_document(self):
        doc = self.c.session.map_document
        if doc is None:
            return None
        # Kept per document (its load state by value, read without the
        # kernel): an edit does not change whether its objects can be edited.
        state = (doc.heights is None, "objects" in doc.errors)
        if self._editable is None or self._editable[0] is not doc or self._editable[1] != state:
            self._editable = (doc, state, doc.objects_editable)
        return doc if self._editable[2] else None

    def map_edited(self):
        """Any map edit, Undo and Redo of other edits included."""
        self._edits += 1
        if self.stroke is not None:
            self.refresh()
        else:
            self.schedule_prepare()

    def map_replaced(self):
        self.cancel_field(quiet=True)
        self._edits += 1
        self._map = self._editable = self._choices = None
        self._footprints = {}
        self._drop_depths()
        self.schedule_prepare()

    def types_changed(self):
        self._choices = None
        if self.stroke is not None:
            self.refresh()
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
        if self._catalogue_current():
            return
        self.cancel_field(quiet=True)
        self._drop_catalogue()
        if self.stroke is not None:
            self.refresh()
        else:
            self.schedule_prepare()

    def _drop_catalogue(self):
        self._catalogue = self._catalogue_state()
        self._footprints = {}
        self._choices = self._map = None
        self._drop_depths()

    def _drop_depths(self):
        self._depths, self._hazards, self._depths_for = {}, {}, None

    def footprints_changed(self):
        """The host delivered footprints: the retained states and inputs are
        read again (a held stroke replays; its release refuses on a failure)."""
        self._footprints, self._map = {}, None
        if self.stroke is not None:
            self.refresh()
        else:
            self.schedule_prepare()

    def setting_changed(self, name):
        if name in ("mode", "scatter_fill", "scatter_shape"):
            self.cancel_field(quiet=True)     # another mode, fill or shape: the field is dropped
        if name in INPUTS or name in ("mode", "scatter_fill"):
            if self.stroke is not None:
                self.refresh()
            else:
                self.schedule_prepare()

    def mirror_changed(self):
        if self.stroke is not None:
            self.refresh()

    # -- retained inputs -----------------------------------------------------

    def schedule_prepare(self):
        """Read the retained inputs at the next idle turn (the Density fill
        only), so the press finds them ready."""
        if self._idle or not self.active():
            return
        from ..ui.timers import call_later
        self._idle = True
        call_later(0, self.c, self._idle_prepare)

    def _idle_prepare(self):
        self._idle = False
        if not self.active():
            return
        try:
            self.prepare()
        except Exception:
            pass  # an unreadable map reports when a stroke starts (prepare runs again)

    def _ready(self, doc):
        """Whether a replay can run on the retained inputs alone: nothing it
        needs is left to read from the kernel or the game data."""
        if self._editable is None or self._editable[0] is not doc or not self._catalogue_current():
            return False
        held = self._map
        if (held is None or held[0][0] is not doc or held[0][1] != self._edits or held[0][2] is not doc.objects
                or held[0][3] != doc.footprint_revision()):
            return False                  # the ground, bounds and roster are read again (land and space)
        choices = self._choices
        if choices is None or choices[0][0] is not self.c.provider or choices[0][1] != self.c._map_types:
            return False
        palette, _missing = self.palette()
        footprints = self._footprint_cache(doc)
        if any(type_crc(self._choice(name)) not in footprints for name in palette.names):
            return False
        if self._layered(doc) and (self._depths_for != (doc, doc.kind) or any(
                type_crc(self._choice(name)) not in self._depths for name in palette.names)):
            return False                  # Layer depth: every palette type's depth is read
        if doc.kind == "land":
            return all(obj.type_crc is None or obj.type_crc in footprints for obj in doc.objects)
        return True

    def _schedule_replay(self):
        if self._replay:
            return
        from ..ui.timers import call_later
        self._replay = True
        call_later(0, self.c, self._idle_replay)

    def _idle_replay(self):
        self._replay = False
        stroke = self.stroke
        if stroke is None or stroke.document is not self.c.session.map_document:
            return
        if stroke.field and self.field_dragging is not None:
            return                        # the drag's end schedules the compute
        try:
            self.prepare(stroke.document)
        except Exception as exc:
            self._preview_failed(stroke)
            self.c.report("warning", f"Scatter preview: the map's inputs could not be read: {exc}")
            return
        try:
            self.refresh(prepared=True)   # at idle: replays whatever is left, never queues again
        except Exception as exc:
            self._preview_failed(stroke)
            self.c.report("warning", f"Scatter preview failed: {kernel.error_message(exc)}")

    def _preview_failed(self, stroke):
        """A replay that failed (at idle or at the release) leaves no
        preview, never the previous or a partial one, and the stroke stale
        (not queued again): a later replay or the release reads again, and
        release refuses while it fails."""
        stroke.key = None
        if self.c.scatter_ghosts:
            self.c.scatter_ghosts = ()
            self.c.scatter_changed.emit()

    def prepare(self, doc=None):
        """Read everything the stamps need into retained inputs; a no-op when
        they are current. Never called by a stamp that finds them current."""
        doc = self._active_document() if doc is None else doc
        if doc is None:
            return None
        if not self._catalogue_current():
            self._drop_catalogue()
        inputs = self._inputs(doc)
        self._palette_choices()           # also with the palette empty: replays check this cache
        palette, _missing = self.palette()
        for name, _weight in palette.entries:
            choice = self._choice(name)
            if choice is not None:
                self._footprint(doc, type_crc(choice))
        if self._layered(doc):
            self._layer_depths(doc)
        return inputs

    def _layered(self, doc):
        """Whether z comes from the layer depths: Layer depth on a space map."""
        return doc is not None and doc.kind == "space" and self.c.get("scatter_depth") == LAYER_DEPTH

    def _layer_depths(self, doc):
        """Every usable palette type's layer depth and hazard, through their
        one owners (``space_props.layer_depth``, and ``hazard`` on
        ``TypeTable.space``), each read once per catalogue, document and
        kind. Never called by a stamp or a replay that finds them current."""
        if not self._catalogue_current():
            self._drop_catalogue()
        if self._depths_for != (doc, doc.kind):
            self._drop_depths()
            self._depths_for = (doc, doc.kind)
        palette, _missing = self.palette()
        table = None
        for name in palette.names:
            crc = type_crc(self._choice(name))
            if crc not in self._depths:
                self._depths[crc] = space_props.layer_depth(doc, crc)
                if table is None:
                    table = self.c.hub.gameplay.type_table(doc)
                self._hazards[crc] = space_props.hazard(table.space(crc))
        return self._depths

    def _inputs(self, doc):
        # Kept per document, map edit and roster (the roster object held and
        # compared by identity, so a freed one's id is never mistaken for it).
        key = (doc, self._edits, doc.objects, doc.footprint_revision())
        if self._map is not None:
            held, edits, roster, revision = self._map[0]
            if held is doc and edits == self._edits and roster is doc.objects and revision == key[3]:
                return self._map[1]
        blocked, unknown = set(), ""
        if doc.kind == "land":
            try:
                for obj in doc.objects:
                    dims = self._retained(doc, obj.type_crc) if obj.type_crc is not None else None
                    if dims:
                        blocked.update(footprint_cells(*obj.position[:2], obj.rotation[2], *dims))
            except kernel.WriteRefusal as exc:
                # The occupied cells are unknown: kept with the inputs, so
                # refusal() reports it whenever Skip occupied would read them.
                blocked, unknown = set(), kernel.error_message(exc)
        inputs = dict(ground=scatter.Ground.of(doc, blocked), roster=tuple(doc.objects),
                      width=doc.width, height=doc.height, unknown=unknown)
        self._map = (key, inputs)
        return inputs

    def _footprint_cache(self, doc):
        """The raw states read this session, dropped when the document's
        footprint revision moves (a delivery, success or failure)."""
        revision = doc.footprint_revision()
        if self._footprints_revision != revision:
            self._footprints, self._footprints_revision = {}, revision
        return self._footprints

    def _footprint(self, doc, crc):
        """The type's raw footprint state, read once per footprint revision
        (prepare warms it): the previews' and stamps' state only."""
        footprints = self._footprint_cache(doc)
        if crc not in footprints:
            footprints[crc] = doc.footprint_state(crc) if doc.kind == "land" else None
        return footprints[crc]

    def _retained(self, doc, crc):
        """The type's footprint for the preview and the stroke's stamps: the
        retained state, a failed one refused with the document's reason.
        Never staged on: the release and Reapply read the current states
        (_known)."""
        state = self._footprint(doc, crc)
        refusal = footprint_refusal(crc, state)
        if refusal is not None:
            raise refusal
        return state

    def _known(self, doc, crc):
        """The type's footprint at staging, through the document's one check,
        which reads the current state and refuses a
        failed one."""
        return doc.known_footprint(crc)

    def _consulted(self, doc, names):
        """The types Skip occupied consults: the map's objects' and ``names``'."""
        return {obj.type_crc for obj in doc.objects if obj.type_crc is not None} | {
            scatter.name_crc(name) for name in names}

    def _unknown_footprint(self, doc):
        """Why Skip occupied cannot judge the cells: the first retained type
        (the map's objects' and the palette's) whose footprint failed to
        resolve; else ""."""
        palette, _missing = self.palette()
        consulted = {obj.type_crc for obj in doc.objects}
        consulted.update(type_crc(choice) for name in palette.names if (choice := self._choice(name)) is not None)
        for crc, state in tuple(self._footprint_cache(doc).items()):
            if crc in consulted and (refusal := footprint_refusal(crc, state)) is not None:
                return kernel.error_message(refusal)
        return ""

    def _palette_choices(self):
        provider = self.c.provider
        key = (provider, self.c._map_types)
        if self._choices is None or self._choices[0][0] is not provider or self._choices[0][1] != key[1]:
            found = {}
            if provider is not None:
                for choice in provider.choices():
                    if provider.enabled(choice):
                        found.setdefault(choice.name.upper(), choice)
            self._choices = (key, found)
        return self._choices[1]

    def _choice(self, name):
        current = self.c.get("placement_type")
        if current is not None and current.name.upper() == name.upper() and not self.c.get("palette"):
            provider = self.c.provider
            return current if provider is not None and provider.enabled(current) else None
        return self._palette_choices().get(name.upper())

    def palette(self):
        """(the palette the Density fill uses, the names it cannot place): the
        weighted palette, or the current type alone while it is empty."""
        pal = self.c.get("palette")
        if not pal:
            current = self.c.get("placement_type")
            pal = Palette(((current.name, 100),)) if current is not None else Palette(())
        missing = tuple(name for name in pal.names if self._choice(name) is None)
        usable = Palette(tuple(entry for entry in pal.entries if entry[0] not in missing))
        return usable, missing

    def members(self):
        """The palette's names, by which Erase and Reapply know their objects
        (the current type alone while the palette is empty)."""
        pal = self.c.get("palette")
        if pal:
            return pal.names
        current = self.c.get("placement_type")
        return (current.name,) if current is not None else ()

    def filters(self):
        c = self.c
        return scatter.Filters(max_slope=float(c.get("scatter_max_slope") or 0.0),
                               height_min=c.get("scatter_height_min"), height_max=c.get("scatter_height_max"),
                               codes=frozenset(c.get("scatter_codes")),
                               skip_occupied=bool(c.get("scatter_skip_occupied")))

    def _key(self):
        """The inputs a stroke's result depends on, by value: the map edits
        seen, the footprint revision, the live mirror and the settings."""
        c = self.c
        doc = c.session.map_document
        revision = None if doc is None else doc.footprint_revision()
        return (self._edits, revision, c.mirror_mode(), tuple(_value(c.get(name)) for name in INPUTS),
                tuple(self.field_points))

    def _current(self, stroke):
        """Whether the stroke's result was computed from the current inputs
        (the catalogue's long-lived objects compared by identity, as the
        Spline mode keeps them)."""
        return (stroke.key == self._key() and stroke.catalogue is not None
                and all(a is b for a, b in zip(stroke.catalogue, self._catalogue_state())))

    # -- strokes -------------------------------------------------------------

    def refusal(self, erase):
        """Why a stroke cannot start, or ""."""
        doc = self._active_document()
        if doc is None:
            return "Open a map whose objects can be edited"
        if erase:
            return "" if self.members() else "Add types to the palette, or choose a type, to erase"
        palette, missing = self.palette()
        if not palette:
            if missing:
                return "The palette's types cannot be placed on this map: " + ", ".join(missing)
            return "Add types to the palette, or choose a type, to scatter"
        if self._layered(doc):
            # An unknown depth means don't touch; Zero mode never needs one.
            depths = self._layer_depths(doc)
            unknown = [name for name in palette.names if depths.get(type_crc(self._choice(name))) is None]
            if unknown:
                return DEPTH_UNKNOWN + ", ".join(unknown)
            if float(self.c.get("scatter_z_min")) > float(self.c.get("scatter_z_max")):
                return EMPTY_SPREAD
        if doc.kind == "land" and doc.heights is not None:
            filters = self.filters()
            if not filters.codes:
                return "Allow at least one passability code to scatter on"
            if (filters.height_min is not None and filters.height_max is not None
                    and filters.height_min > filters.height_max):
                return "The height range is empty (its minimum is above its maximum)"
            if filters.skip_occupied:
                return self._inputs(doc)["unknown"] or self._unknown_footprint(doc)
        return ""

    def begin(self, point, *, erase=False):
        c = self.c
        if self.stroke is not None:
            self._clear()
        reason = self.refusal(erase)
        if reason:
            c.report("warning", f"{ERASE_LABEL if erase else 'Scatter'} refused: {reason}")
            return False
        doc = self._active_document()
        try:
            self.prepare(doc)
        except Exception as exc:
            c.report("warning", f"{ERASE_LABEL if erase else 'Scatter'} refused: the map's inputs could not "
                                f"be read: {exc}")
            return False
        self.stroke = Stroke(doc, doc.next_gesture(), point, erase)
        self.stroke.centres.append(tuple(float(v) for v in point[:2]))
        self._compute()
        return True

    def move(self, point):
        """Stamp every radius / 4 along the drag, as the terrain brushes."""
        stroke = self.stroke
        if stroke is None:
            return
        end = np.asarray(point[:2], dtype=float)
        delta = end - stroke.position
        length = float(np.hypot(*delta))
        spacing = max(float(self.c.get("scatter_radius")) / 4.0, 1.0)
        travel = spacing - stroke.distance
        added = []
        while length > 0 and travel <= length:
            centre = stroke.position + delta * (travel / length)
            added.append((float(centre[0]), float(centre[1])))
            travel += spacing
        stroke.distance = (stroke.distance + length) % spacing
        stroke.position = end
        if added:
            stroke.centres.extend(added)
            self._compute(added)

    def refresh(self, *, prepared=False):
        """An input changed under a stroke: replay its stamps, and the views
        redraw them with the pointer still. A pending field always waits
        for the idle turn."""
        if self.applying:
            return                        # the commit's own edit: the stroke ends with it
        if self.stroke is not None and self.stroke.document is self.c.session.map_document:
            if self.stroke.field and not prepared:
                self._schedule_replay()
                return
            if self._compute(prepared=prepared):
                self.c.scatter_changed.emit()

    def _compute(self, added=None, *, prepared=False):
        """The stroke's result: the new stamps when its inputs are those it was
        computed from, else every stamp from the start. A replay that needs a
        read waits for the next idle turn (False: nothing recomputed), unless
        ``prepared``: the idle turn or the release has just read them."""
        stroke = self.stroke
        if stroke.field:
            return self._compute_field(prepared)
        if added is None or not self._current(stroke):
            if not prepared and not self._ready(stroke.document):
                self._schedule_replay()
                return False
            was = stroke.refused
            stroke.reset()
            stroke.key, stroke.catalogue = self._key(), self._catalogue
            stroke.refused = self.refusal(stroke.erase)
            if stroke.refused:
                # Inputs that cannot scatter (an unplaceable palette, an empty
                # height range): no ghosts, and the reason, once.
                self.c.scatter_ghosts = ()
                if stroke.refused != was:
                    self.c.report("warning", f"{ERASE_LABEL if stroke.erase else 'Scatter'} refused: "
                                             f"{stroke.refused}")
                return True
            self._setup(stroke)
            centres = stroke.centres
        else:
            if stroke.refused:
                return True
            centres = added
        for centre in centres:
            if stroke.erase:
                self._erase_stamp(centre)
            else:
                self._stamp(centre)
        self.c.scatter_ghosts = tuple(stroke.ghosts)
        return True

    def _setup(self, stroke):
        """A replay's start: the seeded streams and the retained inputs."""
        stroke.rng = seeded.rng_for(self.c.get("scatter_seed"), stroke.gesture)
        if self._layered(stroke.document):
            stroke.zrng = seeded.rng_for_stream(self.c.get("scatter_seed"), stroke.gesture, "z")
        inputs = self._inputs(stroke.document)
        stroke.ground = inputs["ground"].copy()
        stroke.members = self.members()
        stroke.palette = stroke.live = self.palette()[0]
        names = {scatter.name_crc(name) for name in stroke.palette.names}
        stroke.index = scatter.SpacingIndex(
            [obj.position[:2] for obj in inputs["roster"] if obj.type_crc in names],
            self.c.get("scatter_spacing"))

    def _compute_field(self, prepared):
        """The pending field's fill, from the start: one area_points call on
        the shape (computed at idle, or by Enter after reading the inputs)."""
        stroke, c = self.stroke, self.c
        if not prepared and not self._ready(stroke.document):
            self._schedule_replay()
            return False
        was = stroke.refused
        stroke.reset()
        stroke.key, stroke.catalogue = self._key(), self._catalogue
        stroke.shape, reason = self._field_shape()
        stroke.refused = reason or self.refusal(False)
        if not stroke.refused:
            self._setup(stroke)
            filters = self.filters()
            ground = stroke.ground

            def accept(points):
                return scatter.accept_mask(points, ground, filters)
            # Each accepted point places itself and, under live mirror, its images.
            per_point = 1 + symmetry.image_count(c.mirror_mode())
            try:
                scatter.area_points(stroke.rng, stroke.shape, c.get("scatter_density"), c.get("scatter_spacing"),
                                    stroke.index, accept, claim=lambda x, y, pick: self._claim(x, y, pick, accept),
                                    per_point=per_point)
            except scatter.AreaTooLarge as exc:
                stroke.reset()            # refused before any candidate: nothing was placed
                stroke.refused = str(exc)
        if stroke.refused:
            c.scatter_ghosts = ()
            if stroke.refused != was and stroke.refused not in INCOMPLETE:
                c.report("warning", f"Scatter refused: {stroke.refused}")
            return True
        c.scatter_ghosts = tuple(stroke.ghosts)
        return True

    def _stamp(self, centre):
        stroke, c = self.stroke, self.c
        filters = self.filters()
        ground = stroke.ground
        mode = c.mirror_mode()

        def accept(points):
            return scatter.accept_mask(points, ground, filters)
        sample_accept, discs = accept, ()
        if mode != "Off":
            # The canonical disc: the same candidates whichever image is pressed.
            doc = stroke.document
            orbit = [tuple(centre[:2])] + [(mx, my) for mx, my, _k in
                                           symmetry.images(mode, centre[0], centre[1], doc.width, doc.height)]
            centre = min(symmetry.position_key(*point) for point in orbit)
            discs = tuple((mx, my) for mx, my, _k in symmetry.images(mode, *centre, doc.width, doc.height))
            rules = symmetry.rules(mode)

            def sample_accept(points):
                # A candidate is eligible when any of its positions is.
                points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
                ok = accept(points)
                for rule in rules:
                    mx, my = symmetry.map_point(rule, points[:, 0], points[:, 1], doc.width, doc.height)
                    ok = ok | accept(np.column_stack((mx, my)))
                return ok
        scatter.density_points(stroke.rng, centre, c.get("scatter_radius"), c.get("scatter_density"),
                               c.get("scatter_spacing"), stroke.index, sample_accept,
                               claim=lambda x, y, pick: self._claim(x, y, pick, accept), discs=discs)

    def _exhaust(self, stroke, name):
        """A Team_NN type is drawn once under Mirror: later draws skip it."""
        stroke.teams.add(name.upper())
        stroke.live = Palette(tuple(entry for entry in stroke.live.entries if entry[0].upper() not in stroke.teams))

    def _claim(self, x, y, pick, accept):
        """Judge one candidate: its type and heading from ``pick``; its
        positions (the candidate, and under Mirror its images) each on the
        filters, the free cells, the spacing and the gesture's dedupe.
        Returns the positions placed, or None."""
        stroke, c = self.stroke, self.c
        if not stroke.live:
            return None
        name = stroke.live.pick(float(pick[0]))
        choice = self._choice(name)
        if choice is None:
            return None
        heading = float(pick[1]) * 360.0 if c.get("scatter_random_heading") else 0.0
        mode = c.mirror_mode()
        skip = c.get("scatter_skip_occupied")
        if mode == "Off":
            if (skip and not stroke.ground.free(x, y)) or stroke.index.near(x, y):
                return None
            self._place(x, y, heading, choice)
            return [(x, y)]
        if team_of(choice.name) is not None:
            # Live mirror (W4): a Team_NN type is placed once, at the press,
            # with no images; whether or not it fits, it is not drawn again.
            stroke.team += 1
            self._exhaust(stroke, name)
            px, py = stroke.press
            key = symmetry.position_key(px, py)
            if key in stroke.seen or not accept([(px, py)])[0] or stroke.index.near(px, py):
                return None
            if stroke.field and not stroke.shape.contains([(px, py)])[0]:
                # A field's press is its first click (a ring's centre, maybe
                # in its hole): never place outside the shape.
                return None
            stroke.seen.add(key)
            self._place(px, py, heading, choice)
            return [(px, py)]
        doc = stroke.document
        positions = [(x, y, 0), *symmetry.images(mode, x, y, doc.width, doc.height)]
        stroke.off += symmetry.image_count(mode) - (len(positions) - 1)
        eligible = accept([(px, py) for px, py, _k in positions])
        spacing = float(c.get("scatter_spacing"))
        placed = []
        for (px, py, k), ok in zip(positions, eligible):
            # Each position on its own side; the gesture's positions are
            # deduped on their keys (W4).
            key = symmetry.position_key(px, py)
            if (not ok or key in stroke.seen or (skip and not stroke.ground.free(px, py))
                    or stroke.index.near(px, py)
                    or any(math.hypot(px - qx, py - qy) < spacing for qx, qy in placed)):
                continue
            stroke.seen.add(key)
            self._place(px, py, heading if k == 0 else symmetry.mirror_heading(mode, k, heading), choice)
            placed.append((px, py))
            stroke.mirrored += k != 0
        return placed or None

    def _place(self, x, y, heading, choice):
        stroke = self.stroke
        crc = type_crc(choice)
        if self.c.get("scatter_skip_occupied"):
            # Only Skip occupied reads the cells (refusal() has checked the
            # palette's footprints by now; the release checks the current ones).
            dims = self._retained(stroke.document, crc)
            if dims:
                stroke.ground.occupy(footprint_cells(x, y, float(np.float32(heading)), *dims))
        stroke.placements.append((x, y, heading, choice))
        z = 0.0
        if stroke.zrng is not None:
            # One uniform per placement, mirror images included, even when
            # the minimum equals the maximum.
            low, high = float(self.c.get("scatter_z_min")), float(self.c.get("scatter_z_max"))
            offset = low + float(stroke.zrng.random()) * (high - low)
            z = space_props.field_z(self._depths[crc], offset)
            stroke.zs.append(z)
            stroke.offsets.append(offset)
        elif stroke.ground.world is not None:
            from ..terrain import sample_height
            z = sample_height(stroke.ground.world, x, y)
        stroke.ghosts.append((crc, tuple(float(np.float32(v)) for v in (x, y, z)), float(np.float32(heading))))

    def _erase_stamp(self, centre):
        stroke = self.stroke
        roster = [obj for obj in self._inputs(stroke.document)["roster"] if obj.objectid not in stroke.erased]
        found = scatter.erase_ids(roster, stroke.members, centre, self.c.get("scatter_radius"))
        # Never a locked object or one in a hidden layer (P8-D11).
        for objectid in object_ops.spare_protected(stroke.document, found)[0]:
            stroke.erased[objectid] = None

    def cancel(self):
        """Drop a held stroke. A pending field stays (as a pending spline
        does through focus loss): only its handle drag ends, keeping the
        point where it was moved."""
        if self.field_pending():
            self.field_end_drag()
            return False
        had = self.stroke is not None
        self.stroke = None
        if had:
            self.c.scatter_ghosts = ()
        self.schedule_prepare()
        return had

    def _clear(self):
        """Drop the stroke or the pending field, its points and ghosts."""
        field = self.field_pending() or bool(self.field_points)
        self.stroke = None
        self.field_points = []
        self.field_hover = self.field_dragging = None
        self.c.scatter_ghosts = ()
        if field:
            self.c.scatter_changed.emit()
            self.c.request_refresh()      # Place field and Cancel field follow,
            self.c.hub.notify_actions()   # in the menus too
        self.schedule_prepare()

    # -- Ring and Polygon fields (M9 Decision 6) -----------------------------

    def field_shape_name(self):
        """"Ring" or "Polygon" while the Density fill uses one, else None."""
        shape = self.c.get("scatter_shape")
        return shape if self.active() and shape in FIELD_SHAPES else None

    def field_pending(self):
        return self.stroke is not None and self.stroke.field

    def field_overlay(self):
        """The pending field's outline and handles (view state only)."""
        if not self.field_pending() or not self.field_points:
            return None
        points = tuple(self.field_points)
        shape, _reason = self._field_shape()
        if shape is not None:
            outlines = shape.outline()
        elif self.field_shape_name() == "Polygon" and len(points) > 1:
            outlines = (points,)             # the corners so far, open
        else:
            outlines = ()
        return FieldOverlay(outlines=outlines, handles=points)

    def _field_shape(self):
        """(the shape of the points, why there is none)."""
        points = self.field_points
        if self.field_shape_name() == "Ring":
            if len(points) < 2:
                return None, RING_EDGE
            (cx, cy), (ex, ey) = points[:2]
            outer = math.hypot(ex - cx, ey - cy)
            if not outer > 0:
                return None, RING_RADIUS
            inner = outer * float(self.c.get("scatter_ring_inner")) / 100.0
            return scatter.Ring(cx, cy, inner, outer), ""
        if len(set(points)) < 3:
            return None, POLYGON_CORNERS
        if not scatter.encloses_area(points):
            return None, POLYGON_AREA
        return scatter.PolygonShape(tuple(points)), ""

    def _field_changed(self):
        """The points changed: the outline now, the fill at idle."""
        self.c.scatter_changed.emit()
        self.c.request_refresh()
        self._schedule_replay()

    def field_add_point(self, x, y):
        """A click: a ring's centre, then its edge (later clicks move the
        edge); a polygon's next corner."""
        shape = self.field_shape_name()
        if shape is None:
            return False
        doc = self.c.session.map_document
        if self.stroke is not None and (not self.stroke.field or self.stroke.document is not doc):
            self._clear()
        if self.stroke is None:
            doc = self._active_document()
            if doc is None:
                self.c.report("warning", "Scatter refused: Open a map whose objects can be edited")
                return False
            self.stroke = Stroke(doc, doc.next_gesture(), (x, y), False)
            self.stroke.field = True
            self.field_points = []
            self.c.hub.notify_actions()   # Place field and Cancel field, in the menus
        point = (float(x), float(y))
        if shape == "Ring" and len(self.field_points) >= 2:
            self.field_points[1] = point
        else:
            self.field_points.append(point)
        self._field_changed()
        return True

    def field_remove(self, index):
        if (not self.field_pending() or index is None or not 0 <= index < len(self.field_points)
                or self.field_dragging is not None):
            return False
        self.field_points.pop(index)
        self.field_hover = None
        if not self.field_points:
            self._clear()
        else:
            self._field_changed()
        return True

    def field_remove_last(self):
        return self.field_remove(len(self.field_points) - 1) if self.field_points else False

    def field_begin_drag(self, index):
        if not self.field_pending() or index is None or not 0 <= index < len(self.field_points):
            return False
        self.field_dragging = index
        return True

    def field_drag_to(self, x, y):
        """The outline follows the handle; nothing is computed until the drag ends."""
        if self.field_dragging is None:
            return False
        self.field_points[self.field_dragging] = (float(x), float(y))
        self.c.scatter_changed.emit()
        return True

    def field_end_drag(self):
        """The drag ends (its release, or an interruption): the point stays
        where it was moved, and the fill is computed at idle."""
        if self.field_dragging is None:
            return False
        self.field_dragging = None
        self._field_changed()
        return True

    def cancel_field(self, quiet=False):
        if not self.field_pending():
            return False
        self._clear()
        if not quiet:
            self.c.report("info", "Field cancelled")
        return True

    def field_apply(self):
        """Enter: place the field through end()'s rules."""
        if not self.field_pending():
            self.c.report("warning", "Click on the map to start a ring or a polygon")
            return False
        if self.field_dragging is not None:
            return False
        return self.end()

    def end(self):
        """Release: place (or erase) the stroke's result as one undo entry.
        A pending field's refusal keeps it pending."""
        c = self.c
        stroke = self.stroke
        if stroke is None:
            return False
        keep = False
        try:
            doc = stroke.document
            if doc is not c.session.map_document:
                c.report("warning", "The scatter document was replaced")
                return False
            keep = stroke.field
            if self._replay or not self._current(stroke):
                # Never commit a result older than its inputs: release reads
                # what the idle turn has not read yet, and replays.
                try:
                    self.prepare(doc)
                    replayed = self._compute(prepared=True)
                except Exception as exc:
                    self._preview_failed(stroke)      # a kept field shows no stale fill
                    c.report("warning", f"{ERASE_LABEL if stroke.erase else 'Scatter'} refused: the map's "
                                        f"inputs could not be read: {exc}")
                    return False
                if not replayed or not self._current(stroke):
                    c.report("warning", f"{ERASE_LABEL if stroke.erase else 'Scatter'} refused: the preview "
                                        "could not be brought up to date")
                    return False
            if stroke.refused:
                c.report("warning", f"{ERASE_LABEL if stroke.erase else 'Scatter'} refused: {stroke.refused}")
                return False
            if not stroke.erase and doc.kind == "land" and self.filters().skip_occupied:
                # Staging: every footprint the stamps
                # consulted, as the document now has it.
                try:
                    for crc in self._consulted(doc, stroke.palette.names):
                        self._known(doc, crc)
                except kernel.WriteRefusal as exc:
                    c.report("error", f"Scatter refused: {kernel.error_message(exc)}")
                    return False
            self.applying = True
            done = self._erase(doc, stroke) if stroke.erase else self._commit(doc, stroke)
            keep = keep and not done
            return done
        finally:
            self.applying = False
            if not keep:
                self._clear()

    def _shell_refresh(self, operation):
        hub = self.c.hub
        begin = getattr(hub.host, "_begin_shell_refresh", None)
        token = begin() if callable(begin) else None
        try:
            return operation()
        finally:
            if token is not None:
                hub.host._end_shell_refresh(token)

    def _commit(self, doc, stroke):
        c = self.c
        if not stroke.placements:
            c.report("warning", "Scatter objects: nothing placed; the filters, the spacing or the "
                                "objects already there left no room")
            return False
        positions = [(x, y) for x, y, _h, _c in stroke.placements]
        headings = [h for _x, _y, h, _c in stroke.placements]
        choices = [k for _x, _y, _h, k in stroke.placements]
        # Zero mode passes no z: the Phase 7 path, byte for byte.
        layered = {"zs": tuple(stroke.zs)} if stroke.zrng is not None else {}
        ids = self._shell_refresh(lambda: c._edit(lambda: doc.place_objects(
            c.provider, choices[0], positions, headings=headings, choices=choices, label=LABEL, **layered)))
        if not ids:
            return False
        c.select(ids)
        notes = []
        if stroke.mirrored:
            notes.append(f"{stroke.mirrored} mirrored")
        if stroke.off:
            notes.append(f"{stroke.off} mirrored image{'s' if stroke.off != 1 else ''} off the map skipped")
        if stroke.team:
            notes.append(TEAM_NOTE)
        c.mirror_note = "; ".join(notes[1:] if stroke.mirrored else notes)
        missing = self.palette()[1]
        if missing:
            notes.append("not placeable here: " + ", ".join(missing))
        if stroke.zrng is not None:
            far = sum(1 for (_x, _y, _h, choice), offset in zip(stroke.placements, stroke.offsets)
                      if abs(offset) > IMPASSABLE_OFFSET and self._hazards.get(type_crc(choice)) == "blocking")
            if far:
                notes.append(f"{far} impassable asteroids placed more than {IMPASSABLE_OFFSET:.0f} units off "
                             "their layer: in FoC a rock 1000 below its layer still blocked pathing; other offsets "
                             "are untested (E10)")
        c.report("info", f"Scattered {len(ids)} objects" + (f" ({'; '.join(notes)})" if notes else ""))
        return True

    def _erase(self, doc, stroke):
        c = self.c
        ids = list(stroke.erased)
        if not ids:
            c.report("info", "Erase scatter: no palette objects under the brush")
            return False
        done = self._shell_refresh(lambda: c._edit(lambda: doc.delete_objects(ids, label=ERASE_LABEL)))
        if done:
            c.report("info", f"Erased {len(ids)} palette objects")
        return bool(done)

    # -- Reapply -------------------------------------------------------------

    def reapply(self):
        """Delete the palette members (in the selection, or anywhere with none
        selected) that now break the filters or the spacing; one entry."""
        c = self.c
        doc = self._active_document()
        if doc is None:
            c.report("warning", "Reapply scatter refused: open a map whose objects can be edited")
            return False
        if c.active():
            c.report("warning", "Reapply scatter refused: finish the current edit first")
            return False
        palette, missing = self.palette()
        names = palette.names + missing
        if not names:
            c.report("warning", "Reapply scatter refused: add types to the palette first")
            return False
        self.prepare(doc)
        crcs = {scatter.name_crc(name) for name in names}
        filters = self.filters()
        # Only Skip occupied reads the occupied cells: then every footprint
        # it consults goes through the document's one check, and a failed
        # one refuses before any deletion is chosen.
        skip = doc.kind == "land" and filters.skip_occupied
        selected = c.selected_ids()
        try:
            if skip:
                # Preflight: every footprint that takes
                # part, the map's objects' (members and others: rejected
                # members never reach the spacing callback) and the
                # palette's, through the document's one check, before any
                # deletion is chosen.
                for crc in self._consulted(doc, names):
                    self._known(doc, crc)
            blocked = set()
            if skip:
                for obj in doc.objects:
                    dims = self._known(doc, obj.type_crc) if obj.type_crc not in crcs else None
                    if dims:
                        blocked.update(footprint_cells(*obj.position[:2], obj.rotation[2], *dims))
            ground = scatter.Ground.of(doc, blocked)
            # Locked objects and those in a hidden layer are never removed (X5,
            # P8-D11): the candidates pass the one protection filter; the
            # protected still count for the spacing.
            among = object_ops.spare_protected(doc, selected or [o.objectid for o in doc.objects])[0]
            ids = scatter.reapply_ids(doc.objects, names, ground, filters, c.get("scatter_spacing"),
                                      among=among, footprint=(lambda crc: self._known(doc, crc)) if skip else None)
        except kernel.WriteRefusal as exc:
            c.report("error", f"Reapply scatter refused: {kernel.error_message(exc)}")
            return False
        where = "in the selection" if selected else "on the map"
        if not ids:
            c.report("info", f"Reapply scatter: every palette object {where} meets the filters and the spacing")
            return False
        done = self._shell_refresh(lambda: c._edit(lambda: doc.delete_objects(ids, label=REAPPLY_LABEL)))
        if done:
            c.report("info", f"Reapply scatter removed {len(ids)} objects {where}")
        return bool(done)


def _value(value):
    """A setting's value for a key (a palette by its entries)."""
    return value.entries if isinstance(value, Palette) else value

