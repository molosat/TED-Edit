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

Ring, Polygon and Rectangle fill an area using the same computation for
preview and placement. Handle drags move the outline immediately and queue
the fill on a throttled timer. Focus loss ends the drag and keeps the field.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QTimer

from .. import kernel, object_ops, scatter, seeded, space_props, symmetry
from ..gameplay import team_of
from ..palette import Palette
from ..templates import TemplateChoice
from ..document import footprint_refusal
from ..placement_tools import footprint_cells, measure_model_extent
from .object_tools import FieldOverlay
from .spline_tool import type_crc

if TYPE_CHECKING:
    from ..document import MapDocument
    from .objects import ObjectsController
    from ..scatter import Filters

WorldPoint = tuple[float, float]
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
EMPTY_SPREAD = scatter.EMPTY_SPREAD
FIELD_SHAPES = ("Ring", "Polygon", "Rectangle")
RING_OUTER_RADIUS_SETTING = "scatter_ring_outer_radius"
RING_INNER_RADIUS_SETTING = "scatter_ring_inner_radius"
MAX_RING_INNER_PERCENT: int = int(scatter.PERCENT_SCALE) - 1
RECTANGLE_WIDTH_SETTING = "scatter_rectangle_width"
RECTANGLE_HEIGHT_SETTING = "scatter_rectangle_height"
RING_DIMENSIONS = (RING_OUTER_RADIUS_SETTING, RING_INNER_RADIUS_SETTING)
RECTANGLE_DIMENSIONS = (RECTANGLE_WIDTH_SETTING, RECTANGLE_HEIGHT_SETTING)
FIELD_DIMENSION_DECIMALS = 2
FIELD_DIMENSION_STEP_WORLD = 0.01
FIELD_DIMENSION_RANGE_WORLD = (0.0, 1_000_000.0)
FIELD_PREVIEW_INTERVAL_MS = 100
OPPOSITE_RECTANGLE_CORNER = 2
MODEL_DIAMETER_PER_RADIUS = 2
RING_EDGE = "Click the ring's outer edge"
RING_RADIUS = scatter.RING_RADIUS
POLYGON_CORNERS = scatter.POLYGON_CORNERS
POLYGON_AREA = scatter.POLYGON_AREA
INCOMPLETE = (RING_EDGE, POLYGON_CORNERS, scatter.RECTANGLE_SPAN)
BRUSH_ERASE = "Erase uses the Brush shape"
FIELD_HANDLE_PIXELS = 12


def _clamp_field_dimension(requested_world: float) -> float:
    minimum_world, maximum_world = FIELD_DIMENSION_RANGE_WORLD
    return max(minimum_world, min(requested_world, maximum_world))


class Stroke:
    """One density press-drag-release: its stamp centres and their result."""

    def __init__(self, document, gesture: int, press: tuple[float, ...], erase: bool) -> None:
        self.document, self.gesture, self.press, self.erase = document, gesture, tuple(press[:2]), erase
        self.centres = []          # world (x, y) of each stamp, in order
        self.position = np.asarray(press[:2], dtype=float)
        self.distance = 0.0        # travel since the last stamp, as StrokeEngine.move
        self.key = None            # the inputs the result was computed from
        self.catalogue = None      # and the catalogue state
        self.field = False         # a pending Ring or Polygon field (no stamp centres)
        self.shape = None          # its scatter.Ring or PolygonShape, when complete
        self.reset()

    def reset(self) -> None:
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
    def __init__(self, controller: "ObjectsController") -> None:
        self.c = controller
        self.stroke = None
        self._map = None           # (key, inputs): ground, roster
        self._footprints = {}      # type crc -> raw footprint state (previews only)
        self._footprints_revision = None   # the document's footprint revision they were read at
        self._catalogue = None     # the game data and catalogue the footprints were read from
        self._spacing_catalogue: tuple[object, ...] = ()
        self._model_spacing_world: dict[tuple[str, str], float] = {}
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
        self.applying = False      # a release is committing the stroke
        self.field_points: list[WorldPoint] = []
        self.field_hover: int | None = None
        self.field_dragging: int | None = None
        self._inner_radius_world: float | None = None
        self._inner_direction: WorldPoint | None = None
        self._syncing_dimensions = False
        self._replay_timer: QTimer = QTimer(controller)
        self._replay_timer.setSingleShot(True)
        self._replay_timer.timeout.connect(self._on_replay_timer_elapsed)

    # -- state ---------------------------------------------------------------

    def active(self) -> bool:
        return self.c.get("mode") == MODE and self.c.get("scatter_fill") == FILL

    def _active_document(self) -> MapDocument | None:
        doc = self.c.session.map_document
        if doc is None:
            return None
        # Kept per document (its load state by value, read without the
        # kernel): an edit does not change whether its objects can be edited.
        state = (doc.heights is None, "objects" in doc.errors)
        if self._editable is None or self._editable[0] is not doc or self._editable[1] != state:
            self._editable = (doc, state, doc.objects_editable)
        return doc if self._editable[2] else None

    def map_edited(self) -> None:
        """Any map edit, Undo and Redo of other edits included."""
        self._edits += 1
        if self.stroke is not None:
            self.refresh()
        else:
            self.schedule_prepare()

    def map_replaced(self) -> None:
        self.cancel_field(quiet=True)
        self._edits += 1
        self._map = self._editable = self._choices = None
        self._footprints = {}
        self._drop_depths()
        self.schedule_prepare()

    def types_changed(self) -> None:
        self._choices = None
        if self.stroke is not None:
            self.refresh()
        else:
            self.schedule_prepare()

    def _catalogue_state(self) -> tuple:
        provider = self.c.provider
        return (getattr(self.c.host, "game_data", None), provider,
                *(getattr(provider, name, None) for name in ("xml", "index", "game", "names")))

    def _catalogue_current(self) -> bool:
        state = self._catalogue
        return state is not None and all(a is b for a, b in zip(state, self._catalogue_state()))

    def catalogue_changed(self) -> None:
        if self._catalogue_current():
            return
        self.cancel_field(quiet=True)
        self._drop_catalogue()
        if self.stroke is not None:
            self.refresh()
        else:
            self.schedule_prepare()

    def _drop_catalogue(self) -> None:
        self._catalogue = self._catalogue_state()
        self._footprints = {}
        self._choices = self._map = None
        self._drop_depths()

    def _drop_depths(self) -> None:
        self._depths, self._hazards, self._depths_for = {}, {}, None

    def footprints_changed(self) -> None:
        """The host delivered footprints: the retained states and inputs are
        read again (a held stroke replays; its release refuses on a failure)."""
        self._footprints, self._map = {}, None
        if self.stroke is not None:
            self.refresh()
        else:
            self.schedule_prepare()

    def setting_changed(self, name: str) -> None:
        # Reactivating Objects can emit the current mode while selecting an asset.
        if name == "mode" and self.active():
            self.schedule_prepare()
            return
        if name in ("mode", "scatter_fill", "scatter_shape"):
            self.cancel_field(quiet=True)
        if name in (*RING_DIMENSIONS, *RECTANGLE_DIMENSIONS, "scatter_ring_inner"):
            if self.field_pending() and not self._syncing_dimensions:
                self._apply_field_dimension(name)
            return
        if name in INPUTS or name in ("mode", "scatter_fill"):
            if self.stroke is not None:
                self.refresh()
            else:
                self.schedule_prepare()

    def mirror_changed(self) -> None:
        if self.stroke is not None:
            self.refresh()

    # -- retained inputs -----------------------------------------------------

    def schedule_prepare(self) -> None:
        """Read the retained inputs at the next idle turn (the Density fill
        only), so the press finds them ready."""
        if self._idle or not self.active():
            return
        from ..ui.timers import call_later
        self._idle = True
        call_later(0, self.c, self._idle_prepare)

    def _idle_prepare(self) -> None:
        self._idle = False
        if not self.active():
            return
        try:
            self.prepare()
        except Exception:
            return  # an unreadable map reports when a stroke starts (prepare runs again)
        self.c.density_inputs_prepared.emit()

    def _ready(self, doc: MapDocument) -> bool:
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

    def _schedule_replay(self) -> None:
        delay_ms: int = FIELD_PREVIEW_INTERVAL_MS if self.field_dragging is not None else 0
        timer: QTimer = self._replay_timer
        # Release advances the final replay to the next idle turn.
        if not timer.isActive() or (delay_ms == 0 and timer.interval() != 0):
            timer.start(delay_ms)

    def _on_replay_timer_elapsed(self) -> None:
        stroke: Stroke | None = self.stroke
        if stroke is None or stroke.document is not self.c.session.map_document:
            return
        if self.field_dragging is not None:
            self._sync_field_dimensions()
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

    def _preview_failed(self, stroke: Stroke) -> None:
        """A replay that failed (at idle or at the release) leaves no
        preview, never the previous or a partial one, and the stroke stale
        (not queued again): a later replay or the release reads again, and
        release refuses while it fails."""
        stroke.key = None
        if self.c.scatter_ghosts:
            self.c.scatter_ghosts = ()
            self.c.scatter_changed.emit()

    def prepare(self, doc: MapDocument | None = None) -> dict | None:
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

    def _layered(self, doc: MapDocument | None) -> bool:
        """Whether z comes from the layer depths: Layer depth on a space map."""
        return doc is not None and doc.kind == "space" and self.c.get("scatter_depth") == LAYER_DEPTH

    def _layer_depths(self, doc: MapDocument) -> dict[int, None] | dict[int, float | None] | dict[int, float]:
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

    def _inputs(self, doc: MapDocument) -> dict:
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

    def _footprint_cache(self, doc: MapDocument) -> dict:
        """The raw states read this session, dropped when the document's
        footprint revision moves (a delivery, success or failure)."""
        revision = doc.footprint_revision()
        if self._footprints_revision != revision:
            self._footprints, self._footprints_revision = {}, revision
        return self._footprints

    def _footprint(self, doc: MapDocument, crc: int) -> tuple[float, float, float, float] | None:
        """The type's raw footprint state, read once per footprint revision
        (prepare warms it): the previews' and stamps' state only."""
        footprints = self._footprint_cache(doc)
        if crc not in footprints:
            footprints[crc] = doc.footprint_state(crc) if doc.kind == "land" else None
        return footprints[crc]

    def suggested_spacing_world(self) -> float:
        doc: MapDocument | None = self.c.session.map_document
        if doc is None or not self.active():
            return 0.0
        catalogue_state: tuple[object, ...] = self._catalogue_state()
        if not self._spacing_catalogue or any(
            held is not current for held, current in zip(self._spacing_catalogue, catalogue_state)
        ):
            self._spacing_catalogue = catalogue_state
            self._model_spacing_world.clear()
        palette, _missing = self.palette()
        return max((self._type_spacing_world(doc, name) for name in palette.names), default=0.0)

    def _type_spacing_world(self, doc: "MapDocument", name: str) -> float:
        choice: TemplateChoice = self._choice(name)
        if doc.kind == "land":
            footprint: object = self._footprint_cache(doc).get(type_crc(choice))
            if isinstance(footprint, tuple):
                width_world, height_world, *_offsets = footprint
                return math.hypot(width_world, height_world)
        key: tuple[str, str] = (doc.kind, name)
        if key not in self._model_spacing_world:
            self._model_spacing_world[key] = self._read_model_spacing_world(doc.kind, name)
        return self._model_spacing_world[key]

    def _read_model_spacing_world(self, kind: str, name: str) -> float:
        catalogue = getattr(self.c.provider, "xml", None)
        if catalogue is None:
            return 0.0
        if kind == "space":
            props: space_props.SpaceProps | None = space_props.read(catalogue, name)
            # The obstacle radius is the game's authored spacing scale for asteroids.
            if props is not None and props.radius:
                return props.radius
        game_data = getattr(self.c.host, "game_data", None)
        if game_data is None:
            return 0.0
        try:
            extent = measure_model_extent(game_data, catalogue, name, kind=kind)
        except ValueError:
            return 0.0  # A missing or unreadable model has no suggestion.
        far_x_world: float = abs(extent.centre_x_world) + extent.size_x_world * scatter.HALF_RATIO
        far_y_world: float = abs(extent.centre_y_world) + extent.size_y_world * scatter.HALF_RATIO
        return MODEL_DIAMETER_PER_RADIUS * math.hypot(far_x_world, far_y_world)

    def _retained(self, doc: MapDocument, crc: int) -> tuple[float, float, float, float] | None:
        """The type's footprint for the preview and the stroke's stamps: the
        retained state, a failed one refused with the document's reason.
        Never staged on: the release and Reapply read the current states
        (_known)."""
        state = self._footprint(doc, crc)
        refusal = footprint_refusal(crc, state)
        if refusal is not None:
            raise refusal
        return state

    def _known(self, doc: MapDocument, crc: int) -> tuple[float, float, float, float] | None:
        """The type's footprint at staging, through the document's one check,
        which reads the current state and refuses a
        failed one."""
        return doc.known_footprint(crc)

    def _consulted(self, doc: MapDocument, names: tuple[str, ...]) -> set[int]:
        """The types Skip occupied consults: the map's objects' and ``names``'."""
        return {obj.type_crc for obj in doc.objects if obj.type_crc is not None} | {
            scatter.name_crc(name) for name in names}

    def _unknown_footprint(self, doc: MapDocument) -> str:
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

    def _palette_choices(self) -> dict:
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

    def _choice(self, name: str) -> TemplateChoice | None:
        current = self.c.get("placement_type")
        if current is not None and current.name.upper() == name.upper() and not self.c.get("palette"):
            provider = self.c.provider
            return current if provider is not None and provider.enabled(current) else None
        return self._palette_choices().get(name.upper())

    def palette(self) -> tuple[Palette, tuple[str, ...]]:
        """(the palette the Density fill uses, the names it cannot place): the
        weighted palette, or the current type alone while it is empty."""
        pal: Palette | None = self.c.get("palette")
        current: TemplateChoice | None = self.c.get("placement_type")
        return scatter.field_palette(pal, lambda name: self._choice(name) is not None,
                                     current.name if current is not None else None)

    def members(self) -> tuple[str, ...]:
        """The palette's names, by which Erase and Reapply know their objects
        (the current type alone while the palette is empty)."""
        pal = self.c.get("palette")
        if pal:
            return pal.names
        current = self.c.get("placement_type")
        return (current.name,) if current is not None else ()

    def filters(self) -> Filters:
        c = self.c
        return scatter.Filters(max_slope=float(c.get("scatter_max_slope") or 0.0),
                               height_min=c.get("scatter_height_min"), height_max=c.get("scatter_height_max"),
                               codes=frozenset(c.get("scatter_codes")),
                               skip_occupied=bool(c.get("scatter_skip_occupied")))

    def _key(self) -> tuple:
        """The inputs a stroke's result depends on, by value: the map edits
        seen, the footprint revision, the live mirror and the settings."""
        c = self.c
        doc = c.session.map_document
        revision = None if doc is None else doc.footprint_revision()
        return (self._edits, revision, c.mirror_mode(), tuple(_value(c.get(name)) for name in INPUTS),
                tuple(self.field_points), self._inner_radius_world)

    def _current(self, stroke: Stroke) -> bool:
        """Whether the stroke's result was computed from the current inputs
        (the catalogue's long-lived objects compared by identity, as the
        Spline mode keeps them)."""
        return (stroke.key == self._key() and stroke.catalogue is not None
                and all(a is b for a, b in zip(stroke.catalogue, self._catalogue_state())))

    # -- strokes -------------------------------------------------------------

    def refusal(self, erase: bool) -> str:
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

    def begin(self, point: tuple[float, ...], *, erase: bool = False) -> bool:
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

    def move(self, point: tuple[float, float, float]) -> None:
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

    def refresh(self, *, prepared: bool = False) -> None:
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

    def _compute(self, added: list[tuple[float, float]] | None = None, *, prepared: bool = False) -> bool:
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

    def _setup(self, stroke: Stroke) -> None:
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

    def _compute_field(self, prepared: bool) -> bool:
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

            def accept(points: list[tuple[float, float]]) -> np.ndarray:
                return scatter.accept_mask(points, ground, filters)
            # Each accepted point places itself and, under live mirror, its images.
            per_point = 1 + symmetry.image_count(c.mirror_mode())
            try:
                scatter.fill_area(stroke.rng, stroke.shape, c.get("scatter_density"), c.get("scatter_spacing"),
                                  stroke.index, ground, filters, claim=lambda x, y, pick: self._claim(x, y, pick, accept),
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

    def _stamp(self, centre: tuple[float, float]) -> None:
        stroke, c = self.stroke, self.c
        filters = self.filters()
        ground = stroke.ground
        mode = c.mirror_mode()

        def accept(points: np.ndarray) -> np.ndarray:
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

            def sample_accept(points: np.ndarray) -> np.ndarray:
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

    def _exhaust(self, stroke: Stroke, name: str) -> None:
        """A Team_NN type is drawn once under Mirror: later draws skip it."""
        stroke.teams.add(name.upper())
        stroke.live = Palette(tuple(entry for entry in stroke.live.entries if entry[0].upper() not in stroke.teams))

    def _claim(self, x: float, y: float, pick: np.ndarray, accept: Callable[..., Any],
               ) -> list[tuple[float, float]] | None:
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

    def _place(self, x: float, y: float, heading: float, choice: TemplateChoice) -> None:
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
            offset: float = scatter.z_offset(stroke.zrng, low, high)
            z = space_props.field_z(self._depths[crc], offset)
            stroke.zs.append(z)
            stroke.offsets.append(offset)
        elif stroke.ground.world is not None:
            from ..terrain import sample_height
            z = sample_height(stroke.ground.world, x, y)
        stroke.ghosts.append((crc, tuple(float(np.float32(v)) for v in (x, y, z)), float(np.float32(heading))))

    def _erase_stamp(self, centre: tuple[float, float]) -> None:
        stroke = self.stroke
        roster = [obj for obj in self._inputs(stroke.document)["roster"] if obj.objectid not in stroke.erased]
        found = scatter.erase_ids(roster, stroke.members, centre, self.c.get("scatter_radius"))
        # Never a locked object or one in a hidden layer (P8-D11).
        for objectid in object_ops.spare_protected(stroke.document, found)[0]:
            stroke.erased[objectid] = None

    def cancel(self) -> bool:
        """Drop a held stroke. A pending field stays (as a pending spline
        does through focus loss): only its handle drag ends, keeping the
        point where it was moved."""
        if self.field_pending():
            self.field_end_drag()
            return False
        had = self.stroke is not None
        self.stroke = None
        self._replay_timer.stop()
        if had:
            self.c.scatter_ghosts = ()
        self.schedule_prepare()
        return had

    def _clear(self) -> None:
        """Drop the stroke or the pending field, its points and ghosts."""
        field = self.field_pending() or bool(self.field_points)
        self.stroke = None
        self.field_points = []
        self.field_hover = self.field_dragging = None
        self._inner_direction = None
        self._inner_radius_world = None
        self._replay_timer.stop()
        self.c.scatter_ghosts = ()
        if field:
            self.c.scatter_changed.emit()
            self.c.request_refresh()      # Place field and Cancel field follow,
            self.c.hub.notify_actions()   # in the menus too
        self.schedule_prepare()

    def field_shape_name(self) -> str | None:
        shape: str = self.c.get("scatter_shape")
        return shape if self.active() and shape in FIELD_SHAPES else None

    def field_pending(self) -> bool:
        return self.stroke is not None and self.stroke.field

    def field_handles(self) -> tuple[WorldPoint, ...]:
        points: tuple[WorldPoint, ...] = tuple(self.field_points)
        if len(points) <= 1:
            return points
        shape_name: str | None = self.field_shape_name()
        if shape_name == "Rectangle":
            return scatter.rectangle_corners(*points)
        if shape_name != "Ring":
            return points
        centre, edge = points
        direction: WorldPoint = self._inner_direction or self._radial_direction(edge, toward_centre=True)
        inner_world: float = self._resolve_inner_radius(math.dist(centre, edge))
        inner: WorldPoint = (centre[0] + direction[0] * inner_world, centre[1] + direction[1] * inner_world)
        return (*points, inner)

    def _polygon_midpoints(self) -> tuple[WorldPoint, ...]:
        points: list[WorldPoint] = self.field_points
        if self.field_shape_name() != "Polygon" or len(points) < scatter.MIN_FIELD_CORNERS:
            return ()
        return tuple(((start[0] + end[0]) * scatter.HALF_RATIO, (start[1] + end[1]) * scatter.HALF_RATIO)
                     for start, end in zip(points, (*points[1:], points[0])))

    def field_hit_points(self) -> tuple[WorldPoint, ...]:
        return (*self.field_handles(), *self._polygon_midpoints()) if self.field_pending() else ()

    def field_overlay(self) -> FieldOverlay | None:
        if not self.field_pending() or not self.field_points:
            return None
        shape: scatter.Ring | scatter.PolygonShape | None
        _reason: str
        shape, _reason = self._field_shape()
        if shape is not None:
            outlines: tuple[tuple[WorldPoint, ...], ...] = shape.outline()
        elif self.field_shape_name() == "Polygon" and len(self.field_points) > 1:
            outlines = (tuple(self.field_points),)
        else:
            outlines = ()
        return FieldOverlay(outlines, self.field_handles(), self._polygon_midpoints())

    def _field_shape(self) -> tuple[scatter.Ring | scatter.PolygonShape | None, str]:
        points: list[WorldPoint] = self.field_points
        shape_name: str | None = self.field_shape_name()
        try:
            if shape_name == "Ring":
                if len(points) == 1:
                    return None, RING_EDGE
                outer_world: float = _clamp_field_dimension(math.dist(*points))
                return scatter.ring_field(points[0], self._resolve_inner_radius(outer_world), outer_world), ""
            if shape_name == "Rectangle":
                return scatter.rectangle_field(*points), ""
            return scatter.polygon_field(tuple(points)), ""
        except ValueError as error:
            return None, str(error)

    def _radial_direction(self, edge: WorldPoint, *, toward_centre: bool = False) -> WorldPoint:
        centre: WorldPoint = self.field_points[0]
        radius_world: float = math.dist(centre, edge)
        sign: int = -1 if toward_centre else 1
        if radius_world == 0:
            return float(sign), 0.0
        return (edge[0] - centre[0]) * sign / radius_world, (edge[1] - centre[1]) * sign / radius_world

    def _limit_inner_radius(self, requested_world: float, outer_world: float) -> float:
        # A displayed inner radius must stay distinguishable from the outer edge.
        return min(_clamp_field_dimension(requested_world), max(0.0, outer_world - FIELD_DIMENSION_STEP_WORLD))

    def _uses_ring_percentage(self) -> bool:
        return self.c.hub.session_controller.interface() == "legacy"

    def _calculate_inner_radius_from_percentage(self, outer_world: float) -> float:
        inner_percent: int = min(self.c.get("scatter_ring_inner"), MAX_RING_INNER_PERCENT)
        return outer_world * inner_percent / scatter.PERCENT_SCALE

    def _resolve_inner_radius(self, outer_world: float) -> float:
        if self._uses_ring_percentage():
            return self._calculate_inner_radius_from_percentage(outer_world)
        # Modern uses the default percentage until a radius is set or the edge is drawn.
        inner_world: float | None = self._inner_radius_world
        if inner_world is None:
            inner_world = self._calculate_inner_radius_from_percentage(outer_world)
        return self._limit_inner_radius(inner_world, outer_world)

    def _set_ring_edge(self, point: WorldPoint) -> None:
        centre: WorldPoint = self.field_points[0]
        requested_world: float = math.dist(centre, point)
        outer_world: float = _clamp_field_dimension(requested_world)
        if outer_world != requested_world:
            direction: WorldPoint = self._radial_direction(point)
            point = (centre[0] + direction[0] * outer_world, centre[1] + direction[1] * outer_world)
        if not self._uses_ring_percentage():
            self._inner_radius_world = self._resolve_inner_radius(outer_world)
        self.field_points[1:] = [point]

    def _sync_field_dimensions(self) -> None:
        if self.field_shape_name() == "Ring":
            has_edge: bool = len(self.field_points) > 1
            outer_world: float = 0.0
            inner_world: float | None = self._inner_radius_world
            if has_edge:
                outer_world = _clamp_field_dimension(math.dist(*self.field_points))
                inner_world = self._resolve_inner_radius(outer_world)
            values: dict[str, float | int | None] = {
                RING_OUTER_RADIUS_SETTING: outer_world,
                RING_INNER_RADIUS_SETTING: inner_world,
            }
        elif self.field_shape_name() == "Rectangle":
            first, opposite = self.field_points
            values = {
                RECTANGLE_WIDTH_SETTING: _clamp_field_dimension(abs(opposite[0] - first[0])),
                RECTANGLE_HEIGHT_SETTING: _clamp_field_dimension(abs(opposite[1] - first[1])),
            }
        else:
            return
        self._load_field_dimensions(values)

    def _load_field_dimensions(self, values: dict[str, float | int | None]) -> None:
        self._syncing_dimensions = True
        try:
            self.c.load(values)
        finally:
            self._syncing_dimensions = False

    def _apply_field_dimension(self, name: str) -> None:
        shape_name: str | None = self.field_shape_name()
        if shape_name == "Ring" and name in (*RING_DIMENSIONS, "scatter_ring_inner"):
            self._resize_ring(name)
        elif shape_name == "Rectangle" and name in RECTANGLE_DIMENSIONS:
            first, opposite = self.field_points
            width_world: float = math.copysign(self.c.get(RECTANGLE_WIDTH_SETTING), opposite[0] - first[0])
            height_world: float = math.copysign(self.c.get(RECTANGLE_HEIGHT_SETTING), opposite[1] - first[1])
            self.field_points[1] = (first[0] + width_world, first[1] + height_world)
        else:
            return
        self._field_changed()

    def _resize_ring(self, name: str) -> None:
        has_edge: bool = len(self.field_points) > 1
        if name == "scatter_ring_inner":
            if has_edge and not self._uses_ring_percentage():
                outer_world: float = math.dist(*self.field_points)
                inner_world: float = self._calculate_inner_radius_from_percentage(outer_world)
                self._inner_radius_world = self._limit_inner_radius(inner_world, outer_world)
            return
        if self._uses_ring_percentage():
            return
        if name == RING_INNER_RADIUS_SETTING:
            self._inner_radius_world = self.c.get(name)
            if has_edge:
                self._inner_radius_world = self._resolve_inner_radius(math.dist(*self.field_points))
            return
        centre: WorldPoint = self.field_points[0]
        edge: WorldPoint = self.field_points[-1]
        requested_outer_world: float = _clamp_field_dimension(self.c.get(name))
        direction: WorldPoint = self._radial_direction(edge)
        self._set_ring_edge((centre[0] + direction[0] * requested_outer_world,
                             centre[1] + direction[1] * requested_outer_world))

    def _field_changed(self) -> None:
        # The outline tracks every move. Refreshing the bound editors relays
        # multiple setting changes, so update them on the preview timer during a drag.
        if self.field_dragging is None:
            self._sync_field_dimensions()
        self.c.scatter_changed.emit()
        self._schedule_replay()

    def field_add_point(self, x: float, y: float) -> bool:
        shape: str | None = self.field_shape_name()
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
            self.c.request_refresh()
            self.c.hub.notify_actions()   # Place field and Cancel field, in the menus
        point: WorldPoint = (float(x), float(y))
        if shape == "Rectangle":
            if self.field_points:
                self._drag_rectangle_corner(OPPOSITE_RECTANGLE_CORNER, point)
            else:
                self.field_points[:] = [point, point]
        elif shape == "Ring" and self.field_points:
            self._set_ring_edge(point)
        else:
            self.field_points.append(point)
        self._field_changed()
        return True

    def can_remove_field_handle(self, index: int | None) -> bool:
        if index is None or not self.field_pending():
            return False
        if self.field_shape_name() == "Rectangle":
            return 0 <= index < len(self.field_handles())
        return 0 <= index < len(self.field_points)

    def field_remove(self, index: int | None) -> bool:
        if self.field_dragging is not None or not self.can_remove_field_handle(index):
            return False
        assert index is not None
        if self.field_shape_name() == "Rectangle":
            self._clear()
            return True
        self.field_points.pop(index)
        self.field_hover = None
        if self.field_points:
            if self.field_shape_name() == "Ring":
                self._inner_radius_world = None
                self._inner_direction = None
            self._field_changed()
        else:
            self._clear()
        return True

    def field_remove_last(self) -> bool:
        return self.field_remove(len(self.field_points) - 1)

    def field_begin_drag(self, index: int | None) -> bool:
        if not self.field_pending() or index is None:
            return False
        if not 0 <= index < len(self.field_hit_points()):
            return False
        is_ring_centre: bool = index == 0 and self.field_shape_name() == "Ring"
        if is_ring_centre and len(self.field_points) > 1:
            inner_world: float = self._resolve_inner_radius(math.dist(*self.field_points))
            if inner_world == 0:
                # The inner edge shares the centre on a disc. A drag can reopen the hole.
                index = len(self.field_points)
        self.field_dragging = index
        if self._replay_timer.isActive() and self._replay_timer.interval() == 0:
            self._replay_timer.start(FIELD_PREVIEW_INTERVAL_MS)
        return True

    def field_drag_to(self, x: float, y: float) -> bool:
        index: int | None = self.field_dragging
        if index is None:
            return False
        point: WorldPoint = (float(x), float(y))
        shape_name: str | None = self.field_shape_name()
        if shape_name == "Ring":
            self._drag_ring_handle(index, point)
        elif shape_name == "Rectangle":
            self._drag_rectangle_corner(index, point)
        elif index < len(self.field_points):
            self.field_points[index] = point
        else:
            corner: int = index - len(self.field_points) + 1
            self.field_points.insert(corner, point)
            self.field_dragging = self.field_hover = corner
        self._field_changed()
        return True

    def _drag_ring_handle(self, index: int, point: WorldPoint) -> None:
        centre: WorldPoint = self.field_points[0]
        if index == 0:
            self.field_points[0] = point
            if len(self.field_points) > 1:
                edge: WorldPoint = self.field_points[1]
                if not self._uses_ring_percentage():
                    edge = (edge[0] + point[0] - centre[0], edge[1] + point[1] - centre[1])
                self._set_ring_edge(edge)
        elif index == 1:
            self._set_ring_edge(point)
        else:
            self._inner_direction = self._radial_direction(point)
            outer_world: float = math.dist(*self.field_points)
            inner_world: float = self._limit_inner_radius(math.dist(centre, point), outer_world)
            if not self._uses_ring_percentage():
                self._inner_radius_world = inner_world
            elif outer_world > 0:
                # The Legacy handle edits the integer percentage without closing the ring.
                inner_percent: int = round(inner_world / outer_world * scatter.PERCENT_SCALE)
                self._load_field_dimensions({"scatter_ring_inner": min(inner_percent, MAX_RING_INNER_PERCENT)})

    def _drag_rectangle_corner(self, index: int, point: WorldPoint) -> None:
        corners: tuple[WorldPoint, ...] = scatter.rectangle_corners(*self.field_points)
        anchor: WorldPoint = corners[(index + OPPOSITE_RECTANGLE_CORNER) % len(corners)]
        delta_x_world: float = point[0] - anchor[0]
        delta_y_world: float = point[1] - anchor[1]
        point = (anchor[0] + math.copysign(_clamp_field_dimension(abs(delta_x_world)), delta_x_world),
                 anchor[1] + math.copysign(_clamp_field_dimension(abs(delta_y_world)), delta_y_world))
        first, opposite = self.field_points
        if index == 0:
            self.field_points[0] = point
        elif index == OPPOSITE_RECTANGLE_CORNER:
            self.field_points[1] = point
        elif index == 1:
            self.field_points[:] = [(first[0], point[1]), (point[0], opposite[1])]
        else:
            self.field_points[:] = [(point[0], first[1]), (opposite[0], point[1])]

    def field_end_drag(self) -> bool:
        if self.field_dragging is None:
            return False
        self.field_dragging = None
        self._sync_field_dimensions()
        stroke: Stroke | None = self.stroke
        assert stroke is not None
        if self._replay_timer.isActive() or not self._current(stroke):
            self._schedule_replay()
        return True

    def cancel_field(self, quiet: bool = False) -> bool:
        if not self.field_pending():
            return False
        self._clear()
        if not quiet:
            self.c.report("info", "Field cancelled")
        return True

    def field_apply(self) -> bool:
        """Enter: place the field through end()'s rules."""
        if not self.field_pending():
            self.c.report("warning", "Draw a field on the map first")
            return False
        if self.field_dragging is not None:
            return False
        return self.end()

    def end(self) -> bool:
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
            if self._replay_timer.isActive() or not self._current(stroke):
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

    def _shell_refresh(self, operation: Callable[..., Any]) -> bool | list[int] | None:
        hub = self.c.hub
        begin = getattr(hub.host, "_begin_shell_refresh", None)
        token = begin() if callable(begin) else None
        try:
            return operation()
        finally:
            if token is not None:
                hub.host._end_shell_refresh(token)

    def _commit(self, doc: MapDocument, stroke: Stroke) -> bool:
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

    def _erase(self, doc: MapDocument, stroke: Stroke) -> bool:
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

    def reapply(self) -> bool:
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
