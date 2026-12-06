"""The Objects Spline mode (W3): props along a centripetal Catmull-Rom.

Clicks add control points, a drag on a point moves it and Ctrl+click on a
point removes it; Enter (or the Apply command) places every previewed
object as one undo entry, "Place along spline", and Esc cancels. Placed
groups live in the sidecar and can be reopened as drafts.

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

from __future__ import annotations

import math
import zlib
from dataclasses import fields, replace
from typing import TYPE_CHECKING, TypedDict

import numpy as np
from numpy.random import Generator

from .. import kernel, seeded, spline_groups, splines
from ..document import MapDocument, footprint_refusal
from ..palette import Palette
from ..placement_tools import footprint_cells
from ..spline_groups import MIN_CONTROL_POINTS, SplineGroup, SplineMember, SplineSettings, WorldPoint
from ..splines import SplinePlan
from ..templates import TemplateChoice, TemplateProvider
from .object_tools import PlacedSplineOverlay, SplineOverlay
from .schema import Setting

if TYPE_CHECKING:
    from eaw_formats.ted_templates import Template, TemplateIndex

    from .objects import ObjectsController
    from ..placement_tools import Unresolved

MODE = "Spline"
LABEL = "Place along spline"
DETACH_LABEL = "Detach spline"
SPLINE_TYPES = ("Current type", "Palette")
HEADING_MODES = {"Along tangent": "tangent", "Random": "random", "Fixed": "fixed"}
CURVE_SAMPLES = 16
LIFT = 2.0
HANDLE_PIXELS = 12
SPLINE_SETTING_NAMES = tuple(field.name for field in fields(SplineSettings))


def type_crc(choice: TemplateChoice) -> int:
    """A choice's type crc without the kernel (as the hover ghost reads it)."""
    if choice.type_crc is not None:
        return choice.type_crc
    return zlib.crc32(choice.name.upper().encode("ascii")) & 0xffffffff


class SplineInputs(TypedDict):
    land: bool
    world: np.ndarray | None
    extent: tuple[float, float, float, float]
    bounds: tuple[tuple[float, float], tuple[float, float]] | None
    blocked: frozenset[tuple[int, int]]
    passability: np.ndarray | None
    refusal: str


class SplineTool:
    def __init__(self, controller: "ObjectsController") -> None:
        self.c = controller
        self.points: list[WorldPoint] = []
        self.hover: int | None = None
        self.dragging: int | None = None
        self.gesture = None        # the document gesture number, taken at the first point
        self._document = None      # the document the spline was started on
        self._overlay: SplineOverlay | None = None
        self._plan = SplinePlan()
        self._map = None           # (key, MapInputs): terrain, passability, blocked cells, bounds
        self._footprints = {}      # type crc -> raw footprint state (previews only)
        self._footprints_revision = None   # the document's footprint revision they were read at
        self._catalogue = None     # the game data and catalogue the footprints were read from
        self._choices: tuple[tuple[int, frozenset[int] | None], dict[str, TemplateChoice]] | None = None
        self._palette_template_errors: dict[TemplateChoice, str] = {}
        self._map_template_bytes: bytes | None = None
        self._palette_error = ""
        self._editable = None      # (key, the map's objects are editable)
        self._edits = 0            # map edits and replacements seen (the retained inputs' epoch)
        self._idle = False         # an idle prepare is scheduled
        self._stale = False        # inputs changed under a drag; the preview is rebuilt when it ends
        self._drag_start_status: str = ""
        self.applying = False
        self._opened_group: SplineGroup | None = None
        self.draft_member_ids: frozenset[int] = frozenset()
        self._placed_overlays: tuple[PlacedSplineOverlay, ...] = ()
        self._placed_key: tuple[MapDocument | None, tuple[tuple[str, str], ...], int | None] | None = None

    # -- state ---------------------------------------------------------------

    def pending(self) -> bool:
        return bool(self.points)

    def overlay(self) -> SplineOverlay | None:
        active_index: int | None = self.dragging if self.dragging is not None else self.hover
        if self._overlay is not None and self._overlay.active_index != active_index:
            # Hover changes the presentation without recomputing the ghost placement plan.
            return replace(self._overlay, active_index=active_index)
        return self._overlay

    def plan(self) -> SplinePlan:
        return self._plan

    def find_group(self, group_id: int | None) -> SplineGroup | None:
        doc: MapDocument | None = self.c.session.map_document
        if doc is None or group_id is None:
            return None
        return next((group for group in spline_groups.read_groups(doc.sidecar) if group.group_id == group_id), None)

    def selected_group(self) -> SplineGroup | None:
        doc: MapDocument | None = self.c.session.map_document
        selection: set[int] = set(self.c.selected_ids())
        if doc is None or not selection:
            return None
        groups: tuple[SplineGroup, ...] = spline_groups.read_groups(doc.sidecar)
        matches: list[SplineGroup] = [group for group in groups if selection.intersection(group.member_ids)]
        return matches[0] if len(matches) == 1 else None

    def editing_group(self) -> SplineGroup | None:
        return self.find_group(self._opened_group.group_id) if self._opened_group is not None else None

    def detach_target(self) -> SplineGroup | None:
        if self.pending():
            return self.editing_group()
        return self.selected_group()

    def reopen(self, group: SplineGroup) -> bool:
        doc: MapDocument | None = self._active_document()
        if doc is None or self.pending():
            return False
        settings: SplineSettings = group.settings
        if settings.spline_types not in SPLINE_TYPES or settings.spline_heading not in tuple(HEADING_MODES):
            self.c.report("warning", "Cannot edit spline: unknown type or heading mode")
            return False
        values: dict[str, object] = {}
        for name in SPLINE_SETTING_NAMES:
            setting: Setting = self.c.setting(name)
            value: object = getattr(settings, name)
            error: str = setting.check(self.c, value)
            if error:
                self.c.report("warning", f"Cannot edit spline: {setting.label}: {error}")
                return False
            values[name] = setting.coerce(value)
        choice: TemplateChoice | None = settings.placement_type
        template_error: str = ""
        if settings.spline_types == "Palette":
            if not self._catalogue_current():
                self._drop_catalogue()
            template_error = self._check_palette_templates(settings.palette, doc)
        elif choice is not None:
            template_error = self._check_template(choice, doc.kind)
        if template_error:
            self.c.report("warning", f"Cannot edit spline: {template_error}")
            return False
        if not self.c.set("mode", MODE) or self.c.hub.tool() != "Place":
            return False
        if not self.c.hub.session_controller.set("mirror", group.mirror):
            return False
        self._opened_group = group
        self.c.load_spline_settings(values)
        self._document = doc
        self.gesture = group.gesture
        self.points = list(group.points)
        self._publish_draft_members(doc, group)
        self.update()
        return True

    def _publish_draft_members(self, doc: MapDocument, group: SplineGroup) -> None:
        matched: frozenset[SplineMember] = spline_groups.matching_members(
            group.members, doc.objects, doc.preview_bytes
        )
        self._set_draft_members(frozenset(member.object_id for member in matched))

    def _set_draft_members(self, ids: frozenset[int]) -> None:
        if ids != self.draft_member_ids:
            self.draft_member_ids = ids
            self.c.draft_members_changed.emit(ids)

    def _check_template(self, choice: TemplateChoice, map_kind: str) -> str:
        provider: TemplateProvider | None = self.c.provider
        description: str = f"{choice.name} ({choice.source})"
        if provider is None or not provider.enabled(choice):
            return f"{description}: template source is unavailable"
        resolved: tuple[TemplateIndex, Template] | None = self.c.guarded(description, lambda: provider.resolve(choice))
        if resolved is None:
            return f"{description}: template could not be resolved"
        template_kind: str = resolved[1].kind
        if template_kind != map_kind:
            return f"{description}: template is for {template_kind} maps"
        return ""

    def _check_palette_templates(self, palette: Palette, doc: MapDocument) -> str:
        catalogue: dict[str, TemplateChoice] = self._palette_choices()
        # A map choice can resolve to a different record even when the type list stays the same.
        map_bytes: bytes = doc.preview_bytes
        if self._map_template_bytes is not map_bytes:
            self._map_template_bytes = map_bytes
            self._palette_template_errors = {
                choice: error for choice, error in self._palette_template_errors.items() if choice.source != "map"
            }
        errors: list[str] = []
        for name in palette.names:
            choice: TemplateChoice | None = catalogue.get(name.upper())
            if choice is None:
                errors.append(f"{name}: no available template")
                continue
            if choice not in self._palette_template_errors:
                self._palette_template_errors[choice] = self._check_template(choice, doc.kind)
            error: str = self._palette_template_errors[choice]
            if error:
                errors.append(error)
        return "Unusable palette entries: " + "; ".join(errors) if errors else ""

    def detach(self) -> bool:
        group: SplineGroup | None = self.detach_target()
        doc: MapDocument | None = self._active_document()
        if group is None or doc is None or self.c.active():
            return False
        remaining: tuple[SplineGroup, ...] = tuple(
            other for other in spline_groups.read_groups(doc.sidecar) if other.group_id != group.group_id
        )
        return bool(self.c._edit(lambda: doc.set_sidecar(spline_groups.write_groups(doc.sidecar, remaining),
                                                        label=DETACH_LABEL)))

    def get_placed_overlays(self) -> tuple[PlacedSplineOverlay, ...]:
        """Reuse the sampled guides until group ownership or the open draft changes."""
        doc: MapDocument | None = self.c.session.map_document
        extra: tuple[tuple[str, str], ...] = doc.sidecar.extra if doc is not None else ()
        editing_id: int | None = self._opened_group.group_id if self._opened_group is not None else None
        key: tuple[MapDocument | None, tuple[tuple[str, str], ...], int | None] = (doc, extra, editing_id)
        if self._placed_key != key:
            groups: tuple[SplineGroup, ...] = spline_groups.read_groups(doc.sidecar) if doc is not None else ()
            self._placed_overlays = tuple(
                PlacedSplineOverlay(group.group_id, tuple(map(tuple, splines.catmull_rom(group.points, CURVE_SAMPLES))),
                                    LIFT)
                for group in groups if group.group_id != editing_id
            )
            self._placed_key = key
        return self._placed_overlays

    def _active_document(self) -> MapDocument | None:
        """The map document when its objects can be edited; the answer is
        retained until the next map edit or replacement."""
        doc = self.c.session.map_document
        if doc is None:
            return None
        key = (id(doc), self._edits)
        if self._editable is None or self._editable[0] != key:
            self._editable = (key, doc.objects_editable)
        return doc if self._editable[1] else None

    def map_edited(self) -> None:
        """Any map edit (undo and redo of other edits included): the preview
        follows the terrain and the objects as they now are."""
        self._edits += 1
        opened: SplineGroup | None = self._opened_group
        if opened is not None and not self.applying:
            current: SplineGroup | None = self.editing_group()
            # Membership-only changes still allow editing the same draft.
            if current is None or replace(current, members=opened.members) != opened:
                self.cancel(quiet=True)
            elif current.members != opened.members:
                doc: MapDocument = self._document
                self._opened_group = current
                self._publish_draft_members(doc, current)
        if self.points and not self.applying and self.dragging is None:
            self.update()
        else:
            if self.points and self.dragging is not None:
                self._stale = True
            self.schedule_prepare()
        previous_overlays: tuple[PlacedSplineOverlay, ...] = self._placed_overlays
        if self.c.get("mode") == MODE and self.get_placed_overlays() != previous_overlays:
            self.c.spline_changed.emit()

    def map_replaced(self) -> None:
        """Another document: nothing retained from the last one is reused."""
        self._edits += 1
        self._map = self._editable = self._choices = None
        self._map_template_bytes = None
        self._footprints = {}
        self._placed_key, self._placed_overlays = None, ()
        self.schedule_prepare()
        if self.c.get("mode") == MODE:
            self.c.spline_changed.emit()

    def types_changed(self) -> None:
        """The map's types changed: its map-source choices are read again
        (footprints belong to the catalogue, not the map)."""
        self._choices = None
        if self.points:
            self.update()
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
        """The host's game data or template catalogue may have changed (names,
        templates or the XML catalogue loaded): the footprints, palette types
        and blocked cells read from the old one are dropped and read again at
        idle, before the next gesture."""
        if self._catalogue_current():
            return
        self._drop_catalogue()
        self.schedule_prepare()

    def _drop_catalogue(self) -> None:
        self._catalogue = self._catalogue_state()
        self._footprints = {}
        self._choices = self._map = None

    def footprints_changed(self) -> None:
        """The host delivered footprints: the retained states and blocked
        cells are read again at idle, and a pending preview follows."""
        self._footprints, self._map = {}, None
        self.schedule_prepare()

    # -- retained inputs -----------------------------------------------------

    def schedule_prepare(self) -> None:
        """Read the retained inputs at the next idle turn (Spline mode only),
        so the first point's preview finds them ready."""
        if self._idle or self.c.get("mode") != MODE:
            return
        from ..ui.timers import call_later
        self._idle = True
        call_later(0, self.c, self._idle_prepare)

    def _idle_prepare(self) -> None:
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

    def prepare(self, doc: MapDocument | None = None) -> None:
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
        palette: Palette = self.c.get("palette")
        is_palette_mode: bool = self.c.get("spline_types") == "Palette"
        self._palette_error = self._check_palette_templates(palette, doc) if is_palette_mode else ""
        if palette:
            catalogue: dict[str, TemplateChoice] = self._palette_choices()
            candidates.extend(catalogue[name.upper()] for name in palette.names if name.upper() in catalogue)
        for candidate in candidates:
            self._footprint(doc, type_crc(candidate))

    # -- gestures ------------------------------------------------------------

    def add_point(self, x: float, y: float) -> bool:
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
        self.hover = len(self.points) - 1
        self.update()
        return True

    def remove_point(self, index: int | None) -> bool:
        if index is None or not 0 <= index < len(self.points) or self.dragging is not None:
            return False
        self.points.pop(index)
        self.hover = None
        if not self.points:
            return self.cancel(quiet=True) or True
        self.update()
        return True

    def remove_last(self) -> bool:
        return self.remove_point(len(self.points) - 1) if self.points else False

    def begin_drag(self, index: int | None) -> bool:
        if index is None or not 0 <= index < len(self.points):
            return False
        self.dragging = index
        if self.c.hub.session_controller.interface() == "modern":
            self._drag_start_status = self.status_text()
        return True

    def drag_to(self, x: float, y: float) -> bool:
        if self.dragging is None:
            return False
        self.points[self.dragging] = (float(x), float(y))
        self.update()
        return True

    def end_drag(self, final_point: WorldPoint | None = None) -> bool:
        dragged_index: int | None = self.dragging
        point_changed: bool = False
        if dragged_index is not None and final_point is not None:
            point_changed = self.points[dragged_index] != final_point
            self.points[dragged_index] = final_point
        self.dragging = None
        self._refresh_after_drag(dragged_index, point_changed=point_changed)
        return dragged_index is not None

    def cancel_drag(self) -> None:
        """A drag cancelled from outside (focus loss): the point stays where
        it was dragged to; the spline stays pending."""
        self.end_drag()

    def _refresh_after_drag(self, dragged_index: int | None, *, point_changed: bool) -> None:
        finished_modern_drag: bool = dragged_index is not None and self.c.hub.session_controller.interface() == "modern"
        preview_changed: bool = False
        if point_changed or (self._stale and self.points):
            preview_changed = self.update(notify=not finished_modern_drag)
        if not finished_modern_drag:
            return
        # Details waits for release so preview text cannot relayout during a drag.
        presentation_changed: bool = dragged_index != self.hover or self.status_text() != self._drag_start_status
        if preview_changed or presentation_changed:
            self.c.spline_changed.emit()

    def cancel(self, quiet: bool = False) -> bool:
        had: bool = bool(self.points) or self._overlay is not None
        self.points = []
        self.hover = self.dragging = self.gesture = self._document = None
        self._opened_group = None
        self._set_draft_members(frozenset())
        self.c.restore_spline_palette()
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

    def _inputs(self, doc: MapDocument) -> dict:
        """The document reads the preview needs, once per map edit (prepare)."""
        group: SplineGroup | None = self.editing_group()
        excluded_ids: frozenset[int] = frozenset(group.member_ids) if group is not None else frozenset()
        key = (id(doc), self._edits, id(doc.objects), doc.footprint_revision(), excluded_ids)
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
                    if obj.objectid in excluded_ids:
                        continue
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

    def _footprint(self, doc: MapDocument, crc: int) -> Unresolved | tuple[float, float, float, float] | None:
        """The type's raw footprint state, read once per footprint revision
        (prepare warms it; it never raises): the preview's state only."""
        revision = doc.footprint_revision()
        if self._footprints_revision != revision:
            self._footprints, self._footprints_revision = {}, revision
        if crc not in self._footprints:
            self._footprints[crc] = doc.footprint_state(crc) if doc.kind == "land" else None
        return self._footprints[crc]

    def _retained(self, doc: MapDocument, crc: int) -> tuple[float, float, float, float] | None:
        """The type's footprint for the preview: the retained state, a failed
        one refused with the document's reason. Never staged on: apply reads
        the current states through MapDocument.known_footprint."""
        state = self._footprint(doc, crc)
        refusal = footprint_refusal(crc, state)
        if refusal is not None:
            raise refusal
        return state

    def _palette_choices(self) -> dict[str, TemplateChoice]:
        provider: TemplateProvider | None = self.c.provider
        key: tuple[int, frozenset[int] | None] = (id(provider), self.c._map_types)
        if self._choices is None or self._choices[0] != key:
            found: dict[str, TemplateChoice] = {}
            if provider is not None:
                for choice in provider.choices():
                    if provider.enabled(choice):
                        found.setdefault(choice.name.upper(), choice)
            self._choices = (key, found)
            self._palette_template_errors.clear()
        return self._choices[1]

    def _sample_types(self, rng: Generator, count: int) -> tuple[list[TemplateChoice | None], int]:
        """The type of each position (None where it has none) and the count missing."""
        if self.c.get("spline_types") == "Palette":
            palette: Palette = self.c.get("palette") or Palette(())
            if not palette:
                return [None] * count, count
            catalogue: dict[str, TemplateChoice] = self._palette_choices()
            names: list[str] = palette.choose(rng, count)
            sampled: list[TemplateChoice | None] = [catalogue.get(name.upper()) for name in names]
            choices: list[TemplateChoice | None] = [
                choice if choice is not None and not self._palette_template_errors[choice] else None
                for choice in sampled
            ]
            return choices, sum(choice is None for choice in choices)
        choice: TemplateChoice | None = self.c.get("placement_type")
        if choice is None or self.c.provider is None or not self.c.provider.enabled(choice):
            return [None] * count, count
        return [choice] * count, 0

    def _compute(self, doc: MapDocument) -> SplinePlan:
        c = self.c
        distinct = len({p for p in self.points})
        if distinct < 2:
            return SplinePlan()
        interval = c.get("spline_interval")
        fallback = False
        if interval <= 0:
            interval, fallback = c.line_step(c.get("placement_type"))
        # Replacing a group requires all of its templates. New drafts can skip individual samples.
        if self._opened_group is not None and self._palette_error:
            return SplinePlan(step=interval, fallback=fallback, refusal=self._palette_error)
        rng = seeded.rng_for(c.get("spline_seed"), self.gesture or 0)
        mode = HEADING_MODES[c.get("spline_heading")]
        offset = c.get("spline_heading_offset")
        raw = splines.spline_positions(self.points, interval, jitter_along=c.get("spline_jitter_along"),
                                       jitter_across=c.get("spline_jitter_across"), heading_mode=mode,
                                       heading_offset=offset, fixed_heading=offset, rng=rng)
        choices: list[TemplateChoice | None]
        missing: int
        choices, missing = self._sample_types(rng, len(raw))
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

    def _fixed_height(self, inputs: dict) -> float | None:
        """The Fixed height z (row 3.1a): the typed Height, else the terrain
        under the first control point, as binary32; None when off or on space."""
        c = self.c
        if not c.get("spline_fixed_height") or not inputs["land"] or not self.points:
            return None
        height = c.get("spline_height")
        if height is None:
            height = float(self._ground(inputs, self.points[:1])[0])
        return float(np.float32(height))

    def _plan_positions(self, doc: MapDocument, inputs: SplineInputs,
                        raw: list[tuple[float, float, float]], choices: list[TemplateChoice | None],
                        skip: bool, interval: float, fallback: bool, missing: int) -> SplinePlan:
        def footprint(choice: TemplateChoice) -> tuple[float, float] | None:
            return self._retained(doc, type_crc(choice))

        return splines.plan_positions(
            raw, choices, extent=inputs["extent"], skip=skip, passability=inputs["passability"],
            blocked=inputs["blocked"], bounds=inputs["bounds"], footprint=footprint,
            mode=self.c.mirror_mode(), width=doc.width, height=doc.height, points=self.points,
            palette=self.c.get("spline_types") == "Palette", interval=interval,
            fallback=fallback, missing=missing)

    def update(self, *, notify: bool = True) -> bool:
        doc: MapDocument | None = self._document if self._document is self.c.session.map_document else None
        overlay: SplineOverlay | None = None
        previous_status: str = self.status_text()
        previous_refusal: str = self._plan.refusal
        self._stale = False
        if self.points and doc is not None:
            self.prepare(doc)                 # a no-op unless an input changed
            overlay = self._preview(doc)
        else:
            self._plan = SplinePlan()
        refusal: str = self._plan.refusal
        is_palette_refusal: bool = bool(refusal) and refusal == self._palette_error
        if is_palette_refusal and refusal != previous_refusal:
            self.c.report("warning", refusal)
        changed: bool = overlay != self._overlay or self.status_text() != previous_status
        self._overlay = overlay
        if changed and notify:
            self.c.spline_changed.emit()
        if self.dragging is None:
            # A point drag changes no command's availability: no refresh per move.
            self.c.request_refresh()
        return changed

    def _preview(self, doc: MapDocument) -> SplineOverlay:
        """Preview generation: the plan and the overlay from the points, the
        settings and the retained inputs only (no kernel, no game data)."""
        self._plan = self._compute(doc)
        return self._draw(doc, self._plan)

    def _ground(self, inputs: dict, xy: np.ndarray | tuple) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if inputs["world"] is None or not len(xy):
            return np.zeros(len(xy))
        from ..terrain import sample_heights
        return np.asarray(sample_heights(inputs["world"], xy[:, 0], xy[:, 1]), dtype=np.float64)

    def _draw(self, doc: MapDocument, plan: SplinePlan) -> SplineOverlay:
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

    def status_text(self) -> str:
        plan: SplinePlan = self._plan
        if not self.points:
            return ""
        if len(set(self.points)) < MIN_CONTROL_POINTS:
            return "Spline: click the next point (Enter places, Backspace removes the last, Esc cancels)"
        refusal: str = plan.refusal
        if refusal and refusal != self._palette_error:
            refusal = f"Skip occupied cannot judge the cells: {refusal}"
        if refusal and self.c.hub.session_controller.interface() != "modern":
            return f"Spline: {refusal}"
        text: str = f"Spline: {len(plan.positions)} objects"
        if plan.step is not None:
            text += f" every {plan.step:.1f} units"
        if refusal:
            return f"{text}; {refusal}"
        if plan.z is not None:
            text += f" at height {plan.z:.1f}"
        if plan.dropped:
            text += f"; {plan.dropped} off the map dropped"
        if plan.skipped:
            text += f"; {plan.skipped} on occupied cells skipped"
        if plan.missing:
            text += (f"; {plan.missing} samples skipped because their templates are unusable"
                     if self.c.get("spline_types") == "Palette" else "; choose a type to place")
        if plan.mirrored:
            text += f" ({plan.mirrored} mirrored)"
        if plan.team:
            text += "; Team_NN types are placed once: live mirror skipped their images"
        return text

    # -- commit --------------------------------------------------------------

    def apply(self) -> bool:
        c = self.c
        doc = self._active_document()
        if doc is None or doc is not self._document:
            c.report("warning", "Open a map whose objects can be edited")
            return False
        if self.dragging is not None:
            return False
        if len(set(self.points)) < MIN_CONTROL_POINTS:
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
        group: SplineGroup | None = self.editing_group()
        member_ids: tuple[int, ...] = ()
        if group is not None:
            matched: frozenset[SplineMember] = spline_groups.matching_members(
                group.members, doc.objects, doc.preview_bytes
            )
            member_ids = tuple(member.object_id for member in group.members if member in matched)
            if member_ids and not c._validate_ids(member_ids):
                return False
        if (c.get("spline_skip_occupied") and doc.kind == "land" and doc.heights is not None
                and doc.passability is not None):
            # Staging: every footprint the plan consulted
            # (the map's objects' and the placed types'), as the document
            # now has it; never the preview's retained states.
            try:
                excluded_ids: frozenset[int] = frozenset(member_ids)
                for crc in ({obj.type_crc for obj in doc.objects
                             if obj.type_crc is not None and obj.objectid not in excluded_ids}
                            | {type_crc(choice) for choice in plan.choices}):
                    doc.known_footprint(crc)
            except kernel.WriteRefusal as exc:
                c.report("error", f"Spline not placed: {kernel.error_message(exc)}")
                return False
        if not plan.positions:
            reason: str = "every position is off the map or occupied"
            if plan.missing and c.get("spline_types") == "Palette":
                reason = self._palette_error or "add types to the palette"
            elif plan.missing:
                reason = "choose a type to place"
            c.report("warning", f"Spline not placed: {reason}")
            return False
        hub = c.hub
        begin = getattr(hub.host, "_begin_shell_refresh", None)
        token = begin() if callable(begin) else None
        self.applying = True
        try:
            ids: list[int] | None = c._edit(lambda: self._commit_group(doc, plan, group, member_ids))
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
        if plan.missing:
            text += f"; {plan.missing} samples skipped. {self._palette_error}"
        c.report("info", text)
        return True

    def _commit_group(
        self, doc: MapDocument, plan: SplinePlan, previous: SplineGroup | None, member_ids: tuple[int, ...],
    ) -> list[int]:
        groups: tuple[SplineGroup, ...] = spline_groups.read_groups(doc.sidecar)
        group_id: int = previous.group_id if previous is not None else max(
            (group.group_id for group in groups), default=0
        ) + 1
        settings: SplineSettings = SplineSettings(**{name: self.c.get(name) for name in SPLINE_SETTING_NAMES})
        with doc.held_notifications(), doc.grouped(LABEL):
            # Place while old objects can still supply in-map templates. Both edits roll back on refusal.
            ids: list[int] = doc.place_objects(self.c.provider, plan.choices[0], plan.positions,
                                              headings=plan.headings, choices=plan.choices, label=LABEL, z=plan.z)
            if member_ids:
                doc.delete_objects(member_ids, label=LABEL)
            recorded: dict[int, SplineMember] = spline_groups.calculate_member_proofs(
                doc.preview_bytes, doc.objects, set(ids)
            )
            members: tuple[SplineMember, ...] = tuple(recorded[object_id] for object_id in ids)
            group = SplineGroup(group_id, tuple(self.points), settings, self.gesture or 0,
                                self.c.mirror_mode(), members)
            updated: tuple[SplineGroup, ...] = (*groups, group)
            if previous is not None:
                updated = tuple(group if other.group_id == group_id else other for other in groups)
            doc.set_sidecar(spline_groups.write_groups(doc.sidecar, updated), label=LABEL)
        return ids


def _space_extent(doc: MapDocument) -> tuple[float, float, float, float]:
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


def reroll(seed: int) -> int:
    """A new seed from the old one, deterministically (never an unseeded stream)."""
    return zlib.crc32(f"{int(seed)}:reroll".encode()) & 0x7fffffff
