"""Objects tool: Select and Place (the design notes recorded test results).

Edits go through the map document and its undo history. The 2D view's marker
selection mirrors the ordered session selection; the session is authoritative.
"""

from __future__ import annotations

import math
import random
from functools import partialmethod
from time import monotonic
from typing import TYPE_CHECKING, Any
from collections.abc import Callable, Sequence
from PySide6.QtCore import Signal
from .object_tools import PlacementState, ScatterStroke, RulerState
from .spline_tool import MODE as SPLINE, SPLINE_SETTING_NAMES, SPLINE_TYPES, SplineTool, reroll
from ..spline_groups import SplineGroup
from .density_tool import (
    FIELD_DIMENSION_DECIMALS,
    FIELD_DIMENSION_RANGE_WORLD,
    FIELD_SHAPES,
    MAX_RING_INNER_PERCENT,
    RECTANGLE_DIMENSIONS,
    RING_DIMENSIONS,
    DensityTool,
)
from ..palette import Palette
from .. import palettes_builtin
import numpy as np

from .. import kernel, object_layers, symmetry
from ..gameplay import team_of
from ..object_fields import PreparedTarget
from ..raster import grid_to_world
from ..templates import TemplateChoice
from ..variant_family import family_members
from .base import ToolController
from .schema import (ANGLE_PRESENTATION, WORLD_POSITION_PRESENTATION, Applicability, Choice,
                     Command, CommitPolicy, NumericPresentation, Setting, StateSource, Visibility)
from .terrain import STAMP_TOOL

if TYPE_CHECKING:
    from . import Controllers
    from ..changes import Change
    from ..document import MapDocument, ObjectClipboardEntry, ReplaceResult
    from ..kernel import ObjectOperation
    from ..model import ObjectInfo
    from PySide6.QtCore import QSettings

OBJECT_COMMANDS = ("objects.delete", "objects.cut", "objects.copy", "objects.paste",
                   "objects.duplicate", "objects.rotate", "objects.variant_next", "objects.variant_previous")
FALLBACK_NOTE = "; model bounds unavailable, using Spacing + 20 world units"
TEAM_MIRROR_NOTE = "Team_NN types are placed once: live mirror skipped their images"
PALETTE_PRESET_ROW_ORDER = 41
SAVED_PALETTE_ROW_ORDER = 42


def off_grid_note(count: int) -> str:
    return f"{count} mirrored image{'s' if count != 1 else ''} off the map skipped" if count else ""


def _verified() -> bool:
    from .. import templates  # read at call time; tests patch it
    return templates.IN_MAP_DUPLICATE_VERIFIED


def _selected(controller: ObjectsController) -> bool:
    editable, _, _ = controller.capabilities()
    return (editable and bool(controller.selected_ids()) and not controller.active()
            and controller.hub.tool() == "Select")


SELECT_REASON = "Select objects with the Select tool on an editable map"
ROTATE_STEP_DEG = 15.0


def _delete(c: ObjectsController) -> Applicability:
    return Applicability.when(_selected(c) and c.capabilities()[2], SELECT_REASON)


def _rotate(c: ObjectsController) -> Applicability:
    # R (and Q, E) turn an armed prefab's ghost (X5) and change no object.
    prefabs = getattr(c.hub, "prefabs", None)
    if prefabs is not None and prefabs.armed():
        return Applicability.when(True)
    return Applicability.when(_selected(c) and c.capabilities()[1], SELECT_REASON)


def _rotate_step(c: ObjectsController) -> Applicability:
    if c.hub.tool() == STAMP_TOOL:
        return c.hub.registry.state("shape.stamp_turn")
    return _rotate(c)


def _copy(c: ObjectsController) -> Applicability:
    return Applicability.when(_selected(c) and _verified(), SELECT_REASON)


def _cut(c: ObjectsController) -> Applicability:
    return Applicability.when(_selected(c) and c.capabilities()[2] and _verified(), SELECT_REASON)


def _duplicate(controller: "ObjectsController") -> Applicability:
    from ..templates import IN_MAP_NOTICE

    if not _verified():
        return Applicability.when(False, IN_MAP_NOTICE)
    # Let the host own the gate tooltip so enabling the action clears it again.
    return Applicability.when(_selected(controller), SELECT_REASON)


def _paste(c: ObjectsController) -> Applicability:
    editable, _, _ = c.capabilities()
    return Applicability.when(bool(editable and not c.active() and c.hub.tool() == "Select"
                                   and c.clipboard and _verified()), "Copy objects first")


def _placing(c: ObjectsController) -> Applicability:
    return Applicability.when(c.capabilities()[0], "Open a map whose objects can be edited")


def _variant_availability(controller: ObjectsController) -> Applicability:
    placement: Applicability = controller.applicability("placement_type")
    if not placement.enabled:
        return placement
    tool: str | None = controller.hub.tool()
    is_placing: bool = tool in ("Select", "Place") and controller.get("mode") == tool
    return Applicability.when(is_placing and controller.get("placement_type") is not None,
                              "Choose a type with the Select or Place tool")


MODES = ("Select", "Place", "Eyedropper", "Scatter", "Ruler", SPLINE)
# The modes the Place tool runs; the others run under Select.
PLACE_MODES = ("Place", "Scatter", SPLINE)
SPLINE_REASON = "Used by the Spline mode"


def _spline(c: ObjectsController) -> Applicability:
    return Applicability.when(c.get("mode") == SPLINE, SPLINE_REASON)


def _spline_land(c: ObjectsController) -> Applicability:
    doc = c.session.map_document
    land = getattr(doc, "kind", None) == "land" and getattr(doc, "heights", None) is not None
    return Applicability.when(c.get("mode") == SPLINE and land,
                              SPLINE_REASON if c.get("mode") != SPLINE else "Space maps have no terrain height")


def _spline_fixed(c: ObjectsController) -> Applicability:
    applies = _spline_land(c)
    if not applies.enabled:
        return applies
    return Applicability.when(c.get("spline_fixed_height"), "Used when Fixed height is on")


SPLINE_HEIGHT_RANGE = (-100000.0, 100000.0)    # both shells' Height editors (row 3.1a)


def _spline_height(c: ObjectsController, value: float | None) -> str:
    if value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)
                         and math.isfinite(value) and abs(value) <= 100000):
        return ""
    return "Expected a world height, or off"


def _spline_pending(c: ObjectsController) -> Applicability:
    return Applicability.when(c.get("mode") == SPLINE and c.spline.pending() and c.capabilities()[0],
                              "Click on the map to start a spline in the Spline mode")


def _can_edit_spline(controller: "ObjectsController") -> Applicability:
    if controller.spline.pending():
        return Applicability.when(False, "Place or cancel the pending spline first")
    return Applicability.when(controller.capabilities()[0] and controller.spline.selected_group() is not None,
                              "Select objects from one spline group")


def _can_reroll_spline(controller: "ObjectsController") -> Applicability:
    mode_state: Applicability = _spline(controller)
    return mode_state if mode_state.enabled else _can_edit_spline(controller)


def _can_detach_spline(controller: "ObjectsController") -> Applicability:
    return Applicability.when(controller.capabilities()[0] and controller.spline.detach_target() is not None,
                              "Open a spline group or select one of its objects")


def _palette_add(c: ObjectsController) -> Applicability:
    return Applicability.when(c.get("placement_type") is not None, "Choose a type to add")


def _palette_remove(c: ObjectsController) -> Applicability:
    choice = c.get("placement_type")
    return Applicability.when(choice is not None and c.get("palette").contains(choice.name),
                              "The current type is not in the palette")


def _palette_clear(c: ObjectsController) -> Applicability:
    return Applicability.when(bool(c.get("palette")), "The palette is empty")


# The Scatter mode's Density fill (W5, Phase 7 verification criteria).
FILLS = ("Rate", "Density")
DENSITY_RANGE_PER_AREA_UNIT = (0.01, 50.0)
DENSITY_DECIMAL_PLACES = 2
DENSITY_STEP_PER_AREA_UNIT = .01
# A shifted log keeps the first thumb increment above the stored density step.
DENSITY_TRACK_LOG_OFFSET_PER_AREA_UNIT = 5.0
SCATTER_RATE_RANGE_PER_SECOND = (.5, 10.)
SCATTER_RATE_STEP_PER_SECOND = .05
SCATTER_RADIUS_RANGE_WORLD = (1., 200.)
PLACEMENT_SPACING_RANGE_WORLD = (0., 100.)
SPLINE_INTERVAL_WORKING_RANGE_WORLD = (0., 500.)
GRID_COLUMN_RANGE_COUNT = (1, 1000)
DEFAULT_RING_OUTER_RADIUS_WORLD = 100.0
MAX_SCATTER_SPACING_WORLD = 10_000.0
SCATTER_SPACING_DECIMALS = 1
DENSITY_REASON = "Used by the Scatter mode's Density fill"
SPACE_FILTER_REASON = "Space maps have no terrain: the slope, height and passability filters are off"


def _density(c: ObjectsController) -> Applicability:
    return Applicability.when(c.get("mode") == "Scatter" and c.get("scatter_fill") == "Density", DENSITY_REASON)


def _density_terrain(c: ObjectsController) -> Applicability:
    if c.space():
        return Applicability.when(False, SPACE_FILTER_REASON)
    return _density(c)


# The Z spread on space maps (M9 Decision 4): the lazy "Field" group's rows,
# hidden unless the Density fill is chosen on a space map.
DEPTHS = ("Zero", "Layer depth")
FIELD_SPACE_REASON = "Space maps only"
ZERO_DEPTH_REASON = "Choose Layer depth to spread z"


def _field_space(c: ObjectsController) -> Applicability:
    if not (c.space() and c.get("scatter_fill") == "Density"):
        return Applicability(Visibility.HIDDEN, FIELD_SPACE_REASON)
    return _density(c)


def _z_spread(c: ObjectsController) -> Applicability:
    state = _field_space(c)
    if not state.enabled:
        return state
    return Applicability.when(c.get("scatter_depth") == "Layer depth", ZERO_DEPTH_REASON)


LEGACY_SCATTER_SHAPES = ("Brush", "Ring", "Polygon")
SHAPES = ("Brush", *FIELD_SHAPES)
RING_REASON = "Used by the Ring shape"
FIELD_PENDING_REASON = "Draw a Ring, Polygon or Rectangle on the map"


def _scatter_shape(controller: "ObjectsController") -> Applicability:
    if controller.get("mode") != "Scatter":
        return Applicability(Visibility.HIDDEN, "Switch to Scatter mode")
    return Applicability.when(controller.capabilities()[0], "Open a map whose objects can be edited")


def _choose_scatter_shapes(controller: "ObjectsController") -> tuple[str, ...]:
    if controller.hub.session_controller.interface() == "legacy":
        return LEGACY_SCATTER_SHAPES
    return SHAPES


def _ring_inner(controller: "ObjectsController") -> Applicability:
    if controller.density.field_shape_name() != "Ring":
        return Applicability(Visibility.HIDDEN, RING_REASON)
    return _scatter_shape(controller)


def _field_dimensions(controller: "ObjectsController", shape: str) -> Applicability:
    if controller.density.field_shape_name() != shape:
        return Applicability(Visibility.HIDDEN, f"Used by the {shape} shape")
    return Applicability.when(controller.density.field_pending(), FIELD_PENDING_REASON)


def _field_pending(c: ObjectsController) -> Applicability:
    return Applicability.when(c.density.field_shape_name() is not None and c.density.field_pending()
                              and c.capabilities()[0], FIELD_PENDING_REASON)


NO_SAVED_PALETTES = "No saved palettes: type a palette name to save one"


def _palette_load(c: ObjectsController) -> Applicability:
    """The "Saved palettes" row (M9 Decision 5): shown with the Density
    fill on land and space alike (the built-ins are listed on space only);
    hidden while there is nothing to list (land with no saved palette)."""
    if c.get("scatter_fill") != "Density":
        return Applicability(Visibility.HIDDEN, DENSITY_REASON)
    state = _density(c)
    if not state.enabled:
        return state
    if not c.palette_choices():
        return Applicability(Visibility.HIDDEN, NO_SAVED_PALETTES)
    return state


def _palette_saved(controller: "ObjectsController") -> Applicability:
    if controller.get("mode") == "Scatter" and controller.saved_palette_choices():
        return _scatter_shape(controller)
    return Applicability(Visibility.HIDDEN, NO_SAVED_PALETTES)


def _palette_presets(controller: "ObjectsController") -> Applicability:
    if controller.space() and controller.get("mode") == "Scatter":
        return _scatter_shape(controller)
    return Applicability(Visibility.HIDDEN, "Space maps in Scatter mode")


def _reapply(c: ObjectsController) -> Applicability:
    density = _density(c)
    if not density.enabled:
        return density
    return Applicability.when(c.capabilities()[2] and bool(c.get("palette") or c.get("placement_type")),
                              "Add types to the palette on a map whose objects can be deleted")


def _height_bound(c: ObjectsController, value: float | None) -> str:
    if value is None:
        return ""
    if isinstance(value, (int, float)) and math.isfinite(value) and abs(value) <= 5000:
        return ""
    return "Expected a height from -5000 to 5000, or off"


def _codes(c: ObjectsController, value: frozenset | frozenset[int]) -> str:
    from ..scatter import CODE_NAMES
    known = {code for code, _name in CODE_NAMES}
    return "" if isinstance(value, frozenset) and value <= known else "Expected a set of passability codes"


def _palette_name(c: ObjectsController, value: str) -> str:
    return "" if str(value).strip() and "/" not in str(value) else "A palette name is required (no '/')"


# Arrange, drop and raise (Phase 8 X3): commands on the selection's unlocked
# targets, each one undo entry.
ARRANGE = "Arrange"
NO_TERRAIN = "Space maps have no terrain"


def _arrange_ready(c: ObjectsController) -> bool:
    editable, writes, _ = c.capabilities()
    return bool(editable and writes and c._select_tool_active() and not c.active())


def _arrange(c: ObjectsController) -> Applicability:
    return Applicability.when(_arrange_ready(c) and bool(c.selected_ids()), SELECT_REASON)


def _arrange_command(minimum: int, *, land: bool = False) -> Callable[..., Any]:
    def availability(c: ObjectsController) -> Applicability:
        if not (_arrange_ready(c) and c.selected_ids()):
            return Applicability.when(False, SELECT_REASON)
        if land and c.space():
            return Applicability.when(False, NO_TERRAIN)
        return Applicability.when(len(c.selected_ids()) >= minimum, f"Select at least {minimum} objects")
    return availability


FACE_MODE = "Switch to Select mode to face a point"


def _face_point(c: ObjectsController) -> Applicability:
    """Face a point fires on a Select press only (the viewport routes the
    other modes' presses to their own action), so it arms in Select mode."""
    state = _arrange_command(1)(c)
    if state.enabled and c.get("mode") != "Select":
        return Applicability.when(False, FACE_MODE)
    return state


def _relative(c: ObjectsController) -> Applicability:
    """The ± box shows only with a selection (nothing to offset otherwise), so
    an empty Properties surface keeps its layout."""
    if c.selected_ids():
        return Applicability()
    return Applicability(Visibility.HIDDEN, SELECT_REASON)


def _select_mode(c: ObjectsController) -> Applicability:
    return Applicability.when(c.get("mode") == "Select", "Used by the Select mode")


def _select_by(kind: str) -> Callable[..., Any]:
    def availability(c: ObjectsController) -> Applicability:
        doc = c.session.map_document
        if doc is None or c.primary() is None:
            return Applicability.when(False, "Select an object first")
        if kind == "zone" and c.space():
            return Applicability.when(False, "Space maps have no AI zones")
        return Applicability.when(True)
    return availability


# Groups (X5): a click on one member selects the group (pick).
def _group(c: ObjectsController) -> Applicability:
    doc = c.session.map_document
    if getattr(doc, "sidecar", None) is None:
        return Applicability.when(False, "Open a map")
    if object_layers.unreadable(doc.sidecar, "groups"):
        return Applicability.when(False, object_layers.GROUPS_UNREADABLE)
    return Applicability.when(len(c.selected_ids()) >= 2, "Select at least 2 objects")


def _ungroup(c: ObjectsController) -> Applicability:
    doc = c.session.map_document
    if getattr(doc, "sidecar", None) is None:
        return Applicability.when(False, "Open a map")
    if object_layers.unreadable(doc.sidecar, "groups"):
        return Applicability.when(False, object_layers.GROUPS_UNREADABLE)
    return Applicability.when(any(object_layers.group_of(doc.sidecar, oid) is not None
                                  for oid in c.selected_ids()), "The selection is not grouped")


REPLACE_REASON = "Open an editable map with objects"
REPLACE_SCOPES = ("Selection", "Whole map", "Inside the last lasso")
NO_LASSO = "Draw a lasso with the Select tool's Lasso shape first"


def _replace(c: ObjectsController) -> Applicability:
    editable, _, deletes = c.capabilities()
    doc = c.session.map_document
    return Applicability.when(bool(editable and deletes and _verified() and c.provider is not None
                                   and c.hub.tool() == "Select" and not c.active()
                                   and getattr(doc, "objects", ())), REPLACE_REASON)


class ObjectsController(ToolController):
    transients_cleared = Signal()
    hidden_changed = Signal(object)
    locked_changed = Signal(object)    # the ids of locked layers' present objects (P8-D11)
    objects_changed = Signal(object)
    types_changed = Signal()
    readout_changed = Signal()
    # SplineTool publishes draft and placed-guide changes to viewport overlays and the Modern status strip.
    spline_changed = Signal()
    # SplineTool emits the temporary member IDs to the 2D and 3D views.
    draft_members_changed = Signal(frozenset)
    # DensityTool emits after geometry or ghosts change so both views redraw.
    scatter_changed = Signal()
    # DensityTool emits after idle preparation so Modern can use the retained footprints for spacing.
    density_inputs_prepared = Signal()
    footprints_updated = Signal()   # the host delivered footprints: a drag's snapped geometry is read again
    id = "objects"
    title = "Objects"
    attribute = "objects"
    rail = "Objects"
    legacy_tools = ("Select", "Place")

    SETTINGS = (
        Setting("mode", str, "Select", "Mode", "Place", -1, choices=MODES,
                surface="bar", editor_id="segmented"),
        Setting("random_angle", bool, False, "Random Angle", "Place", 5, surface="bar"),
        Setting("add_list", object, (), "Add List", "Place", 6, state_source=StateSource.SESSION,
                editor_id="add_list"),
        Setting("scatter_fill", str, "Rate", "Fill", "Scatter", 7, choices=FILLS, surface="bar",
                editor_id="segmented",
                tooltip="Rate: the current type at a rate while held. Density: fill the brush to a density "
                        "with the palette, filters and spacing (Ctrl erases)"),
        Setting("scatter_rate", float, 1.25, "Objects per second", "Scatter", 7,
                range=SCATTER_RATE_RANGE_PER_SECOND, surface="bar", presentation=NumericPresentation(
                    display_decimals=2, step=SCATTER_RATE_STEP_PER_SECOND,
                    slider_range=SCATTER_RATE_RANGE_PER_SECOND)),
        Setting("scatter_density", float, 2.0, "Density", "Density", 7,
                range=DENSITY_RANGE_PER_AREA_UNIT, decimals=DENSITY_DECIMAL_PLACES,
                applicability=_density, surface="bar", commit_policy=CommitPolicy.EDITING_FINISHED,
                presentation=NumericPresentation(display_decimals=DENSITY_DECIMAL_PLACES,
                    step=DENSITY_STEP_PER_AREA_UNIT, slider_range=DENSITY_RANGE_PER_AREA_UNIT,
                    response="log", log_offset=DENSITY_TRACK_LOG_OFFSET_PER_AREA_UNIT),
                tooltip="Objects per 10,000 square units (a radius-100 brush covers 31,416); "
                        "palette objects already there count"),
        Setting("scatter_radius", float, 100., "Radius", "Scatter", 8,
                range=SCATTER_RADIUS_RANGE_WORLD, surface="bar", presentation=NumericPresentation(
                    display_decimals=2, step=1, slider_range=SCATTER_RADIUS_RANGE_WORLD, unit="world units")),
        Setting("type_search", str, "", "Search types", "Place", 0, applicability=_placing,
                legacy_alias="Search available type names"),
        Setting("placement_type", object, None, "Place type", "Place", 1, editor_id="type_picker", surface="bar",
                applicability=_placing),
        Setting("cell_snap", bool, False, "Cell Snap", "Place", 2, surface="bar"),
        Setting("spacing", float, 0.0, "Spacing", "Place", 3, surface="bar",
                range=PLACEMENT_SPACING_RANGE_WORLD, decimals=2, presentation=NumericPresentation(
                    display_decimals=2, step=1, slider_range=PLACEMENT_SPACING_RANGE_WORLD, unit="world units")),
        Setting("relative_edit", bool, False, "± mode", "Properties", 3, editor_id="relative_toggle",
                applicability=_relative,
                tooltip="Typed numbers add to each selected object's own value: x, y, z, angles, Vertical "
                        "Offset, Initial Health, Enable Level. Land z is editable only in this mode"),
        Setting("properties", object, None, "Properties", "Properties", 4, state_source=StateSource.RECORDS,
                editor_id="object_properties"),
        # The Spline mode (W3, Phase 7 verification criteria).
        Setting("spline_types", str, "Current type", "Types", "Spline", 9, choices=SPLINE_TYPES,
                applicability=_spline, surface="bar",
                tooltip="Place the current type, or types drawn from the weighted palette"),
        Setting("spline_interval", float, 0.0, "Interval", "Spline", 10, range=(0.0, 5000.0), decimals=1,
                applicability=_spline, surface="bar", commit_policy=CommitPolicy.EDITING_FINISHED,
                presentation=NumericPresentation(display_decimals=1, step=1,
                    slider_range=SPLINE_INTERVAL_WORKING_RANGE_WORLD, zero_label="Automatic", unit="world units"),
                tooltip="World units between objects along the curve (0 = the line tool's step: "
                        "Spacing + the model's X extent)"),
        Setting("spline_jitter_along", float, 0.0, "Jitter along", "Spline", 11, range=(0.0, 500.0), decimals=1,
                applicability=_spline, commit_policy=CommitPolicy.EDITING_FINISHED,
                tooltip="Move each object up to this far along the curve (seeded)"),
        Setting("spline_jitter_across", float, 0.0, "Jitter across", "Spline", 12, range=(0.0, 500.0), decimals=1,
                applicability=_spline, commit_policy=CommitPolicy.EDITING_FINISHED,
                tooltip="Move each object up to this far to either side of the curve (seeded)"),
        Setting("spline_heading", str, "Along tangent", "Heading", "Spline", 13,
                choices=("Along tangent", "Random", "Fixed"), applicability=_spline, surface="bar",
                tooltip="Face along the curve plus the angle, a seeded random heading, or the angle itself"),
        Setting("spline_heading_offset", float, 0.0, "Angle", "Spline", 14, range=(-360.0, 360.0), decimals=1,
                applicability=_spline, commit_policy=CommitPolicy.EDITING_FINISHED,
                presentation=ANGLE_PRESENTATION,
                tooltip="Along tangent: degrees added to the curve's heading; Fixed: the heading"),
        Setting("spline_skip_occupied", bool, True, "Skip occupied", "Spline", 15, applicability=_spline,
                tooltip="Skip positions that fail Cell Snap's free-cell test; earlier objects block later ones"),
        # The fixed-height wall mode (QoL backlog row 3.1a).
        Setting("spline_fixed_height", bool, False, "Fixed height", "Spline", 15, applicability=_spline_land,
                tooltip="Place every object at one height (a wall along the curve) instead of on the terrain"),
        Setting("spline_height", float, None, "Height", "Spline", 15, editor_id="optional_number",
                range=SPLINE_HEIGHT_RANGE, applicability=_spline_fixed, validation=_spline_height,
                tooltip="The objects' world height; off: the terrain height under the spline's first point"),
        Setting("spline_seed", int, 1, "Seed", "Spline", 16, range=(0, 2**31 - 1), applicability=_spline,
                commit_policy=CommitPolicy.EDITING_FINISHED,
                tooltip="The seed of the jitter, random headings and palette types"),
        Setting("palette", object, Palette(()), "Palette", "Palette", 17, state_source=StateSource.SESSION,
                editor_id="palette",
                tooltip="Weighted types (1-100) for the spline's Palette types and the density scatter"),
        Setting("palette_name", str, "Default", "Palette name", "Palette", 18, state_source=StateSource.SESSION,
                validation=_palette_name, commit_policy=CommitPolicy.EDITING_FINISHED,
                tooltip="The palette is saved under this name; type a saved name to load that palette"),
        Setting("scatter_spacing", float, 20.0, "Minimum spacing", "Density", 19,
                range=(0.0, MAX_SCATTER_SPACING_WORLD), decimals=SCATTER_SPACING_DECIMALS,
                applicability=_density, commit_policy=CommitPolicy.EDITING_FINISHED,
                tooltip="World units between scattered objects, new and existing palette objects alike"),
        Setting("scatter_random_heading", bool, True, "Random heading", "Density", 20, applicability=_density,
                tooltip="A seeded random heading for each object (off: heading 0)"),
        Setting("scatter_max_slope", float, 0.0, "Maximum slope", "Density", 21, range=(0.0, 90.0), decimals=1,
                applicability=_density_terrain, commit_policy=CommitPolicy.EDITING_FINISHED,
                presentation=ANGLE_PRESENTATION,
                tooltip="Degrees from the editor's terrain normal, as the readout's slope (0 = off)"),
        Setting("scatter_height_min", float, None, "Minimum height", "Density", 22, editor_id="optional_number",
                applicability=_density_terrain, validation=_height_bound,
                tooltip="Scatter only where the ground is at least this high (off: no bound)"),
        Setting("scatter_height_max", float, None, "Maximum height", "Density", 23, editor_id="optional_number",
                applicability=_density_terrain, validation=_height_bound,
                tooltip="Scatter only where the ground is at most this high (off: no bound)"),
        Setting("scatter_codes", object, frozenset({1}), "Passability", "Density", 24,
                editor_id="passability_codes", applicability=_density_terrain, validation=_codes,
                tooltip="The passability codes objects may be scattered on (default Clear only)"),
        Setting("scatter_skip_occupied", bool, True, "Skip occupied", "Density", 25, applicability=_density,
                tooltip="Skip cells an object's footprint occupies; each scattered object blocks later ones"),
        Setting("scatter_seed", int, 1, "Seed", "Density", 26, range=(0, 2**31 - 1), applicability=_density,
                commit_policy=CommitPolicy.EDITING_FINISHED,
                tooltip="The seed of the positions, types and headings (with the gesture number)"),
        # The Z spread on space maps (M9 Decision 4), in the lazy "Field" group.
        Setting("scatter_depth", str, "Zero", "Depth", "Field", 39, choices=DEPTHS, applicability=_field_space,
                tooltip="Zero: z = 0, as Place does on space (G24). Layer depth: each type's Layer_Z_Adjust "
                        "plus the spread below, the shipped convention (E10)"),
        Setting("scatter_z_min", float, 0.0, "Z spread minimum", "Field", 40, range=(-2000.0, 2000.0), decimals=1,
                applicability=_z_spread, commit_policy=CommitPolicy.EDITING_FINISHED,
                tooltip="The lowest offset from each type's layer depth (seeded per object)"),
        Setting("scatter_z_max", float, 0.0, "Z spread maximum", "Field", 41, range=(-2000.0, 2000.0), decimals=1,
                applicability=_z_spread, commit_policy=CommitPolicy.EDITING_FINISHED,
                tooltip="The highest offset from each type's layer depth (seeded per object)"),
        Setting("scatter_shape", str, "Brush", "Shape", "Scatter", 0, choices=_choose_scatter_shapes,
                applicability=_scatter_shape, editor_id="segmented",
                tooltip="Brush: paint. Ring: click centre and edge. Polygon: click corners. "
                        "Rectangle: drag opposite corners. Enter places the field"),
        Setting("scatter_ring_inner", int, 60, "Ring inner (%)", "Field", 38, range=(0, MAX_RING_INNER_PERCENT),
                applicability=_ring_inner, commit_policy=CommitPolicy.EDITING_FINISHED, local=True,
                tooltip="The ring's inner edge, as a percentage of its outer radius (0 fills a disc)"),
        *(Setting(name, float, default_world, label, "Scatter", 0, range=FIELD_DIMENSION_RANGE_WORLD,
                  decimals=FIELD_DIMENSION_DECIMALS, editor_id="scatter_dimension",
                  applicability=lambda controller: _field_dimensions(controller, "Ring"),
                  commit_policy=CommitPolicy.EDITING_FINISHED, local=True, tooltip=tooltip)
          for name, default_world, label, tooltip in zip(
              RING_DIMENSIONS, (DEFAULT_RING_OUTER_RADIUS_WORLD, None),
              ("Outer radius", "Inner radius"),
              ("Distance from the centre to the outer edge, in map units",
               "Distance from the centre to the inner edge, in map units. Zero fills a disc"),
          )),
        *(Setting(name, float, 0.0, label, "Scatter", 0, range=FIELD_DIMENSION_RANGE_WORLD,
                  decimals=FIELD_DIMENSION_DECIMALS, editor_id="scatter_dimension",
                  applicability=lambda controller: _field_dimensions(controller, "Rectangle"),
                  commit_policy=CommitPolicy.EDITING_FINISHED, local=True, tooltip=tooltip)
          for name, label, tooltip in zip(RECTANGLE_DIMENSIONS, ("Width", "Height"),
                                         ("Horizontal span of the rectangle in map units",
                                          "Vertical span of the rectangle in map units"))),
        Setting("palette_load", str, "", "Saved palettes", "Field", SAVED_PALETTE_ROW_ORDER,
                state_source=StateSource.SESSION,
                choices=lambda c: c.palette_choices(), applicability=_palette_load,
                tooltip="Load a saved palette, or on space maps a read-only built-in one (asteroids, "
                        "space junk, nebulae); type a new palette name to save an edited built-in"),
        Setting("palette_preset", str, "", "Presets", "Palette", PALETTE_PRESET_ROW_ORDER,
                state_source=StateSource.SESSION,
                choices=lambda controller: controller.palette_preset_choices(), applicability=_palette_presets,
                tooltip="Load a built-in palette. Enter a new palette name to save your edits"),
        Setting("palette_saved", str, "", "Saved palettes", "Palette", SAVED_PALETTE_ROW_ORDER,
                state_source=StateSource.SESSION,
                choices=lambda controller: controller.saved_palette_choices(), applicability=_palette_saved,
                tooltip="Load a saved palette"),
        # The object lasso (Phase 8 X3).
        Setting("select_shape", str, "Marquee", "Select shape", "Select", 27, choices=("Marquee", "Lasso"),
                editor_id="segmented", surface="bar", applicability=_select_mode,
                tooltip="Marquee drags a rectangle; Lasso drags a free outline. Ctrl and Shift add and "
                        "toggle as they do for the marquee"),
        # Arrange (Phase 8 X3).
        Setting("align_axis", str, "X", "Align axis", ARRANGE, 28, choices=("X", "Y"), editor_id="segmented",
                applicability=_arrange, tooltip="The axis Align and Distribute evenly work on"),
        Setting("align_to", str, "Centre", "Align to", ARRANGE, 29, choices=("Min", "Centre", "Max"),
                editor_id="segmented", applicability=_arrange,
                tooltip="Align to the lowest, the middle or the highest coordinate of the selection"),
        Setting("circle_radius", float, 200.0, "Radius", ARRANGE, 30, range=(1.0, 100000.0), decimals=1,
                applicability=_arrange, commit_policy=CommitPolicy.EDITING_FINISHED,
                tooltip="Arrange on circle: world units from the selection's centre"),
        Setting("circle_start", float, 0.0, "Start angle", ARRANGE, 31, range=(-360.0, 360.0), decimals=1,
                applicability=_arrange, commit_policy=CommitPolicy.EDITING_FINISHED,
                presentation=ANGLE_PRESENTATION,
                tooltip="Arrange on circle: degrees counter-clockwise from +x of the first object"),
        Setting("circle_facing", str, "Face centre", "Facing", ARRANGE, 32,
                choices=("Face centre", "Face outward", "Keep heading"), applicability=_arrange,
                tooltip="Arrange on circle: the headings the objects get"),
        Setting("grid_columns", int, 4, "Columns", ARRANGE, 33, range=GRID_COLUMN_RANGE_COUNT,
                applicability=_arrange, commit_policy=CommitPolicy.EDITING_FINISHED,
                tooltip="Arrange on grid: objects per row", presentation=NumericPresentation(
                    display_decimals=0, step=1, slider_range=GRID_COLUMN_RANGE_COUNT)),
        Setting("grid_spacing", float, 40.0, "Spacing", ARRANGE, 34, range=(1.0, 100000.0), decimals=1,
                applicability=_arrange, commit_policy=CommitPolicy.EDITING_FINISHED,
                tooltip="Arrange on grid: world units between rows and columns"),
        Setting("snap_step", int, 15, "Snap step", ARRANGE, 35, choices=((15, "15°"), (45, "45°"), (90, "90°")),
                applicability=_arrange, tooltip="Snap headings to multiples of this angle"),
        Setting("raise_offset", float, 10.0, "Raise by", ARRANGE, 36, range=(-100000.0, 100000.0), decimals=1,
                applicability=_arrange, commit_policy=CommitPolicy.EDITING_FINISHED,
                presentation=WORLD_POSITION_PRESENTATION,
                tooltip="World units Raise by adds to each object's z (negative lowers)"),
    )
    COMMANDS = (
        Command("objects.place_at_centre", "Place at view centre", "place_at_centre", availability=lambda c: c.centre_availability(),
                reads_view=True),
        Command("objects.clear_add_list", "Clear Object List", "clear_add_list", target_document="none"),
        Command("objects.variant_next", "Next object variant", "variant_next", availability=_variant_availability,
                shortcut=(".", ">", "Shift+.", "Shift+>"), scope="viewport"),
        Command("objects.variant_previous", "Previous object variant", "variant_previous", availability=_variant_availability,
                shortcut=(",", "<", "Shift+,", "Shift+<"), scope="viewport"),
        Command("objects.rotate_left", "Rotate selection -5°", "rotate_left", availability=_rotate, shortcut=("Q",), scope="viewport"),
        Command("objects.rotate_right", "Rotate selection +5°", "rotate_right", availability=_rotate, shortcut=("E",), scope="viewport"),
        Command("objects.delete", "Delete objects", "delete", availability=_delete, shortcut=("Delete",)),
        Command("objects.cut", "Cut objects", "cut", availability=_cut, shortcut=("Ctrl+X", "Shift+Del")),
        Command("objects.copy", "Copy objects", "copy", availability=_copy, shortcut=("Ctrl+C", "Ctrl+Ins")),
        Command("objects.paste", "Paste objects", "paste", availability=_paste, shortcut=("Ctrl+V", "Shift+Ins")),
        Command("objects.duplicate", "Duplicate objects", "duplicate", availability=_duplicate,
                shortcut=("Ctrl+J",)),
        Command("objects.rotate", "Rotate heading +15°", "rotate_step", availability=_rotate_step, shortcut=("R",)),
        # Enter and Esc apply and cancel while a spline is pending (Decision 4a).
        Command("objects.spline_apply", "Place along spline", "spline_apply", availability=_spline_pending,
                tooltip="Place the previewed objects along the spline (Enter)"),
        Command("objects.spline_cancel", "Cancel spline", "spline_cancel", availability=_spline_pending,
                target_document="none", tooltip="Discard the pending spline (Esc)"),
        Command("objects.spline_edit", "Edit spline", "spline_edit", availability=_can_edit_spline,
                target_document="none",
                tooltip="Reopen the spline that placed the selected objects"),
        Command("objects.spline_detach", "Detach spline", "spline_detach", availability=_can_detach_spline,
                tooltip="Forget the spline group and keep its objects"),
        Command("objects.spline_reroll", "Re-roll spline", "spline_reroll", availability=_can_reroll_spline,
                target_document="none",
                tooltip="Pick a new seed for the jitter, random headings and palette types"),
        Command("objects.palette_add", "Add current type to palette", "palette_add", availability=_palette_add,
                target_document="none"),
        Command("objects.palette_remove", "Remove current type from palette", "palette_remove",
                availability=_palette_remove, target_document="none"),
        Command("objects.palette_clear", "Clear palette", "palette_clear", availability=_palette_clear,
                target_document="none"),
        Command("objects.reapply_scatter", "Reapply scatter", "reapply_scatter", availability=_reapply,
                tooltip="Delete the palette objects (in the selection, or anywhere with none selected) that "
                        "now break the Density filters or spacing; the older object stays"),
        Command("objects.reroll_seed", "Re-roll scatter seed", "reroll_seed", availability=_density,
                target_document="none",
                tooltip="Pick a new seed for the density scatter"),
        # Edit > Scatter field (M9 Decisions 6 and 8): Enter and Esc place and
        # cancel a pending Ring or Polygon field.
        Command("objects.field_apply", "Place field", "field_apply", availability=_field_pending,
                tooltip="Place the previewed objects in the ring or polygon (Enter)"),
        Command("objects.field_cancel", "Cancel field", "field_cancel", availability=_field_pending,
                target_document="none",
                tooltip="Discard the pending ring or polygon (Esc)"),
        # Edit > Scatter field (M9 Decision 4): a preset, no document change.
        Command("objects.z_spread_50", "Z spread ±50", "z_spread_50", availability=_field_space,
                target_document="none",
                tooltip="Layer depth with offsets from -50 to 50"),
        # Arrange, drop and raise (Phase 8 X3).
        Command("objects.align", "Align", "align", availability=_arrange_command(2),
                tooltip="Align the selection's x or y to its min, centre or max; heights above the ground are kept"),
        Command("objects.distribute", "Distribute evenly", "distribute", availability=_arrange_command(3),
                tooltip="Space the selection evenly on the axis between its first and last object"),
        Command("objects.arrange_circle", "Arrange on circle", "arrange_circle", availability=_arrange_command(2),
                tooltip="Place the selection on a circle around its centre, in angular order"),
        Command("objects.arrange_grid", "Arrange on grid", "arrange_grid", availability=_arrange_command(2),
                tooltip="Place the selection on a grid in selection order, from its lowest x and y"),
        Command("objects.snap_headings", "Snap headings", "snap_headings", availability=_arrange_command(1),
                tooltip="Round each heading to the snap step"),
        Command("objects.face_point", "Face a point", "face_point", availability=_face_point,
                target_document="none",
                tooltip="Click a point in the map: the selection turns to face it (Esc cancels)"),
        Command("objects.drop_to_terrain", "Drop to terrain", "drop_to_terrain",
                availability=_arrange_command(1, land=True), tooltip="Set each selected object's z to the ground"),
        Command("objects.raise_by", "Raise by", "raise_by", availability=_arrange_command(1),
                tooltip="Add Raise by to each selected object's z; reseats keep it as an offset"),
        Command("objects.select_by_owner", "Select by owner", "select_by_owner", availability=_select_by("owner"),
                target_document="none",
                tooltip="Select the visible objects with the primary object's owner (Shift adds)"),
        Command("objects.select_by_category", "Select by category", "select_by_category",
                availability=_select_by("category"), target_document="none",
                tooltip="Select the visible objects in the primary object's asset browser category (Shift adds)"),
        Command("objects.select_by_type", "Select by type", "select_by_type", availability=_select_by("type"),
                target_document="none",
                tooltip="Select the visible objects of the primary object's type (Shift adds)"),
        Command("objects.select_in_zone", "Select inside AI zone", "select_in_zone",
                availability=_select_by("zone"), target_document="none",
                tooltip="Select the visible objects in the primary object's AI zone (Shift adds)"),
        Command("objects.group", "Group", "group", availability=_group, shortcut=("Ctrl+Shift+G",),
                tooltip="Tie the selected objects together: a click on one selects them all (the map file "
                        "does not change)"),
        Command("objects.ungroup", "Ungroup", "ungroup", availability=_ungroup, shortcut=("Ctrl+Shift+U",),
                tooltip="Release every group a selected object belongs to"),
        Command("objects.replace_type", "Replace type...", "replace_type", availability=_replace,
                tooltip="Replace objects of one type with another, keeping position, heading, owner, "
                        "the team entry and every field the new type holds"),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self.clipboard = []
        self.placement = PlacementState()
        self.rng = random.Random()
        self.scatter = None
        self.scatter_ghosts = ()
        self.ruler = RulerState()
        self.spline = SplineTool(self)
        self.density = DensityTool(self)
        self._field_seen = False        # the Density fill chosen once: the "Field" group is built
        self._palette_names = None      # the saved palette names, read at the refreshes only
        self._palette_before_spline: Palette | None = None
        self._read_only_reported = set()  # built-in names whose read-only message was shown
        self._drag_origin = self._drag_positions = None
        self._drag_pending = None
        self._extents = {}
        self._hidden = frozenset()
        # The hidden and locked layers' ids (object_layers.layer_filter),
        # read again when the sidecar, the roster's membership or the
        # automatic-layer map change; and the locked ids last emitted.
        self._layers = object_layers.EMPTY_FILTER
        self._locked = frozenset()
        self._roster = {}
        self._roster_version = 0      # bumped by every change to _roster's contents
        self._map_types = frozenset()
        self._field_states = {}
        self._field_preview = self._field_catalogue = None
        # Per-record field checks (object_fields.field_gate's memo), keyed by
        # record identity and, behind it, by the record inputs the check
        # reads; both kept while _record_gate_inputs holds.
        self._record_gates = {}
        self._record_gate_contents = {}
        self._record_gate_payloads = {}
        self._record_gate_inputs = None
        self.hovered_id = None
        self._hover_ordinals = {}
        self.mirror_note = ""      # the last placement's live-mirror note (W4)
        self.face_pending = False  # Face a point armed (X3): the next Select press fires it
        self._lasso_polygon = None # the last object lasso, world (x, y) points (X3)

    def set(self, name: str, value: object, *, force: bool = False) -> bool:
        if name == "add_list" and (not isinstance(value, tuple)
                                   or not all(isinstance(c, TemplateChoice) for c in value)):
            self.report("warning", "Add List must be a tuple of template choices")
            return False
        if name == "placement_type" and value is not None and not isinstance(value, TemplateChoice):
            self.report("warning", "Place type must be a template choice or None")
            return False
        if name == "mode":
            if value == "Scatter":
                reason: str = self.scatter_mode_reason(self.get("scatter_fill"))
                if reason:
                    self.report("warning", reason)
                    return False
            if value not in MODES:
                return super().set(name, value, force=force)
            if value != self.get("mode"):
                self.cancel_transients()
                self.spline.cancel(quiet=True)
                self.hub.end_stroke()
            accepted = super().set(name, value, force=force)
            if accepted:
                self.spline.schedule_prepare()   # the Spline mode's inputs, read at idle
                self.density.schedule_prepare()  # the Density fill's, likewise
                self._changing_mode = True
                try:
                    self.hub.session_controller.set("tool", "Place" if value in PLACE_MODES else "Select")
                finally:
                    self._changing_mode = False
            return accepted
        if isinstance(value, str):
            if name == "scatter_shape" and value in FIELD_SHAPES:
                super().set("scatter_fill", "Density")
            elif name == "scatter_fill" and value == "Rate":
                super().set("scatter_shape", "Brush")
        return super().set(name, value, force=force)

    def scatter_mode_reason(self, fill: str) -> str:
        if self.get("placement_type") is not None:
            return ""
        if fill != "Density":
            return "Choose a type to scatter"
        # Density can use a placeable palette without a current type.
        if not self.density.palette()[0]:
            return "Choose a type, or add placeable types to the palette, to scatter"
        return ""

    def gesture_available(self, entry) -> bool:
        operation = entry.operation_id
        field = self.density.field_shape_name() is not None
        if operation in ("objects.field_point", "objects.field_drag", "objects.field_remove"):
            # The Ring and Polygon shapes (M9): a press on a handle drags it
            # and Ctrl+click on one removes it.
            if not field:
                return False
            if operation == "objects.field_remove":
                return self.density.can_remove_field_handle(self.density.field_hover)
            return operation == "objects.field_point" or self.density.field_hover is not None
        if operation in ("objects.scatter", "objects.scatter_erase") and field:
            return False                  # Ctrl+LMB away from a handle: "Erase uses the Brush shape"
        if entry.operation_id == "objects.scatter" and self.get("scatter_fill") == "Density":
            # A palette is enough; the press reports one it cannot place.
            return self.get("placement_type") is not None or bool(self.get("palette"))
        if entry.operation_id == "objects.place":
            # An armed prefab places without a type (X5).
            prefabs = getattr(self.hub, "prefabs", None)
            return self.get("placement_type") is not None or (prefabs is not None and prefabs.armed())
        if entry.operation_id in ("objects.place_line","objects.scatter","objects.cycle_placement"):
            return self.get("placement_type") is not None
        if entry.operation_id in ("objects.spline_drag", "objects.spline_remove"):
            return self.spline.hover is not None
        if entry.operation_id == "objects.scatter_erase":
            return self.get("scatter_fill") == "Density"   # Rate keeps Ctrl+LMB as before
        return True

    def attached(self) -> None:
        self.types_changed.connect(self._reconcile_add_list)
        self.types_changed.connect(self.spline.types_changed)
        self.types_changed.connect(self.density.types_changed)
        self.changed.connect(self._spline_setting_changed)
        self.changed.connect(self._on_objects_setting_changed)
        self.hub.session_controller.changed.connect(self._session_changed)
        # The new map's inputs are read once the session is configured for it.
        self.hub.session_controller.map_configured.connect(self.density.schedule_prepare)
        self.session.document_replaced.connect(self._on_document_replaced)
        self._load_palette()

    def _session_changed(self, name: str) -> None:
        # Another tool (not Select or Place) cancels a pending spline.
        if name == "tool":
            self.face_pending = False
        if name == "tool" and self.hub.tool() not in ("Select", "Place"):
            self.spline.cancel(quiet=True)
            self.density.cancel_field(quiet=True)
        elif name == "mirror":
            if self.spline.pending() and self.spline.dragging is None:
                self.spline.update()     # the plan places every image (W4)
            self.density.mirror_changed()

    # Live mirror (W4): object creation only (single, line, spline and Rate
    # scatter), never moves, rotates, deletes or field edits.
    def mirror_mode(self) -> str:
        return self.hub.session_controller.mirror_mode()

    def team_once(self, choice: TemplateChoice | None) -> bool:
        """Whether a gesture with ``choice`` places one object, at the press
        point, with no images: a Team_NN type under live mirror (W4; one
        team never gets a second marker). Off, every mode is unchanged."""
        return self.mirror_mode() != "Off" and choice is not None and team_of(choice.name) is not None

    def mirror_images(self, points: list[tuple[float, float]], heading: float, choice: TemplateChoice | None,
                      seen: set | None = None) -> tuple[list, str]:
        """([(x, y, heading), ...], note): the mirrored images of ``points``
        placed facing ``heading``. A Team_NN type gets none (it is placed
        once); an image off the grid is skipped and counted. ``seen`` holds
        the gesture's positions so far (rounded keys, updated here): an image
        on any of them, or on any point of ``points``, original or image, is
        skipped. Originals are never dropped."""
        mode, doc = self.mirror_mode(), self.session.map_document
        if mode == "Off" or doc is None or choice is None:
            return [], ""
        if team_of(choice.name) is not None:
            return [], TEAM_MIRROR_NOTE
        seen = set() if seen is None else seen
        seen.update(symmetry.position_key(x, y) for x, y in points)
        result, off, count = [], 0, symmetry.image_count(mode)
        for x, y in points:
            kept = symmetry.images(mode, x, y, doc.width, doc.height)
            off += count - len(kept)
            for ix, iy, k in kept:
                key = symmetry.position_key(ix, iy)
                if key not in seen:
                    seen.add(key)
                    result.append((ix, iy, symmetry.mirror_heading(mode, k, heading)))
        return result, off_grid_note(off)

    # The Spline mode (W3).
    def _spline_setting_changed(self, name: str) -> None:
        if name in SPLINE_SETTING_NAMES and self.spline.pending():
            self.spline.update()
            self._spline_status()
            return
        if name in ("palette", "placement_type", "spacing"):
            self.spline.schedule_prepare()   # a type chosen: its footprint and interval at idle
        if name in ("palette", "placement_type"):
            self.request_refresh()     # the palette commands follow them

    # The Density fill (W5).
    def _on_objects_setting_changed(self, name: str) -> None:
        self.density.setting_changed(name)
        if name == "palette" and self._palette_before_spline is None:
            self._save_palette()
        elif name == "palette_name":
            self._palette_name_changed()
            # An explicit preset choice becomes the active palette after the draft closes.
            if self._palette_before_spline is not None:
                self._palette_before_spline = self.get("palette")
        elif name in ("palette_load", "palette_preset", "palette_saved"):
            self._on_palette_chosen(name)
        if name == "scatter_fill":
            self._read_palette_names()
            self.field_ready()
            self.request_refresh()     # the Density settings and commands follow the fill
        elif name in ("scatter_depth", "scatter_shape"):
            self.request_refresh()     # the spread rows follow the depth; the ring row the shape

    def load_spline_settings(self, values: dict[str, object]) -> None:
        self._palette_before_spline = self.get("palette")
        self.load(values)

    def restore_spline_palette(self) -> None:
        if self._palette_before_spline is not None:
            self.set("palette", self._palette_before_spline)
            self._palette_before_spline = None

    def retained_spline_palette_group(self) -> SplineGroup | None:
        session_palette: Palette | None = self._palette_before_spline
        if session_palette is None or session_palette == self.get("palette"):
            return None
        return self.spline.editing_group()

    PALETTE_KEY = "objects/palettes/"

    def _qsettings(self) -> QSettings | None:
        return getattr(self.host, "settings", None)

    def _load_palette(self) -> None:
        """The last palette name and its palette, saved in QSettings; a
        built-in name loads the built-in, never a user key of that name."""
        settings = self._qsettings()
        if settings is None:
            return
        name = str(settings.value("objects/palette_name", "Default") or "Default")
        if self.setting("palette_name").check(self, name):
            name = "Default"
        builtin = palettes_builtin.canonical(name)
        if builtin is not None:
            self._values["palette_name"] = builtin
            self._values["palette"] = palettes_builtin.BUILTINS[builtin]
            return
        self._values["palette_name"] = name
        text = settings.value(self.PALETTE_KEY + name)
        if text is not None:
            self._values["palette"] = Palette.from_text(text)

    def _save_palette(self) -> None:
        settings = self._qsettings()
        if settings is None:
            return
        name = self.get("palette_name")
        builtin = palettes_builtin.get(name)
        if builtin is not None:
            # Read-only (G28's storage is unchanged): nothing is written.
            if self.get("palette") != builtin and name.casefold() not in self._read_only_reported:
                self._read_only_reported.add(name.casefold())
                self.report("warning", f"Built-in palette {name} is read-only: type a new palette name "
                                       "to save your changes")
            return
        settings.setValue(self.PALETTE_KEY + name, self.get("palette").to_text())

    def _palette_name_changed(self) -> None:
        """A built-in name loads the built-in (read-only); a saved name loads
        its palette; a new name saves the current one under it."""
        settings = self._qsettings()
        if settings is None:
            return
        name = self.get("palette_name")
        builtin = palettes_builtin.canonical(name)
        if builtin is not None and builtin != name:
            self.set("palette_name", builtin)      # the built-in's own spelling loads it
            return
        self._read_only_reported.clear()           # each load reports a read-only edit once
        settings.setValue("objects/palette_name", name)
        if builtin is not None:
            self.set("palette", palettes_builtin.BUILTINS[builtin])
            self.report("info", f"Palette {name} loaded (read-only)")
            return
        text = settings.value(self.PALETTE_KEY + name)
        if text is None:
            self._save_palette()
            if self._palette_names is not None and name not in self._palette_names:
                # The new name joins the list without reading QSettings again.
                self._palette_names = tuple(sorted((*self._palette_names, name), key=str.casefold))
                self.request_refresh()
            self.report("info", f"Palette saved as {name}")
        else:
            self.set("palette", Palette.from_text(text))
            self.report("info", f"Palette {name} loaded")

    def _on_palette_chosen(self, setting_name: str) -> None:
        name: str = self.get(setting_name)
        if not name:
            return
        self.set("palette_name", name, force=True)    # chosen again: loaded again
        self.set(setting_name, "")

    def _read_palette_names(self) -> None:
        """The user's saved names: the child keys of objects/palettes, read
        here only (at the fill's change and a map replacement),
        casefold-sorted, without built-in names."""
        settings = self._qsettings()
        names = ()
        if settings is not None:
            settings.beginGroup(self.PALETTE_KEY.rstrip("/"))
            try:
                names = tuple(settings.childKeys())
            finally:
                settings.endGroup()
        self._palette_names = tuple(sorted((n for n in names if not palettes_builtin.is_builtin(n)),
                                           key=str.casefold))

    def _on_document_replaced(self, kind: str, _document: object) -> None:
        if kind == "map":
            self._read_palette_names()
            self.request_refresh()      # the built-ins follow the map's kind

    def palette_choices(self) -> tuple[tuple[str, str], ...]:
        """The "Saved palettes" list: the built-ins on space maps, then the
        user's saved names."""
        return (*self.palette_preset_choices(), *self.saved_palette_choices())

    def palette_preset_choices(self) -> tuple[tuple[str, str], ...]:
        return tuple((name, name) for name in palettes_builtin.names()) if self.space() else ()

    def saved_palette_choices(self) -> tuple[tuple[str, str], ...]:
        if self._palette_names is None:
            self._read_palette_names()
        return tuple((name, name) for name in self._palette_names)

    def reapply_scatter(self) -> bool:
        return self.density.reapply()

    def reroll_seed(self) -> bool:
        return self.set("scatter_seed", reroll(self.get("scatter_seed")))

    def z_spread_50(self) -> bool:
        """The ±50 preset: Layer depth, offsets -50 to 50 (view state only)."""
        self.set("scatter_depth", "Layer depth")
        # Never an empty range in between (a held stroke would report it):
        # the maximum first is safe while the minimum is at most 50; above
        # that the maximum is too, so the minimum first is.
        if float(self.get("scatter_z_min")) > 50.0:
            self.set("scatter_z_min", -50.0)
            self.set("scatter_z_max", 50.0)
        else:
            self.set("scatter_z_max", 50.0)
            self.set("scatter_z_min", -50.0)
        return True

    def field_ready(self) -> bool:
        """Whether the lazy "Field" group is wanted: once the Density fill
        has been chosen this session (M5's lazy-widget rule)."""
        if not self._field_seen and self.get("scatter_fill") == "Density":
            self._field_seen = True
        return self._field_seen

    def _spline_status(self) -> None:
        text = self.spline.status_text()
        if text:
            self.report("info", text)

    def spline_add_point(self, x: float, y: float) -> bool:
        if self.get("mode") != SPLINE:
            return False
        added = self.spline.add_point(x, y)
        if added:
            self._spline_status()
        return added

    def spline_apply(self) -> bool:
        return self.spline.apply()

    def spline_edit(self, group_id: int | None = None) -> bool:
        group: SplineGroup | None = (self.spline.selected_group() if group_id is None
                                     else self.spline.find_group(group_id))
        if group is None or self.spline.pending() or self.active():
            return False
        if not self.spline.reopen(group):
            return False
        self._spline_status()
        return True

    def spline_detach(self) -> bool:
        return self.spline.detach()

    def catalogue_changed(self) -> None:
        """The host's game data or template catalogue changed (the Spline
        mode's and the Density fill's retained footprints and types are read
        again at idle)."""
        self._sync_placement_choice()
        self.spline.catalogue_changed()
        self.density.catalogue_changed()
        prefabs = getattr(self.hub, "prefabs", None)
        if prefabs is not None:
            prefabs.catalogue_changed()     # its types resolve again only when armed again

    def footprints_changed(self) -> None:
        """The host delivered obstacle footprints (success or failure; the
        document's footprint_revision moved): the Spline mode's and the
        Density fill's previews read them again."""
        self.spline.footprints_changed()
        self.density.footprints_changed()
        self.footprints_updated.emit()

    def spline_cancel(self) -> bool:
        return self.spline.cancel()

    # The Ring and Polygon fields (M9 Decision 6): the routers feed world
    # points and the handle drag; the density tool owns the field.
    def field_add_point(self, x: float, y: float) -> bool:
        return self.density.field_add_point(x, y)

    def field_remove(self, index: int) -> bool:
        return self.density.field_remove(index)

    def field_remove_last(self) -> bool:
        return self.density.field_remove_last()

    def field_begin_drag(self, index: int) -> bool:
        return self.density.field_begin_drag(index)

    def field_drag_to(self, x: float, y: float) -> bool:
        return self.density.field_drag_to(x, y)

    def field_end_drag(self) -> bool:
        return self.density.field_end_drag()

    def field_apply(self) -> bool:
        return self.density.field_apply()

    def field_cancel(self) -> bool:
        return self.density.cancel_field()

    def spline_reroll(self) -> bool:
        if not self.spline.pending():
            group: SplineGroup | None = self.spline.selected_group()
            if group is not None and not self.spline_edit(group.group_id):
                return False
        return self.set("spline_seed", reroll(self.get("spline_seed")))

    def palette_add(self) -> bool:
        choice = self.get("placement_type")
        if choice is None:
            self.report("warning", "Choose a type to add")
            return False
        palette = self.get("palette")
        if palette.contains(choice.name):
            return True
        return self.set("palette", palette.add(choice.name))

    def palette_remove(self, name: str | None = None) -> bool:
        if name is None:
            choice: TemplateChoice | None = self.get("placement_type")
            if choice is None:
                return False
            name = choice.name
        return self.set("palette", self.get("palette").remove(name))

    def palette_clear(self) -> bool:
        return self.set("palette", Palette(()))

    def set_palette_weight(self, name: str, weight: float) -> bool:
        try:
            return self.set("palette", self.get("palette").with_weight(name, int(weight)))
        except (KeyError, ValueError) as exc:
            self.report("warning", f"Palette: {exc}")
            return False

    def rotate_left(self): return self.rotate(-5.)
    def rotate_right(self): return self.rotate(5.)

    def _remember_choice(self) -> None:
        choice = self.get("placement_type")
        if choice is not None:
            self.set("add_list", (choice,) + tuple(c for c in self.get("add_list") if c.name != choice.name)[:9])

    def _reconcile_add_list(self) -> None:
        current: TemplateChoice | None = self.get("placement_type")
        recent: tuple[TemplateChoice, ...] = self.get("add_list")
        has_choices_to_reconcile: bool = current is not None or bool(recent)
        if self.provider is None or not has_choices_to_reconcile:
            return
        self.provider.document = self.session.map_document
        choices: list[TemplateChoice] = self.provider.choices()

        def reconcile(old: TemplateChoice) -> TemplateChoice:
            return next((choice for source in ("map", "index", "game", "xml") for choice in choices
                         if choice.name == old.name and choice.source == source), old)

        self.set("add_list", tuple(reconcile(choice) for choice in recent))
        # choices() keeps one row per name and prefers the map row, so placing a type drops its game or xml
        # row; a current type no longer offered is swapped for that row, even before any recent types exist.
        if current is not None and current not in choices:
            self.set("placement_type", reconcile(current))

    def add_list_choices(self) -> tuple:
        reason = "The map no longer has this type and no other source offers it"
        result = []
        for choice in self.get("add_list"):
            enabled = bool(self.provider and self.provider.enabled(choice))
            result.append(Choice(choice, choice.name, enabled, "" if enabled else reason))
        return tuple(result)

    def cycle_add_list(self, direction: int) -> bool:
        return self.cycle_placement(direction)

    def clear_add_list(self) -> bool:
        return self.set("add_list", ())

    def ghost_at(self, point: tuple[float, float, float] | None) -> PlacementState:
        self.placement.choice = self.get("placement_type")
        self.placement.ghost = tuple(point) if point is not None and self.placement.choice is not None else None
        return self.placement

    def begin_place(self, point: tuple[float, float, float], *, line: bool) -> bool:
        if not self.can_place():
            self.report("warning", "Choose a type to place" if self.get("placement_type") is None else "This type cannot be placed")
            return False
        self.ghost_at(point)
        self.placement.pressed = tuple(point)
        self.placement.line = line
        self.placement.points = (tuple(point[:2]),)
        self.placement.heading = self.rng.uniform(0, 360) if self.get("random_angle") else 0.
        return True

    def drag_place(self, point: tuple[float, float, float]) -> None:
        state = self.placement
        if state.pressed is None: return
        points, heading, fallback = self.placement_geometry(state.pressed[0]/20, state.pressed[1]/20,
                                                            point[0]/20, point[1]/20, state.line)
        state.points = (tuple(state.pressed[:2]),) if self.team_once(state.choice) else tuple(points)
        if not self.get("random_angle"):
            state.heading = 0. if abs((heading % 360)-360) < 1e-4 else heading % 360
        state.ghost = tuple(point)

    def refresh_placement(self) -> None:
        """Recompute a pending placement's positions for its last point (a
        Mirror change makes a Team_NN line its press alone, W4)."""
        state = self.placement
        if state.pressed is not None and state.ghost is not None:
            self.drag_place(state.ghost)

    def end_place(self) -> bool:
        state = self.placement
        if state.pressed is None: return False
        doc = self.session.map_document
        if not self.can_place():
            self.report("warning", "This type cannot be placed")
            self.cancel_place()
            return False
        def commit() -> bool:
            doc.begin_stroke("Place line" if state.line else "Place object")
            try:
                fallback = False
                if state.line:
                    _, _, fallback = self.placement_geometry(state.pressed[0]/20, state.pressed[1]/20,
                        state.ghost[0]/20, state.ghost[1]/20, True)
                ids = self.place(state.points, state.heading, fallback, state.line)
                if not ids:
                    doc.history.cancel_stroke()
                    return False
                doc.end_stroke()
                return True
            except Exception:
                doc.history.cancel_stroke()
                raise
        try:
            return bool(self._edit(commit))
        finally:
            self.cancel_place()

    def cancel_place(self) -> None:
        self.placement = PlacementState()

    def eyedrop(self, objectid: int, *, keep: bool) -> bool:
        if not self.visible(objectid) or self.provider is None: return False
        crc = self.session.map_document.object(objectid).type_crc
        choice = next((c for c in self.provider.choices() if c.source == "map" and c.type_crc == crc), None)
        if choice is None: return False
        self.set("placement_type", choice)
        self._remember_choice()
        if not keep: self.set("mode", "Select")
        return True

    def centre_availability(self) -> Applicability:
        if self.get("placement_type") is None: return Applicability.when(False, "Choose a type to place")
        if not self.can_place(): return Applicability.when(False, "This type cannot be placed")
        try:
            check = getattr(self.host, "view_centre_hit", None)
            hit = check() if callable(check) else getattr(self.host, "view_centre_point", lambda: None)() is not None
        except Exception:
            hit = False
        return Applicability.when(bool(hit), "The view centre is not over the map")

    def place_at_centre(self) -> bool:
        availability = self.centre_availability()
        if not availability.enabled:
            self.report("warning", availability.reason)
            return False
        point = self._edit(self.host.view_centre_point)
        if point is None:
            self.report("warning", "The view centre is not over the map")
            return False
        return bool(self.place([point[:2]], 0., False, False))

    def begin_scatter(self, point: tuple[float, float, float], *, erase: bool = False) -> bool:
        if self.get("scatter_fill") == "Density":
            return self.density.begin(point, erase=erase)
        if self.get("placement_type") is None:
            self.report("warning", "Choose a type to scatter")
            return False
        if not self.can_place():
            self.report("warning", "This type cannot be placed")
            return False
        self._scatter_document = self.session.map_document
        self._scatter_choice = self.get("placement_type")
        self._scatter_points = []
        self._scatter_headings = []
        self._scatter_snaps = []
        # Resolve map metadata once at press. Timer ticks use retained data only.
        doc = self._scatter_document
        choice = self._scatter_choice
        crc = choice.type_crc
        if crc is None:
            from zlib import crc32
            crc = crc32(choice.name.upper().encode("ascii")) & 0xffffffff
        self._scatter_crc = crc
        self._scatter_world = (doc.heights.astype(np.float32) * doc.height_scale
                               if doc.kind == "land" else None)
        self._scatter_passability = None if doc.passability is None else doc.passability.copy()
        try:
            self._scatter_blocked = doc.obstacle_cells()
            self._scatter_footprint = doc.known_footprint(crc) if doc.kind == "land" else None
        except kernel.WriteRefusal as exc:
            if self.get("cell_snap"):
                self.cancel_scatter()
                self.report("error", f"Scatter refused: {kernel.error_message(exc)}")
                return False
            # Cell Snap off: nothing consults the cells (the commit checks
            # again should it be turned on mid-stroke).
            self._scatter_blocked, self._scatter_footprint = set(), None
        self._scatter_bounds = doc.playable_bounds() if doc.kind == "land" else None
        self._scatter_notes = set()
        self._scatter_seen = set()
        self._scatter_resolved = set()      # Cell Snap: snapped positions placed (the dedupe after it)
        self._scatter_press = tuple(point[:2])
        self.scatter_ghosts = ()
        self.scatter = ScatterStroke(tuple(point), self.get("scatter_radius"), self.get("scatter_rate"), self.rng)
        self.tick_scatter(monotonic())
        return self.scatter is not None

    def move_scatter(self, point: tuple[float, float, float]) -> None:
        if self.density.stroke is not None:
            self.density.move(point)
            return
        if self.scatter is not None: self.scatter.centre = tuple(point)

    def tick_scatter(self, now: float) -> None:
        if self.scatter is None: return
        doc = self._scatter_document
        if doc is not self.session.map_document:
            self.cancel_scatter()
            self.report("warning", "The scatter document was replaced")
            return
        points = self.scatter.tick(now)
        if self.team_once(self._scatter_choice):
            # One object, at the press point, on the first tick (W4).
            points = [] if self._scatter_points else [self._scatter_press]
            self._scatter_notes.add(TEAM_MIRROR_NOTE)
        from ..placement_tools import resolve_placement_positions
        ghosts = []
        for point in points:
            heading = self.rng.uniform(0, 360) if self.get("random_angle") else 0.
            snap = self.get("cell_snap")
            # Live mirror (W4): each point's images follow it, snapped per image.
            images, note = self.mirror_images([point], heading, self._scatter_choice,
                                              seen=self._scatter_seen)
            if note:
                self._scatter_notes.add(note if note == TEAM_MIRROR_NOTE else "off")
            for n, (x, y, angle) in enumerate([(*point, heading), *images]):
                position, = resolve_placement_positions(
                    ((x, y),), position_at=self._scatter_position_at, kind=doc.kind,
                    passability=self._scatter_passability, blocked=self._scatter_blocked,
                    bounds=self._scatter_bounds, footprint=self._scatter_footprint,
                    headings=(angle,), cell_snap=snap)
                if snap:
                    # Cell Snap: an image snapped onto a placed position is
                    # dropped. Without it only the raw dedupe above applies
                    # (an edge-clamped position never suppresses an image).
                    key = symmetry.position_key(*position[:2])
                    if n and key in self._scatter_resolved:
                        continue
                    self._scatter_resolved.add(key)
                self._scatter_points.append((x, y))
                self._scatter_headings.append(angle)
                self._scatter_snaps.append(snap)
                position = tuple(float(np.float32(v)) for v in position)
                ghosts.append((self._scatter_crc, position, float(np.float32(angle))))
        self.scatter_ghosts += tuple(ghosts)

    def _scatter_position_at(self, x: float, y: float) -> tuple[float, float, float]:
        from ..terrain import sample_height
        if self._scatter_world is None:
            return x, y, 0.
        h, w = self._scatter_world.shape
        x, y = max(0., min(float(x), (w-1)*20.)), max(0., min(float(y), (h-1)*20.))
        return x, y, sample_height(self._scatter_world, x, y)

    def end_scatter(self) -> bool:
        if self.density.stroke is not None:
            return self.density.end()
        if self.scatter is None: return False
        doc = self._scatter_document
        try:
            if doc is not self.session.map_document:
                self.report("warning", "The scatter document was replaced")
                return False
            ids = self._edit(lambda: doc.place_objects(self.provider, self._scatter_choice,
                self._scatter_points, headings=self._scatter_headings,
                cell_snaps=self._scatter_snaps, label="Scatter objects"))
            if not ids: return False
            self.select(ids)
            self._remember_choice()
            notes = getattr(self, "_scatter_notes", set())
            self.mirror_note = "; ".join(sorted(TEAM_MIRROR_NOTE if n == TEAM_MIRROR_NOTE
                                                else "mirrored images off the map skipped" for n in notes))
            if self.mirror_note:
                self.report("info", f"Scattered {len(ids)} objects; {self.mirror_note}")
            return True
        finally:
            self.cancel_scatter()

    def cancel_scatter(self) -> None:
        self.density.cancel()           # a pending field stays: only its handle drag ends
        self._scatter_world = self._scatter_passability = None
        self._scatter_blocked = set()
        self._scatter_bounds = self._scatter_footprint = None
        self.scatter = None
        if not self.density.field_pending():
            self.scatter_ghosts = ()
        self._scatter_document = self._scatter_choice = None
        self._scatter_points = []
        self._scatter_headings = []
        self._scatter_snaps = []

    def ruler_click(self, point: tuple[float, float, float]) -> None:
        point = tuple(point)
        if self.ruler.start is None or self.ruler.fixed:
            self.ruler = RulerState(point, point, False)
        else:
            self.ruler.end, self.ruler.fixed = point, True
        self.readout_changed.emit()

    def ruler_hover(self, point: tuple[float, float, float] | None) -> None:
        if self.ruler.start is not None and not self.ruler.fixed and point is not None:
            self.ruler.end = tuple(point)
            self.readout_changed.emit()

    def ruler_clear(self) -> None:
        self.ruler = RulerState()
        self.readout_changed.emit()

    def set_hovered(self, objectid: int | None) -> None:
        if objectid != self.hovered_id:
            self.hovered_id = objectid
            self.readout_changed.emit()

    def ruler_text(self) -> str:
        if self.ruler.start is None or self.ruler.end is None: return ""
        distance = math.dist(self.ruler.start, self.ruler.end)
        planar = math.dist(self.ruler.start[:2], self.ruler.end[:2])
        return f"Ruler: {distance:.2f} (2D {planar:.2f}) \u00b7 {distance/20:.2f} cells"

    def _hover_parts(self, objectid: int | None) -> tuple[str, str]:
        """The hovered object's type name and its "n of m" (both empty when none)."""
        doc = self._selection_model()
        if doc is None or objectid is None or not self.visible(objectid): return "", ""
        obj = self._roster.get(objectid)
        if obj is None:
            return "", ""
        names = getattr(self.provider, "names", {})
        name = names.get(obj.type_crc, f"0x{obj.type_crc:08X}")
        number, total = self._hover_ordinals.get(objectid, (1, 1))
        return name, f"{number} of {total}"

    def hover_text(self, objectid: int | None) -> str:
        name, index = self._hover_parts(objectid)
        return f"{name} \u00b7 {index}" if name else ""

    def hover_name(self, objectid: int | None) -> str:
        """The Classic status bar's context pane (the recorded test results)."""
        return self._hover_parts(objectid)[0]

    def hover_index(self, objectid: int | None) -> str:
        """The Classic status bar's "n of m" pane (D15)."""
        return self._hover_parts(objectid)[1]

    def count_text(self) -> str:
        return f"{len(getattr(self._selection_model(), 'objects', ()))} Objects"

    def cancel_transients(self, *, cancel_drag: bool = True) -> None:
        # A pending spline stays (as a pending shape does) through focus loss;
        # only its point drag is dropped. Mode, tool, shell and map changes cancel it.
        self.face_pending = False
        self.spline.cancel_drag()
        self.cancel_place()
        if cancel_drag and self._drag_origin is not None:
            doc = self._drag_document
            if doc is not None and doc.history.stroke is not None: doc.history.cancel_stroke()
            self.end_drag()
        if hasattr(self, "cancel_scatter"): self.cancel_scatter()
        if hasattr(self, "ruler_clear"): self.ruler_clear()
        self.transients_cleared.emit()

    # State the commands read.
    @property
    def provider(self):
        return getattr(self.host, "template_provider", None) or getattr(self, "_provider", None)

    @provider.setter
    def provider(self, value: object) -> None:
        # Selection-only providers need no placement catalogue. Reconcile the
        # choice when the host announces a catalogue refresh, not on assignment.
        self._provider = value

    def _sync_placement_choice(self) -> None:
        from ..templates import TemplateChoice

        previous: TemplateChoice | None = self.get("placement_type")
        # A Legacy search narrows the picker, never the shared selection's validity.
        enabled: tuple[TemplateChoice, ...] = tuple(
            choice for choice in self.provider.choices() if self.provider.enabled(choice)
        ) if self.provider is not None else ()
        selected: TemplateChoice | None = previous if previous in enabled else next(iter(enabled), None)
        # Choosing a default belongs to the controller; opening a lazy panel
        # must not be required before Place or Scatter becomes available.
        if selected != previous:
            self.set("placement_type", selected)

    def placement_choices(self) -> tuple:
        from ..templates import IN_MAP_NOTICE
        if self.provider is None:
            return ()
        query = self.get("type_search").strip().casefold()
        provider = self.provider
        enabled = provider.enabled
        values = provider.choices()
        if query:
            values = [value for value in values if query in value.name.casefold()]
        return tuple(Choice(value, f"{value.name} ({value.source})", state, "" if state else IN_MAP_NOTICE)
                     for value, state in ((value, enabled(value)) for value in values))

    def cycle_placement(self, direction: float) -> bool:
        if not direction or self.hub.tool() not in ("Select", "Place") or not self.applicability("placement_type").enabled:
            return False
        recent = [c.value for c in self.add_list_choices() if c.enabled]
        candidates = recent if len(self.get("add_list")) >= 2 else [c.value for c in self.placement_choices() if c.enabled]
        if not candidates:
            return False
        current = self.get("placement_type")
        if current in candidates:
            index = (candidates.index(current) + (1 if direction > 0 else -1)) % len(candidates)
        else:
            index = 0 if direction > 0 else -1
        return self.set("placement_type", candidates[index]) if candidates[index] != current else False

    def cycle_variant(self, direction: int) -> bool:
        if not direction or not _variant_availability(self).enabled:
            return False
        current: TemplateChoice = self.get("placement_type")
        choices: dict[str, TemplateChoice] = {
            choice.value.name: choice.value for choice in self.placement_choices() if choice.enabled
        }
        members: tuple[str, ...] = family_members(current.name, choices)
        if not any(member != current.name for member in members):
            changed: bool = self.cycle_placement(direction)
        else:
            step: int = 1 if direction > 0 else -1
            index: int = 0 if step > 0 else -1
            # Search can hide the selected type while leaving its siblings offered.
            if current.name in members:
                index = (members.index(current.name) + step) % len(members)
            changed = self.set("placement_type", choices[members[index]])
        if changed:
            selected: TemplateChoice = self.get("placement_type")
            self.report("info", f"Placing {selected.name}")
        return changed

    variant_next = partialmethod(cycle_variant, 1)
    variant_previous = partialmethod(cycle_variant, -1)

    def capabilities(self) -> tuple[bool, bool, bool]:
        doc = self.session.map_document
        editable = doc is not None and getattr(doc, "objects_editable", False)
        writes = deletes = False
        if editable:
            try:
                writes, deletes = kernel.object_capabilities(getattr(doc, "kind", "land"))
            except Exception:
                editable = False
        return editable, writes, deletes

    def active(self) -> bool:
        doc = self.session.map_document
        return doc is not None and doc.history.stroke is not None

    def _select_tool_active(self) -> bool:
        return self.hub.tool() == "Select"

    def space(self) -> bool:
        return getattr(self.session.map_document, "kind", None) == "space"

    def selected_ids(self) -> tuple[int, ...]:
        """The selection's visible ids, in pick order. Kept until the
        selection, the document, its roster or the visibility filters
        change: commands, the Properties panel and the chrome ask for it
        dozens of times per refresh (77 selected: 77 lookups each)."""
        doc = self._selection_model()
        view = self.hub.view
        identities = (self.session.selection, doc, getattr(doc, "objects", None),
                      getattr(self, "_roster_document", None))
        values = (self._roster_version, view.get("objects_visible"), view.get("faction_filter"), id(self._layers))
        cached = getattr(self, "_selected_memo", None)
        if (cached is not None and cached[1] == values and type(identities[2]) is tuple
                and all(a is b for a, b in zip(cached[0], identities))):
            return cached[2]
        ids = tuple(oid for oid in self.session.selection if self.pickable(oid))
        self._selected_memo = (identities, values, ids)
        return ids

    def primary(self) -> int | None:
        ids = self.selected_ids()
        return ids[-1] if ids else None

    def select(self, ids, *, mode: str = "replace") -> None:
        ids = list(dict.fromkeys(oid for oid in ids if self.pickable(oid)))
        current = list(self.selected_ids())
        if mode == "replace":
            result = ids
        elif mode == "add":
            result = current + [oid for oid in ids if oid not in current]
        elif mode == "toggle":
            result = current
            for oid in ids:
                result.remove(oid) if oid in result else result.append(oid)
        elif mode == "primary":
            result = [oid for oid in current if oid not in ids] + ids if ids and all(oid in current for oid in ids) else ids
        else:
            raise ValueError(f"Unknown selection mode: {mode}")
        self.session.set_selection(result)

    def pick(self, ids: list | tuple, *, mode: str = "replace") -> None:
        """A view's pick (a click, the marquee or the lasso): each id brings
        its group's pickable members, the picked id last (X5). The list
        views call ``select``, so a row selects one member."""
        doc = self.session.map_document
        ids = [oid for oid in ids if self.pickable(oid)]
        if doc is not None and ids:
            ids = object_layers.expand_groups(doc.sidecar, ids, self.pickable)
        self.select(ids, mode=mode)

    def group(self) -> bool:
        """Group the selection (one "Group" entry): its members leave their
        old groups, and a group left with one member dissolves."""
        doc, ids = self.session.map_document, self.selected_ids()
        shared = 0
        if doc is not None:
            ids, shared = object_layers.unique_ids(doc.objects, ids)
        if doc is None or len(ids) < 2:
            self.report("warning", "Select at least 2 objects" + (
                f" ({shared} selected share an id with another object and cannot be grouped)" if shared else ""))
            return False
        if self._edit(lambda: doc.set_sidecar(object_layers.with_group(doc.sidecar, ids), label="Group"),
                      refusal_level="warning") is None:
            return False
        made: object_layers.Group = doc.sidecar.groups[-1]
        self.report("info", f"Grouped {len(ids)} objects as {made.name}")
        self.hub.notify_actions()
        return True

    def ungroup(self) -> bool:
        """Remove every group with a selected member (one "Ungroup" entry)."""
        from dataclasses import replace
        doc = self.session.map_document
        if doc is None:
            return False
        chosen = set(self.selected_ids())
        groups = tuple(g for g in doc.sidecar.groups if not chosen.intersection(g.members))
        released = len(doc.sidecar.groups) - len(groups)
        if not released:
            self.report("warning", "The selection is not grouped")
            return False
        if self._edit(lambda: doc.set_sidecar(replace(doc.sidecar, groups=groups), label="Ungroup"),
                      refusal_level="warning") is None:
            return False
        self.report("info", f"Ungrouped {released} group{'' if released == 1 else 's'}")
        self.hub.notify_actions()
        return True

    def select_in_rect(self, ids_inside: list[int], *, additive: bool) -> None:
        self.select(ids_inside, mode="add" if additive else "replace")

    def select_type_of(self, objectid: int) -> None:
        doc = self._selection_model()
        if not self.visible(objectid):
            return
        crc = next(o.type_crc for o in doc.objects if o.objectid == objectid)
        self.select([o.objectid for o in doc.objects if o.type_crc == crc and o.objectid != objectid] + [objectid])

    def _selection_model(self):
        """Read-only viewer snapshots support selection, but never edits."""
        return self.session.map_document or getattr(self.host, "model", None)

    def _visible_object(self, obj: ObjectInfo | None) -> bool:
        owners = self.hub.view.get("faction_filter")
        return bool(obj is not None and self.hub.view.get("objects_visible") and
                    (not owners or obj.owner is None or obj.owner in owners)
                    and obj.objectid not in self._layers.hidden)

    def pickable(self, objectid: int) -> bool:
        """Visible and not in a locked layer: what a view or a list may select."""
        return objectid not in self._layers.locked and self.visible(objectid)

    def locked_ids(self) -> frozenset[int]:
        return self._layers.locked

    def _read_layers(self, doc: MapDocument | None) -> bool:
        """Take the document's hide and lock filter; True when it changed."""
        found = object_layers.EMPTY_FILTER if doc is None else object_layers.layer_filter(doc)
        if getattr(doc, "sidecar", None) is not None:
            # The group index too, with the document or sidecar change: a
            # pick never builds it (the first click on a real map).
            object_layers.index_groups(doc.sidecar)
        current = self._layers
        if found.hidden == current.hidden and found.locked == current.locked:
            return False
        self._layers = found
        return True

    def refresh_layers(self) -> bool:
        """Read the hide and lock filter again; when it changed, reconcile the
        selection and the views (hidden_changed, locked_changed)."""
        if not self._read_layers(self.session.map_document):
            return False
        self.reconcile_visibility()
        return True

    def layers_resolved(self) -> None:
        """The window set the document's automatic-layer map (Decision 10)."""
        self.refresh_layers()

    def visible(self, objectid: int) -> bool:
        doc = self._selection_model()
        if getattr(self,"_roster_document",None) is doc:
            obj = self._roster.get(objectid)
        else:
            obj = next((o for o in doc.objects if o.objectid == objectid), None) if doc else None
        return self._visible_object(obj)

    def hidden_ids(self) -> frozenset[int]:
        """The ids _visible_object hides, with the two filters read once (a
        real map's 1971 objects asked them twice each per edit)."""
        doc = self._selection_model()
        if not doc:
            return frozenset()
        owners, shown = self.hub.view.get("faction_filter"), self.hub.view.get("objects_visible")
        if not shown:
            return frozenset(o.objectid for o in doc.objects)
        layered = self._layers.hidden
        if not owners:
            return layered
        return frozenset(o.objectid for o in doc.objects
                         if not (o.owner is None or o.owner in owners)) | layered

    def reconcile_visibility(self) -> None:
        self._field_states.clear()
        self._reconcile(self.hidden_ids())

    def _reconcile(self, hidden: frozenset | frozenset[int]) -> None:
        locked = self._layers.locked
        self.session.reconcile_selection(o.objectid for o in getattr(self._selection_model(), "objects", ())
                                         if o.objectid not in hidden and o.objectid not in locked)
        if hidden != self._hidden:
            self._hidden = hidden
            self.hidden_changed.emit(hidden)
        if locked != self._locked:
            self._locked = locked
            self.locked_changed.emit(locked)
        self.request_refresh()

    def _hover_numbers(self, roster: dict) -> dict:
        by_type = {}
        for obj in roster.values():
            by_type.setdefault(obj.type_crc, []).append(obj.objectid)
        return {oid: (number, len(ids)) for ids in by_type.values() for number, oid in enumerate(ids, 1)}

    def _roster_delta(self, doc: MapDocument, ids: frozenset[int]) -> bool:
        """Update the roster for the object ids an edit names; False when
        only a rebuild keeps it exact (objects added or removed elsewhere
        than the end reorder it, and duplicated ids share one entry)."""
        roster = self._roster
        objects = getattr(doc, "objects", ())
        if len(roster) != len(objects):
            return self._roster_membership_delta(doc, ids)
        found = {}
        for obj in objects:
            if obj.objectid in ids:
                found[obj.objectid] = obj
        if any(oid not in roster or oid not in found for oid in ids):
            return self._roster_membership_delta(doc, ids)   # an id came or went
        changed = frozenset(oid for oid in ids if roster[oid] != found[oid])
        types = any(roster[oid].type_crc != found[oid].type_crc for oid in changed)
        roster.update(found)
        self._roster_version += 1
        if types:
            self._map_types = frozenset(o.type_crc for o in roster.values())
            self._hover_ordinals = self._hover_numbers(roster)
        self._changed_ids = changed
        hidden = set(self._hidden)
        for oid in changed:
            if self._visible_object(roster[oid]):
                hidden.discard(oid)
            else:
                hidden.add(oid)
        self._field_states.clear()
        self._reconcile(frozenset(hidden) if hidden != self._hidden else self._hidden)
        if types:
            self.types_changed.emit()
        if changed:
            self.objects_changed.emit(changed)
        return True

    def _roster_membership_delta(self, doc: MapDocument, ids: frozenset[int]) -> bool:
        """_roster_delta when the named ids add or remove objects: exact
        when the document lists unique ids in the roster's order with the
        removed ids gone and the added ones at the end (a placement, a
        paste, a delete and their undo), as a rebuild orders its roster;
        False otherwise. The state and signals are the rebuild's: roster,
        types (types_changed only when the set changes), hover ordinals,
        hidden set, then objects_changed."""
        roster = self._roster
        objects = getattr(doc, "objects", ())
        order = [obj.objectid for obj in objects]
        if len(set(order)) != len(order):
            return False
        found = {obj.objectid: obj for obj in objects if obj.objectid in ids}
        removed = {oid for oid in ids if oid not in found}
        if any(oid not in roster for oid in removed):
            return False
        added = [oid for oid in order if oid in found and oid not in roster]
        if [oid for oid in roster if oid not in removed] + added != order:
            return False
        changed = {oid for oid, obj in found.items() if oid in roster and roster[oid] != obj}
        changed.update(removed, added)
        for oid in removed:
            del roster[oid]
        roster.update(found)
        self._roster_version += 1
        types = frozenset(o.type_crc for o in roster.values())
        types_changed = types != self._map_types
        self._map_types = types
        self._hover_ordinals = self._hover_numbers(roster)
        changed = frozenset(changed)
        self._changed_ids = changed
        hidden = set(self._hidden) - removed
        for oid in changed - removed:
            if self._visible_object(roster[oid]):
                hidden.discard(oid)
            else:
                hidden.add(oid)
        self._field_states.clear()
        self._reconcile(frozenset(hidden) if hidden != self._hidden else self._hidden)
        if types_changed:
            self.types_changed.emit()
        if changed:
            self.objects_changed.emit(changed)
        return True

    def document_changed(self, *, replaced: bool = False, change: Change | None = None) -> None:
        """``change`` (a changes.Change) limits the roster work to the ids it
        names; without one the roster is rebuilt."""
        self._field_states.clear()
        if change is not None and change.resync:
            # Recovery: the roster may have advanced before a consumer raised.
            self._roster_document, self._roster, self._map_types = None, {}, None
            self._roster_version += 1
        if replaced:
            self.cancel_transients()
            self._lasso_polygon = None
            self.spline.cancel(quiet=True)
            if self.provider is not None:
                self.provider.document = self.session.map_document
            self.spline.map_replaced()
            self.density.map_replaced()
        doc = self._selection_model()
        # The hide and lock filter first: the roster work below hides through
        # it. Only these changes can change it (a move or a field edit cannot).
        layers = ((replaced or change is None or change.full or change.sidecar
                   or bool(change.objects_added) or bool(change.objects_removed))
                  and self._read_layers(self.session.map_document))
        if (not replaced and change is not None and not change.full
                and getattr(self, "_roster_document", None) is doc
                and (not change.objects or self._roster_delta(doc, change.objects))):
            if not change.objects:
                self._changed_ids = frozenset()
            if layers:
                self.reconcile_visibility()
            self.spline.map_edited()
            self.density.map_edited()
            self.readout_changed.emit()
            self.hub.view.request_refresh()
            return
        roster = {o.objectid: o for o in getattr(doc, "objects", ())}
        previous = self._roster
        changed = frozenset(oid for oid in roster.keys() | previous.keys()
                            if (old := previous.get(oid)) is not (new := roster.get(oid)) and old != new)
        types = frozenset(o.type_crc for o in roster.values())
        types_changed = replaced or types != self._map_types
        self._changed_ids = changed
        self._roster_document = doc
        self._roster, self._map_types = roster, types
        self._roster_version += 1
        self._hover_ordinals = self._hover_numbers(roster)
        if replaced:
            self.hovered_id = None
        self.reconcile_visibility()
        if types_changed:
            self.types_changed.emit()
        if changed or replaced:
            self.objects_changed.emit(changed)
        if not replaced:
            self.spline.map_edited()
            self.density.map_edited()
        self.readout_changed.emit()
        self.hub.view.request_refresh()

    def _validate_ids(self, ids: list[int] | tuple[int, ...]) -> bool:
        doc = self.session.map_document
        if doc is None:
            self.report("warning", "Open a map")
            return False
        existing = {o.objectid for o in doc.objects}
        if any(oid not in existing for oid in ids):
            self.report("warning", "The target object no longer exists")
            return False
        if any(not self.visible(oid) for oid in ids):
            self.report("warning", "Hidden objects cannot be edited")
            return False
        # The document's own lock state, not the cached filter: a stale
        # selection, a pending draft or a drag begun before the lock never
        # reaches a locked object.
        locked = object_layers.layer_filter(doc).locked
        if locked and any(oid in locked for oid in ids):
            self.report("warning", "Locked objects cannot be edited (unlock their layer)")
            return False
        return True

    def prepared_target(self) -> PreparedTarget:
        from ..object_fields import PreparedTarget
        return PreparedTarget(id(self.session.map_document), self.selected_ids())

    def validate_target(self, target: PreparedTarget) -> bool:
        if target.document_id != id(self.session.map_document):
            self.report("warning", "The pending edit's document was replaced")
            return False
        if not target.objectids:
            self.report("warning", "Select objects")
            return False
        return self._validate_ids(target.objectids)

    def field_state(self, key: str):
        from ..object_fields import field_for, field_gate, MIXED
        doc, ids = self.session.map_document, self.selected_ids()
        preview = doc.preview_bytes if doc is not None else None
        self._drop_stale_field_states(preview)
        self._hold_record_gates()            # the field states keep to the same inputs
        cache_key = (id(doc), key, ids)
        if cache_key not in self._field_states:
            enabled, reason = field_gate(field_for(key), doc, ids, hidden_ids=self._hidden, provider=self.provider,
                                         memo=self._record_gate)
            value = doc.field_values(ids, key) if enabled else MIXED
            self._field_states[cache_key] = enabled, reason, value
        return self._field_states[cache_key]

    # Records kept by the per-record memo before it starts again.
    RECORD_GATE_LIMIT = 20000

    def _record_gate(self, key: str, record: ObjectInfo, compute: Callable[..., Any],
                     inputs: Callable[..., Any] | None = None) -> tuple[bool, str] | None:
        """A pure memo of one record's mini-field check: the same record
        object (roster records are immutable; Undo restores the earlier
        ones), else a record with the same ``inputs`` (object_fields.
        record_inputs: every part of the record the check reads, so a moved
        record's other fields are answered again). _hold_record_gates keeps
        both to one set of the other inputs."""
        memo_key = (key, id(record))
        entry = self._record_gates.get(memo_key)
        if entry is not None and entry[0] is record:
            return entry[1]
        if inputs is None:
            result = compute()
        else:
            content_key = (key, inputs(self._record_payloads(record)))
            held = self._record_gate_contents.get(content_key)
            if held is None:
                held = self._record_gate_contents[content_key] = (compute(),)
            result = held[0]
        self._record_gates[memo_key] = (record, result)
        return result

    def _record_payloads(self, record: ObjectInfo) -> Callable[..., Any]:
        """``payloads(mini_id)``: the record's payloads of one mini id, in
        record order, from one grouping per record object."""
        held = self._record_gate_payloads.get(id(record))
        if held is None or held[0] is not record:
            index = {}
            for mini, payload in dict(record.fields).get("object.transform_minis", ()):
                index.setdefault(mini, []).append(payload)
            held = self._record_gate_payloads[id(record)] = (record, lambda mini_id: index.get(mini_id, ()))
        return held[1]

    def _hold_record_gates(self) -> None:
        """Start the record memo again unless the document, its settings
        revision, the catalogue, the Layer_Z_Adjust reader, the map kind and
        the kernel's write-verification flag are the ones it was built
        under (each compared by identity)."""
        from .. import kernel
        doc = self.session.map_document
        if doc is None:
            if self._record_gate_inputs is not None:
                self._field_states.clear()
            self._record_gates, self._record_gate_inputs = {}, None
            self._record_gate_contents, self._record_gate_payloads = {}, {}
            return
        try:
            verified = kernel.import_kernel_module("ted_edit").OBJECT_WRITES_VERIFIED
        except Exception:
            verified = None             # field_gate reports the kernel itself
        # settings_revision's parts change identity whenever a settings
        # read can change; every input is compared by identity.
        inputs = (doc, *(getattr(doc, "settings_revision", None) or ()), getattr(self.provider, "xml", None),
                  getattr(doc, "layer_z_adjust", None), getattr(doc, "kind", None), verified)
        held = self._record_gate_inputs
        if (held is None or len(held) != len(inputs)
                or any(a is not b for a, b in zip(held, inputs))
                or len(self._record_gates) > self.RECORD_GATE_LIMIT):
            if held is not None and len(self._record_gates) <= self.RECORD_GATE_LIMIT:
                self._field_states.clear()   # same inputs as the record checks
            self._record_gates = {}
            self._record_gate_contents, self._record_gate_payloads = {}, {}
            self._record_gate_inputs = inputs

    def _drop_stale_field_states(self, preview: bytes | None) -> None:
        """The cache holds for one preview and one catalogue object: a
        rebuilt catalogue clears it (an id() key could be reused once the
        old catalogue is freed)."""
        xml = getattr(self.provider, "xml", None)
        if self._field_preview is not preview or self._field_catalogue is not xml:
            self._field_states.clear()
            self._field_preview, self._field_catalogue = preview, xml

    def field_choices(self, key: str) -> tuple:
        """A choice field's (label, value) pairs for the selection, () when
        the field is not a choice or is disabled."""
        from ..object_fields import field_choices, field_for
        if not self.field_state(key)[0]:
            return ()
        doc, ids = self.session.map_document, self.selected_ids()
        cache_key = (id(doc), "choices:" + key, ids)
        if cache_key not in self._field_states:
            self._field_states[cache_key] = field_choices(field_for(key), doc, ids, self.provider) or ()
        return self._field_states[cache_key]

    def set_field(self, key: str, value: float | str, *, target: PreparedTarget | None = None) -> bool:
        target = self.prepared_target() if target is None else target
        if not self.validate_target(target): return False
        doc = self.session.map_document
        def commit() -> bool:
            doc.set_object_fields(target.objectids, key, value)
            return True
        return bool(self._edit(commit, refusal_level="warning"))

    def move_selection_by(self, dx: float, dy: float, *, target: PreparedTarget | None = None) -> bool:
        target = self.prepared_target() if target is None else target
        if not self.validate_target(target): return False
        doc = self.session.map_document
        positions = {oid: (doc.object(oid).position[0]+dx, doc.object(oid).position[1]+dy) for oid in target.objectids}
        return bool(self._edit(lambda: doc.move_objects(positions)))

    def set_selection_z(self, z: float, *, target: PreparedTarget | None = None) -> bool:
        target = self.prepared_target() if target is None else target
        if not self.validate_target(target): return False
        doc = self.session.map_document
        if doc.kind != "space":
            self.report("warning", "Land object z follows terrain")
            return False
        positions = {oid: (*doc.object(oid).position[:2], z) for oid in target.objectids}
        return bool(self._edit(lambda: doc.move_objects(positions)))

    def property_operations(self, key: str, value: float | str | tuple[float, float], *,
                            target: PreparedTarget) -> list[ObjectOperation]:
        """Validate and plan the same frozen-target operation used at commit."""
        if not self.validate_target(target):
            raise ValueError("The pending target is unavailable (replaced, missing or hidden)")
        doc = self.session.map_document
        if key not in ("xy", "z"):
            from ..object_fields import field_for, field_gate, field_operations
            field = field_for(key)
            enabled, reason = field_gate(field, doc, target.objectids, provider=self.provider)
            if not enabled:
                self.report("warning", reason)
                raise ValueError(reason)
            return field_operations(field, doc, target.objectids, value)
        if key == "z" and doc.kind != "space":
            self.report("warning", "Land object z follows terrain")
            raise ValueError("Land object z follows terrain")
        from copy import copy
        scratch, operations = copy(doc), []
        scratch._apply_objects = lambda ops, label: operations.extend(ops)
        positions = {oid: ((*doc.object(oid).position[:2], value) if key == "z" else
                     (doc.object(oid).position[0]+value[0], doc.object(oid).position[1]+value[1]))
                     for oid in target.objectids}
        scratch.move_objects(positions)
        return operations

    # The ± mode (X3, P8-D10 c): typed numbers add to each object's own value.
    def _relative_targets(self, key: str, target: PreparedTarget) -> tuple[tuple[int, int, int], tuple, int]:
        """(ids with a value, ids without one, locked count) of ``target``,
        through the lock hook; a field's gate is checked on the ids with a
        value (refusal raises ValueError after a warning)."""
        from .. import object_ops
        from ..object_fields import display_value, field_for, field_gate
        if not self.validate_target(target):
            raise ValueError("The pending target is unavailable (replaced, missing or hidden)")
        doc = self.session.map_document
        ids, locked = object_ops.unlocked(doc, target.objectids)
        if key in ("xy", "z"):
            if key == "z" and not self.capabilities()[1]:
                self.report("warning", "Object moves are unavailable on this map")
                raise ValueError("Object moves are unavailable on this map")
            return ids, (), locked
        field = field_for(key)
        valued = tuple(oid for oid in ids if display_value(doc.object(oid), field, doc) is not None)
        missing = tuple(oid for oid in ids if oid not in valued)
        if valued:
            enabled, reason = field_gate(field, doc, valued, provider=self.provider)
            if not enabled:
                self.report("warning", reason)
                raise ValueError(reason)
        return valued, missing, locked

    def _apply_offset(self, doc: MapDocument, key: str, delta: tuple[float, float],
                      ids: tuple[int, int, int]) -> tuple[bool, tuple]:
        """The offset write of ``key`` on ``ids``: (changed, skipped ids)."""
        from ..object_fields import field_for
        if key == "xy":
            dx, dy = delta
            positions = {oid: (doc.object(oid).position[0] + dx, doc.object(oid).position[1] + dy) for oid in ids}
            return doc.move_objects_keeping_offset(positions, label="Offset position"), ()
        if key == "z":
            return doc.offset_objects_z({oid: delta for oid in ids}, label="Offset z"), ()
        written, skipped = doc.offset_object_fields(ids, key, delta, label=f"Offset {field_for(key).label}")
        return bool(written), skipped

    @staticmethod
    def _zero_delta(key: str, delta: tuple[float, float]) -> bool:
        return all(not v for v in delta) if key == "xy" else not delta

    def relative_state(self, key: str) -> tuple[bool, str]:
        """(enabled, reason) of a ± field: its gate on the selected objects
        that have a value (the others are skipped)."""
        from ..object_fields import display_value, field_for, field_gate
        doc, ids = self.session.map_document, self.selected_ids()
        field = field_for(key)
        if doc is None or not ids:
            return False, "Select objects"
        try:
            valued = tuple(oid for oid in ids if display_value(doc.object(oid), field, doc) is not None)
        except Exception as exc:
            return False, kernel.error_message(exc)
        if not valued:
            return False, f"No selected object has a {field.label}"
        return field_gate(field, doc, valued, hidden_ids=self._hidden, provider=self.provider)

    def offset_operations(self, key: str, delta: tuple[float, float], *,
                          target: PreparedTarget) -> list[ObjectOperation]:
        """Validate and plan the ± edit ``offset_field`` commits, without
        staging it (the pending edit's stage)."""
        from copy import copy
        ids, _missing, _locked = self._relative_targets(key, target)
        if self._zero_delta(key, delta) or not ids:
            return []
        doc = self.session.map_document
        scratch, operations = copy(doc), []
        scratch._apply_objects = lambda ops, label: operations.extend(ops) or bool(ops)
        self._apply_offset(scratch, key, delta, ids)
        return operations

    def offset_field(self, key: str, delta: tuple[float, float], *, target: PreparedTarget | None = None) -> bool:
        """Add ``delta`` to each target's own ``key`` (x/y as "xy", "z", or
        a field key): one "Offset ..." entry. Objects with no stored value
        are skipped and counted; a delta of 0 changes nothing."""
        from ..object_fields import field_for
        from ..object_ops import locked_note
        target = self.prepared_target() if target is None else target
        if self._zero_delta(key, delta):
            return False
        try:
            ids, missing, locked = self._relative_targets(key, target)
        except ValueError:
            return False
        doc = self.session.map_document
        label = "position" if key == "xy" else "z" if key == "z" else field_for(key).label
        result = self._edit(lambda: self._apply_offset(doc, key, delta, ids) if ids else (False, ()),
                            refusal_level="warning")
        if result is None:
            return False
        changed, skipped = result
        skipped = len(missing) + len(skipped)
        notes = (f"; {skipped} without a value skipped" if skipped else "") + locked_note(locked)
        if not changed:
            self.report("info", f"Offset {label}: nothing to change{notes}")
            return False
        self.report("info", f"Offset {label} on {len(ids)} objects{notes}")
        return True

    def can_place(self) -> bool:
        editable, _, _ = self.capabilities()
        choice = self.get("placement_type")
        provider = self.provider
        return bool(editable and choice is not None and provider is not None and provider.enabled(choice)
                    and not self.active())

    def record_value(self, name: str):
        doc, ids = self.session.map_document, self.selected_ids()
        if doc is None or len(ids) != 1:
            return None
        try:
            return doc.object(ids[0])
        except Exception:
            return None

    def commit_record(self, name: str, value) -> bool:
        if "heading" in value:
            return self.rotate_object(value["objectid"], value["heading"]) is not None
        return self.move_object(value["objectid"], value["x"], value["y"], value.get("z")) is not None

    def _edit(self, operation: Callable[..., Any], *, refusal_level: str = "error"):
        try:
            return operation()
        except Exception as exc:
            self.report(refusal_level, f"Object edit refused: {kernel.error_message(exc)}")
            self.hub.notify_actions()
            return None

    # Commands.
    def delete(self, objectids: Sequence[int] | None = None) -> bool | None:
        doc = self.session.map_document
        ids = tuple(self.session.selection if objectids is None else objectids)
        if self._validate_ids(ids):
            return self._edit(lambda: doc.delete_objects(ids))

    def rotate_step(self, delta: float = ROTATE_STEP_DEG, *, objectids: Sequence[int] | None = None) -> bool | None:
        # R is one window shortcut; the Stamp tool borrows it to turn the stamp.
        if self.hub.tool() == STAMP_TOOL:
            return self.hub.registry.run("shape.stamp_turn")
        return self.rotate(delta, objectids=objectids)

    def rotate(self, delta: float = ROTATE_STEP_DEG, *, objectids: Sequence[int] | None = None) -> bool | None:
        prefabs = getattr(self.hub, "prefabs", None)
        if objectids is None and prefabs is not None and prefabs.armed():
            return prefabs.rotate_ghost(delta)      # the ghost turns; no object changes
        doc = self.session.map_document
        ids = tuple(self.session.selection if objectids is None else objectids)
        if not self._validate_ids(ids):
            return
        headings = {oid: doc.object(oid).rotation[2] + delta for oid in ids}
        return self._edit(lambda: doc.rotate_objects(headings))

    # Bulk commands (Phase 8 X3): every one takes its targets through the
    # lock hook, once, before anything reads them (P8-D11).
    def bulk_targets(self) -> tuple[tuple[int, ...], int]:
        from .. import object_ops
        return object_ops.unlocked(self.session.map_document, self.selected_ids())

    def _bulk(self, label: str, apply: Callable[..., Any], done: Callable[..., Any], *, ids=None,
              locked: int = 0) -> bool:
        """Run ``apply(doc, ids) -> bool`` on the unlocked targets and report
        ``done(n)``, or "{label}: nothing to change" when it changed nothing."""
        from ..object_ops import locked_note
        doc = self.session.map_document
        if ids is None:
            ids, locked = self.bulk_targets()
        if doc is None:
            self.report("warning", "Open a map")
            return False
        changed = self._edit(lambda: apply(doc, ids) if ids else False, refusal_level="warning")
        if changed is None:
            return False
        if not changed:
            self.report("info", f"{label}: nothing to change{locked_note(locked)}")
            return False
        self.report("info", done(len(ids)) + locked_note(locked))
        self.hub.notify_actions()
        return True

    def _points(self, doc: MapDocument, ids: tuple[int, int, int]) -> dict[int, tuple[float, float]]:
        return {oid: tuple(doc.object(oid).position[:2]) for oid in ids}

    def align(self) -> bool:
        from .. import arrange
        axis, to = self.get("align_axis"), self.get("align_to")
        return self._bulk("Align objects", lambda doc, ids: doc.move_objects_keeping_offset(
            arrange.align(self._points(doc, ids), axis.lower(), to.lower()), label="Align objects"),
            lambda n: f"Aligned {n} objects ({axis} {to})")

    def distribute(self) -> bool:
        from .. import arrange
        axis = self.get("align_axis")
        return self._bulk("Distribute objects", lambda doc, ids: doc.move_objects_keeping_offset(
            arrange.distribute(self._points(doc, ids), axis.lower()), label="Distribute objects"),
            lambda n: f"Distributed {n} objects on {axis}")

    def arrange_circle(self) -> bool:
        from .. import arrange
        radius, start, facing = self.get("circle_radius"), self.get("circle_start"), self.get("circle_facing")

        def apply(doc: MapDocument, ids: tuple[int, int, int]) -> bool:
            points = self._points(doc, ids)
            placed = arrange.circle(points, radius, start)
            centre = (sum(x for x, _ in points.values()) / len(points),
                      sum(y for _, y in points.values()) / len(points))
            # Headings from the final positions: the write clamps land ones to the grid.
            return doc.move_objects_keeping_offset(
                placed, label="Arrange on circle",
                headings=lambda oid, xy: arrange.circle_heading(xy, centre, facing))
        return self._bulk("Arrange on circle", apply,
                          lambda n: f"Arranged {n} objects on a circle of radius {radius:g}")

    def arrange_grid(self) -> bool:
        from .. import arrange
        columns, spacing = self.get("grid_columns"), self.get("grid_spacing")
        return self._bulk("Arrange on grid", lambda doc, ids: doc.move_objects_keeping_offset(
            arrange.grid(self._points(doc, ids), columns, spacing), label="Arrange on grid"),
            lambda n: f"Arranged {n} objects on a {columns}-column grid")

    def snap_headings(self) -> bool:
        from .. import arrange
        step = self.get("snap_step")
        return self._bulk("Snap headings", lambda doc, ids: doc.rotate_objects(
            {oid: arrange.snap_heading(doc.object(oid).rotation[2], step) for oid in ids}, label="Snap headings"),
            lambda n: f"Snapped {n} headings to {step}°")

    def face_point(self) -> bool:
        """Arm Face a point: the next Select press on the ground turns the
        selection to face it. Esc, a mode, tool or map change disarms it."""
        self.face_pending = True
        self.report("info", "Click the point to face (Esc cancels)")
        return True

    def face_at(self, point: tuple[float, float, float]) -> bool:
        from .. import arrange
        self.face_pending = False
        x, y = float(point[0]), float(point[1])
        return self._bulk("Face point", lambda doc, ids: doc.rotate_objects(
            {oid: arrange.face(doc.object(oid).position[:2], (x, y)) for oid in ids}, label="Face point"),
            lambda n: f"{n} objects face ({x:.0f}, {y:.0f})")

    def drop_to_terrain(self) -> bool:
        return self._bulk("Drop to terrain", lambda doc, ids: doc.drop_objects_to_terrain(ids),
                          lambda n: f"Dropped {n} objects to the terrain")

    def raise_by(self) -> bool:
        offset = self.get("raise_offset")
        return self._bulk("Raise by", lambda doc, ids: doc.offset_objects_z(
            {oid: offset for oid in ids}, label="Raise by"), lambda n: f"Raised {n} objects by {offset:g}")

    # Select by (X3).
    @staticmethod
    def _shift_held() -> bool:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QGuiApplication
        return bool(QGuiApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)

    def select_by_owner(self): return self.select_by("owner", add=self._shift_held())
    def select_by_category(self): return self.select_by("category", add=self._shift_held())
    def select_by_type(self): return self.select_by("type", add=self._shift_held())
    def select_in_zone(self): return self.select_by("zone", add=self._shift_held())

    def select_by(self, kind: str, *, add: bool) -> int:
        """Select the visible, unlocked objects that share the primary's
        owner, category, type or AI zone, the primary last; ``add`` adds
        them to the selection. Returns how many were selected."""
        from .. import object_ops
        doc, primary = self.session.map_document, self.primary()
        if doc is None or primary is None:
            self.report("warning", "Select an object first")
            return 0
        reference = doc.object(primary)
        candidates = [o for o in doc.objects if self.visible(o.objectid)]
        if kind == "owner":
            if reference.owner is None:
                self.report("warning", f"OBJECTID {primary} has no owner")
                return 0
            matches = [o for o in candidates if o.owner is not None and o.owner == reference.owner]
        elif kind == "type":
            matches = [o for o in candidates if o.type_crc == reference.type_crc]
        elif kind == "category":
            # The provider's lookup is current even before the document's copy is refreshed at idle.
            provider = self.provider
            lookup = provider.category_lookup() if provider is not None else None

            def category_of(type_crc: int) -> str:
                if lookup is None:
                    return doc.category_of_type(type_crc)
                return lookup.get(type_crc, object_layers.UNCATEGORISED)

            wanted = category_of(reference.type_crc)
            matches = [o for o in candidates if category_of(o.type_crc) == wanted]
        elif kind == "zone":
            from ..masking import zone_plane
            from ..placement_tools import world_cell
            if doc.kind != "land" or doc.heights is None:
                self.report("warning", "Space maps have no AI zones" if doc.kind == "space"
                            else "This map has no readable AI zone grid")
                return 0
            plane = zone_plane(doc.zones, doc.heights.shape)
            h, w = plane.shape

            def zone_of(obj):
                cx, cy = world_cell(*obj.position[:2])
                return int(plane[cy, cx]) if 0 <= cx < w and 0 <= cy < h else -1
            zone = zone_of(reference)
            if zone < 0:
                self.report("warning", f"OBJECTID {primary} is in no AI zone")
                return 0
            matches = [o for o in candidates if zone_of(o) == zone]
        else:
            raise ValueError(f"Unknown Select by kind: {kind}")
        ids, locked = object_ops.unlocked(doc, [o.objectid for o in matches])
        ids = [oid for oid in ids if oid != primary] + ([primary] if primary in ids else [])
        self.select(ids, mode="add" if add else "replace")
        self.report("info", f"Selected {len(ids)} objects by {kind}{object_ops.locked_note(locked)}")
        return len(ids)

    # Replace type (X3).
    def lasso_polygon(self) -> tuple[tuple[float, float], ...] | None:
        """The last object lasso's outline in world (x, y), or None."""
        return self._lasso_polygon

    def set_lasso_polygon(self, polygon: list[tuple[float, float]] | None) -> None:
        self._lasso_polygon = None if polygon is None else tuple(tuple(map(float, p)) for p in polygon)

    def replace_candidates(self, from_crc: int | None, scope: str) -> tuple[tuple[int, ...], int]:
        """The visible objects of ``from_crc`` in ``scope``, through the lock
        hook: (ids, locked). "Selection" with no From type is every selected
        object."""
        from .. import object_ops
        doc = self.session.map_document
        if doc is None or scope not in REPLACE_SCOPES:
            return (), 0
        if scope == "Selection":
            ids = tuple(oid for oid in self.selected_ids()
                        if from_crc is None or doc.object(oid).type_crc == from_crc)
        else:
            if from_crc is None:
                return (), 0
            objects = [o for o in doc.objects if o.type_crc == from_crc and self.visible(o.objectid)]
            if scope == "Inside the last lasso":
                polygon = self.lasso_polygon()
                if polygon is None or len(set(polygon)) < 3:
                    return (), 0
                from ..shaping import inside_polygon
                xy = np.array([o.position[:2] for o in objects], dtype=float).reshape(-1, 2)
                inside = inside_polygon(list(polygon), xy[:, 0], xy[:, 1]) if len(xy) else ()
                objects = [o for o, hit in zip(objects, inside) if hit]
            ids = tuple(o.objectid for o in objects)
        return object_ops.unlocked(doc, ids)

    def replace_type(self, from_crc: int | None = None, to: TemplateChoice | None = None,
                     scope: str | None = None) -> ReplaceResult | None:
        """Replace type: with no arguments, the host's dialog; with them, the
        command (one "Replace type" entry, the new ids selected)."""
        from .. import cinematic
        from ..object_ops import locked_note
        if to is None and scope is None and from_crc is None:
            dialog = getattr(self.host, "replace_type_dialog", None)
            if dialog is None:
                self.report("warning", "Choose the types in the Replace type dialog")
                return None
            return dialog()
        doc = self.session.map_document
        if doc is None or to is None:
            self.report("warning", "Choose the type to replace with")
            return None
        ids, locked = self.replace_candidates(from_crc, scope)
        if not ids:
            self.report("warning", "No objects to replace" + locked_note(locked))
            return None
        target = kernel.import_kernel_module("crc").eaw_crc32(to.name)
        linked = cinematic.linked_keys(self.session.cinematic_document,
                                       [oid for oid in ids if doc.object(oid).type_crc != target])
        result = self._edit(lambda: doc.replace_type(ids, self.provider, to))
        if result is None:
            return None
        name = to.name.upper()
        message = f"Replaced {len(result.mapping)} objects with {name}{locked_note(locked)}"
        if result.skipped_same:
            message += f"; {result.skipped_same} already {name}"
        if result.dropped:
            message += "; not carried: " + ", ".join(f"{label} ({count})" for label, count in result.dropped.items())
        if linked:
            message += (f"; {linked} cinematic keys still link to the replaced ids "
                        "(the .tec file is not changed)")
        self.select(tuple(result.mapping.values()))
        self.report("warning" if result.dropped or linked else "info", message)
        self.hub.notify_actions()
        return result

    def _ordered_selection(self) -> list[int]:
        doc = self.session.map_document
        return list(self.session.selection)

    def copy(self) -> list[ObjectClipboardEntry] | None:
        doc, ids = self.session.map_document, self._ordered_selection()
        if not self._validate_ids(self.session.selection):
            return None
        clipboard = self._edit(lambda: doc.copy_objects(ids, provider=self.provider))
        if clipboard is not None:
            self.clipboard = clipboard
            self.hub.notify_actions()
        return clipboard

    def cut(self):
        # Petroglyph's Cut runs its Copy snapshot, then its Delete; same here.
        doc, ids = self.session.map_document, self._ordered_selection()
        if not self._validate_ids(self.session.selection):
            return None
        clipboard = self._edit(lambda: doc.copy_objects(ids, provider=self.provider))
        if clipboard is None:
            return None
        self.clipboard = clipboard
        self._edit(lambda: doc.delete_objects(sorted(self.session.selection)))
        self.hub.notify_actions()
        return clipboard

    def paste(self, point: tuple[float, ...] | None = None) -> list[int] | None:
        doc = self.session.map_document
        if point is None:
            point = self.host._paste_point()
        ids = self._edit(lambda: doc.paste_objects(self.provider, self.clipboard, *point))
        if ids is None:
            return None
        # The document callback receives a set; keep clipboard order so a
        # following Copy keeps paste order.
        self.select(ids)
        message = f"Pasted {len(ids)} objects; skipped {len(self.clipboard) - len(ids)}"
        if doc.paste_clone_count:
            message += (f"; cloned {doc.paste_clone_count} objects"
                        " because game XML was unavailable for their types")
        self.report("info", message)
        return ids

    def duplicate(self):
        doc = self.session.map_document
        if not self._validate_ids(self.session.selection):
            return None
        ids = self._edit(lambda: doc.duplicate_objects(self.provider, sorted(self.session.selection)))
        if ids:
            self.select(ids)
        return ids

    def move_object(self, oid: int, x: float, y: float, z=None) -> bool | None:
        doc = self.session.map_document
        if self._validate_ids([oid]):
            return self._edit(lambda: doc.move_object(oid, x, y, z=z))

    def rotate_object(self, oid: int, heading: float) -> bool | None:
        doc = self.session.map_document
        if self._validate_ids([oid]):
            return self._edit(lambda: doc.rotate_object(oid, heading))

    # Drag gesture (transient; dropped by close_transients).
    def begin_drag(self, gx: float, gy: float) -> None:
        doc = self.session.map_document
        if doc is None or not doc.objects_editable or not self._validate_ids(self.session.selection):
            return
        self._drag_document = doc
        self._drag_origin = np.array(grid_to_world(gx, gy))
        self._drag_positions = {oid: doc.object(oid).position[:2] for oid in self.session.selection}

    def move_drag(self, gx: float, gy: float, keep_z: bool, *,
                  resolved: dict[int, tuple[float, float, float]] | None = None, consulted: dict | None = None) -> None:
        if self._drag_origin is None:
            return
        doc = self.session.map_document
        if doc is not self._drag_document:
            self.report("warning", "The drag document was replaced")
            return
        if not self._validate_ids(tuple(self._drag_positions)):
            return
        delta = np.array(grid_to_world(gx, gy)) - self._drag_origin
        if not np.any(delta):
            return
        automatic = doc.history.stroke is None
        if automatic:
            doc.begin_stroke("Move objects")
            self.hub.notify_actions()
        positions = {oid: tuple(np.asarray(position) + delta) for oid, position in self._drag_positions.items()}
        snap = self.get("cell_snap")

        def stage() -> bool:
            # A preview's snapped positions stage only through the
            # document's boundary, which reads the current footprints
            #; unsnapped ones consulted none.
            if resolved is None or (snap and consulted is None):
                return doc.move_objects(positions, keep_z=keep_z, cell_snap=snap)
            if consulted is not None:
                return doc.move_snapped_objects(resolved, positions, footprints=consulted, keep_z=keep_z)
            return doc._move_resolved_objects(resolved)
        changed = self._edit(stage)
        # A refused or byte-identical commit must restore the redo branch.
        # Successful writes stay open until the gesture's commit boundary, so
        # direct move_drag callers retain mode-change cancellation as well.
        if automatic and not changed:
            doc.history.cancel_stroke()

    def end_drag(self) -> None:
        self._drag_origin = self._drag_positions = None
        self._drag_pending = None

    def preview_drag(self, gx: float, gy: float, keep_z: bool, *,
                     resolved: dict[int, tuple[float, float, float]] | None = None,
                     consulted: dict | None = None) -> None:
        """Retain input and running positions without kernel work on motion
        (``consulted``: the footprints a snapped resolution read)."""
        if self._drag_origin is not None:
            self._drag_pending = (gx, gy, keep_z, resolved, consulted)

    def finish_drag(self) -> None:
        pending, self._drag_pending = self._drag_pending, None
        if pending is not None:
            self.move_drag(*pending[:3], resolved=pending[3], consulted=pending[4])

    def close_transients(self) -> None:
        super().close_transients()
        self.cancel_transients()
        self.spline.cancel(quiet=True)
        self.density.cancel_field(quiet=True)

    # Placement.
    def placement_geometry(self, gx: float, gy: float, endx: float, endy: float, line: bool,
                           ) -> tuple[list[tuple], float, bool]:
        from ..placement_tools import facing_angle, line_positions
        press, cursor = grid_to_world(gx, gy), grid_to_world(endx, endy)
        heading = facing_angle(press, cursor)
        fallback = False
        if not line:
            return [press], heading, fallback
        step, fallback = self.line_step(self.get("placement_type"))
        return line_positions(press, cursor, step), heading, fallback

    def line_step(self, choice: TemplateChoice | None) -> tuple[float, bool]:
        """The line tool's step for ``choice``: Spacing plus the model's X
        extent, or Spacing + 20 when the bounds are unavailable (the second
        value says so). The extent is read once per type and cached."""
        from ..placement_tools import alo_x_extent
        spacing = self.get("spacing")
        if choice is None:
            return spacing + 20., True
        provider = self.provider
        game_data, kind = getattr(self.host, "game_data", None), self.session.map_document.kind
        key = (id(game_data), id(provider.xml), choice.name, kind)
        if key not in self._extents:
            extent = None
            if game_data is not None and provider.xml is not None:
                try:
                    synth = kernel.import_kernel_module("ted_object_synth")
                    chain = synth._type_chain(provider.xml.definitions, choice.name)
                    tag = "LAND_MODEL_NAME" if kind == "land" else "SPACE_MODEL_NAME"
                    node = synth._nearest(chain, tag)
                    name = node.text.strip() if node is not None else ""
                    if name:
                        if not name.lower().endswith(".alo"):
                            name += ".alo"
                        extent = alo_x_extent(game_data.read("DATA/ART/MODELS/" + name))
                except (OSError, ValueError, KeyError):
                    pass
            self._extents[key] = extent
        extent = self._extents[key]
        fallback = extent is None or extent + spacing <= 0
        return spacing + (20. if fallback else extent), fallback

    def preview_positions(self, points, heading, fallback):
        doc = self.session.map_document
        crc = kernel.import_kernel_module("crc").eaw_crc32(self.get("placement_type").name)
        try:
            positions = doc.placement_positions(points, cell_snap=self.get("cell_snap"), type_crc=crc,
                                                heading=heading)
        except kernel.WriteRefusal as exc:
            # Cell Snap over an unknown footprint: the ghost shows unsnapped
            # and the click refuses (MapDocument.known_footprint).
            self.report("error", f"Cell Snap unavailable: {kernel.error_message(exc)}")
            return doc.placement_positions(points, cell_snap=False, type_crc=crc, heading=heading)
        self.report("info", f"Placement preview: {len(points)} objects" + (FALLBACK_NOTE if fallback else ""))
        return positions

    def place(self, points: list[tuple[float, float]] | tuple[tuple[float, float], ...], heading: float, fallback: bool,
              line: bool) -> list[int] | None:
        doc, choice = self.session.map_document, self.get("placement_type")
        label = "Place line" if line else "Place object"
        if self.team_once(choice):
            points = list(points)[:1]
        images, self.mirror_note = self.mirror_images([tuple(p[:2]) for p in points], heading, choice)
        if images:
            # Live mirror (W4): the images in the same transaction, each with
            # its mirrored heading; Cell Snap snaps each on its own.
            positions = [tuple(p[:2]) for p in points] + [(x, y) for x, y, _h in images]
            headings = [heading] * len(points) + [h for _x, _y, h in images]
            snap = self.get("cell_snap")
            if snap:
                # Cell Snap first, then the gesture's dedupe on the snapped
                # positions: an image snapping onto an original or an earlier
                # image is dropped (originals are always kept).
                crc = kernel.import_kernel_module("crc").eaw_crc32(choice.name)
                resolved = self._edit(lambda: doc.placement_positions(
                    positions, cell_snap=True, type_crc=crc, heading=heading, headings=headings))
                if resolved is None:
                    return None
                seen = {symmetry.position_key(*r[:2]) for r in resolved[:len(points)]}
                keep = list(range(len(points)))
                for n in range(len(points), len(positions)):
                    key = symmetry.position_key(*resolved[n][:2])
                    if key not in seen:
                        seen.add(key)
                        keep.append(n)
                images = images[:len(keep) - len(points)]
                positions = [tuple(resolved[n][:2]) for n in keep]
                headings = [headings[n] for n in keep]
                snap = False             # resolved above
            ids = self._edit(lambda: doc.place_objects(self.provider, choice, positions, heading=heading,
                                                       headings=headings, label=label, cell_snap=snap))
        else:
            ids = self._edit(lambda: doc.place_objects(self.provider, choice, points, heading=heading,
                                                       label=label, cell_snap=self.get("cell_snap")))
        if ids:
            self.select(ids)
            self._remember_choice()
            text = f"Placed {len(ids)} objects" + (FALLBACK_NOTE if fallback else "")
            if images:
                text += f" ({len(images)} mirrored)"
            if self.mirror_note:
                text += f"; {self.mirror_note}"
            self.report("info", text)
        return ids
