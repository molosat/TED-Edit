"""Height, Texture, Passability and Water tools, and the brush stroke engine
(the design notes recorded test results). Independent brushes serve each terrain family;
the per-tool brush memory of §3.1 survives tool changes."""

from __future__ import annotations

import math
from pathlib import Path
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..document import MapDocument
    from . import Controllers
    from ..cinematic import CinematicDocument
    from ..model import ObjectInfo
    from ..replay import ReplayDocument
    from ..scatter import Filters
    from .paths import PathController
    from .shaping import ShapeController
from dataclasses import replace
from functools import partial

import numpy as np

from .. import brushes, fields, kernel, masking, slot_tools, symmetry
from ..brushes import Brush
from .. import original_brushes
from ..original_limits import HEIGHT_PAGE_WATER_TABLE_BOUNDS
from ..original_brushes import TED_EDIT_STYLE, LEVELING_STYLE, PASSABILITY_STYLE
from ..document import RESET_SLOPES
from ..raster import grid_to_world, world_to_grid
from ..protection import protection_confirm
from .base import ToolController
from .schema import (ANGLE_PRESENTATION, PERCENT_RATIO_PRESENTATION, WORLD_POSITION_PRESENTATION,
                     Applicability, Choice, Command, CommitPolicy, NumericPresentation, Parameter,
                     Setting, StateSource, ValueState, Visibility)

# Ramp and Plateau (W1): gesture tools beside the height brushes, with no brush.
STAMP_TOOL = "Stamp"
SHAPE_CONTROLLER_TOOLS = ("Ramp", "Plateau", STAMP_TOOL, "Protect")
# The Path tool (X4): a shape tool on the Height rail with its own controller
# (controllers/paths.py); the shape gestures never fire for it.
PATH_TOOL = "Path"
SHAPE_TOOLS = (*SHAPE_CONTROLLER_TOOLS, PATH_TOOL)
TOOL_NAMES = ("Select", "Place", "Raise", "Lower", "Smooth", "Flatten", "Set height", "Noise", "Terrace",
              *SHAPE_TOOLS,
              "Paint texture", "Paint passability", "Decals", "Tracks", "AI Zones", "Measure")
LEGACY_BUTTON_TOOLS = TOOL_NAMES
SESSION_TOOLS = (*LEGACY_BUTTON_TOOLS, "Water", "Environment", "Cinematics")
BRUSH_SETTINGS = ("shape", "radius", "strength", "falloff", "target", "seed")
RADIUS_WORKING_RANGE_WORLD = (1, 501)
STRENGTH_WORKING_RANGE = (0, 10)
STRENGTH_STEP = .01
SMOOTH_WEIGHT_RANGE_RATIO = (0.0, 1.0)
SMOOTH_WEIGHT_STEP_RATIO = .01
SMOOTH_WEIGHT_PRESENTATION: NumericPresentation = NumericPresentation(
    display_decimals=2, unit="ratio", step=SMOOTH_WEIGHT_STEP_RATIO, slider_range=SMOOTH_WEIGHT_RANGE_RATIO,
)
# An infinite slider_range is a sentinel: ui/controls.py replaces it with the map's resolved height bounds.
HEIGHT_MAP_RANGE_PRESENTATION: NumericPresentation = replace(
    WORLD_POSITION_PRESENTATION, slider_range=(-math.inf, math.inf),
)
HEIGHT_TOOLS = ("Raise", "Lower", "Smooth", "Flatten", "Set height", "Noise", "Terrace")
LINE_TOOLS: tuple[str, ...] = (*HEIGHT_TOOLS, "Paint texture", "Paint passability")
FAMILIES = {"height": HEIGHT_TOOLS, "texture": ("Paint texture",),
            "passability": ("Paint passability",)}
# Polygon fill (X2): a paint tool in its Polygon mode routes this pseudo-tool
# to the views; the session tool stays the paint tool.
POLYGON_FILLS = {"Paint texture": "Fill texture", "Paint passability": "Fill passability"}
# The mask polygon (row 1.7): a family's "Draw mask polygon" routes this
# pseudo-tool to the views while the session tool stays the brush, as a fill
# polygon does; Enter stores the polygon in the family's mask_polygon.
MASK_POLYGON_TOOL = "Mask polygon"
GESTURE_SHAPE_TOOLS = (*SHAPE_CONTROLLER_TOOLS, *POLYGON_FILLS.values(), MASK_POLYGON_TOOL)
POLYGON_TIP = "Polygon: click corners or Shift+drag a lasso, then Enter fills with the slot (or code); Esc cancels"


def view_tool(hub: Controllers) -> str:
    """The tool the views route: the mask polygon while a family's polygon
    is being drawn under one of its tools, a paint tool's fill pseudo-tool
    while its controller's mode is Polygon, otherwise the session tool."""
    tool = hub.tool()
    drawing = getattr(getattr(hub, "shape", None), "mask_family", None)
    if drawing is not None and tool in _mask_tools(drawing):
        return MASK_POLYGON_TOOL
    fill = POLYGON_FILLS.get(tool)
    if fill is not None and hub.by_id(family_of(tool)).get("mode") == "Polygon":
        return fill
    return tool


def family_of(tool: str | None) -> str | None:
    return next((name for name, tools in FAMILIES.items() if tool in tools), None)


# Alt keys (X8, P8-D10 a and b): under the three families Alt+click picks the
# value under the cursor and Alt+wheel / Alt+Shift+wheel change strength / size.
FAMILY_ALT_TIP = "Alt+click picks the value under the cursor; Alt+wheel: strength; Alt+Shift+wheel: size"
WHEEL_NOTCH = 120               # angleDelta units per wheel notch
WHEEL_FACTOR = 1.25             # the [ and ] factor
NO_STRENGTH_REPEAT_S = 1.0      # one "no strength" report per wheel gesture


def alt_family(tool: str) -> str | None:
    """The family whose Alt keys a view tool takes: the session family tool,
    or the paint tool behind a polygon fill pseudo-tool; None otherwise."""
    paint = next((paint for paint, fill in POLYGON_FILLS.items() if fill == tool), tool)
    return family_of(paint)


def wheel_notches(rest: int, delta: int) -> tuple[int, int]:
    """Whole notches in ``rest + delta`` angleDelta units, and the remainder
    kept for the next event (a high-resolution wheel sends 15 or 40). A
    reversal drops the other way's remainder, so a full notch always counts."""
    rest, delta = int(rest), int(delta)
    if rest * delta < 0:
        rest = 0
    total = rest + delta
    notches = int(total / WHEEL_NOTCH)          # toward zero
    return notches, total - notches * WHEEL_NOTCH

# Brush operations by tool; looked up on the brushes module at call time.
OPERATIONS = {"Raise": "raise_height", "Lower": "lower_height", "Smooth": "smooth", "Flatten": "flatten",
              "Set height": "set_height", "Noise": "noise", "Paint texture": "paint_texture_slot",
              "Paint passability": "paint_passability", "Terrace": "terrace"}


def _read_tip(path):
    from .. import grey_images, raster_import
    return raster_import.tip_from(grey_images.read_png(path))


def read_height_png(path: Path | str) -> np.ndarray:
    """The red channel of an opaque 8-bit PNG (refusals as kernel.WriteRefusal)."""
    from PySide6.QtGui import QImage, qAlpha, qRed
    # Qt can down-convert some 16-bit PNGs, so check the source IHDR as well
    # as the decoded format before extracting 8-bit qRed.
    with Path(path).open("rb") as source:
        header = source.read(25)
    image = QImage(str(path))
    if image.isNull():
        raise kernel.WriteRefusal("invalid-image", "Could not decode the height map PNG")
    if ((header[:8] == b"\x89PNG\r\n\x1a\n" and len(header) == 25 and header[24] == 16)
            or image.format() in (QImage.Format.Format_Grayscale16, QImage.Format.Format_RGBX64,
                                  QImage.Format.Format_RGBA64, QImage.Format.Format_RGBA64_Premultiplied)):
        raise kernel.WriteRefusal("invalid-image", "Height maps require 8-bit channels; 16-bit images are unsupported")
    red = np.empty((image.height(), image.width()), dtype=np.uint8)
    for y in range(image.height()):
        for x in range(image.width()):
            pixel = image.pixel(x, y)
            if qAlpha(pixel) != 255:
                raise kernel.WriteRefusal("invalid-image", "Height maps must be opaque; the PNG contains non-opaque alpha")
            red[y, x] = qRed(pixel)
    return red


def write_height_png(path: str, red: np.ndarray) -> None:
    from PySide6.QtGui import QImage
    rgb = np.repeat(red[:, :, None], 3, axis=2)
    image = QImage(rgb.data, red.shape[1], red.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()
    if not image.save(str(path), "PNG"):
        raise kernel.WriteRefusal("image-write-failed", "Could not write the height map PNG")


def _feature_tool(tool: str) -> bool:
    from ..features import TOOLS
    return tool in TOOLS


def _terrain(controller: HeightController | PassabilityController | TextureController) -> bool:
    """Brush controls follow the old Tools dock: editable map and a non-feature tool."""
    return controller.terrain_editable() and not _feature_tool(controller.hub.tool())


def _brush_control(controller: HeightController | PassabilityController | TextureController) -> Applicability:
    return Applicability.when(_terrain(controller), "Open an editable land map and pick a terrain tool")


def uses_original_passability(hub: Controllers) -> bool:
    family: str | None = family_of(hub.tool())
    return family in ("height", "texture") and hub.by_id(family).get("original_style") == PASSABILITY_STYLE


def _for_tool(tool: str) -> Callable[[ToolController], Applicability]:
    return lambda c: Applicability.when(_terrain(c) and (c.hub.tool() == tool or
        (tool == "Paint passability" and uses_original_passability(c.hub))), f"Used by {tool}")


TIP_HIDDEN = "Load a brush image first: File > Import > Brush image..."


def _tip_control(controller: HeightController) -> Applicability:
    """The brush image's settings (X7) stay hidden until an image is loaded,
    then follow the brush controls."""
    if controller.tip is None:
        return Applicability(Visibility.HIDDEN, TIP_HIDDEN)
    return _brush_control(controller)


def _height_bounds(controller: PathController | ShapeController | HeightController) -> tuple[float, float]:
    doc = controller.map_document
    if doc is not None and doc.editable and doc.kind == "land":
        return (-32768 * doc.height_scale, 32767 * doc.height_scale)
    return (0.0, 99.99)


def _height_water_table(controller: HeightController) -> Applicability:
    return Applicability.when(_terrain(controller) and water_table_raw(controller) is not None, NO_WATER_TABLE)


def _height_map(controller: HeightController) -> Applicability:
    return Applicability.when(controller.height_map_available(), "Open an editable land map")


NO_SELECTION = "Select an object to pick its ground height"
NO_WATER_TABLE = "This map has no water table"


def selection_ground(document: MapDocument | None, ids: list[int] | tuple) -> float | None:
    """The mean bilinear terrain height (world units) under the objects
    ``ids``; None without a selection (Pick from selection, X1)."""
    if document is None or document.heights is None:
        return None
    wanted = set(ids or ())
    xy = [o.position[:2] for o in document.objects if o.objectid in wanted]
    if not xy:
        return None
    from ..terrain import sample_heights
    world = document.heights.astype(np.float32) * document.height_scale
    points = np.asarray(xy, dtype=np.float64)
    return float(np.mean(sample_heights(world, points[:, 0], points[:, 1])))


def water_table_raw(controller: HeightController) -> float | None:
    """The water table in raw height units, None when unreadable."""
    doc = controller.map_document
    if doc is None or doc.heights is None:
        return None
    try:
        value = controller.hub.water.record_value("table_height")
    except Exception:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        return None
    return float(value) / float(doc.height_scale)


def _lower_water(controller: HeightController) -> Applicability:
    if not (_terrain(controller) and controller.hub.tool() in ("Lower", "Raise")):
        return Applicability.when(False, "Used by Lower")
    return Applicability.when(water_table_raw(controller) is not None, NO_WATER_TABLE)


def _round_scope_choices(controller: HeightController) -> tuple[Choice, Choice]:
    from .schema import Choice
    pending = controller.pending_plateau() is not None
    return (Choice("Whole map", "Whole map"),
            Choice("Plateau polygon", "Plateau polygon", pending, "" if pending else
                   "Draw a Plateau with at least three corners first"))


def _round_available(controller: HeightController) -> Applicability:
    return Applicability.when(controller.height_map_available(), "Open an editable land map")


# Brush mask filters (X1): one filter set per tool family, shared by the
# family's tools (and, for height, by Ramp, Plateau and Round heights).
MASK_SHARED = {"height": "the height brushes, Ramp, Plateau, Stamp and Round heights",
               "texture": "Paint texture and its Fill", "passability": "Paint passability"}


def _mask_tools(family: str) -> tuple[str, ...]:
    return (*FAMILIES[family], *(("Ramp", "Plateau", STAMP_TOOL) if family == "height" else ()))


def _for_mask(family: str) -> Callable[..., Any]:
    tools = _mask_tools(family)
    return lambda c: Applicability.when(_terrain(c) and c.hub.tool() in tools,
                                        f"Used by {MASK_SHARED[family]}")


def _mask_draw(family: str) -> Callable[..., Any]:
    tools = _mask_tools(family)

    def state(c: HeightController | PassabilityController | TextureController) -> Applicability:
        doc = c.map_document
        if (not getattr(doc, "editable", False) or getattr(doc, "kind", None) != "land"
                or getattr(doc, "heights", None) is None):
            return Applicability.when(False, "Open an editable land map")
        return Applicability.when(c.hub.tool() in tools, f"Used by {MASK_SHARED[family]}")
    return state


def _mask_clear(family: str) -> Callable[..., Any]:
    draw = _mask_draw(family)

    def state(c: HeightController | PassabilityController | TextureController) -> Applicability:
        applies = draw(c)
        if not applies.enabled:
            return applies
        return Applicability.when(bool(c.get("mask_polygon")), "No mask polygon is set")
    return state


def _mask_polygon(c: HeightController | PassabilityController | TextureController, value: tuple) -> str:
    from ..masking import polygon_valid
    if isinstance(value, tuple) and (not value or polygon_valid(value)):
        return ""
    return "Expected three or more distinct corners, or none"


def mask_commands(family: str) -> tuple[Command, Command]:
    """The family's mask polygon commands (row 1.7): Draw enters the polygon
    gesture (corners or a Shift+drag lasso, Enter stores it, Esc cancels)
    and Clear removes it."""
    return (
        Command(f"{family}.mask_polygon_draw", "Draw mask polygon", "mask_polygon_draw",
                availability=_mask_draw(family),
                tooltip="Click corners or Shift+drag a lasso, then Enter: the brush changes only vertices "
                        "inside it (outside with Invert); Esc cancels"),
        Command(f"{family}.mask_polygon_clear", "Clear mask polygon", "mask_polygon_clear",
                availability=_mask_clear(family),
                tooltip="Remove the mask polygon"),
    )


MASK_HEIGHT_RANGE = (-100000.0, 100000.0)      # both shells' editors and the validation
MASK_SLOPE_LIMIT_DEGREES = 90.0


def _mask_height(c: HeightController | PassabilityController | TextureController, value: float | None) -> str:
    if value is None or (isinstance(value, (int, float)) and abs(value) <= 100000):
        return ""
    return "Expected a world height, or off"


def _int_set(c: HeightController | PassabilityController | TextureController, value: frozenset | frozenset[int]) -> str:
    if isinstance(value, frozenset) and all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        return ""
    return "Expected a set of values"


def _zone_choices(controller: HeightController | PassabilityController | TextureController) -> tuple:
    doc = controller.map_document
    zones = getattr(doc, "zones", None) or ()
    return tuple((index, f"{index}: {zone.name or 'Zone'}") for index, zone in enumerate(zones))


def mask_settings(family: str) -> tuple[Setting, ...]:
    """The family's mask filters (group "Mask"): height and slope ranges,
    slots, codes, zones and Invert. Empty sets mean any value."""
    applies, shared = _for_mask(family), MASK_SHARED[family]
    tip = f" (shared by {shared})"
    return (
        Setting("mask_height_min", float, None, "Height at least", "Mask", 40, editor_id="optional_number",
                range=MASK_HEIGHT_RANGE, applicability=applies, validation=_mask_height,
                tooltip="Change only vertices at least this high, in world units" + tip),
        Setting("mask_height_max", float, None, "Height at most", "Mask", 41, editor_id="optional_number",
                range=MASK_HEIGHT_RANGE, applicability=applies, validation=_mask_height,
                tooltip="Change only vertices at most this high, in world units" + tip),
        Setting("mask_slope_min", float, 0.0, "Slope at least", "Mask", 42,
                range=(0.0, MASK_SLOPE_LIMIT_DEGREES), decimals=1,
                applicability=applies, commit_policy=CommitPolicy.EDITING_FINISHED,
                presentation=ANGLE_PRESENTATION,
                tooltip="Degrees from the editor's terrain normal (0 = off)" + tip),
        Setting("mask_slope_max", float, MASK_SLOPE_LIMIT_DEGREES, "Slope at most", "Mask", 43,
                range=(0.0, MASK_SLOPE_LIMIT_DEGREES), decimals=1,
                applicability=applies, commit_policy=CommitPolicy.EDITING_FINISHED,
                presentation=ANGLE_PRESENTATION,
                tooltip="Degrees from the editor's terrain normal (90 = off)" + tip),
        Setting("mask_slots", object, frozenset(), "Texture slots", "Mask", 44, editor_id="choice_set",
                choices=_slot_choices, applicability=applies, validation=_int_set,
                tooltip="Change only vertices painted with these slots (none ticked = any)" + tip),
        Setting("mask_codes", object, frozenset(), "Passability", "Mask", 45, editor_id="passability_codes",
                applicability=applies, validation=_int_set,
                tooltip="Change only vertices with these passability codes (none ticked = any)" + tip),
        Setting("mask_zones", object, frozenset(), "AI zones", "Mask", 46, editor_id="choice_set",
                choices=_zone_choices, applicability=applies, validation=_int_set,
                tooltip="Change only vertices in these AI zones (none ticked = any)" + tip),
        Setting("mask_polygon", object, (), "Mask polygon", "Mask", 47, editor_id="mask_polygon",
                applicability=applies, validation=_mask_polygon,
                tooltip="Change only vertices inside this polygon (Draw mask polygon; none = anywhere)" + tip),
        Setting("mask_invert", bool, False, "Invert mask", "Mask", 48, applicability=applies,
                tooltip="Change only the vertices the mask refuses" + tip),
    )


# Named brush presets (X8, M8 Decision 1): one session setting per family that
# applies the chosen preset; its group is built once the family has one.
PRESETS_HIDDEN = "Save a brush preset first: Tools > Brush presets > Save brush preset..."


def _for_preset(family: str) -> Callable[..., Any]:
    def state(c: HeightController | PassabilityController | TextureController) -> Applicability:
        presets = getattr(c.hub, "presets", None)
        if presets is None or not presets.names(family):
            return Applicability(Visibility.HIDDEN, PRESETS_HIDDEN)
        return Applicability.when(_terrain(c) and c.hub.tool() in FAMILIES[family],
                                  f"Used by the {family} tools")
    return state


def preset_setting(family: str) -> Setting:
    """The family's ``preset`` setting (group "Presets"): choosing a name
    applies that preset; it keeps showing the last applied name."""
    return Setting("preset", str, "", "Preset", "Presets", 39, state_source=StateSource.SESSION,
                   choices=lambda c: c.hub.presets.names(family) if getattr(c.hub, "presets", None) else (),
                   applicability=_for_preset(family),
                   tooltip="Apply a saved brush preset: shape, size, strength, falloff and filters "
                           "(Tools > Brush presets saves and deletes them)")


def _slot_choices(controller) -> tuple:
    doc = controller.map_document
    if doc is None:
        return ()
    maximum = kernel.layer_index_max()
    return tuple((slot, f"{slot}: {name}") for slot, name in enumerate(doc.layer_names)
                 if name and slot <= maximum)


class TerrainController(ToolController):
    """Shared by the terrain tools: refresh when the active tool changes."""

    _mask_document = None       # a weak reference to the map the mask polygon was drawn on (row 1.7)

    @property
    def mask_document(self) -> MapDocument | None:
        ref = self._mask_document
        return ref() if ref is not None else None

    @mask_document.setter
    def mask_document(self, document: MapDocument | None) -> None:
        import weakref
        self._mask_document = None if document is None else weakref.ref(document)

    def attached(self) -> None:
        self.hub.session_controller.changed.connect(self._session_changed)
        if "mask_polygon" in self._settings:
            self.session.document_replaced.connect(self._mask_document_replaced)
        presets = getattr(self.hub, "presets", None)
        if presets is not None and "preset" in self._settings:
            presets.library_changed.connect(self._presets_changed)

    def _presets_changed(self) -> None:
        self.changed.emit("presets")
        self.request_refresh()

    def get(self, name: str) -> object:
        if name == "passability_code":
            return self.hub.passability.get("code")
        return super().get(name)

    def set(self, name: str, value: object, *, force: bool = False) -> bool:
        if name == "passability_code":
            accepted: bool = self.hub.passability.set("code", value, force=force)
            self.changed.emit(name)
            return accepted
        # Original styles choose their matching height operation and reveal code painting.
        if name == "original_style" and value != TED_EDIT_STYLE:
            if value == PASSABILITY_STYLE:
                self.hub.view.set("passability_visible", True)
            if self.id == "height":
                self.hub.session_controller.set("tool", "Set height" if value == LEVELING_STYLE else "Raise")
        if name == "preset" and value:
            if not self.apply_preset(value):
                super().set("preset", self.get("preset"), force=True)    # the combo goes back
                return False
            return super().set("preset", value, force=True)
        return super().set(name, value, force=force)

    # -- Alt keys (X8, P8-D10) -------------------------------------------------

    PICK_PLANE = ""             # the document plane a pick reads
    PICK_ERROR = ""             # its errors key

    def pick(self, x: float, y: float) -> bool:
        """Alt+click: read this family's value at world (x, y) into its
        setting. Refuses, naming why and changing nothing, off the terrain,
        on a space map, on an unreadable plane or for a value it cannot use."""
        import math
        doc = self.map_document
        if doc is None or doc.kind != "land" or doc.heights is None:
            self.report("warning", "Picking a value needs an open land map")
            return False
        rows, cols = doc.heights.shape
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x <= (cols - 1) * 20 and 0 <= y <= (rows - 1) * 20):
            self.report("warning", "Point at the terrain")
            return False
        plane = getattr(doc, self.PICK_PLANE, None)
        if self.PICK_ERROR in (doc.errors or {}) or plane is None:
            self.report("warning", f"The {self.PICK_ERROR} plane is unreadable")
            return False
        return self._pick_at(doc, x, y)

    def _pick_at(self, doc, x: float, y: float) -> None:
        raise NotImplementedError

    def _picked(self, name: str, value: float, text: str) -> bool:
        """Set the picked value when its setting accepts it."""
        setting = self.setting(name)
        error = setting.check(self, value)
        if error:
            self.report("warning", f"{setting.label} {value}: {error}")
            return False
        super().set(name, value)
        self.report("info", text)
        return True

    @staticmethod
    def _vertex(doc: MapDocument, x: float, y: float) -> tuple[int, int]:
        rows, cols = doc.heights.shape
        return min(rows - 1, max(0, int(round(y / 20)))), min(cols - 1, max(0, int(round(x / 20))))

    def wheel_adjust(self, notches: int, size: bool) -> bool:
        """Alt+wheel (strength) or Alt+Shift+wheel (size) by whole notches,
        1.25 per notch; never a document change."""
        if not notches:
            return False
        if size:
            return bool(self.scale_radius(WHEEL_FACTOR ** notches))
        if "strength" not in self._settings:
            from time import monotonic
            now = monotonic()
            if now - getattr(self, "_no_strength_at", -NO_STRENGTH_REPEAT_S) >= NO_STRENGTH_REPEAT_S:
                self.report("info", f"{self.legacy_tools[0]} has no strength")
            self._no_strength_at = now
            return False
        setting = self.setting("strength")
        value = float(self.get("strength"))
        value = 0.1 if value == 0 and notches > 0 else value * WHEEL_FACTOR ** notches
        low, high = setting.bounds(self)
        value = min(high, max(low, round(value, setting.decimals if setting.decimals is not None else 3)))
        return self.set("strength", value)

    def apply_preset(self, name: str) -> bool:
        """Apply the family's preset ``name`` from the library as last read.
        Every value is checked first: one refusal refuses the whole preset
        and no setting changes. Keys of a newer build are not applied."""
        from .. import brush_presets
        family = self.id                 # the family controllers' ids are their family names
        library = self.hub.presets.known_library()
        preset = library.get(family, name)
        if preset is None:
            self.report("warning", f"No brush preset named {name}")
            return False
        try:
            values = brush_presets.decode(preset)
        except (ValueError, TypeError):
            self.report("warning", f"Brush preset {name} could not be read")
            return False
        codes = getattr(self.hub.passability, "codes", {})
        for key, value in values.items():
            setting = self.setting(key)
            error = setting.check(self, value)
            if not error and setting.type is bool and not isinstance(value, bool):
                error = "Expected on or off"
            if not error and setting.type in (int, float) and isinstance(value, bool):
                error = f"Expected {setting.type.__name__}"
            if not error and setting.type is str and not isinstance(value, str):
                error = "Expected text"
            if not error and setting.choices is not None and not any(value == c.value for c in self.choices(key)):
                error = "Not one of the choices"
            if not error and key == "mask_codes":
                unknown = sorted(code for code in value if code not in codes)
                if unknown:
                    error = f"Code 0x{unknown[0]:X} is not a known passability code"
            if error:
                self.report("warning", f"Brush preset {name} was not applied: {setting.label} {value!r}: {error}")
                return False
        for key, value in values.items():
            if self.get(key) != self.setting(key).coerce(value):
                super().set(key, value)
        unknown = brush_presets.unknown_keys(preset)
        if unknown:
            self.report("info", f"Applied brush preset {name}; {len(unknown)} settings of a newer TED-Edit "
                                f"were kept but not applied")
        else:
            self.report("info", f"Applied brush preset {name}")
        return True

    def _session_changed(self, name: str) -> None:
        if name == "tool":
            self.request_refresh()

    def terrain_editable(self) -> bool:
        doc = self.map_document
        return doc is not None and doc.editable

    def brush(self) -> Brush:
        style: str = self.get("original_style") if "original_style" in self._settings else TED_EDIT_STYLE
        return Brush(self.get("shape") if style == TED_EDIT_STYLE else "circle", self.get("radius"),
                     self.get("strength") if "strength" in self._settings else 1,
                     self.get("falloff") if style == TED_EDIT_STYLE and "falloff" in self._settings else "constant",
                     original_style=style)

    def scale_radius(self, factor: float) -> bool:
        low, high = self.setting("radius").bounds(self)
        return self.set("radius", min(high, max(low, round(self.get("radius") * factor, 2))))

    def filters(self) -> Filters:
        """The family's mask filters as ``scatter.Filters`` (X1)."""
        if "mask_invert" not in self._settings:
            return masking.MASK_OFF
        slope_max = self.get("mask_slope_max")
        return masking.Filters(
            max_slope=0.0 if slope_max >= MASK_SLOPE_LIMIT_DEGREES else float(slope_max),
            slope_min=float(self.get("mask_slope_min")),
            height_min=self.get("mask_height_min"), height_max=self.get("mask_height_max"),
            codes=frozenset(self.get("mask_codes")) or None, slots=frozenset(self.get("mask_slots")) or None,
            zones=frozenset(self.get("mask_zones")) or None, skip_occupied=False,
            invert=bool(self.get("mask_invert")), polygon=tuple(self.get("mask_polygon")) or None)

    def active_mask_constraint_count(self) -> int:
        filters: masking.Filters = self.filters()
        # Invert changes how the mask combines the configured restrictions.
        return sum((filters.height_min is not None, filters.height_max is not None,
                    filters.slope_min > 0, filters.max_slope > 0, bool(filters.slots),
                    bool(filters.codes), bool(filters.zones), bool(filters.polygon)))

    # -- the mask polygon (row 1.7) --------------------------------------------

    def mask_polygon_draw(self) -> bool:
        """Start drawing this family's mask polygon (the Protect gesture)."""
        if "mask_polygon" not in self._settings:
            return False
        return self.hub.shape.begin_mask(self.id)

    def _mask_document_replaced(self, kind: str,
                                document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        """Another map: the polygon's world corners belong to the old one.
        The other mask filters are values, not places, and stay."""
        if kind != "map" or document is self.mask_document:
            return
        self.mask_document = None
        if self.get("mask_polygon"):
            self.set("mask_polygon", ())

    def mask_polygon_clear(self) -> bool:
        if "mask_polygon" not in self._settings or not self.get("mask_polygon"):
            return False
        changed = self.set("mask_polygon", ())
        if changed:
            self.report("info", f"{self.title} mask polygon cleared")
        return changed


class HeightController(TerrainController):
    id = "height"
    title = "Height"
    attribute = "height"
    rail = "Height"
    legacy_tools = HEIGHT_TOOLS

    SETTINGS = (
        Setting("operation", str, "Raise", "Operation", "Brush", -1,
                choices=tuple((t, t) for t in (*HEIGHT_TOOLS, *SHAPE_TOOLS)),
                editor_id="segmented", applicability=_brush_control, surface="bar"),
        Setting("original_style", str, TED_EDIT_STYLE, "Brush Style", "Brush", -2,
                choices=original_brushes.STYLE_CHOICES, applicability=_brush_control),
        Setting("cadence", str, "Spaced", "Cadence", "Brush", 7,
                choices=(("Spaced", "Spaced stamps"), ("Original", "Original editor")), applicability=_brush_control),
        Setting("passability_code", int, None, "Terrain Passability", "Brush", 9,
                choices=lambda c: c.hub.passability.choices("code"),
                applicability=lambda c: Applicability.when(uses_original_passability(c.hub), "Select Passability Code Brush")),
        Setting("water_table_height", float, None, "Water Table Height", "Water Settings", 10,
                state_source=StateSource.RECORDS, commit_policy=CommitPolicy.EDITING_FINISHED,
                range=(-2e40, 2e40), decimals=3, applicability=_height_water_table,
                presentation=WORLD_POSITION_PRESENTATION),
        Setting("smooth_weight", float, 1.0, "Smooth Weight", "Brush", 8,
                range=SMOOTH_WEIGHT_RANGE_RATIO, decimals=2,
                applicability=_brush_control, presentation=SMOOTH_WEIGHT_PRESENTATION),
        Setting("shape", str, "circle", "Shape", "Brush", 0, choices=(("circle", "circle"), ("square", "square")),
                applicability=_brush_control),
        Setting("radius", float, 100.0, "Radius", "Brush", 1, range=(1.0, 100000.0), decimals=2,
                applicability=_brush_control, presentation=NumericPresentation(
                    display_decimals=2, step=1, slider_range=RADIUS_WORKING_RANGE_WORLD, unit="world units")),
        Setting("strength", float, 1.0, "Strength", "Brush", 2, range=(0.0, 1000000.0), decimals=3,
                applicability=_brush_control, presentation=NumericPresentation(
                    step=STRENGTH_STEP, slider_range=STRENGTH_WORKING_RANGE)),
        Setting("falloff", str, "smooth", "Falloff", "Brush", 3,
                choices=tuple((name, name) for name in ("smooth", "linear", "constant", "spherical")),
                applicability=_brush_control),
        Setting("target", float, 0.0, "Target height", "Brush", 4, range=(-100000.0, 100000.0), decimals=3,
                applicability=_for_tool("Set height"), presentation=WORLD_POSITION_PRESENTATION),
        Setting("seed", int, 0, "Noise seed", "Brush", 5, range=(-2147483647, 2147483647),
                applicability=_for_tool("Noise")),
        Setting("build_up", bool, False, "Build up while held", "Brush", 6, applicability=_brush_control),
        # Terrace (X1): levels every step world units, seeded jitter, a sloped corner.
        Setting("terrace_step", float, 50.0, "Terrace step", "Terrace", 20, range=(1.0, 10000.0), decimals=1,
                applicability=_for_tool("Terrace"), commit_policy=CommitPolicy.EDITING_FINISHED,
                tooltip="World units between terrace levels"),
        Setting("terrace_jitter", float, 0.0, "Jitter", "Terrace", 21, range=(0.0, 1.0), decimals=2,
                applicability=_for_tool("Terrace"), commit_policy=CommitPolicy.EDITING_FINISHED,
                presentation=PERCENT_RATIO_PRESENTATION,
                tooltip="Moves each level by up to half this fraction of a step (seeded; 0 = even levels)"),
        Setting("terrace_corner", float, 0.0, "Corner", "Terrace", 22, range=(0.0, 1.0), decimals=2,
                applicability=_for_tool("Terrace"), commit_policy=CommitPolicy.EDITING_FINISHED,
                presentation=PERCENT_RATIO_PRESENTATION,
                tooltip="0 = sharp steps; toward 1 the outer part of each step slopes back to the terrain"),
        Setting("terrace_seed", int, 1, "Terrace seed", "Terrace", 23, range=(0, 2**31 - 1),
                applicability=_for_tool("Terrace"), commit_policy=CommitPolicy.EDITING_FINISHED,
                tooltip="The seed of the levels' jitter; one seed gives the same levels to every stroke"),
        # Small items (X1).
        Setting("flatten_source", str, "Press point", "Flatten to", "Brush", 24,
                choices=(("Press point", "Press point"), ("Pick from selection", "Pick from selection")),
                applicability=_for_tool("Flatten"),
                tooltip="Press point: the height under the first stamp; Pick from selection: the mean "
                        "ground height under the selected objects"),
        Setting("lower_water", bool, False, "Stop at the water table", "Brush", 25,
                applicability=_lower_water,
                tooltip="Lower stops at the water table, and the vertices it brings there get the Water "
                        "passability code (an explicit passability write)"),
        Setting("round_step", float, 10.0, "Round to", "Round heights", 26, range=(0.5, 1000.0), decimals=1,
                applicability=_round_available, commit_policy=CommitPolicy.EDITING_FINISHED,
                tooltip="Round heights to a grid of this many world units"),
        Setting("round_scope", str, "Whole map", "Round", "Round heights", 27, choices=_round_scope_choices,
                applicability=_round_available,
                tooltip="The whole map, or the vertices inside the pending Plateau polygon"),
        # The brush image (X7): session-only, hidden until an image is loaded.
        Setting("tip_enabled", bool, False, "Use brush image", "Brush image", 28,
                state_source=StateSource.SESSION, applicability=_tip_control,
                tooltip="Stamp the loaded greyscale image instead of the brush shape and falloff: "
                        "scaled by the radius, turned by the angle, times the strength"),
        Setting("tip_angle", float, 0.0, "Image angle", "Brush image", 29, range=(-360.0, 360.0), decimals=1,
                state_source=StateSource.SESSION, applicability=_tip_control,
                presentation=ANGLE_PRESENTATION,
                tooltip="Turns the brush image counter-clockwise, in degrees"),
        Setting("tip_once", bool, False, "One stamp per click", "Brush image", 30,
                state_source=StateSource.SESSION, applicability=_tip_control,
                tooltip="A click stamps the image once: no stamps while dragging or holding (the image stamp)"),
        Setting("height_min", float, 0.0, "Min", "Height Map", 6, range=_height_bounds, decimals=3,
                applicability=_height_map, commit_policy=CommitPolicy.EDITING_FINISHED,
                presentation=HEIGHT_MAP_RANGE_PRESENTATION),
        Setting("height_max", float, 0.0, "Max", "Height Map", 7, range=_height_bounds, decimals=3,
                applicability=_height_map, commit_policy=CommitPolicy.EDITING_FINISHED,
                presentation=HEIGHT_MAP_RANGE_PRESENTATION),
        *mask_settings("height"),
        preset_setting("height"),
    )
    SETTINGS = tuple(replace(s, surface="bar") if s.name in BRUSH_SETTINGS else s for s in SETTINGS)
    COMMANDS = (
        Command("height.load_png", "Load...", "load_png", parameters=(Parameter("path", str, "PNG file"),),
                availability=_height_map, legacy_alias="Load height map"),
        Command("height.recompute", "Recompute", "recompute", availability=_height_map,
                legacy_alias="Recompute height map"),
        Command("height.export_png", "Export PNG...", "export_png", parameters=(Parameter("path", str, "PNG file"),),
                availability=_height_map, legacy_alias="Export height map"),
        Command("height.round", "Round heights...", "round_heights", availability=_round_available,
                tooltip="Round heights to the Round to grid, with the height mask (asks with a count first)"),
        Command("height.load_tip", "Brush image...", "load_tip", target_document="none",
                tooltip="Load a greyscale PNG as the height brushes' image (for this session)"),
        Command("height.terrace_reroll", "Re-roll", "terrace_reroll", availability=_for_tool("Terrace"),
                tooltip="A new Terrace seed (new jittered levels)"),
        *mask_commands("height"),
        Command("brush.smaller", "Smaller brush", "smaller", target_document="none", shortcut=("[",),
                scope="viewport"),
        Command("brush.larger", "Larger brush", "larger", target_document="none", shortcut=("]",),
                scope="viewport"),
    )

    def configure(self, document: MapDocument | None) -> None:
        changed_document = not self._has_configuration or document is not self.map_document
        super().configure(document)
        if changed_document:
            self.refresh_range()

    def brush(self) -> Brush:
        tip = self.tip if self.tip_active() else None
        style: str = self.get("original_style")
        return Brush(self.get("shape") if style == TED_EDIT_STYLE else "circle", self.get("radius"), self.get("strength"),
                     self.get("falloff") if style == TED_EDIT_STYLE else "linear",
                     tip=tip if style == TED_EDIT_STYLE else None,
                     tip_angle=float(self.get("tip_angle")) if tip is not None else 0.0, original_style=style)

    def scale_radius(self, factor: float) -> bool:
        low, high = self.setting("radius").bounds(self)
        return self.set("radius", min(high, max(low, round(self.get("radius") * factor, 2))))

    PICK_PLANE, PICK_ERROR = "heights", "height"

    def _pick_at(self, doc: MapDocument, x: float, y: float) -> bool:
        from ..terrain import sample_height
        height = float(sample_height(doc.heights, x, y)) * doc.height_scale
        return self._picked("target", round(height, 3), f"Target height {height:.2f} (Set height uses it)")

    # -- the brush image (X7) ---------------------------------------------

    tip = None          # the loaded BrushTip, for this session

    def tip_active(self) -> bool:
        return self.tip is not None and bool(self.get("tip_enabled"))

    def load_tip(self, path=None) -> bool:
        """Read a greyscale PNG as the brush image on a worker (decoded and
        normalised there, never at a press); the latest load applies."""
        transfer = self.hub.transfer
        if not path:
            path = self.prompts.choose_open("Brush image", "", "PNG images (*.png)")
        if not path:
            return False
        transfer._start("tip", "read", partial(_read_tip, Path(path)), handler=self._tip_delivered,
                        document=None, inputs=None)
        return True

    def _tip_delivered(self, result, request) -> bool:
        if not self.hub.transfer._fresh(request, "tip"):
            return False
        if isinstance(result, Exception):
            self.report("error", f"Brush image: {kernel.error_message(result)}")
            return False
        self.tip = result
        self.set("tip_enabled", True, force=True)
        self.changed.emit("tip")
        self.request_refresh()
        rows, cols = result.values.shape
        self.report("info", f"Brush image {result.name} loaded ({cols} × {rows}) for the height brushes")
        return True

    def pending_plateau(self) -> tuple[tuple[float, float], ...] | None:
        """The pending Plateau polygon (at least three distinct corners), else
        None. The shape's own tool decides: a mask polygon drawn under the
        Plateau tool (row 1.7) is never a Plateau."""
        shape = getattr(self.hub, "shape", None)
        if shape is None or shape.tool() != "Plateau" or len(set(shape.points)) < 3:
            return None
        return tuple(shape.points)

    def round_heights(self) -> bool:
        """Round heights (X1): to a grid of ``round_step`` world units over
        the whole map or the pending Plateau polygon, times the height mask
        and the protect regions; confirms with the count; one undo entry."""
        from .. import masking, shaping
        doc = self.map_document
        if doc is None or not doc.editable or doc.heights is None:
            self.report("warning", "Open an editable land map")
            return False
        self.hub.end_stroke()
        height, width = doc.heights.shape
        rows, cols = slice(0, height), slice(0, width)
        weight = np.ones((height, width), dtype=np.float32)
        if self.get("round_scope") == "Plateau polygon":
            polygon = self.pending_plateau()
            if polygon is None:
                self.report("warning", "Round heights: draw a Plateau with at least three corners first")
                return False
            x, y = shaping._grid(rows, cols)
            weight = shaping.inside_polygon(shaping._distinct(polygon), x, y).astype(np.float32)
        window = masking.apply_to_window(doc, shaping.Window(rows, cols, weight, np.zeros(weight.shape)),
                                         self.filters())
        step = float(self.get("round_step"))
        old = doc.heights
        rounded = shaping.round_heights(old, step, doc.height_scale)
        new = np.where(window.weight > 0, rounded, old).astype(np.int16)
        count = int(np.count_nonzero(new != old))
        if not count:
            self.report("info", f"Round heights: every vertex is already on a {step:g}-unit grid")
            return False
        if not self.prompts.confirm("Round heights",
                                    f"Round {count} vertices to a {step:g}-unit grid? This can be undone."):
            return False
        offsets = doc.ground_offsets()
        try:
            self.hub.pending_window = ((rows, cols), "heights")
            doc.apply_shape(rows, cols, new, label="Round heights", offsets=offsets)
        except Exception as exc:
            self.report("error", f"Round heights refused: {kernel.error_message(exc)}")
            return False
        finally:
            self.hub.pending_window = None
        self.report("info", f"Rounded {count} vertices to a {step:g}-unit grid")
        return True

    def terrace_reroll(self):
        from .spline_tool import reroll
        return self.set("terrace_seed", reroll(self.get("terrace_seed")))

    def terrace_levels(self, document):
        """The levels for this press: from ``rng_for(terrace_seed, 0)``, so
        every stroke with one seed shares them."""
        from ..seeded import rng_for
        step = float(self.get("terrace_step"))
        return brushes.terrace_levels(step, float(self.get("terrace_jitter")),
                                      rng_for(self.get("terrace_seed"), 0), document.height_scale)

    def smaller(self) -> bool:
        controller = self.hub.by_id(family_of(self.hub.tool()) or "height")
        return controller.scale_radius(1 / 1.25) if controller else False

    def larger(self) -> bool:
        controller = self.hub.by_id(family_of(self.hub.tool()) or "height")
        return controller.scale_radius(1.25) if controller else False

    def _session_changed(self, name: str) -> None:
        if name == "tool" and self.hub.tool() in (*HEIGHT_TOOLS, *SHAPE_TOOLS):
            super().set("operation", self.hub.tool())
        super()._session_changed(name)

    def record_value(self, name: str) -> float | None:
        return self.hub.water.record_value("table_height")

    def field_for(self, name: str) -> str:
        return "terrain.water_table_height"

    def commit_record(self, name: str, value: float) -> bool:
        return self.apply_record_field(self.map_document, self.field_for(name), value)

    def apply_record_field(self, document: MapDocument | None, name: str, value: float) -> bool:
        if document is None or self.hub.water.record_value("table_height") is None:
            return False
        return document.set_field(name, None, value,
            original_bounds=HEIGHT_PAGE_WATER_TABLE_BOUNDS)

    def set(self, name: str, value: object, *, force: bool = False) -> bool:
        if name == "operation" and value in (*HEIGHT_TOOLS, *SHAPE_TOOLS) and self.hub.tool() != value:
            return self.hub.session_controller.set("tool", value, force=force)
        return super().set(name, value, force=force)

    def normalize_edit(self, name: str, value: object) -> object:
        if name == "height_min":
            return min(float(value), self.get("height_max"))
        if name == "height_max":
            return max(float(value), self.get("height_min"))
        return value

    def height_map_available(self) -> bool:
        doc = self.map_document
        return bool(doc is not None and doc.editable and doc.kind == "land" and doc.history.stroke is None)

    def refresh_range(self) -> None:
        """Re-read Min/Max on actual document replacement or edit, never shell sync."""
        doc = self.map_document
        values = (0.0, 0.0)
        if doc is not None and doc.editable and doc.kind == "land":
            try:
                low, high = doc.height_reference_range
            except Exception as exc:
                self.report("error", kernel.error_message(exc))
                return
            values = (round(float(low), 3), round(float(high), 3))
        self._values["height_min"], self._values["height_max"] = values
        # Always announce: the range depends on the document even when the values repeat.
        self.changed.emit("height_min")
        self.changed.emit("height_max")

    def load_png(self, path: str) -> bool:
        doc = self.map_document
        try:
            red = read_height_png(path)
            h, w = red.shape
            if min(h, w) < 2:
                raise kernel.WriteRefusal("invalid-image", "Height maps require at least 2 rows and columns")
            if (w, h) != (doc.width, doc.height) and not self.prompts.confirm(
                    "Resize map", f"The image is {w} × {h}; the map is {doc.width} × {doc.height}. Resize the map to the image?"):
                return False
            confirm = protection_confirm(self.prompts, "Load height map", (w, h) != (doc.width, doc.height))
            changed, resized = doc.load_height_map(red, self.get("height_min"), self.get("height_max"),
                                                   confirm=confirm)
        except Exception as exc:
            self.report("error", kernel.error_message(exc))
            return False
        if confirm.declined:
            self.report("info", confirm.message)
            return False
        if resized:
            self.report("info", f"Height map loaded; map resized to {doc.width} x {doc.height} vertices "
                                "to fit the image; passability reset to Steep")
        else:
            self.report("info", "Height map loaded" if changed else "Height map unchanged")
        return changed

    def recompute(self) -> bool:
        confirm = protection_confirm(self.prompts, "Recompute height map")
        try:
            changed = self.map_document.recompute_height_map(
                self.get("height_min"), self.get("height_max"), confirm=confirm)
        except Exception as exc:
            self.report("error", kernel.error_message(exc))
            return False
        if confirm.declined:
            self.report("info", confirm.message)
            return False
        self.report("info", "Height map recomputed" if changed else "Height map unchanged")
        return changed

    def export_png(self, path: str) -> bool:
        doc = self.map_document
        try:
            low, high = map(np.float32, doc.height_reference_range)
            span: np.float32 = np.float32(high-low)
            heights: np.ndarray = doc.heights.astype(np.float32) * np.float32(doc.height_scale)
            grey_max = np.float32(255)
            grey: np.ndarray = (np.zeros_like(heights) if span == 0 else
                                np.trunc(((heights-low) / span) * grey_max))
            write_height_png(path, np.flipud(grey.astype(np.int64) & int(grey_max)).astype(np.uint8))
        except Exception as exc:
            self.report("error", kernel.error_message(exc))
            return False
        self.report("info", f"Height map exported: {path}")
        return True


def _slots_available(controller: TextureController) -> Applicability:
    doc = controller.map_document
    usable = (doc is not None and getattr(doc, "editable", False) and getattr(doc, "kind", None) == "land"
              and getattr(doc, "layers", None) is not None)
    return Applicability.when(usable, "Open an editable land map with texture layers")


def _used_or_named_choices(controller: TextureController) -> tuple:
    """Named slots, and used ones without a name (Replace's From)."""
    doc = controller.map_document
    if doc is None or getattr(doc, "layers", None) is None:
        return ()
    counts = controller.usage()
    names = doc.layer_names
    maximum = kernel.layer_index_max()
    return tuple((slot, f"{slot}: {names[slot]}" if slot < len(names) and names[slot] else f"{slot}: (unnamed)")
                 for slot in range(maximum + 1)
                 if (slot < len(names) and names[slot]) or counts[slot])


NO_POLYGON = "Draw a polygon with Paint texture's Polygon mode first"


def _scope_choices(controller: TextureController) -> tuple[Choice, Choice]:
    polygon = controller.pending_polygon() is not None
    return (Choice("Whole map", "Whole map"), Choice("Polygon", "Polygon", polygon, "" if polygon else NO_POLYGON))


class TextureController(TerrainController):
    id = "texture"
    title = "Texture"
    attribute = "texture"
    rail = "Texture"
    legacy_tools = ("Paint texture",)
    SETTINGS = (
        Setting("mode", str, "Draw", "Mode", "Brush", -1,
                choices=tuple((v, v) for v in ("Draw", "Sample", "Fill", "Polygon")),
                editor_id="segmented", applicability=_for_tool("Paint texture"), surface="bar", tooltip=POLYGON_TIP),
        *(replace(s, surface="bar", pane_order=0 if s.name == "original_style" else s.pane_order) for s in HeightController.SETTINGS
          if s.name in ("shape", "radius", "strength", "falloff", "original_style", "cadence", "passability_code")),
        Setting("slot", int, None, "Texture slot", "Brush", 6, editor_id="layer_swatches", choices=_slot_choices,
                applicability=_for_tool("Paint texture"), surface="bar"),
        Setting("layer_material", object, None, "Material settings", "Material Settings", 7,
                state_source=StateSource.RECORDS, editor_id="layer_material", applicability=_for_tool("Paint texture")),
        # Slot tools (X2), beside the slot materials.
        Setting("slot_from", int, None, "Replace slot", "Material Settings", 8, editor_id="layer_swatches",
                choices=_used_or_named_choices, applicability=_slots_available,
                tooltip="The slot whose cells Replace or Swap changes"),
        Setting("slot_to", int, None, "With slot", "Material Settings", 9, editor_id="layer_swatches",
                choices=_slot_choices, applicability=_slots_available,
                tooltip="The slot Replace paints, or Swap trades with"),
        Setting("slot_scope", str, "Whole map", "Where", "Material Settings", 10, choices=_scope_choices,
                applicability=_slots_available,
                tooltip="Everywhere, or inside the pending Paint texture polygon"),
        Setting("slot_usage", object, None, "Slot usage", "Material Settings", 11, state_source=StateSource.RECORDS,
                editor_id="slot_usage", applicability=_slots_available),
        *mask_settings("texture"),
        preset_setting("texture"),
    )
    COMMANDS = (
        Command("texture.replace_slot", "Replace slot", "replace_slot", availability=_slots_available,
                tooltip="Paint every cell of Replace slot with With slot"),
        Command("texture.swap_slots", "Swap slots", "swap_slots", availability=_slots_available,
                tooltip="Trade the cells of the two slots; their materials stay"),
        Command("texture.clear_unused", "Clear unused slots...", "clear_unused", availability=_slots_available,
                tooltip="Empty the names of the slots no cell uses, after a confirmation"),
        *mask_commands("texture"),
    )

    def attached(self) -> None:
        self._usage = None
        self._thumbnails = {}
        self.thumbnail_generation = 0
        self.changed.connect(self._material_slot_changed)

    # -- slot thumbnails (X2) --------------------------------------------------

    def set_thumbnails(self, names, images) -> None:
        """Store the pickers' thumbnails, each with the slot name it was
        loaded for, and let the pickers re-decorate."""
        self._thumbnails = {slot: (names[slot], image) for slot, image in images.items() if slot < len(names)}
        self.thumbnail_generation += 1
        self.request_refresh()

    def clear_thumbnails(self) -> None:
        """Forget every thumbnail (a game switch: the next install's textures
        may differ under the same names); the pickers show their swatches."""
        if self._thumbnails:
            self._thumbnails = {}
            self.thumbnail_generation += 1
            self.request_refresh()

    def thumbnail(self, slot: int):
        """The slot's thumbnail while its name is still the one it was loaded for."""
        stored = self._thumbnails.get(slot)
        doc = self.map_document
        if stored is None or doc is None or slot >= len(doc.layer_names) or doc.layer_names[slot] != stored[0]:
            return None
        return stored[1]

    def _material_slot_changed(self, name: str) -> None:
        if name == "slot":
            environment = self.hub.environment
            targets = dict(environment.get("targets") or {})
            targets["Layer materials"] = self.material_target()
            environment.set("targets", targets)

    def locked(self, slot: int | None) -> bool:
        if self.map_document is None or slot is None:
            return False
        return bool(fields.read_value(self.map_document, "terrain.layer_lock", {"slot": slot}))

    PICK_PLANE, PICK_ERROR = "layers", "texture"

    def _pick_at(self, doc: MapDocument, x: float, y: float) -> bool:
        slot = int(doc.layers[self._vertex(doc, x, y)])
        names = doc.layer_names or ()
        if slot >= len(names) or not names[slot]:
            self.report("warning", f"Slot {slot} has no name")
            return False
        text = f"Texture slot {slot}: {names[slot]}"
        if self.locked(slot):
            text += " (locked: painting it is refused)"
        return self._picked("slot", slot, text)

    def refuse_locked(self, slot: int) -> bool:
        if self.locked(slot):
            self.report("warning", f"Layer {slot} is locked")
            return True
        return False

    def sample(self, gx: float, gy: float) -> int | None:
        doc = self.map_document
        if doc is None or doc.layers is None or not (0 <= gx < doc.width and 0 <= gy < doc.height):
            self.report("warning", "Choose a terrain cell")
            return None
        slot = int(doc.layers[int(gy), int(gx)])
        self.set("slot", slot); self.set("mode", "Draw")
        return slot

    def fill(self, gx: float, gy: float) -> int:
        if self.refuse_locked(self.get("slot")):
            return 0
        self.hub.end_stroke()
        doc = self.map_document
        mode = self.hub.session_controller.mirror_mode()
        mirrored = ()
        if mode != "Off" and doc is not None and doc.width and doc.height:
            # Live mirror (W4): the click's vertex images seed the fill too.
            mirrored = tuple((round(mx / 20), round(my / 20)) for mx, my, _k in symmetry.images(
                mode, int(gx) * 20.0, int(gy) * 20.0, doc.width, doc.height))
        filters = self.filters()
        allowed = None
        if doc is not None and doc.layers is not None and masking.active(filters):
            allowed = masking.window_mask(doc, slice(0, doc.height), slice(0, doc.width), filters)
        try:
            return brushes.flood_fill_layer(doc, (gx, gy), self.get("slot"), mirrored=mirrored, allowed=allowed)
        except Exception as exc:
            self.report("error", kernel.error_message(exc))
            return 0

    def material_fields(self) -> tuple:
        return tuple(f for f in fields.list_fields(self.map_document) if f.group == "Layer materials") if self.map_document else ()

    def material_target(self) -> dict[str, int] | None:
        return {"slot": self.get("slot")} if self.get("slot") is not None else None

    def commit_material(self, name: str, value: str) -> bool:
        return self.hub.environment.commit_field(name, self.material_target(), value)

    def record_value(self, name: str):
        if name == "slot_usage":
            return self.usage_rows()
        return {f.name: fields.read_field(self.map_document, f.name, self.material_target()) for f in self.material_fields()}

    # -- slot tools (X2) -------------------------------------------------------

    def usage(self) -> np.ndarray:
        """Vertices per slot (256 counts), cached per document revision."""
        doc = self.map_document
        if doc is None or getattr(doc, "layers", None) is None:
            return np.zeros(256, np.int64)
        key = (id(doc), doc.revision)
        if self._usage is None or self._usage[0] != key:
            self._usage = (key, slot_tools.usage_counts(doc.layers))
        return self._usage[1]

    def usage_rows(self) -> tuple:
        """(slot, name, count) per named or used slot."""
        doc = self.map_document
        if doc is None or getattr(doc, "layers", None) is None:
            return ()
        counts, names = self.usage(), doc.layer_names
        return tuple((slot, names[slot] if slot < len(names) else "", int(counts[slot]))
                     for slot in range(kernel.layer_index_max() + 1)
                     if (slot < len(names) and names[slot]) or counts[slot])

    def pending_polygon(self) -> tuple[tuple[float, float], ...] | None:
        """The pending Fill texture polygon's corners, when it has three distinct ones."""
        shape = self.hub.shape
        if shape.tool() != "Fill texture" or shape.lasso:
            return None
        points = tuple(shape.points)
        return points if len(set(points)) >= 3 else None

    def _slot_region(self):
        """(region or None for the whole map, refusal reason)."""
        if self.get("slot_scope") != "Polygon":
            return None, ""
        doc = self.map_document
        window = self.hub.shape.fill_window(doc) if self.pending_polygon() is not None else None
        if window is None:
            return None, NO_POLYGON
        region = np.zeros(doc.layers.shape, bool)
        region[window.rows, window.cols] = window.weight > 0
        return region, ""

    def _slot_command(self, swap):
        doc = self.map_document
        a, b = self.get("slot_from"), self.get("slot_to")
        if a is None or b is None or a == b:
            self.report("warning", "Choose two different slots")
            return None
        names = doc.layer_names
        for slot in ((a, b) if swap else (b,)):
            if slot >= len(names) or not names[slot]:
                self.report("warning", f"Slot {slot} has no texture name")
                return None
        if self.refuse_locked(a) or self.refuse_locked(b):
            return None
        region, reason = self._slot_region()
        if reason:
            self.report("warning", reason)
            return None
        inside = " inside the polygon" if region is not None else ""
        layers = doc.layers if region is None else doc.layers[region]
        used = {s: int(np.count_nonzero(layers == s)) for s in (a, b)}
        if not used[a] and (not swap or not used[b]):
            self.report("info", f"Slots {a} and {b} are not used{inside}" if swap
                        else f"Slot {a} is not used{inside}")
            return 0
        hub = self.hub
        hub.end_stroke()
        try:
            hub.pending_window = (None, "layers")
            write = slot_tools.swap_slots if swap else slot_tools.replace_slot
            changed = write(doc, a, b, region=region)
        except Exception as exc:
            self.report("error", kernel.error_message(exc))
            return None
        finally:
            hub.pending_window = None
        if not changed:
            self.report("info", f"{slot_tools.SWAP if swap else slot_tools.REPLACE}: nothing to change "
                                "(protected vertices kept)")
        elif swap:
            self.report("info", f"Swapped slots {a} and {b} on {changed} vertices")
        else:
            self.report("info", f"Replaced slot {a} with {b} on {changed} vertices")
        self.request_refresh()
        return changed

    def replace_slot(self):
        return self._slot_command(False)

    def swap_slots(self):
        return self._slot_command(True)

    def clear_unused(self):
        """Empty the names of the named slots no vertex uses (X2), after a
        confirmation that names them; one entry. Locked slots are kept."""
        doc = self.map_document
        names = doc.layer_names
        slots = tuple(s for s in slot_tools.unused_named_slots(self.usage(), names, kernel.layer_index_max())
                      if not self.locked(s))
        if not slots:
            self.report("info", "Every named slot is in use")
            return 0
        listed = ", ".join(f"{s} ({names[s]})" for s in slots)
        if not self.prompts.confirm("Clear unused slots", f"Clear the names of {len(slots)} unused slots: "
                                    f"{listed}? Painted cells are unchanged. This can be undone."):
            return None
        self.hub.end_stroke()
        try:
            changed = doc.clear_layer_colors(slots, label="Clear unused slots")
        except Exception as exc:
            self.report("error", kernel.error_message(exc))
            return None
        self.report("info", f"Cleared the names of {changed} unused slots")
        self.request_refresh()
        return changed

    def configure(self, document: MapDocument | None) -> None:
        self.configured = document
        self._has_configuration = True
        values = [choice.value for choice in self.choices("slot")]
        self._values["slot"] = values[0] if values else None
        self.changed.emit("slot")
        self.request_refresh()

    def refresh(self) -> None:
        # Keep the chosen slot when it still exists (material-set load, undo).
        values = [choice.value for choice in self.choices("slot")]
        fallback = values[0] if values else None
        if self._values["slot"] not in values and self._values["slot"] != fallback:
            self._values["slot"] = fallback
            self.changed.emit("slot")
        super().refresh()


def _passability_edit(controller: PassabilityController | WaterController) -> Applicability:
    doc = controller.session.map_document
    return Applicability.when(doc is not None and doc.editable and doc.kind == "land"
                              and doc.history.stroke is None, "Open an editable land map")


def _map_command(controller: PassabilityController, kind: str, label: str, *, confirm: bool = False) -> int | None:
    doc = controller.session.map_document
    if confirm and not controller.prompts.confirm(
            label, "Replace every passability code, including painted codes? This can be undone."):
        return None
    before = doc.passability.copy()
    hub = controller.hub
    try:
        hub.pending_window = (None, "passability")
        protected = protection_confirm(controller.prompts, label)
        if not getattr(doc, kind)(confirm=protected):
            controller.report("info", protected.message if protected.declined else f"{label}: no cells changed")
            return 0
        count = int(np.count_nonzero(before != doc.passability))
        controller.report("info", f"{label}: {count} cells changed")
        return count
    except Exception as exc:
        controller.report("error", kernel.error_message(exc))
        return None
    finally:
        hub.pending_window = None


class PassabilityController(TerrainController):
    id = "passability"
    title = "Passability"
    attribute = "passability"
    rail = "Passability"
    legacy_tools = ("Paint passability",)
    SETTINGS = (
        Setting("mode", str, "Draw", "Mode", "Brush", -1, choices=(("Draw", "Draw"), ("Polygon", "Polygon")),
                editor_id="segmented", applicability=_for_tool("Paint passability"), surface="bar",
                tooltip=POLYGON_TIP),
        *(replace(s, surface="bar") for s in HeightController.SETTINGS if s.name in ("shape", "radius")),
        Setting("code", int, None, "Passability code", "Brush", 7,
                choices=lambda c: tuple((code, f"{name} (0x{code:X})") for code, name in c.codes.items()),
                applicability=_for_tool("Paint passability"), surface="bar"),
        *mask_settings("passability"),
        preset_setting("passability"),
    )
    COMMANDS = (
        Command("passability.reset_slopes", RESET_SLOPES, "reset_slopes", availability=_passability_edit,
                tooltip="Apply the Reset rule to Clear and Steep vertices only; painted codes "
                        "and protect regions are kept"),
        Command("passability.reset", "Reset Passability", "reset", availability=_passability_edit),
        *mask_commands("passability"),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self.codes = {}

    PICK_PLANE, PICK_ERROR = "passability", "passability"

    def _pick_at(self, doc: MapDocument, x: float, y: float) -> bool:
        code = int(doc.passability[self._vertex(doc, x, y)])
        if code not in self.codes:
            self.report("warning", f"Code 0x{code:X} is not a known passability code")
            return False
        return self._picked("code", code, f"Passability code {self.codes[code]} (0x{code:X})")

    def set_codes(self, codes: dict | tuple) -> None:
        self.codes = dict(codes)
        self._values["code"] = next(iter(self.codes), None)
        self.changed.emit("code")

    def reset(self) -> int | None:
        return _map_command(self, "reset_passability", "Reset Passability", confirm=True)

    def reset_slopes(self):
        """Reset Passability (slope codes only), X2: no confirm, because every
        painted code is kept."""
        doc = self.session.map_document
        hub = self.hub
        try:
            hub.pending_window = (None, "passability")
            changed, kept = doc.reset_slope_passability()
        except Exception as exc:
            self.report("error", kernel.error_message(exc))
            return None
        finally:
            hub.pending_window = None
        text = f"{RESET_SLOPES}: {changed} cells changed" if changed else f"{RESET_SLOPES}: no cells changed"
        if kept:
            text += f"; {kept} protected vertices kept"
        self.report("info", text)
        return changed


WATER_FIELDS = {
    **{name: f"terrain.water_{name}" for name in (
        "table_height", "render_mode", "opacity", "fallback_opacity", "edge_fade_depth", "edge_fade_opacity",
        "reflection_distortion", "refraction_distortion", "color_1", "color_2", "bump_high", "bump_low", "texture_2")},
    **{f"{bank}_scroll_{name}": f"terrain.{bank}_scroll_{name}"
       for bank in ("bump", "water") for name in ("size", "tilt", "velocity", "direction")},
}
WATER_NAMES = tuple(WATER_FIELDS)
WATER_DETAILS_GROUPS: dict[str, tuple[str, ...]] = {
    "Surface": ("render_mode", "table_height", "opacity", "fallback_opacity"),
    "Edge effects": ("edge_fade_depth", "edge_fade_opacity"),
    "Distortion": ("reflection_distortion", "refraction_distortion"),
}
UNUSED = "Unused"
# Decision 11 (inventory section 11): per Render Mode, the editor relabels the
# two scrolling banks (headings), the two colours and the three textures.
# Values are never rewritten; an Unused field is inert until the mode changes.
WATER_LABELS = {
    "None": {"bump": UNUSED, "water": UNUSED, "color_1": UNUSED, "color_2": UNUSED,
             "bump_high": UNUSED, "bump_low": UNUSED, "texture_2": UNUSED},
    "Water": {"bump": "Bump scrolling", "water": "Water Texture scrolling", "color_1": "Color", "color_2": UNUSED,
              "bump_high": "High LOD", "bump_low": "Low LOD", "texture_2": UNUSED},
    "Lava": {"bump": "Lava scrolling", "water": "Crust scrolling", "color_1": "Crust Specular", "color_2": UNUSED,
             "bump_high": "Lava Texture", "bump_low": "Crust Texture", "texture_2": "Crust Bump"},
    "Ice": {"bump": "Ice Texture", "water": "Bump Texture", "color_1": "Ice Diffuse", "color_2": UNUSED,
            "bump_high": "Ice Texture", "bump_low": "Ice Bump", "texture_2": UNUSED},
}


def _water_bounds(controller: WaterController, name: str) -> tuple[float, float] | None:
    registry = kernel.import_kernel_module("ted_fields").REGISTRY
    return registry[WATER_FIELDS[name]].constraints.get("range")


WATER_SCROLL_ANGLE_PRESENTATION = replace(ANGLE_PRESENTATION, slider_range=None)
WATER_NUMERIC_PRESENTATION: dict[str, NumericPresentation] = {
    "table_height": WORLD_POSITION_PRESENTATION,
    "edge_fade_depth": WORLD_POSITION_PRESENTATION,
    "opacity": PERCENT_RATIO_PRESENTATION,
    "fallback_opacity": PERCENT_RATIO_PRESENTATION,
    "edge_fade_opacity": PERCENT_RATIO_PRESENTATION,
    "bump_scroll_tilt": WATER_SCROLL_ANGLE_PRESENTATION,
    "bump_scroll_direction": WATER_SCROLL_ANGLE_PRESENTATION,
    "water_scroll_tilt": WATER_SCROLL_ANGLE_PRESENTATION,
    "water_scroll_direction": WATER_SCROLL_ANGLE_PRESENTATION,
}


def _water_setting(name: str, order: int) -> Setting:
    colour = name.startswith("color_")
    text = name in ("render_mode", "bump_high", "bump_low", "texture_2")
    return Setting(name, tuple if colour else str if text else float, None,
        name.replace("_", " ").capitalize(), "Water Settings" if order < 8 else "Texture/Color" if order < 13 else "Behavior", order,
        state_source=StateSource.RECORDS, commit_policy=CommitPolicy.EDITING_FINISHED,
        editor_id="colour" if colour else "resource" if name in ("bump_high", "bump_low", "texture_2") else "",
        choices=tuple((v, v) for v in ("None", "Water", "Lava", "Ice")) if name == "render_mode" else None,
        range=lambda c, n=name: _water_bounds(c, n), value_state=lambda c, n=name: c.record_state(n),
        applicability=lambda c, n=name: c.record_applicability(n),
        surface="bar" if order < 3 else "details", presentation=WATER_NUMERIC_PRESENTATION.get(name))


class WaterController(TerrainController):
    id = "water"
    title = "Water"
    attribute = "water"
    rail = "Water"
    session_tools = ("Water",)
    SETTINGS = tuple(_water_setting(name, order) for order, name in enumerate(WATER_NAMES))
    COMMANDS = (
        Command("water.convert", "Convert Water", "convert", availability=_passability_edit),
    )

    def convert(self):
        return _map_command(self, "convert_water", "Convert Water")

    def configure(self, document: MapDocument | None) -> None:
        old = self.map_document if self._has_configuration else None
        if old is not document and old is not None and self._document_changed in old.callbacks:
            old.callbacks.remove(self._document_changed)
        self.configured = document
        self._has_configuration = True
        self._capture_records()
        self.request_refresh()
        if document is not None and self._document_changed not in document.callbacks:
            document.callbacks.append(self._document_changed)

    def _document_changed(self, *_) -> None:
        if getattr(getattr(self.map_document, "change", None), "resync", False):
            self._record_signature = None    # recovery: decode again
        # Record bytes a settings read can see change only with the settings
        # revision (or a feature edit): other edits keep the decode.
        if not self._capture_records():
            return
        for name in WATER_NAMES:
            self.changed.emit(name)
        self.request_refresh()

    def _capture_records(self) -> bool:
        """Decode once when record bytes change, before notifying UI consumers."""
        doc = self.map_document
        # Object and feature edits replace the record bytes but never a
        # settings read (MapDocument.settings_revision): keep the decode
        # across them. Every settings writer and transform, Undo/Redo of one
        # and Save replace the revision.
        revision = getattr(doc, "settings_revision", None)
        signature = (doc, getattr(doc, "_object_preview_bytes", None)) if revision is None else (
            doc, *revision[:2])
        previous = getattr(self, "_record_signature", None)
        if (previous is not None and len(previous) == len(signature)
                and all(a is b for a, b in zip(previous, signature))):
            return False
        self._record_signature = signature
        self._record_reads, self._record_states = {}, {}
        specs = {spec.name: spec for spec in fields.list_fields(doc)} if doc is not None else {}
        for name in WATER_NAMES:
            try:
                read = fields.read_field(doc, self.field_for(name)) if doc is not None else None
                self._record_reads[name] = read
                spec = specs.get(self.field_for(name))
                reason = getattr(read, "state", "Open a map with readable Water settings")
                if getattr(read, "ambiguous_kind", None):
                    reason += f": {read.ambiguous_kind}"
                if doc is not None and doc.kind == "space":
                    state = Applicability(Visibility.HIDDEN, "Water settings apply to land maps")
                else:
                    state = Applicability.when(doc is not None and doc.settings_editable and spec is not None
                        and spec.access == "read-write" and read.state in ("value", "unset"), reason)
                self._record_states[name] = state
            except Exception as exc:
                self._record_reads[name] = None
                self._record_states[name] = Applicability.when(False, kernel.error_message(exc))
        return True

    def field_for(self, name: str) -> str:
        return WATER_FIELDS[name]

    def preview_field(self, name: str) -> str | None:
        return WATER_FIELDS.get(name)

    RELABEL_ON = ("render_mode",)

    def render_mode(self) -> str | None:
        """The mode the labels follow, or None when the record is unset or unreadable."""
        mode = self.get("render_mode") if self.map_document is not None else None
        return mode if mode in WATER_LABELS else None

    def heading_for(self, bank: str) -> str:
        """The heading of a scrolling bank ("bump" or "water") in the current mode."""
        mode = self.render_mode()
        if mode is None:
            return {"bump": "Bump scrolling", "water": "Water Texture scrolling"}[bank]
        return WATER_LABELS[mode][bank]

    def label_for(self, name: str) -> str:
        mode = self.render_mode()
        if mode is not None and name in WATER_LABELS[mode]:
            return WATER_LABELS[mode][name]
        for bank in ("bump", "water"):
            if name.startswith(f"{bank}_scroll_") and mode is not None:
                return f"{self.heading_for(bank)}: {name.rsplit('_', 1)[1]}"
        return super().label_for(name)

    def is_unused(self, name: str) -> bool:
        mode = self.render_mode()
        if mode is None:
            return False
        if name in WATER_LABELS[mode]:
            return WATER_LABELS[mode][name] == UNUSED
        return any(name.startswith(f"{bank}_scroll_") and WATER_LABELS[mode][bank] == UNUSED
                   for bank in ("bump", "water"))

    def record_read(self, name: str):
        return getattr(self, "_record_reads", {}).get(name)

    def record_value(self, name: str) -> float | str | tuple[float, float, float] | None:
        if self.map_document is None:
            return None
        try:
            read = self.record_read(name)
            return read.value if read.state in ("value", "unset") else None
        except Exception:
            return None

    def record_state(self, name: str) -> ValueState:
        try:
            return ValueState.UNSET if self.record_read(name).state == "unset" else ValueState.CONCRETE
        except Exception:
            return ValueState.CONCRETE

    def record_applicability(self, name: str) -> Applicability:
        state = getattr(self, "_record_states", {}).get(name,
            Applicability.when(False, "Open a map with readable Water settings"))
        if state.enabled and self.is_unused(name):
            reason = f"Unused in {self.render_mode()} mode"
            return Applicability.when(False, reason, reason)
        return state

    def commit_record(self, name: str, value: float | str | tuple[float, float, float] | None) -> bool:
        state = self.record_applicability(name)
        if not state.enabled:
            self.report("warning", state.reason)
            return False
        try:
            changed = self.map_document.set_field(self.field_for(name), None, value)
        except Exception as exc:
            self.report("error", kernel.error_message(exc))
            return False
        if not changed:
            self.changed.emit(name)
            self.request_refresh()
        return True


class StrokeEngine:
    """A brush drag: the settings are read once at press, then stamped every
    radius/4 world units (formerly MainWindow._begin_stroke/_stroke_step/_move_stroke)."""

    def __init__(self, hub: Controllers) -> None:
        self.hub = hub
        self._last_points: dict[str, tuple[float, float]] = {}
        self.settings = None
        self.position = None
        self.distance = 0.0
        self.document = None
        self.bounds = None
        # Each object's height above the terrain at the press, for the
        # objects a stamp's window reaches (filled stamp by stamp).
        self.offsets = {}
        self.original_positions = {}
        self._world = None              # the press's world heights
        self._cells = None              # objects by (row, column) cell, for the offsets
        self.preflighted_objects = set()
        self.mode = "primary"
        self.base_tool = None
        self.elapsed = 0.0
        self.mirror = "Off"        # live mirror (W4), read once at the press
        self.filters = None        # the family's mask filters (X1), read once at the press
        self.terrace = None        # Terrace's levels, step and corner (X1), read once at the press
        self.water_floor = None    # Lower respects water: the table in raw units (X1)
        self.once = False          # one stamp per click with the brush image (X7), read at the press

    @property
    def active(self) -> bool:
        return self.settings is not None

    def last_point(self, family: str) -> tuple[float, float] | None:
        return self._last_points.get(family)

    def remember_stroke_end(self, family: str, point_grid: tuple[float, float]) -> None:
        self._last_points[family] = point_grid

    def forget_stroke_ends(self) -> None:
        self._last_points.clear()

    def line_start(self, tool: str | None) -> tuple[float, float] | None:
        family: str | None = family_of(tool)
        if family is None or (family == "height" and self.hub.height.tip_active()):
            return None
        if family == "texture" and self.hub.texture.get("mode") != "Draw":
            return None
        return self.last_point(family)

    def line_to(self, gx: float, gy: float, *, mode: str = "primary") -> bool:
        start: tuple[float, float] | None = self.line_start(view_tool(self.hub))
        if start is None or not self.begin(*start, mode=mode):
            return False
        # Original cadence relies on elapsed time or mouse events. A single
        # jump supplies neither, so use the drag's spatial spacing for a line.
        self.move(gx, gy, spaced=True)
        return self.end()

    def begin(self, gx: float, gy: float, *, mode: str = "primary") -> bool:
        hub = self.hub
        doc = hub.session.map_document
        if self.active or (doc is not None and doc.history.stroke is not None):
            hub.end_stroke()
        if doc is None or not doc.editable:
            hub.height.report("warning", "Open an editable land map")
            return False
        tool = hub.tool()
        if tool not in OPERATIONS or mode not in ("primary", "invert", "smooth"):
            return False
        if view_tool(hub) != tool:
            return False        # a paint tool in Polygon mode never strokes (X2)
        if tool == "Paint texture" and hub.texture.refuse_locked(hub.texture.get("slot")):
            return False
        self.mode, self.base_tool = mode, tool
        effective = "Smooth" if mode == "smooth" and tool in HEIGHT_TOOLS else tool
        if mode == "invert" and tool in ("Raise", "Lower"):
            effective = "Lower" if tool == "Raise" else "Raise"
        picked = None
        if effective == "Flatten" and hub.height.get("flatten_source") == "Pick from selection":
            picked = selection_ground(doc, hub.objects.selected_ids())
            if picked is None:
                hub.height.report("warning", NO_SELECTION)
                return False
        self.document = doc
        self.mirror = hub.session_controller.mirror_mode()
        self.filters = hub.by_id(family_of(tool)).filters()
        self.bounds, self.offsets, self.original_positions = None, {}, {}
        self.preflighted_objects.clear()
        if tool in HEIGHT_TOOLS:
            self._prepare_offsets(doc)
            try:
                rows, cols, _ = brushes.mirrored_window(hub.height.brush(), grid_to_world(gx, gy),
                                                        doc.width, doc.height, self.mirror)
                bounds = (rows.start, rows.stop, cols.start, cols.stop)
                self._note_offsets(bounds)
                self.preflighted_objects.update(doc.preflight_reseat(
                    self.offsets, bounds, checked=self.preflighted_objects))
            except Exception as exc:
                self._clear()
                hub.height.report("error", kernel.error_message(exc))
                return False
        brush: Brush = hub.brush_for(tool)
        style: str = brush.original_style
        self.original_cadence = hub.by_id(family_of(tool)).get("cadence") == "Original" if family_of(tool) in ("height", "texture") else False
        target: float = hub.height.get("target")
        if style == PASSABILITY_STYLE:
            effective = "Paint passability"
        elif style != TED_EDIT_STYLE and tool in HEIGHT_TOOLS:
            if mode == "smooth" or tool == "Smooth":
                effective = "Smooth"
                brush = replace(brush, strength=hub.height.get("smooth_weight"))
            elif style == LEVELING_STYLE:
                effective = "Set height"
                target = -target if mode == "invert" else target
                brush = replace(brush, strength=1.0)
        elif mode == "smooth" or tool == "Smooth":
            brush = replace(brush, strength=brush.strength * hub.height.get("smooth_weight"))
        self.base_target: float = hub.height.get("target")
        self.settings = (effective, brush, target, hub.height.get("seed"),
                         hub.texture.get("slot"), hub.passability.get("code"))
        # Terrace (X1): the levels and their shape, read once at the press.
        self.terrace = ({"levels": hub.height.terrace_levels(doc), "step": float(hub.height.get("terrace_step")),
                         "corner": float(hub.height.get("terrace_corner"))} if effective == "Terrace" else None)
        # Lower respects water (X1): the floor in raw units, read at the press
        # whenever the option is on for Raise or Lower, so a Raise that Ctrl
        # turns into Lower mid-stroke stops at the table too.
        self.water_floor = (water_table_raw(hub.height)
                            if tool in ("Raise", "Lower") and hub.height.get("lower_water") else None)
        self.once = bool(tool in HEIGHT_TOOLS and hub.height.tip_active() and hub.height.get("tip_once"))
        stroke = doc.begin_stroke(effective)
        if picked is not None:
            stroke.flatten_height = picked
        self.position = np.array(grid_to_world(gx, gy), dtype=float)
        self.distance = 0
        self.elapsed = 0.0
        self.step(self.position)
        hub.notify_actions()
        return self.active

    def step(self, centre: np.ndarray) -> None:
        hub = self.hub
        doc = self.document
        tool, brush, target, seed, slot, code = self.settings
        plane = "layers" if tool == "Paint texture" else "passability" if tool == "Paint passability" else "heights"
        kwargs = {"Set height": {"target": target}, "Noise": {"seed": seed},
                  "Paint texture": {"slot": slot}, "Paint passability": {"code": code},
                  "Terrace": self.terrace}.get(tool) or {}
        if self.mirror == "Off":
            rows, columns, weight = brushes.weights(brush, centre, doc.width, doc.height)
        else:
            # Live mirror (W4): one operation over the union of the stamp's
            # images, their weights combined by maximum (P7-K2); Flatten's
            # target is the press's, and Noise samples its source vertices.
            rows, columns, weight, canonical = brushes.mirrored_stamp(brush, centre, doc.width, doc.height,
                                                                      self.mirror)
            kwargs = {**kwargs, "window": (rows, columns, weight)}
            if tool == "Noise":
                kwargs["canonical"] = canonical
        if masking.active(self.filters):
            # Mask filters (X1): the stamp's weight, mirrored images
            # included, is 0 where the vertex the image lands on is refused.
            mask = masking.window_mask(doc, rows, columns, self.filters)
            kwargs = {**kwargs, "window": (rows, columns, (weight * mask).astype(np.float32))}
        if tool == "Lower" and self.water_floor is not None:
            kwargs = {**kwargs, "floor": self.water_floor}
        hub.pending_window = ((rows, columns), plane)
        try:
            before = doc.heights[rows, columns].copy() if plane == "heights" else None
            if plane == "heights":
                bounds = (rows.start, rows.stop, columns.start, columns.stop)
                self._note_offsets(bounds)
                self.preflighted_objects.update(doc.preflight_reseat(
                    self.offsets, bounds, checked=self.preflighted_objects))
            operation = (original_brushes.smooth if tool == "Smooth" and brush.original_style != TED_EDIT_STYLE
                         else getattr(brushes, OPERATIONS[tool]))
            operation(doc, brush, centre, **kwargs)
            if tool == "Lower" and self.water_floor is not None:
                stamp = kwargs.get("window", (rows, columns, weight))
                brushes.mark_water(doc, stamp[0], stamp[1], stamp[2], self.water_floor)
            if before is not None:
                ys, xs = np.nonzero(before != doc.heights[rows, columns])
                if len(ys):
                    bounds = (rows.start + int(ys.min()), rows.start + int(ys.max()) + 1,
                              columns.start + int(xs.min()), columns.start + int(xs.max()) + 1)
                    old = self.bounds
                    self.bounds = bounds if old is None else (min(old[0], bounds[0]), max(old[1], bounds[1]),
                                                             min(old[2], bounds[2]), max(old[3], bounds[3]))
        except Exception as exc:
            # A preflight failure on a later stamp must cancel the transaction
            # explicitly. Finishing it could successfully reseat earlier stamps
            # and silently commit a partial stroke after this stamp was refused.
            hub.pending_window = None
            self.bounds = None
            doc.history.cancel_stroke()
            hub.end_stroke()
            hub.height.report("error", kernel.error_message(exc))
            hub.prompts.error("Brush refused", kernel.error_message(exc))
        finally:
            hub.pending_window = None

    def move(self, gx: float, gy: float, *, spaced: bool = False) -> None:
        if self.settings is None:
            return
        end = np.array(grid_to_world(gx, gy), dtype=float)
        if self.once:
            self.position = end         # the image stamp: the press's stamp only
            return
        if self.original_cadence and not spaced:
            previous_hit: np.ndarray = np.trunc(self.position / original_brushes.TEXTURE_MOVE_WORLD_UNITS)
            current_hit: np.ndarray = np.trunc(end / original_brushes.TEXTURE_MOVE_WORLD_UNITS)
            # The original hit-changed flag compares whole world units, not each event's distance.
            if self.base_tool == "Paint texture" and not np.array_equal(previous_hit, current_hit):
                self.step(end)
            self.position = end
            return
        start = self.position.copy()
        delta = end - start
        length = float(np.linalg.norm(delta))
        spacing = self.settings[1].radius / 4
        travel = spacing - self.distance
        while length > 0 and travel <= length:
            self.step(start + delta * (travel / length))
            if self.settings is None:
                return
            travel += spacing
        self.distance = (self.distance + length) % spacing
        self.position = end

    def set_modifier(self, invert: bool) -> None:
        if self.active and self.mode != "smooth" and self.settings[1].original_style == LEVELING_STYLE:
            self.settings = (*self.settings[:2], -self.base_target if invert else self.base_target, *self.settings[3:])
            return
        if self.active and self.mode != "smooth" and self.base_tool in ("Raise", "Lower"):
            tool = ("Lower" if self.base_tool == "Raise" else "Raise") if invert else self.base_tool
            self.settings = (tool, *self.settings[1:])

    def hold(self, dt_ms: float) -> int:
        if not self.active or self.base_tool not in HEIGHT_TOOLS or self.once or not (
                self.original_cadence or self.mode == "smooth" or self.hub.height.get("build_up")):
            self.elapsed = 0.0
            return 0
        self.elapsed += max(0.0, float(dt_ms))
        count = 0
        while self.active and self.elapsed >= original_brushes.REPEAT_INTERVAL_MS:
            self.elapsed -= original_brushes.REPEAT_INTERVAL_MS
            self.step(self.position)
            count += 1
        return count

    def _prepare_offsets(self, doc: MapDocument) -> None:
        """Index the objects by cell for _note_offsets. A stamp changes only
        vertices inside its window, and every object whose bilinear support
        touches the window lies in the window's reseat bounds, so an object
        first reached by a later stamp still stands on its press heights."""
        self._world = doc.heights.astype(np.float32) * doc.height_scale
        objects = doc.objects
        if len({o.objectid for o in objects}) != len(objects):
            # Duplicated ids: one offset per id, the last record's, as before.
            self._cells = None
            self._note_all(objects)
            return
        cells = {}
        width, height = doc.width, doc.height
        for obj in objects:
            column = min(max(obj.position[0] / 20, 0), width - 1)
            row = min(max(obj.position[1] / 20, 0), height - 1)
            cells.setdefault((int(row), int(column)), []).append((row, column, obj))
        self._cells = cells

    def _note_all(self, objects: Iterable[ObjectInfo]) -> None:
        from ..terrain import sample_height
        world = self._world
        self.offsets = {o.objectid: o.position[2] - sample_height(world, *o.position[:2]) for o in objects}

    def _note_offsets(self, bounds: tuple[int, int, int, int]) -> None:
        """The press offsets of the objects ``bounds`` (a stamp's window, as
        MapDocument._reseat_candidates reads it) reaches."""
        cells = self._cells
        if cells is None:
            return
        from ..terrain import sample_height
        r0, r1, c0, c1 = bounds
        offsets, world = self.offsets, self._world
        for row in range(max(0, int(r0) - 1), int(r1) + 1):
            for column in range(max(0, int(c0) - 1), int(c1) + 1):
                for gy, gx, obj in cells.get((row, column), ()):
                    if (obj.objectid not in offsets and c0 - 1 <= gx <= c1 and r0 - 1 <= gy <= r1):
                        offsets[obj.objectid] = obj.position[2] - sample_height(world, *obj.position[:2])

    def _prepare_finish(self) -> tuple[str, tuple[float, float]]:
        # Also returns the stroke's family and grid end point; the caller
        # remembers them only once the document has committed the stroke.
        if self.bounds is not None:
            self.document.reseat_objects(self.offsets, self.bounds)
        family: str | None = family_of(self.base_tool)
        assert family is not None, f"Stroke ended with no brush family for {self.base_tool!r}"
        point_grid: tuple[float, float] = world_to_grid(float(self.position[0]), float(self.position[1]))
        self._clear()
        return family, point_grid

    def _clear(self) -> None:
        self.settings = self.document = self.position = self.bounds = None
        self.offsets, self.original_positions = {}, {}
        self._world = self._cells = None
        self.preflighted_objects.clear()
        self.elapsed = 0.0
        self.distance = 0.0
        self.base_tool = None
        self.mirror = "Off"
        self.filters = None
        self.terrace = None
        self.water_floor = None
        self.once = False

    def end(self) -> bool:
        return self.hub.end_stroke()
