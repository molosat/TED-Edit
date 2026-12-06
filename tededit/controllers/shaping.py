"""Ramp and Plateau (W1): gesture tools that preview, then commit once.

The controller owns the pending gesture (ramp ends or plateau corners), the
settings and the preview; the viewport routers feed it world points and the
views draw ``preview()``. Apply runs, in order: the reseat preflight, the
blend, the optional passability reset over the shape's area and one
``MapDocument.apply_shape`` (one undo entry, "Ramp" or "Plateau").
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import Signal

from .. import brushes, kernel, masking, shaping, slope_rule, symmetry
from ..shaping import PlateauSpec, RampSpec, ShapeOverlay
from .base import ToolController
from .schema import Applicability, Command, CommitPolicy, Setting
from .terrain import (GESTURE_SHAPE_TOOLS, MASK_POLYGON_TOOL, POLYGON_FILLS, SHAPE_CONTROLLER_TOOLS, _height_bounds,
                      view_tool)

if TYPE_CHECKING:
    from . import Controllers
    from ..cinematic import CinematicDocument
    from ..document import MapDocument
    from ..replay import ReplayDocument
    from ..shaping import PredictedSurface, Window
    from .schema import GestureEntry

PROFILES = {"Linear": "linear", "S-curve": "s-curve"}
PLATEAU_MODES = {"Raise and lower": "both", "Raise only": "raise", "Lower only": "lower"}
RULE = "editor's Reset slope rule"
LASSO_STEP = 10.0
HANDLE_PIXELS = 12
END_MISMATCH = 2.0


def _editable(controller: ShapeController) -> bool:
    doc = controller.session.map_document
    return (doc is not None and doc.editable and doc.kind == "land" and doc.heights is not None)


def _for(tool: str) -> Callable[..., Any]:
    return lambda c: Applicability.when(_editable(c) and c.hub.tool() == tool, f"Used by {tool}")


def _shape_tool(c: ShapeController) -> Applicability:
    return Applicability.when(_editable(c) and c.hub.tool() in ("Ramp", "Plateau"), "Used by Ramp and Plateau")


def _typed_ends(c: ShapeController) -> Applicability:
    return Applicability.when(_editable(c) and c.hub.tool() == "Ramp" and c.get("ramp_ends") == "Typed",
                              "Used when Ramp end heights are Typed")


def _typed_target(c: ShapeController) -> Applicability:
    return Applicability.when(_editable(c) and c.hub.tool() == "Plateau" and c.get("plateau_target_mode") == "Typed",
                              "Used when the Plateau target is Typed")


# Polygon fill (X2): the pseudo-tool's family, plane and value setting.
FILLS = {"Fill texture": ("texture", "layers", "slot"), "Fill passability": ("passability", "passability", "code")}
POLYGON_TOOLS = ("Plateau", "Protect", *FILLS, MASK_POLYGON_TOOL)     # closed polygons: corners or a lasso
OUTLINE_TOOLS = ("Protect", *FILLS, MASK_POLYGON_TOOL)                # closed outline, no predicted surface
MASK_TIP = "Mask polygon: click corners or Shift+drag a lasso, then Enter; Esc cancels"


def _pending(c: ShapeController) -> Applicability:
    return Applicability.when(_editable(c) and c.tool() is not None and c.pending(),
                              "Click on the terrain to start a Ramp, Plateau, protect region or fill polygon")


def _choices(*values) -> tuple[tuple[str, str], ...]:
    return tuple((v, v) for v in values)


class ShapeController(ToolController):
    id = "shape"
    title = "Ramp and Plateau"
    attribute = "shape"
    rail = "Height"
    session_tools = SHAPE_CONTROLLER_TOOLS
    preview_changed = Signal()

    SETTINGS = (
        Setting("ramp_width", float, 120.0, "Width", "Ramp", 0, range=(20.0, 2000.0), decimals=1,
                applicability=_for("Ramp"), surface="bar", commit_policy=CommitPolicy.EDITING_FINISHED),
        Setting("ramp_side_falloff", float, 40.0, "Side falloff", "Ramp", 1, range=(0.0, 1000.0), decimals=1,
                applicability=_for("Ramp"), commit_policy=CommitPolicy.EDITING_FINISHED),
        Setting("ramp_profile", str, "Linear", "Profile", "Ramp", 2, choices=_choices(*PROFILES),
                applicability=_for("Ramp"), surface="bar"),
        Setting("ramp_ends", str, "From terrain", "End heights", "Ramp", 3, choices=_choices("From terrain", "Typed"),
                applicability=_for("Ramp")),
        Setting("ramp_h0", float, 0.0, "Start height", "Ramp", 4, range=_height_bounds, decimals=3,
                applicability=_typed_ends, commit_policy=CommitPolicy.EDITING_FINISHED),
        Setting("ramp_h1", float, 0.0, "End height", "Ramp", 5, range=_height_bounds, decimals=3,
                applicability=_typed_ends, commit_policy=CommitPolicy.EDITING_FINISHED),
        Setting("keep_walkable", str, "Off", "Keep walkable", "Ramp", 6, choices=_choices("Off", "Warn", "Lengthen"),
                applicability=_for("Ramp"), surface="bar",
                tooltip="Mark or avoid vertices Steep by the editor's Reset slope rule. In game infantry, "
                        "hover tanks (T2-B), tracked tanks (MPTL) and walkers (AT-ST) climbed Clear ramps up to 60 "
                        "degrees and none climbed a Steep one (OBSERVED, E1, FoC land), and the tanks kept their "
                        "flat speed on the slope; infantry speed is untested (THEORY)"),
        Setting("plateau_target_mode", str, "Pick", "Target", "Plateau", 7,
                choices=_choices("Pick", "Typed", "Pick from selection"), applicability=_for("Plateau"),
                tooltip="Pick: the terrain under the first corner, or Ctrl+click anywhere; Typed: the value "
                        "below; Pick from selection: the mean ground height under the selected objects"),
        Setting("plateau_target", float, 0.0, "Target height", "Plateau", 8, range=_height_bounds, decimals=3,
                applicability=_typed_target, commit_policy=CommitPolicy.EDITING_FINISHED),
        Setting("plateau_tiers", float, 0.0, "Tiers", "Plateau", 9, range=(0.0, 10000.0), decimals=1,
                applicability=_for("Plateau"), surface="bar", commit_policy=CommitPolicy.EDITING_FINISHED,
                tooltip="Snap the target to the nearest multiple of this step (0 = off; 50 suits shared levels)"),
        Setting("plateau_border", float, 40.0, "Border falloff", "Plateau", 10, range=(0.0, 1000.0), decimals=1,
                applicability=_for("Plateau"), commit_policy=CommitPolicy.EDITING_FINISHED),
        Setting("plateau_mode", str, "Raise and lower", "Mode", "Plateau", 11, choices=_choices(*PLATEAU_MODES),
                applicability=_for("Plateau"), surface="bar"),
        Setting("update_passability", bool, False, "Update passability", "Both", 12,
                applicability=_shape_tool, surface="bar",
                tooltip="After the height write, set Clear or Steep by the editor's Reset slope rule "
                        "in the shape's area; other codes are kept"),
    )
    COMMANDS = (
        Command("shape.apply", "Apply", "apply", availability=_pending,
                tooltip="Apply the pending Ramp or Plateau (Enter)"),
        Command("shape.cancel", "Cancel", "cancel", availability=_pending,
                tooltip="Discard the pending Ramp or Plateau (Esc)"),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self.points = []           # world (x, y): the ramp ends or the plateau corners
        self.ends = []             # the ramp end heights sampled when each end was placed
        self.picked = None         # a Ctrl+clicked plateau target (world units)
        self.lasso = False         # a Shift-drag lasso is being drawn
        self.hover_handle = None   # the ramp end under the cursor (set by the routers)
        self.dragging = None       # the ramp end being dragged
        self._tool = None
        self._preview = None
        self._spec = None          # the spec Apply writes (Lengthen may move an end)
        self._surface = None       # (key, PredictedSurface): the 3D preview, rebuilt per spec
        self._applying = False     # inside apply(): its own edit does not rebuild the preview
        self._edits = 0            # map edits seen, so the surface follows the terrain
        self.mask_family = None    # the family whose mask polygon is being drawn (row 1.7)

    def attached(self) -> None:
        self.hub.session_controller.changed.connect(self._session_changed)
        self.hub.height.changed.connect(self._mask_changed)
        # A paint tool's mode decides its fill pseudo-tool (X2).
        self.hub.texture.changed.connect(self._family_changed)
        self.hub.passability.changed.connect(self._family_changed)
        self.session.document_replaced.connect(self._document_replaced)
        self.session.document_edited.connect(self._document_edited)
        self.changed.connect(self._setting_changed)

    # -- state ---------------------------------------------------------------

    def pending(self) -> bool:
        """A shape is pending, or a mask polygon is being drawn (Esc ends it)."""
        return bool(self.points) or self.mask_family is not None

    def tool(self) -> str | None:
        tool = view_tool(self.hub)
        return tool if tool in GESTURE_SHAPE_TOOLS else None

    def preview(self) -> ShapeOverlay | None:
        return self._preview

    def gesture_available(self, entry: GestureEntry) -> bool:
        if entry.operation_id == "shape.handle":
            return self.hover_handle is not None
        return True

    def _session_changed(self, name: str) -> None:
        if name == "tool":
            # Choosing any tool ends a mask polygon being drawn, as it cancels a shape.
            if not self._end_mask():
                self._tool_changed()
        elif name == "mirror" and self.points and self.dragging is None and not self.lasso:
            self._update()    # the mirrored outlines and predicted surface follow the mode

    def _tool_changed(self) -> None:
        tool = self.tool()
        if tool != self._tool:
            self.cancel(quiet=True, keep_mask=True)
            self._tool = tool
        self.request_refresh()

    # -- the mask polygon (row 1.7) ------------------------------------------

    def begin_mask(self, family: str) -> bool:
        """Route the mask polygon gesture for ``family`` (its Draw mask
        polygon command): the session tool stays, the views take corners or
        a lasso, Enter stores the polygon in the family's mask_polygon."""
        if self._document() is None:
            self.report("warning", "Open an editable land map to draw a mask polygon")
            return False
        from .terrain import _mask_tools
        if self.hub.tool() not in _mask_tools(family):
            self.report("warning", f"Choose a {family} tool to draw its mask polygon")
            return False
        if self.mask_family == family:
            return True
        self._end_mask()
        self.mask_family = family
        self._tool_changed()
        self.hub.by_id(family).changed.emit("mask_draw")     # the views route the gesture
        self.report("info", MASK_TIP)
        return True

    def _end_mask(self) -> bool:
        """Stop drawing a mask polygon; True when one was being drawn."""
        family, self.mask_family = self.mask_family, None
        if family is None:
            return False
        self._tool_changed()
        self.hub.by_id(family).changed.emit("mask_draw")
        return True

    def _apply_mask(self, doc: MapDocument) -> bool:
        """Store the pending polygon as the family's mask polygon: a setting,
        not a map edit, so no undo entry."""
        from .. import masking
        points = tuple(shaping._distinct(self.points))
        if not masking.polygon_valid(points):
            self.report("warning", "Mask polygon not set: a polygon needs at least three distinct corners")
            return False
        family = self.mask_family
        controller = self.hub.by_id(family)
        count = int(masking.polygon_plane(points, doc.heights.shape).sum())
        controller.set("mask_polygon", points)
        controller.mask_document = doc
        self.cancel(quiet=True)
        self.report("info", f"{controller.title} mask polygon set ({count} vertices inside)")
        return True

    def _family_changed(self, name: str) -> None:
        if name == "mode":
            self._tool_changed()

    def mirror(self) -> str:
        """The live mirror mode (W4) the preview and Apply use."""
        return self.hub.session_controller.mirror_mode()

    def _mirrored(self, window: Window | None, shape: tuple[int, int]) -> tuple[Window | None, tuple]:
        """``window`` and its live-mirror images: (combined, images)."""
        mode = self.mirror()
        if window is None or mode == "Off":
            return window, (window,) if window is not None else ()
        images = shaping.mirror_windows(window, mode, shape)
        return shaping.combine(images), images

    def _masked(self, doc: MapDocument, window: Window | None) -> Window | None:
        """The height mask filters (X1) and the protect regions on a
        (mirrored) shape window: weight 0 where a vertex is refused."""
        if window is None:
            return None
        return masking.apply_to_window(doc, window, self.hub.height.filters())

    def _mask_changed(self, name: str) -> None:
        if name.startswith("mask_") and self.points:
            self._update()

    def _images(self, overlay: ShapeOverlay | None) -> ShapeOverlay | None:
        """The overlay with every image of its outline (W4). Its steep marks
        already cover every image (_steep_points judges the combined window
        on the terrain each image lands on)."""
        mode, doc = self.mirror(), self.session.map_document
        if overlay is None or mode == "Off" or doc is None or self.tool() in ("Protect", MASK_POLYGON_TOOL):
            return overlay        # live mirror does not apply to Protect or the mask polygon
        images = symmetry.image_points(mode, overlay.outline, doc.width, doc.height) if overlay.outline else ()
        return replace(overlay, images=images)

    def _document_replaced(self, kind: str, _document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind == "map":
            self.cancel(quiet=True)

    def _document_edited(self, kind: str, _document) -> None:
        if kind != "map":
            return
        self._edits += 1
        # Undo, redo or any other terrain change under a pending shape: its
        # preview (surface, steep marks, Lengthen) is rebuilt on the terrain
        # as it now is. Its own Apply clears it instead.
        if self.points and not self._applying and self.dragging is None and not self.lasso:
            self._update()

    def _setting_changed(self, _name: str) -> None:
        if self.points:
            self._update()

    def close_transients(self) -> None:
        super().close_transients()
        self.cancel(quiet=True)

    # -- gestures ------------------------------------------------------------

    def _document(self) -> MapDocument | None:
        return self.session.map_document if _editable(self) else None

    def _ground(self, x: float, y: float) -> float:
        from ..terrain import sample_height
        doc = self.session.map_document
        return float(sample_height(doc.heights, x, y)) * doc.height_scale

    def add_point(self, x: float, y: float) -> bool:
        """A click: a ramp end (a third click starts a new ramp) or a plateau corner."""
        tool = self.tool()
        if tool is None or self._document() is None:
            return False
        point = (float(x), float(y))
        if tool == "Ramp":
            if len(self.points) >= 2:
                self.points, self.ends = [], []
            self.points.append(point)
            self.ends.append(self._ground(*point))
        else:
            if self.lasso:
                return False
            self.points.append(point)
        self._update()
        return True

    def remove_last(self) -> bool:
        if not self.points or self.lasso:
            return False
        self.points.pop()
        if self.tool() == "Ramp" and self.ends:
            self.ends.pop()
        if not self.points:
            self.picked = None
        self._update()
        return True

    def pick_target(self, x: float, y: float) -> bool:
        if self.tool() != "Plateau" or self._document() is None:
            return False
        self.picked = self._ground(x, y)
        self.report("info", f"Plateau target {self.picked:.2f}")
        self._update()
        return True

    def begin_lasso(self, x: float, y: float) -> bool:
        if self.tool() not in POLYGON_TOOLS or self._document() is None:
            return False
        self.points, self.lasso = [(float(x), float(y))], True
        self._update()
        return True

    def extend_lasso(self, x: float, y: float) -> bool:
        """Sample the freehand path every LASSO_STEP world units."""
        if not self.lasso:
            return False
        last = self.points[-1]
        distance = math.hypot(x - last[0], y - last[1])
        if distance < LASSO_STEP:
            return False
        steps = int(distance // LASSO_STEP)
        for i in range(1, steps + 1):
            t = i * LASSO_STEP / distance
            self.points.append((last[0] + (x - last[0]) * t, last[1] + (y - last[1]) * t))
        self._update(outline_only=True)
        return True

    def end_lasso(self, x: float | None = None, y: float | None = None) -> bool:
        if not self.lasso:
            return False
        if x is not None:
            self.extend_lasso(x, y)
        self.lasso = False
        self._update()
        return True

    def handle_points(self) -> tuple:
        """The ramp ends as drawn on screen: Lengthen's moved end, not the
        clicked one, so hit testing matches the handles."""
        if self.tool() != "Ramp":
            return ()
        if len(self.points) == 2 and isinstance(self._spec, RampSpec):
            return (self._spec.start, self._spec.end)
        return tuple(self.points)

    def begin_handle(self, index: int | None) -> bool:
        handles = self.handle_points()
        if self.tool() != "Ramp" or index is None or not 0 <= index < len(handles):
            return False
        # Editing starts from the displayed ends (a lengthened end included);
        # Lengthen runs again from the new ends on release.
        self.points = list(handles)
        self.dragging = index
        return True

    def drag_handle(self, x: float, y: float) -> bool:
        if self.dragging is None:
            return False
        self.points[self.dragging] = (float(x), float(y))
        # The outline only: the slope rule runs once the end is placed.
        self._update(outline_only=True)
        return True

    def end_handle(self) -> bool:
        index, self.dragging = self.dragging, None
        if index is None:
            return False
        if index < len(self.ends):
            self.ends[index] = self._ground(*self.points[index])
        self._update()
        return True

    def cancel_drag(self) -> None:
        """A drag cancelled from outside (focus loss, Esc): the outline returns
        to the placed ends."""
        if self.dragging is not None:
            self.dragging = None
            self._update()
        if self.lasso:
            self.lasso = False
            self._update()

    def cancel(self, quiet: bool = False, keep_mask: bool = False) -> bool:
        had = bool(self.points) or self._preview is not None
        self.points, self.ends = [], []
        self.picked, self.lasso, self.dragging, self.hover_handle = None, False, None, None
        self._spec, self._surface = None, None
        if self._preview is not None:
            self._preview = None
            self.preview_changed.emit()
        masked = False if keep_mask else self._end_mask()
        if had or masked:
            self.request_refresh()
            if not quiet:
                self.report("info", "Mask polygon cancelled" if masked else "Shape cancelled")
        return had or masked

    # -- specs and preview ---------------------------------------------------

    def ramp_spec(self) -> RampSpec | None:
        if self.tool() != "Ramp" or len(self.points) < 2:
            return None
        if self.get("ramp_ends") == "Typed":
            h0, h1 = self.get("ramp_h0"), self.get("ramp_h1")
        else:
            h0, h1 = self.ends[0], self.ends[1]
        return RampSpec(self.points[0], self.points[1], self.get("ramp_width"), self.get("ramp_side_falloff"),
                        PROFILES[self.get("ramp_profile")], float(h0), float(h1))

    def plateau_target(self) -> float | None:
        if self.get("plateau_target_mode") == "Typed":
            base = self.get("plateau_target")
        elif self.get("plateau_target_mode") == "Pick from selection":
            from .terrain import selection_ground
            base = selection_ground(self.session.map_document, self.hub.objects.selected_ids())
            if base is None:
                return None
        elif self.picked is not None:
            base = self.picked
        elif self.points:
            base = self._ground(*self.points[0])
        else:
            return None
        return shaping.tier_snap(base, self.get("plateau_tiers"))

    def plateau_spec(self) -> PlateauSpec | None:
        if self.tool() != "Plateau" or not self.points:
            return None
        if self.plateau_target() is None:
            return None
        return PlateauSpec(tuple(self.points), self.plateau_target(), self.get("plateau_border"),
                           PLATEAU_MODES[self.get("plateau_mode")])

    def _update(self, outline_only: bool = False) -> None:
        doc = self.session.map_document
        tool = self.tool()
        overlay, self._spec = None, None
        if self.points and tool is not None and doc is not None and doc.heights is not None:
            if tool == "Ramp":
                overlay = self._ramp_preview(doc, outline_only)
            elif tool in OUTLINE_TOOLS:
                closed = len(self.points) > 2 and not self.lasso
                overlay = ShapeOverlay(outline=tuple(self.points) + ((self.points[0],) if closed else ()))
            else:
                spec = self.plateau_spec()
                self._spec = spec
                drawing = outline_only or self.lasso or len(set(self.points)) < 3
                overlay = ShapeOverlay(outline=tuple(self.points) + ((self.points[0],) if len(self.points) > 2
                                                                     and not self.lasso else ()),
                                       surface=None if drawing or spec is None else self._predicted(doc, spec))
        overlay = self._images(overlay)
        if overlay != self._preview:
            self._preview = overlay
            self.preview_changed.emit()
        self.request_refresh()

    def _ramp_preview(self, doc: MapDocument, outline_only: bool) -> ShapeOverlay:
        spec = self.ramp_spec()
        if spec is None:
            return ShapeOverlay(handles=tuple(self.points))
        steep = ()
        mode = self.get("keep_walkable")
        if mode == "Lengthen" and not outline_only:
            longer, found = shaping.lengthen(spec, doc.heights, doc.height_scale)
            if found and longer != spec:
                moved = longer.start if longer.start != spec.start else longer.end
                height = longer.h0 if longer.start != spec.start else longer.h1
                ground = self._ground(*moved)
                length = math.hypot(longer.end[0] - longer.start[0], longer.end[1] - longer.start[1])
                text = f"Ramp lengthened to {length:.0f} units by the {RULE}"
                if abs(ground - height) > END_MISMATCH:
                    text += (f"; the terrain at the moved end is {abs(ground - height):.1f} units "
                             "from its height (smooth it or move the end)")
                    self.report("warning", text)
                else:
                    self.report("info", text)
                spec = longer
            elif not found:
                self.report("warning", f"No walkable length within 4 times the ramp by the {RULE}")
                steep = self._steep_points(spec, doc)
        elif mode == "Warn" and not outline_only:
            steep = self._steep_points(spec, doc)
            if steep:
                self.report("warning", f"{len(steep)} vertices Steep by the {RULE}")
        self._spec = spec
        handles = (spec.start, spec.end)
        # The predicted surface hides while an end is dragged (outline only).
        return ShapeOverlay(outline=shaping.ramp_outline(spec), handles=handles, steep=steep,
                            surface=None if outline_only else self._predicted(doc, spec))

    def _predicted(self, doc: MapDocument, spec: PlateauSpec | RampSpec) -> PredictedSurface:
        """The 3D views' predicted surface for ``spec``: the window and the
        blend Apply runs, sampled by shaping.predicted_surface. Rebuilt only
        when the spec or the terrain changes, never per hover."""
        key = (spec, self._edits, id(doc), self.mirror(), self.hub.height.filters(), doc.sidecar.protect)
        if self._surface is not None and self._surface[0] == key:
            return self._surface[1]
        if isinstance(spec, RampSpec):
            window, mode = shaping.ramp_window(spec, doc.heights.shape), "both"
        else:
            window, mode = shaping.plateau_window(spec, doc.heights.shape), spec.mode
        window, _images = self._mirrored(window, doc.heights.shape)
        window = self._masked(doc, window)
        surface = None
        if window is not None:
            new, _ = shaping.blend(doc.heights[window.rows, window.cols], window, doc.height_scale, mode)
            surface = shaping.predicted_surface(window, new, doc.height_scale)
        self._surface = (key, surface)
        return surface

    def _steep_points(self, spec: RampSpec, doc: MapDocument) -> tuple[tuple[float, float], ...]:
        """The vertices Apply would leave Steep by the rule. Under a live
        mirror, the combined window of every image blended into the terrain
        each image covers, so asymmetric terrain is judged where it lies."""
        window, _images = self._mirrored(shaping.ramp_window(spec, doc.heights.shape), doc.heights.shape)
        if window is None:
            return ()
        window, _new, steep = shaping.steep_in_window(window, doc.heights, doc.height_scale)
        rows, cols = np.nonzero(steep & (window.weight > 0))
        return tuple((float((window.cols.start + c) * 20), float((window.rows.start + r) * 20))
                     for r, c in zip(rows, cols))

    # -- commit --------------------------------------------------------------

    def _apply_protect(self, doc: MapDocument) -> bool:
        """Add the pending polygon as a protect region (X1): one undo entry,
        the planes untouched, the region kept in the sidecar."""
        points = shaping._distinct(self.points)
        if len(set(points)) < 3:
            self.report("warning", "Protect region not added: a protect region needs at least three "
                                   "distinct corners")
            return False
        from ..protection import protected_mask
        from ..sidecar import ProtectRegion
        count = int(protected_mask((ProtectRegion("", tuple(points)),), doc.heights.shape).sum())
        self.hub.end_stroke()
        try:
            added = self.hub.protect.add(points)
        except Exception as exc:
            self.report("error", f"Protect refused: {kernel.error_message(exc)}")
            return False
        self.cancel(quiet=True)
        if added:
            self.report("info", f"Protect region added ({count} vertices)")
        return added

    def fill_window(self, doc: MapDocument | None, family: str | None = None) -> Window | None:
        """The pending fill polygon's window (X2), combined with its live-mirror
        images; with ``family``, also through that family's mask filters and
        the protect regions. None under three distinct corners or off the map."""
        if doc is None or doc.heights is None or self.lasso:
            return None
        window = shaping.polygon_window(self.points, doc.heights.shape)
        window, _images = self._mirrored(window, doc.heights.shape)
        if window is not None and family is not None:
            window = masking.apply_to_window(doc, window, self.hub.by_id(family).filters())
        return window

    def _apply_fill(self, doc: MapDocument, tool: str) -> bool:
        """Fill texture or Fill passability: one plane write (one entry) of the
        slot or code inside the polygon and its images, masked and protected."""
        family, plane, setting = FILLS[tool]
        controller = self.hub.by_id(family)
        value = controller.get(setting)
        if family == "texture" and controller.refuse_locked(value):
            return False
        if len(set(shaping._distinct(self.points))) < 3:
            self.report("warning", f"{tool} not applied: a polygon needs at least three distinct corners")
            return False
        window = self.fill_window(doc, family)
        if window is None:
            self.report("warning", f"{tool} not applied: the polygon must lie on the map")
            return False
        hub = self.hub
        hub.end_stroke()
        try:
            hub.pending_window = ((window.rows, window.cols), plane)
            changed = brushes.fill_window(doc, window, plane, value, label=tool)
        except Exception as exc:
            self.report("error", f"{tool} refused: {kernel.error_message(exc)}")
            return False
        finally:
            hub.pending_window = None
        self.cancel(quiet=True)
        self.report("info", f"{tool}: {changed} vertices" if changed else f"{tool}: nothing to change")
        return bool(changed)

    def _window(self, doc: MapDocument) -> tuple[Window | None, str]:
        tool = self.tool()
        if tool == "Ramp":
            if len(self.points) < 2:
                return None, "Click the ramp's end point first"
            spec = self._spec if isinstance(self._spec, RampSpec) else self.ramp_spec()
            window = shaping.ramp_window(spec, doc.heights.shape)
            return window, "The ramp's ends must differ and lie on the map"
        spec = self.plateau_spec()
        if spec is None and self.points and self.plateau_target() is None:
            from .terrain import NO_SELECTION
            return None, NO_SELECTION
        if spec is None or len(set(spec.polygon)) < 3:
            return None, "A plateau needs at least three distinct corners"
        window = shaping.plateau_window(spec, doc.heights.shape)
        return window, "The plateau must lie on the map"

    def apply(self) -> bool:
        tool, doc = self.tool(), self._document()
        if tool is None or doc is None:
            self.report("warning", "Open an editable land map and choose Ramp or Plateau")
            return False
        if self.lasso or self.dragging is not None:
            return False
        if not self.points:
            self.report("warning", f"Click on the terrain to start a {tool}")
            return False
        if tool == "Protect":
            return self._apply_protect(doc)
        if tool == MASK_POLYGON_TOOL:
            return self._apply_mask(doc)
        if tool in FILLS:
            return self._apply_fill(doc, tool)
        window, reason = self._window(doc)
        if window is None:
            self.report("warning", f"{tool} not applied: {reason}")
            return False
        self.hub.end_stroke()
        # Live mirror (W4): one write over the union of the images, their
        # weights combined by maximum.
        window, images = self._mirrored(window, doc.heights.shape)
        window = self._masked(doc, window)
        window = shaping.expand(window, doc.heights.shape)
        rows, cols = window.rows, window.cols
        mode = PLATEAU_MODES[self.get("plateau_mode")] if tool == "Plateau" else "both"
        from ..terrain import sample_heights
        world = doc.heights.astype(np.float32) * doc.height_scale
        # Every object's height over the terrain, in one vectorised sample
        # (sample_height's arithmetic): about 2000 objects on a real map.
        objects = tuple(doc.objects)
        xy = np.array([o.position[:2] for o in objects], dtype=np.float64).reshape(-1, 2)
        ground = sample_heights(world, xy[:, 0], xy[:, 1]) if len(objects) else ()
        offsets = {o.objectid: o.position[2] - float(z) for o, z in zip(objects, ground)}
        hub = self.hub
        # One shell refresh for the commit: the window's actions and bindings
        # update once when it ends, not per notification and cancel.
        begin = getattr(hub.host, "_begin_shell_refresh", None)
        token = begin() if callable(begin) else None
        self._applying = True
        try:
            try:
                # No separate reseat preflight: apply_shape is one group, and a
                # refusal while staging the object moves rolls the whole shape back.
                heights, clamps = shaping.blend(doc.heights[rows, cols], window, doc.height_scale, mode)
                passability = None
                if self.get("update_passability") and doc.passability is not None:
                    full = doc.heights.copy()
                    full[rows, cols] = heights
                    # Each image's own area is reset, never the band between them.
                    old = doc.passability[rows, cols]
                    passability = old.copy()
                    for image in images:
                        part = shaping.expand(image, doc.heights.shape)
                        passability[part.rows.start - rows.start:part.rows.stop - rows.start,
                                    part.cols.start - cols.start:part.cols.stop - cols.start] = \
                            slope_rule.reset_region(doc.passability, full, part.rows, part.cols)
                    # The height mask gates the passability write as it gates
                    # the heights (judged on the terrain before the shape);
                    # _apply_plane keeps the protect regions.
                    filters = self.hub.height.filters()
                    if masking.active(filters):
                        allowed = masking.window_mask(doc, rows, cols, filters)
                        passability = np.where(allowed, passability, old).astype(old.dtype)
                # The views redraw the shape's window for the planes it writes.
                hub.pending_window = ((rows, cols), ("heights", "passability") if passability is not None
                                      else "heights")
                changed = doc.apply_shape(rows, cols, heights, label=tool, passability=passability,
                                          offsets=offsets, clamps=clamps)
            except Exception as exc:
                self.report("error", f"{tool} refused: {kernel.error_message(exc)}")
                return False
            finally:
                hub.pending_window = None
            self.cancel(quiet=True)
        finally:
            self._applying = False
            if token is not None:
                hub.host._end_shell_refresh(token)
        if not changed:
            self.report("info", f"{tool}: the terrain already has this shape")
            return False
        text = f"{tool} applied"
        if clamps:
            text += f"; {clamps} vertices clamped to the height range"
        if passability is not None:
            text += f"; passability set by the {RULE}"
        # The shell refresh above already updated the window's actions.
        self.report("info", text)
        return True
