"""Protect regions and the masked-vertex preview (X1).

The regions live in the map sidecar (P8-D4) and are drawn with the Protect
tool (Plateau's polygon input). This controller lists them, deletes them,
gives the views their outlines, and computes the brush preview's greyed
vertices: those a stamp at the cursor would leave unchanged because the
family's mask refuses them or a region protects them.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import Signal

from .. import brushes, masking, protection
from .base import ToolController
from .schema import Applicability, Command, Setting, StateSource
from .terrain import FAMILIES, family_of, view_tool

if TYPE_CHECKING:
    from . import Controllers
    from ..cinematic import CinematicDocument
    from ..document import MapDocument
    from ..replay import ReplayDocument

MASK_PREVIEW_POINTS = 2048


class ProtectController(ToolController):
    id = "protect"
    title = "Protect regions"
    attribute = "protect"
    rail = None
    overlay_changed = Signal()

    SETTINGS = (
        Setting("regions", object, (), "Protect regions", "Layers", 0, state_source=StateSource.RECORDS,
                editor_id="protect_regions", applicability=lambda c: c.availability(),
                tooltip="Polygons no height, texture or passability write may change (drawn with the "
                        "Protect tool; whole-map transforms are exempt and ask first)"),
    )
    COMMANDS = (
        Command("protect.draw", "Draw protect region", "draw", availability=lambda c: c.availability(),
                tooltip="Choose the Protect tool: click corners or Shift+drag a lasso, then Enter"),
        Command("protect.delete", "Delete region", "delete", availability=lambda c: c.selected_availability(),
                tooltip="Delete the selected protect region"),
        Command("protect.clear", "Delete all regions", "clear", availability=lambda c: c.any_availability(),
                tooltip="Delete every protect region (asks first)"),
    )

    def __init__(self, hub: Controllers) -> None:
        super().__init__(hub)
        self._masked = ()
        self._hover_key = None
        self._outlines = ((), True, ())
        self._mask_outline = (None, ())
        self._shown_regions = None
        self._selected = None       # the list's row: view state, not a setting

    def attached(self) -> None:
        self.hub.view.changed.connect(self._view_changed)
        self.session.document_edited.connect(self._document_changed)
        self.session.document_replaced.connect(self._document_changed)
        # The active family's mask polygon outline (row 1.7).
        self.hub.session_controller.changed.connect(self._mask_tool_changed)
        for family in FAMILIES:
            self.hub.by_id(family).changed.connect(self._mask_setting_changed)

    # -- regions -------------------------------------------------------------

    def _document(self) -> MapDocument | None:
        doc = self.session.map_document
        if doc is None or not doc.editable or doc.kind != "land" or doc.heights is None:
            return None
        return None if doc.sidecar.raw_top is not None else doc

    def availability(self) -> Applicability:
        doc = self.session.map_document
        if doc is not None and getattr(getattr(doc, "sidecar", None), "raw_top", None) is not None:
            from ..sidecar import UNREADABLE_TEXT
            return Applicability.when(False, UNREADABLE_TEXT)
        return Applicability.when(self._document() is not None,
                                  "Protect regions need an editable land map (space maps have no heights)")

    def regions(self) -> tuple:
        doc = self.session.map_document
        sidecar = getattr(doc, "sidecar", None)
        return sidecar.protect if sidecar is not None else ()

    def record_value(self, name: str) -> tuple:
        if name == "regions":
            return self.regions()
        return self._values[name]

    def select(self, index: int | None) -> None:
        """The protect list's current row (None for no row)."""
        index = index if isinstance(index, int) and index >= 0 else None
        if index != self._selected:
            self._selected = index
            self.request_refresh()

    def selected_index(self) -> int | None:
        index = self._selected
        return index if isinstance(index, int) and 0 <= index < len(self.regions()) else None

    def selected_availability(self) -> Applicability:
        return Applicability.when(self._document() is not None and self.selected_index() is not None,
                                  "Select a protect region in the list")

    def any_availability(self) -> Applicability:
        return Applicability.when(self._document() is not None and bool(self.regions()),
                                  "This map has no protect regions")

    def region_texts(self) -> tuple:
        """One row per region: "Region n: k corners, m vertices"."""
        doc = self.session.map_document
        shape = None if doc is None or doc.heights is None else doc.heights.shape
        texts = []
        for region in self.regions():
            mask = protection.protected_mask((region,), shape) if shape is not None else None
            count = 0 if mask is None else int(mask.sum())
            texts.append(f"{region.name}: {len(region.polygon)} corners, {count} vertices")
        return tuple(texts)

    def draw(self):
        return self.hub.session_controller.set("tool", "Protect")

    def add(self,
            polygon: list[tuple[float, float]] | tuple[tuple[int, int], tuple[int, int], tuple[int, int]]) -> bool:
        """A new region from a closed polygon, as one undo entry."""
        doc = self._document()
        if doc is None:
            return False
        return protection.add_region(doc, polygon)

    def delete(self) -> bool:
        doc, index = self._document(), self.selected_index()
        if doc is None or index is None:
            return False
        regions = list(doc.sidecar.protect)
        name = regions.pop(index).name
        changed = doc.set_sidecar(replace(doc.sidecar, protect=tuple(regions)), label="Delete protect region")
        self.select(None)
        if changed:
            self.report("info", f"Deleted {name}")
        return changed

    def clear(self) -> bool:
        doc = self._document()
        if doc is None or not doc.sidecar.protect:
            return False
        count = len(doc.sidecar.protect)
        if not self.prompts.confirm("Delete protect regions",
                                    f"Delete all {count} protect regions? This can be undone."):
            return False
        changed = doc.set_sidecar(replace(doc.sidecar, protect=()), label="Delete protect regions")
        self.select(None)
        return changed

    # -- outlines ------------------------------------------------------------

    def outlines(self) -> tuple:
        """Closed world polylines of the regions; empty when the layer is off."""
        regions = self.regions()
        visible = bool(self.hub.view.get("protect_visible"))
        key = (regions, visible)
        if self._outlines[:2] != key:
            lines = tuple(tuple(r.polygon) + (r.polygon[0],) for r in regions if r.polygon) if visible else ()
            self._outlines = (*key, lines)
        return self._outlines[2]

    def mask_outlines(self) -> tuple:
        """The closed outline of the mask polygon of the family whose mask
        the current tool uses (row 1.7); empty when it has none."""
        from .terrain import _mask_tools
        tool = self.hub.tool()
        family = next((f for f in FAMILIES if tool in _mask_tools(f)), None)
        polygon = self.hub.by_id(family).get("mask_polygon") if family is not None else ()
        if self._mask_outline[0] != polygon:
            self._mask_outline = (polygon, (tuple(polygon) + (polygon[0],),) if polygon else ())
        return self._mask_outline[1]

    def _mask_tool_changed(self, name: str) -> None:
        if name == "tool" and any(self.hub.by_id(f).get("mask_polygon") for f in FAMILIES):
            self.overlay_changed.emit()

    def _mask_setting_changed(self, name: str) -> None:
        if name == "mask_polygon":
            self._hover_key = None
            self.overlay_changed.emit()

    def _view_changed(self, name: str) -> None:
        if name == "protect_visible":
            self.overlay_changed.emit()

    def _document_changed(self, kind: str, _document: CinematicDocument | MapDocument | ReplayDocument | None) -> None:
        if kind != "map":
            return
        regions = self.regions()
        if regions is self._shown_regions:
            return          # a brush stamp: the regions and outlines stand
        self._shown_regions = regions
        self._hover_key = None
        if self._selected is not None and not (0 <= self._selected < len(regions)):
            self._selected = None
        self.overlay_changed.emit()
        self.changed.emit("regions")

    # -- the masked-vertex preview (Decision 16) -----------------------------

    def masked_points(self) -> tuple:
        return self._masked

    def _set_masked(self, points: tuple) -> None:
        if points != self._masked:
            self._masked = points
            self.overlay_changed.emit()

    def hover(self, x: float, y: float) -> None:
        """Grey the vertices a stamp centred under the cursor would not
        change (mask or protection), for the active brush tool."""
        hub = self.hub
        tool = hub.tool()
        family = family_of(tool)
        doc = self.session.map_document
        if (family is None or view_tool(hub) != tool or tool not in FAMILIES[family] or doc is None or not doc.editable
                or doc.heights is None or not (math.isfinite(x) and math.isfinite(y))):
            self._hover_key = None
            self._set_masked(())
            return
        filters = hub.by_id(family).filters()
        protected = doc.protected
        if not masking.active(filters) and protected is None:
            self._hover_key = None
            self._set_masked(())
            return
        brush = hub.brush_for(tool)
        mirror = hub.session_controller.mirror_mode()
        ix, iy = round(x / 20.0), round(y / 20.0)
        key = (ix, iy, brush, filters, mirror, doc.revision, id(doc))
        if key == self._hover_key:
            return
        self._hover_key = key
        rows, cols, weight = brushes.mirrored_window(brush, (ix * 20.0, iy * 20.0), doc.width, doc.height, mirror)
        if not weight.size:
            self._set_masked(())
            return
        keep = masking.window_mask(doc, rows, cols, filters)
        if protected is not None:
            keep = keep & ~protected[rows, cols]
        ys, xs = np.nonzero((weight > 0) & ~keep)
        step = max(1, math.ceil(len(ys) / MASK_PREVIEW_POINTS))
        ys, xs = ys[::step], xs[::step]
        self._set_masked(tuple(zip(((xs + cols.start) * 20.0).tolist(), ((ys + rows.start) * 20.0).tolist())))
