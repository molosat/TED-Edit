"""World +y-up raster view; emitted coordinates stay in the stored grid frame."""

import math
from collections.abc import Iterable, Set
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from ..original_brushes import TED_EDIT_STYLE
from PySide6.QtCore import QEvent, QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QImage, QKeyEvent, QKeySequence, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap, QPolygonF,
                           QTransform, QWheelEvent)
from PySide6.QtWidgets import (QGraphicsItem, QGraphicsPathItem, QGraphicsPixmapItem, QGraphicsPolygonItem,
                               QGraphicsRectItem, QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView,
                               QStyle, QStyleOptionGraphicsItem, QWidget)

from ..camera_bookmarks import MAX_2D_WHEEL_SCALE_FACTOR, MIN_2D_WHEEL_SCALE_FACTOR
from ..replay import ReplayDocument
from ..d3d.overlays import PLACED_SPLINE_COLOUR
from ..controllers.cinematic_tools import CinematicOverlays
from ..drop_zones import CAPTURE, COLOURS, ZoneOverlay
from ..replay_preview import ReplayPreview
from ..model import MapModel, ObjectInfo
from ..object_layers import EMPTY_FOCUS, LayerFocus
from ..overlay_shapes import (
    CinematicGuideCache,
    GameplayGuideCache,
    Marker,
    PointWorld,
    PointXY,
    Polyline,
    RangeRing,
    SelectionBox,
    ShapeRole,
    WorldBounds,
    ZoneCell,
    balance_path_shapes,
    boundary_shapes,
    brush_overlay_shapes,
    feature_tool_guide_key,
    feature_tool_shapes,
    gameplay_guide_key,
    ground_shape_colours,
    object_tool_shapes,
    ordered_bounds,
    placement_ghost_shapes,
    selection_box_for_object,
    selection_shapes,
    selection_paths_px,
    spline_shapes,
)
from ..overlay_style import (HALF_RATIO, MODERN_STYLE, UNFOCUSED_MARKER_OPACITY_RATIO, OverlayStyle,
                             OverlayStyleName, apply_opacity, validate_overlay_style)
from ..symmetry import MirrorOverlay
from ..terrain import CELL_SIZE
from ..terrain_surface import D3D
from ..features import PendingTrack
from ..feature_preview import decal_image, track_image
from ..raster import RGBA, grid_to_world, world_to_grid
from .overlay_painter import (
    paint_band,
    paint_brush_dot,
    paint_ghost,
    paint_ground_path,
    paint_guide_mark,
    paint_handle,
    visible_axis_dashes,
)
from .viewport_input import FeatureOverlays, ObjectOverlays, ViewportInput

if TYPE_CHECKING:
    from ..controllers.schema import Command, Registry
    from ..balance import BalanceOverlay
    from ..controllers.bounds import BoundsOverlay
    from ..d3d.objects import ObjectAssets
    from ..paths import PathOverlay
    from ..shaping import ShapeOverlay
    from ..space_guides import ArrivalOverlay
    from ..symmetry import MirrorOverlay


class FeaturePixmapItem(QGraphicsPixmapItem):
    """Blend the preview with the map already painted beneath it."""

    def __init__(self, pixmap, composition):
        super().__init__(pixmap)
        self.composition = composition

    def paint(self, painter, option, widget=None):
        painter.save()
        painter.setCompositionMode(self.composition)
        super().paint(painter, option, widget)
        painter.restore()


REPLAY_OVERLAY_Z = 16
# One pen and brush per look, shared by every marker: setPen and setBrush
# copy them, and parsing a colour string per object was most of a big
# map's marker build (2000 markers: 62 -> 17 ms).
MARKER_PEN = QPen(QColor("#20252d"), 1.5)
PROTECT_COLOUR = "#ffb000"     # protect region outlines (X1)
TRACK_OUTLINE_COLOUR = "#5bddf6"
MASK_POLYGON_COLOUR = "#40a0ff"   # the active family's mask polygon (row 1.7)
FOOTPRINT_SELECTED_COLOUR = "#ffff00"   # the selected objects' footprint cells (X3)
DECAL_OUTLINE_COLOUR = "#f8a866"
DECAL_SELECTED_PEN_WIDTH_PX = 3.0
DECAL_PEN_WIDTH_PX = 1.5
REINFORCEMENT_RING_WIDTH_PX = 1.5
LEGACY_GESTURE_REPAINT_MARGIN_PX = 3
FIELD_MIDPOINT_RADIUS_PX = 3
FIELD_HANDLE_RADIUS_PX = 5
FIELD_MIN_VIEW_SCALE = 1e-6


def _tint_layers():
    """(z, opacity) of each X6 tint pixmap: Openness between the slope heat
    map (0.5) and the footprints (0.55), Symmetry differences above them and
    the checkpoint differences (X8) above them, as the 3D views draw them,
    and the generator previews (X10: erosion's cut and fill, the auto-paint
    slots) on top."""
    from .. import checkpoints, openness, symmetry_check
    return {"openness": (0.52, openness.OPACITY_2D), "symmetry": (0.6, symmetry_check.OPACITY_2D),
            "checkpoint": (0.62, checkpoints.OPACITY_2D), "erosion": (0.64, 0.6), "autopaint": (0.65, 0.6)}


TINT_LAYERS = _tint_layers()
BOUNDS_COLOUR = "#ffff00"        # the playable rectangle (X6), the 3D BOUNDARY_COLOUR
BOUNDS_Z = 19
OUTSIDE_DIM_Z = 0.7
OUTSIDE_DIM_ARGB = 0xFF000000
VIEW_FOOTPRINT_COLOUR = "#eedd89"   # the tactical preview's view footprint (M11), the minimap frustum's colour
VIEW_FOOTPRINT_Z = 19.5
OUTSIDE_COLOUR = "#ff2828"       # objects outside the bounds while the handles are on (X6)
MASKED_COLOUR = "#9a9a9a"      # brush vertices a mask or a region keeps (X1)
PATH_COLOUR = "#40ffa0"        # a stored or pending path's curve (X4)
PATH_EDGE_COLOUR = "#208060"   # its recipe's edges (X4)
MARKER_SELECTED_PEN = QPen(QColor("#ffff00"), 2.5)
MARKER_Z = 10
MARKER_SELECTED_Z = 11
MARKER_BRUSHES = {True: QBrush(QColor("#f5a742")), False: QBrush(QColor("#e9eff7"))}
FOCUS_FRAME_PADDING_GRID = 2.0
MARKER_FLAGS = (QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
                | QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)


def heading_tip(point, heading, length):
    """The end of a heading tick of ``length`` scene units from ``point``.
    Heading 0 faces world +y and 90 faces -x (counter-clockwise, as
    placement_tools.facing_angle and the 3D views); scene y is world -y."""
    angle = math.radians(heading)
    return point + QPointF(-length * math.sin(angle), -length * math.cos(angle))


class ObjectMarker(QGraphicsPathItem):
    def __init__(self, row: int, model: MapModel, type_name: str | None = None) -> None:
        obj = model.objects[row]
        path = QPainterPath()
        if obj.has_team_entry:
            path.addRect(-4, -4, 8, 8)
        else:
            path.addEllipse(-4, -4, 8, 8)
        path.moveTo(0, 0)
        path.lineTo(heading_tip(QPointF(0, 0), obj.rotation[2], 11))
        super().__init__(path)
        self._uses_legacy_selection = True
        self.setData(0, row)
        self.setData(1, obj)
        gx, gy = world_to_grid(*obj.position[:2])
        self.setPos(gx, -gy)
        self.setBrush(MARKER_BRUSHES[bool(obj.has_team_entry)])
        # Reserve bounds for the widest stroke and let Qt paint its Legacy selection frame.
        self.setPen(MARKER_SELECTED_PEN)
        self.setFlags(MARKER_FLAGS)
        self.setZValue(MARKER_Z)
        if type_name is None:
            type_name = f"0x{obj.type_crc:08X}"
        self.setToolTip(f"Object {obj.objectid} | {type_name}")

    def set_legacy_selection(self, uses_legacy_selection: bool) -> None:
        self._uses_legacy_selection = uses_legacy_selection
        if self.isSelected():
            self.update()

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        is_selected = self.isSelected()
        uses_selected_pen = is_selected and self._uses_legacy_selection
        if not self._uses_legacy_selection and is_selected:
            option = QStyleOptionGraphicsItem(option)
            option.state &= ~QStyle.StateFlag.State_Selected
        if uses_selected_pen and option.state & QStyle.StateFlag.State_Selected:
            # Legacy: Qt draws its dashed selection frame only in the base paint.
            super().paint(painter, option, widget)
            return
        painter.setPen(MARKER_SELECTED_PEN if uses_selected_pen else MARKER_PEN)
        painter.setBrush(self.brush())
        painter.drawPath(self.path())


# Type checks keep the real class even where a factory replaces ObjectMarker.
_MARKER_CLASS = ObjectMarker

FEATURE_FAMILIES = ("decals", "tracks", "zones")
# Equal Z values stack by insertion order: a small step per family keeps the
# full rebuild's order (decals, tracks, zones) when one family is rebuilt.
FAMILY_Z = {"decals": 0.0, "tracks": 1e-4, "zones": 2e-4}
FEATURE_PICK_DATA = 2
FEATURE_KIND_DATA = 3
# Zone items stack by zone index within their layer (a full rebuild's
# insertion order), so a zone rebuilt alone after an edit is not drawn over
# the zones after it.
ZONE_INDEX_Z = 1e-9


def zone_z(base, index):
    """The Z value of a zone item on layer ``base`` (4 cells, 4.5 selected
    cells, 5 markers and connections) for the zone at ``index``."""
    return base + FAMILY_Z["zones"] + index * ZONE_INDEX_Z


class MapView(QGraphicsView):
    is_2d = True
    centre_camera_requested = Signal(float, float)
    # Alt keys (X8, P8-D10): world x, y of an Alt+click under a family tool,
    # and whole Alt+wheel notches (True: Alt+Shift, the size).
    terrain_pick_requested = Signal(float, float)
    brush_wheel_requested = Signal(int, bool)
    cursor_moved = Signal(float, float)
    object_selected = Signal(int)
    stroke_started = Signal(float, float)
    # MapView emits press hits; MainWindow._begin_stroke forwards them to StrokeEngine.begin.
    original_stroke_started = Signal(float, float, str)
    # MapView emits timer ticks; StrokeEngine.hold listens through MainWindow wiring.
    original_repeat_requested = Signal(int)
    stroke_moved = Signal(float, float)
    stroke_finished = Signal()
    brush_resize_requested = Signal(int)
    selection_changed = Signal(object)
    object_drag_started = Signal(float, float)
    object_drag_moved = Signal(float, float, bool)
    object_drag_finished = Signal()
    place_requested = Signal(float, float)
    placement_preview_requested = Signal(float, float, float, float, bool)
    placement_gesture_requested = Signal(float, float, float, float, bool)
    rotation_requested = Signal(float)
    feature_selected = Signal(str, int, int)
    decal_place_requested = Signal(float, float)
    decal_move_requested = Signal(int, float, float)
    decal_select_requested = Signal(int, bool)   # index (-1 clears), Ctrl toggle
    track_placement_changed = Signal(bool, int)
    track_point_requested = Signal(float, float, bool)   # world x, y; True starts a track
    zone_cells_requested = Signal(int, str, object)
    zone_connect_requested = Signal(int, int)
    zone_centre_requested = Signal(int, float, float)
    zone_ctrl_requested = Signal(float, float)   # world x, y: create, move centre or select (H14, H16)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor("#30353d"))
        self.setMouseTracking(True)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._content_rect = QRectF(-50, -50, 100, 100)
        self._pan_position = None
        self._raster = None
        self._slope_item = None       # the slope heat map (X2), over the raster
        self._slope_image = None
        self._footprint_item = None   # the footprints (X3), over the slope heat map
        self._footprint_image = None
        self._footprint_squares = None   # (selection, QPainterPath) of the highlighted cells
        self._arrival_paths = None       # (ArrivalOverlay, {colour: QPainterPath} lines, circles) (M9)
        self._zone_paths = None          # (ZoneOverlay, {kind: QPainterPath}) (E4, E12)
        self._tint_items = {}            # X6: key -> QGraphicsPixmapItem (TINT_LAYERS)
        self._bounds_item = None         # X6: the playable rectangle
        self._view_footprint_item = None  # M11: the tactical preview's view footprint
        self._bounds_shown = None        # the bounds it shows
        self._outside_dim_visible = False
        self._outside_dim_item: QGraphicsPathItem | None = None
        self._outside_dim_ground: QRectF | None = None
        self._tint_images = {}           # X6: key -> the QImage shown
        self._outline = None
        self._brush = None
        self.selection_assets: ObjectAssets | None = None
        self._centring = False          # the button of an Alt centre (E11) or an Alt pick or centre (X8)
        self._gesture_button = None     # the button that owns the held gesture (one at a time)
        self._wheel_rest = 0            # Alt+wheel angleDelta short of a whole notch (X8)
        self._range_rings = ()          # ((x, y, z), radius) Object ranges rings (X8)
        self._range_ring_paths: tuple[tuple[QRectF, QPainterPath], ...] = ()
        self._visible_range_key: tuple[QRectF, QTransform] | None = None
        self._visible_range_path = QPainterPath()
        self._grid_step = None          # View > Grid's step in world units, or None (X8)
        self._reference_item = None     # the reference image's pixmap item (X8), z 0.4
        self._reference_image = None    # the QImage it shows
        self._drawing = False
        from ..original_brushes import REPEAT_INTERVAL_MS
        from PySide6.QtCore import QTimer
        self._original_repeat_timer = QTimer(self)
        self._original_repeat_timer.setInterval(REPEAT_INTERVAL_MS)
        self._original_repeat_timer.timeout.connect(lambda: self.original_repeat_requested.emit(REPEAT_INTERVAL_MS))
        self._cursor_point = None
        self.object_tool = "Select"
        self.objects_editable = False
        self.decal_placement = False
        self.decal_selection = ()
        self.pending_track = PendingTrack()
        self._pending_track_item = None
        self._decal_drag = None
        self.zone_mode = ""
        self.zone_index = -1
        self.zone_brush = "Circle"
        self.zone_radius = 0
        self._zone_drag = None
        self._zone_owners = {}
        self._zone_grid = (0, 0)
        self._object_drag = False
        self._placement_drag = None
        self._placement_preview = None
        self._placement_marks: tuple[tuple[PointXY, ...], float] | None = None
        self.markers: list[ObjectMarker] = []
        self._raised_markers: set[ObjectMarker] = set()
        self._type_names: dict[int, str] = {}
        # The object each marker shows, in self.markers order (a Python-side
        # copy of marker.data(1), read without crossing into Qt).
        self._marker_objects = []
        self._objects_visibility = None   # (visible, opacity, hidden) last applied to every marker
        self._layer_focus: LayerFocus = EMPTY_FOCUS
        self._focus_brushes: dict[str, QBrush] = {}
        self._draft_hidden_objects: frozenset[int] = frozenset()
        self._overlay_style: OverlayStyleName = "legacy"
        self.space_grid = None
        self.space_boundary = None
        self.cinematic_items = []
        self.cinematic_key_markers = []
        self._cinematic_eye = None   # (marker, sight line or None) of the current eye
        self._cinematic_signature = None   # what the path and key items were built from
        self._cinematic_drag_item: QGraphicsPathItem | None = None
        self.replay_items = []
        self.replay_state_items: list[QGraphicsSimpleTextItem] = []
        self.replay_markers = []
        self.feature_items = {name: [] for name in ("decals", "tracks", "zones")}
        self._feature_model = None
        self._feature_atlas = None
        self._track_textures = {}
        self._preview_cache = {}
        self._preview_cap = 512
        self._feature_states = {}
        self._feature_selection = None
        self.scene().selectionChanged.connect(self._selection_changed)
        self._object_overlays = ObjectOverlays()
        self._feature_overlays = FeatureOverlays()
        self._object_tool_shapes: tuple[Polyline | Marker, ...] = ()
        self._feature_tool_shapes: tuple[Polyline | Marker, ...] = ()
        self._balance_shapes: tuple[Polyline, ...] = ()
        self._balance_shapes_for: BalanceOverlay | None = None
        self._gameplay_guides = GameplayGuideCache(D3D)
        self._gameplay_shapes: tuple[Polyline | Marker, ...] = ()
        self._projected_tool_sources: tuple[tuple[Polyline | Marker, ...], ...] = ()
        self._projected_tool_transform: QTransform | None = None
        self._projected_tool_polygons: dict[int, QPolygonF] = {}
        self._cinematic_guides = CinematicGuideCache(D3D, is_map=True)
        self._cinematic_overlays = CinematicOverlays()
        self._cinematic_path_shapes: tuple[Polyline, ...] = ()
        self._cinematic_moving_lines: tuple[Polyline, ...] = ()
        self._cinematic_key_shapes: tuple[Polyline | Marker, ...] = ()
        self._cinematic_marker_shapes: tuple[Marker, ...] = ()
        self._cinematic_band_paths: dict[int, QPainterPath] = {}
        self._mirror_dash_key: tuple[object, ...] | None = None
        self._mirror_dashes: dict[tuple[PointWorld, ...], tuple[QPolygonF, ...]] = {}
        self._selection_gesture_paths_px: tuple[tuple[PointXY, ...], ...] = ()
        self._drag_preview = {}
        self.object_input = None

    @property
    def objects_controller(self):
        return getattr(self, "_objects_controller", None)

    @objects_controller.setter
    def objects_controller(self, controller):
        self._objects_controller = controller
        if self.object_input is None:
            self.object_input = ViewportInput(self, controller.hub)
        else:
            self.object_input.bind_controllers(controller.hub)
        self.object_input.set_effective_tool(self.object_tool)

    @property
    def object_tool(self):
        return getattr(self, "_object_tool", "Select")

    @object_tool.setter
    def object_tool(self, tool: str) -> None:
        previous: str = self.object_tool
        self._object_tool = tool
        if getattr(self, "object_input", None) is not None:
            self.object_input.set_effective_tool(tool)
            if self._overlay_style == "modern" and "Decals" in (previous, tool):
                self.set_decal_selection(self.decal_selection)
            if self._overlay_style == "modern" and "Tracks" in (previous, tool):
                self._sync_track_guide_items()

    def _objects_active(self):
        return self.object_input is not None and self.object_tool in ("Select", "Place")

    def _cinematics_active(self):
        """Phase 5 (Decision 13): the Cinematics tool's marker gestures run
        through the shared router, as the object tools do."""
        return self.object_input is not None and self.object_tool == "Cinematics"

    def set_slope_image(self, image):
        """The slope heat map (X2): one pixmap item over the raster at
        OPACITY_2D, placed as the raster is; None removes it."""
        from ..slope_map import OPACITY_2D
        self._slope_image = image
        self._slope_item = self._overlay_pixmap(self._slope_item, image, 0.5, OPACITY_2D)

    def set_footprint_image(self, image):
        """The footprints (X3): one pixmap item over the slope heat map at
        footprints.OPACITY_2D, placed as the raster is; None removes it."""
        from ..footprints import OPACITY_2D
        self._footprint_image = image
        self._footprint_item = self._overlay_pixmap(self._footprint_item, image, 0.55, OPACITY_2D)

    def set_tint_image(self, key, image):
        """An X6 tint layer (Openness, Symmetry differences): one pixmap item
        per key at its TINT_LAYERS z and opacity, placed as the raster is;
        None removes it."""
        z, opacity = TINT_LAYERS[key]
        if image is None:
            self._tint_images.pop(key, None)
        else:
            self._tint_images[key] = image
        item = self._overlay_pixmap(self._tint_items.get(key), image, z, opacity)
        if item is None:
            self._tint_items.pop(key, None)
        else:
            self._tint_items[key] = item

    def show_playable_bounds(self, bounds: WorldBounds | None) -> None:
        """Keep world bounds for the Modern band and the Legacy yellow item."""
        self._bounds_shown = bounds
        self._sync_outside_dim()
        if self._overlay_style == "modern":
            self.viewport().update()
        item = self._bounds_item
        if item is None:
            item = self._bounds_item = QGraphicsRectItem()
            pen = QPen(QColor(BOUNDS_COLOUR), 1)
            pen.setCosmetic(True)
            item.setPen(pen)
            item.setBrush(Qt.BrushStyle.NoBrush)
            item.setZValue(BOUNDS_Z)
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self.scene().addItem(item)
        if bounds is None:
            item.setVisible(False)
            return
        (x0, y0), (x1, y1) = bounds
        item.setRect(
            QRectF(
                min(x0, x1) / CELL_SIZE,
                -max(y0, y1) / CELL_SIZE,
                abs(x1 - x0) / CELL_SIZE,
                abs(y1 - y0) / CELL_SIZE,
            )
        )
        item.setVisible(self._overlay_style == "legacy")

    def set_outside_dim_visible(self, visible: bool) -> None:
        if visible != self._outside_dim_visible:
            self._outside_dim_visible = visible
            self._sync_outside_dim()

    def _sync_outside_dim(self) -> None:
        ground: QRectF | None = self._outside_dim_ground
        bounds: WorldBounds | None = self._bounds_shown
        is_visible: bool = self._outside_dim_visible and self._overlay_style == "modern"
        item: QGraphicsPathItem | None = self._outside_dim_item
        if not is_visible or ground is None or bounds is None:
            if item is not None:
                item.hide()
            return
        if item is None:
            item = QGraphicsPathItem()
            item.setZValue(OUTSIDE_DIM_Z)
            item.setPen(Qt.PenStyle.NoPen)
            item.setBrush(
                QColor.fromRgba(
                    apply_opacity(OUTSIDE_DIM_ARGB, MODERN_STYLE.outside_dim_ratio)
                )
            )
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self.scene().addItem(item)
            self._outside_dim_item = item
        (left, bottom), (right, top) = ordered_bounds(bounds)
        playable = QPainterPath()
        playable.addRect(
            QRectF(
                QPointF(left / CELL_SIZE, -top / CELL_SIZE),
                QPointF(right / CELL_SIZE, -bottom / CELL_SIZE),
            )
        )
        terrain = QPainterPath()
        terrain.addRect(ground)
        item.setPath(terrain.subtracted(playable))
        item.show()

    def show_view_footprint(self, polygon):
        """The tactical preview's view footprint (M11, Decision 9): the z = 0
        polygon [(x, y), ...] in world units as a cosmetic 1.5 px outline at
        z 19.5 that takes no mouse button; None hides it."""
        item = self._view_footprint_item
        if item is None:
            if polygon is None:
                return
            item = self._view_footprint_item = QGraphicsPolygonItem()
            pen = QPen(QColor(VIEW_FOOTPRINT_COLOUR), 1.5)
            pen.setCosmetic(True)
            item.setPen(pen)
            item.setBrush(Qt.BrushStyle.NoBrush)
            item.setZValue(VIEW_FOOTPRINT_Z)
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self.scene().addItem(item)
        if polygon is None:
            item.setVisible(False)
            return
        item.setPolygon(QPolygonF([QPointF(x / 20, -y / 20) for x, y in polygon]))
        item.setVisible(True)

    def _overlay_pixmap(self, item, image, z, opacity):
        """``item`` showing ``image`` (created at ``z`` and ``opacity``), or
        None once removed for a None image."""
        if image is None:
            if item is not None:
                self.scene().removeItem(item)
            return None
        if item is None:
            item = self.scene().addPixmap(QPixmap())
            item.setZValue(z)
            item.setOpacity(opacity)
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        item.setPixmap(QPixmap.fromImage(image))
        item.setPos(-0.5, -image.height() + 0.5)
        return item

    def _gestures_active(self):
        """Phase 7 (Decision 4): Ramp, Plateau and Measure run through the shared router."""
        from ..controllers.terrain import GESTURE_SHAPE_TOOLS, PATH_TOOL
        return self.object_input is not None and self.object_tool in (*GESTURE_SHAPE_TOOLS, PATH_TOOL, "Measure")

    def _uses_original_stroke_input(self) -> bool:
        if self._brush is None or self.object_input is None:
            return False
        from ..controllers.terrain import family_of
        family: str | None = family_of(self.object_tool)
        if family not in ("height", "texture"):
            return False
        return self._brush.original_style != TED_EDIT_STYLE or self.object_input.controllers.by_id(family).get("cadence") == "Original"

    def _routed(self) -> bool:
        return self._objects_active() or self._cinematics_active() or self._gestures_active() or self._routes_tracks()

    def _routes_tracks(self) -> bool:
        is_modern_tracks: bool = self._overlay_style == "modern" and self.object_tool == "Tracks"
        return is_modern_tracks and self.object_input is not None

    def set_feature_overlays(self, overlays: FeatureOverlays) -> None:
        """The router's gesture overlays; 2D draws the shape preview (its
        decals, tracks and zones are scene items)."""
        old = self._feature_overlays
        if self.overlay_style == "modern" and self._zone_drag is not None:
            drag = self._zone_drag
            mode: str = "erase" if drag["mode"] == "erase_cells" else "paint"
            owners: dict[ZoneCell, int] = self._zone_owners
            if mode == "erase":
                index: int = drag["index"]
                _items, _groups, shared = self._zone_groups
                preview: frozenset[ZoneCell] = frozenset(
                    cell for cell in drag["cells"] if owners.get(cell) == index or index in shared.get(cell, ())
                )
            else:
                preview = frozenset(cell for cell in drag["cells"] if cell not in owners)
            overlays = replace(overlays, zone_preview=preview, zone_preview_mode=mode)
        self._feature_overlays = overlays
        if self._overlay_style == "modern" and feature_tool_guide_key(overlays) != feature_tool_guide_key(old):
            self._cache_feature_tool_shapes()
            self.viewport().update()
        if self.overlay_style == "modern" and gameplay_guide_key(overlays) != gameplay_guide_key(old):
            self._gameplay_shapes = tuple(shape for part in self._gameplay_guides.parts(overlays, None) for shape in part)
        if self._routes_tracks() and old.selected_track is not overlays.selected_track:
            self._sync_track_guide_items()
        if overlays.arrival is None:
            self._arrival_paths = None      # no paths kept for a hidden or absent layer
        if overlays.drop_zones is None:
            self._zone_paths = None
        if overlays.mirror != old.mirror:
            self.set_brush(self._brush)     # the outline's mirrored images (W4)
        if (overlays.shape != old.shape or overlays.measure != old.measure or overlays.mirror != old.mirror
                or overlays.stroke_line != old.stroke_line
                or overlays.balance is not old.balance or overlays.protect != old.protect
                or overlays.masked != old.masked or overlays.mask_polygon != old.mask_polygon
                or overlays.footprint_selection != old.footprint_selection
                or overlays.path is not old.path or overlays.bounds != old.bounds
                or overlays.arrival is not old.arrival or overlays.drop_zones is not old.drop_zones):
            self.viewport().update()

    def set_cinematic_overlays(self, state: CinematicOverlays) -> None:
        if self.object_input is not None:
            state = self.object_input.refresh_cinematic_hover_overlay(state)
        if state != self._cinematic_overlays:
            self._cinematic_overlays = state
            if self.overlay_style == "modern":
                self._cache_cinematic_guides()
                self.viewport().update()
        if self.overlay_style == "legacy":
            self._set_legacy_cinematic_drag(state.drag)

    def _set_legacy_cinematic_drag(self, drag: PointWorld | None) -> None:
        item: QGraphicsPathItem | None = self._cinematic_drag_item
        if drag is None:
            if item is not None and item.scene() is not None:
                self.scene().removeItem(item)
            self._cinematic_drag_item = None
            return
        if item is None or item.scene() is None:
            ring = QPainterPath()
            ring.addEllipse(-7, -7, 14, 14)
            pen = QPen(QColor("white"), 2)
            pen.setCosmetic(True)
            item = self.scene().addPath(ring, pen)
            item.setZValue(17)
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            self._cinematic_drag_item = item
        item.setPos(self._cinematic_point(drag))

    def _cache_cinematic_guides(self) -> None:
        paths, lines, keys, markers = self._cinematic_guides.shapes(self._cinematic_overlays, None)
        self._cinematic_moving_lines = lines
        self._cinematic_key_shapes = keys
        self._cinematic_marker_shapes = markers
        if paths is self._cinematic_path_shapes:
            return
        self._cinematic_path_shapes = paths
        self._cinematic_band_paths.clear()
        for shape in paths:
            assert shape.stroke_argb is not None, "A cinematic path needs its track colour"
            path: QPainterPath = self._cinematic_band_paths.setdefault(shape.stroke_argb, QPainterPath())
            points: QPolygonF = QPolygonF([self._cinematic_point(point) for point in shape.points_world])
            path.addPolygon(points)

    @property
    def mouse_capture_target(self):
        return self.viewport()

    def view_size(self):
        return self.viewport().width(), self.viewport().height()

    def request_frame(self):
        self.viewport().update()

    def set_hover(self, point):
        pass

    def pick_terrain(self, pos: QPointF) -> PointXY | None:
        ground: PointWorld | None = self.pick_ground(pos)
        return world_to_grid(*ground[:2]) if ground is not None else None

    def set_cursor_shape(self, shape):
        self.viewport().setCursor(shape)

    def pick_object_at(self, pos):
        marker = self._nearest_marker(pos)
        return marker.data(1).objectid if marker is not None else None

    def project(self, points: Iterable[PointWorld], *, fractional: bool = False) -> np.ndarray:
        if fractional:
            transform: QTransform = self.viewportTransform()
            pixels: list[QPointF] = [transform.map(QPointF(x / CELL_SIZE, -y / CELL_SIZE)) for x, y, _z in points]
            return np.array([(point.x(), point.y()) for point in pixels], dtype=float).reshape(-1, 2)
        return np.array([(p.x(), p.y()) for p in (self.mapFromScene(QPointF(x/20, -y/20))
                         for x, y, z in points)], dtype=float).reshape(-1, 2)

    def pick_ground(self, pos):
        return self._pick_ground(pos, allow_outside=False)

    def pick_ground_for_drag(self, pos):
        # Preserve raw displacement; resolve and clamp each object separately.
        return self._pick_ground(pos, allow_outside=True)

    def pick_ground_plane(self, pos):
        """Shape and Measure gestures: the plane under the cursor, unbounded."""
        return self._pick_ground(pos, allow_outside=True)

    def _pick_ground(self, pos, *, allow_outside):
        from ..terrain import sample_height
        point = self.mapToScene(pos.toPoint())
        x, y = point.x()*20, -point.y()*20
        model = self._feature_model
        if model is None:
            return None
        if model.heights is not None:
            bounds = (0., 0., (model.heights.shape[1]-1)*20., (model.heights.shape[0]-1)*20.)
        else:
            bounds = getattr(self, "_ground_bounds", None)
        if bounds is None:
            return None
        if not allow_outside and not (bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3]):
            return None
        return x, y, sample_height(model.heights, x, y)

    @property
    def overlay_style(self) -> OverlayStyleName:
        return self._overlay_style

    def set_overlay_style(self, name: str) -> None:
        style: OverlayStyleName = validate_overlay_style(name)
        if style == self._overlay_style:
            return
        self._overlay_style = style
        if style == "modern":
            self._cache_object_tool_shapes(self._object_overlays)
            self._cache_feature_tool_shapes()
            self._gameplay_shapes = tuple(
                shape for part in self._gameplay_guides.parts(self._feature_overlays, None) for shape in part
            )
            self._cache_range_ring_paths()
            self._cache_cinematic_guides()
            if self._placement_preview is not None:
                self.scene().removeItem(self._placement_preview)
                self._placement_preview = None
        elif self._placement_marks is not None:
            self.preview_placement(*self._placement_marks)
        self.set_decal_selection(self.decal_selection)
        if self.track_placement:
            self.sync_pending_track()
        self._sync_track_guide_items()
        for marker in self.markers:
            marker.set_legacy_selection(style == "legacy")
        for item in self.cinematic_items:
            item.setVisible(style == "legacy")
        for item in self.cinematic_key_markers:
            self._set_cinematic_key_style(item)
        self._set_legacy_cinematic_drag(self._cinematic_overlays.drag if style == "legacy" else None)
        if self._bounds_item is not None:
            self._bounds_item.setVisible(
                style == "legacy" and self._bounds_shown is not None
            )
        self._sync_outside_dim()
        self.set_brush(self._brush)
        self.viewport().update()

    def set_object_overlays(self, overlays: ObjectOverlays) -> None:
        previous, self._object_overlays = self._object_overlays, overlays
        if overlays.ghost is not None:
            _, point, heading = overlays.ghost
            self.preview_placement(overlays.line_preview or (point,), heading)
        elif self._placement_marks is not None:
            self.clear_placement_preview()
        # A hover that changes no overlay repaints nothing; the ghost's scene
        # item repaints itself. drawForeground draws the rest.
        if overlays == previous:
            return
        is_modern: bool = self._overlay_style == "modern"
        if is_modern:
            self._cache_object_tool_shapes(overlays)
        if (replace(overlays, marquee=None, lasso=(), prefab_ghosts=())
                == replace(previous, marquee=None, lasso=(), prefab_ghosts=())):
            # Only the marquee, the lasso (X3) or the prefab ghost (X5)
            # changed: repaint their boxes.
            region = None
            boxes = [rect for rect in (overlays.marquee, previous.marquee) if rect is not None]
            for lasso in (overlays.lasso, previous.lasso):
                if lasso:
                    xs, ys = [p[0] for p in lasso], [p[1] for p in lasso]
                    boxes.append((min(xs), min(ys), max(xs), max(ys)))
            margin_px: float = (MODERN_STYLE.line_px + MODERN_STYLE.outline_px + MODERN_STYLE.feather_px
                                if is_modern else LEGACY_GESTURE_REPAINT_MARGIN_PX)
            for x0, y0, x1, y1 in boxes:
                box = QRectF(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)).adjusted(
                    -margin_px, -margin_px, margin_px, margin_px
                )
                region = box if region is None else region.united(box)
            if overlays.prefab_ghosts != previous.prefab_ghosts:
                for ghosts in (overlays.prefab_ghosts, previous.prefab_ghosts):
                    box = self._ghost_box(ghosts)
                    if box is not None:
                        region = box if region is None else region.united(box)
            if region is not None:
                self.viewport().update(region.toAlignedRect())
            return
        self.viewport().update()

    def _cache_object_tool_shapes(self, overlays: ObjectOverlays) -> None:
        state: ObjectOverlays = replace(overlays, line_preview=(), ghost=None) if overlays.ghost is not None else overlays
        self._object_tool_shapes = (*object_tool_shapes(state, None, D3D), *placement_ghost_shapes(state))
        self._selection_gesture_paths_px = selection_paths_px(overlays)

    def _cache_feature_tool_shapes(self) -> None:
        state: FeatureOverlays = self._feature_overlays
        are_decals_visible, _opacity = self._feature_states.get("decals", (True, 1.0))
        if not are_decals_visible:
            state = replace(state, decal_footprint=(), decal_selection=())
        if not self.tracks_visible:
            state = replace(state, selected_track=None, track_active_index=None, track_drag=None)
        if state.balance is not self._balance_shapes_for:
            self._balance_shapes = balance_path_shapes(state.balance, None, D3D)
            self._balance_shapes_for = state.balance
        self._feature_tool_shapes = (*feature_tool_shapes(replace(state, balance=None), None, D3D), *self._balance_shapes)

    def _ghost_box(self, ghosts):
        """The view-pixel box of ``ghosts`` (each drawn as a dot and a
        heading tick), grown by 8 px; None for no ghosts."""
        if not ghosts:
            return None
        points = [self.mapFromScene(QPointF(x / 20, -y / 20)) for _, (x, y, _z), _h in ghosts]
        xs, ys = [p.x() for p in points], [p.y() for p in points]
        scale = max(self.transform().m11(), 1e-6)
        grow = 8 + 0.7 * scale
        return QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)).adjusted(-grow, -grow, grow, grow)

    def ground_height_at(self, x, y):
        from ..terrain import sample_height
        return sample_height(self._feature_model.heights if self._feature_model else None, x, y)

    def ground_heights_at(self, xs, ys):
        from ..terrain import sample_heights
        return sample_heights(self._feature_model.heights if self._feature_model else None, xs, ys)

    def set_object_drag_preview(self, positions):
        if positions != self._drag_preview:
            moved = set(positions) | set(self._drag_preview)
            self._drag_preview = dict(positions)
            # Only the markers that move or return; the scene repaints the
            # regions they leave and enter.
            for marker, obj in zip(self.markers, self._marker_objects):
                if obj.objectid in moved:
                    point = positions.get(obj.objectid, obj.position)
                    marker.setPos(point[0]/20, -point[1]/20)

    def set_range_rings(self, rings: Iterable[RangeRing]) -> None:
        rings = tuple(rings)
        if rings != self._range_rings:
            self._range_rings = rings
            if self.overlay_style == "modern":
                self._cache_range_ring_paths()
            self.viewport().update()

    def _cache_range_ring_paths(self) -> None:
        paths: list[tuple[QRectF, QPainterPath]] = []
        for (world_x, world_y, _height), radius_world in self._range_rings:
            if radius_world > 0 and all(map(math.isfinite, (world_x, world_y, radius_world))):
                radius: float = radius_world / CELL_SIZE
                path = QPainterPath()
                path.addEllipse(QPointF(world_x / CELL_SIZE, -world_y / CELL_SIZE), radius, radius)
                paths.append((path.controlPointRect(), path))
        self._range_ring_paths = tuple(paths)
        self._visible_range_key = None

    def range_rings(self):
        return self._range_rings

    def set_reference(self, image, placement):
        """The reference image (X8): one pixmap item at z 0.4 (over the raster,
        under the slope heat map), its corners on reference_image.corners in
        scene units, at the placement's opacity, taking no mouse button.
        ``image`` None removes it."""
        if image is None or placement is None:
            if self._reference_item is not None:
                if self._reference_item.scene() is self.scene():
                    self.scene().removeItem(self._reference_item)
                self._reference_item = self._reference_image = None
            return
        from ..reference_image import corners
        item = self._reference_item
        if item is None:
            item = self._reference_item = QGraphicsPixmapItem()
            item.setZValue(0.4)
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
            self.scene().addItem(item)
            self._reference_image = None
        if image is not self._reference_image:
            item.setPixmap(QPixmap.fromImage(image))
            self._reference_image = image
        w, h = image.width(), image.height()
        (tlx, tly), (trx, try_), _, (blx, bly) = corners(placement) / 20
        # Pixmap (0, 0) -> top-left, (w, 0) -> top-right, (0, h) -> bottom-left; scene y = -world y.
        item.setTransform(QTransform((trx - tlx) / w, (tly - try_) / w, (blx - tlx) / h, (tly - bly) / h,
                                     tlx, -tly))
        item.setOpacity(placement.opacity)
        item.setVisible(True)

    def reference_item(self):
        return self._reference_item

    def set_grid(self, step):
        """View > Grid (X8): lines every ``step`` world units across a land
        map (doubled until they are GRID_MIN_PIXELS apart); None for none."""
        step = None if step is None else float(step)
        if step != self._grid_step:
            self._grid_step = step
            self.viewport().update()

    def grid_step(self):
        return self._grid_step

    def _draw_grid(self, painter, rect):
        model = self._feature_model
        heights = getattr(model, "heights", None) if model is not None else None
        if self._grid_step is None or heights is None or getattr(model, "kind", "land") != "land":
            return
        from ..grid_lines import positions, screen_step
        rows, cols = heights.shape
        width, height = cols - 1, rows - 1                 # scene units: world / 20
        step = screen_step(self._grid_step, self.transform().m11() / 20) / 20
        left, right = max(0.0, rect.left()), min(float(width), rect.right())
        top, bottom = max(0.0, -rect.bottom()), min(float(height), -rect.top())   # grid y = -scene y
        if left > right or top > bottom:
            return
        pen = QPen(QColor(255, 255, 255, 70), 1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        for x in positions(step, width):
            if left <= x <= right:
                painter.drawLine(QPointF(x, -top), QPointF(x, -bottom))
        for y in positions(step, height):
            if top <= y <= bottom:
                painter.drawLine(QPointF(left, -y), QPointF(right, -y))

    def _draw_range_rings(self, painter, rect):
        if not self._range_rings:
            return
        pen = QPen(QColor("#ffff00"), 1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        left, right, top, bottom = rect.left(), rect.right(), rect.top(), rect.bottom()
        for (x, y, _z), radius in self._range_rings:
            cx, cy, r = x / 20, -y / 20, radius / 20
            if cx + r < left or cx - r > right or cy + r < top or cy - r > bottom:
                continue        # outside the exposed rect
            painter.drawEllipse(QPointF(cx, cy), r, r)

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:
        super().drawForeground(painter, rect)
        state = self._object_overlays
        painter.save()
        self._draw_grid(painter, rect)
        is_modern: bool = self.overlay_style == "modern"
        if is_modern:
            self._paint_range_rings(painter, rect)
            self._paint_ground_guides(painter)
        else:
            self._draw_range_rings(painter, rect)
        pen = QPen(QColor("#ffff00"), 2); pen.setCosmetic(True)
        painter.setPen(pen)
        if not is_modern and state.ruler:
            a, b = state.ruler
            painter.drawLine(QPointF(a[0]/20, -a[1]/20), QPointF(b[0]/20, -b[1]/20))
        if not is_modern and state.scatter_ring:
            (x,y,z), radius = state.scatter_ring
            painter.drawEllipse(QPointF(x/20, -y/20), radius/20, radius/20)
        if state.placed_splines and not is_modern:
            placed_pen: QPen = QPen(pen)
            placed_pen.setColor(QColor.fromRgba(PLACED_SPLINE_COLOUR))
            painter.setPen(placed_pen)
            for placed in state.placed_splines:
                painter.drawPolyline([self.grid_to_scene(*world_to_grid(x, y)) for x, y in placed.curve])
            painter.setPen(pen)
        spline = None if is_modern else state.spline
        for _, (x, y, z), heading in (state.scatter_ghosts + (() if is_modern else state.mirror_ghosts) + state.prefab_ghosts
                                      + state.backdrop_ghost
                                      + (spline.ghosts if spline is not None else ())):
            point = QPointF(x/20, -y/20)
            painter.drawEllipse(point, .3, .3)
            painter.drawLine(point, heading_tip(point, heading, .7))
        if spline is not None:
            # The pending spline (W3): its curve and control points.
            if len(spline.curve) > 1:
                painter.drawPolyline([QPointF(x / 20, -y / 20) for x, y, _z in spline.curve])
            ring = 5 / max(self.transform().m11(), 1e-6)
            for x, y, _z in spline.points:
                painter.drawEllipse(QPointF(x / 20, -y / 20), ring, ring)
        if is_modern and (state.spline is not None or state.placed_splines):
            self._paint_spline(painter, state)
        field = state.field
        if not is_modern and field is not None:
            # Keep insertion handles smaller so they read differently from corners.
            field_pen = QPen(QColor("#80ff40"), 2)
            field_pen.setCosmetic(True)
            painter.setPen(field_pen)
            for outline in field.outlines:
                if len(outline) > 1:
                    painter.drawPolyline([QPointF(x / 20, -y / 20) for x, y in outline])
            painter.setPen(pen)
            scale: float = max(self.transform().m11(), FIELD_MIN_VIEW_SCALE)
            ring: float = FIELD_HANDLE_RADIUS_PX / scale
            for x, y in field.handles:
                painter.drawEllipse(QPointF(x / 20, -y / 20), ring, ring)
            midpoint_radius: float = FIELD_MIDPOINT_RADIUS_PX / scale
            for midpoint_x, midpoint_y in field.midpoints:
                midpoint: QPointF = self.grid_to_scene(*world_to_grid(midpoint_x, midpoint_y))
                painter.drawEllipse(midpoint, midpoint_radius, midpoint_radius)
        self._draw_gesture_overlays(painter)
        if is_modern:
            self._paint_object_tool_guides(painter)
            self._paint_cinematic_guides(painter)
        if not is_modern and state.marquee:
            painter.resetTransform()
            pen.setColor(QColor(255, 0, 255)); painter.setPen(pen)
            painter.setBrush(QColor(255, 0, 255, 26))
            x0,y0,x1,y1 = state.marquee
            painter.drawRect(QRectF(x0,y0,x1-x0,y1-y0))
        if not is_modern and state.lasso:
            # The object lasso (X3): its closed outline, as the marquee is drawn.
            painter.resetTransform()
            pen.setColor(QColor(255, 0, 255)); painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon([QPointF(x, y) for x, y in state.lasso])
        painter.restore()

    def _paint_object_tool_guides(self, painter: QPainter) -> None:
        placement: tuple[tuple[PointXY, ...], float] | None = self._placement_marks
        sources: tuple[tuple[Polyline | Marker, ...], ...] = (
            self._object_tool_shapes, self._feature_tool_shapes, self._gameplay_shapes,
        )
        if not (any(sources) or placement or self._selection_gesture_paths_px):
            self._projected_tool_sources = ()
            self._projected_tool_polygons.clear()
            return
        transform: QTransform = painter.worldTransform()
        self._sync_projected_tool_polygons(sources, transform)
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        try:
            for family in sources:
                for shape in family:
                    self._paint_tool_shape(painter, shape, transform)
            if placement is not None:
                self._paint_placement_marks(painter, transform, *placement)
            for path in self._selection_gesture_paths_px:
                paint_band(painter, [QPointF(x, y) for x, y in path], MODERN_STYLE.active_argb,
                           MODERN_STYLE.line_px, MODERN_STYLE)
        finally:
            painter.restore()

    def _sync_projected_tool_polygons(
        self, sources: tuple[tuple[Polyline | Marker, ...], ...], transform: QTransform,
    ) -> None:
        if transform != self._projected_tool_transform:
            self._projected_tool_polygons.clear()
            self._projected_tool_transform = transform
        elif any(current is not old for current, old in zip(sources, self._projected_tool_sources)):
            active_ids: set[int] = {id(shape) for family in sources for shape in family}
            self._projected_tool_polygons = {
                key: polygon for key, polygon in self._projected_tool_polygons.items() if key in active_ids
            }
        self._projected_tool_sources = sources

    def _paint_placement_marks(
        self, painter: QPainter, transform: QTransform, points: tuple[PointXY, ...], heading_degrees: float,
    ) -> None:
        is_line_placement: bool = bool(self._object_overlays.line_preview)
        for world_x, world_y in points:
            centre_px: QPointF = transform.map(QPointF(world_x / CELL_SIZE, -world_y / CELL_SIZE))
            if is_line_placement:
                paint_guide_mark(painter, centre_px, MODERN_STYLE, heading_degrees)
            else:
                paint_ghost(painter, centre_px, heading_degrees, MODERN_STYLE)

    def _paint_tool_shape(self, painter: QPainter, shape: Polyline | Marker, transform: QTransform) -> None:
        if isinstance(shape, Marker):
            world_x, world_y, _height = shape.point_world
            centre_px: QPointF = transform.map(QPointF(world_x / CELL_SIZE, -world_y / CELL_SIZE))
            if shape.role in (ShapeRole.GUIDE_MARK, ShapeRole.MASKED_MARK):
                paint_guide_mark(painter, centre_px, MODERN_STYLE)
            elif shape.role is ShapeRole.ERROR:
                paint_guide_mark(painter, centre_px, MODERN_STYLE, fill_argb=MODERN_STYLE.error_argb)
            elif shape.role is ShapeRole.GHOST:
                assert shape.heading_degrees is not None, "A placement preview needs its heading"
                paint_ghost(painter, centre_px, shape.heading_degrees, MODERN_STYLE)
            else:
                paint_handle(painter, centre_px, shape.role is ShapeRole.ACTIVE_HANDLE, MODERN_STYLE)
            return
        stroke_argb, fill_argb = ground_shape_colours(shape.role, MODERN_STYLE)
        if shape.stroke_argb is not None:
            stroke_argb = shape.stroke_argb
        if shape.role is ShapeRole.MIRROR_REFERENCE:
            self._paint_mirror_axis(painter, shape, transform, stroke_argb)
            return
        shape_id: int = id(shape)
        points_px: QPolygonF | None = self._projected_tool_polygons.get(shape_id)
        if points_px is None:
            points_px = QPolygonF([transform.map(QPointF(x / CELL_SIZE, -y / CELL_SIZE))
                                   for x, y, _height in shape.points_world])
            self._projected_tool_polygons[shape_id] = points_px
        if shape.role is ShapeRole.CAPTURE_RING:
            # Let Qt clip the dashes to the exposed view even for large radii.
            pen = QPen(QColor.fromRgba(stroke_argb), MODERN_STYLE.line_px, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawPolyline(points_px)
            return
        paint_ground_path(painter, points_px, stroke_argb, fill_argb, MODERN_STYLE, is_dashed=False)

    def _paint_range_rings(self, painter: QPainter, exposed: QRectF) -> None:
        if not self._range_ring_paths:
            return
        transform: QTransform = painter.worldTransform()
        key: tuple[QRectF, QTransform] = exposed, transform
        if key != self._visible_range_key:
            outset_px: float = MODERN_STYLE.line_px * HALF_RATIO + MODERN_STYLE.outline_px + MODERN_STYLE.feather_px
            outset: float = outset_px / transform.m11()
            visible: QRectF = exposed.adjusted(-outset, -outset, outset, outset)
            path = QPainterPath()
            for bounds, ring in self._range_ring_paths:
                if visible.intersects(bounds):
                    path.addPath(ring)
            self._visible_range_path = transform.map(path)
            self._visible_range_key = key
        if self._visible_range_path.isEmpty():
            return
        painter.save()
        try:
            painter.resetTransform()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            paint_band(painter, self._visible_range_path, MODERN_STYLE.neutral_argb, MODERN_STYLE.line_px, MODERN_STYLE)
        finally:
            painter.restore()

    def _paint_cinematic_guides(self, painter: QPainter) -> None:
        if not (self._cinematic_band_paths or self._cinematic_moving_lines
                or self._cinematic_key_shapes or self._cinematic_marker_shapes):
            return
        transform: QTransform = painter.worldTransform()
        painter.save()
        try:
            painter.resetTransform()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            for argb, path in self._cinematic_band_paths.items():
                paint_band(painter, transform.map(path), argb, MODERN_STYLE.line_px, MODERN_STYLE)
            for shape in (*self._cinematic_moving_lines, *self._cinematic_key_shapes, *self._cinematic_marker_shapes):
                self._paint_tool_shape(painter, shape, transform)
        finally:
            painter.restore()

    def _paint_mirror_axis(self, painter: QPainter, shape: Polyline, transform: QTransform, stroke_argb: int) -> None:
        mirror: MirrorOverlay | None = self._feature_overlays.mirror
        assert mirror is not None, "A mirror reference axis needs a mirror overlay"
        width_px, height_px = self.view_size()
        key: tuple[object, ...] = (mirror.bounds_axes, transform, width_px, height_px)
        if key != self._mirror_dash_key:
            self._mirror_dashes.clear()
            self._mirror_dash_key = key
        axis: tuple[PointWorld, ...] = tuple((x, y, z) for x, y, z in shape.points_world)
        if axis not in self._mirror_dashes:
            points_px: list[QPointF] = [transform.map(QPointF(x / CELL_SIZE, -y / CELL_SIZE)) for x, y, _z in axis]
            self._mirror_dashes[axis] = visible_axis_dashes(points_px, width_px, height_px, MODERN_STYLE)
        for dash in self._mirror_dashes[axis]:
            paint_band(painter, dash, stroke_argb, MODERN_STYLE.line_px, MODERN_STYLE)

    def _paint_ground_guides(self, painter: QPainter) -> None:
        selected: list[SelectionBox] = []
        for item in self.scene().selectedItems():
            if isinstance(item, _MARKER_CLASS) and item.isVisible():
                position: QPointF = item.pos()
                centre: PointWorld = (
                    position.x() * CELL_SIZE,
                    -position.y() * CELL_SIZE,
                    0.0,
                )
                selected.append(
                    selection_box_for_object(
                        item.data(1), centre, self.selection_assets
                    )
                )
        cursor: QPointF | None = self._cursor_point
        brush_centre: PointWorld | None = (
            (cursor.x() * CELL_SIZE, -cursor.y() * CELL_SIZE, 0.0)
            if cursor is not None
            else None
        )
        rings: tuple[Polyline, ...] = selection_shapes(selected)
        boundary: tuple[Polyline, ...] = boundary_shapes(self._bounds_shown)
        brush: tuple[Polyline | Marker, ...] = brush_overlay_shapes(
            brush_centre, self._brush, self._feature_overlays.mirror, None, D3D
        )
        if not (boundary or rings or brush):
            return
        transform: QTransform = painter.worldTransform()
        first_brush_index: int = len(boundary) + len(rings)
        painter.save()
        try:
            painter.resetTransform()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            for index, shape in enumerate((*boundary, *rings, *brush)):
                if index == first_brush_index and self._outside_dim_ground is not None:
                    painter.setClipRect(
                        transform.mapRect(self._outside_dim_ground),
                        Qt.ClipOperation.IntersectClip,
                    )
                if isinstance(shape, Marker):
                    x, y, _height = shape.point_world
                    paint_brush_dot(
                        painter,
                        transform.map(QPointF(x / CELL_SIZE, -y / CELL_SIZE)),
                        MODERN_STYLE,
                    )
                    continue
                points_px: list[QPointF] = [
                    transform.map(QPointF(x / CELL_SIZE, -y / CELL_SIZE))
                    for x, y, _height in shape.points_world
                ]
                stroke_argb, fill_argb = ground_shape_colours(shape.role, MODERN_STYLE)
                paint_ground_path(
                    painter,
                    points_px,
                    stroke_argb,
                    fill_argb,
                    MODERN_STYLE,
                    is_dashed=shape.role is ShapeRole.BRUSH_HALF,
                )
        finally:
            painter.restore()

    def set_selection_assets(self, assets: "ObjectAssets | None") -> None:
        if assets is self.selection_assets:
            return
        self.selection_assets = assets
        if self._overlay_style == "modern":
            self.viewport().update()

    def _paint_spline(self, painter: QPainter, state: ObjectOverlays) -> None:
        shapes: tuple[Polyline | Marker, ...] = spline_shapes(state, None, D3D)
        # QPainter retains the device ratio after resetting the camera's scene transform.
        transform: QTransform = painter.worldTransform()
        painter.save()
        try:
            painter.resetTransform()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            for shape in sorted(shapes, key=lambda shape: shape.role is ShapeRole.ACTIVE_HANDLE):
                if isinstance(shape, Polyline):
                    points_px: list[QPointF] = [
                        transform.map(QPointF(x / CELL_SIZE, -y / CELL_SIZE)) for x, y, _height in shape.points_world
                    ]
                    opacity: float = MODERN_STYLE.placed_guide_opacity_ratio if shape.role is ShapeRole.PLACED_GUIDE else 1
                    style: OverlayStyle = replace(MODERN_STYLE, outline_argb=apply_opacity(MODERN_STYLE.outline_argb, opacity))
                    paint_band(painter, points_px, apply_opacity(style.neutral_argb, opacity), style.spline_line_px, style)
                    continue
                x, y, _height = shape.point_world
                centre_px: QPointF = transform.map(QPointF(x / CELL_SIZE, -y / CELL_SIZE))
                if shape.heading_degrees is not None:
                    paint_ghost(painter, centre_px, shape.heading_degrees, MODERN_STYLE)
                else:
                    paint_handle(painter, centre_px, shape.role is ShapeRole.ACTIVE_HANDLE, MODERN_STYLE)
        finally:
            painter.restore()

    def _draw_bounds_handles(self, painter, handles, scale):
        """The playable-bounds handles (X6): a white 8 px square at each
        edge's midpoint, the hovered edge 3 px wide, the draft dashed white
        and a red 12 px ring at each object outside the bounds."""
        from ..bounds_edit import EDGES
        (x0, y0), (x1, y1) = handles.rect
        lines = {"left": ((x0, y0), (x0, y1)), "right": ((x1, y0), (x1, y1)),
                 "bottom": ((x0, y0), (x1, y0)), "top": ((x0, y1), (x1, y1))}
        if handles.hover_edge in lines and handles.draft is None:
            pen = QPen(QColor(BOUNDS_COLOUR), 3)
            pen.setCosmetic(True)
            painter.setPen(pen)
            (ax, ay), (bx, by) = lines[handles.hover_edge]
            painter.drawLine(QPointF(ax / 20, -ay / 20), QPointF(bx / 20, -by / 20))
        if handles.draft is not None:
            (dx0, dy0), (dx1, dy1) = handles.draft
            pen = QPen(QColor("white"), 1, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(min(dx0, dx1) / 20, -max(dy0, dy1) / 20, abs(dx1 - dx0) / 20, abs(dy1 - dy0) / 20))
        pen = QPen(QColor("white"), 1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(QColor("white"))
        half = 4 / scale
        for edge in EDGES:
            (ax, ay), (bx, by) = lines[edge]
            centre = QPointF((ax + bx) / 40, -(ay + by) / 40)
            painter.drawRect(QRectF(centre.x() - half, centre.y() - half, 2 * half, 2 * half))
        if handles.outside:
            pen = QPen(QColor(OUTSIDE_COLOUR), 1.5)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            ring = 6 / scale
            for x, y in handles.outside:
                painter.drawEllipse(QPointF(x / 20, -y / 20), ring, ring)
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def _draw_gesture_overlays(self, painter: QPainter) -> None:
        """The pending Ramp or Plateau: outline, end handles and the vertices
        Steep by the editor's slope rule (cosmetic pens, scene units)."""
        is_legacy: bool = self._overlay_style == "legacy"
        shape: ShapeOverlay | None = self._feature_overlays.shape if is_legacy else None
        paths: BalanceOverlay | None = self._feature_overlays.balance if is_legacy else None
        protect: tuple[tuple[PointXY, ...], ...] = self._feature_overlays.protect if is_legacy else ()
        masked: tuple[PointXY, ...] = self._feature_overlays.masked if is_legacy else ()
        polygon: tuple[tuple[PointXY, ...], ...] = self._feature_overlays.mask_polygon if is_legacy else ()
        measured: tuple[PointXY, ...] = self._feature_overlays.measure
        stroke_line: tuple[PointXY, PointXY] | None = self._feature_overlays.stroke_line if is_legacy else None
        mirror: MirrorOverlay | None = self._feature_overlays.mirror
        selected = self._feature_overlays.footprint_selection
        curve: PathOverlay | None = self._feature_overlays.path if is_legacy else None
        handles: BoundsOverlay | None = self._feature_overlays.bounds if is_legacy else None
        arrival: ArrivalOverlay | None = self._feature_overlays.arrival if is_legacy else None
        drop_zones: ZoneOverlay | None = self._feature_overlays.drop_zones if is_legacy else None
        if (shape is None and not measured and mirror is None and paths is None and not protect and not masked
                and not polygon and not selected and curve is None and handles is None and arrival is None
                and drop_zones is None and stroke_line is None):
            return
        painter.save()
        scale = max(self.transform().m11(), 1e-6)
        if handles is not None:
            self._draw_bounds_handles(painter, handles, scale)
        if self._overlay_style == "legacy" and selected:
            # The selected objects' footprint cells (X3): yellow squares of one
            # cell, one cached path per highlight.
            cached = self._footprint_squares
            if cached is None or cached[0] is not selected:
                path = QPainterPath()
                for x, y in selected:
                    path.addRect(QRectF(x / 20 - 0.5, -y / 20 - 0.5, 1.0, 1.0))
                cached = self._footprint_squares = (selected, path)
            pen = QPen(QColor(FOOTPRINT_SELECTED_COLOUR), 1)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(cached[1])
        if curve is not None:
            self._draw_path(painter, curve, scale)
        if protect:
            # Protect regions (X1): dashed outlines.
            pen = QPen(QColor(PROTECT_COLOUR), 2, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for outline in protect:
                painter.drawPolyline([QPointF(x / 20, -y / 20) for x, y in outline])
        if polygon:
            # The mask polygon (row 1.7): a dotted outline.
            pen = QPen(QColor(MASK_POLYGON_COLOUR), 2, Qt.PenStyle.DotLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for outline in polygon:
                painter.drawPolyline([QPointF(x / 20, -y / 20) for x, y in outline])
        if masked:
            # The brush's masked or protected vertices (X1): grey dots.
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(MASKED_COLOUR))
            dot = 1.5 / scale
            for x, y in masked:
                painter.drawEllipse(QPointF(x / 20, -y / 20), dot, dot)
            painter.setBrush(Qt.BrushStyle.NoBrush)
        if paths is not None:
            # The balance report's paths (W6): one cached path per overlay.
            cached = getattr(self, "_balance_paths", None)
            if cached is None or cached[0] is not paths:
                cached = (paths, *(self._polyline_path(group) for group in (paths.starts, paths.pads)))
                self._balance_paths = cached
            for drawn, colour in zip(cached[1:], ("#ff60d0", "#60ffb0")):
                pen = QPen(QColor(colour), 2)
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(drawn)
        if drop_zones is not None:
            self._draw_zones(painter, drop_zones)
        if arrival is not None:
            self._draw_arrival(painter, arrival)
        if self._overlay_style == "legacy" and mirror is not None:
            # Live mirror (W4): the axes, and the playable bounds' own centre
            # beside them when the bounds are not symmetric.
            for lines, colour, style in ((mirror.axes, "#ff9020", Qt.PenStyle.DashLine),
                                         (mirror.bounds_axes, "#b0b0b0", Qt.PenStyle.DotLine)):
                pen = QPen(QColor(colour), 1.5, style)
                pen.setCosmetic(True)
                painter.setPen(pen)
                for (x0, y0), (x1, y1) in lines:
                    painter.drawLine(QPointF(x0 / 20, -y0 / 20), QPointF(x1 / 20, -y1 / 20))
        if self._overlay_style == "legacy" and measured:
            pen = QPen(QColor("#ffff00"), 2)
            pen.setCosmetic(True)
            painter.setPen(pen)
            points = [QPointF(x / 20, -y / 20) for x, y in measured]
            if len(points) > 1:
                painter.drawPolyline(points)
            for point in points:
                painter.drawEllipse(point, 3 / scale, 3 / scale)
        if stroke_line is not None:
            pen = QPen(QColor("#ffff00"))
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawPath(self._polyline_path((stroke_line,)))
        if shape is None:
            painter.restore()
            return
        pen = QPen(QColor("#40e0ff"), 2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for outline in (shape.outline, *shape.contours, *shape.images):
            if len(outline) > 1:
                painter.drawPolyline([QPointF(x / 20, -y / 20) for x, y in outline])
        pen.setColor(QColor("#ff4040"))
        painter.setPen(pen)
        dot = 2.5 / scale
        for x, y in shape.steep:
            painter.drawEllipse(QPointF(x / 20, -y / 20), dot, dot)
        pen.setColor(QColor("#ffff00"))
        painter.setPen(pen)
        ring = 6 / scale
        for x, y in shape.handles:
            painter.drawEllipse(QPointF(x / 20, -y / 20), ring, ring)
        painter.restore()

    def _draw_arrival(self, painter, arrival):
        """The space arrival lines (M9): cosmetic 2 px lines, blue when clear,
        amber with a damaging cross only, red with any blocking cross, grey
        when nothing flagged is crossed but some flags are unknown; the
        crossed circles in 1.5 px outlines of their kind's colour. The paths
        are built once per overlay."""
        from ..space_guides import COLOURS
        cached = self._arrival_paths
        if cached is None or cached[0] is not arrival:
            lines, circles = {}, {}
            for guide in arrival.guides:
                path = lines.setdefault(COLOURS[arrival.state_of(guide)], QPainterPath())
                path.moveTo(guide.start[0] / 20, -guide.start[1] / 20)
                path.lineTo(guide.end[0] / 20, -guide.end[1] / 20)
            for hazard in arrival.crossed:
                path = circles.setdefault(COLOURS[hazard.kind], QPainterPath())
                path.addEllipse(QPointF(hazard.x / 20, -hazard.y / 20), hazard.radius / 20, hazard.radius / 20)
            cached = self._arrival_paths = (arrival, lines, circles)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for paths, width in ((cached[1], 2), (cached[2], 1.5)):
            for colour, drawn in paths.items():
                pen = QPen(QColor(colour), width)
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.drawPath(drawn)

    def _draw_zones(self, painter: QPainter, overlay: ZoneOverlay) -> None:
        cached: tuple[ZoneOverlay, dict[str, QPainterPath]] | None = self._zone_paths
        if cached is None or cached[0] is not overlay:
            circles: dict[str, QPainterPath] = {}
            # Drop and capture have the same colour and need separate pens.
            for zone in overlay.zones:
                path: QPainterPath = circles.setdefault(zone.kind, QPainterPath())
                path.addEllipse(QPointF(zone.x / CELL_SIZE, -zone.y / CELL_SIZE),
                                zone.radius / CELL_SIZE, zone.radius / CELL_SIZE)
            cached = self._zone_paths = (overlay, circles)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for kind, drawn in cached[1].items():
            style: Qt.PenStyle = Qt.PenStyle.DashLine if kind == CAPTURE else Qt.PenStyle.SolidLine
            pen = QPen(QColor(COLOURS[kind]), REINFORCEMENT_RING_WIDTH_PX, style)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawPath(drawn)

    @staticmethod
    def _draw_path(painter, path, scale):
        """A path (X4): its curve, its recipe's edges (dashed) and square handles."""
        def line(points):
            return [QPointF(x / 20, -y / 20) for x, y in points]
        painter.setBrush(Qt.BrushStyle.NoBrush)
        pen = QPen(QColor(PATH_EDGE_COLOUR), 1.5, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        painter.setPen(pen)
        for edge in path.edges:
            if len(edge) > 1:
                painter.drawPolyline(line(edge))
        pen = QPen(QColor(PATH_COLOUR), 2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        if len(path.curve) > 1:
            painter.drawPolyline(line(path.curve))
        side = 8 / scale
        pen.setColor(QColor("#ffff00"))
        painter.setPen(pen)
        for x, y in path.points:
            painter.drawRect(QRectF(x / 20 - side / 2, -y / 20 - side / 2, side, side))

    @staticmethod
    def _polyline_path(polylines):
        """One QPainterPath of world (k, 2) polylines, in scene units."""
        path = QPainterPath()
        for points in polylines:
            if len(points) < 2:
                continue
            path.moveTo(points[0][0] / 20, -points[0][1] / 20)
            for x, y in points[1:]:
                path.lineTo(x / 20, -y / 20)
        return path

    def mouseDoubleClickEvent(self, event):
        if self._gestures_active():
            self.setFocus()
            self.object_input.double_click(event)
            return
        if self._objects_active():
            self.setFocus()
            self.object_input.double_click(event)
            return
        super().mouseDoubleClickEvent(event)

    def focusOutEvent(self, event):
        # A popup, a modal or another window took the focus: the held
        # gesture's release may never reach this view.
        self.interrupt_gesture()
        if self.object_input is not None:
            self.object_input.focus_out()
        super().focusOutEvent(event)

    def changeEvent(self, event):
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow():
            self.interrupt_gesture()            # the window was deactivated
        super().changeEvent(event)

    def event(self, event):
        if event.type() == QEvent.Type.WindowDeactivate:
            self.interrupt_gesture()
        return super().event(event)

    def interrupt_gesture(self):
        """End the held gesture, if any, through its normal path
        (``_end_gesture``): a changed stroke commits once, uncommitted
        drags and previews cancel. For every interruption: focus out, window
        deactivation, a new model, a release that never arrived."""
        if self._gesture_button is not None or self._holding():
            self._end_gesture()

    def stroke_gestures_closed(self):
        """The controllers closed the stroke or object drag (end_stroke):
        drop this view's stroke state, and the owner once nothing is held."""
        self._drawing = False
        self._clear_zone_stroke()
        self._object_drag = False
        if not self._holding():
            self._gesture_button = None

    @property
    def cursor_world_position(self):
        """Last mouse world point while over the map; None after leaving."""
        if self._cursor_point is None:
            return None
        return (*grid_to_world(self._cursor_point.x(), -self._cursor_point.y()), 0.)

    def _pending_track_edited(self):
        # The Tracks controller tells every view (the 3D overlays too); its
        # pending_changed redraws this one through sync_pending_track.
        notify = getattr(self, "pending_track_edited", None)
        if notify is not None:
            notify()
        else:
            self.sync_pending_track()

    def clear_track_placement(self):
        self.track_placement = False
        self.pending_track_points.clear()
        self._pending_track_edited()

    def start_track_placement(self):
        self.clear_track_placement()
        self.track_placement = True
        self._pending_track_edited()

    def _add_track_point(self, point):
        self.pending_track_points.append(grid_to_world(point.x(), point.y()))
        self._pending_track_edited()

    def sync_pending_track(self) -> None:
        """Draw the Tracks controller's pending track (shared PendingTrack)."""
        has_draft: bool = self.track_placement and bool(self.pending_track_points)
        if not has_draft or self._overlay_style == "modern":
            if self._pending_track_item is not None:
                self.scene().removeItem(self._pending_track_item)
                self._pending_track_item = None
            self.track_placement_changed.emit(self.track_placement, len(self.pending_track_points))
            return
        path = QPainterPath()
        for i, (x, y) in enumerate(self.pending_track_points):
            gx, gy = world_to_grid(x, y)
            scene = QPointF(gx, -gy)
            if i == 0:
                path.moveTo(scene)
            else:
                path.lineTo(scene)
        for x, y in self.pending_track_points:
            gx, gy = world_to_grid(x, y)
            path.addEllipse(QPointF(gx, -gy), .12, .12)
        if self._pending_track_item is None:
            pen = QPen(QColor("#ffff00"), 2)
            pen.setCosmetic(True)
            self._pending_track_item = self.scene().addPath(path, pen)
            self._pending_track_item.setZValue(25)
            self._pending_track_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        else:
            self._pending_track_item.setPath(path)
        self.track_placement_changed.emit(True, len(self.pending_track_points))

    def clear_placement_preview(self) -> None:
        if self._placement_marks is not None and self._overlay_style == "modern":
            self.viewport().update()
        self._placement_marks = None
        if self._placement_preview is not None:
            self.scene().removeItem(self._placement_preview)
            self._placement_preview = None

    def preview_placement(self, positions: Iterable[PointXY | PointWorld], heading: float) -> None:
        points: tuple[PointXY, ...] = tuple((point[0], point[1]) for point in positions)
        marks: tuple[tuple[PointXY, ...], float] = (points, heading)
        if self._overlay_style == "modern":
            if marks != self._placement_marks:
                self._placement_marks = marks
                self.viewport().update()
            return
        self.clear_placement_preview()
        self._placement_marks = marks
        path = QPainterPath()
        for x, y in points:
            gx, gy = world_to_grid(x, y)
            point = QPointF(gx, -gy)
            path.addEllipse(point, .3, .3)
            path.moveTo(point)
            path.lineTo(heading_tip(point, heading, .7))
        pen = QPen(QColor("#ffff00"), 2)
        pen.setCosmetic(True)
        self._placement_preview = self.scene().addPath(path, pen)
        self._placement_preview.setZValue(30)
        self._placement_preview.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key_Shift:
            self._update_decal_footprint(self._cursor_point, is_shift_held=True)
            self._update_zone_footprint(self._cursor_point, is_shift_held=True)
            if self._brush is not None and self.object_input is not None:
                self.object_input.key_press(event)
        if self.object_input is not None and self.object_input.escape_previews(event):
            return
        if self._routed() and self.object_input.gesture_key(event):
            event.accept()
            return
        if event.key() == Qt.Key_Escape and (self._objects_active() or self._cinematics_active()):
            self.object_input.focus_out()
            event.accept()
            return
        # The 2D view does not dispatch viewport-scope shortcuts itself, as Q and E below show.
        if self.scene().focusItem() is None and self._objects_active():
            registry: Registry = self.object_input.controllers.registry
            key: str = QKeySequence(event.keyCombination()).toString()
            for command_id in ("objects.variant_next", "objects.variant_previous"):
                command: Command = registry.command(command_id)[1]
                if key in command.shortcut and registry.state(command_id).enabled:
                    registry.run(command_id)
                    event.accept()
                    return
        if (self.scene().focusItem() is None and event.modifiers() == Qt.NoModifier
                and event.key() in (Qt.Key_Q, Qt.Key_E) and hasattr(self, "objects_controller")):
            self.objects_controller.hub.registry.run("objects.rotate_left" if event.key() == Qt.Key_Q else "objects.rotate_right")
            event.accept()
            return
        if (self.scene().focusItem() is None
                and event.modifiers() == Qt.KeyboardModifier.NoModifier
                and event.key() in (Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight)):
            self.brush_resize_requested.emit(-1 if event.key() == Qt.Key.Key_BracketLeft else 1)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and self._placement_drag is not None:
            self._placement_drag = None
            self.clear_placement_preview()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and self.track_placement:
            self.clear_track_placement()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key_Shift:
            self._update_decal_footprint(self._cursor_point, is_shift_held=False)
            self._update_zone_footprint(self._cursor_point, is_shift_held=False)
            if self._brush is not None and self.object_input is not None:
                self.object_input.key_release(event)
        super().keyReleaseEvent(event)

    def _update_decal_footprint(self, cursor: QPointF | None, *, is_shift_held: bool) -> None:
        is_modern_decal_tool: bool = self._overlay_style == "modern" and self.object_tool == "Decals"
        if not is_modern_decal_tool or self.object_input is None:
            return
        is_placing: bool = self.decal_placement or is_shift_held
        ground: PointWorld | None = (
            self.pick_ground(QPointF(self.mapFromScene(cursor))) if cursor is not None and is_placing else None
        )
        self.object_input.update_decal_footprint(None if ground is None else ground[:2], is_placing)

    def _update_zone_footprint(self, cursor: QPointF | None, *, is_shift_held: bool) -> None:
        is_modern_zone_tool: bool = self._overlay_style == "modern" and self.object_tool == "AI Zones"
        if not is_modern_zone_tool or self.object_input is None:
            return
        ground: PointWorld | None = (
            self.pick_ground(QPointF(self.mapFromScene(cursor))) if cursor is not None else None
        )
        self.object_input.update_zone_footprint(None if ground is None else ground[:2], shift=is_shift_held)

    def cancel_gestures(self):
        """Drop uncommitted pointer gestures and their previews (§2.4 step 2).
        A running document stroke is closed by the controllers, not here."""
        if self.object_input is not None:
            self.object_input.cancel()
        self._gesture_button = None
        self._centring = False
        self._placement_drag = None
        self.clear_placement_preview()
        self._decal_drag = None
        self._clear_zone_stroke()
        self._drawing = False
        self._object_drag = False
        if self._pan_position is not None:
            self._pan_position = None
            self.unsetCursor()
            if self.object_input is not None:
                self.object_input.refresh_cursor()
        grabber = QWidget.mouseGrabber()
        if grabber is not None and grabber in (self, self.viewport()):
            grabber.releaseMouse()

    def refresh_ground_bounds(self, document) -> None:
        """Space picking's bounds (MapDocument.playable_bounds, else the
        space extent), read again after a settings change: Undo, Redo and
        edits of the bounds reach picking without reopening the map."""
        from .viewport_input import CameraSurface
        CameraSurface._cache_ground_bounds(self, document)

    def show_model(self, model: MapModel) -> None:
        self.interrupt_gesture()                # a new map or model: no gesture survives it
        if self.objects_controller is not None:
            self.refresh_ground_bounds(self.objects_controller.session.map_document)
        self.clear_track_placement()
        self._placement_drag = None
        self.clear_placement_preview()
        self._decal_drag = None
        self._clear_zone_stroke()
        self.zone_mode = ""
        self.zone_index = -1
        self.decal_placement = False
        self.markers = []
        self._marker_objects = []
        self._objects_visibility = None
        self.cinematic_items = []
        self.cinematic_key_markers = []
        self._cinematic_eye = None
        self._cinematic_signature = None
        self._cinematic_drag_item = None
        self.replay_items = []
        self.replay_state_items: list[QGraphicsSimpleTextItem] = []
        self.replay_markers = []
        self.feature_items = {name: [] for name in ("decals", "tracks", "zones")}
        self._raised_markers.clear()
        self.scene().clear()
        self._outside_dim_item = None
        self._outside_dim_ground = (
            QRectF(0, -(model.height - 1), model.width - 1, model.height - 1)
            if model.kind == "land" and model.heights is not None
            else None
        )
        self.space_grid = self.space_boundary = None
        self.setBackgroundBrush(QColor("#151b26" if model.kind == "space" else "#30353d"))
        self._raster = self.scene().addPixmap(QPixmap())
        # Put pixel centres on integer grid samples, including row zero at y=0.
        self._raster.setPos(-0.5, -model.height + 0.5)
        self._bounds_item = None          # scene().clear() deleted it; _push_bounds shows the new map's
        self._view_footprint_item = None  # deleted too; _push_tactical shows the preview's, if any
        self._reference_item = self._reference_image = None   # pushed again for the new map (X8)
        self._slope_item = None
        image, self._slope_image = self._slope_image, None
        if image is not None and (image.width(), image.height()) == (model.width, model.height):
            self.set_slope_image(image)
        self._footprint_item = None
        image, self._footprint_image = self._footprint_image, None
        if image is not None and (image.width(), image.height()) == (model.width, model.height):
            self.set_footprint_image(image)
        images, self._tint_items, self._tint_images = self._tint_images, {}, {}
        for key, image in images.items():
            if (image.width(), image.height()) == (model.width, model.height):
                self.set_tint_image(key, image)
        self._outline = QGraphicsPathItem()
        pen = QPen(QColor("white"), 1)
        pen.setCosmetic(True)
        self._outline.setPen(pen)
        self._outline.setZValue(20)
        self._outline.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.scene().addItem(self._outline)
        self._outline_key = None          # a new item: its path is built afresh
        self.set_brush(self._brush)
        for row, placed in enumerate(model.objects):
            marker = ObjectMarker(row, model, self._type_names.get(placed.type_crc))
            marker.set_legacy_selection(self._overlay_style == "legacy")
            if self._layer_focus.active:
                self._apply_marker_focus(marker, placed, getattr(self, "_objects_opacity", 1.0))
            self.scene().addItem(marker)
            self.markers.append(marker)
        self._marker_objects = list(model.objects)
        if model.kind == "space" and model.space_extent is not None:
            width, height = (value / 20 for value in model.space_extent)
            bounds = QRectF(-width / 2, -height / 2, width, height)
            # The scene uses the same world/20, -y transform as land markers.
            path = QPainterPath()
            step = 1000 / 20
            for x in range(math.ceil(bounds.left() / step), math.floor(bounds.right() / step) + 1):
                path.moveTo(x * step, bounds.top())
                path.lineTo(x * step, bounds.bottom())
            for y in range(math.ceil(bounds.top() / step), math.floor(bounds.bottom() / step) + 1):
                path.moveTo(bounds.left(), y * step)
                path.lineTo(bounds.right(), y * step)
            pen = QPen(QColor("#2b374a"), 1)
            pen.setCosmetic(True)
            self.space_grid = self.scene().addPath(path, pen)
            pen = QPen(QColor("#71819b"), 1)
            pen.setCosmetic(True)
            self.space_boundary = self.scene().addRect(bounds, pen)
            for item in (self.space_grid, self.space_boundary):
                item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                item.setZValue(-1)
        elif model.heights is not None:
            bounds = QRectF(-0.5, -model.height + 0.5, model.width, model.height)
        elif self.markers:
            positions = [marker.pos() for marker in self.markers]
            left, right = min(p.x() for p in positions), max(p.x() for p in positions)
            top, bottom = min(p.y() for p in positions), max(p.y() for p in positions)
            bounds = QRectF(left, top, max(right - left, 1), max(bottom - top, 1)).adjusted(-20, -20, 20, 20)
        else:
            bounds = QRectF(-50, -50, 100, 100)
        self.scene().setSceneRect(bounds)
        self._content_rect = bounds
        self._set_navigation_bounds()
        self.sync_features(model)

    def feature_preview_data(self):
        """Textures and reusable CPU previews; workers should copy the cache."""
        return self._feature_atlas, self._track_textures, self._preview_cache

    def _cached_preview(self, key, render):
        # Feature snapshots are frozen and hashable; edits re-render only what changed.
        try:
            if key in self._preview_cache:
                return self._preview_cache[key]
        except TypeError:
            return render()
        result = render()
        if len(self._preview_cache) > self._preview_cap:
            self._preview_cache.clear()
        self._preview_cache[key] = result
        return result

    def set_feature_textures(self, atlas, track_textures, previews=None):
        """``previews`` seeds the preview cache with results a worker
        rendered from these textures (feature_previews' keys)."""
        self._feature_atlas = atlas
        self._track_textures = dict(track_textures)
        self._preview_cache = dict(previews) if previews else {}
        # Room for every seeded preview plus edits, so a big map's first edit
        # does not clear the seed and re-render everything here.
        self._preview_cap = max(512, 2 * len(self._preview_cache))
        if self._feature_model is not None:
            self.sync_features(self._feature_model)

    def set_feature_model(self, model):
        """Refresh retained geometry without replacing unchanged feature items."""
        self._feature_model = model

    def sync_features(self, model, families=None):
        """Display kernel coordinates using the existing world/20, -y frame.
        ``families`` rebuilds only those families' items (a feature edit
        changes one family's records)."""
        self._feature_model = model
        families = FEATURE_FAMILIES if families is None else tuple(f for f in FEATURE_FAMILIES if f in families)
        for family in families:
            if family == "zones":
                continue        # rebuilt zone by zone below
            for item in self.feature_items[family]:
                self.scene().removeItem(item)
            self.feature_items[family] = []

        def point(position):
            return self.grid_to_scene(*world_to_grid(*position[:2]))

        def finite(values):
            return values is not None and all(math.isfinite(v) for v in values)

        def add(family, index, path, colour, position=None, control=-1, into=None):
            pen = QPen(QColor(colour), 1.5)
            pen.setCosmetic(True)
            item = self.scene().addPath(path, pen)
            item.setZValue(zone_z(5, index) if family == "zones" else 5 + FAMILY_Z[family])
            item.setData(FEATURE_PICK_DATA, (family, index, control))
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            item.setToolTip(f"{family.title()} {index}" + (f", point {control}" if control >= 0 else ""))
            if position is not None:
                item.setPos(point(position))
            (self.feature_items[family] if into is None else into).append(item)
            return item

        def preview(family, index, result, mode=None):
            if result is None or mode == 10:
                return
            rgba, origin, step = result
            composition = QPainter.CompositionMode.CompositionMode_SourceOver
            if mode in (3, 6, 8, 9):
                rgba = rgba.copy()
                alpha = rgba[..., 3, None].astype(float)/255
                rgba[..., :3] = np.rint(255*(1-alpha) + rgba[..., :3]*alpha).astype(np.uint8)
                rgba[..., 3] = 255
                composition = QPainter.CompositionMode.CompositionMode_Multiply
            elif mode in (1, 4):
                composition = QPainter.CompositionMode.CompositionMode_Plus
            rgba = np.ascontiguousarray(rgba)
            height, width = rgba.shape[:2]
            image = QImage(rgba.data, width, height, rgba.strides[0], QImage.Format.Format_RGBA8888)
            item = FeaturePixmapItem(QPixmap.fromImage(image), composition)
            self.scene().addItem(item)
            item._preview_rgba = rgba
            item._preview_image = image
            item.setPos(point(origin))
            item.setTransform(QTransform.fromScale(step/20, -step/20))
            item.setZValue(4.9 + FAMILY_Z[family])
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            item.setData(FEATURE_PICK_DATA, (family, index, -1))
            item.setData(FEATURE_KIND_DATA, "preview")
            self.feature_items[family].append(item)

        for index, decal in enumerate(model.decals or () if "decals" in families else ()):
            if not (finite(decal.position) and finite(decal.scale) and decal.angle is not None
                    and math.isfinite(decal.angle)):
                continue
            # The outline remains the selectable footprint above the texture.
            sx, sy = (abs(v) / 40 for v in decal.scale)
            path = QPainterPath()
            path.addRect(-sx, -sy, 2*sx, 2*sy)
            item = add("decals", index, path, DECAL_OUTLINE_COLOUR, decal.position)
            item.setRotation(-math.degrees(decal.angle))
            preview("decals", index, self._cached_preview(
                ("decals", decal), lambda: decal_image(self._feature_atlas, decal)), decal.render_mode)
        for index, track in enumerate(model.tracks or () if "tracks" in families else ()):
            path = QPainterPath()
            previous = False
            for control, position in enumerate(track.points):
                if not finite(position):
                    previous = False
                    continue
                if previous:
                    path.lineTo(point(position))
                else:
                    path.moveTo(point(position))
                previous = True
                marker = QPainterPath()
                marker.addEllipse(-3, -3, 6, 6)
                item = add("tracks", index, marker, TRACK_OUTLINE_COLOUR, position, control)
                item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                item.setZValue(6 + FAMILY_Z["tracks"])
            add("tracks", index, path, TRACK_OUTLINE_COLOUR)
            preview("tracks", index, self._cached_preview(
                ("tracks", track), lambda: track_image(self._track_textures.get(track.texture.lower()), track)))
        if "zones" in families:
            self._sync_zones(model, add, finite, point)

        for family, (visible, opacity) in self._feature_states.items():
            if family in families:
                self.set_features_visible(family, visible, opacity)
        if self._feature_selection is not None:
            self.select_feature(*self._feature_selection, center=False)
        self.set_decal_selection(self.decal_selection)

    def _sync_zones(self, model, add, finite, point):
        """Rebuild the zone items, reusing those of every zone whose record and
        connected centres are as they were at the same index (an edit changes
        one or two zones of a hundred, each a path of up to thousands of
        cells). The items, their order and the cell owners are a full
        rebuild's."""
        zones = model.zones or ()
        self._zone_grid = (model.width, model.height)
        current = self.feature_items["zones"]
        held, previous, members = getattr(self, "_zone_groups", (None, (), None))
        if held is not current:
            previous, members = (), None    # the scene was cleared or the items replaced
        centres = {zone.zone_id: zone.centre for zone in zones}
        groups, kept = [], set()
        for index, zone in enumerate(zones):
            links = (tuple(centres.get(target) for target, _ in zone.connections)
                     if finite(zone.centre) else ())
            old = previous[index] if index < len(previous) else None
            if old is not None and (old[0] is zone or old[0] == zone) and old[1] == links:
                groups.append(old)
                kept.add(index)
                continue
            groups.append((zone, links, self._zone_items(index, zone, centres, add, finite, point),
                           [(x, y) for x, y, _ in zone.cells]))
        for index, old in enumerate(previous):
            if index not in kept:
                for item in old[2]:
                    self.scene().removeItem(item)
        items = [item for group in groups for item in group[2]]
        self.feature_items["zones"] = items
        # The lowest index owns a shared cell, as a forward setdefault gives.
        changed = [index for index in range(len(groups)) if index not in kept]
        if members is None or len(groups) != len(previous) or 2 * len(changed) > len(groups):
            owners, members = self._zone_cell_owners(groups)
        else:
            owners = self._zone_owners
            self._update_zone_owners(owners, members, changed, previous, groups)
        self._zone_groups = (items, groups, members)
        self._zone_owners = owners

    @staticmethod
    def _zone_cell_owners(groups):
        """(owners, shared) of the zones' cell lists: owners maps a cell to the
        lowest index of a zone listing it; shared maps each cell more than
        one zone lists to all their indices (usually none)."""
        owners = {}
        for index in range(len(groups) - 1, -1, -1):
            owners.update(dict.fromkeys(groups[index][3], index))
        shared = {}
        if sum(len(group[3]) for group in groups) != len(owners):
            listed = {}
            for index, group in enumerate(groups):
                for cell in group[3]:
                    listed.setdefault(cell, set()).add(index)
            shared = {cell: indices for cell, indices in listed.items() if len(indices) > 1}
        return owners, shared

    @staticmethod
    def _update_zone_owners(owners, shared, changed, previous, groups):
        """Bring ``owners`` and ``shared`` (_zone_cell_owners of ``previous``)
        to those of ``groups``, where only the zones at ``changed`` differ:
        a real map has 46,656 zone cells and an edit touches one zone's."""
        # The changed zones listing each of their cells now: an index, or a
        # set of them where several do.
        now = {}
        for index in changed:
            for cell in groups[index][3]:
                listed = now.get(cell)
                if listed is None:
                    now[cell] = index
                elif type(listed) is int:
                    if listed != index:
                        now[cell] = {listed, index}
                else:
                    listed.add(index)
        touched = set(now)
        for index in changed:
            touched.update(previous[index][3])
        changed = frozenset(changed)
        for cell in touched:
            owner = owners.get(cell)
            listed = now.get(cell)
            others = shared.get(cell)
            if others is None:
                # At most one zone listed the cell: its owner.
                keep = owner if owner is not None and owner not in changed else None
                if listed is None or type(listed) is int:
                    if listed is None or keep is None:
                        owner = keep if listed is None else listed
                        if owner is None:
                            owners.pop(cell, None)
                        else:
                            owners[cell] = owner
                        continue
                    indices = {keep, listed}
                else:
                    indices = set(listed) if keep is None else {keep, *listed}
            else:
                indices = others - changed          # the unchanged zones listing the cell
                if listed is not None:
                    indices |= {listed} if type(listed) is int else listed
            if indices:
                owners[cell] = min(indices)
            else:
                owners.pop(cell, None)
            if len(indices) > 1:
                shared[cell] = indices
            else:
                shared.pop(cell, None)

    def _zone_items(self, index, zone, centres, add, finite, point):
        items = []
        colour = QColor("#b595ff")
        if finite(zone.colour) and len(zone.colour) == 4:
            colour = QColor.fromRgbF(*(max(0., min(1., v)) for v in zone.colour))
        if finite(zone.centre):
            path = QPainterPath()
            path.addEllipse(-5, -5, 10, 10)
            path.moveTo(-7, 0)
            path.lineTo(7, 0)
            path.moveTo(0, -7)
            path.lineTo(0, 7)
            item = add("zones", index, path, colour, zone.centre, into=items)
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            item.setToolTip(f"AI zone {zone.name} | {zone.zone_id} | {len(zone.cells)} cells")
        # One path per zone, independent of cell count. Avoid per-cell Qt items
        # and Qt's expensive path hit testing by using the ownership lookup.
        if zone.cells:
            path = QPainterPath()
            for x, y, _ in zone.cells:
                path.addRect(x, -y-1, 1, 1)
            item = add("zones", index, path, colour, into=items)
            item.setData(FEATURE_KIND_DATA, "cells")
            item.setData(4, colour)
            item.setBrush(colour)
            item.setPen(QPen(Qt.PenStyle.NoPen))
            item.setZValue(zone_z(4, index))
        if finite(zone.centre):
            path = QPainterPath()
            for target, code in zone.connections:
                centre = centres.get(target)
                if code and finite(centre):
                    path.moveTo(point(zone.centre))
                    path.lineTo(point(centre))
            if not path.isEmpty():
                item = add("zones", index, path, colour, into=items)
                item.setData(FEATURE_KIND_DATA, "connections")
        return items

    @property
    def tracks_visible(self) -> bool:
        visible, opacity = self._feature_states.get("tracks", (True, 1.0))
        return visible and opacity > 0

    def set_features_visible(self, family: str, visible: bool, opacity: float) -> None:
        self._feature_states[family] = (visible, opacity)
        for item in self.feature_items[family]:
            item.setVisible(visible)
            item.setOpacity(opacity)
        if family == "decals" and self._overlay_style == "modern":
            self._cache_feature_tool_shapes()
            self.viewport().update()
        if family == "tracks":
            self._sync_track_guide_items()
            if self._overlay_style == "modern":
                self._cache_feature_tool_shapes()
                self.viewport().update()

    def _sync_track_guide_items(self) -> None:
        track_index: int | None = (
            self.object_input.controllers.tracks.record
            if self._routes_tracks() and self._feature_overlays.selected_track is not None else None
        )
        legacy_colour = QColor(TRACK_OUTLINE_COLOUR)
        transparent = QColor(Qt.GlobalColor.transparent)
        for item in self.feature_items["tracks"]:
            if item.data(FEATURE_KIND_DATA) == "preview":
                continue
            pen: QPen = item.pen()
            _family, index, _point = item.data(FEATURE_PICK_DATA)
            colour: QColor = transparent if index == track_index else legacy_colour
            if pen.color() != colour:
                pen.setColor(colour)
                item.setPen(pen)

    def select_feature(self, family, index, control=-1, *, center=True):
        self._feature_selection = (family, index, control)
        if family == "zones":
            self.zone_index = index
        selected = None
        for name, items in self.feature_items.items():
            for item in items:
                if item.data(FEATURE_KIND_DATA) == "preview":
                    continue
                _, row, point = item.data(FEATURE_PICK_DATA)
                active = name == family and row == index and (control < 0 or point in (-1, control))
                if item.data(FEATURE_KIND_DATA) == "cells":
                    colour = item.data(4)
                    item.setBrush(colour.lighter(160) if active else colour)
                    item.setZValue(zone_z(4.5 if active else 4, row))
                else:
                    pen = item.pen()
                    pen.setWidthF(3 if active else 1.5)
                    item.setPen(pen)
                if active and item.data(FEATURE_KIND_DATA) is None and (selected is None or point == control):
                    selected = item
        if selected is not None and center:
            self.centerOn(selected.mapToScene(selected.boundingRect().center()))
        if family == "tracks":
            self._sync_track_guide_items()
            if self.object_input is not None:
                self.object_input.sync_track_guides()

    def _decal_press(self, event, point, selected):
        # H4/H5: Shift (or the armed Place decal command) places; Ctrl toggles;
        # a click selects and starts a drag of the selection; empty ground clears.
        modifiers = event.modifiers()
        if self.decal_placement or modifiers & Qt.KeyboardModifier.ShiftModifier:
            self.decal_place_requested.emit(point.x(), point.y())
            return
        toggle = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        index = selected[1] if selected is not None else -1
        if index < 0 or toggle or index not in self.decal_selection:
            # A plain click on a selected decal keeps the selection, so it drags them all.
            self.decal_select_requested.emit(index, toggle)
        if index >= 0 and index in self.decal_selection:
            self.select_feature(*selected, center=False)
            self.set_decal_selection(self.decal_selection)
            self.feature_selected.emit(*selected)
            # Commit once at release; the kernel validates before history.
            self._decal_drag = (index, point.x(), point.y())

    def set_decal_selection(self, selection: tuple[int, ...]) -> None:
        self.decal_selection = tuple(selection)
        uses_modern_outline: bool = self._overlay_style == "modern" and self.object_tool == "Decals"
        for item in self.feature_items["decals"]:
            if item.data(FEATURE_KIND_DATA) is not None:
                continue
            pen = item.pen()
            is_selected: bool = item.data(FEATURE_PICK_DATA)[1] in self.decal_selection
            pen.setWidthF(DECAL_SELECTED_PEN_WIDTH_PX if is_selected else DECAL_PEN_WIDTH_PX)
            # The scene item still supplies the pick shape while the foreground supplies the outline.
            colour: Qt.GlobalColor | str = (
                Qt.GlobalColor.transparent if uses_modern_outline and is_selected else DECAL_OUTLINE_COLOUR
            )
            pen.setColor(QColor(colour))
            item.setPen(pen)

    def _pick_feature(self, family, position):
        if family == "zones":
            point = self.mapToScene(position.toPoint())
            row = self._zone_owners.get((math.floor(point.x()), math.floor(-point.y())))
            if row is not None and any(item.isVisible() for item in self.feature_items[family]):
                return family, row, -1
            # Centre markers also let authors select new zones with no cells.
            for item in self.feature_items[family]:
                if item.data(FEATURE_KIND_DATA) is None and item.isVisible():
                    centre = self.mapFromScene(item.pos())
                    if math.hypot(centre.x()-position.x(), centre.y()-position.y()) <= 9:
                        return item.data(FEATURE_PICK_DATA)
            return None
        candidates = self.items(position.toPoint())
        return next((item.data(FEATURE_PICK_DATA) for item in candidates
                     if item in self.feature_items[family] and item.isVisible()
                     and item.data(FEATURE_KIND_DATA) != "preview"), None)

    def select_track_at(self, position: QPointF, handle: tuple[int, int] | None) -> None:
        if handle is not None:
            selected: tuple[str, int, int] | None = ("tracks", *handle)
        else:
            selected = self._pick_feature("tracks", position)
            if selected is not None and selected[-1] >= 0:
                return
        if selected is not None:
            self.select_feature(*selected, center=False)
            self.feature_selected.emit(*selected)

    def _shift_zone_stroke(self, event, mode):
        # H15: Shift+LMB paints and Shift+MMB erases the selected zone without a
        # mode toggle; one command at release, as the toggled strokes do.
        if (self.object_tool != "AI Zones" or self.zone_index < 0
                or not event.modifiers() & Qt.KeyboardModifier.ShiftModifier
                or event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            return False
        self.setFocus()
        point = self._event_grid(event)
        self._zone_drag = dict(index=self.zone_index, mode=mode, shape=self.zone_brush,
                               radius=self.zone_radius, cells=set(), last=point, button=event.button())
        self._accumulate_zone_cells(point)
        event.accept()
        return True

    def set_zone_mode(self, mode: str) -> None:
        self.zone_mode = mode
        self._clear_zone_stroke()

    def _clear_zone_stroke(self) -> None:
        if self._zone_drag is None:
            return
        self._zone_drag = None
        if self._feature_overlays.zone_preview_mode:
            self.set_feature_overlays(replace(self._feature_overlays, zone_preview=frozenset(), zone_preview_mode=""))

    def _accumulate_zone_cells(self, point: QPointF) -> None:
        from ..features import zone_brush_cells
        drag = self._zone_drag
        start = drag["last"]
        steps = max(1, math.ceil(max(abs(point.x()-start.x()), abs(point.y()-start.y())) * 2))
        for step in range(steps+1):
            gx = start.x() + (point.x()-start.x()) * step/steps
            gy = start.y() + (point.y()-start.y()) * step/steps
            drag["cells"].update(zone_brush_cells(gx, gy, drag["shape"], drag["radius"], *self._zone_grid))
        drag["last"] = point
        if self._overlay_style == "modern":
            self.set_feature_overlays(self._feature_overlays)

    def set_brush(self, brush) -> None:
        self._brush = brush
        if self._overlay_style == "modern":
            if self._outline is not None:
                self._outline.hide()
            self.viewport().update()
            return
        if self._outline is None:
            return
        self._outline.setVisible(brush is not None and self._cursor_point is not None)
        if brush is not None:
            if self._cursor_point is not None:
                self._place_outline(self._cursor_point)
            else:
                self._set_outline_path(())

    def _outline_path(self, brush, offsets=()):
        """The brush outline at the item's origin, and at each scene offset
        (the live mirror's images, W4)."""
        radius = brush.radius / 20
        path = QPainterPath()
        if getattr(brush, "tip", None) is not None:
            # A brush image (X7): its square turned by the image angle (scene y points down).
            from ..brush_outline import outline_unit
            from PySide6.QtGui import QPolygonF
            corners = outline_unit(brush)[::64]
            for dx, dy in ((0.0, 0.0), *offsets):
                path.addPolygon(QPolygonF([QPointF(dx + x * radius, dy - y * radius) for x, y in corners]))
            return path
        for dx, dy in ((0.0, 0.0), *offsets):
            if brush.shape == "circle":
                path.addEllipse(dx - radius, dy - radius, radius * 2, radius * 2)
            else:
                path.addRect(dx - radius, dy - radius, radius * 2, radius * 2)
        return path

    def _place_outline(self, point):
        """Move the brush outline to the scene ``point``; under live mirror
        its path also carries the images of the brush (W4)."""
        self._outline.setPos(point)
        mirror = self._feature_overlays.mirror
        if self._brush is None:
            return
        offsets = ()
        if mirror is not None:
            x, y = point.x() * 20, -point.y() * 20
            offsets = tuple(((ix - x) / 20, -(iy - y) / 20) for ix, iy, _k in mirror.images(x, y))
        self._set_outline_path(offsets)

    def _set_outline_path(self, offsets):
        """Rebuild the outline path when the brush or its images' offsets
        change (a resize under a still pointer included), else keep it."""
        key = (self._brush, offsets)
        if key != getattr(self, "_outline_key", None):
            self._outline_key = key
            self._outline.setPath(self._outline_path(self._brush, offsets))

    def set_cinematic(self, document, frame=0, resolver=None, paths=None):
        """Draw the cinematic: ``paths`` (camera, target polylines from
        CinematicsController.paths()) skips resampling the flight paths on a
        frame change (Decision 5); without it they are sampled here.

        Playback calls this every tick. While the document, its key frames and
        the given paths are the same, the path and key items stay and only
        move (a linked key follows its object or an animated actor); the
        current eye and its sight line follow the frame."""
        from ..cinematic_eval import evaluate, path_polylines, resolve_position, track_keys
        if document is None:
            self._clear_cinematic()
            return
        keys = tuple(track_keys(document, slot) for slot in (0, 1))
        lines = (None, None) if paths is None else tuple(paths[:2])
        frames = tuple(tuple(key.frame for key in slot_keys) for slot_keys in keys)
        cached = self._cinematic_signature
        if (paths is None or cached is None or cached[0] is not document
                or any(a is not b for a, b in zip(cached[1], lines)) or cached[2] != frames):
            self._clear_cinematic()
            self._build_cinematic_paths(document, frame, resolver, paths, keys, path_polylines)
            if paths is not None:
                self._cinematic_signature = (document, lines, frames)
        markers = iter(self.cinematic_key_markers)
        for slot_keys in keys:
            for key in slot_keys:
                next(markers).setPos(self._cinematic_point(resolve_position(key, resolver)))
        sample = evaluate(document, frame, resolver)
        self._set_cinematic_eye(sample.camera, sample.target)

    def _cinematic_point(self, position: PointWorld) -> QPointF:
        return self.grid_to_scene(*world_to_grid(*position[:2]))

    def _add_cinematic_item(self, path: QPainterPath, colour: str) -> QGraphicsPathItem:
        pen = QPen(QColor(colour), 2)
        pen.setCosmetic(True)
        item = self.scene().addPath(path, pen)
        item.setVisible(self.overlay_style == "legacy")
        item.setZValue(15)
        item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.cinematic_items.append(item)
        return item

    def _remove_cinematic_item(self, item):
        self.scene().removeItem(item)
        self.cinematic_items.remove(item)

    def _clear_cinematic(self):
        for item in self.cinematic_items:
            self.scene().removeItem(item)
        self.cinematic_items = []
        self.cinematic_key_markers = []
        self._cinematic_eye = None
        self._cinematic_signature = None

    def _build_cinematic_paths(self, document, frame, resolver, paths, keys, path_polylines):
        """The camera and target paths and one item per typed key (placed by the caller)."""
        for slot, colour in ((0, "#43c6ff"), (1, "#ff71bb")):
            if not keys[slot]:
                continue
            lines = paths[slot] if paths is not None else path_polylines(document, slot, frame, resolver)
            path = QPainterPath()
            for line in lines:   # cuts are discontinuities: no fictitious flight across them
                path.moveTo(self._cinematic_point(line[0]))
                for position in line[1:]:
                    path.lineTo(self._cinematic_point(position))
            self._add_cinematic_item(path, colour)
            for key in keys[slot]:
                marker = QPainterPath()
                marker.addEllipse(-4, -4, 8, 8)
                item = self._add_cinematic_item(marker, colour)
                item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                item.setToolTip(f"{'Camera' if slot == 0 else 'Target'} key at frame {key.frame}")
                self._set_cinematic_key_style(item)
                self.cinematic_key_markers.append(item)

    def _set_cinematic_key_style(self, item: QGraphicsPathItem) -> None:
        # Keep Qt's tooltip hit area while the Modern foreground paints the handle.
        item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemHasNoContents, self.overlay_style == "modern")
        item.setVisible(True)

    def _set_cinematic_eye(self, camera, target):
        """The current eye's marker and its sight line to the target, kept
        and moved from frame to frame."""
        marker, sight = self._cinematic_eye or (None, None)
        if camera is None:
            for item in (marker, sight):
                if item is not None:
                    self._remove_cinematic_item(item)
            self._cinematic_eye = None
            return
        if marker is None:
            shape = QPainterPath()
            shape.addEllipse(-6, -6, 12, 12)
            marker = self._add_cinematic_item(shape, "#ffe55c")
            marker.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        point = self._cinematic_point(camera)
        marker.setPos(point)
        if target is None:
            if sight is not None:
                self._remove_cinematic_item(sight)
                sight = None
        else:
            line = QPainterPath(point)
            line.lineTo(self._cinematic_point(target))
            if sight is None:
                sight = self._add_cinematic_item(line, "#ffe55c")
            else:
                sight.setPath(line)
        self._cinematic_eye = (marker, sight)

    def set_replay(self, document: "ReplayDocument | None", frame: int = 0,
                   preview: "ReplayPreview | None" = None) -> None:
        """Show authored destinations and simulated actor states without moving map records."""
        from ..replay import ReplayEntry
        for item in self.replay_items + self.replay_state_items:
            self.scene().removeItem(item)
        self.replay_items = []
        self.replay_state_items: list[QGraphicsSimpleTextItem] = []
        self.replay_markers = []
        if document is None:
            return
        objects = {marker.data(1).objectid: marker.data(1) for marker in self.markers}
        colour = QColor("#ff963c")

        def point(position):
            return self.grid_to_scene(*world_to_grid(*position[:2]))

        def remember(item):
            item.setZValue(REPLAY_OVERLAY_Z)
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self.replay_items.append(item)
            return item

        for entry in document.entries:
            if not isinstance(entry, ReplayEntry) or entry.type != "Move":
                continue
            destination = point(entry.position)
            pen = QPen(colour, 2 if entry.frame == frame else 1)
            pen.setCosmetic(True)
            for objectid in entry.object_ids:
                if objectid in objects:
                    path = QPainterPath(point(objects[objectid].position))
                    path.lineTo(destination)
                    remember(self.scene().addPath(path, pen))
            marker = QPainterPath()
            marker.addEllipse(-4, -4, 8, 8)
            item = remember(self.scene().addPath(marker, pen, colour))
            item.setPos(destination)
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            item.setToolTip(f"Move at frame {entry.frame}")
            self.replay_markers.append(item)
            label = remember(self.scene().addSimpleText(str(entry.frame)))
            label.setBrush(colour)
            label.setPos(destination)
            label.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)

        if preview is not None:
            for actor in preview.objects:
                if actor.position is None or (actor.command == "Idle" and not actor.is_deployed):
                    continue
                status: str = actor.command if actor.is_alive else "Dead"
                if actor.is_deployed:
                    status += " / Deployed"
                label: QGraphicsSimpleTextItem = self.scene().addSimpleText(f"{actor.object_id}: {status}")
                label.setZValue(REPLAY_OVERLAY_Z)
                label.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                self.replay_state_items.append(label)
                label.setBrush(colour)
                label.setPos(point(actor.position))
                label.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)

    def set_type_names(self, names: dict[int, str]) -> None:
        previous_names = self._type_names
        if names == previous_names:
            return
        self._type_names = names.copy()
        for marker, map_object in zip(self.markers, self._marker_objects):
            type_crc = map_object.type_crc
            type_name = names.get(type_crc)
            if type_name == previous_names.get(type_crc):
                continue
            marker.setToolTip(f"Object {map_object.objectid} | {type_name or f'0x{type_crc:08X}'}")

    def _new_marker(self, row: int, model: MapModel, selected: Set[int]) -> ObjectMarker:
        map_object = model.objects[row]
        marker = ObjectMarker(row, model, self._type_names.get(map_object.type_crc))
        marker.set_legacy_selection(self._overlay_style == "legacy")
        hidden: frozenset[int] = self.hidden_objects | self._draft_hidden_objects
        marker.setVisible(map_object.objectid not in hidden and getattr(self, "_objects_visible", True))
        opacity: float = getattr(self, "_objects_opacity", 1.0)
        if self._layer_focus.active:
            self._apply_marker_focus(marker, map_object, opacity)
        else:
            marker.setOpacity(opacity)
        self.scene().addItem(marker)
        if map_object.objectid in selected:
            marker.setSelected(True)
        return marker

    def sync_objects(self, model, selected=(), changed=None):
        """Keep a marker per object. ``changed`` (object ids) limits the work
        to those objects' markers; the selection of other markers is left to
        select_objects."""
        if changed is not None and len(self._marker_objects) == len(self.markers):
            self._sync_changed_objects(model, set(selected), set(changed))
            return
        from collections import defaultdict, deque
        held = defaultdict(deque)
        for marker in self.markers:
            held[marker.data(1).objectid].append(marker)
        selected = set(selected)
        signals_blocked = self.scene().blockSignals(True)
        try:
            markers = []
            for row, obj in enumerate(model.objects):
                marker = held[obj.objectid].popleft() if held[obj.objectid] else None
                if marker is not None and marker.data(1) != obj:
                    self.scene().removeItem(marker)
                    marker = None
                if marker is None:
                    marker = self._new_marker(row, model, selected)
                else:
                    if marker.data(0) != row:
                        marker.setData(0, row)
                    if marker.data(1) is not obj:
                        marker.setData(1, obj)     # equal: hold the shown object itself
                if marker.isSelected() != (obj.objectid in selected):
                    marker.setSelected(obj.objectid in selected)
                markers.append(marker)
            for remaining in held.values():
                for marker in remaining:
                    self.scene().removeItem(marker)
            self.markers = markers
            self._marker_objects = list(model.objects)
        finally:
            self.scene().blockSignals(signals_blocked)
            self._raise_selected_markers()

    def _sync_changed_objects(self, model, selected, changed):
        objects = model.objects
        shown = self._marker_objects
        signals_blocked = self.scene().blockSignals(True)
        try:
            if len(objects) == len(shown):
                rows = [row for row, obj in enumerate(objects) if obj.objectid in changed]
                if all(shown[row].objectid == objects[row].objectid for row in rows):
                    # The rows hold the same ids (moves, rotations, fields).
                    for row in rows:
                        obj = objects[row]
                        old = shown[row]
                        if old is obj or old == obj:
                            if old is not obj:
                                self.markers[row].setData(1, obj)
                            shown[row] = obj
                            continue
                        if (old.type_crc == obj.type_crc and old.has_team_entry == obj.has_team_entry
                                and old.rotation[2] == obj.rotation[2]):
                            # A move (or a field the marker does not draw):
                            # the marker's shape and tooltip stand.
                            marker = self.markers[row]
                            gx, gy = world_to_grid(*obj.position[:2])
                            marker.setPos(gx, -gy)
                            marker.setData(1, obj)
                            shown[row] = obj
                            continue
                        self.scene().removeItem(self.markers[row])
                        self.markers[row] = self._new_marker(row, model, selected)
                        shown[row] = obj
                    return
            # Objects were added or removed: unchanged markers keep their
            # items, and only rows that moved are renumbered. Every marker
            # holds its row and the very object shown there (data 0 and 1),
            # so a leading run of rows that show the same objects, none of
            # them changed, keeps its markers as the walk below would.
            from collections import defaultdict, deque
            start = 0
            for old, obj in zip(shown, objects):
                if old is not obj or obj.objectid in changed:
                    break
                start += 1
            held = defaultdict(deque)
            for marker, obj in zip(self.markers[start:], shown[start:]):
                held[obj.objectid].append((marker, obj))
            markers = self.markers[:start]
            for row, obj in enumerate(objects[start:], start):
                entry = held[obj.objectid].popleft() if held[obj.objectid] else None
                if entry is not None and entry[1] is not obj and (obj.objectid in changed or entry[1] != obj):
                    self.scene().removeItem(entry[0])
                    entry = None
                if entry is None:
                    marker = self._new_marker(row, model, selected)
                else:
                    marker = entry[0]
                    if marker.data(0) != row:
                        marker.setData(0, row)
                    if marker.data(1) is not obj:
                        marker.setData(1, obj)
                markers.append(marker)
            for remaining in held.values():
                for marker, _obj in remaining:
                    self.scene().removeItem(marker)
            self.markers = markers
            self._marker_objects = list(objects)
        finally:
            self.scene().blockSignals(signals_blocked)
            self._raise_selected_markers()

    @property
    def hidden_objects(self):
        return getattr(self, "_hidden_objects", frozenset())

    def set_hidden_objects(self, ids: frozenset[int]) -> None:
        self._hidden_objects = frozenset(ids)
        self._refresh_marker_visibility()

    def set_draft_hidden_objects(self, ids: frozenset[int]) -> None:
        if ids == self._draft_hidden_objects:
            return
        restored: frozenset[int] = self._draft_hidden_objects - ids
        self._draft_hidden_objects = ids
        # Qt deselects items when they are hidden, but the Objects controller still owns the selection.
        with QSignalBlocker(self.scene()):
            self._refresh_marker_visibility()
            selected: frozenset[int] = (
                restored.intersection(self.object_input.controllers.session.selection)
                if self.object_input is not None else frozenset()
            )
            for marker in self.markers if selected else ():
                if marker.isVisible() and marker.data(1).objectid in selected:
                    marker.setSelected(True)
        self._raise_selected_markers()

    def _refresh_marker_visibility(self) -> None:
        self._objects_visibility = None
        hidden: frozenset[int] = self.hidden_objects | self._draft_hidden_objects
        for marker in self.markers:
            marker.setVisible(marker.data(1).objectid not in hidden and getattr(self, "_objects_visible", True))
        self.viewport().update()

    @property
    def locked_objects(self):
        return getattr(self, "_locked_objects", frozenset())

    def set_locked_objects(self, ids: frozenset[int]):
        """Locked layers' objects (P8-D11): drawn, never picked."""
        self._locked_objects = frozenset(ids)

    def selected_ids(self):
        selected = set()
        for item in self.scene().selectedItems():
            row = item.data(0)
            if isinstance(row, int) and 0 <= row < len(self.markers) and self.markers[row] is item:
                selected.add(item.data(1).objectid)
        return selected

    def select_objects(self, rows: Iterable[int]) -> None:
        rows = set(rows)
        signals_blocked = self.scene().blockSignals(True)
        try:
            for item in self.scene().selectedItems():
                if not isinstance(item, _MARKER_CLASS) or item.data(0) not in rows:
                    item.setSelected(False)
            for row in rows:
                if 0 <= row < len(self.markers) and not self.markers[row].isSelected():
                    self.markers[row].setSelected(True)
        finally:
            self.scene().blockSignals(signals_blocked)
        self._raise_selected_markers()

    # A marker is picked within this many pixels of its centre.
    PICK_RADIUS = 9

    def _nearest_marker(self, position):
        """The visible marker whose centre is nearest ``position`` (viewport
        pixels) and within PICK_RADIUS, the first in row order on a tie. The
        scene's index gives the markers near the cursor."""
        r = self.PICK_RADIUS
        x, y = position.x(), position.y()
        area = QRectF(x - r - 1, y - r - 1, 2 * r + 2, 2 * r + 2).toAlignedRect()
        best = None
        locked = self.locked_objects
        for item in self.items(area, Qt.ItemSelectionMode.IntersectsItemBoundingRect):
            if not isinstance(item, _MARKER_CLASS) or not item.isVisible():
                continue
            if locked and item.data(1).objectid in locked:
                continue
            row = item.data(0)
            if not (isinstance(row, int) and 0 <= row < len(self.markers) and self.markers[row] is item):
                continue
            p = self.mapFromScene(item.pos())
            key = (math.hypot(p.x() - x, p.y() - y), row)
            if best is None or key < best[0]:
                best = (key, item)
        return best[1] if best is not None and best[0][0] <= r else None

    def _set_navigation_bounds(self, extra: QRectF | None = None) -> None:
        # Leave room to centre edge objects and to pan beyond the map when fitted.
        bounds = self._content_rect if extra is None else self._content_rect.united(extra)
        scale = self.transform().m11()
        margin = max(bounds.width(), bounds.height(),
                     self.viewport().width() / scale, self.viewport().height() / scale) * 2
        self.setSceneRect(bounds.adjusted(-margin, -margin, margin, margin))

    def set_raster(self, rgba: RGBA, window=None) -> None:
        if self._raster is None:
            return
        data = np.ascontiguousarray(rgba[::-1])
        if data.size == 0:
            self._raster.setPixmap(QPixmap())
            return
        height, width, _ = data.shape
        image = QImage(data.data, width, height, data.strides[0], QImage.Format.Format_RGBA8888)
        if window is None:
            self._raster.setPixmap(QPixmap.fromImage(image.copy()))
        else:
            pixmap = self._raster.pixmap()
            painter = QPainter(pixmap)
            # Source composition also replaces pixels when all layers are off.
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            painter.drawImage(window[1].start, pixmap.height() - window[0].stop, image)
            painter.end()
            self._raster.setPixmap(pixmap)

    @staticmethod
    def grid_to_scene(gx: float, gy: float) -> QPointF:
        return QPointF(gx, -gy)

    def _event_grid(self, event) -> QPointF:
        point = self.mapToScene(event.position().toPoint())
        return QPointF(point.x(), -point.y())

    def set_objects_visible(self, visible: bool, opacity: float) -> None:
        self._objects_visible = visible
        self._objects_opacity = opacity
        # Markers made since are given the current state (_new_marker), so
        # a repeat of the applied state changes nothing.
        hidden: frozenset[int] = self.hidden_objects | self._draft_hidden_objects
        if self._objects_visibility == (visible, opacity, hidden):
            return
        self._objects_visibility = (visible, opacity, hidden)
        for marker, obj in zip(self.markers, self._marker_objects):
            marker.setVisible(visible and obj.objectid not in hidden)
            if self._layer_focus.active:
                self._apply_marker_focus(marker, obj, opacity)
            else:
                marker.setOpacity(opacity)

    def set_layer_focus(self, focus: LayerFocus) -> None:
        previous = self._layer_focus
        self._layer_focus = focus
        if previous.active == focus.active and previous.colours == focus.colours:
            return
        self._focus_brushes = {colour: QBrush(QColor(colour)) for colour in set(focus.colours.values())}
        opacity: float = getattr(self, "_objects_opacity", 1.0)
        for marker, placed in zip(self.markers, self._marker_objects):
            self._apply_marker_focus(marker, placed, opacity)

    def _apply_marker_focus(self, marker: ObjectMarker, placed: ObjectInfo, opacity: float) -> None:
        tint = self._layer_focus.colours.get((placed.objectid, placed.type_crc))
        marker.setBrush(self._focus_brushes[tint] if tint else MARKER_BRUSHES[bool(placed.has_team_entry)])
        is_dimmed = self._layer_focus.active and tint is None
        marker.setOpacity(opacity * UNFOCUSED_MARKER_OPACITY_RATIO if is_dimmed else opacity)

    def select_object(self, row: int) -> None:
        if 0 <= row < len(self.markers):
            self.scene().blockSignals(True)
            self.scene().clearSelection()
            marker = self.markers[row]
            marker.setSelected(True)
            self.scene().blockSignals(False)
            self._raise_selected_markers()
            self.centerOn(marker.pos())

    def _raise_selected_markers(self) -> None:
        """Draw selected markers above the rest. Selections made with the
        scene's signals blocked call this themselves."""
        # Track only raised markers so a selection change does not walk every
        # object in the scene.
        selected_markers: set[ObjectMarker] = {
            item for item in self.scene().selectedItems() if isinstance(item, _MARKER_CLASS)}
        for marker in self._raised_markers - selected_markers:
            marker.setZValue(MARKER_Z)
        for marker in selected_markers - self._raised_markers:
            marker.setZValue(MARKER_SELECTED_Z)
        self._raised_markers = selected_markers

    def _selection_changed(self) -> None:
        self._raise_selected_markers()
        self.selection_changed.emit(self.selected_ids())
        for item in self.scene().selectedItems():
            if isinstance(item, _MARKER_CLASS):
                self.object_selected.emit(item.data(0))
                break

    def fit(self, rect: QRectF | None = None) -> None:
        if rect is not None:
            # A focused object can be outside the map. Qt fits only within the scene rect.
            self.setSceneRect(self.sceneRect().united(rect))
        self.fitInView(self._content_rect if rect is None else rect, Qt.AspectRatioMode.KeepAspectRatio)
        self._set_navigation_bounds(rect)
        if rect is not None:
            self.centerOn(rect.center())

    def view_pose(self) -> tuple[float, float, float]:
        centre: QPointF = self.mapToScene(self.viewport().rect().center())
        world_x: float
        world_y: float
        world_x, world_y = grid_to_world(centre.x(), -centre.y())
        return world_x, world_y, self.transform().m11()

    def show_pose(self, x: float, y: float, scale: float) -> None:
        grid_x: float
        grid_y: float
        grid_x, grid_y = world_to_grid(x, y)
        bounds: QRectF = self._content_rect
        scene_x: float = min(bounds.right(), max(bounds.left(), grid_x))
        scene_y: float = min(bounds.bottom(), max(bounds.top(), -grid_y))
        self.setTransform(QTransform.fromScale(scale, scale))
        self._set_navigation_bounds()
        self.centerOn(scene_x, scene_y)
        # The integer scroll bars round centreOn, which can put an edge pose outside the map.
        centre: QPointF = self.mapToScene(self.viewport().rect().center())
        self.translate(centre.x() - scene_x, centre.y() - scene_y)

    def fit_objects(self, objects: tuple[ObjectInfo, ...]) -> None:
        positions: list[tuple[float, float]] = [world_to_grid(*placed.position[:2]) for placed in objects
                                                if all(map(math.isfinite, placed.position[:2]))]
        if not positions:
            return
        x_positions, y_positions = zip(*positions)
        padding = FOCUS_FRAME_PADDING_GRID
        bounds = QRectF(QPointF(min(x_positions) - padding, -max(y_positions) - padding),
                        QPointF(max(x_positions) + padding, -min(y_positions) + padding))
        self.fit(bounds)

    def _alt_family(self):
        from ..controllers.terrain import alt_family
        return alt_family(self.object_tool)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.modifiers() & Qt.AltModifier and self._alt_family():
            # Alt+wheel (P8-D10 b): strength, or size with Shift; Qt's Windows
            # plugin delivers it on x; partial deltas make whole notches.
            from ..controllers.terrain import wheel_notches
            delta = event.angleDelta().y() or event.angleDelta().x()
            notches, self._wheel_rest = wheel_notches(self._wheel_rest, delta)
            if notches:
                self.brush_wheel_requested.emit(notches, bool(event.modifiers() & Qt.ShiftModifier))
            from .menu_alt import end_alt_navigation
            end_alt_navigation()          # the Alt release is the gesture's, not the menu bar's (Q3)
            event.accept()
            return
        controller = getattr(self, "objects_controller", None)
        if self.object_tool in ("Select", "Place") and event.modifiers() & Qt.ShiftModifier:
            if (self.object_tool == "Place" and controller and controller.get("mode") == "Place"
                    and controller.get("placement_type") is not None):
                controller.cycle_placement(1 if event.angleDelta().y() > 0 else -1)
            event.accept()
            return
        before = self.mapToScene(event.position().toPoint())
        factor = 1.2 ** (event.angleDelta().y() / 120)
        scale = self.transform().m11()
        target: float = min(MAX_2D_WHEEL_SCALE_FACTOR, max(MIN_2D_WHEEL_SCALE_FACTOR, scale * factor))
        self.scale(target / scale, target / scale)
        self._set_navigation_bounds()
        after = self.mapToScene(event.position().toPoint())
        delta = after - before
        self.translate(delta.x(), delta.y())
        event.accept()

    def _holding(self):
        """Whether a held gesture is running: an Alt centre or pick, a pan,
        a stroke, or a placement, zone, decal or object drag."""
        return bool(self._centring or self._pan_position is not None or self._drawing or self._object_drag
                    or self._placement_drag is not None or self._zone_drag is not None
                    or self._decal_drag is not None)

    def _end_gesture(self):
        """Close the held gesture through its normal path before another one
        starts, as a pan entered mid-stroke always has: a stroke or an object
        drag finishes (one history step), uncommitted drags and previews are
        cancelled, navigation stops."""
        self._original_repeat_timer.stop()
        if self.object_input is not None and self.object_input.active():
            self.object_input.cancel()
        self._gesture_button = None
        self._centring = False
        self._placement_drag = None
        self.clear_placement_preview()
        self._clear_zone_stroke()
        self._decal_drag = None
        if self._drawing:
            self._drawing = False
            self.stroke_finished.emit()
        if self._object_drag:
            self._object_drag = False
            self.object_drag_finished.emit()
        if self._pan_position is not None:
            self._pan_position = None
            self.unsetCursor()
            if self.object_input is not None:
                self.object_input.refresh_cursor()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """At most one held gesture: a press while one is
        held closes it first (``_end_gesture``), and the gesture a press
        starts belongs to its button, whose release alone ends it."""
        if self._gesture_button is not None:
            self._end_gesture()
        self._press(event)
        if self._gesture_button is None and self._holding():
            self._gesture_button = event.button()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        owner = self._gesture_button
        if owner is not None and event.button() != owner:
            event.accept()              # another button's release never ends the held gesture
            return
        self._gesture_button = None
        self._release(event)

    def _press(self, event: QMouseEvent) -> None:
        self._cursor_point = self.mapToScene(event.position().toPoint())
        if (event.button() in (Qt.LeftButton, Qt.MouseButton.MiddleButton)
                and event.modifiers() & Qt.AltModifier and self._alt_family()):
            # P8-D10 a: under a height, texture or passability tool Alt+click
            # picks the value under the cursor and Alt+middle-click centres
            # the camera; neither strokes, pans nor adds a corner.
            point = self._event_grid(event)
            if self.object_input is not None and self.object_input.active():
                self.object_input.cancel()
            self._centring = event.button()
            if event.button() == Qt.LeftButton:
                self.terrain_pick_requested.emit(point.x()*20, point.y()*20)
            else:
                self.centre_camera_requested.emit(point.x()*20, point.y()*20)
            event.accept()
            return
        if self._brush is not None and self.object_input is not None:
            endpoint: QPointF = self._event_grid(event)
            if self.object_input.try_stroke_line(event, point_grid=(endpoint.x(), endpoint.y())):
                self.setFocus()
                return
        original_brush: bool = self._uses_original_stroke_input()
        if original_brush and event.button() in (Qt.LeftButton, Qt.MiddleButton):
            self.setFocus()
            self._drawing = True
            point = self._event_grid(event)
            mode: str = "smooth" if event.button() == Qt.MiddleButton else "invert" if event.modifiers() & Qt.ControlModifier else "primary"
            self.original_stroke_started.emit(point.x(), point.y(), mode)
            hub = self.object_input.controllers
            family = "texture" if self.object_tool == "Paint texture" else "height"
            if family == "height" and (hub.height.get("cadence") == "Original" or mode == "smooth" or hub.height.get("build_up")):
                self._original_repeat_timer.start()
            event.accept()
            return
        alt_hit = False
        if event.button() == Qt.LeftButton and event.modifiers() & Qt.AltModifier:
            point = self._event_grid(event)
            model = self._feature_model
            alt_hit = self._nearest_marker(event.position()) is not None or any(
                self._pick_feature(family, event.position()) is not None for family in self.feature_items)
            if (not alt_hit and model is not None and model.heights is not None
                    and 0 <= point.x() <= model.heights.shape[1]-1
                    and 0 <= point.y() <= model.heights.shape[0]-1):
                # Navigation cancels only a gesture in progress; a finished ruler stays.
                if self.object_input is not None and self.object_input.active():
                    self.object_input.cancel()
                self._centring = event.button()
                self.centre_camera_requested.emit(point.x()*20, point.y()*20)
                event.accept()
                return
        if event.button() == Qt.LeftButton and self._routed() and self._brush is None:
            self.setFocus()
            self._gesture_button = Qt.LeftButton
            self.object_input.press(event)
            return
        if (event.button() == Qt.MouseButton.MiddleButton and self._zone_drag is None
                and self._shift_zone_stroke(event, "erase_cells")):
            return
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            if self.object_input is not None and self.object_input.active():
                self.object_input.cancel()
            self._placement_drag = None
            self.clear_placement_preview()
            self._clear_zone_stroke()
            self._pan_position = event.position()
            self.viewport().unsetCursor()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        elif event.button() == Qt.MouseButton.LeftButton and self._brush is not None and not alt_hit:
            self.setFocus()
            self._drawing = True
            point = self._event_grid(event)
            self.stroke_started.emit(point.x(), point.y())
            event.accept()
        elif event.button() == Qt.MouseButton.LeftButton:
            self.setFocus()
            point = self._event_grid(event)
            from ..features import TOOLS
            if self.object_tool in TOOLS:
                shift = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
                if self.object_tool == "Tracks" and shift:
                    # H8: Ctrl+Shift starts a track, Shift extends it (Tracks controller).
                    start = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
                    self.track_point_requested.emit(*grid_to_world(point.x(), point.y()), start)
                    event.accept()
                    return
                if self.object_tool == "Tracks" and self.track_placement:
                    self._add_track_point(point)
                    event.accept()
                    return
                if self.object_tool == "AI Zones" and self._shift_zone_stroke(event, "paint_cells"):
                    return
                if (self.object_tool == "AI Zones" and event.modifiers() & Qt.KeyboardModifier.ControlModifier
                        and not shift):
                    self.zone_ctrl_requested.emit(*grid_to_world(point.x(), point.y()))
                    event.accept()
                    return
                if self.object_tool == "AI Zones" and self.zone_mode and self.zone_index >= 0:
                    if self.zone_mode in ("paint_cells", "erase_cells"):
                        self._zone_drag = dict(index=self.zone_index, mode=self.zone_mode,
                            shape=self.zone_brush, radius=self.zone_radius, cells=set(), last=point,
                            button=Qt.MouseButton.LeftButton)
                        self._accumulate_zone_cells(point)
                    elif self.zone_mode == "connect":
                        target = self._pick_feature("zones", event.position())
                        if target is not None and target[1] != self.zone_index:
                            self.zone_connect_requested.emit(self.zone_index, target[1])
                    elif self.zone_mode == "set_centre":
                        self.zone_centre_requested.emit(self.zone_index, point.x(), point.y())
                    event.accept()
                    return
                selected = self._pick_feature(TOOLS[self.object_tool], event.position())
                if self.object_tool == "Decals":
                    self._decal_press(event, point, selected)
                elif selected is not None:
                    self.select_feature(*selected, center=False)
                    self.feature_selected.emit(*selected)
                    if selected[0] == "decals":
                        # Commit once at release; the kernel validates before history.
                        self._decal_drag = (selected[1], point.x(), point.y())
            elif self.object_tool == "Place" and self.objects_editable:
                line = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
                self._placement_drag = (point.x(), point.y(), line)
                self.placement_preview_requested.emit(point.x(), point.y(), point.x(), point.y(), line)
            else:
                marker = self._nearest_marker(event.position())
                controller = getattr(self, "objects_controller", None)
                if controller is not None:
                    mode = ("toggle" if event.modifiers() & Qt.KeyboardModifier.ControlModifier else
                            "add" if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else "primary")
                    controller.select([marker.data(1).objectid] if marker else [], mode=mode)
                else:
                    self.scene().blockSignals(True)
                    self.scene().clearSelection()
                    if marker is not None:
                        marker.setSelected(True)
                    self.scene().blockSignals(False)
                    self._selection_changed()
                if marker is not None and self.objects_editable:
                    self._object_drag = True
                    self.object_drag_started.emit(point.x(), point.y())
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        owner = self._gesture_button
        if self._drawing and self._uses_original_stroke_input():
            self.object_input.controllers.strokes.set_modifier(bool(event.modifiers() & Qt.ControlModifier))
        if owner is not None and not event.buttons() & owner:
            # The backstop: the owning button is up but its release never
            # came (taken by a popup or modal); end the gesture before this
            # move can paint, drag or pan.
            self._end_gesture()
        if self._routed() and not self._centring and self._pan_position is None and self._brush is None:
            self._cursor_point = self.mapToScene(event.position().toPoint())
            point = self._event_grid(event)
            self.cursor_moved.emit(point.x(), point.y())
            self.object_input.move(event)
            return
        if self._centring:
            event.accept()
            return
        if self._pan_position is not None:
            delta = event.position() - self._pan_position
            self._pan_position = event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - round(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - round(delta.y()))
        point = self.mapToScene(event.position().toPoint())
        self._cursor_point = point
        if self._pan_position is None:
            self._update_decal_footprint(point, is_shift_held=bool(event.modifiers() & Qt.ShiftModifier))
            self._update_zone_footprint(point, is_shift_held=bool(event.modifiers() & Qt.ShiftModifier))
        if self._brush is not None and self.object_input is not None:
            stroke_point: PointXY | None = self.pick_terrain(event.position()) if self._pan_position is None else None
            self.object_input.update_stroke_line(stroke_point, event.modifiers())
        if self._overlay_style == "modern" and self._brush is not None:
            self.viewport().update()
        elif self._outline is not None:
            self._place_outline(point)
            self._outline.setVisible(self._brush is not None)
        gy = -point.y()
        if self._pan_position is None:
            # Phase 7 W2: no readout while the camera is dragged (as in 3D).
            self.cursor_moved.emit(point.x(), gy)
        if self._placement_drag is not None and self._pan_position is None:
            x, y, line = self._placement_drag
            self.placement_preview_requested.emit(x, y, point.x(), gy, line)
            event.accept()
        elif self._zone_drag is not None and self._pan_position is None:
            self._accumulate_zone_cells(QPointF(point.x(), gy))
            event.accept()
        elif self._drawing and self._pan_position is None:
            self.stroke_moved.emit(point.x(), gy)
            event.accept()
        elif self._object_drag and self._pan_position is None:
            self.object_drag_moved.emit(point.x(), gy, bool(event.modifiers() & Qt.KeyboardModifier.AltModifier))
            event.accept()
        elif self._pan_position is not None:
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def _release(self, event: QMouseEvent) -> None:
        if self._drawing and self._uses_original_stroke_input():
            self._drawing = False
            self._original_repeat_timer.stop()
            self.stroke_finished.emit()
            event.accept()
            return
        if event.button() == Qt.LeftButton and self._routed() and not self._centring and self._brush is None:
            self.object_input.release(event)
            return
        if self._centring:
            self._centring = False      # its own button (mouseReleaseEvent)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._placement_drag is not None:
            x, y, line = self._placement_drag
            point = self._event_grid(event)
            self._placement_drag = None
            self.clear_placement_preview()
            self.placement_gesture_requested.emit(x, y, point.x(), point.y(), line)
            event.accept()
        elif self._zone_drag is not None and event.button() == self._zone_drag["button"]:
            self._accumulate_zone_cells(self._event_grid(event))
            drag = self._zone_drag
            self._clear_zone_stroke()
            self.zone_cells_requested.emit(drag["index"], drag["mode"], tuple(sorted(drag["cells"])))
            event.accept()
        elif event.button() == Qt.MouseButton.LeftButton and self._decal_drag is not None:
            index, x, y = self._decal_drag
            self._decal_drag = None
            point = self._event_grid(event)
            if point.x() != x or point.y() != y:
                self.decal_move_requested.emit(index, point.x()-x, point.y()-y)
            event.accept()
        elif event.button() == Qt.MouseButton.LeftButton and self._object_drag:
            point = self._event_grid(event)
            self.object_drag_moved.emit(point.x(), point.y(), bool(event.modifiers() & Qt.KeyboardModifier.AltModifier))
            self._object_drag = False
            self.object_drag_finished.emit()
            event.accept()
        elif event.button() == Qt.MouseButton.LeftButton and self._drawing:
            point = self._event_grid(event)
            self.stroke_moved.emit(point.x(), point.y())
            self._drawing = False
            self.stroke_finished.emit()
            event.accept()
        elif event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._pan_position = None
            self.unsetCursor()
            if self.object_input is not None:
                self.object_input.refresh_cursor()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        if self.object_input is not None:
            self.object_input.leave()
        self._cursor_point = None
        self._update_decal_footprint(None, is_shift_held=False)
        if self._overlay_style == "modern" and self._brush is not None:
            self.viewport().update()
        if self._outline is not None:
            self._outline.hide()
        super().leaveEvent(event)

    @property
    def track_placement(self):
        return self.pending_track.active

    @track_placement.setter
    def track_placement(self, active):
        self.pending_track.active = bool(active)

    @property
    def pending_track_points(self):
        return self.pending_track.points
