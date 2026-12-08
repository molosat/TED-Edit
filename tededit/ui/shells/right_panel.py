"""Pinnable schema details and view layers, retained while the shell is parked."""
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QSize, Qt, QTimer
from PySide6.QtGui import QAccessible
from PySide6.QtWidgets import (QAbstractButton, QButtonGroup, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
                              QScrollArea, QTabWidget, QVBoxLayout, QWidget)
from ..activity import milliseconds_since_input
from ..bindings import Binder, Links
from ..controls import RowCaptions, build_control, configure_modern_form, explicitly_hidden, modern_setting_caption
from ..palette_editor import PaletteEditor
from .selection_tab import SelectionTab
from .outliner_tab import OutlinerTab
from .history_tab import HistoryTab
from ..check_panel import CheckPanel
from ..console_panel import ConsolePanel
from ..game_log import GameLogPanel
from ..gameplay_panel import GameplayPanel
from ..theme import apply_theme, retag, theme_batch
from ..theme.tokens import (DETAILS_LABEL_MIN_PX, DETAILS_TRACK_MIN_PX, DETAILS_VALUE_MIN_PX,
                            PANEL_HEADER_MIN_HEIGHT_PX, PANEL_INSET_PX, PANEL_LABEL_HELP_GAP_PX,
                            PANEL_ROW_GAP_PX, PANEL_SECTION_GAP_PX)
from ..theme.widgets import IconTabBar, SegmentedControl, ToggleSwitch, ValueSlider
from ..scatter_editors import OptionalNumber
from ..timers import call_later
from .detail_scroll import DetailContentHeight

from ...controllers.density_tool import RECTANGLE_DIMENSIONS, RING_DIMENSIONS
from ...controllers.features import FEATURE_DETAILS_LEAD, TRACK_TEXTURE_MOTION_KEYS, ZONE_MODES
from ...controllers.objects import MAX_SCATTER_SPACING_WORLD, SCATTER_SPACING_DECIMALS, ObjectsController
from ...controllers.base import ToolController
from ...controllers.schema import Applicability, Choice, Registry, SchemaError, Setting
from ...controllers.search import SearchEntry, fuzzy_score
from ...controllers.terrain import TerrainController, WATER_DETAILS_GROUPS, WaterController
from ...session import Session
from ...spline_groups import SplineGroup
from .context_bar import CELL_SNAP_KEY, DEFAULT_RANK, RANKING, shared_detail_keys
from .hint_pill import SCATTER_HINTS

if TYPE_CHECKING:
    from ..main_window import MainWindow

HEIGHT_BRUSH_LEAD_COUNT = 2
REATTACH_STEP_MS = 50   # between parked pages coming back after a theme switch
SCATTER_FIELD_COMMANDS = ("objects.field_apply", "objects.field_cancel")
SPLINE_ACTIONS = ("objects.spline_apply", "objects.spline_cancel")
# Interval and heading stay above the draft actions so both are reachable without opening Advanced.
SPLINE_PRIMARY_KEYS = frozenset(("objects.spline_interval", "objects.spline_heading"))
SPLINE_GROUP_COMMANDS = ("objects.spline_edit", "objects.spline_detach", "objects.spline_reroll")
SCATTER_LEGACY_ROWS = frozenset(("objects.scatter_ring_inner", "objects.palette_load"))
SELECT_ACTIONS = ("objects.duplicate", "objects.delete")
OBJECT_PAIRED_COMMANDS = frozenset((*SPLINE_ACTIONS, *SCATTER_FIELD_COMMANDS))
APPLY_ACTION_STRETCH = 2
OBJECTS = "objects"
SELECT = "Select"
SPLINE = "Spline"
SCATTER = "Scatter"
PLACE = "Place"
EYEDROPPER = "Eyedropper"
RULER = "Ruler"
DENSITY = "Density"
RATE = "Rate"
BRUSH = "Brush"
FIELD = "Field"
PALETTE = "Palette"
PROPERTIES = "Properties"
MODE = "Mode"
SOURCE = "Source"
ARRANGE_SELECTION = "Arrange selection"
SELECTION_OPERATIONS = "Selection operations"
PLACEMENT_LIST = "Placement list"
PLACEMENT_SPACING = "Placement spacing"
PLACEMENT_OPTIONS = "Placement options"
RANDOM_ANGLE_KEY = "objects.random_angle"
SPLINE_GROUP = "Spline group"
SPLINE_OPTIONS = "Spline options"
SPLINE_ADVANCED = "Spline advanced"
SCATTER_ADVANCED = "Scatter advanced"
ADVANCED_OPTIONS = "Advanced options"
DISCLOSURE_CLOSED = "▸"
DISCLOSURE_OPEN = "▾"
EYEDROPPER_HINT = "Click an object to sample its type. Ctrl-click keeps Eyedropper active."
RULER_HINT = "Click two points on the map. The distance appears in the status strip."
ARRANGE_GROUPS: dict[str, tuple[str, ...]] = {
    "Grid": ("grid_columns", "grid_spacing", "arrange_grid"),
    "Circle": ("circle_radius", "circle_start", "circle_facing", "arrange_circle"),
    "Align / Distribute": ("align_axis", "align_to", "align", "distribute"),
    "Other": ("snap_step", "snap_headings", "face_point", "drop_to_terrain", "raise_offset", "raise_by",
              "replace_type"),
}
ARRANGE_FOCUS: dict[str, str] = {
    "objects.arrange_grid": "objects.grid_columns",
    "objects.arrange_circle": "objects.circle_radius",
    "objects.align": "objects.align_axis",
    "objects.distribute": "objects.align_axis",
}
OBJECT_SETTING_GROUPS: dict[str, str] = {
    "objects.mode": MODE,
    "objects.placement_type": SOURCE,
    "objects.spline_types": SOURCE,
    "objects.scatter_density": SCATTER,
    "objects.spacing": PLACEMENT_SPACING,
    CELL_SNAP_KEY: PLACEMENT_OPTIONS,
    RANDOM_ANGLE_KEY: PLACEMENT_OPTIONS,
    "objects.add_list": PLACEMENT_LIST,
    **{f"objects.{name}": group for group, names in ARRANGE_GROUPS.items() for name in names},
}
OBJECT_GROUP_ORDER = (
    MODE, SOURCE, SELECT, ARRANGE_SELECTION, SELECTION_OPERATIONS, PROPERTIES, SPLINE, SCATTER,
    SPLINE_GROUP, SPLINE_ADVANCED, SCATTER_ADVANCED, PALETTE, PLACE, PLACEMENT_OPTIONS, PLACEMENT_SPACING, PLACEMENT_LIST,
    EYEDROPPER, RULER,
)
OBJECT_GROUP_TITLES: dict[str, str] = {
    PALETTE: "Contents",
    **dict.fromkeys((MODE, SOURCE, SPLINE, SPLINE_OPTIONS, DENSITY, SPLINE_GROUP, PLACEMENT_SPACING, *ARRANGE_GROUPS), ""),
}
OBJECT_PRIMARY_FIELDS = ("objects.mode", "objects.spline_types", "objects.placement_type",
                         "objects.scatter_shape", "objects.scatter_fill")
PLACEMENT_MODES = (PLACE, SPLINE, SCATTER)
SCATTER_DETAIL_SHAPES: dict[str, str] = {
    "objects.scatter_radius": BRUSH,
    **dict.fromkeys((f"objects.{name}" for name in RING_DIMENSIONS), "Ring"),
    **dict.fromkeys((f"objects.{name}" for name in RECTANGLE_DIMENSIONS), "Rectangle"),
}
MODERN_COMMAND_LABELS: dict[str, str] = {
    "decals.place_centre": "Place at view centre",
    "objects.palette_add": "Add selected asset",
    "objects.reroll_seed": "Re-roll",
    "objects.clear_add_list": "Clear placement list",
    "objects.delete": "Delete selected objects",
    "objects.spline_cancel": "Cancel",
    "objects.field_cancel": "Cancel",
    "objects.spline_reroll": "Re-roll",
}
OBJECT_CAPTIONS: dict[str, str] = {
    "objects.placement_type": "Current type",
    "objects.spline_interval": "Spline interval",
    "objects.spline_types": "Asset source",
    "objects.scatter_radius": "Brush radius",
    "objects.grid_spacing": "Grid spacing",
}
DETAILS_PAGE_TITLES: dict[str, str] = {"cinematics": "Cinematics", "events": "Events"}
MASK = "Mask"
MASK_DISCLOSURE = "maskDisclosure"
MASK_FAMILIES = ("height", "texture", "passability")
SPECIALIST_DETAILS_LEAD: dict[str, tuple[str, ...]] = {
    **FEATURE_DETAILS_LEAD,
    "water": tuple(name for names in WATER_DETAILS_GROUPS.values() for name in names),
}

# Decision 10: a Tool Details page shows its controller's commands, less those
# reached another way, plus the ones another controller owns for the tool.
HIDDEN_COMMANDS = frozenset({
    "brush.smaller", "brush.larger",                         # keyboard brush steps
    "objects.rotate_left", "objects.rotate_right", "objects.rotate",
    "objects.cut", "objects.copy", "objects.paste",          # shortcuts and the Edit menu
    *(f"zones.{mode}" for mode in ZONE_MODES),               # the bar's zone mode control
    "paths.new", "paths.store", "paths.delete",              # the paths list's own buttons (X4)
    "height.load_tip",                                       # File > Import (X7)
    "presets.save", "presets.delete",                        # Tools > Brush presets (X8)
    "checkpoints.jump", "checkpoints.diff", "checkpoints.delete",    # the checkpoints list's buttons (X8)
    "objects.z_spread_50",                                    # Edit > Scatter field (M9)
    "space.backdrop",                                        # Tools > Place backdrop or planet (M9)
    "generators.erosion", "generators.autopaint",            # Tools > Erosion and Auto-paint (M10)
    "scripting.console", "scripting.batch",                  # Tools > Python console and Macros (M12)
    "tactical.preview", "tactical.next_opening"})            # View > Camera (M11)
# The polygon fills (X2) apply and cancel from the paint tools' pages.
EXTRA_COMMANDS = {"texture": ("materials.load", "materials.save", "shape.apply", "shape.cancel"),
                  "passability": ("shape.apply", "shape.cancel"), "cinematics": ("tool.events",)}
# A shared page editor shows every setting and command with these prefixes
# itself (its file commands, slots, timeline and toggles), so the page holds
# the editor alone plus the commands it lacks.
PAGE_OWNS = {"cinematic_keys": ("cinematics.", "cinematic."), "replay_events": ("events.", "replay."),
             "map_fields": ("environment.", "materials.")}
# The document a tool's edits target, named in the Tool Details header.
PAGE_TARGETS = {"cinematics": ("cinematic", "Cinematic"), "events": ("replay", "Replay")}
# Commands a setting's control runs, so the setting reaches them.
SETTING_COMMANDS = {"zones.zone_mode": tuple(f"zones.{mode}" for mode in ZONE_MODES),
                    # The protect regions list carries its own buttons (Phase 8 X1).
                    "protect.regions": ("protect.draw", "protect.delete", "protect.clear"),
                    # So does the paths list (Phase 8 X4).
                    "paths.paths": ("paths.new", "paths.store", "paths.delete"),
                    # And the object layers list (Phase 8 X5).
                    "object_layers.rows": tuple(f"object_layers.{name}" for name in (
                        "new", "rename", "delete", "assign", "unassign", "toggle_hidden", "toggle_locked",
                        "clear_focus", "frame_focus", "select_focused")),
                    # And the checkpoints list (Phase 8 X8).
                    "checkpoints.rows": ("checkpoints.jump", "checkpoints.diff", "checkpoints.delete")}
# Commands placed inside a setting group rather than below the page.
COMMAND_GROUPS = {
    **{f"{family}.mask_polygon_{action}": MASK for family in MASK_FAMILIES
       for action in ("draw", "clear")},
    **dict.fromkeys(("height.recompute", "height.load_png", "height.export_png"), "Height Map"),
    **dict.fromkeys(("tracks.add_point", "tracks.move_point", "tracks.delete_point", "tracks.set_point",
                     "tracks.set_width"), "Current Control Point"),
    **dict.fromkeys(("zones.add_hint", "zones.remove_hint", "zones.replace_hint", "zones.set_hint_value"), "Hints"),
    **dict.fromkeys(("zones.reset_connections", "zones.auto_connect"), "Zone"),
    "zones.generate": "Generation",
    # The slot tools (X2) sit with the slot materials.
    **dict.fromkeys(("texture.replace_slot", "texture.swap_slots", "texture.clear_unused"), "Material Settings"),
    **{f"objects.{name}": group for group, names in ARRANGE_GROUPS.items() for name in names},
    **dict.fromkeys(("objects.select_by_owner", "objects.select_by_category", "objects.select_by_type",
                     "objects.select_in_zone", "objects.group", "objects.ungroup"), SELECTION_OPERATIONS),
    **dict.fromkeys(SELECT_ACTIONS, SELECT),
    **dict.fromkeys(SPLINE_GROUP_COMMANDS, SPLINE_GROUP),
    "objects.place_at_centre": PLACE,
    "objects.clear_add_list": PLACEMENT_LIST,
    "objects.reapply_scatter": DENSITY,
    **dict.fromkeys(("objects.palette_add", "objects.palette_remove", "objects.palette_clear",
                     "objects.reroll_seed"), PALETTE),
}


@contextmanager
def accessibility_paused() -> Iterator[None]:
    """Pause Qt accessibility notifications while a hidden page is built.

    While a Windows accessibility client is attached, every widget text change
    raises an event, which made each number box cost ~0.8 ms instead of ~0.05 ms
    (the Environment page builds over a hundred). No client can see a hidden page, and it
    reads the page when it is shown, so nothing is lost."""
    was_active: bool = QAccessible.isActive()
    QAccessible.setActive(False)
    try:
        yield
    finally:
        QAccessible.setActive(was_active)


def object_setting_group(key: str, setting: Setting) -> str:
    group: str = SPLINE_OPTIONS if setting.group == SPLINE and key not in SPLINE_PRIMARY_KEYS else setting.group
    return OBJECT_SETTING_GROUPS.get(key, group)


def details_setting_caption(key: str, owner: ToolController, setting: Setting) -> str:
    return OBJECT_CAPTIONS.get(key, modern_setting_caption(key, owner, setting))


def placement_options_in_mode(controller: ObjectsController) -> bool:
    mode = controller.get("mode")
    return mode in (SELECT, PLACE) or (mode == SCATTER and not controller.density.active())


def setting_in_details_mode(owner: ToolController, key: str, setting: Setting) -> bool:
    """Whether the current Details page can show the setting without changing tools or modes."""
    if lazy_pending(owner, setting):
        return False
    if isinstance(owner, WaterController):
        return not owner.is_unused(setting.name)
    if not isinstance(owner, ObjectsController):
        return True
    if key in SCATTER_LEGACY_ROWS:
        return False
    group = object_setting_group(key, setting)
    mode = owner.get("mode")
    if group == PLACEMENT_OPTIONS:
        return placement_options_in_mode(owner) and (key != RANDOM_ANGLE_KEY or mode != SELECT)
    if group in (SOURCE, PLACEMENT_LIST, PLACEMENT_SPACING):
        return mode in {
            SOURCE: (*PLACEMENT_MODES, EYEDROPPER),
            PLACEMENT_LIST: (PLACE, EYEDROPPER),
            PLACEMENT_SPACING: (PLACE, SPLINE),
        }[group] and (key != "objects.spline_types" or mode == SPLINE)
    if group in (SPLINE_OPTIONS, SPLINE_GROUP):
        return mode == SPLINE
    if group in (DENSITY, FIELD):
        return owner.density.active()
    if group == PALETTE:
        return owner.density.active() or (mode == SPLINE and owner.get("spline_types") == PALETTE)
    if group in (*ARRANGE_GROUPS, PROPERTIES):
        return mode == SELECT
    return group in (MODE, mode)


def details_settings(registry: Registry, controller_id: str) -> dict[str, Setting]:
    entries: list[tuple[str, Setting]] = [
        (key, setting) for key, (owner, setting) in registry.settings() if owner.id == controller_id]
    if controller_id == OBJECTS:
        return dict(ObjectsDetails.ordered_settings(entries))
    ordered: dict[str, Setting] = dict(sorted(entries, key=lambda entry: entry[1].pane_order))
    lead: tuple[str, ...] = _lead_keys(controller_id)
    missing: set[str] = set(lead).difference(ordered)
    if missing:
        raise SchemaError(f"Missing leading Tool Details settings for {controller_id}: {sorted(missing)}")
    return {**{key: ordered[key] for key in lead}, **ordered}


def _lead_keys(controller_id: str) -> tuple[str, ...]:
    if controller_id not in MASK_FAMILIES:
        return tuple(f"{controller_id}.{name}" for name in SPECIALIST_DETAILS_LEAD.get(controller_id, ()))
    bar: tuple[str, ...] = RANKING[controller_id][DEFAULT_RANK].bar
    if controller_id == "height":
        # The operation picker wraps at narrow widths. Put Radius above it and leave Strength in Brush.
        return tuple(reversed(bar[:HEIGHT_BRUSH_LEAD_COUNT]))
    return bar


def specialist_group(controller_id: str, setting: Setting) -> str:
    if controller_id == "water":
        return next((group for group, names in WATER_DETAILS_GROUPS.items() if setting.name in names), setting.group)
    if controller_id == "tracks" and setting.name in TRACK_TEXTURE_MOTION_KEYS:
        return "Texture motion"
    if controller_id == "decals" and setting.name == "picker":
        return "Decal"
    return setting.group


def selection_summary_text(count: int) -> str:
    if count == 0:
        return "Click or drag on the map to select objects."
    if count == 1:
        return "1 object selected"
    return f"{count} objects selected"


def details_editor_focus(control: QWidget, *, before_reveal: bool = False) -> QWidget | None:
    preferred: QWidget = control.draft_focus_widget() if hasattr(control, "draft_focus_widget") else control
    for candidate in (preferred, *control.findChildren(QWidget)):
        if candidate.focusPolicy() == Qt.FocusPolicy.NoFocus:
            continue
        if before_reveal:
            # The setting gate predicts the outer control; local gates such as an off spin still apply.
            if candidate is control or (candidate.isEnabledTo(control) and candidate.isVisibleTo(control)):
                return candidate
        elif candidate.isEnabled() and candidate.isVisible():
            return candidate
    return None


# Setting groups built only once their controller has something for them (the
# lazy-widget rule): no hidden editor walks the theme or a switch before then.
LAZY_GROUPS = {("height", "Brush image"): lambda controller: controller.tip is not None,
               # Brush presets (X8): built once the family has a preset.
               **{(family, "Presets"): (lambda controller: bool(controller.hub.presets.names(controller.id)))
                  for family in ("height", "texture", "passability")},
               # The Density fill's field rows (M9): built once the fill is first chosen.
               (OBJECTS, FIELD): lambda controller: controller.field_ready()}
LAZY_SIGNALS = {("height", "Brush image"): "tip",
                **{(family, "Presets"): "presets" for family in ("height", "texture", "passability")},
                (OBJECTS, FIELD): "scatter_fill"}


def lazy_pending(controller, setting) -> bool:
    """Whether ``setting`` belongs to a lazy group (LAZY_GROUPS) that its
    controller does not have yet, so the page has not built it."""
    ready = LAZY_GROUPS.get((controller.id, setting.group))
    return ready is not None and not ready(controller)


def tool_commands(registry, controller_id):
    """The command ids a controller's Tool Details page shows, in schema order."""
    own = tuple(cid for cid, (controller, _command) in registry.commands()
                if controller.id == controller_id and cid not in HIDDEN_COMMANDS)
    return own + EXTRA_COMMANDS.get(controller_id, ())


# Page editors built at idle once a map is open: the Environment page's first
# build (90 fields) is 250-300 ms natively, over the 150 ms first-open budget,
# and so are Texture's and Passability's on a big map (about 350 and 340 ms).
# The first slice waits out the turns after an open or switch, whose
# first frames and deferred refreshes it would otherwise compete with.
PREBUILT = ("environment", "cinematics", "events", "texture", "passability")
# The two pages whose build is about 0.2 s each on a big map: MainWindow builds them
# while the map-load overlay still holds map input, so they never land under the
# user's first click after a load.
BUILT_UNDER_MAP_LOAD_OVERLAY: tuple[str, ...] = ("environment", "texture")
PREBUILD_DELAY_MS = 500
# A page build is one 120-150 ms GUI turn: it waits until the user has left
# the mouse and keyboard alone this long, so it does not land under a drag or
# a stroke that starts right after a map loads.
PREBUILD_INPUT_QUIET_MS = 500


def _input_is_recent() -> bool:
    idle_ms: int | None = milliseconds_since_input()
    return idle_ms is not None and idle_ms < PREBUILD_INPUT_QUIET_MS


def layer_setting(key):
    return key in ("protect.regions", "object_layers.rows") or (
        key.startswith("view.") and (key.endswith(("_visible", "_opacity"))
                                     or key in ("view.faction_filter", "view.openness_class",
                                                "view.ranges_selection", "view.grid", "view.compass")))


class DetailsNumberRow(QWidget):
    """Caption and number pair that mirrors the control's visibility through eventFilter,
    so callers hide only the control."""

    def __init__(self, control: ValueSlider | OptionalNumber, caption: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.control: ValueSlider | OptionalNumber = control
        self.caption = QLabel(caption, self)
        self.caption.setWordWrap(True)
        self.caption.setBuddy(control.draft_focus_widget())
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(PANEL_ROW_GAP_PX)
        self.row.addWidget(self.caption)
        was_hidden: bool = explicitly_hidden(control)
        self.row.addWidget(control, 1)
        if isinstance(control, ValueSlider):
            control.arrange_details_pair()
            self.field: QWidget = control.inner
        else:
            self.field = control.spin
        if was_hidden:
            self.hide()
        control.installEventFilter(self)

    def minimumSizeHint(self) -> QSize:
        # The current wide layout must let the scroll viewport shrink far
        # enough to reach the stacked layout.
        return QSize(0, super().minimumSizeHint().height())

    def measure_value_width(self) -> int:
        if isinstance(self.control, ValueSlider):
            if self.control.isEnabled():
                return self.control.value_width_hint_px
            # Disabled fields only need room for their readout. Their legal
            # input bounds reserve space when they become editable.
            return self.control.measure_value_width((self.control.text(),))
        return self.field.sizeHint().width()

    def place_columns(self, stacked: bool, label_width_px: int, value_width_px: int) -> None:
        direction = QHBoxLayout.Direction.TopToBottom if stacked else QHBoxLayout.Direction.LeftToRight
        if self.row.direction() != direction:
            self.row.setDirection(direction)
        if self.caption.minimumWidth() != label_width_px:
            self.caption.setFixedWidth(label_width_px)
        if self.field.minimumWidth() != value_width_px or self.field.maximumWidth() != value_width_px:
            self.field.setFixedWidth(value_width_px)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.control and event.type() in (QEvent.Type.ShowToParent, QEvent.Type.HideToParent):
            self.setVisible(not explicitly_hidden(self.control))
        if watched is self.control and event.type() == QEvent.Type.EnabledChange:
            self.updateGeometry()
        return super().eventFilter(watched, event)


class DetailsForm(QFormLayout):
    """One label and value width and one wrap decision per section."""

    def __init__(self, box: QWidget) -> None:
        super().__init__(box)
        self.number_rows: dict[QWidget, DetailsNumberRow] = {}
        configure_modern_form(self)
        self.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

    def add_setting(self, control: QWidget, caption: str = "") -> QLabel | None:
        if caption and isinstance(control, (ValueSlider, OptionalNumber)):
            row = DetailsNumberRow(control, caption, self.parentWidget())
            self.number_rows[control] = row
            self.addRow(row)
            return row.caption
        if caption:
            self.addRow(caption, control)
        else:
            self.addRow(control)
        return self.labelForField(control)

    def setting_row(self, control: QWidget) -> QWidget:
        return self.number_rows.get(control, control)

    def setGeometry(self, rect: QRect) -> None:
        if self.number_rows:
            self._place_number_columns(rect.marginsRemoved(self.contentsMargins()).width())
        super().setGeometry(rect)
        for row in self.number_rows.values():
            if not row.isHidden():
                # The form can settle before a queued child layout, leaving the value edge at its old position.
                row.control.layout().activate()

    def _place_number_columns(self, width_px: int) -> None:
        rows: list[DetailsNumberRow] = [row for row in self.number_rows.values() if not row.isHidden()]
        if not rows or width_px <= 0:
            return
        label_width_px: int = max(DETAILS_LABEL_MIN_PX, *(row.caption.minimumSizeHint().width() for row in rows))
        value_width_px: int = max(DETAILS_VALUE_MIN_PX, *(row.measure_value_width() for row in rows))
        pair_overhead_px: int = DETAILS_TRACK_MIN_PX + PANEL_ROW_GAP_PX
        required_width_px: int = label_width_px + PANEL_ROW_GAP_PX + pair_overhead_px + value_width_px
        stacked: bool = width_px < required_width_px
        has_pair: bool = any(isinstance(row.control, OptionalNumber) or row.control.slider is not None for row in rows)
        available_value_px: int = width_px - pair_overhead_px if has_pair else width_px
        for row in rows:
            row.place_columns(stacked, width_px if stacked else label_width_px,
                              min(value_width_px, max(1, available_value_px)))


@dataclass(frozen=True)
class ObjectsSettingPreview:
    """Run the existing setting gate against proposed mode, fill and shape."""

    controller: ObjectsController
    values: dict[str, str]

    def get(self, name: str) -> object:
        return self.values[name] if name in self.values else self.controller.get(name)

    def _select_tool_active(self) -> bool:
        active_tool: str = self.controller.hub.tool()
        # An Objects mode change can move Place to Select; browsing Details leaves other tools active.
        return active_tool == SELECT or (active_tool == PLACE and self.values.get("mode") == SELECT)

    def __getattr__(self, name: str) -> object:
        # Selection and any field draft still belong to the live controller.
        return getattr(self.controller, name)


class ObjectsDetails(QObject):
    """Presents the bound Objects editors and commands in mode order."""

    def __init__(
        self, controller: ObjectsController, page: QWidget, groups: dict[str, DetailsForm],
        controls: dict[str, QWidget], buttons: dict[str, QPushButton],
    ) -> None:
        super().__init__(page)
        self.controller: ObjectsController = controller
        self.page: QWidget = page
        self.groups: dict[str, DetailsForm] = groups
        self.controls: dict[str, QWidget] = controls
        self.buttons: dict[str, QPushButton] = buttons
        self.disclosures: dict[str, QPushButton] = {}
        self.bodies: dict[str, QWidget] = {}
        self.sections: dict[str, QWidget] = {name: form.parentWidget() for name, form in groups.items()}
        self._build_readouts()
        self._build_hints()
        self.field_actions: QWidget = self._add_actions(SCATTER, SCATTER_FIELD_COMMANDS)
        self._add_actions(SPLINE, SPLINE_ACTIONS)
        self._build_spacing_suggestion()
        self._build_arrange()
        self._add_disclosure(SPLINE_ADVANCED, ADVANCED_OPTIONS, "objectsSplineAdvanced", (SPLINE_OPTIONS,))
        self._add_disclosure(SCATTER_ADVANCED, ADVANCED_OPTIONS, "objectsScatterAdvanced", (DENSITY, FIELD))
        self._apply_group_order()

    @staticmethod
    def ordered_settings(entries: list[tuple[str, Setting]]) -> list[tuple[str, Setting]]:
        primary_order: dict[str, int] = {key: index for index, key in enumerate(OBJECT_PRIMARY_FIELDS)}
        visible_entries: list[tuple[str, Setting]] = [entry for entry in entries if entry[0] not in SCATTER_LEGACY_ROWS]
        return sorted(visible_entries, key=lambda entry: primary_order.get(entry[0], len(primary_order) + entry[1].pane_order))

    @staticmethod
    def caption(key: str, controller: ObjectsController, setting: Setting) -> str:
        return details_setting_caption(key, controller, setting)

    @staticmethod
    def add_group(page: QWidget, group: str) -> DetailsForm:
        title: str = OBJECT_GROUP_TITLES.get(group, group)
        box: QWidget = QGroupBox(title, page) if title else QWidget(page)
        page.layout().addWidget(box)
        form: DetailsForm = DetailsForm(box)
        if group in (MODE, SOURCE, SPLINE):
            form.setContentsMargins(PANEL_INSET_PX, 0, PANEL_INSET_PX, 0)
        if group == MODE:
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        return form

    @classmethod
    def build_setting(cls, panel: "RightPanel", page: QWidget, groups: dict[str, DetailsForm],
                      controller: ObjectsController, key: str, setting: Setting) -> tuple[QWidget | None, QLabel | None]:
        presentation: Setting = replace(setting, editor_id=None) if key == "objects.mode" else setting
        control: QWidget | None = build_control(panel.scope, key, presentation, page)
        if control is None:  # Embedded controls are supplied by their owning editor.
            return None, None
        if isinstance(control, SegmentedControl):
            control.set_wrapping()
        group: str = object_setting_group(key, setting)
        if group not in groups:
            groups[group] = cls.add_group(page, group)
        caption: str = cls.caption(key, controller, setting)
        control.setAccessibleName(caption)
        has_caption: bool = key == "objects.mode" or (
            not isinstance(control, ToggleSwitch) and caption.casefold() != group.casefold()
        )
        return control, groups[group].add_setting(control, caption if has_caption else "")

    @classmethod
    def add_command(cls, page: QWidget, groups: dict[str, DetailsForm], command_id: str, button: QPushButton) -> None:
        if command_id in OBJECT_PAIRED_COMMANDS:
            return  # The pending actions share one row underneath the preview.
        group: str = COMMAND_GROUPS.get(command_id, "")
        if not group:
            page.layout().addWidget(button)
            return
        if group not in groups:
            groups[group] = cls.add_group(page, group)
        groups[group].addRow(button)

    @staticmethod
    def build_command_button(
        panel: "RightPanel", page: QWidget, controls: dict[str, QWidget], command_id: str,
    ) -> QPushButton:
        if command_id == "objects.palette_remove":
            # The table owns this action because it operates on its selected row.
            palette_editor: PaletteEditor = controls["objects.palette"]
            assert palette_editor.remove_button is not None
            palette_editor.remove_button.setObjectName(command_id)
            return palette_editor.remove_button
        button: QPushButton = panel._build_command_button(page, command_id)
        button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        return button

    def _build_readouts(self) -> None:
        self.selection_summary: QLabel = self._insert_readout(SELECT, "objectsSelectionSummary")
        self.spline_summary: QLabel = self._insert_readout(SPLINE, "objectsSplineSummary", at_end=True)
        self.source_summary: QLabel = self._insert_readout(SOURCE, "objectsSourceSummary", at_end=True)

    def _build_hints(self) -> None:
        scatter_form: DetailsForm = self.groups[SCATTER]
        self.hint: QLabel = QLabel(scatter_form.parentWidget())
        self.hint.setObjectName("objectsScatterHint")
        self.hint.setWordWrap(True)
        shape_row: int
        _role: QFormLayout.ItemRole
        shape_row, _role = scatter_form.getWidgetPosition(self.controls["objects.scatter_shape"])
        scatter_form.insertRow(shape_row + 1, self.hint)
        self._insert_readout(EYEDROPPER, "objectsEyedropperHint").setText(EYEDROPPER_HINT)
        self._insert_readout(RULER, "objectsRulerHint").setText(RULER_HINT)

    def _build_spacing_suggestion(self) -> None:
        density_form: DetailsForm = self.groups[DENSITY]
        self.spacing: QPushButton = QPushButton(density_form.parentWidget())
        self.spacing.setObjectName("scatterSpacingSuggestion")
        spacing_tip: str = "Use spacing based on the largest known size in the current contents"
        self.spacing.setToolTip(spacing_tip)
        self.spacing.setStatusTip(spacing_tip)
        self.spacing.hide()
        spacing_control: QWidget = self.controls["objects.scatter_spacing"]
        spacing_row: int
        _role: QFormLayout.ItemRole
        spacing_row, _role = density_form.getWidgetPosition(density_form.setting_row(spacing_control))
        density_form.insertRow(spacing_row + 1, self.spacing)
        self._suggested_spacing_world = 0.0

    def _apply_group_order(self) -> None:
        layout: QVBoxLayout = self.page.layout()
        for index, name in enumerate(OBJECT_GROUP_ORDER):
            layout.insertWidget(index, self.sections[name])

    def _insert_readout(self, group: str, name: str, *, at_end: bool = False) -> QLabel:
        if group not in self.groups:
            box: QGroupBox = QGroupBox(group, self.page)
            self.groups[group] = DetailsForm(box)
            self.sections[group] = box
        form: DetailsForm = self.groups[group]
        label: QLabel = QLabel(form.parentWidget())
        label.setObjectName(name)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.insertRow(form.rowCount() if at_end else 0, label)
        return label

    def _add_actions(self, group: str, command_ids: tuple[str, str]) -> QWidget:
        form: DetailsForm = self.groups[group]
        holder: QWidget = QWidget(form.parentWidget())
        row: QHBoxLayout = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(PANEL_ROW_GAP_PX)
        apply_id, cancel_id = command_ids
        row.addWidget(self.buttons[apply_id], APPLY_ACTION_STRETCH)
        row.addWidget(self.buttons[cancel_id], 1)
        form.addRow(holder)
        return holder

    def _add_disclosure(self, name: str, title: str, object_name: str, children: tuple[str, ...]) -> None:
        holder: QWidget = QWidget(self.page)
        section: QVBoxLayout = QVBoxLayout(holder)
        section.setContentsMargins(PANEL_INSET_PX, 0, PANEL_INSET_PX, 0)
        section.setSpacing(PANEL_ROW_GAP_PX)
        toggle: QPushButton = QPushButton(holder)
        toggle.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        toggle.setCheckable(True)
        toggle.setAccessibleName(title)
        toggle.setToolTip(f"Show or hide {title.lower()}")
        toggle.setObjectName(object_name)
        section.addWidget(toggle)
        body: QWidget = QWidget(holder)
        rows: QVBoxLayout = QVBoxLayout(body)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(PANEL_ROW_GAP_PX)
        for group in children:
            if group in self.sections:
                rows.addWidget(self.sections[group])
        section.addWidget(body)
        self.disclosures[name] = toggle
        self.bodies[name] = body
        self.sections[name] = holder
        self._sync_disclosure(name, opened=False)

    def _build_arrange(self) -> None:
        self._add_disclosure(ARRANGE_SELECTION, ARRANGE_SELECTION, "objectsArrangeDisclosure",
                             tuple(ARRANGE_GROUPS))
        body: QWidget = self.bodies[ARRANGE_SELECTION]
        choices: tuple[Choice, ...] = tuple(Choice(name, name) for name in ARRANGE_GROUPS)
        self.arrange: SegmentedControl = SegmentedControl(choices, body)
        self.arrange.set_wrapping()
        self.arrange.setAccessibleName("Arrangement")
        self.arrange.setToolTip("Choose how to arrange the selected objects")
        for button, name in zip(self.arrange.buttons, ARRANGE_GROUPS):
            button.setObjectName(f"objectsArrange{name}")
        body.layout().insertWidget(0, self.arrange)
        self.arrange.set_binding_value(next(iter(ARRANGE_GROUPS)))
        self._sync_arrangement()

    def register_handlers(self, panel: "RightPanel") -> None:
        links: Links = panel.scope._links
        links.connect(self.controller.changed, self._on_objects_setting_changed)
        links.connect(self.controller.footprints_updated, self._invalidate_spacing_suggestion)
        links.connect(self.controller.availability_changed, self._on_objects_availability_changed)
        links.connect(self.controller.density_inputs_prepared, self._on_density_inputs_prepared)
        links.connect(self.arrange.committed, self._on_arrangement_committed)
        links.connect(self.spacing.clicked, self._on_spacing_clicked)
        for name, toggle in self.disclosures.items():
            links.connect(toggle.toggled, partial(self._on_disclosure_toggled, name))
        for command_id in SPLINE_GROUP_COMMANDS:
            self.buttons[command_id].installEventFilter(self)
        self.sync()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.EnabledChange:
            self._sync_spline_commands()
        return super().eventFilter(watched, event)

    def _on_objects_setting_changed(self, name: str) -> None:
        if name in ("palette", "placement_type"):
            self._invalidate_spacing_suggestion()
        if name in ("palette", "placement_type", "palette_name", "spline_types"):
            self._sync_source()
        if name in ("mode", "scatter_fill", "scatter_shape"):
            self.sync()

    def sync(self) -> None:
        mode: str = self.controller.get("mode")
        is_select: bool = mode == SELECT
        is_spline: bool = mode == SPLINE
        is_scatter: bool = mode == SCATTER
        is_density: bool = self.controller.density.active()
        for name in (SELECT, ARRANGE_SELECTION, SELECTION_OPERATIONS, PROPERTIES):
            self.sections[name].setVisible(is_select)
        for name in (SPLINE, SCATTER, PLACE, EYEDROPPER, RULER):
            self.sections[name].setVisible(mode == name)
        self.sections[SOURCE].setVisible(mode in (*PLACEMENT_MODES, EYEDROPPER))
        self.sections[PLACEMENT_LIST].setVisible(mode in (PLACE, EYEDROPPER))
        self.sections[PLACEMENT_SPACING].setVisible(mode in (PLACE, SPLINE))
        self.sections[PLACEMENT_OPTIONS].setVisible(placement_options_in_mode(self.controller))
        placement_form = self.groups[PLACEMENT_OPTIONS]
        placement_form.setting_row(self.controls[RANDOM_ANGLE_KEY]).setVisible(mode != SELECT)
        self.sections[SPLINE_ADVANCED].setVisible(is_spline)
        self.sections[SCATTER_ADVANCED].setVisible(is_density)
        self.buttons["objects.reroll_seed"].setVisible(is_density)
        self.controls["objects.spline_types"].setVisible(is_spline)
        self._sync_source()
        self._sync_spline_commands()
        if is_spline:
            self.set_spline_summary(self.controller.spline.status_text())
        if is_scatter:
            self._sync_scatter_rows(is_density)
        self._sync_availability()

    def _sync_source(self) -> None:
        mode: str = self.controller.get("mode")
        is_spline_palette: bool = mode == SPLINE and self.controller.get("spline_types") == PALETTE
        is_density: bool = self.controller.density.active()
        uses_palette: bool = is_spline_palette or is_density
        self.sections[PALETTE].setVisible(uses_palette)
        self.source_summary.setVisible(uses_palette)
        if not uses_palette:
            return
        summary: str = self._palette_summary(is_spline_palette)
        if self.source_summary.text() != summary:
            self.source_summary.setText(summary)

    def _palette_summary(self, is_spline_palette: bool) -> str:
        if not self.controller.get("palette"):
            return "Weighted palette · Add types in Contents" if is_spline_palette else "Current type"
        session_name: str = self.controller.get("palette_name")
        group: SplineGroup | None = self.controller.retained_spline_palette_group() if is_spline_palette else None
        if group is None:
            return f"Weighted palette · {session_name}"
        # The map stores a spline's palette contents but not its name, so a differing retained palette is named by its group.
        return f"Weighted palette · Spline group {group.group_id} contents"

    def _sync_scatter_rows(self, is_density: bool) -> None:
        shape: str = self.controller.get("scatter_shape")
        self.hint.setText(SCATTER_HINTS[shape])
        self.controls["objects.scatter_radius"].setVisible(shape == BRUSH)
        self.controls["objects.scatter_rate"].setVisible(not is_density)
        self.controls["objects.scatter_density"].setVisible(is_density)

    def _on_objects_availability_changed(self) -> None:
        self._sync_availability()

    def _sync_availability(self) -> None:
        mode: str = self.controller.get("mode")
        if mode == SELECT:
            summary: str = selection_summary_text(len(self.controller.selected_ids()))
            if self.selection_summary.text() != summary:
                self.selection_summary.setText(summary)
        if mode == SCATTER:
            self.field_actions.setVisible(self.controller.density.field_pending())
        self._schedule_spacing_suggestion()

    def set_spline_summary(self, status: str) -> None:
        summary: str = status.removeprefix("Spline: ") or "Click on the map to start the spline."
        if self.spline_summary.text() != summary:
            self.spline_summary.setText(summary)

    def _sync_spline_commands(self) -> None:
        box: QWidget = self.sections[SPLINE_GROUP]
        for command_id in SPLINE_GROUP_COMMANDS:
            button: QPushButton = self.buttons[command_id]
            button.setVisible(button.isEnabledTo(box))
        box.setVisible(any(not self.buttons[command_id].isHidden() for command_id in SPLINE_GROUP_COMMANDS))

    def _on_arrangement_committed(self) -> None:
        self._sync_arrangement()

    def _sync_arrangement(self) -> None:
        selected: str = self.arrange.binding_value()
        for group in ARRANGE_GROUPS:
            self.sections[group].setVisible(group == selected)

    def _on_disclosure_toggled(self, name: str, opened: bool) -> None:
        self._sync_disclosure(name, opened=opened)

    def _sync_disclosure(self, name: str, *, opened: bool) -> None:
        toggle: QPushButton = self.disclosures[name]
        glyph: str = DISCLOSURE_OPEN if opened else DISCLOSURE_CLOSED
        toggle.setText(f"{glyph} {toggle.accessibleName()}")
        self.bodies[name].setVisible(opened)

    def add_lazy_group(self, group: str, box: QGroupBox) -> None:
        assert group == FIELD, f"No disclosure for lazy Objects group {group}"
        self.bodies[SCATTER_ADVANCED].layout().addWidget(box)

    def reveal_or_refusal_reason(self, key: str, *, current_mode_only: bool = False) -> str:
        """Switch mode and open disclosures to show key's editor; return "" on success, else why it cannot be shown."""
        try:
            owner, setting = self.controller.hub.registry.setting(key)
        except SchemaError:
            return "This setting is no longer available"
        if owner is not self.controller or key in SCATTER_LEGACY_ROWS:
            return "This setting is no longer available"
        group: str = object_setting_group(key, setting)
        mode: str = self.controller.get("mode")
        if current_mode_only and not setting_in_details_mode(owner, key, setting):
            return "This setting is unavailable in the current mode"
        changes = {} if current_mode_only else self._reveal_values(key, group, mode)
        state: Applicability = setting.applies(ObjectsSettingPreview(self.controller, changes))
        if not state.enabled:
            return state.reason or "This setting is unavailable"
        control = self.controls.get(key)
        if control is None:
            control = self.page.findChild(QWidget, key)  # An embedded editor, such as the Properties checkbox.
        if control is None and group != FIELD:
            return "This setting has no details editor"
        if control is not None and details_editor_focus(control, before_reveal=True) is None:
            return "This setting has no focusable editor"
        target_mode: str = changes.get("mode", mode)
        if target_mode == SCATTER and target_mode != mode:
            fill: str = changes.get("scatter_fill", self.controller.get("scatter_fill"))
            reason: str = self.controller.scatter_mode_reason(fill)
            if reason:
                return reason
        for name, value in changes.items():
            if not self.controller.set(name, value):
                return f"Could not reveal {self.caption(key, self.controller, setting)}"
        self._open_setting_group(group)
        return ""

    def _open_setting_group(self, group: str) -> None:
        if group in ARRANGE_GROUPS:
            self.arrange.set_binding_value(group)
            self._sync_arrangement()
            self.disclosures[ARRANGE_SELECTION].setChecked(True)
        elif group == SPLINE_OPTIONS:
            self.disclosures[SPLINE_ADVANCED].setChecked(True)
        elif group in (DENSITY, FIELD):
            self.disclosures[SCATTER_ADVANCED].setChecked(True)

    @staticmethod
    def _mode_for_setting(key: str, group: str, mode: str) -> str:
        if group in ARRANGE_GROUPS or group in (SELECT, PROPERTIES):
            return SELECT
        if group in (SPLINE, SPLINE_OPTIONS) or key == "objects.spline_types":
            return SPLINE
        if group in (SCATTER, DENSITY, FIELD) or key in ("objects.palette_preset", "objects.palette_saved"):
            return SCATTER
        # Palette contents serve both modes, so keep Scatter active when it already owns them.
        if group == PALETTE:
            return SCATTER if mode == SCATTER else SPLINE
        # Source already appears in placement modes and Eyedropper, so only other modes fall back to Place.
        if group == SOURCE and mode not in (*PLACEMENT_MODES, EYEDROPPER):
            return PLACE
        if group == PLACEMENT_SPACING:
            return SPLINE if mode == SPLINE else PLACE
        if group in (PLACE, PLACEMENT_OPTIONS) or (group == PLACEMENT_LIST and mode != EYEDROPPER):
            return PLACE
        return mode

    def _reveal_values(self, key: str, group: str, mode: str) -> dict[str, str]:
        target_mode: str = self._mode_for_setting(key, group, mode)
        changes: dict[str, str] = {}
        if target_mode == SCATTER:
            shape: str | None = SCATTER_DETAIL_SHAPES.get(key)
            needs_density: bool = group in (DENSITY, FIELD, PALETTE) or key == "objects.scatter_density"
            is_field_shape: bool = shape is not None and shape != BRUSH
            if needs_density or is_field_shape:
                changes["scatter_fill"] = DENSITY
            elif key == "objects.scatter_rate":
                changes["scatter_fill"] = RATE
            if shape is not None:
                changes["scatter_shape"] = shape
        # Scatter validates its source against the fill already installed on the controller.
        if target_mode != mode:
            changes["mode"] = target_mode
        if target_mode == SPLINE and group == PALETTE:
            changes["spline_types"] = PALETTE
        return {name: value for name, value in changes.items() if self.controller.get(name) != value}

    def _schedule_spacing_suggestion(self) -> None:
        if self.controller.density.active():
            self.controller.density.schedule_prepare()
        else:
            self.spacing.hide()

    def _invalidate_spacing_suggestion(self) -> None:
        self.spacing.setEnabled(False)
        self._schedule_spacing_suggestion()

    def _on_density_inputs_prepared(self) -> None:
        suggested_world: float = self.controller.density.suggested_spacing_world()
        self._suggested_spacing_world = min(suggested_world, MAX_SCATTER_SPACING_WORLD)
        has_suggestion: bool = self._suggested_spacing_world > 0
        self.spacing.setText(f"Use {self._suggested_spacing_world:.{SCATTER_SPACING_DECIMALS}f} units")
        self.spacing.setEnabled(has_suggestion)
        self.spacing.setVisible(has_suggestion)

    def _on_spacing_clicked(self) -> None:
        self.controller.set("scatter_spacing", self._suggested_spacing_world)


class RightPanel(QWidget):
    def __init__(self, window: "MainWindow", binder: Binder, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.window: MainWindow = window
        self.registry: Registry = binder.registry
        self.scope = binder.scope(self)
        self.controller_id = ""
        self.pinned = False
        self.pages = {}
        self.objects_details: ObjectsDetails | None = None
        self.controls = {}
        self.labels = {}         # controller id -> {setting key: the row's QLabel}
        self.setObjectName("modernRightPanel")
        self.setMinimumWidth(200)
        self.resize(296, 500)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget(self)
        # Icon tabs that always fit the panel (no scroll arrows; names in the tooltips).
        self.tabs.setTabBar(IconTabBar(self.tabs))
        layout.addWidget(self.tabs)
        self.details = QWidget(self.tabs)
        details_layout = QVBoxLayout(self.details)
        self.pin_button: QPushButton = QPushButton(self.details)
        self.pin_button.setObjectName("toolDetailsPin")
        self.pin_button.setCheckable(True)
        self.target_label: QLabel = QLabel(self.details)
        self.target_label.setObjectName("toolDetailsTarget")
        self.target_label.setProperty("role", "muted")
        self.target_label.setTextFormat(Qt.TextFormat.PlainText)
        self.target_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.target_label.setContentsMargins(PANEL_INSET_PX, 0, PANEL_INSET_PX, 0)
        self.target_label.hide()
        details_layout.addWidget(self.target_label)
        # One restartable timer: the prebuild starts PREBUILD_DELAY_MS after
        # the latest open, switch or edit, not after an earlier one. A page
        # build is one GUI turn of 150-250 ms on the real map (the Environment
        # page); during editing it held the GIL through a minimap worker
        # (2026-10-26: a 30 ms worker step in test_real_map_minimap_metrics),
        # so an edit postpones it until editing pauses.
        self._prebuild_timer = QTimer(self)
        self._prebuild_timer.setSingleShot(True)
        self._prebuild_timer.setInterval(PREBUILD_DELAY_MS)
        self.scroll = QScrollArea(self.details)
        self.scroll.setWidgetResizable(True)
        self.stack = QWidget()
        self.stack_layout = QVBoxLayout(self.stack)
        self.stack_layout.setContentsMargins(0, 0, 0, 0)
        self.scroll.setWidget(self.stack)
        # Hidden pages stay in the stack, so a page swap is a hide and a show.
        # A theme switch parks them under an unthemed holder outside this
        # panel's tree first (the M5 theme budget: the sheet pass re-polishes
        # only what is visible), and they come back one per idle turn or when
        # shown. The holder is a window child the shell adds to its allocations.
        self.parked = QWidget(window)
        self.parked.setObjectName("toolDetailsParked")
        self.parked.hide()
        details_layout.addWidget(self.scroll)
        self.layers: QWidget = QWidget(self.tabs)
        layers_layout: QVBoxLayout = QVBoxLayout(self.layers)
        self.layer_scroll: QScrollArea = QScrollArea(self.layers)
        self.layer_scroll.setWidgetResizable(True)
        self.layer_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layers_layout.addWidget(self.layer_scroll)
        self.layer_controls: dict[str, QWidget] = {}
        self.selection = SelectionTab(window, binder, self.tabs)
        self.outliner = OutlinerTab(window, binder, self.tabs)
        self.history = HistoryTab(window, binder, self.tabs)
        self.gameplay = GameplayPanel(window, binder, self.tabs, modern=True)
        self.check = CheckPanel(window, binder, self.tabs, modern=True)
        self.game_log = GameLogPanel(window, binder, self.tabs)
        self._add_tab(self.selection, "Selection")
        self._add_tab(self.outliner, "Outliner")
        self._add_tab(self.layers, "Layers")
        self._add_tab(self.history, "History")
        self.details_title: QLabel = self._add_tab(self.details, "Tool Details", action=self.pin_button)
        self._add_tab(self.gameplay, "Gameplay")
        self._add_tab(self.check, "Check")
        self._add_tab(self.game_log, "Game Log")
        self.console = None     # the Console tab (M12 X12), appended at the first show_console()
        self._mask_toggles: QButtonGroup = QButtonGroup(self)
        self._mask_toggles.setExclusive(False)
        self._mask_disclosures: dict[QAbstractButton, tuple[TerrainController, QGroupBox]] = {}
        self._register_handlers()
        self._sync_header()

    def _register_handlers(self) -> None:
        session: Session = self.window.controllers.session
        links: Links = self.scope._links
        for signal in (session.document_replaced, session.document_edited, session.history_changed):
            links.connect(signal, self._target_changed)
        for signal in (session.document_replaced, session.document_edited, self.window.interface_switcher.finished):
            links.connect(signal, self._schedule_prebuild)
        links.connect(self.window.controllers.objects.changed, self._on_objects_setting_changed)
        for family in MASK_FAMILIES:
            controller: ToolController = self.registry.controller(family)
            assert isinstance(controller, TerrainController)
            links.connect(controller.changed, partial(self._on_mask_setting_changed, controller))
        links.connect(self._mask_toggles.buttonToggled, self._on_mask_toggled)
        self._prebuild_timer.timeout.connect(self.prebuild)
        self.pin_button.clicked.connect(self.pin)
        self.tabs.currentChanged.connect(self._on_tab_changed)

    def _add_tab(self, page: QWidget, name: str, *, action: QPushButton | None = None) -> QLabel:
        layout: QVBoxLayout = page.layout()
        is_details: bool = page is self.details
        # Details groups supply their own inset so a narrow panel can still fit two segments.
        page_inset_px: int = 0 if is_details else PANEL_INSET_PX
        layout.setContentsMargins(page_inset_px, 0, page_inset_px, PANEL_INSET_PX)
        layout.setSpacing(PANEL_LABEL_HELP_GAP_PX if is_details else PANEL_ROW_GAP_PX)
        header: QWidget = QWidget(page)
        header.setMinimumHeight(PANEL_HEADER_MIN_HEIGHT_PX)
        header.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        row: QHBoxLayout = QHBoxLayout(header)
        header_inset_px: int = PANEL_INSET_PX if is_details else 0
        row.setContentsMargins(header_inset_px, 0, header_inset_px, 0)
        row.setSpacing(PANEL_ROW_GAP_PX)
        title: QLabel = QLabel(name, header)
        title.setObjectName("panelTabTitle")
        title.setProperty("role", "title")
        title.setWordWrap(True)
        row.addWidget(title, 1)
        if action is not None:
            row.addWidget(action)
        layout.insertWidget(0, header)
        self.tabs.addTab(page, name)
        return title

    def _on_tab_changed(self, index: int) -> None:
        if self.tabs.widget(index) is self.layers:
            self._show_layers()
        self._sync_header()

    def _on_objects_setting_changed(self, name: str) -> None:
        if name == "mode" and self.controller_id == "objects":
            self._sync_header()

    @theme_batch()
    def _show_layers(self) -> None:
        if self.layer_scroll.widget() is not None:
            return
        layer_root: QWidget = QWidget(self.layer_scroll)
        form: QFormLayout = QFormLayout(layer_root)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setContentsMargins(0, 0, PANEL_LABEL_HELP_GAP_PX, 0)
        form.setVerticalSpacing(PANEL_SECTION_GAP_PX)
        settings: dict[str, Setting] = {key: setting for key, (_, setting) in self.registry.settings()
                                        if layer_setting(key)}
        key: str
        setting: Setting
        for key, setting in settings.items():
            if key in self.layer_controls:
                continue
            opacity_key: str = key.removesuffix("_visible") + "_opacity"
            if key.endswith("_visible") and opacity_key in settings:
                self._add_layer_pair(form, key, opacity_key, settings)
                continue
            control: QWidget = self._build_layer_control(key, setting, layer_root)
            if isinstance(control, ToggleSwitch):
                form.addRow(control)
            else:
                form.addRow(setting.label, control)
        # The passability codes and the classes each blocks (X2).
        from ..passability_legend import PassabilityLegend
        form.addRow(PassabilityLegend(layer_root))
        self.layer_scroll.setWidget(layer_root)
        apply_theme(layer_root)

    def _add_layer_pair(self, form: QFormLayout, visibility_key: str, opacity_key: str,
                        settings: dict[str, Setting]) -> None:
        pair: QWidget = QWidget(form.parentWidget())
        rows: QFormLayout = QFormLayout(pair)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(PANEL_ROW_GAP_PX)
        rows.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        rows.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        rows.addRow(self._build_layer_control(visibility_key, settings[visibility_key], pair))
        rows.addRow("Opacity", self._build_layer_control(opacity_key, settings[opacity_key], pair))
        form.addRow(pair)

    def _build_layer_control(self, key: str, setting: Setting, parent: QWidget) -> QWidget:
        control: QWidget | None = build_control(self.scope, key, setting, parent)
        assert control is not None, f"The Layers tab needs its own control for {key}"
        self.layer_controls[key] = control
        return control

    def pin(self, on: bool) -> None:
        self.pinned = on
        self._sync_header()

    def _sync_header(self) -> None:
        can_pin: bool = bool(self.controller_id)
        if self.pin_button.testAttribute(Qt.WidgetAttribute.WA_ForceDisabled) == can_pin:
            self.pin_button.setEnabled(can_pin)
        self.pin_button.setChecked(self.pinned)
        action: str = "Unpin" if self.pinned else "Pin"
        self.pin_button.setText(action)
        self.pin_button.setAccessibleName(f"{action} tool details")
        self.pin_button.setToolTip(f"{action} tool details" if self.controller_id else "Choose a tool to pin its details")
        if not self.controller_id:
            self.details_title.setText("Tool details")
            return
        title: str = DETAILS_PAGE_TITLES.get(self.controller_id, self.registry.controller(self.controller_id).title)
        if self.controller_id == "objects":
            title = self.window.controllers.objects.get("mode")
        self.details_title.setText(f"{title} · Pinned" if self.pinned else f"Tool details · {title}")

    @theme_batch()
    def show_controller(self, controller_id: str, *, force: bool = False) -> None:
        if self.pinned and not force:
            return
        if self.controller_id == controller_id and controller_id in self.pages:
            self.pages[controller_id][0].show()
            return
        self.controller_id = controller_id
        for other, _controls in self.pages.values():
            other.hide()
        if controller_id not in self.pages:
            self._build_page(controller_id)
        page, self.controls = self.pages[controller_id]
        self._attach(page)
        page.show()
        self._sync_header()
        self._target_changed()

    def park_hidden(self) -> None:
        """Before a theme switch: move every hidden page out of the panel's
        tree, so the switch's sheet pass skips it."""
        for page, _controls in self.pages.values():
            if page.parentWidget() is self.stack and page.isHidden():
                self._park(page)

    def reattach_parked(self) -> None:
        """After a theme switch: bring the parked pages back one per idle turn,
        each paying its re-polish alone, so a later swap is a show again."""
        window = self.window
        # An idle callback can outlive a closed window or a switch to another shell.
        if getattr(window, "_closed", False) or getattr(getattr(window, "shell", None), "right_panel", None) is not self:
            return
        page = next((page for page, _controls in self.pages.values() if page.parentWidget() is self.parked), None)
        if page is None:
            return
        self._attach(page)
        page.hide()
        call_later(REATTACH_STEP_MS, self, self.reattach_parked)

    def _park(self, page: QWidget) -> None:
        if page.parentWidget() is self.parked:
            return
        page.hide()
        self.stack_layout.removeWidget(page)
        page.setParent(self.parked)

    def _attach(self, page: QWidget) -> None:
        """Bring a parked page back under the stack, in the stack's variant.
        The properties are set first, so the reparent's own polish (under the
        panel's sheet) is the one pass; apply_theme then finds nothing to do."""
        if page.parentWidget() is self.stack:
            return
        variant = self.stack.property("tedThemeVariant")
        if variant and page.property("tedThemeVariant") != variant:
            retag(page, variant)
        page.setParent(self.stack)
        self.stack_layout.addWidget(page)
        apply_theme(page)

    def _schedule_prebuild(self, *_):
        self._prebuild_timer.start()

    def prebuild(self):
        """Build one PREBUILT page, or realize one deferred page editor, per
        idle turn while this panel's shell is current, no switch is pending
        (its finish schedules the prebuild again) and a map is open."""
        window = self.window
        switcher = getattr(window, "interface_switcher", None)
        if getattr(window, "_closed", False) or getattr(getattr(window, "shell", None), "right_panel", None) is not self \
                or window.document is None or (switcher is not None and switcher.pending is not None) \
                or self._prebuild_timer.isActive():
            return      # a later open, switch or edit rescheduled it
        if window._map_loading():
            # The map is still loading (assets in workers, objects uploading): a
            # page build now shares the GIL with that work and stalls the GUI
            # thread two to four times as long.
            self._prebuild_timer.start()
            return
        if window._user_gesture() or _input_is_recent():
            self._prebuild_timer.start()
            return
        for controller_id in PREBUILT:
            if controller_id not in self.pages:
                self._build_page(controller_id)          # built hidden; shown pages are always built
                break
            deferred = next((c for c in self.pages[controller_id][1].values() if getattr(c, "_deferred", False)),
                            None)
            if deferred is not None:
                deferred.realize()
                break
        else:
            return
        call_later(0, self, self.prebuild)

    def build_slow_pages(self) -> None:
        for controller_id in BUILT_UNDER_MAP_LOAD_OVERLAY:
            if controller_id not in self.pages:
                self._build_page(controller_id)

    def _build_page(self, controller_id):
        """Build a page themed under the stack, hidden; show_controller shows
        the one it needs."""
        page = self._build_page_tree(controller_id)
        page.hide()
        self.stack_layout.addWidget(page)
        return page

    @accessibility_paused()
    @theme_batch()
    def _build_page_tree(self, controller_id: str) -> QWidget:
        page: QWidget = QWidget(self.stack)
        layout: QVBoxLayout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(PANEL_SECTION_GAP_PX)
        controls: dict[str, QWidget] = {}
        groups: dict[str, DetailsForm] = {}
        labels: dict[str, QLabel | None] = self.labels.setdefault(controller_id, {})
        controller: ToolController = self.registry.controller(controller_id)
        entries = details_settings(self.registry, controller_id).items()
        owned = next((PAGE_OWNS[s.editor_id] for _, s in entries if s.editor_id in PAGE_OWNS), ())
        lazy: dict[str, list[tuple[str, Setting]]] = {}
        for key, setting in entries:
            if owned and setting.editor_id not in PAGE_OWNS and key.startswith(owned):
                continue   # the page editor shows it
            if lazy_pending(controller, setting):
                lazy.setdefault(setting.group, []).append((key, setting))
                continue   # built when the controller first has it
            if isinstance(controller, ObjectsController):
                control, caption_label = ObjectsDetails.build_setting(self, page, groups, controller, key, setting)
                if control is not None:
                    controls[key], labels[key] = control, caption_label
                continue
            control: QWidget | None = build_control(self.scope, key, setting, page)
            if control is None:   # shown by its page editor
                continue
            controls[key] = control
            if setting.editor_id in PAGE_OWNS:
                layout.addWidget(control)
                continue
            if isinstance(control, SegmentedControl):
                control.set_wrapping()
            group_name: str = specialist_group(controller_id, setting)
            if group_name not in groups:
                box: QWidget = QGroupBox(group_name, page) if group_name else QWidget(page)
                layout.addWidget(box)
                groups[group_name] = DetailsForm(box)
            caption: str = control.accessibleName()
            row_control: QWidget = control
            if controller_id == "water" and not isinstance(control, ValueSlider):
                # _sync_water_rows hides this wrapper, so the control keeps its own visibility.
                row_control = QWidget(page)
                row_layout: QVBoxLayout = QVBoxLayout(row_control)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.addWidget(control)
            has_caption: bool = not isinstance(control, ToggleSwitch) and caption.casefold() != group_name.casefold()
            labels[key] = groups[group_name].add_setting(row_control, caption if has_caption else "")
        if controller_id == "height":
            from ..classic.height_preview import HeightPreview
            preview: HeightPreview = HeightPreview(None, page, self.window.controllers)
            preview.setObjectName("heightMinimap")
            layout.addWidget(preview)
            self.scope._links.connect(self.window.session.document_edited, lambda *_: preview.refresh())
            self.scope._links.connect(self.window.session.document_replaced, lambda *_: preview.refresh())
            preview.refresh()
        for key in shared_detail_keys(controller_id):
            # Another controller's setting on this tool's bar (the live mirror,
            # W4): its full form here too, so the bar's More menu reaches it.
            owner, setting = self.registry.setting(key)
            control = build_control(self.scope, key, setting, page)
            controls[key] = control
            box: QGroupBox = QGroupBox(control.accessibleName(), page)
            form = QFormLayout(box)
            configure_modern_form(form)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            form.addRow(control)
            labels[key] = None
            layout.addWidget(box)
        if controller.RELABEL_ON:
            self.scope._links.connect(controller.changed, partial(self._relabel, controller_id))
        buttons: dict[str, QPushButton] = self._build_details_commands(controller_id, owned, page, groups, controls)
        layout.addStretch(1)
        self.pages[controller_id] = page, controls
        if isinstance(controller, ObjectsController):
            self._build_objects_details(controller, page, groups, controls, buttons, labels)
        if controller_id == "water":
            self._sync_water_rows()
        if controller_id == "events":
            DetailContentHeight(controls["events.entries"].preview_table)
        elif controller_id != "cinematics":
            DetailContentHeight.fit_descendants(page)
        # A lazy group the controller already had at build time: its rows'
        # captions and its box follow the rows, as a group built later does.
        for group, form in groups.items():
            # Shape groups also follow their rows: Stamp settings hide per chosen shape.
            if (controller_id, group) in LAZY_GROUPS or controller_id == "shape":
                keys: list[str] = [key for key, setting in entries if setting.group == group and key in controls]
                self._follow_rows(form.parentWidget(), [(labels.get(key), controls[key]) for key in keys])
        for group, members in lazy.items():
            after = next((box for box in reversed(page.findChildren(QGroupBox)) if box.parent() is page), None)
            handler = partial(self._lazy_group, controller_id, group, tuple(members), after)
            self.scope._links.connect(controller.changed, handler)
        if MASK in groups:
            assert isinstance(controller, TerrainController)
            self._collapse_mask(controller, groups[MASK].parentWidget(), layout)
        apply_theme(page)   # under the stack: inherits its sheet, no sheet of its own
        return page

    def _collapse_mask(self, controller: TerrainController, body: QGroupBox, layout: QVBoxLayout) -> None:
        page: QWidget = layout.parentWidget()
        toggle: QPushButton = QPushButton(page)
        toggle.setObjectName(MASK_DISCLOSURE)
        toggle.setCheckable(True)
        # The disclosure must not widen Tool Details beyond the brush viewport.
        toggle.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        toggle.setToolTip("Show or hide brush mask constraints")
        layout.insertWidget(layout.indexOf(body), toggle)
        body.setTitle("")
        body.hide()
        self._mask_disclosures[toggle] = controller, body
        self._mask_toggles.addButton(toggle)
        self._sync_mask_summary(controller, toggle)

    def _on_mask_setting_changed(self, controller: TerrainController, name: str) -> None:
        if not name.startswith("mask_") or controller.id not in self.pages:
            return
        page: QWidget = self.pages[controller.id][0]
        toggle: QPushButton | None = page.findChild(QPushButton, MASK_DISCLOSURE)
        if toggle is not None:
            self._sync_mask_summary(controller, toggle)

    def _on_mask_toggled(self, toggle: QAbstractButton, opened: bool) -> None:
        controller, body = self._mask_disclosures[toggle]
        body.setVisible(opened)
        self._sync_mask_summary(controller, toggle)

    @staticmethod
    def _sync_mask_summary(controller: TerrainController, toggle: QAbstractButton) -> None:
        count: int = controller.active_mask_constraint_count()
        summary: str = ("No restrictions" if count == 0 else "1 active filter" if count == 1
                        else f"{count} active filters")
        if count and controller.get("mask_invert"):
            summary += " (inverted)"
        arrow: str = DISCLOSURE_OPEN if toggle.isChecked() else DISCLOSURE_CLOSED
        toggle.setText(f"{arrow} Mask · {summary}")
        toggle.setAccessibleName(f"Mask · {summary}")

    def _expand_mask_for(self, key: str) -> None:
        if ".mask_" not in key:
            return
        page: QWidget = self.pages[self.controller_id][0]
        toggle: QPushButton | None = page.findChild(QPushButton, MASK_DISCLOSURE)
        if toggle is not None:
            toggle.setChecked(True)

    def _build_details_commands(
        self, controller_id: str, owned: tuple[str, ...], page: QWidget,
        groups: dict[str, DetailsForm], controls: dict[str, QWidget],
    ) -> dict[str, QPushButton]:
        buttons: dict[str, QPushButton] = {}
        for command_id in tool_commands(self.registry, controller_id):
            if owned and command_id.startswith(owned):
                continue
            if controller_id == OBJECTS:
                button: QPushButton = ObjectsDetails.build_command_button(self, page, controls, command_id)
                buttons[command_id] = button
                ObjectsDetails.add_command(page, groups, command_id, button)
                continue
            button = self._build_command_button(page, command_id)
            buttons[command_id] = button
            group: DetailsForm | None = groups.get(COMMAND_GROUPS.get(command_id, ""))
            if group is None:
                page.layout().addWidget(button)
            else:
                group.addRow(button)
        return buttons

    def _build_command_button(self, page: QWidget, command_id: str) -> QPushButton:
        _owner, command = self.registry.command(command_id)
        button: QPushButton = QPushButton(MODERN_COMMAND_LABELS.get(command_id, command.label), page)
        button.setObjectName(command_id)
        if command_id == "decals.place_centre":
            # A command below the fold must not make the Angle row scroll sideways.
            button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.scope.bind_command(button, command_id, run=False)
        self.scope._links.connect(button.clicked, self._dispatch_command)
        return button

    def _build_objects_details(
        self, controller: ObjectsController, page: QWidget, groups: dict[str, DetailsForm],
        controls: dict[str, QWidget], buttons: dict[str, QPushButton], labels: dict[str, QLabel | None],
    ) -> None:
        self.objects_details = ObjectsDetails(controller, page, groups, controls, buttons)
        self.objects_details.register_handlers(self)
        for keys in (("objects.spline_types",), ("objects.scatter_shape", "objects.scatter_rate"),
                     ("objects.palette_preset", "objects.palette_saved")):
            RowCaptions(page, [(labels[key], controls[key]) for key in keys], lambda: None).sync()

    def _lazy_group(self, controller_id: str, group: str, members: tuple[tuple[str, Setting], ...],
                    after: QGroupBox | None, name: str) -> None:
        """Build a lazy setting group (LAZY_GROUPS) the first time its
        controller announces it, after the page's last group at build time."""
        controller = self.registry.controller(controller_id)
        page, controls = self.pages.get(controller_id, (None, None))
        if (page is None or name != LAZY_SIGNALS.get((controller_id, group)) or members[0][0] in controls
                or not LAZY_GROUPS[(controller_id, group)](controller)):
            return
        box: QGroupBox = QGroupBox(group, page)
        form = DetailsForm(box)
        labels = self.labels.setdefault(controller_id, {})
        for key, setting in members:
            control = build_control(self.scope, key, setting, box)
            controls[key] = control
            caption: str = "" if isinstance(control, ToggleSwitch) else control.accessibleName()
            labels[key] = form.add_setting(control, caption)
        if controller_id == OBJECTS:
            assert self.objects_details is not None
            self.objects_details.add_lazy_group(group, box)
        else:
            layout: QVBoxLayout = page.layout()
            layout.insertWidget(layout.indexOf(after) + 1 if after is not None else 0, box)
        apply_theme(box)
        self._follow_rows(box, [(labels[key], controls[key]) for key, _setting in members])
        DetailContentHeight.fit_descendants(box)

    @staticmethod
    def _follow_rows(box, rows):
        """A lazy group's HIDDEN rows hide their captions, and the box hides
        while all of them are hidden (review; lazy groups only, so the
        always-built groups and the goldens do not move)."""
        RowCaptions(box, rows).sync()

    def _relabel(self, controller_id: str, name: str) -> None:
        """Re-read a page's labels when one of the controller's relabelling
        settings changed (water fields per Render Mode, Decision 11)."""
        controller = self.registry.controller(controller_id)
        if name not in controller.RELABEL_ON:
            return
        controls: dict[str, QWidget] = self.pages[controller_id][1]
        key: str
        label: QLabel | None
        for key, label in self.labels.get(controller_id, {}).items():
            text: str = controller.label_for(key.split(".", 1)[1])
            control: QWidget = controls[key]
            if isinstance(control, ToggleSwitch):
                control.set_caption(text)
            else:
                control.setAccessibleName(text)
            if label is not None and label.text() != text:
                label.setText(text)
        if controller_id == "water":
            self._sync_water_rows()

    def _sync_water_rows(self) -> None:
        water: WaterController = self.window.controllers.water
        key: str
        control: QWidget
        for key, control in self.pages["water"][1].items():
            visible: bool = not water.is_unused(key.split(".", 1)[1])
            control.parentWidget().setVisible(visible)
            label: QLabel | None = self.labels["water"].get(key)
            if label is not None:
                label.setVisible(visible)

    def target_text(self, controller_id=None):
        """The document the shown page edits: "Cinematic: name.tec",
        "Replay: name.rec (unsaved)" or "Map"."""
        kind, title = PAGE_TARGETS.get(controller_id or self.controller_id, ("map", "Map"))
        if kind == "map":
            return "Map"
        document = self.window.controllers.session.document(kind)
        if document is None:
            return f"{title}: none open"
        name = document.path.name if getattr(document, "path", None) is not None else "untitled"
        return f"{title}: {name}" + (" (unsaved)" if getattr(document, "dirty", False) else "")

    def _target_changed(self, *_):
        if self.controller_id:
            self.target_label.setText(self.target_text())
            self.target_label.setVisible(self.controller_id in PAGE_TARGETS)

    def _dispatch_command(self, _checked=False):
        self.window.command_dispatcher.dispatch(self.sender().objectName(), parent=self)

    def focus_details(self, controller_id: str, key: str = "", *, current_mode_only: bool = False) -> None:
        reason = self.show_details_editor_or_refusal_reason(controller_id, key, current_mode_only=current_mode_only)
        if reason:
            self._report_reveal_refusal(reason)
            return
        self._focus_details_editor(key)

    def _report_reveal_refusal(self, reason: str) -> None:
        # Only an Objects reveal can refuse, so its controller carries the warning to status and toast.
        assert self.objects_details is not None
        self.objects_details.controller.report("warning", reason)

    @staticmethod
    def _targets_objects_setting(controller_id: str, key: str) -> bool:
        return controller_id == OBJECTS and key.startswith(f"{OBJECTS}.")

    def show_details_editor_or_refusal_reason(
        self, controller_id: str, key: str, *, current_mode_only: bool = False,
    ) -> str:
        if self._targets_objects_setting(controller_id, key):
            if self.objects_details is None:
                self._build_page(OBJECTS)
            assert self.objects_details is not None
            reason: str = self.objects_details.reveal_or_refusal_reason(key, current_mode_only=current_mode_only)
            if reason:
                return reason
        self.pin(False)
        self.show_controller(controller_id, force=True)
        self.tabs.setCurrentWidget(self.details)
        self._expand_mask_for(key)
        if key == "environment.environment":
            self.controls["environment.fields"].show_group("Environment")
        return ""

    def _focus_details_editor(self, key: str) -> None:
        page: QWidget = self.pages[self.controller_id][0]
        widget: QWidget | None = self.controls.get(key)
        if widget is None and key:
            # Composite editors register their children with the binder, alongside the bar's own bindings.
            binder: Binder = self.scope._binder
            candidates: tuple[QWidget, ...] = (*binder.widgets.get(key, ()), *binder.editors.get(key, ()))
            widget = next((candidate for candidate in candidates if page.isAncestorOf(candidate)), None)
        if widget is None:
            widget = next(iter(self.controls.values()), self.pin_button)
        page.layout().activate()
        self.stack_layout.activate()
        if key and widget.height() > self.scroll.viewport().height():
            # An editor taller than the viewport (a page editor with its group
            # tabs at its top) from its top; Qt would centre it, cutting the tabs.
            self.scroll.verticalScrollBar().setValue(widget.mapTo(self.stack, QPoint(0, 0)).y())
        elif key:
            self.scroll.ensureWidgetVisible(widget)
        else:
            self.scroll.verticalScrollBar().setValue(0)   # the page from its top, not mid-editor
        focus = details_editor_focus(widget)
        if focus is None and widget.isVisible() and widget.isEnabled():
            focus = widget  # A checklist with no choices or a readout can still receive programmatic focus.
        if focus is not None:
            focus.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def search_objects_settings(self, query: str) -> list[SearchEntry]:
        if not query.strip():
            return []
        matches: list[SearchEntry] = []
        for key, (controller, setting) in self.registry.settings():
            if not isinstance(controller, ObjectsController) or key in SCATTER_LEGACY_ROWS:
                continue
            label: str = ObjectsDetails.caption(key, controller, setting)
            group: str = object_setting_group(key, setting)
            mode: str = ObjectsDetails._mode_for_setting(key, group, "")
            if mode and not label.startswith(mode):
                label = f"{mode} · {label}"
            score: float | None = fuzzy_score(query, label)
            if score is not None:
                matches.append(SearchEntry("setting", key, label, "Objects · Tool details", score))
        return matches

    @staticmethod
    def objects_search_target(entry: SearchEntry) -> str | None:
        return entry.id if entry.kind == "setting" else ARRANGE_FOCUS.get(entry.id)

    def focus_objects_search_result(self, key: str) -> None:
        self.window.activateWindow()
        self._focus_details_editor(key)

    def visible_spline_summary(self) -> str:
        if self.objects_details is None:
            return ""
        label: QLabel = self.objects_details.spline_summary
        return label.text() if label.isVisible() else ""

    def show_console(self):
        """Append the "Console" tab at the first call (it stays for the
        session), select it and return its panel."""
        if self.console is None:
            self.console = ConsolePanel(self.window.controllers.scripting, self.tabs)
            self._add_tab(self.console, "Console")
            apply_theme(self.console)   # built after the shell was themed, as every late page is
        self.tabs.setCurrentWidget(self.console)
        return self.console

    def release(self):
        """The shell is unbinding: the console stops following the controller."""
        if self.console is not None:
            self.console.release()
        from ..classic.height_preview import HeightPreview
        for preview in self.findChildren(HeightPreview):
            preview.release()

    def current_tab(self):
        return self.tabs.tabText(self.tabs.currentIndex())

    def reveal_editor(self, widget: QWidget) -> bool:
        for controller_id, (page, controls) in self.pages.items():
            if widget is not page and not page.isAncestorOf(widget):
                continue
            key: str = next((key for key, control in controls.items()
                             if control is widget or control.isAncestorOf(widget)), "")
            if self._targets_objects_setting(controller_id, key):
                assert self.objects_details is not None
                reason: str = self.objects_details.reveal_or_refusal_reason(key)
                if reason:
                    self._report_reveal_refusal(reason)
                    return False
                self.pin(False)
            self.show_controller(controller_id, force=True)
            self.tabs.setCurrentWidget(self.details)
            self._expand_mask_for(key)
            page.layout().activate()
            self.stack_layout.activate()
            self.scroll.ensureWidgetVisible(widget)
            return True
        if self.selection.isAncestorOf(widget):
            self.tabs.setCurrentWidget(self.selection)
            return True
        if self.layers.isAncestorOf(widget):
            self.tabs.setCurrentWidget(self.layers)
            self.layer_scroll.ensureWidgetVisible(widget)
            return True
        return False

    def has_details_focus(self):
        from PySide6.QtWidgets import QApplication
        focus = QApplication.focusWidget()
        return focus is self.details or (focus is not None and self.details.isAncestorOf(focus))
