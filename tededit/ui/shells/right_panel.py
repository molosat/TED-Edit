"""Pinnable schema details and view layers, retained while the shell is parked."""
from functools import partial
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QSize, Qt, QTimer
from PySide6.QtWidgets import (QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
                              QScrollArea, QTabWidget, QVBoxLayout, QWidget)
from ..bindings import Binder, Links
from ..controls import RowCaptions, build_control, configure_modern_form, explicitly_hidden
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

from ...controllers.features import ZONE_MODES
from ...controllers.objects import MAX_SCATTER_SPACING_WORLD, SCATTER_SPACING_DECIMALS, ObjectsController
from ...controllers.schema import Registry, Setting
from ...controllers.terrain import WaterController
from ...session import Session
from .context_bar import SCATTER_HINTS

if TYPE_CHECKING:
    from ..main_window import MainWindow

REATTACH_STEP_MS = 50   # between parked pages coming back after a theme switch
SCATTER_FIELD_COMMANDS = ("objects.field_apply", "objects.field_cancel")
SCATTER_LEGACY_ROWS = frozenset(("objects.scatter_ring_inner", "objects.palette_load"))
SCATTER_PRIMARY_ROWS = frozenset(("objects.scatter_density", "objects.scatter_spacing"))
SCATTER_GROUP_ORDER = ("Scatter", "Palette", "Density", "Field")
MODERN_COMMAND_LABELS: dict[str, str] = {
    "objects.palette_add": "Add selected asset",
    "objects.reroll_seed": "Re-roll",
    "objects.clear_add_list": "Clear placement list",
    "objects.delete": "Delete selected objects",
}
DETAILS_PAGE_TITLES: dict[str, str] = {"cinematics": "Cinematics", "events": "Events"}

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
                        "new", "rename", "delete", "assign", "unassign", "toggle_hidden", "toggle_locked")),
                    # And the checkpoints list (Phase 8 X8).
                    "checkpoints.rows": ("checkpoints.jump", "checkpoints.diff", "checkpoints.delete")}
# Commands placed inside a setting group rather than below the page.
COMMAND_GROUPS = {
    **dict.fromkeys(("height.recompute", "height.load_png", "height.export_png"), "Height Map"),
    **dict.fromkeys(("tracks.add_point", "tracks.move_point", "tracks.delete_point", "tracks.set_point",
                     "tracks.set_width"), "Current Control Point"),
    **dict.fromkeys(("zones.add_hint", "zones.remove_hint", "zones.replace_hint", "zones.set_hint_value"), "Hints"),
    **dict.fromkeys(("zones.reset_connections", "zones.auto_connect"), "Zone"),
    "zones.generate": "Generation",
    # The slot tools (X2) sit with the slot materials.
    **dict.fromkeys(("texture.replace_slot", "texture.swap_slots", "texture.clear_unused"), "Material Settings"),
    # Object editing (X3): the arrange, drop, raise and replace commands.
    **dict.fromkeys(("objects.align", "objects.distribute", "objects.arrange_circle", "objects.arrange_grid",
                     "objects.snap_headings", "objects.face_point", "objects.drop_to_terrain",
                     "objects.raise_by", "objects.replace_type"), "Arrange"),
    **dict.fromkeys(("objects.select_by_owner", "objects.select_by_category", "objects.select_by_type",
                     "objects.select_in_zone", "objects.group", "objects.ungroup"), "Select"),
    **dict.fromkeys(SCATTER_FIELD_COMMANDS, "Scatter"),
    **dict.fromkeys(("objects.palette_add", "objects.palette_remove", "objects.palette_clear",
                     "objects.reroll_seed"), "Palette"),
}


# Setting groups built only once their controller has something for them (the
# lazy-widget rule): no hidden editor walks the theme or a switch before then.
LAZY_GROUPS = {("height", "Brush image"): lambda controller: controller.tip is not None,
               # Brush presets (X8): built once the family has a preset.
               **{(family, "Presets"): (lambda controller: bool(controller.hub.presets.names(controller.id)))
                  for family in ("height", "texture", "passability")},
               # The Density fill's field rows (M9): built once the fill is first chosen.
               ("objects", "Field"): lambda controller: controller.field_ready()}
LAZY_SIGNALS = {("height", "Brush image"): "tip",
                **{(family, "Presets"): "presets" for family in ("height", "texture", "passability")},
                ("objects", "Field"): "scatter_fill"}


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
# build (90 fields) is 250-300 ms natively, over the 150 ms first-open budget.
# The first slice waits out the turns after an open or switch, whose first
# frames and deferred refreshes it would otherwise compete with.
PREBUILT = ("environment", "cinematics", "events")
PREBUILD_DELAY_MS = 500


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

    def __init__(self, box: QGroupBox) -> None:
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


class ScatterDetails:
    """Visibility and guidance for the Scatter rows of the shared Objects page."""

    def __init__(
        self, controller: ObjectsController, groups: dict[str, DetailsForm], controls: dict[str, QWidget],
        buttons: dict[str, QPushButton],
    ) -> None:
        self.controller = controller
        self.groups = groups
        self.controls = controls
        self.buttons = buttons
        scatter_form: DetailsForm = groups["Scatter"]
        self.hint = QLabel(scatter_form.parentWidget())
        self.hint.setWordWrap(True)
        scatter_form.insertRow(0, self.hint)
        palette_form: QFormLayout = groups["Palette"]
        self.palette_hint: QLabel = QLabel("Choose Density to scatter these contents.", palette_form.parentWidget())
        self.palette_hint.setWordWrap(True)
        palette_form.insertRow(0, self.palette_hint)
        self.spacing = QPushButton(scatter_form.parentWidget())
        self.spacing.setObjectName("scatterSpacingSuggestion")
        spacing_tip: str = "Use spacing based on the largest known size in the current contents"
        self.spacing.setToolTip(spacing_tip)
        self.spacing.setStatusTip(spacing_tip)
        self.spacing.hide()
        spacing_row: int
        _role: QFormLayout.ItemRole
        spacing_row, _role = scatter_form.getWidgetPosition(scatter_form.setting_row(controls["objects.scatter_spacing"]))
        scatter_form.insertRow(spacing_row + 1, self.spacing)
        self._suggested_spacing_world = 0.0

    def register_handlers(self, panel: "RightPanel") -> None:
        links: Links = panel.scope._links
        links.connect(self.controller.changed, self._on_objects_setting_changed)
        links.connect(self.controller.footprints_updated, self._invalidate_spacing_suggestion)
        links.connect(self.controller.availability_changed, self._schedule_spacing_suggestion)
        links.connect(self.controller.density_inputs_prepared, self._on_density_inputs_prepared)
        links.connect(self.spacing.clicked, self._on_spacing_clicked)
        self.sync()

    def _on_objects_setting_changed(self, name: str) -> None:
        if name in ("palette", "placement_type"):
            self._invalidate_spacing_suggestion()
        if name not in ("mode", "scatter_fill", "scatter_shape"):
            return
        self.sync()

    def sync(self) -> None:
        controller: ObjectsController = self.controller
        shape: str = controller.get("scatter_shape")
        is_scatter: bool = controller.get("mode") == "Scatter"
        is_density: bool = controller.density.active()
        self.hint.setText(SCATTER_HINTS[shape])
        self.groups["Scatter"].parentWidget().setVisible(is_scatter)
        self.groups["Palette"].parentWidget().setVisible(is_scatter or controller.get("mode") == "Spline")
        self.palette_hint.setVisible(is_scatter and not is_density)
        self.groups["Density"].parentWidget().setVisible(is_density)
        self._set_row_visible("objects.scatter_radius", shape == "Brush")
        self._set_row_visible("objects.scatter_rate", not is_density)
        for key in SCATTER_PRIMARY_ROWS:
            self._set_row_visible(key, is_density)
        for command_id in SCATTER_FIELD_COMMANDS:
            self.buttons[command_id].setVisible(is_density and shape != "Brush")
        self.buttons["objects.reroll_seed"].setVisible(is_density)
        self._schedule_spacing_suggestion()

    def _set_row_visible(self, key: str, visible: bool) -> None:
        control: QWidget = self.controls[key]
        control.setVisible(visible)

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
        self.scatter_details: ScatterDetails | None = None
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

    def park_hidden(self):
        """Before a theme switch: move every hidden page out of the panel's
        tree, so the switch's sheet pass skips it."""
        for page, _controls in self.pages.values():
            if page.parentWidget() is self.stack and page.isHidden():
                self._park(page)

    def reattach_parked(self):
        """After a theme switch: bring the parked pages back one per idle turn,
        each paying its re-polish alone, so a later swap is a show again."""
        window = self.window
        if getattr(window, "_closed", False) or getattr(getattr(window, "shell", None), "right_panel", None) is not self:
            return
        page = next((page for page, _controls in self.pages.values() if page.parentWidget() is self.parked), None)
        if page is None:
            return
        self._attach(page)
        page.hide()
        call_later(REATTACH_STEP_MS, self, self.reattach_parked)

    def _park(self, page):
        if page.parentWidget() is self.parked:
            return
        page.hide()
        self.stack_layout.removeWidget(page)
        page.setParent(self.parked)

    def _attach(self, page):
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

    def _build_page(self, controller_id):
        """Build a page themed under the stack, hidden; show_controller shows
        the one it needs."""
        page = self._build_page_tree(controller_id)
        page.hide()
        self.stack_layout.addWidget(page)
        return page

    @theme_batch()
    def _build_page_tree(self, controller_id: str) -> QWidget:
        page = QWidget(self.stack)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(PANEL_SECTION_GAP_PX)
        controls: dict[str, QWidget] = {}
        groups: dict[str, DetailsForm] = {}
        labels = self.labels.setdefault(controller_id, {})
        controller = self.registry.controller(controller_id)
        entries: list[tuple[str, Setting]] = [
            (key, setting) for key, (owner, setting) in self.registry.settings()
            if owner.id == controller_id and key not in SCATTER_LEGACY_ROWS
        ]
        owned = next((PAGE_OWNS[s.editor_id] for _, s in entries if s.editor_id in PAGE_OWNS), ())
        lazy = {}
        for key, setting in sorted(entries, key=lambda pair: pair[1].pane_order):
            if owned and setting.editor_id not in PAGE_OWNS and key.startswith(owned):
                continue   # the page editor shows it
            if lazy_pending(controller, setting):
                lazy.setdefault(setting.group, []).append((key, setting))
                continue   # built when the controller first has it
            control = build_control(self.scope, key, setting, page)
            if control is None:   # shown by its page editor
                continue
            controls[key] = control
            if setting.editor_id in PAGE_OWNS:
                layout.addWidget(control)
                continue
            if isinstance(control, SegmentedControl):
                control.set_wrapping()
            group_name: str = "Scatter" if key in SCATTER_PRIMARY_ROWS else setting.group
            if group_name not in groups:
                box: QGroupBox = QGroupBox("Contents" if group_name == "Palette" else group_name, page)
                groups[group_name] = DetailsForm(box)
                layout.addWidget(box)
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
        from .context_bar import BAR_TRAIL
        for key in BAR_TRAIL.get(controller_id, ()):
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
        buttons: dict[str, QPushButton] = {}
        for cid in tool_commands(self.registry, controller_id):
            if owned and cid.startswith(owned):
                continue
            _controller, command = self.registry.command(cid)
            button: QPushButton
            if cid == "objects.palette_remove":
                palette_editor: PaletteEditor = controls["objects.palette"]
                assert palette_editor.remove_button is not None
                button = palette_editor.remove_button
            else:
                button = QPushButton(MODERN_COMMAND_LABELS.get(cid, command.label), page)
                self.scope.bind_command(button, cid, run=False)
                self.scope._links.connect(button.clicked, self._dispatch_command)
            button.setObjectName(cid)
            buttons[cid] = button
            # Commands stack at the same width as their setting group.
            group = groups.get(COMMAND_GROUPS.get(cid))
            if group is not None:
                group.addRow(button)
            else:
                layout.addWidget(button)
        layout.addStretch(1)
        self.pages[controller_id] = page, controls
        if controller_id == "objects":
            for index, group_name in enumerate(name for name in SCATTER_GROUP_ORDER if name in groups):
                layout.insertWidget(index, groups[group_name].parentWidget())
            self.scatter_details = ScatterDetails(controller, groups, controls, buttons)
            self.scatter_details.register_handlers(self)
            RowCaptions(groups["Palette"].parentWidget(), [
                (labels[key], controls[key]) for key in ("objects.palette_preset", "objects.palette_saved")
            ], lambda: None).sync()
        if controller_id == "water":
            self._sync_water_rows()
        if controller_id != "cinematics":
            DetailContentHeight.fit_descendants(page)
        # A lazy group the controller already had at build time: its rows'
        # captions and its box follow the rows, as a group built later does.
        for group, form in groups.items():
            if (controller_id, group) in LAZY_GROUPS:
                keys = [key for key, setting in entries if setting.group == group and key in controls
                        and key not in SCATTER_PRIMARY_ROWS]
                self._follow_rows(form.parentWidget(), [(labels.get(key), controls[key]) for key in keys])
        for group, members in lazy.items():
            after = next((box for box in reversed(page.findChildren(QGroupBox)) if box.parent() is page), None)
            if controller_id == "objects" and group == "Field":
                after = groups["Density"].parentWidget()
            handler = partial(self._lazy_group, controller_id, group, tuple(members), after)
            self.scope._links.connect(controller.changed, handler)
        apply_theme(page)   # under the stack: inherits its sheet, no sheet of its own
        return page

    def _lazy_group(self, controller_id: str, group: str, members: tuple[tuple[str, Setting], ...],
                    after: QGroupBox | None, name: str) -> None:
        """Build a lazy setting group (LAZY_GROUPS) the first time its
        controller announces it, after the page's last group at build time."""
        controller = self.registry.controller(controller_id)
        page, controls = self.pages.get(controller_id, (None, None))
        if (page is None or name != LAZY_SIGNALS.get((controller_id, group)) or members[0][0] in controls
                or not LAZY_GROUPS[(controller_id, group)](controller)):
            return
        box = QGroupBox(group, page)
        form = DetailsForm(box)
        labels = self.labels.setdefault(controller_id, {})
        for key, setting in members:
            control = build_control(self.scope, key, setting, box)
            controls[key] = control
            caption: str = "" if isinstance(control, ToggleSwitch) else control.accessibleName()
            labels[key] = form.add_setting(control, caption)
        layout = page.layout()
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

    def focus_details(self, controller_id, key=""):
        self.pin(False)
        self.show_controller(controller_id, force=True)
        self.tabs.setCurrentWidget(self.details)
        widget = self.controls.get(key) or next(iter(self.controls.values()), self.pin_button)
        if key and widget.height() > self.scroll.viewport().height():
            # An editor taller than the viewport (a page editor with its group
            # tabs at its top) from its top; Qt would centre it, cutting the tabs.
            self.scroll.verticalScrollBar().setValue(widget.mapTo(self.stack, QPoint(0, 0)).y())
        elif key:
            self.scroll.ensureWidgetVisible(widget)
        else:
            self.scroll.verticalScrollBar().setValue(0)   # the page from its top, not mid-editor
        focus = widget.draft_focus_widget() if hasattr(widget, "draft_focus_widget") else widget
        focus.setFocus(Qt.FocusReason.ShortcutFocusReason)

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

    def reveal_editor(self, widget):
        for controller_id, (page, _controls) in self.pages.items():
            if widget is page or page.isAncestorOf(widget):
                self.show_controller(controller_id, force=True)
                self.tabs.setCurrentWidget(self.details)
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
