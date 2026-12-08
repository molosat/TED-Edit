"""Rank and fit the Modern tool's existing controls into a single row."""
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TypeAlias

from PySide6.QtCore import QEvent, QMargins, QObject, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeyEvent, QResizeEvent, QShowEvent
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QSizePolicy,
                               QToolButton, QWidget)

from ...controllers.base import ToolController
from ...controllers.features import ZONE_MODE_STATUS
from ...controllers.objects import ObjectsController
from ...controllers.schema import Applicability, Registry, Setting
from ...controllers.shaping import ShapeController
from ...controllers.terrain import STAMP_TOOL
from ..bindings import Binder, _BindingScope
from ..controls import build_control
from ..theme import apply_theme, retag, theme_batch
from ..theme.tokens import CONTEXT_BAR_HEIGHT
from ..timers import call_later
from ..theme.widgets import ElidedLabel, ToggleSwitch
from .chips import KeyHintStrip

REATTACH_STEP_MS = 50   # between parked pages coming back after a theme switch
BAR_INSET_PX = 8
BAR_GAP_PX = 6
CONTROL_GAP_PX = 4
RULER_WIDTH_SAMPLE = "Ruler: 00000.00 (2D 00000.00) · 0000.00 cells"

SHAPE_HINT = "Click points · Enter apply · Backspace undo point · Esc cancel"
STAMP_HINT = "Click to stamp · R turns · Shift+R quarter-turns"
SHAPE_GESTURE_PAGES = frozenset(("height", "texture", "passability", "shape"))

HEIGHT_SMOOTH_HINT = "Middle drag smooths"
HEIGHT_HINTS = {
    "Raise": f"Ctrl lowers · {HEIGHT_SMOOTH_HINT}",
    "Lower": f"Ctrl raises · {HEIGHT_SMOOTH_HINT}",
}
HINTS = {"texture": "Draw · Sample · Fill",
         "passability": "Left or middle drag paints",
         "decals": "Shift+click places · Ctrl toggles · Delete deletes",
         "tracks": "Ctrl+Shift+click starts a track · Shift+click adds a point",
         "zones": "Shift+drag paints · Shift+middle drag erases · Ctrl+click sets the centre",
         "cinematics": "Drag marker · Ctrl+click links · V looks through · C/T tracks",
         "shape": SHAPE_HINT,
         "measure": "Click points · Backspace removes the last · Esc clears",
         "paths": "Click points · drag a point · Ctrl+click removes · Enter apply · Esc cancel"}
OBJECT_HINTS = {
    "Select": "Click or drag to select",
    "Place": "Click to place · Shift+wheel changes type",
    "Eyedropper": "Click an object to sample its type",
    "Ruler": "Click two points to measure · Esc clears",
    "Spline": "Click to add points · Enter places · Esc cancels",
}
SCATTER_HINTS = {
    "Brush": "Drag to scatter",
    "Ring": "Click centre and edge · Enter places · Esc cancels",
    "Polygon": "Click corners · Enter places · Esc cancels",
    "Rectangle": "Drag opposite corners · Enter places · Esc cancels",
}

DEFAULT_RANK = ""
OPERATION_SETTING = "operation"
MODE_SETTING = "mode"
TOOL_SETTING = "tool"
ZONE_MODE_SETTING = "zone_mode"
ZONE_CONNECT_MODE = "connect"
SCATTER_FILL_SETTING = "scatter_fill"
SCATTER_SHAPE_SETTING = "scatter_shape"
HEIGHT_OPERATION_KEY = "height.operation"
HEIGHT_RADIUS_KEY = "height.radius"
HEIGHT_STRENGTH_KEY = "height.strength"
HEIGHT_TARGET_KEY = "height.target"
MIRROR_KEY = "session.mirror"
OBJECT_MODE_KEY = "objects.mode"
PLACEMENT_TYPE_KEY = "objects.placement_type"
SCATTER_RATE_KEY = "objects.scatter_rate"
SCATTER_DENSITY_KEY = "objects.scatter_density"
SCATTER_RADIUS_KEY = "objects.scatter_radius"
CELL_SNAP_KEY = "objects.cell_snap"
SPLINE_INTERVAL_KEY = "objects.spline_interval"

RANK_SELECTORS = {
    "height": ("height", OPERATION_SETTING),
    "objects": ("objects", MODE_SETTING),
    "shape": ("session", TOOL_SETTING),
    "zones": ("zones", ZONE_MODE_SETTING),
}
APPLICABILITY_SETTINGS = {
    "height": frozenset((OPERATION_SETTING, "original_style", "tip", "tip_enabled", "presets")),
    "texture": frozenset((MODE_SETTING, "original_style", "slot", "presets")),
    "passability": frozenset((MODE_SETTING, "presets")),
    "objects": frozenset((MODE_SETTING, SCATTER_FILL_SETTING, SCATTER_SHAPE_SETTING, "scatter_depth",
                          "spline_types", "spline_heading", "spline_fixed_height", "palette", "placement_type")),
    "shape": frozenset(("ramp_ends", "plateau_target_mode", "stamp_shape")),
    "zones": frozenset((ZONE_MODE_SETTING,)),
}
RESET_REVEAL_SETTINGS = frozenset((MODE_SETTING, OPERATION_SETTING))


@dataclass(frozen=True)
class Ranking:
    bar: tuple[str, ...] = ()
    shared_details: tuple[str, ...] = ()
    operation_only: tuple[str, ...] = ()


# The first setting is most important. Fit whole rows in order and send the
# rest to the Tool details menu, along with the settings that start there.
RANKING = {
    "height": {
        DEFAULT_RANK: Ranking((HEIGHT_OPERATION_KEY, HEIGHT_RADIUS_KEY, HEIGHT_STRENGTH_KEY), (MIRROR_KEY,)),
        "Set height": Ranking((HEIGHT_OPERATION_KEY, HEIGHT_RADIUS_KEY, HEIGHT_TARGET_KEY, HEIGHT_STRENGTH_KEY),
                              operation_only=(HEIGHT_TARGET_KEY,)),
        "Noise": Ranking((HEIGHT_OPERATION_KEY, HEIGHT_RADIUS_KEY, HEIGHT_STRENGTH_KEY),
                         operation_only=("height.seed",)),
    },
    "objects": {
        DEFAULT_RANK: Ranking((OBJECT_MODE_KEY,), (MIRROR_KEY,)),
        "Select": Ranking((OBJECT_MODE_KEY, "objects.select_shape")),
        "Place": Ranking((OBJECT_MODE_KEY, PLACEMENT_TYPE_KEY, CELL_SNAP_KEY)),
        "Spline": Ranking((OBJECT_MODE_KEY, "objects.spline_types", SPLINE_INTERVAL_KEY)),
        "Scatter": Ranking((OBJECT_MODE_KEY, "objects.scatter_shape", SCATTER_RATE_KEY, SCATTER_DENSITY_KEY)),
    },
    "texture": {DEFAULT_RANK: Ranking(("texture.mode", "texture.radius", "texture.slot"), (MIRROR_KEY,))},
    "passability": {DEFAULT_RANK: Ranking(("passability.mode", "passability.radius", "passability.code"),
                                        (MIRROR_KEY,))},
    "water": {DEFAULT_RANK: Ranking(("water.render_mode", "water.table_height"))},
    "decals": {DEFAULT_RANK: Ranking(("decals.record", "decals.picker"))},
    "tracks": {DEFAULT_RANK: Ranking(("tracks.record", "tracks.segment_width"))},
    "zones": {
        DEFAULT_RANK: Ranking(("zones.zone_mode", "zones.cell_radius")),
        ZONE_CONNECT_MODE: Ranking(("zones.zone_mode", "zones.connection_type")),
    },
    "cinematics": {DEFAULT_RANK: Ranking(("cinematics.slot", "cinematics.frame"))},
    "environment": {DEFAULT_RANK: Ranking(("environment.environment",))},
    "shape": {
        DEFAULT_RANK: Ranking((HEIGHT_OPERATION_KEY,), (MIRROR_KEY,)),
        "Ramp": Ranking((HEIGHT_OPERATION_KEY, "shape.ramp_width")),
        "Plateau": Ranking((HEIGHT_OPERATION_KEY, "shape.plateau_mode", "shape.plateau_tiers")),
        STAMP_TOOL: Ranking((HEIGHT_OPERATION_KEY, "shape.stamp_shape", "shape.stamp_radius"), (MIRROR_KEY,)),
    },
    "paths": {DEFAULT_RANK: Ranking((HEIGHT_OPERATION_KEY, "paths.preset", "paths.width"))},
}


def shared_detail_keys(controller_id: str) -> tuple[str, ...]:
    """Settings owned elsewhere that also have an editor on this Details page."""
    ranking: Ranking = RANKING.get(controller_id, {}).get(DEFAULT_RANK, Ranking())
    return ranking.shared_details


@dataclass(frozen=True)
class BarCommands:
    ids: tuple[str, ...]
    is_shown: Callable[[ToolController], bool]
    captions: tuple[str, ...] = ()


SHAPE_COMMANDS = BarCommands(("shape.apply", "shape.cancel"),
                             lambda owner: owner.tool() is not None and owner.pending())

BAR_COMMANDS = {
    "tracks": (BarCommands(("tracks.finish_track", "tracks.cancel_track"), lambda owner: owner.pending.active),),
    **dict.fromkeys(SHAPE_GESTURE_PAGES, (SHAPE_COMMANDS,)),
    "measure": (BarCommands(("measure.clear",), lambda owner: owner.pending()),),
    "paths": (BarCommands(("paths.apply", "paths.cancel"),
                          lambda owner: owner.storable() or owner.selected_index() is not None),),
    "objects": (
        BarCommands(("objects.spline_apply", "objects.spline_cancel"), lambda owner: owner.spline.pending(),
                    ("Place along spline", "Cancel")),
        BarCommands(("objects.field_apply", "objects.field_cancel"), lambda owner: owner.density.field_pending(),
                    ("Place field", "Cancel")),
    ),
    "cinematics": (BarCommands(("cinematic.play", "cinematic.pause", "cinematic.stop",
                               "cinematic.add_key", "cinematic.delete_key"), lambda owner: True),),
    "environment": (BarCommands(("environment.add", "environment.remove", "environment.mirror_sun"),
                                lambda owner: True),),
}

PageRows: TypeAlias = list[tuple[str, QWidget]]
BarPage: TypeAlias = tuple[QWidget, dict[str, QWidget], PageRows]


class ContextBar(QFrame):
    # The split button and compact editors ask ModernShell to reveal a Details key.
    details_requested = Signal(str)

    def __init__(self, binder: Binder, hint_strip: KeyHintStrip, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.scope: _BindingScope = binder.scope(self)
        self.registry: Registry = binder.registry
        self._shape: ShapeController = self.registry.controller("shape")
        self._command_visibility: tuple[bool, ...] = ()
        self.hint_strip = hint_strip
        self.setObjectName("modernContextBar")
        self.setFixedHeight(CONTEXT_BAR_HEIGHT)
        self.row: QHBoxLayout = QHBoxLayout(self)
        self.row.setContentsMargins(BAR_INSET_PX, 0, BAR_INSET_PX, 0)
        self.row.setSpacing(BAR_GAP_PX)
        self.pages: dict[str, BarPage] = {}
        self.controls: dict[str, QWidget] = {}
        self._page_setting_keys: dict[str, tuple[str, ...]] = {}
        self.labels: dict[str, dict[str, QLabel]] = {}
        self.command_rows: dict[str, list[QWidget]] = {}
        self._setting_actions: dict[str, QAction] = {}
        self._applicability: dict[str, Applicability] = {}
        self.controller_id = ""
        self._revealed_key = ""
        self._overflow_timer: QTimer = QTimer(self)
        self._overflow_timer.setSingleShot(True)
        self.hints: QLabel = QLabel(self)
        self.hints.setTextFormat(Qt.TextFormat.PlainText)
        self.hints.setProperty("role", "muted")
        self.hints.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.hints.hide()
        self.ruler: ElidedLabel = ElidedLabel(self)
        self.ruler.hide()
        self.more: QToolButton = QToolButton(self)
        self.more.setObjectName("toolDetails")
        self.more.setText("Tool details")
        self.more.setToolTip("Open Tool details · Down opens more settings")
        self.more.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.more_menu: QMenu = QMenu(self.more)
        self.more.setMenu(self.more_menu)
        self.more.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self._register_handlers()
        self.row.addWidget(self.ruler)
        self.row.addStretch(1)
        self.row.addWidget(self.hints)
        self.row.addWidget(self.more)
        # Hidden pages stay in the bar; a theme switch parks them under a
        # hidden holder outside the bar's tree first, as the Tool Details pages
        # (the M5 theme budget), and they come back one per idle turn or when
        # shown. The holder is a window child the shell adds to its allocations.
        self.parked: QWidget = QWidget(self.window())
        self.parked.setObjectName("contextBarParked")
        self.parked.hide()

    def minimumSizeHint(self) -> QSize:
        # Resize can drop whole rows while the natural size still primes the parked chrome.
        return QSize(0, CONTEXT_BAR_HEIGHT)

    def _register_handlers(self) -> None:
        self.scope.connect(self._overflow_timer.timeout, self._on_overflow_timer_timeout)
        self.scope.connect(self.more.clicked, self._on_more_clicked)
        self.scope.connect(self.more_menu.triggered, self._on_overflow_menu_triggered)
        # Shape can own a gesture started on a different rail page.
        self.scope.connect(self._shape.availability_changed, self._on_shape_availability_changed)
        session = self._shape.session
        self.scope.connect(session.document_replaced, self._on_document_replaced)
        self.scope.connect(session.selection_changed, self._on_selection_changed)
        self.more.installEventFilter(self)
        self.installEventFilter(self)

    @theme_batch()
    def show_controller(self, controller_id: str) -> None:
        if self.controller_id != controller_id:
            self._revealed_key = ""
        self.controller_id = controller_id
        for other_id, (page, _controls, _rows) in self.pages.items():
            if other_id != controller_id and not page.isHidden():
                page.hide()
        if controller_id not in self.pages:
            self._build_page(controller_id)
        page, self.controls, _rows = self.pages[controller_id]
        self._attach(page)
        if page.isHidden():
            page.show()
        self._update_command_rows()
        self._refresh_applicability()

    def hide_controller(self) -> None:
        if self.controller_id:
            page: QWidget = self.pages[self.controller_id][0]
            if not page.isHidden():
                page.hide()
        self._revealed_key = ""
        self._command_visibility = ()
        self.hints.hide()
        self.ruler.hide()
        self.hint_strip.set_context_gesture("")

    def _build_page(self, controller_id: str) -> None:
        from .right_panel import details_settings

        page: QWidget = QWidget(self)
        layout: QHBoxLayout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(BAR_GAP_PX)
        controls: dict[str, QWidget] = {}
        rows: PageRows = []
        self.labels[controller_id] = {}
        for key in self._collect_page_keys(controller_id):
            holder, control = self._build_setting(page, controller_id, key)
            layout.addWidget(holder)
            controls[key] = control
            rows.append((key, holder))
        self.pages[controller_id] = page, controls, rows
        own_settings = details_settings(self.registry, controller_id)
        self._page_setting_keys[controller_id] = tuple(dict.fromkeys((*controls, *own_settings)))
        self._build_commands(controller_id, page, layout)
        self._register_page_handlers(self.registry.controller(controller_id), controls)
        self.row.insertWidget(0, page)
        apply_theme(page)

    def _collect_page_keys(self, controller_id: str) -> tuple[str, ...]:
        entries: list[tuple[str, Setting]] = [
            (key, setting) for key, (owner, setting) in self.registry.settings()
            if owner.id == controller_id and setting.surface == "bar"
        ]
        schema_keys: tuple[str, ...] = tuple(key for key, setting in sorted(entries, key=lambda pair: pair[1].pane_order))
        rankings = RANKING.get(controller_id, {}).values()
        preferred = (key for ranking in rankings for key in ranking.bar)
        return tuple(dict.fromkeys((*preferred, *schema_keys, *shared_detail_keys(controller_id))))

    def _build_setting(self, page: QWidget, controller_id: str, key: str) -> tuple[QWidget, QWidget]:
        # Details owns the Objects captions so both routes name the same editor.
        from .right_panel import details_setting_caption

        holder: QWidget = QWidget(page)
        holder.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        row: QHBoxLayout = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(CONTROL_GAP_PX)
        owner, setting = self.registry.setting(key)
        control: QWidget | None = build_control(self.scope, key, setting, holder, surface="bar")
        assert control is not None, f"A context bar setting needs a control for {key}"
        caption = details_setting_caption(key, owner, setting)
        control.setAccessibleName(caption)
        if not isinstance(control, ToggleSwitch):
            label: QLabel = QLabel(caption, holder)
            self.labels[controller_id][key] = label
            row.addWidget(label)
        row.addWidget(control)
        return holder, control

    def _register_page_handlers(self, controller: ToolController, controls: dict[str, QWidget]) -> None:
        """Register page listeners here because the page and its editors are built on first use."""
        connect = self.scope.connect
        connect(controller.changed, partial(self._on_controller_changed, controller))
        if controller is not self._shape:
            connect(controller.availability_changed, partial(self._on_controller_availability_changed, controller))
        if isinstance(controller, ObjectsController):
            for signal in (controller.spline_changed, controller.scatter_changed):
                connect(signal, partial(self._on_page_gesture_state_changed, controller))
        elif hasattr(controller, "pending_changed"):
            connect(controller.pending_changed, partial(self._on_page_gesture_state_changed, controller))
        for control in controls.values():
            if hasattr(control, "details_requested"):
                connect(control.details_requested, self.details_requested.emit)

    def park_hidden(self) -> None:
        """Before a theme switch: move every hidden page out of the bar's tree."""
        for page, _controls, _rows in self.pages.values():
            if page.parentWidget() is self and page.isHidden():
                self._park(page)

    def reattach_parked(self) -> None:
        """After a theme switch: bring the parked pages back one per idle turn."""
        window = self.window()
        # An idle callback can outlive a closed window or a switch to another shell.
        if getattr(window, "_closed", False) or getattr(getattr(window, "shell", None), "context_bar", None) is not self:
            return
        page = next((page for page, _controls, _rows in self.pages.values() if page.parentWidget() is self.parked), None)
        if page is None:
            return
        self._attach(page)
        page.hide()
        call_later(REATTACH_STEP_MS, self, self.reattach_parked)

    def _park(self, page: QWidget) -> None:
        if page.parentWidget() is self.parked:
            return
        page.hide()
        self.row.removeWidget(page)
        page.setParent(self.parked)

    def _attach(self, page: QWidget) -> None:
        """Bring a parked page back into the bar, in the bar's variant: the
        properties first, so the reparent's polish under the bar's sheet is
        the one pass and apply_theme then finds nothing to do."""
        if page.parentWidget() is self:
            return
        variant = self.property("tedThemeVariant")
        if variant and page.property("tedThemeVariant") != variant:
            retag(page, variant)
        page.setParent(self)
        self.row.insertWidget(0, page)
        apply_theme(page)

    def _relabel(self, controller: ToolController) -> None:
        from .right_panel import details_setting_caption

        labels: dict[str, QLabel] = self.labels[controller.id]
        for key, control in self.pages[controller.id][1].items():
            owner, setting = self.registry.setting(key)
            text = details_setting_caption(key, owner, setting)
            if control.accessibleName() == text:
                continue
            if isinstance(control, ToggleSwitch):
                control.set_caption(text)
            else:
                labels[key].setText(text)
                control.setAccessibleName(text)

    def _build_commands(self, controller_id: str, page: QWidget, layout: QHBoxLayout) -> None:
        groups: list[QWidget] = []
        for commands in BAR_COMMANDS.get(controller_id, ()):
            holder: QWidget = QWidget(page)
            holder.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            row: QHBoxLayout = QHBoxLayout(holder)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(CONTROL_GAP_PX)
            for index, command_id in enumerate(commands.ids):
                _owner, command = self.registry.command(command_id)
                caption: str = commands.captions[index] if commands.captions else command.label
                button: QPushButton = QPushButton(caption, holder)
                button.setObjectName(command_id)
                self.scope.bind_command(button, command_id)
                row.addWidget(button)
            holder.hide()
            layout.addWidget(holder)
            groups.append(holder)
        self.command_rows[controller_id] = groups

    def _update_command_rows(self) -> bool:
        controller = self.registry.controller(self.controller_id)
        groups = BAR_COMMANDS.get(self.controller_id, ())
        visibility = tuple(bool(commands.is_shown(self._shape if commands is SHAPE_COMMANDS else controller))
                           for commands in groups)
        changed = self._command_visibility != visibility
        self._command_visibility = visibility
        for holder, shown in zip(self.command_rows[self.controller_id], visibility):
            if shown == holder.isHidden():
                holder.setVisible(shown)
        return changed

    def _active_page(self) -> bool:
        return bool(self.controller_id and self.pages[self.controller_id][0].isVisible())

    def _on_shape_availability_changed(self) -> None:
        # Shape also publishes availability for preview samples. Only transitions change the bar.
        if self.controller_id in SHAPE_GESTURE_PAGES and self._active_page() and self._update_command_rows():
            self._refresh_applicability()

    def _on_page_gesture_state_changed(self, controller: ToolController) -> None:
        if controller.id == self.controller_id and self._active_page() and self._update_command_rows():
            self._refresh_applicability()

    def _on_document_replaced(self, _kind: str, _document: object) -> None:
        if self._active_page():
            self._update_command_rows()
            self._refresh_applicability()

    def _on_selection_changed(self, _ids: tuple[int, ...]) -> None:
        if self.controller_id == "objects" and self._active_page():
            self._refresh_applicability(force_fit=False)

    def _on_more_clicked(self) -> None:
        self.details_requested.emit("")

    def _on_overflow_menu_triggered(self, action: QAction) -> None:
        self.details_requested.emit(action.objectName())

    def _get_tool_gesture(self) -> str:
        if self.controller_id == "shape" and self._shape.tool() == STAMP_TOOL:
            return STAMP_HINT
        if self.controller_id in SHAPE_GESTURE_PAGES and SHAPE_COMMANDS.is_shown(self._shape):
            return SHAPE_HINT
        if self.controller_id == "zones":
            mode = self.registry.controller("zones").get(ZONE_MODE_SETTING)
            return ZONE_MODE_STATUS.get(mode, HINTS["zones"])
        if self.controller_id == "height":
            operation: str = self.registry.controller("height").get("operation")
            return HEIGHT_HINTS.get(operation, HEIGHT_SMOOTH_HINT)
        if self.controller_id != "objects":
            return HINTS.get(self.controller_id, "")
        objects: ObjectsController = self.registry.controller("objects")
        mode: str = objects.get("mode")
        if mode == "Scatter":
            return SCATTER_HINTS[objects.get("scatter_shape")]
        return OBJECT_HINTS.get(mode, "")

    def _on_controller_changed(self, controller: ToolController, name: str) -> None:
        is_relabelled: bool = name in controller.RELABEL_ON
        if is_relabelled:
            self._relabel(controller)
        if controller.id != self.controller_id or not self._active_page():
            return
        if not is_relabelled and name not in APPLICABILITY_SETTINGS.get(controller.id, ()):
            return
        if name in RESET_REVEAL_SETTINGS:
            self._revealed_key = ""
        self._update_command_rows()
        self._refresh_applicability()

    def _on_controller_availability_changed(self, controller: ToolController) -> None:
        if controller.id != self.controller_id or not self._active_page():
            return
        if self._update_command_rows():
            self.schedule_overflow()
        self._refresh_applicability(force_fit=False)

    def _refresh_applicability(self, *, force_fit: bool = True) -> None:
        states = self._read_applicability()
        changed = states != self._applicability
        self._applicability = states
        if self._revealed_key not in states:
            self._revealed_key = ""
        if changed or force_fit:
            self.schedule_overflow()

    def _ranking(self) -> Ranking:
        rankings = RANKING.get(self.controller_id)
        if rankings is None:
            return Ranking(tuple(self.controls))
        selector = RANK_SELECTORS.get(self.controller_id)
        mode = self.registry.controller(selector[0]).get(selector[1]) if selector else DEFAULT_RANK
        return rankings.get(mode, rankings[DEFAULT_RANK])

    def _inactive_scatter_keys(self) -> set[str]:
        objects = self.registry.controller("objects")
        if objects.get(MODE_SETTING) != "Scatter":
            return set()
        # Density samples a weighted palette and uses its own heading and spacing controls.
        inactive = {SCATTER_RATE_KEY} if objects.get(SCATTER_FILL_SETTING) == "Density" else {SCATTER_DENSITY_KEY}
        if objects.get(SCATTER_SHAPE_SETTING) != "Brush":
            inactive.add(SCATTER_RADIUS_KEY)
        return inactive

    def _inactive_height_keys(self) -> set[str]:
        operation_only = {key for ranking in RANKING["height"].values() for key in ranking.operation_only}
        return operation_only.difference(self._ranking().operation_only)

    def _shape_setting_in_tool(self, setting: Setting) -> bool:
        tool = self._shape.hub.tool()
        if setting.group == "Both":
            return tool in ("Ramp", "Plateau")
        return setting.group not in ("Ramp", "Plateau", STAMP_TOOL) or setting.group == tool

    def _filter_mode_keys(self, keys: tuple[str, ...]) -> tuple[str, ...]:
        rules = {"objects": self._inactive_scatter_keys, "height": self._inactive_height_keys}
        rule = rules.get(self.controller_id)
        inactive = rule() if rule else set()
        return tuple(key for key in keys if key not in inactive)

    def _ranked_keys(self) -> tuple[str, ...]:
        return tuple(key for key in self._ranking().bar if key in self._applicability)

    def _read_applicability(self) -> dict[str, Applicability]:
        from .right_panel import setting_in_details_mode

        keys = self._page_setting_keys[self.controller_id]
        states: dict[str, Applicability] = {}
        for key in self._filter_mode_keys(keys):
            owner, setting = self.registry.setting(key)
            if not setting_in_details_mode(owner, key, setting):
                continue
            if owner is self._shape and not self._shape_setting_in_tool(setting):
                continue
            state = setting.applies(owner)
            if not state.hidden:
                states[key] = state
        return states

    def schedule_overflow(self) -> None:
        if self.isVisible() and not self._overflow_timer.isActive():
            self._overflow_timer.start(0)

    def reveal_editor(self, widget: QWidget) -> bool:
        for controller_id, (_page, controls, _rows) in self.pages.items():
            for key, control in controls.items():
                if widget is control or control.isAncestorOf(widget):
                    self.show_controller(controller_id)
                    # Reserve room for the actual draft rather than focusing
                    # its separate Tool Details editor. Keep it visible on
                    # subsequent resize/overflow passes until navigation.
                    if key not in self._applicability:
                        return False
                    self._revealed_key = key
                    self._fit_to_width()
                    self.layout().activate()
                    return True
        return False

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.schedule_overflow()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.schedule_overflow()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self.schedule_overflow()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self and event.type() in (QEvent.Type.ScreenChangeInternal, QEvent.Type.DevicePixelRatioChange):
            self.schedule_overflow()
        if watched is self.more and event.type() == QEvent.Type.KeyPress:
            assert isinstance(event, QKeyEvent)
            if event.key() == Qt.Key.Key_Down and not self.more_menu.isEmpty():
                self.more_menu.popup(self.more.mapToGlobal(self.more.rect().bottomLeft()))
                return True
        return super().eventFilter(watched, event)

    @staticmethod
    def _measure_whole_width_px(widget: QWidget) -> int:
        return widget.sizeHint().expandedTo(widget.minimumSizeHint()).expandedTo(widget.minimumSize()).width()

    def _measure_settings_room_px(self, page: QWidget) -> int:
        margins: QMargins = self.row.contentsMargins()
        # Each reservation includes a trailing gap, so give the final gap back.
        room_px: int = self.contentsRect().width() - margins.left() - margins.right() + BAR_GAP_PX
        for index in range(self.row.count()):
            widget: QWidget | None = self.row.itemAt(index).widget()
            is_fixed: bool = widget not in (page, self.hints, self.ruler)
            if is_fixed and widget is not None and not widget.isHidden():
                room_px -= self._measure_whole_width_px(widget) + BAR_GAP_PX
        for holder in self.command_rows[self.controller_id]:
            if not holder.isHidden():
                room_px -= self._measure_whole_width_px(holder) + BAR_GAP_PX
        return room_px

    def _spline_hint_reserve(self, hint_width_px: int) -> int:
        if self.controller_id == "objects" and self.registry.controller("objects").spline.pending():
            return hint_width_px
        return 0

    def _promote_revealed_key(self, ranked_keys: tuple[str, ...], holders: dict[str, QWidget]) -> tuple[str, ...]:
        # A refused edit needs its own editor so the draft can be corrected.
        key = self._revealed_key
        if key not in holders or key not in self._applicability:
            return ranked_keys
        return (key, *(ranked for ranked in ranked_keys if ranked != key))

    def _fit_ranked_rows(self, rows: PageRows, ranked_keys: tuple[str, ...],
                         room_px: int, hint_width_px: int, drafts: set[QWidget]) -> tuple[set[str], int]:
        holders = dict(rows)
        shown: set[str] = set()
        spline_hint_reserve_px = self._spline_hint_reserve(hint_width_px)
        ranked_keys = self._promote_revealed_key(ranked_keys, holders)
        # Give drafts first claim on space. Keep their normal visual order.
        draft_keys = tuple(key for key, _ in rows if self.controls[key] in drafts and key in self._applicability)
        for key in dict.fromkeys((*draft_keys, *ranked_keys)):
            if key not in self._applicability:
                continue
            width_px = self._measure_whole_width_px(holders[key]) + BAR_GAP_PX
            hint_reserve_px = spline_hint_reserve_px if self._yields_to_hint(key, draft_keys) else 0
            if width_px + hint_reserve_px > room_px:
                if key in draft_keys:
                    continue
                break
            shown.add(key)
            room_px -= width_px
        return shown, room_px

    def _yields_to_hint(self, key: str, draft_keys: tuple[str, ...]) -> bool:
        """True when key should give way so the pending spline's full gesture sentence fits in the bar."""
        return key == SPLINE_INTERVAL_KEY and key != self._revealed_key and key not in draft_keys

    def _hide_holder_keeping_focus(self, holder: QWidget, control: QWidget, has_draft: bool) -> None:
        focus: QWidget = QApplication.focusWidget()
        if not has_draft:
            self.more.setFocus(Qt.FocusReason.OtherFocusReason)
            holder.hide()
            return
        # At very small widths the draft cannot fit even on its own.
        # Block Qt's focus-out commit while parking the original editor.
        with QSignalBlocker(focus), QSignalBlocker(control):
            self.more.setFocus(Qt.FocusReason.OtherFocusReason)
            holder.hide()

    def _show_ranked_rows(self, rows: PageRows, ranked_keys: tuple[str, ...], shown: set[str],
                          drafts: set[QWidget]) -> None:
        focus = QApplication.focusWidget()
        for key, holder in rows:
            is_shown = key in shown
            if is_shown != holder.isHidden():
                continue
            if not is_shown and focus is not None and holder.isAncestorOf(focus):
                self._hide_holder_keeping_focus(holder, self.controls[key], self.controls[key] in drafts)
                continue
            holder.setVisible(is_shown)
        holders = dict(rows)
        layout = self.pages[self.controller_id][0].layout()
        ordered = dict.fromkeys((*ranked_keys, *holders))
        for index, key in enumerate(key for key in ordered if key in shown):
            if layout.indexOf(holders[key]) != index:
                layout.insertWidget(index, holders[key])

    def _sync_overflow_menu(self, ranked_keys: tuple[str, ...], shown: set[str]) -> None:
        from .right_panel import details_setting_caption

        menu_keys: tuple[str, ...] = tuple(dict.fromkeys((*ranked_keys, *self._applicability)))
        omitted: list[QAction] = []
        for key in menu_keys:
            if key in shown or key not in self._applicability:
                continue
            action = self._setting_actions.get(key)
            if action is None:
                action = QAction(self.more_menu)
                action.setObjectName(key)
                self._setting_actions[key] = action
            owner, setting = self.registry.setting(key)
            control = self.controls.get(key)
            state = self._applicability[key]
            caption = control.accessibleName() if control else details_setting_caption(key, owner, setting)
            action.setText(caption)
            action.setEnabled(state.enabled)
            action.setToolTip(state.reason or (control.toolTip() if control else setting.tooltip or caption))
            omitted.append(action)
        current: list[QAction] = self.more_menu.actions()
        if current != omitted:
            for action in current:
                self.more_menu.removeAction(action)
            self.more_menu.addActions(omitted)

    def _place_hint(self, gesture: str, hint_width_px: int, room_px: int) -> None:
        fits: bool = bool(gesture) and hint_width_px <= room_px
        self.hints.setVisible(fits)
        self.hint_strip.set_context_gesture("" if fits else gesture)

    def _place_ruler(self, room_px: int) -> int:
        is_ruler: bool = self.controller_id == "objects" and self.registry.controller("objects").get("mode") == "Ruler"
        width_px: int = self.ruler.fontMetrics().horizontalAdvance(RULER_WIDTH_SAMPLE)
        fits: bool = is_ruler and width_px + BAR_GAP_PX <= room_px
        if fits:
            self.ruler.setFixedWidth(width_px)
            objects: ObjectsController = self.registry.controller("objects")
            self.ruler.setText(objects.ruler_text())
        self.ruler.setVisible(fits)
        return room_px - (width_px + BAR_GAP_PX if fits else 0)

    def set_ruler_readout(self, text: str) -> None:
        if not self.ruler.isHidden() and self.ruler.text() != text:
            self.ruler.setText(text)

    def _on_overflow_timer_timeout(self) -> None:
        self._fit_to_width()

    def _fit_to_width(self) -> None:
        self._overflow_timer.stop()
        if self.controller_id not in self.pages:
            return
        page, _controls, rows = self.pages[self.controller_id]
        if page.isHidden():
            return
        gesture: str = self._get_tool_gesture()
        self.hints.setText(gesture)
        hint_width_px: int = self._measure_whole_width_px(self.hints) + BAR_GAP_PX
        ranked_keys: tuple[str, ...] = self._ranked_keys()
        drafts = self.scope.draft_widgets()
        room_px = self._measure_settings_room_px(page)
        shown, room_px = self._fit_ranked_rows(rows, ranked_keys, room_px, hint_width_px, drafts)
        self._show_ranked_rows(rows, ranked_keys, shown, drafts)
        self._sync_overflow_menu(ranked_keys, shown)
        self._place_hint(gesture, hint_width_px, self._place_ruler(room_px))
        self.row.activate()
        page.layout().activate()
