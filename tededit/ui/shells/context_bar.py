"""A single non-scrolling prefix of a controller's common settings."""
from functools import partial

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QSizePolicy, QToolButton, QWidget
from ..controls import build_control
from ..theme import apply_theme, retag, theme_batch
from ..timers import call_later
from ..theme.widgets import ElidedLabel, ToggleSwitch

REATTACH_STEP_MS = 50   # between parked pages coming back after a theme switch
HINT_RESERVE = 200      # the most bar width the key hints keep from the settings

HINTS = {"height": "Ctrl lower · MMB smooth", "texture": "Draw · Sample · Fill",
         "passability": "LMB / MMB paint", "objects": "Shift wheel type · Q/E rotate",
         "decals": "Shift place · Ctrl toggle · Del delete", "tracks": "Ctrl+Shift new · Shift add point",
         "zones": "Shift paint · Shift+MMB erase · Ctrl create",
         "cinematics": "LMB drag marker · Ctrl+click link · V look-through · C/T track",
         "shape": "Click points · Enter apply · Backspace undo point · Esc cancel",
         "measure": "Click points · Backspace removes the last · Esc clears",
         "paths": "Click points · drag a point · Ctrl+click removes · Enter apply · Esc cancel"}
# Settings another controller owns, shown first on a controller's bar (the
# Height operation leads the Ramp and Plateau bar, so the tool can change back).
BAR_LEAD = {"shape": ("height.operation",), "paths": ("height.operation",)}
# Settings another controller owns, shown last: the live mirror (W4) on the
# bars of the tools it applies to.
BAR_TRAIL = {name: ("session.mirror",) for name in ("height", "texture", "passability", "shape", "objects")}
# The Scatter mode's bar settings (the Fill chooses between rate and density, W5).
SCATTER_BAR = ("objects.scatter_fill", "objects.scatter_rate", "objects.scatter_density", "objects.scatter_radius")
SCATTER_HINTS = {
    "Brush": "Drag to scatter",
    "Ring": "Click centre and edge · Enter places · Esc cancels",
    "Polygon": "Click corners · Enter places · Esc cancels",
    "Rectangle": "Drag opposite corners · Enter places · Esc cancels",
}
# Commands the bar shows after a controller's settings, and when they show.
BAR_COMMANDS = {"tracks": (("tracks.finish_track", "tracks.cancel_track"), lambda c: c.pending.active),
                "shape": (("shape.apply", "shape.cancel"), lambda c: c.pending()),
                "measure": (("measure.clear",), lambda c: c.pending()),
                "paths": (("paths.apply", "paths.cancel"), lambda c: c.storable() or c.selected_index() is not None),
                "objects": (("objects.spline_apply", "objects.spline_cancel"), lambda c: c.spline.pending()),
                "cinematics": (("cinematic.play", "cinematic.pause", "cinematic.stop",
                                "cinematic.add_key", "cinematic.delete_key"), lambda c: True),
                "environment": (("environment.add", "environment.remove", "environment.mirror_sun"), lambda c: True)}


class ContextBar(QFrame):
    details_requested = Signal(str)

    def __init__(self, binder, parent=None):
        super().__init__(parent)
        self.scope = binder.scope(self)
        self.registry = binder.registry
        self.setObjectName("modernContextBar")
        self.setFixedHeight(44)
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(8, 0, 8, 0)
        self.row.setSpacing(6)
        self.pages = {}
        self.controls = {}
        self.labels = {}         # controller id -> {setting key: QLabel}
        self.command_rows = {}   # controller id -> (holder, controller, shown)
        self.controller_id = ""
        self._revealed_key = ""
        self._overflow_timer = QTimer(self)
        self._overflow_timer.setSingleShot(True)
        self._overflow_timer.timeout.connect(self._overflow)
        self.scope._links.connect(self.registry.setting("objects.mode")[0].changed, self._on_objects_setting_changed)
        self.hints = ElidedLabel(self)    # shortens with an ellipsis, never cut at the bar's end
        self.hints.setProperty("role", "muted")
        self.more = QToolButton(self)
        self.more.setText("More")      # the menu button beside it draws the chevron
        self.more.clicked.connect(self._more_clicked)
        self.more.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)   # never squeezed
        self.more_menu = QMenu(self.more)
        self.more.setMenu(self.more_menu)
        self.more.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.row.addStretch(1)
        self.row.addWidget(self.hints)
        self.row.addWidget(self.more)
        # Hidden pages stay in the bar; a theme switch parks them under a
        # hidden holder outside the bar's tree first, as the Tool Details pages
        # (the M5 theme budget), and they come back one per idle turn or when
        # shown. The holder is a window child the shell adds to its allocations.
        self.parked = QWidget(self.window())
        self.parked.setObjectName("contextBarParked")
        self.parked.hide()

    @theme_batch()
    def show_controller(self, controller_id):
        self._revealed_key = ""
        if self.controller_id == controller_id and controller_id in self.pages:
            self.pages[controller_id][0].show()
            self._schedule_overflow()
            return
        self.controller_id = controller_id
        for page, _controls, _rows in self.pages.values():
            page.hide()
        if controller_id not in self.pages:
            page = QWidget(self)
            layout = QHBoxLayout(page)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(6)
            controls, rows = {}, []
            labels = self.labels.setdefault(controller_id, {})
            controller = self.registry.controller(controller_id)
            entries = [(key, setting) for key, (owner, setting) in self.registry.settings()
                       if owner.id == controller_id and setting.surface == "bar"]
            lead = [(key, self.registry.setting(key)[1]) for key in BAR_LEAD.get(controller_id, ())]
            trail = [(key, self.registry.setting(key)[1]) for key in BAR_TRAIL.get(controller_id, ())]
            if controller.RELABEL_ON:
                self.scope._links.connect(controller.changed, partial(self._relabel, controller_id))
            for key, setting in lead + sorted(entries, key=lambda pair: pair[1].pane_order) + trail:
                holder = QWidget(page)
                row = QHBoxLayout(holder)
                row.setContentsMargins(0, 0, 0, 0)
                row.setSpacing(4)
                control: QWidget | None = build_control(self.scope, key, setting, holder, surface="bar")
                assert control is not None, f"A context bar setting needs a control for {key}"
                if not isinstance(control, ToggleSwitch):
                    label: QLabel = QLabel(control.accessibleName(), holder)
                    labels[key] = label
                    row.addWidget(label)
                if hasattr(control, "details_requested"):   # a compact editor opens its full form
                    self.scope._links.connect(control.details_requested, self.details_requested)
                row.addWidget(control)
                layout.addWidget(holder)
                controls[key] = control
                rows.append((key, holder))
            if controller_id in BAR_COMMANDS:
                self._build_commands(controller_id, page, layout)
            self.row.insertWidget(0, page)
            self.pages[controller_id] = page, controls, rows
            apply_theme(page)
        page, self.controls, _rows = self.pages[controller_id]
        self._attach(page)
        page.show()
        self._show_tool_hint()
        self._schedule_overflow()

    def park_hidden(self):
        """Before a theme switch: move every hidden page out of the bar's tree."""
        for page, _controls, _rows in self.pages.values():
            if page.parentWidget() is self and page.isHidden():
                self._park(page)

    def reattach_parked(self):
        """After a theme switch: bring the parked pages back one per idle turn."""
        window = self.window()
        if getattr(window, "_closed", False) or getattr(getattr(window, "shell", None), "context_bar", None) is not self:
            return
        page = next((page for page, _controls, _rows in self.pages.values() if page.parentWidget() is self.parked), None)
        if page is None:
            return
        self._attach(page)
        page.hide()
        call_later(REATTACH_STEP_MS, self, self.reattach_parked)

    def _park(self, page):
        if page.parentWidget() is self.parked:
            return
        page.hide()
        self.row.removeWidget(page)
        page.setParent(self.parked)

    def _attach(self, page):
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

    def _relabel(self, controller_id: str, name: str) -> None:
        """Re-read the bar's labels for a controller's relabelling setting
        (Decision 11); the water bar fields keep their names, so this is rare."""
        controller = self.registry.controller(controller_id)
        if name not in controller.RELABEL_ON:
            return
        labels: dict[str, QLabel] = self.labels[controller_id]
        key: str
        control: QWidget
        for key, control in self.pages[controller_id][1].items():
            text: str = controller.label_for(key.split(".", 1)[1])
            if control.accessibleName() == text:
                continue
            if isinstance(control, ToggleSwitch):
                control.set_caption(text)
            else:
                labels[key].setText(text)
                control.setAccessibleName(text)
            self._schedule_overflow()

    def _build_commands(self, controller_id, page, layout):
        ids, shown = BAR_COMMANDS[controller_id]
        holder = QWidget(page)
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        controller = None
        for cid in ids:
            controller, command = self.registry.command(cid)
            button = QPushButton(command.label, holder)
            button.setObjectName(cid)
            self.scope.bind_command(button, cid)
            row.addWidget(button)
        layout.addWidget(holder)
        self.command_rows[controller_id] = holder, controller, shown
        for signal in (getattr(controller, "pending_changed", None), controller.availability_changed):
            if signal is not None:
                self.scope._links.connect(signal, self._sync_commands)
        self._sync_commands()

    def _sync_commands(self, *_):
        for holder, controller, shown in self.command_rows.values():
            visible = bool(shown(controller))
            if visible != (not holder.isHidden()):
                holder.setVisible(visible)
                self._schedule_overflow()

    def _more_clicked(self):
        self.details_requested.emit("")

    def _overflow_selected(self):
        self.details_requested.emit(self.sender().objectName())

    def _show_tool_hint(self) -> None:
        message: str = HINTS.get(self.controller_id, "")
        if self.controller_id == "objects":
            objects = self.registry.controller("objects")
            if objects.get("mode") == "Scatter":
                message = SCATTER_HINTS[objects.get("scatter_shape")]
        self.hints.setText(message)

    def _on_objects_setting_changed(self, name: str) -> None:
        if name in ("mode", "scatter_fill", "scatter_shape") and self.controller_id == "objects":
            self._show_tool_hint()
            self._schedule_overflow()

    def _hidden_scatter(self, key: str) -> bool:
        if key not in SCATTER_BAR:
            return False
        objects = self.registry.setting(key)[0]
        if objects.get("mode") != "Scatter":
            return True
        if key == "objects.scatter_radius":
            return objects.get("scatter_shape") != "Brush"
        fill: str = objects.get("scatter_fill")
        return (key == "objects.scatter_rate" and fill == "Density") or (
            key == "objects.scatter_density" and fill != "Density")

    def _other_shape_tool(self, key):
        """A Ramp setting while Plateau is the tool, or the reverse."""
        if not key.startswith("shape."):
            return False
        tool = self.registry.controller("session").get("tool")
        ramp = key.startswith(("shape.ramp_", "shape.keep_walkable"))
        return (ramp and tool != "Ramp") or (key.startswith("shape.plateau_") and tool != "Plateau")

    def _schedule_overflow(self):
        if self.isVisible() and not self._overflow_timer.isActive():
            self._overflow_timer.start(0)

    def reveal_editor(self, widget):
        for controller_id, (_page, controls, rows) in self.pages.items():
            for key, control in controls.items():
                if widget is control or control.isAncestorOf(widget):
                    self.show_controller(controller_id)
                    # Reserve room for the actual draft rather than focusing
                    # its separate Tool Details editor. Keep it visible on
                    # subsequent resize/overflow passes until navigation.
                    self._revealed_key = key
                    self._overflow()
                    self.layout().activate()
                    return True
        return False

    def showEvent(self, event):
        super().showEvent(event)
        self._schedule_overflow()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._schedule_overflow()

    def _shell_widgets_width_px(self) -> int:
        """The width of the shell's shown widgets after the row's stretch, other
        than the hints and More (the interface toggle, which shows on every page)."""
        # The same stretch lookup as ModernShell's bar setup (modern.py), which
        # inserts its right-hand widgets after this row's one stretch.
        stretch: int = next(i for i in range(self.row.count()) if self.row.itemAt(i).spacerItem() is not None)
        trailing: list[QWidget] = [self.row.itemAt(i).widget() for i in range(stretch + 1, self.row.count())]
        return sum(widget.sizeHint().width() + self.row.spacing() for widget in trailing
                   if widget not in (self.hints, self.more) and not widget.isHidden())

    def _overflow(self):
        self._overflow_timer.stop()
        if self.controller_id not in self.pages:
            return
        self.more_menu.clear()
        shell_widgets_width_px: int = self._shell_widgets_width_px()
        # The hints give way before the settings do: they reserve at most
        # HINT_RESERVE and elide in the rest. The shell's own widgets after the
        # stretch (the interface toggle, on every page) take the hints' room first,
        # down to the hints' minimum.
        hints_room_px: int = max(min(HINT_RESERVE, self.hints.sizeHint().width()),
                                 self.hints.minimumSizeHint().width() + shell_widgets_width_px)
        available = max(0, self.width()-self.more.sizeHint().width() - hints_room_px - 44)
        commands = self.command_rows.get(self.controller_id)
        if commands is not None and not commands[0].isHidden():
            available = max(0, available - commands[0].sizeHint().width() - 6)
        rows = self.pages[self.controller_id][2]
        used = sum(holder.sizeHint().width()+6 for key, holder in rows if key == self._revealed_key)
        suffix = False
        for key, holder in rows:
            if self._hidden_scatter(key):
                holder.hide()
                continue
            if key.startswith("objects.spline_") and self.registry.setting(key)[0].get("mode") != "Spline":
                holder.hide()
                continue
            if self._other_shape_tool(key):
                holder.hide()
                continue
            if key == self._revealed_key:
                holder.show()
                continue
            width = holder.sizeHint().width()
            suffix = suffix or used+width > available
            holder.setVisible(not suffix)
            if suffix:
                control = self.controls[key]
                action = self.more_menu.addAction(control.accessibleName())
                action.setObjectName(key)
                action.setEnabled(control.isEnabled())
                action.setToolTip(control.toolTip())
                action.triggered.connect(self._overflow_selected)
            else:
                used += width+6
        # The hints elide into only the room left, so the row never squeezes a
        # shown setting; a revealed setting can take even that, down to their minimum.
        self.hints.setMaximumWidth(max(self.hints.minimumSizeHint().width(),
                                       available - used + hints_room_px - shell_widgets_width_px))
        # The same menu also supports keyboard access through the More button.
        self.more.setToolTip("Open Tool Details; Down opens the overflowing settings")
