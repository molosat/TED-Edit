"""The bare Phase 1 Modern shell (§3, §9): rail, context bar, the 3D view and
a status strip. View-only; every tool is a deferred rail entry."""

import json

from PySide6.QtCore import QByteArray, QSize
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton,
                               QVBoxLayout)

from ..theme import apply_theme
from ..theme.tokens import CONTEXT_BAR_HEIGHT, MIN_MODERN_SIZE, RAIL_WIDTH
from ..theme.widgets import RailButton, StatusStrip
from . import DEFERRED_REASON, Shell

RAIL = ("Height", "Texture", "Passability", "Water", "Objects", "Decals", "Tracks", "AI Zones", "Cinematics",
        "Environment")
CHROME_POSITIONS = {"top": (0, 0, 1, 2), "left": (1, 0, 1, 1), "bottom": (2, 0, 1, 2)}
WELCOME = "Phase 1 Modern is view-only. Tools stay in the Legacy interface."


class ModernShell(Shell):
    name = "modern"
    LAYOUT_KEY = "modernLayout"
    RAIL = RAIL

    def build(self):
        self.entry = ""
        self.root = self.create_widget(QFrame, self.window)
        self.root.hide()  # R shows this central widget; S keeps storage hidden
        self.root.setObjectName("modernShell")
        grid = QGridLayout(self.root)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)

        self.context_bar = self.create_widget(QFrame, self.root)
        self.context_bar.setObjectName("modernContextBar")
        self.context_bar.setFixedHeight(CONTEXT_BAR_HEIGHT)
        bar = QHBoxLayout(self.context_bar)
        bar.setContentsMargins(12, 0, 12, 0)
        self.context_title = QLabel("Modern", self.context_bar)
        self.context_title.setProperty("role", "title")
        self.context_message = QLabel(WELCOME, self.context_bar)
        self.context_message.setProperty("role", "muted")
        self.renderer_combo = QComboBox(self.context_bar)
        self.renderer_combo.setObjectName("modernRenderer")
        self.retry_button = QPushButton("Retry 3D", self.context_bar)
        self.legacy_button = QPushButton("Switch to Legacy", self.context_bar)
        self.legacy_button.setProperty("role", "primary")
        for widget in (self.context_title, self.context_message):
            bar.addWidget(widget)
        bar.addStretch(1)
        for widget in (self.renderer_combo, self.retry_button, self.legacy_button):
            bar.addWidget(widget)

        self.rail = self.create_widget(QFrame, self.root)
        self.rail.setObjectName("modernRail")
        self.rail.setFixedWidth(RAIL_WIDTH)
        column = QVBoxLayout(self.rail)
        column.setContentsMargins(0, 8, 0, 8)
        column.setSpacing(2)
        self.rail_group = QButtonGroup(self.rail)
        self.rail_buttons = {}
        for name in (*RAIL, None, "Settings"):
            if name is None:
                column.addStretch(1)
                continue
            button = RailButton(name, "", self.rail)
            button.deferred = name != "Settings"
            self.rail_group.addButton(button)
            self.rail_buttons[name] = button
            column.addWidget(button)
            button.clicked.connect(lambda _checked=False, n=name: self.show_entry(n))

        self.viewport = self.create_widget(QFrame, self.root)
        self.viewport.setObjectName("modernViewport")
        holder = QVBoxLayout(self.viewport)
        holder.setContentsMargins(0, 0, 0, 0)
        self.status = self.create_widget(StatusStrip, self.root)

        for name, widget in self.chrome().items():
            grid.addWidget(widget, *CHROME_POSITIONS[name])
        grid.addWidget(self.viewport, 1, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(1, 1)
        for part in self.theme_roots():
            apply_theme(part)
        self.show_entry("")

    def chrome(self):
        return {"top": self.context_bar, "left": self.rail, "bottom": self.status}

    def restore_chrome(self):
        grid = self.root.layout()
        for name, widget in self.chrome().items():
            widget.setParent(self.root)
            grid.addWidget(widget, *CHROME_POSITIONS[name])

    def theme_roots(self):
        return (self.root, self.context_bar, self.rail, self.status)

    def show_entry(self, name):
        self.entry = name
        settings = name == "Settings"
        self.renderer_combo.setVisible(settings)
        self.retry_button.setVisible(settings)
        if not name:
            self.context_title.setText("Modern")
            self.context_message.setText(WELCOME)
        elif settings:
            self.context_title.setText("Settings")
            self.context_message.setText("Interface and 3D renderer")
        else:
            self.context_title.setText(name)
            self.context_message.setText(f"{name} is not in the Modern interface yet. "
                                         "Switch to Legacy (Ctrl+Shift+L) to use it.")
        button = self.rail_buttons.get(name)
        if button is not None:
            button.setChecked(True)

    def bind(self):
        if self._parked:
            self.resume()
            self._session_changed("renderer")
            self.status.set_segment("selection", f"{len(self.window.session.selection)} selected")
            self.status.set_segment("message", self.window.statusBar().currentMessage())
            return
        window, binder, links = self.window, self.binder, self.links
        binder.bind(self.renderer_combo, "session.renderer")
        binder.bind_command(self.legacy_button, "interface.legacy")
        binder.bind_command(self.retry_button, "renderer.retry_3d")
        links.connect(window.statusBar().messageChanged, lambda text: self.status.set_segment("message", text))
        links.connect(window.controllers.session_controller.changed, self._session_changed)
        links.connect(window.session.selection_changed,
                      lambda ids: self.status.set_segment("selection", f"{len(ids)} selected"))
        self._session_changed("renderer")
        self.status.set_segment("selection", f"{len(window.session.selection)} selected")

    def _session_changed(self, name):
        if name == "renderer":
            self.status.set_segment("renderer", self.window.controllers.session_controller.get("renderer"))

    def mount(self):
        window = self.window
        if not hasattr(self, "_previous_minimum"):
            self._previous_minimum = window.minimumSize()
            self._previous_status_hidden = window.statusBar().isHidden()
        window.setMinimumSize(QSize(*MIN_MODERN_SIZE))
        window.statusBar().hide()
        if window.view_host.strategy == "reparenting":
            self.root.show()
        else:
            self.root.hide()  # S shows only chrome mounted in ShellFrame

    def unmount(self):
        window = self.window
        if hasattr(self, "_previous_minimum"):
            window.setMinimumSize(self._previous_minimum)
            window.statusBar().setVisible(not self._previous_status_hidden)
            del self._previous_minimum

    def save_layout(self):
        return QByteArray(json.dumps({"version": 1, "entry": self.entry}).encode("utf-8"))

    def restore_layout(self, data):
        try:
            layout = json.loads(bytes(data).decode("utf-8"))
        except (TypeError, ValueError, UnicodeDecodeError):
            return False
        if not isinstance(layout, dict) or layout.get("version") != 1:
            return False
        entry = layout.get("entry", "")
        if entry not in ("", "Settings", *RAIL):
            return False
        self.show_entry(entry)
        return True

    def wants_3d(self):
        return True

    def deferred(self):
        """Every schema entry this shell does not expose, with its reason (§8.2);
        the context bar's Switch to Legacy button is the way to it."""
        registry = self.window.controllers.registry
        keys = [key for key, _ in registry.settings()] + [key for key, _ in registry.commands()]
        reachable = self.reachable()
        return {key: DEFERRED_REASON for key in keys if key not in reachable}
