"""Modern editing chrome: schema controls, core tools and viewport overlays.
The shell installs an application event filter while mounted.
"""

import json
import re
from functools import partial
from typing import TYPE_CHECKING

from PySide6.QtCore import QByteArray, QEvent, QObject, QPoint, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QKeyEvent
from PySide6.QtWidgets import (QAbstractSlider, QAbstractSpinBox, QApplication, QButtonGroup, QComboBox, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMenu, QPlainTextEdit, QPushButton,
                               QTextEdit, QVBoxLayout, QWidget)

from ...budget import Budget
from ...controllers.schema import Registry
from ...controllers.terrain import view_tool
from ...document import MapDocument
from ..theme import apply_theme, set_default_variant, set_title_bar_dark, system_dark, theme_batch
from ..theme.qss import menubar_stylesheet, window_menu_stylesheet
from ..theme.tokens import tokens as make_tokens
from ..theme.tokens import CONTEXT_BAR_HEIGHT, MIN_MODERN_SIZE, RAIL_WIDTH, STATUS_HEIGHT
from ..theme.widgets import ProgressPill, RailButton, StatusStrip
from ..hints import HintBook, HintBubble
from ..minimap import Minimap
from ..toasts import ToastHost
from ..timers import call_later
from ..view_host import ViewportOverlays
from . import DEFERRED_REASON, Shell
from .chips import CameraChips, EmptyCanvas, KeyHintStrip
from .context_bar import ContextBar, HEIGHT_OPERATION_KEY, SCATTER_SHAPE_SETTING, ZONE_MODE_SETTING, shared_detail_keys
from .hint_pill import HintPill, describe_hint
from ..console_panel import CONSOLE_TAB
from .right_panel import SCATTER_LEGACY_ROWS, RightPanel, SETTING_COMMANDS, layer_setting, tool_commands
from ..asset_browser import AssetBrowser
from ..idle_verify import VERIFICATION_INDICATOR, VERIFICATION_TOOLTIP
from ..interface_toggle import InterfaceToggle
from ..agent_indicator import AgentIndicator

if TYPE_CHECKING:
    from ...controllers import Controllers
    from ...controllers.spline_tool import SplineTool
    from ...templates import TemplateChoice
    from .right_panel import ObjectsDetails
    from ..cinematics import CinematicsEditor
    from ..d3d_view import D3DTerrainView
    from ..events_dock import EventsEditor
    from ..main_window import MainWindow
    from ..terrain3d import Terrain3DView
    from ..viewport_input import ViewportInput

RAIL = ("Select", "Height", "Texture", "Passability", "Water", "Objects", "Decals", "Tracks", "AI Zones", "Cinematics",
        "Environment", "Animation", "Measure")
CHROME_POSITIONS = {"top": (0, 0, 1, 3), "left": (1, 0, 1, 1), "right": (1, 2, 1, 1), "bottom": (2, 0, 1, 3)}
STATUS_MESSAGE_DURATION_MS = 6000
# Rail commands are keyed by their shortcut digit: rail.5 is the 5 key's Objects entry.
OBJECTS_COMMAND_IDS = ("rail.5", "tool.objects")
# Notices that only confirm internal state; the texts come from main_window.py
# (track placement) and interface_switch.py (swap timing), so keep them in step.
INTERNAL_STATUS_NOTICES = frozenset({"Track placement cleared", "Open a .ted map"})
SWAP_TIMING_NOTICE_PATTERN = re.compile(r"(?:Modern|Legacy) interface \(\d+ ms\)")

WELCOME = "Choose a tool in the rail to edit. Search commands with Ctrl+K."
# Decision 15 (D9): the one-line first-run banner above the context bar.
BANNER_TEXT = "New interface. Switch to Legacy any time with Ctrl+Shift+L"
BANNER_SEEN_KEY = "modern/bannerSeen"
BANNER_HEIGHT = 28
# A theme switch parks hidden pages; they come back after the switch's repaint,
# one per REATTACH_STEP_MS, each paying its re-polish alone.
REATTACH_DELAY_MS = 400
# These widgets use Esc to cancel their own edit.
ESCAPE_OWNING_EDITORS = (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)


class EscapeRouter(QObject):
    """Offer Esc from Modern chrome to the viewport's input consumers."""

    def __init__(self, window: "MainWindow", parent: QObject) -> None:
        super().__init__(parent)
        self.window: MainWindow = window

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() != QEvent.Type.KeyPress or not isinstance(event, QKeyEvent):
            return False
        if event.key() != Qt.Key.Key_Escape or event.modifiers() != Qt.KeyboardModifier.NoModifier:
            return False
        if not isinstance(watched, QWidget) or watched.window() is not self.window:
            return False
        if QApplication.activePopupWidget() is not None or QApplication.activeModalWidget() is not None:
            return False

        view: D3DTerrainView | Terrain3DView | None = self.window.terrain_view
        focus: QWidget | None = QApplication.focusWidget()
        if view is None or isinstance(focus, ESCAPE_OWNING_EDITORS):
            return False
        # Let the slider's control cancel its drag preview before Esc can leave the tool.
        if isinstance(focus, QAbstractSlider) and focus.isSliderDown():
            return False
        # Viewport focus already delivers Esc through its own key handler.
        is_focus_in_viewport: bool = focus is not None and any(
            focus is viewport or viewport.isAncestorOf(focus) for viewport in (view, self.window.view)
        )
        if is_focus_in_viewport:
            return False
        return view.input.handle_escape(event)


class FirstRunBanner(QFrame):
    """One line above the context bar on the first Modern launch, with one
    Close button; 28 px, never scrolling the bar (Decision 15)."""
    closed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("firstRunBanner")
        self.setFixedHeight(BANNER_HEIGHT)
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 0, 8, 0)
        row.setSpacing(8)
        self.message = QLabel(BANNER_TEXT, self)
        self.message.setObjectName("firstRunBannerText")
        self.close_button = QPushButton("Close", self)
        self.close_button.setObjectName("firstRunBannerClose")
        self.close_button.setToolTip("Hide this banner; Settings > Reset hints shows it again")
        self.close_button.setFixedHeight(BANNER_HEIGHT - 6)
        row.addWidget(self.message, 1)
        row.addWidget(self.close_button)
        self.close_button.clicked.connect(self.closed)
# Rail entries and the controllers whose bar and Tool Details they show (Decision 10).
ENTRY_CONTROLLERS = {"Select": "objects", "Height": "height", "Texture": "texture",
                     "Passability": "passability", "Water": "water",
                     "Objects": "objects", "Decals": "decals", "Tracks": "tracks", "AI Zones": "zones",
                     "Cinematics": "cinematics", "Environment": "environment", "Measure": "measure"}
# Controllers a rail entry shows for some of its tools (Ramp and Plateau, and Path, under Height).
SUB_CONTROLLERS = {"shape": "Height", "paths": "Height"}
CONTROLLER_ENTRIES = {**{controller: entry for entry, controller in ENTRY_CONTROLLERS.items()}, **SUB_CONTROLLERS}
# Tool Details pages without a rail entry, and the entry the rail highlights for them.
DETAIL_PAGES = {"events": "Cinematics"}
FEATURE_ENTRIES = ("Decals", "Tracks", "AI Zones")
# Entries whose tools do not use the asset browser: it starts collapsed there.
# Each entry then keeps the browser the way it was last left in it.
BROWSER_COLLAPSED = frozenset({"Cinematics", "Environment", "Water", "AI Zones", "Passability"})
HINT_MIN_WIDTH = 260   # the narrowest the veteran hint opens beside the camera chips


def modern_minimum(window):
    """MIN_MODERN_SIZE, clamped to the screen's available area less the frame.

    The Modern layout works at 1024 x 768 logical pixels, but a smaller
    logical screen (1920 x 1080 at 150% or 2560 x 1440 at 200% is 1280 x 720)
    cannot hold that minimum, and Qt would push the window off screen."""
    width, height = MIN_MODERN_SIZE
    screen = window.screen()
    if screen is None:
        return QSize(width, height)
    available = screen.availableGeometry().size()
    frame = window.frameGeometry().size() - window.size()
    return QSize(min(width, available.width() - frame.width()), min(height, available.height() - frame.height()))


class ModernShell(Shell):
    name = "modern"
    LAYOUT_KEY = "modernLayout"
    RAIL = RAIL
    RAIL_TOOLS = {"Select": "Select", "Height": lambda hub: hub.height.get("operation"), "Texture": "Paint texture",
                  "Passability": "Paint passability", "Water": "Water", "Objects": "Select",
                  "Decals": "Decals", "Tracks": "Tracks", "AI Zones": "AI Zones",
                  "Cinematics": "Cinematics", "Environment": "Environment", "Measure": "Measure"}

    @theme_batch()
    def build(self):
        self._escape_router: EscapeRouter = EscapeRouter(self.window, self)
        self.entry = ""
        self.variant = self.session_variant()
        set_default_variant(self.variant)
        self.root = self.create_widget(QFrame, self.window)
        self.root.hide()  # R shows this central widget; S keeps storage hidden
        self.root.setObjectName("modernShell")
        grid = QGridLayout(self.root)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)
        # Build hidden chrome under its final stable-host parent. Mounting then
        # needs no reparent/polish pass over the freshly themed controls.
        regions = (self.window.view_host.frame.regions
                   if self.window.view_host.strategy == "stable-host" else {})

        # The title bar's progress pill: the menu bar's corner widget while mounted.
        self.thumbnail_pill = self.create_widget(ProgressPill, self.root)
        self.thumbnail_pill.setObjectName("thumbnailProgress")
        self.thumbnail_pill.hide()
        self._thumbnail_progress = self.window.thumbnail_progress
        # The top chrome: the first-run banner above the context bar (Decision 15).
        self.top = self.create_widget(QWidget, regions.get("top", self.root))
        self.top.setObjectName("modernTop")
        top_layout = QVBoxLayout(self.top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(0)
        self.banner = self.create_widget(FirstRunBanner, self.top)
        self.banner.closed.connect(self._banner_closed)
        self.banner.hide()
        top_layout.addWidget(self.banner)
        self.key_hint_strip = self.create_widget(KeyHintStrip, self.window.controllers, navigation_only=True)
        self.context_bar = self.create_widget(ContextBar, self.binder, self.top)
        self._allocations.append(self.context_bar.parked)   # a window child outside the bar's tree; retired with it
        top_layout.addWidget(self.context_bar)
        self.context_bar.setObjectName("modernContextBar")
        self.context_bar.setFixedHeight(CONTEXT_BAR_HEIGHT)
        bar = self.context_bar.row
        self.context_title = QLabel("Modern", self.context_bar)
        self.context_title.setProperty("role", "title")
        self.context_message = QLabel(WELCOME, self.context_bar)
        self.context_message.setProperty("role", "muted")
        self.renderer_combo = QComboBox(self.context_bar)
        self.renderer_combo.setObjectName("modernRenderer")
        # The profile switcher (X6), on the Settings entry beside the renderer.
        self.profile_combo = QComboBox(self.context_bar)
        self.profile_combo.setObjectName("modernProfile")
        self.profile_combo.setAccessibleName("Profile")
        # Phase 5 (D10): the theme toggle beside the renderer; Legacy keeps View > Theme.
        self.theme_combo = QComboBox(self.context_bar)
        self.theme_combo.setObjectName("modernTheme")
        self.theme_combo.setAccessibleName("Theme")
        self.theme_combo.setToolTip("Theme of the Modern interface: dark or light; Legacy is never themed")
        self.retry_button = QPushButton("Retry 3D", self.context_bar)
        self.interface_toggle = InterfaceToggle(self.window, is_classic=False, parent=self.context_bar)
        # The persistent "map failed its whole-file check" indicator (RT3):
        # Modern hides the status bar that carries Legacy's.
        self.verification_button = QPushButton(VERIFICATION_INDICATOR, self.context_bar)
        self.verification_button.setObjectName("modernUnverified")
        self.verification_button.setProperty("role", "primary")
        self.verification_button.setToolTip(VERIFICATION_TOOLTIP)
        self.verification_button.hide()
        self.reset_hints_button = QPushButton("Reset hints", self.context_bar)
        # The bar's one stretch sits before its right-hand group, so Tool details is
        # always at the right end: [pages][title, message] stretch
        # [Settings buttons][interface toggle][Tool details]; hidden widgets take no room.
        stretch = next(i for i in range(bar.count()) if bar.itemAt(i).spacerItem() is not None)
        for widget in (self.context_title, self.context_message, self.verification_button):
            bar.insertWidget(stretch, widget)
            stretch += 1
        for offset, widget in enumerate((self.profile_combo, self.renderer_combo, self.theme_combo,
                                         self.retry_button, self.reset_hints_button)):
            bar.insertWidget(stretch + 1 + offset, widget)
        bar.insertWidget(bar.indexOf(self.context_bar.more), self.interface_toggle)
        self.right_panel = self.create_widget(RightPanel, self.window, self.binder, regions.get("right", self.root))
        self._allocations.append(self.right_panel.parked)   # a window child outside the panel's tree; retired with it
        self.context_bar.details_requested.connect(self._details_requested)

        self.rail = self.create_widget(QFrame, regions.get("left", self.root))
        self.rail.setObjectName("modernRail")
        self.rail.setFixedWidth(RAIL_WIDTH)
        column = QVBoxLayout(self.rail)
        column.setContentsMargins(0, 8, 0, 8)
        column.setSpacing(2)
        self.rail_group = QButtonGroup(self.rail)
        self.rail_buttons = {}
        rail_keys = {command.label: command.shortcut[0]
                     for cid, (_controller, command) in self.window.controllers.registry.commands()
                     if cid.startswith("rail.") or cid == "measure.tool"}
        for name in (*RAIL, None, "Settings"):
            if name is None:
                column.addStretch(1)
                continue
            button: RailButton = RailButton(name, rail_keys.get(name, ""), self.rail)
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            button.deferred = name not in (*self.RAIL_TOOLS, "Animation", "Settings")
            self.rail_group.addButton(button)
            self.rail_buttons[name] = button
            column.addWidget(button)
            button.setProperty("railEntry", name)
            button.clicked.connect(self._rail_clicked)

        self.viewport = self.create_widget(QFrame, self.root)
        self.viewport.setObjectName("modernViewport")
        holder = QVBoxLayout(self.viewport)
        holder.setContentsMargins(0, 0, 0, 0)
        self.bottom = self.create_widget(QWidget, regions.get("bottom", self.root))
        bottom_layout = QVBoxLayout(self.bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(0)
        self.browser = self.create_widget(AssetBrowser, self.window, self.bottom)
        self.status = self.create_widget(StatusStrip, self.bottom)
        # The status row must not absorb the collapsed browser's spare height
        # or redistribute it when the agent indicator becomes visible.
        self.status.setFixedHeight(STATUS_HEIGHT)
        bottom_layout.addWidget(self.browser)
        status_row: QHBoxLayout = QHBoxLayout()
        status_row.setContentsMargins(0, 0, 0, 0)
        status_row.setSpacing(0)
        self.agent_indicator: AgentIndicator = self.create_widget(AgentIndicator, self.window, self.bottom)
        status_row.addWidget(self.status, 1)
        status_row.addWidget(self.agent_indicator)
        apply_theme(self.agent_indicator, self.variant)
        bottom_layout.addLayout(status_row)
        self._status_message_text = ""
        self._shown_autosave_failure = ""
        self._message_timer: QTimer = QTimer(self.status)
        self._message_timer.setSingleShot(True)
        self._message_timer.setInterval(STATUS_MESSAGE_DURATION_MS)
        self._message_timer.timeout.connect(self._on_status_message_timeout)

        if not regions:
            for name, widget in self.chrome().items():
                grid.addWidget(widget, *CHROME_POSITIONS[name])
        grid.addWidget(self.viewport, 1, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(1, 1)
        self._build_overlays()
        self.hint_book = HintBook(self.window.settings)
        self.hint = self.create_widget(HintBubble, self.hint_book, self.context_bar)
        self.hint.placement = self._hint_placement
        self.browser_states = {}     # entry -> the browser's collapsed state when last left
        self._menu_sheets: dict[QMenu, str] = {}   # window menus opened since mount -> their sheet before
        self._window_menu_trees: dict[QMenu, list[QMenu]] = {}   # each menu bar menu -> it and its submenus
        self.sync_tool_presentation()
        apply_theme(self.root, self.variant)
        # Stable-host chrome leaves the storage root when mounted. Each region
        # keeps its sheet, without a second walk or a style per generated field.
        for part in (*self.chrome().values(), self.hint, self.thumbnail_pill):
            apply_theme(part, self.variant, independent=True)

    def session_variant(self):
        variant = self.window.controllers.session_controller.get("theme")
        return variant if variant in ("dark", "light") else "dark"

    def apply_variant(self, variant):
        """Re-theme every Modern root live (Decision 14): the shell's trees,
        the independent chrome sheets, the overlay groups, the hint and the
        palette; widgets built afterwards follow the default variant."""
        if variant not in ("dark", "light"):
            return False
        set_default_variant(variant)
        if variant == self.variant:
            # Built while parked under another default (a theme change made
            # from Legacy): the window is not a themed parent, so check them.
            for popup in self.themed_popups():
                if popup.property("tedThemeVariant") != variant:
                    apply_theme(popup, variant, independent=True)
            return True
        self.variant = variant
        holders = (self.right_panel, self.context_bar)
        for holder in holders:
            holder.park_hidden()          # the sheet pass skips hidden pages; they return at idle
        with theme_batch():
            for root in self.theme_roots():
                apply_theme(root, variant, independent=root is self.empty_canvas)
        for part in (*self.chrome().values(), self.hint, self.thumbnail_pill, *self.overlay_groups):
            apply_theme(part, variant, independent=True)
        for popup in self.themed_popups():
            apply_theme(popup, variant, independent=True)
        for root in self.theme_roots():
            root.update()
        if getattr(self, "_menubar_sheet", None) is not None:
            self._theme_window_chrome()
        for holder in holders:
            call_later(REATTACH_DELAY_MS, holder, holder.reattach_parked)   # after the switch's own repaint
        return True

    def reclaim_chrome(self) -> None:
        """The progress pill in the menu bar's corner, showing the current
        progress, and the bar and caption in this shell's variant (mount, and
        a rolled-back switch whose destination took the corner in bind)."""
        window = self.window
        if window.menuBar().cornerWidget(Qt.TopRightCorner) is not self.thumbnail_pill:
            window.menuBar().setCornerWidget(self.thumbnail_pill, Qt.TopRightCorner)
        self._theme_window_chrome()
        if getattr(self, "_capture_running", False):
            self.thumbnail_pill.setVisible(True)
        else:
            self._progress_changed(*window.thumbnail_progress)

    def _theme_window_chrome(self) -> None:
        """The shared menu bar and the caption in this shell's variant (item
        21); unmount restores Legacy's (_restore_window_chrome)."""
        window = self.window
        if getattr(self, "_menubar_sheet", None) is None:
            self._menubar_sheet = window.menuBar().styleSheet()
        tokens = make_tokens(self.variant)
        window.menuBar().setStyleSheet(menubar_stylesheet(tokens))
        for menu, tree in self._window_menu_trees.items():
            if menu in self._menu_sheets:
                menu.setStyleSheet(window_menu_stylesheet(tokens))
            elif any(member.isVisible() for member in tree):
                # Open across a swap or a rollback: no aboutToShow comes until it reopens.
                self._theme_window_menu(menu)
        set_title_bar_dark(window, self.variant == "dark", tokens.palette.rail, tokens.palette.text)

    def _restore_window_chrome(self) -> None:
        if getattr(self, "_menubar_sheet", None) is None:
            return
        self.window.menuBar().setStyleSheet(self._menubar_sheet)
        self._menubar_sheet = None
        for menu, sheet in self._menu_sheets.items():
            menu.setStyleSheet(sheet)
        self._menu_sheets.clear()
        set_title_bar_dark(self.window, system_dark())

    def _on_window_menu_about_to_show(self, menu: QMenu) -> None:
        """A menu bar menu, or one of its submenus (the renderer submenu also
        pops up on its own), is about to show: its tree takes the Modern sheet
        now rather than at the swap, as restyling every menu there costs the
        swap a few milliseconds for menus that are rarely opened."""
        if menu not in self._menu_sheets:
            self._theme_window_menu(menu)

    def _theme_window_menu(self, menu: QMenu) -> None:
        """Give a menu bar menu (its submenus inherit it) the Modern sheet and
        record its prior sheet so unmount can restore it."""
        self._menu_sheets[menu] = menu.styleSheet()
        menu.setStyleSheet(window_menu_stylesheet(make_tokens(self.variant)))

    def themed_popups(self):
        """Modern-themed windows the main window owns outside the shell's
        trees, when shown: the command palette and the Settings > Thumbnails
        dialog. A hidden one is left stale; its open path re-themes it."""
        return tuple(widget for widget in (getattr(self.window, "command_palette", None),
                                           getattr(self.window, "thumbnail_settings_dialog", None))
                     if widget is not None and widget.isVisible())

    def chrome(self):
        return {"top": self.top, "left": self.rail, "right": self.right_panel, "bottom": self.bottom}

    def sync_banner(self):
        """Shown until closed once (QSettings modern/bannerSeen); Reset hints clears it."""
        self.banner.setVisible(not self.window.settings.contains(BANNER_SEEN_KEY))

    def _banner_closed(self):
        self.window.settings.setValue(BANNER_SEEN_KEY, True)
        self.banner.hide()

    def prewarm(self):
        """Pay a never-shown shell's first-show costs while idle (the idle
        prebuild): style sheets, a first paint into a throwaway image (glyph and
        style caches, PySide's lazily created enums), the overlay groups' native
        windows and placement in the stable host's regions. The chrome stays
        hidden."""
        for root in self.theme_roots():
            root.ensurePolished()
        for widget in (*self.chrome().values(), *self.overlay_groups):
            size = widget.sizeHint().expandedTo(widget.minimumSize())
            if not size.isEmpty():
                widget.render(QImage(size, QImage.Format.Format_ARGB32_Premultiplied))
        for widget in self.overlay_groups:
            if widget.testAttribute(Qt.WidgetAttribute.WA_NativeWindow):
                widget.winId()   # Qt creates a native window, hidden, at its first show otherwise
        if self.window.view_host.strategy == "stable-host":
            self.window.view_host.frame.stage(self.chrome())

    def theme_roots(self) -> tuple[QWidget, ...]:
        # The empty canvas is an overlay whose geometry the viewport owns, so it carries its own sheet as an independent root.
        # Defer a stale sheet while hidden. The canvas updates it before showing.
        is_canvas_shown: bool = not self.empty_canvas.isHidden()
        has_current_canvas_theme: bool = self.empty_canvas.property("tedThemeSheet") == self.variant
        canvas_root: tuple[QWidget, ...] = (self.empty_canvas,) if is_canvas_shown or has_current_canvas_theme else ()
        return (self.root, self.top, self.context_bar, self.rail, self.right_panel, self.bottom, self.thumbnail_pill,
                *getattr(self, "overlay_groups", ()), *canvas_root,
                *([self.hint] if hasattr(self, "hint") else []),
                *self._panel_handles())

    def _panel_handles(self):
        """The stable host's panel splitter handle, sheeted on its own between
        the view and the right chrome (view_host.stage), once it is themed."""
        splitter = getattr(getattr(self.window.view_host, "frame", None), "panel_splitter", None)
        handle = splitter.handle(1) if splitter is not None and splitter.count() > 1 else None
        return (handle,) if handle is not None and handle.property("tedTheme") == "modern" else ()

    def _hint_placement(self, size: QSize | None = None) -> tuple[QPoint, int] | None:
        """The veteran hint opens inside the view's top-left corner, clear of
        the rail and the context bar and short of the camera chips, or below
        the chips when it is wider than the room beside them (item 6); None
        (under the bar) while the view is not shown."""
        view = self.window.view_host.shortcut_owner()
        if view is None or not view.isVisible():
            return None
        chips = self.camera_chips
        if not chips.isVisible():
            return view.mapToGlobal(QPoint(12, 12)), view.width() - 24
        beside = view.width() - chips.width() - 36
        if beside >= HINT_MIN_WIDTH and (size is None or size.width() <= beside):
            return view.mapToGlobal(QPoint(12, 12)), beside
        # A narrow view: below the camera chips' row instead.
        below = chips.mapTo(chips.window(), QPoint(0, chips.height())).y() - view.mapTo(view.window(), QPoint()).y()
        return view.mapToGlobal(QPoint(12, below + 8)), view.width() - 24

    def _sync_browser(self, previous: str, name: str) -> None:
        """Leaving ``previous`` remembers the browser's state there; ``name``
        gets the state it was left in, else collapsed where its tool does
        not use the browser (BROWSER_COLLAPSED)."""
        if previous == name:
            return
        self.browser_states[previous] = self.browser.collapsed
        collapsed = self.browser_states.get(name, name in BROWSER_COLLAPSED)
        if collapsed != self.browser.collapsed:
            self.browser.set_collapsed(collapsed)

    def show_entry(self, name: str) -> None:
        self._sync_browser(self.entry, name)
        self.entry = name
        self._refusal = ""
        settings = name == "Settings"
        self.renderer_combo.setVisible(settings)
        self.profile_combo.setVisible(settings)
        self.theme_combo.setVisible(settings)
        self.retry_button.setVisible(settings)
        self.reset_hints_button.setVisible(settings)
        delivered = name in self.RAIL_TOOLS
        for widget in (self.context_title, self.context_message):
            widget.setVisible(not delivered)
        self.context_bar.more.setVisible(delivered)
        if not delivered:
            self.context_bar.hide_controller()
        if delivered:
            controller_id = self._entry_controller(name)
            self.context_bar.show_controller(controller_id)
            self.right_panel.show_controller(controller_id)
            self._on_spline_changed()
            tool_name: str = self.window.controllers.objects.get("mode") if name == "Objects" else name
            self.right_panel.selection.set_details_tool(tool_name)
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
        if delivered:
            self._order_editing_focus()
        self._refresh_hint_pill()

    def _entry_controller(self, name):
        """The controller an entry's bar and Tool Details show: Height shows
        the shape controller while Ramp or Plateau is the tool."""
        from ...controllers.terrain import PATH_TOOL, SHAPE_TOOLS
        if name == "Height" and self.window.controllers.tool() == PATH_TOOL:
            return "paths"          # the Path tool (X4) has its own controller
        if name == "Height" and self.window.controllers.tool() in SHAPE_TOOLS:
            return "shape"
        return ENTRY_CONTROLLERS[name]

    def _order_editing_focus(self):
        """Lazy details pages must not strand Tab before the context bar.

        The pages are created after the permanent viewport and chrome. Qt's
        creation order otherwise puts More before the viewport and can leave
        forward traversal at the last button inside the details scroll area.
        """
        viewport = self.window.view_host.widget_3d()
        # A page that rebuilds its body for a new map (Environment) needs a new order.
        bodies = tuple(id(getattr(control, "body", control)) for control in self.right_panel.controls.values())
        identity = (viewport, self.context_bar.controller_id, self.right_panel.controller_id, bodies)
        if viewport is None or identity == getattr(self, "_focus_order_identity", None):
            return
        self._focus_order_identity = identity
        widgets = [viewport]
        for controls in (self.context_bar.controls, self.right_panel.controls):
            if controls is self.right_panel.controls:
                widgets.extend((self.context_bar.more, self.right_panel.pin_button))
            for control in controls.values():
                widgets.extend(self._focus_units(control, widgets))
        # Then the details page's command buttons, which are not settings.
        page = self.right_panel.pages.get(self.right_panel.controller_id, (None,))[0]
        if page is not None:
            widgets.extend(self._focus_units(page, widgets))
        for previous, following in zip(widgets, widgets[1:]):
            QWidget.setTabOrder(previous, following)

    def _focus_units(self, root, ordered):
        """The Tab stops under root in creation order, not yet in ordered.

        A compound widget whose focus proxy is its own child (a QTabWidget and
        its tab bar, a choice editor and its combo) is ordered in its proxy's
        place: Qt 6 moves it with its subtree, and focusing it lands on the
        proxy. Ordering the proxy alone would leave the focusable parent where
        creation put it, and Tab from the tab bar's scroll buttons would run
        into it and back to the bar instead of out of the page.
        """
        widgets = (root, *root.findChildren(QWidget))
        compounds = {}
        for widget in widgets:
            proxy = widget.focusProxy()
            if proxy is not None and widget.isAncestorOf(proxy):
                while proxy.focusProxy() is not None:
                    proxy = proxy.focusProxy()
                compounds[proxy] = widget
        seen, stops = set(ordered), []
        for widget in widgets:
            if (widget.focusProxy() is not None or not widget.focusPolicy() & Qt.FocusPolicy.TabFocus
                    or widget.window() is not self.window):
                continue
            stop = compounds.get(widget, widget)
            if stop not in seen:
                seen.add(stop)
                stops.append(stop)
        return stops

    def message_text(self):
        return self.context_message.text()

    def escape_from_tool(self) -> bool:
        is_selecting: bool = (
            self.window.controllers.tool() == "Select" and self.window.controllers.objects.get("mode") == "Select"
        )
        # A refused rail entry can still be displayed while Select owns the viewport.
        if is_selecting and not self._refusal:
            return False
        return self.activate_entry("Select")

    def activate_entry(self, name: str) -> bool:
        if name == "Animation":
            self.window.show_animation_tool()
            return True
        target = self.RAIL_TOOLS.get(name)
        if target is not None:
            if name == "Objects":
                accepted = self.window.controllers.session_controller.choose_objects()
                if accepted is False:
                    return False
                self.show_entry(name)
                if self.window.document is not None:
                    self.hint.activate(name)
                return True
            target = target(self.window.controllers) if callable(target) else target
            self._activating_rail = True
            accepted: bool
            try:
                if name == "Select":
                    accepted = self.window.controllers.objects.set("mode", "Select")
                else:
                    accepted = self.window.controllers.session_controller.set("tool", target)
            finally:
                self._activating_rail = False
            if not accepted:
                if name in FEATURE_ENTRIES:
                    self._show_unavailable(name, target)
                return False
            self.show_entry(name)
            if self.window.document is not None:
                self.hint.activate(name)
        else:
            self.show_entry(name)
        return True

    def show_tool_page(self, page):
        """Show a Tool Details page with no rail entry (the replay events)."""
        if page not in DETAIL_PAGES:
            return False
        self.right_panel.focus_details(page)
        return True

    def _show_unavailable(self, name: str, tool: str) -> None:
        """A refused feature entry says why in the bar (land maps only, or the
        tool's reason) instead of leaving the previous tool's bar up."""
        from ...controllers.features import LAND_ONLY
        session = self.window.controllers.session_controller
        doc = session.map_document
        if doc is None:
            reason = "Open a map"
        elif getattr(doc, "kind", "unknown") != "land":
            reason = LAND_ONLY
        else:
            choice = next((c for c in session.choices("tool") if c.value == tool), None)
            reason = choice.reason if choice is not None and choice.reason else f"{name} is unavailable"
        self.show_entry("")
        self.entry = name
        self.context_title.setText(name)
        self.context_message.setText(reason)
        button = self.rail_buttons.get(name)
        if button is not None:
            button.setChecked(True)
        self._refusal = reason
        self._refresh_hint_pill()

    def sync_tool_presentation(self) -> None:
        tool: str | None = self.window.controllers.tool()
        from ...controllers.terrain import HEIGHT_TOOLS, SHAPE_TOOLS
        is_select_mode: bool = tool == "Select" and self.window.controllers.objects.get("mode") == "Select"
        name: str = ("Select" if is_select_mode else
                     "Height" if tool in (*HEIGHT_TOOLS, *SHAPE_TOOLS) else "Texture" if tool == "Paint texture" else
                     "Passability" if tool == "Paint passability" else "Water" if tool == "Water" else
                     "Objects" if tool in ("Select", "Place") else
                     tool if tool in (*FEATURE_ENTRIES, "Cinematics", "Environment", "Measure") else "")
        self.show_entry(name)

    def _build_overlays(self) -> None:
        hub, host = self.window.controllers, self.window.view_host
        # The camera chips carry the one Layers drop-down: no grid of layer
        # chips covers the view.
        self.camera_chips = self.create_widget(CameraChips, hub, renderer=host.widget_3d)
        self.layer_menu = self.camera_chips.layer_menu
        self.minimap = self.create_widget(Minimap, hub, host)
        self.toasts = self.create_widget(ToastHost)
        self.hint_pill: HintPill = self.create_widget(HintPill)
        self.overlays = ViewportOverlays(host, self)
        self._refusal: str = ""
        self.empty_canvas = self.create_widget(EmptyCanvas, hub, self.window.command_dispatcher)
        self.overlay_groups = (self.camera_chips, self.key_hint_strip, self.minimap, self.toasts, self.hint_pill)
        anchors: tuple[str, ...] = ("top-right", "bottom-left", "bottom-right", "top-center", "bottom-center")
        for widget, anchor in zip(self.overlay_groups, anchors):
            self.overlays.add(widget, anchor)
            apply_theme(widget)
        self.overlays.add(self.empty_canvas, "center")
        apply_theme(self.empty_canvas, independent=True)
        self.overlays.set_active(False)

    def _is_draft_pending(self) -> bool:
        hub: Controllers = self.window.controllers
        return bool(hub.shape.pending() or hub.paths.pending or hub.objects.spline.pending()
                    or hub.objects.density.field_pending() or hub.tracks.pending.active)

    def _refresh_hint_pill(self) -> None:
        if not self.overlays.active:
            return
        if self.window.session.map_document is None and not self._refusal:
            self.hint_pill.hide()
            return
        hub: Controllers = self.window.controllers
        chosen_type: TemplateChoice | None = hub.objects.get("placement_type")
        self.hint_pill.show_state(describe_hint(
            tool=view_tool(hub) or "",
            objects_mode=hub.objects.get("mode"),
            chosen_type=chosen_type.name if chosen_type is not None else "",
            is_draft_pending=self._is_draft_pending(),
            refusal=self._refusal,
            scatter_shape=hub.objects.get(SCATTER_SHAPE_SETTING),
            zone_mode=hub.zones.get(ZONE_MODE_SETTING),
        ))

    def _on_hint_pill_done_clicked(self) -> None:
        self.escape_from_tool()

    def _find_active_viewport_input(self) -> "ViewportInput":
        if self.window.view_host.three_d_active():
            view: D3DTerrainView | Terrain3DView | None = self.window.terrain_view
            viewport_input: ViewportInput | None = view.input if view is not None else None
        else:
            viewport_input = self.window.view.object_input
        assert viewport_input is not None, "Hint pill draft mode needs a viewport input"
        return viewport_input

    def _on_hint_pill_apply_clicked(self) -> None:
        viewport_input: ViewportInput = self._find_active_viewport_input()
        viewport_input.gesture_key(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Enter, Qt.KeyboardModifier.NoModifier))

    def _on_hint_pill_cancel_clicked(self) -> None:
        viewport_input: ViewportInput = self._find_active_viewport_input()
        viewport_input.handle_escape(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))

    def _on_objects_changed(self, name: str) -> None:
        if name == "mode" and self._refusal:
            self.sync_tool_presentation()
        elif name in ("mode", "placement_type", SCATTER_SHAPE_SETTING):
            self._refresh_hint_pill()

    def _on_zones_changed(self, name: str) -> None:
        if name == ZONE_MODE_SETTING:
            self._refresh_hint_pill()

    def _on_brush_changed(self, name: str) -> None:
        # Mask and fill mode can change before there is a polygon preview.
        if name in ("mask_draw", "mode"):
            self._refresh_hint_pill()

    def _bind_prefab_panel(self, panel):
        self.binder.bind(panel, "prefabs.prefab")
        panel.bind_commands(self.binder)

    def _refresh_overlays(self, *_: object) -> None:
        self._order_editing_focus()
        has_document: bool = self.window.session.map_document is not None
        show_map_overlays: bool = self.overlays.active and has_document
        for widget in (self.camera_chips, self.key_hint_strip):
            widget.refresh()
        self.camera_chips.setVisible(show_map_overlays)
        self.minimap.setVisible(show_map_overlays)
        self.empty_canvas.refresh(self.variant)
        self.overlays.layout()

    def bind(self) -> None:
        if self.resume_parked():
            self._sync_sequence_editors()
            self.sync_tool_presentation()
            if self.right_panel.objects_details is not None:
                self.right_panel.objects_details.sync()
            self._on_objects_mode_changed("mode")
            self._session_changed("renderer")
            self._selection_readout(self.window.session.selection)
            self._clear_cursor_readout()
            # Warnings and measurements belong to the map they were raised on; drop them if Legacy opened another.
            if self._parked_map_generation != self.window._map_generation:
                self.status.set_warning("", "")
                self._shown_autosave_failure = ""
                self.show_measure_readout("")
            self._object_readout()
            self._sync_pending_tool_readouts()
            self.sync_autosave_warning()
            self._sync_cached_statistics()
            current_message: str = self.window.statusBar().currentMessage()
            if current_message != self._status_message_text:
                self._on_status_bar_message_changed(current_message)
            return
        self.ever_bound = True
        window, binder, links = self.window, self.binder, self.links
        binder.bind(self.renderer_combo, "session.renderer")
        binder.bind(self.profile_combo, "profiles.active")
        binder.bind(self.theme_combo, "session.theme")
        binder.register_editor("session.modifiers", self.status)   # the strip's modifiers segment (D16)
        binder.bind_command(self.retry_button, "renderer.retry_3d")
        binder.bind_command(self.reset_hints_button, "hints.reset")
        for menu in (action.menu() for action in window.menuBar().actions()):
            if menu is None:
                continue
            self._window_menu_trees[menu] = [menu, *menu.findChildren(QMenu)]
            for member in self._window_menu_trees[menu]:
                links.connect(member.aboutToShow, partial(self._on_window_menu_about_to_show, menu))
        # The Prefabs chip's panel (X5) is built on first use and bound then.
        self.browser.prefab_binding = self._bind_prefab_panel
        if self.browser.prefab_panel is not None:
            self._bind_prefab_panel(self.browser.prefab_panel)
        links.connect(self.verification_button.clicked, window.request_replay)
        links.connect(self.right_panel.selection.open_details.clicked, self._on_selection_details_clicked)
        links.connect(window.statusBar().messageChanged, self._on_status_bar_message_changed)
        links.connect(window.controllers.session_controller.changed, self._session_changed)
        links.connect(self.hint_pill.done_clicked, self._on_hint_pill_done_clicked)
        links.connect(self.hint_pill.apply_clicked, self._on_hint_pill_apply_clicked)
        links.connect(self.hint_pill.cancel_clicked, self._on_hint_pill_cancel_clicked)
        hub: Controllers = window.controllers
        for signal in (hub.shape.preview_changed, hub.paths.preview_changed, hub.measure.points_changed,
                       hub.objects.spline_changed, hub.objects.scatter_changed, hub.tracks.pending_changed):
            links.connect(signal, self._refresh_hint_pill)
        for brush in (hub.height, hub.texture, hub.passability):
            links.connect(brush.changed, self._on_brush_changed)
        links.connect(window.session.selection_changed, self._selection_readout)
        for controller in window.controllers.all():
            links.connect(controller.status, self._on_controller_status_reported)
            links.connect(controller.status, self.toasts.show_status)
        links.connect(window.thumbnail_manager.status, self._on_controller_status_reported)
        for controller in (window.controllers.view, window.controllers.camera, window.controllers.session_controller):
            links.connect(controller.changed, self._refresh_overlays)
            links.connect(controller.availability_changed, self._refresh_overlays)
        links.connect(window.view_host.viewport_changed, self._refresh_overlays)
        links.connect(window.session.document_replaced, self._on_document_replaced)
        links.connect(self.toasts.changed, self.overlays.layout)
        links.connect(window.controllers.objects.readout_changed, self._object_readout)
        links.connect(window.controllers.objects.hidden_changed, self._object_readout)
        links.connect(window.controllers.objects.spline_changed, self._on_spline_changed)
        links.connect(self.right_panel.tabs.currentChanged, self._on_spline_changed)
        # Clear a refusal and sync the entry before the mode handler updates Tool Details.
        links.connect(hub.objects.changed, self._on_objects_changed)
        links.connect(hub.objects.changed, self._on_objects_mode_changed)
        links.connect(hub.zones.changed, self._on_zones_changed)
        for command_id in OBJECTS_COMMAND_IDS:
            links.connect(window.command_actions[command_id].triggered, self._on_objects_action_triggered)
        links.connect(window.budget_changed, self._budget_readout)
        links.connect(window.thumbnail_manager.progress, self._progress_changed)
        links.connect(window.controllers.cinematics.capture_progress, self._capture_progress)
        self._object_readout()
        self._sync_pending_tool_readouts()
        self.sync_autosave_warning()
        self._sync_cached_statistics()
        self.minimap.bind()
        self.sync_tool_presentation()
        self._on_objects_mode_changed("mode")
        self._refresh_overlays()
        self._session_changed("renderer")
        self._session_changed("modifiers")
        self._selection_readout(window.session.selection)

    def _sync_sequence_editors(self) -> None:
        # Parked widgets block selection signals, including the cinematic track selector.
        if not self.needs_refresh("records", "document.cinematic", "document.replay", "playback"):
            return
        for family, key in (("cinematics", "cinematics.keys"), ("events", "events.entries")):
            page: tuple[QWidget, dict[str, QWidget]] | None = self.right_panel.pages.get(family)
            if page is not None:
                editor: CinematicsEditor | EventsEditor = page[1][key]
                editor.resume_from_session()

    def _sync_cached_statistics(self) -> None:
        budget: Budget | None = self.window.budget()
        if budget is None or self.window.document is None:
            self._budget_readout("", "")
        else:
            self._budget_readout(budget.text, budget.tooltip)
        self.status.set_segment("render", self.window.render_status.text())

    def _details_requested(self, key: str) -> None:
        controller_id: str = self.context_bar.controller_id
        if key == HEIGHT_OPERATION_KEY:
            controller_id = key.partition(".")[0]
        self.right_panel.focus_details(controller_id, key, current_mode_only=True)

    def _on_selection_details_clicked(self) -> None:
        self._details_requested("")

    def _on_objects_action_triggered(self, _checked: bool) -> None:
        # The command has already selected the tool. An explicit Objects action opens its controls.
        if self.entry == "Objects" or self.window.controllers.tool() not in ("Select", "Place"):
            return
        self.show_entry("Objects")
        if self.window.document is not None:
            self.hint.activate("Objects")

    def _on_objects_mode_changed(self, name: str) -> None:
        if name != "mode" or self.entry not in ("Select", "Objects"):
            return
        mode: str = self.window.controllers.objects.get("mode")
        entry: str = "Select" if mode == "Select" else "Objects"
        if self.entry != entry and not getattr(self, "_activating_rail", False):
            self.show_entry(entry)
        if self.entry != "Objects":
            return
        self.right_panel.selection.set_details_tool(mode)
        if mode != "Scatter":
            return
        if self.right_panel.pinned:
            return
        self.right_panel.show_controller("objects")
        self.right_panel.tabs.setCurrentWidget(self.right_panel.details)
        self.right_panel.scroll.verticalScrollBar().setValue(0)

    def _rail_clicked(self, _checked=False):
        self.activate_entry(self.sender().property("railEntry"))

    def _on_controller_status_reported(self, level: str, text: str) -> None:
        if not text:
            return
        if level in ("warning", "error"):
            self.status.set_warning(level, text)
            # The shared status bar may already have forwarded this report without severity.
            if self.status.segment("message") == text:
                self._on_status_message_timeout()
        elif level == "info":
            self._on_status_bar_message_changed(text)

    def _on_status_bar_message_changed(self, text: str) -> None:
        self._status_message_text = text
        is_already_shown: bool = text in (self.window.controllers.objects.ruler_text(),
                                         self.status.segment("warning"), self.status.segment("track"),
                                         self.status.segment("spline"))
        if text.startswith("Spline: "):
            is_already_shown |= text.removeprefix("Spline: ") == self.right_panel.visible_spline_summary()
        is_internal_notice: bool = (text in INTERNAL_STATUS_NOTICES
                                    or SWAP_TIMING_NOTICE_PATTERN.fullmatch(text) is not None)
        message: str = "" if is_already_shown or is_internal_notice else text
        self.status.set_segment("message", message)
        self._message_timer.stop()
        if message:
            self._message_timer.start()

    def _on_status_message_timeout(self) -> None:
        self._message_timer.stop()
        self.status.set_segment("message", "")

    def _on_document_replaced(self, kind: str, document: MapDocument | None) -> None:
        if kind != "map":
            return
        if self._refusal:
            self.sync_tool_presentation()
        else:
            self._refresh_hint_pill()
        self._clear_cursor_readout()
        self.show_measure_readout("")
        self.show_track_progress("")
        self._budget_readout("", "")
        self.status.set_warning("", "")
        if document is None:
            self.hint.close_hint()
        self._refresh_overlays()

    def clear_warning(self, *diagnostic_prefixes: str) -> None:
        if self.status.segment("warning").startswith(diagnostic_prefixes):
            self.status.set_warning("", "")

    def sync_autosave_warning(self) -> None:
        failure: str = self.window.autosave_failure
        if failure == self._shown_autosave_failure:
            return
        if failure:
            self.status.set_warning("warning", failure)
        elif self.status.segment("warning") == self._shown_autosave_failure:
            self.status.set_warning("", "")
        self._shown_autosave_failure = failure

    def _clear_cursor_readout(self) -> None:
        self.status.set_segment("cursor", "")
        self.status.set_segment("cursor_details", "")

    def show_cursor_readout(self, x: float, y: float, details: str) -> None:
        self.status.set_segment("cursor", f"X {x:.1f}   Y {y:.1f}")
        self.status.set_segment("cursor_details", details)

    def show_measure_readout(self, text: str) -> None:
        self.status.set_segment("measure", text)

    def show_track_progress(self, text: str) -> None:
        self.status.set_segment("track", text)

    def _sync_pending_tool_readouts(self) -> None:
        self.show_track_progress(self.window.format_track_placement_progress())
        self._on_spline_changed()

    def _on_spline_changed(self, *_: object) -> None:
        spline: SplineTool = self.window.controllers.objects.spline
        # The viewport owns the live drag. Publish the finished preview to the chrome on release.
        if spline.dragging is not None:
            return
        summary: str = spline.status_text()
        details: ObjectsDetails | None = self.right_panel.objects_details
        if details is not None and self.right_panel.controller_id == "objects":
            details.set_spline_summary(summary)
        self.status.set_segment("spline", "" if summary and self.right_panel.visible_spline_summary() else summary)

    def _selection_readout(self, ids: tuple[int, ...]) -> None:
        self.status.set_segment("selection", f"{len(ids)} selected" if ids else "")

    def _object_readout(self, *_: object) -> None:
        c = self.window.controllers.objects
        self.status.set_segment("hover", c.hover_text(c.hovered_id))
        ruler_text: str = c.ruler_text()
        self.context_bar.set_ruler_readout(ruler_text)
        self.status.set_segment("ruler", ruler_text)

    def _budget_readout(self, text: str, tooltip: str) -> None:
        self.status.set_segment("budget", text)
        self.status.set_segment_tooltip("budget", tooltip)

    def _progress_changed(self, done: int, total: int) -> None:
        self._thumbnail_progress = done, total
        is_running: bool = total > 0 and done < total
        text: str = f"Thumbnails {done} / {total}"
        self.status.set_segment("progress", text if is_running else "")
        if getattr(self, "_capture_running", False):
            return   # the capture owns the pill until it finishes
        self.thumbnail_pill.set_progress(text, done / total if total > 0 else None)
        self.thumbnail_pill.setVisible(is_running)

    def _capture_progress(self, done: int, total: int) -> None:
        """The title-bar pill reads "Capturing n/N" while a capture runs
        (Decision 8); the thumbnail readout returns once it finishes."""
        self._capture_running = total > 0
        text: str = f"Capturing {done}/{total}"
        self.status.set_segment("capture", text if self._capture_running else "")
        if self._capture_running:
            self.thumbnail_pill.set_progress(text, done / total)
            self.thumbnail_pill.setVisible(True)
        else:
            self._progress_changed(*getattr(self, "_thumbnail_progress", (0, 0)))

    def _session_changed(self, name: str) -> None:
        if name == "renderer":
            self.status.set_segment("renderer", self.window.controllers.session_controller.get("renderer"))
        elif name == "modifiers":
            self.status.set_segment("modifiers", self.window.controllers.session_controller.get("modifiers"))
        elif name == "tool":
            self.sync_tool_presentation()
            self._on_objects_mode_changed("mode")
            self.show_measure_readout(self.window.controllers.measure.text()
                                      if self.window.controllers.tool() == "Measure" else "")
            should_show_hint: bool = self.window.document is not None and self.entry in self.RAIL_TOOLS
            if should_show_hint and not getattr(self, "_activating_rail", False):
                self.hint.activate(self.entry)

    def mount(self) -> None:
        self.apply_variant(self.session_variant())   # the theme may have changed while parked (Decision 14)
        self.interface_toggle.set_checked(True)      # it showed off when it asked for Legacy
        for holder in (self.right_panel, self.context_bar):
            # Pages parked by a switch made just before a swap to Legacy come
            # back now, not on their next show (a no-op when none are parked).
            call_later(REATTACH_DELAY_MS, holder, holder.reattach_parked)
        self.context_bar.show()      # a child of the top chrome now (the banner sits above it), shown like bottom's
        self.sync_banner()
        # The preview dialog is created when a card is first previewed, not
        # here. park() hides owned widgets individually, including these children of
        # bottom. Showing only the chrome parent leaves 220 px missing on resume.
        self.browser.show()
        self.status.show()
        if self.window._agent_connected:
            self.agent_indicator.refresh()
        window = self.window
        if not hasattr(self, "_previous_minimum"):
            self._previous_minimum = window.minimumSize()
            self._previous_status_hidden = window.statusBar().isHidden()
        window.setMinimumSize(modern_minimum(window))
        window.statusBar().hide()
        self.reclaim_chrome()
        self.show_verification(window.verification_failed)
        self.overlays.set_active(True)
        # Activating the overlay host shows each group before its state is restored.
        self._refresh_hint_pill()
        self._refresh_overlays()
        if window.view_host.strategy == "reparenting":
            self.root.show()
        else:
            self.root.hide()  # S shows only chrome mounted in ShellFrame
        # Reuse one router when the interface switch remounts a parked Modern shell.
        app: QApplication = QApplication.instance()
        app.installEventFilter(self._escape_router)

    def show_verification(self, failed: bool) -> None:
        """The window's verification state changed (or this shell mounted)."""
        if failed == self.verification_button.isHidden():
            self.verification_button.setVisible(failed)
            self.context_bar.schedule_overflow()

    def unmount(self) -> None:
        # The interface switch parks Modern, so Legacy cannot rely on the router being destroyed.
        app: QApplication = QApplication.instance()
        app.removeEventFilter(self._escape_router)
        # Trees built while this shell is parked (the palette opened from
        # Legacy) take the session's variant, so they match when it returns.
        set_default_variant(self.session_variant())
        self.thumbnail_pill.hide()
        # Legacy may already have set its profile combo there (bind runs first).
        if self.window.menuBar().cornerWidget(Qt.TopRightCorner) is self.thumbnail_pill:
            self.window.menuBar().setCornerWidget(None, Qt.TopRightCorner)
        self.thumbnail_pill.setParent(self.root)
        self._restore_window_chrome()
        self.browser.delete_preview()
        self.status.close_statistics()
        from ..object_editors import ObjectPropertiesEditor
        for editor in self.right_panel.findChildren(ObjectPropertiesEditor):
            editor.invalidate_drafts()
        self.overlays.set_active(False)
        self.hint.close_hint()
        window = self.window
        if hasattr(self, "_previous_minimum"):
            window.setMinimumSize(self._previous_minimum)
            window.statusBar().setVisible(not self._previous_status_hidden)
            del self._previous_minimum

    def park(self) -> None:
        if not self._parked:
            self._parked_map_generation: int = self.window._map_generation
        self.overlays.set_active(False)
        self.hint.close_hint()
        super().park()

    def unbind(self):
        if hasattr(self, "browser"):
            self.browser.release()
        if hasattr(self, "minimap"):
            self.minimap.unbind()
            self.overlays.release()
        super().unbind()

    def save_layout(self):
        return QByteArray(json.dumps({"version": 1, "entry": self.entry,
            "details": self.right_panel.controller_id, "pinned": self.right_panel.pinned,
            "tab": self.right_panel.tabs.currentIndex(),
            "tab_name": self.right_panel.tabs.currentWidget().objectName(),
            "panel_width": self.right_panel.width(),
            "browser_collapsed": self.browser.collapsed,
            "browser_states": {**self.browser_states, self.entry: self.browser.collapsed}}).encode("utf-8"))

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
        details = layout.get("details", "")
        pinned = layout.get("pinned", False)
        tab = layout.get("tab", 0)
        if layout.get("tab_name") == CONSOLE_TAB and self.right_panel.console is None:
            tab = 0     # the Console tab is added at first use (M12): a layout saved on it opens on the first tab
        width = layout.get("panel_width", 296)
        if (details not in ("", *CONTROLLER_ENTRIES, *DETAIL_PAGES) or type(pinned) is not bool
                or type(tab) is not int or tab not in range(self.right_panel.tabs.count())
                or type(width) is not int or not 200 <= width <= 800):
            return False
        collapsed = layout.get("browser_collapsed", False)
        states = layout.get("browser_states", {})
        if type(collapsed) is not bool or not isinstance(states, dict) or not all(
                isinstance(key, str) and type(value) is bool for key, value in states.items()):
            return False
        # "browser_collapsed" is the saved entry's state; the shown entry
        # takes its own (show_entry keeps them per entry from here on).
        self.browser_states = {key: value for key, value in states.items() if key in ("", "Settings", *RAIL)}
        self.browser_states[entry] = collapsed
        self.browser.set_collapsed(self.browser_states.get(self.entry, self.entry in BROWSER_COLLAPSED))
        self.right_panel.pin(False)
        if details:
            self.right_panel.show_controller(details)
        self.right_panel.pin(pinned)
        # A tab is restored by its object name when it has one (tabs added
        # later keep their place); older layouts carry the index alone.
        tabs = self.right_panel.tabs
        name = layout.get("tab_name")
        named = next((i for i in range(tabs.count()) if name and tabs.widget(i).objectName() == name), None)
        tabs.setCurrentIndex(tab if named is None else named)
        splitter = getattr(self.window.view_host.frame, "panel_splitter", None)
        if splitter is not None:
            splitter.setSizes([max(1, splitter.width()-width), width])
        # Select and the Objects page share the Select tool; a layout saved on the page reopens there.
        is_saved_objects_page: bool = entry == "Objects" and self.window.controllers.tool() in ("Select", "Place")
        if entry == "Settings" or is_saved_objects_page:
            self.show_entry(entry)
        else:
            self.sync_tool_presentation()
        return True

    def wants_3d(self):
        return True

    def focus_pending(self, widget):
        for controller_id, (page, _controls, _rows) in self.context_bar.pages.items():   # shown or parked
            if page.isAncestorOf(widget):
                self.show_entry(CONTROLLER_ENTRIES[controller_id])
                self.context_bar.reveal_editor(widget)
                break
        else:
            self.right_panel.reveal_editor(widget)
        super().focus_pending(widget)

    def reachable(self):
        # Lazy pages expose their schema entries before allocating the editors.
        registry = self.window.controllers.registry
        tools = {ENTRY_CONTROLLERS[name] for name in self.RAIL_TOOLS} | set(DETAIL_PAGES) | set(SUB_CONTROLLERS)
        settings = {key for key, (controller, _setting) in registry.settings()
                    if controller.id in tools or layer_setting(key)}
        settings.difference_update(SCATTER_LEGACY_ROWS)
        # Settings another controller owns, on a tool's context bar (the live mirror).
        settings |= {key for tool in tools for key in shared_detail_keys(tool)}
        commands = {key for tool in tools for key in tool_commands(registry, tool)}
        commands |= {key for setting in settings for key in SETTING_COMMANDS.get(setting, ())}
        # The Prefabs chip's panel, built on first use, like a lazy page.
        from ..prefab_panel import BUTTONS
        commands |= {"prefabs.prefab", *(command_id for command_id, _text in BUTTONS)}
        # The rail is Modern's tool selector.
        return super().reachable() | settings | commands | {"session.tool"}

    def deferred(self) -> dict[str, str]:
        """Schema entries that still require switching to Legacy (§8.2)."""
        registry: Registry = self.window.controllers.registry
        keys: list[str] = [key for key, _ in registry.settings()] + [key for key, _ in registry.commands()]
        # Modern uses map-unit ring radii and separate preset and saved palette selectors.
        covered: set[str] = self.reachable() | SCATTER_LEGACY_ROWS
        return {key: DEFERRED_REASON for key in keys if key not in covered}
