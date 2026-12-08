"""Variant S: a permanent ShellFrame is the central widget; its centre (the
window's tabs, with both views) never changes parent. Shells only place chrome
in the frame's top, left, right and bottom regions."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING
import shiboken6

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPoint, QRect, Qt, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QApplication, QFrame, QGridLayout, QHBoxLayout, QLabel, QSplitter, QTabBar, QVBoxLayout, QWidget,
)

from .theme.tokens import Tokens, tokens

if TYPE_CHECKING:
    from .shells import Shell

REGIONS = {"top": (0, 0, 1, 3), "left": (1, 0, 1, 1), "right": (1, 2, 1, 1), "bottom": (2, 0, 1, 3)}
# Logical workspace ids (the recorded test results LC-D13): callers name a workspace,
# never a tab index. The tab order is 3D View first, 2D Map second; Modern
# hides the tab bar; Legacy LF-D3 also hides it and offers View choices.
WORKSPACE_3D = "3d"
WORKSPACE_2D = "2d"
WORKSPACE_ORDER = (WORKSPACE_3D, WORKSPACE_2D)
WORKSPACE_TITLES = {WORKSPACE_3D: "3D View", WORKSPACE_2D: "2D Map"}
BOTTOM_OVERLAY_GAP_PX = 8
MAP_LOAD_SCRIM = "rgba(0, 0, 0, 128)"
MAP_LOAD_NATIVE_SCRIM = "#252525"
MAP_LOAD_INPUT_EVENTS = frozenset({
    QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
    QEvent.Type.MouseButtonDblClick, QEvent.Type.MouseMove, QEvent.Type.Wheel,
    QEvent.Type.ContextMenu, QEvent.Type.KeyPress, QEvent.Type.KeyRelease,
    QEvent.Type.ShortcutOverride,
})


def index_of(workspace: str) -> int:
    """The tab index of ``workspace`` in the view host's tabs."""
    return WORKSPACE_ORDER.index(workspace)


def workspace_at(index: int) -> str | None:
    """The workspace shown by tab ``index``; None for no tab (-1)."""
    return WORKSPACE_ORDER[index] if 0 <= index < len(WORKSPACE_ORDER) else None


def native_overlays_available():
    # Qt's headless plugins cannot host HWND siblings. In particular, marking
    # their fake children native corrupts teardown of floating QDockWidgets.
    # Real display platforms retain the native stack/page/group relationship.
    app = QApplication.instance()
    return app is not None and QApplication.platformName() not in ("offscreen", "minimal")


def _native_overlay(widget):
    if native_overlays_available():
        widget.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)


def _replace_tab(tabs, widget):
    index = index_of(WORKSPACE_3D)
    old = tabs.widget(index)
    blocked = tabs.blockSignals(True)
    tabs.removeTab(index)
    tabs.insertTab(index, widget, WORKSPACE_TITLES[WORKSPACE_3D])
    tabs.setCurrentIndex(index)
    tabs.blockSignals(blocked)
    return old


class ShellFrame(QWidget):
    def __init__(self, centre, parent=None):
        super().__init__(parent)
        self.setObjectName("shellFrame")
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)
        self.regions = {}
        for name, position in REGIONS.items():
            region = QWidget(self)
            region.setObjectName(f"shellRegion_{name}")
            layout = QHBoxLayout(region) if name in ("top", "bottom") else QVBoxLayout(region)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
            region.hide()
            if name != "right":
                grid.addWidget(region, *position)
            self.regions[name] = region
        self.panel_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.panel_splitter.setObjectName("workspacePanelSplitter")
        self.panel_splitter.setChildrenCollapsible(False)
        self.panel_splitter.addWidget(centre)
        self.panel_splitter.addWidget(self.regions["right"])
        self.panel_splitter.setStretchFactor(0, 1)
        self.panel_splitter.setStretchFactor(1, 0)
        self.panel_splitter.setSizes([1000, 296])
        self._panel_width = 296
        self.panel_splitter.splitterMoved.connect(self._panel_resized)
        grid.addWidget(self.panel_splitter, 1, 1, 1, 2)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(1, 1)
        self.centre = centre

    def _panel_resized(self, *_):
        if self.regions["right"].isVisible():
            self._panel_width = self.panel_splitter.sizes()[1]

    def stage(self, chrome):
        """Add hidden chrome to its regions and theme the panel handle: the
        first placement's one-time work, which the idle prebuild does early."""
        for name, widget in chrome.items():
            layout = self.regions[name].layout()
            if layout.indexOf(widget) < 0:
                layout.addWidget(widget)
        if "right" in chrome:
            handle = self.panel_splitter.handle(1)
            if handle.property("tedTheme") != "modern":
                from .theme import apply_theme
                apply_theme(handle)

    def place(self, chrome):
        grid = self.layout()
        grid.setEnabled(False)
        try:
            self.stage(chrome)
            for name, widget in chrome.items():
                widget.show()
                self.regions[name].show()
            if "right" in chrome:
                width = self.panel_splitter.width()
                self.panel_splitter.setSizes([max(1, width-self._panel_width), self._panel_width])
        finally:
            grid.setEnabled(True)
            # The switch owns the final outer activation. An intermediate
            # centre size can allocate another native GL framebuffer here.
            if self.window().layout().isEnabled():
                grid.activate()

    def take(self, name, widget):
        region = self.regions[name]
        # Keep parked chrome in its region: no reparent/polish on a round trip.
        region.hide()
        if name == "right":
            # Qt otherwise retains the visible pane's cached constraints until
            # LayoutRequest. Rollback restores Legacy dock widths before that
            # event, so invalidate them now rather than clamp its saved state.
            self.panel_splitter.refresh()


class ViewportPage(QWidget):
    """Stable shortcut boundary containing only the current render child."""

    def __init__(self):
        super().__init__()
        self.setObjectName("viewportPage")
        _native_overlay(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.render_widget = None

    def set_render_widget(self, widget):
        old = self.render_widget
        if old is widget:
            return old
        if old is not None:
            self.layout().removeWidget(old)
            old.hide()
            old.setParent(None)
        self.render_widget = widget
        if widget is not None:
            self.layout().addWidget(widget)
            widget.show()
        return old

    def text(self):
        return self.render_widget.text() if hasattr(self.render_widget, "text") else ""


class MapLoadOverlay(QFrame):
    """A full-viewport scrim that swallows map input while a newly opened map loads."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("mapLoadOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_NoMousePropagation)
        _native_overlay(self)
        self.hide()
        self.message = QFrame(self)
        self.message.setObjectName("mapLoadMessage")
        labels: QVBoxLayout = QVBoxLayout(self.message)
        self.title = QLabel("Loading map…", self.message)
        self.progress = QLabel(self.message)
        self.progress.setObjectName("mapLoadProgress")
        for label in (self.title, self.progress):
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            labels.addWidget(label)
        layout: QVBoxLayout = QVBoxLayout(self)
        layout.addWidget(self.message, alignment=Qt.AlignmentFlag.AlignCenter)

    def set_theme(self, variant: str | None) -> None:
        theme: Tokens | None = tokens(variant) if variant is not None else None
        palette: QPalette = self.palette()
        surface: str = theme.palette.surface if theme else palette.window().color().name()
        text: str = theme.palette.text if theme else palette.windowText().color().name()
        muted: str = theme.palette.text_muted if theme else text
        # A child HWND has an opaque background on Windows. Use a dim fill
        # there so the scrim can cover D3D9 through the native overlay stack.
        scrim: str = MAP_LOAD_NATIVE_SCRIM if native_overlays_available() else MAP_LOAD_SCRIM
        style: str = (f"#mapLoadOverlay {{ background-color: {scrim}; }}"
                      f"#mapLoadMessage {{ background-color: {surface}; }}"
                      f"#mapLoadMessage QLabel {{ color: {text}; }}"
                      f"#mapLoadProgress {{ color: {muted}; }}")
        if self.styleSheet() != style:
            self.setStyleSheet(style)

    def set_input_blocked(self, blocked: bool) -> None:
        # The application filter runs before the renderers' own input filters.
        app: QCoreApplication = QApplication.instance()
        if blocked:
            app.installEventFilter(self)
        else:
            app.removeEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() not in MAP_LOAD_INPUT_EVENTS or not isinstance(watched, QWidget):
            return False
        if self.parentWidget().isAncestorOf(watched):
            event.accept()
            return True
        return False


class ViewHost(QObject):
    strategy = "stable-host"
    camera_changed = Signal(object)
    viewport_changed = Signal()
    viewport_presented = Signal()

    def __init__(self, window, tabs):
        super().__init__(window)
        self.window, self.tabs = window, tabs
        self.frame = ShellFrame(tabs)
        self._legacy_workspace = workspace_at(tabs.currentIndex())
        self._viewport_stack = tabs.widget(0).parentWidget()
        _native_overlay(self._viewport_stack)
        # Never restyled by Legacy Classic: the 2D view, the native viewport
        # page and the 3D render widget (no repolish of the D3D9 HWND, §5.1).
        from .classic.style import mark_exempt
        mark_exempt(self._viewport_stack)
        self._camera_source = None
        self._page = ViewportPage()
        self._page.installEventFilter(self)
        initial = tabs.widget(index_of(WORKSPACE_3D))
        workspace = workspace_at(tabs.currentIndex())
        _replace_tab(tabs, self._page)
        self._page.set_render_widget(initial)
        self._watch_size(initial)
        self._connect_camera(initial)
        tabs.currentChanged.connect(lambda *_: self.viewport_changed.emit())
        tabs.setCurrentIndex(index_of(workspace))
        self._held_layout = None
        window.setCentralWidget(self.frame)
        self.map_load_overlay = MapLoadOverlay(self._viewport_stack)
        self._viewport_stack.installEventFilter(self)
        self.viewport_changed.connect(self._on_view_host_viewport_changed)
        if native_overlays_available():
            self.map_load_overlay.winId()   # Create the hidden HWND before the first open.

    def show_map_load_overlay(self, progress: str, variant: str | None) -> None:
        self.map_load_overlay.set_theme(variant)
        self.map_load_overlay.progress.setText(progress)
        self.map_load_overlay.setGeometry(self._viewport_stack.contentsRect())
        self.map_load_overlay.show()
        self.raise_map_load_overlay()
        self.map_load_overlay.set_input_blocked(True)

    def hide_map_load_overlay(self) -> None:
        if not self.map_load_overlay.isHidden():
            self.map_load_overlay.set_input_blocked(False)
            self.map_load_overlay.hide()

    def raise_map_load_overlay(self) -> None:
        if not self.map_load_overlay.isHidden():
            self.map_load_overlay.raise_()

    def _on_view_host_viewport_changed(self) -> None:
        self.raise_map_load_overlay()

    def suspend_layout(self):
        # Hold the shared viewport's geometry while ancestors lay out chrome
        # and docks. Disabling paints alone still delivers every resize to Qt.
        if self._held_layout is None:
            layout = self._viewport_stack.layout()
            self._held_layout = (layout, layout.isEnabled())
            layout.setEnabled(False)

    def resume_layout(self):
        if self._held_layout is None:
            return
        # Drain chrome size-hint requests before releasing the viewport. Both
        # renderers remain suspended until it has its one final geometry.
        layout, enabled = self._held_layout
        try:
            QCoreApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
        finally:
            self._held_layout = None
            layout.setEnabled(enabled)
            if enabled:
                # Disabled layouts miss ancestor resizes without becoming dirty.
                # activate() alone can therefore leave the current page unchanged.
                layout.invalidate()
                layout.activate()
                # QStackedLayout in StackOne mode only sizes the current page.
                # Size hidden pages too, before rendering resumes or a later show
                # delivers their deferred resize event.
                rect = self._viewport_stack.contentsRect()
                for index in range(self.tabs.count()):
                    page = self.tabs.widget(index)
                    if page.geometry() != rect:
                        page.setGeometry(rect)

    def three_d_active(self) -> bool:
        return self.current_workspace() == WORKSPACE_3D

    def current_workspace(self) -> str | None:
        """WORKSPACE_3D or WORKSPACE_2D (None only while the tabs are empty)."""
        return workspace_at(self.tabs.currentIndex())

    def show_workspace(self, workspace: str) -> None:
        self.tabs.setCurrentIndex(index_of(workspace))

    def remember_legacy_workspace(self, workspace: str) -> None:
        """The workspace Legacy shows when Modern unmounts (startup chooses 3D, LC-D7)."""
        self._legacy_workspace = workspace

    def widget_3d(self):
        return self._page.render_widget

    def page(self, workspace: str):
        """The tab page of ``workspace``: the 2D map view, or the 3D viewport page."""
        return self.tabs.widget(index_of(workspace))

    def shortcut_owner(self):
        return self._page

    def set_3d_widget(self, widget):
        if self._held_layout is not None:
            suspend = getattr(widget, "suspend_rendering", None)
            if callable(suspend):
                suspend()
        old = self._page.set_render_widget(widget)
        self._watch_size(widget)
        self._connect_camera(widget)
        blocked = self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(index_of(WORKSPACE_3D))
        self.tabs.blockSignals(blocked)
        self.viewport_changed.emit()
        return old

    def _forward_camera(self, camera):
        self.camera_changed.emit(deepcopy(camera))

    def _presented(self, *_):
        self.viewport_presented.emit()

    def _watch_size(self, widget):
        # A replacement view can settle its size after it is installed without
        # the page resizing (Retry 3D at 150%); overlays sized from the view,
        # such as the minimap frustum, must hear about that too.
        if widget is not None:
            widget.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Resize and watched is self._viewport_stack:
            self.map_load_overlay.setGeometry(self._viewport_stack.contentsRect())
        if event.type() == QEvent.Type.Resize and (watched is self._page or watched is self._page.render_widget):
            self.viewport_changed.emit()
        return False

    def _connect_camera(self, widget):
        if self._camera_source is not None:
            signal = getattr(self._camera_source, "camera_changed", None)
            if signal is not None:
                try:
                    signal.disconnect(self._forward_camera)
                except (RuntimeError, TypeError):
                    pass
            for name in ("frame_status", "frameSwapped"):
                signal = getattr(self._camera_source, name, None)
                if signal is not None:
                    try:
                        signal.disconnect(self._presented)
                    except (RuntimeError, TypeError):
                        pass
        self._camera_source = widget
        signal = getattr(widget, "camera_changed", None)
        if signal is not None:
            signal.connect(self._forward_camera)
        for name in ("frame_status", "frameSwapped"):
            signal = getattr(widget, name, None)
            if signal is not None:
                signal.connect(self._presented)
        effective = getattr(widget, "effective_camera", None)
        if effective is not None:
            self._forward_camera(effective)

    def cleanup(self):
        self._connect_camera(None)

    def view_widgets(self):
        return (self.tabs,)

    def mount(self, shell: Shell, workspace: str | None = None) -> None:
        if shell.name != "modern":
            self.tabs.tabBar().setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.tabs.tabBar().hide()
            if workspace is not None:
                self.show_workspace(workspace)
            return
        self._legacy_workspace = self.current_workspace()
        shell.root.setParent(self.window)
        shell.root.hide()  # storage only in S; the visible frame owns mounted chrome
        self.frame.place(shell.chrome())
        # The hidden bar stays the tab widget's focus proxy; as a TabFocus
        # candidate it would swallow Tab (focus cannot enter a hidden widget).
        bar: QTabBar = self.tabs.tabBar()
        bar.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        bar.hide()
        if not self.three_d_active():
            self.show_workspace(WORKSPACE_3D)  # _tab_changed creates the 3D view
        elif self.window.terrain_view is None:
            self.window._activate_3d()

    def unmount(self, shell: Shell) -> None:
        if shell.name != "modern":
            return
        for name, widget in shell.chrome().items():
            self.frame.take(name, widget)
        # Settle the stripped frame's constraints before docks return. A stale
        # Modern minimum would squeeze the dock areas at the final activation.
        self.frame.layout().activate()
        bar: QTabBar = self.tabs.tabBar()
        # Both shells hide this focus proxy, so neither may restore TabFocus.
        bar.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        bar.hide()
        blocked = self.tabs.blockSignals(True)
        self.show_workspace(self._legacy_workspace or WORKSPACE_2D)
        self.tabs.blockSignals(blocked)


class ViewportOverlays(QObject):
    """Anchor small native siblings above the native viewport page subtree.

    The shell owns these groups and their lifetime. This object owns their
    stable parent and geometry.
    """

    ANCHORS = ("top-left", "top-right", "top-center", "bottom-left", "bottom-right", "bottom-center", "center")

    def __init__(self, host, parent=None):
        super().__init__(parent)
        self.host = host
        self.groups = []
        self.active = False
        self._laying_out = False
        self._closing = False
        self._stack_dirty = True
        host.window.destroyed.connect(self._shutdown)
        host._viewport_stack.installEventFilter(self)
        host.shortcut_owner().installEventFilter(self)
        host.viewport_changed.connect(self.layout)
        host.viewport_presented.connect(self._raise_groups)

    @staticmethod
    def _device_step(dpr):
        """The smallest logical step that lands on whole device pixels: 1 at
        100% and 200%, 2 at 150%, 4 at 125%; 1 when no step up to 4 does."""
        for step in (1, 2, 3, 4):
            if abs(step*dpr - round(step*dpr)) < 1e-6:
                return step
        return 1

    @staticmethod
    def _snap_length(length, step, low, high):
        # Grow to the next device step when the widget allows it, else shrink.
        if step == 1 or length % step == 0:
            return length
        up = length + (-length) % step
        if up <= high:
            return up
        down = length - length % step
        return down if down >= max(low, 1) else length

    @staticmethod
    def _snap_offset(position, origin, step, inward):
        remainder = (origin + position) % step
        if not remainder:
            return position
        return position + step - remainder if inward > 0 else position - remainder

    def add(self, widget, anchor):
        if anchor not in self.ANCHORS:
            raise ValueError("Unknown viewport anchor: " + anchor)
        widget.setParent(self.host._viewport_stack)
        _native_overlay(widget)
        widget.hide()
        self.groups.append((widget, anchor))
        widget.installEventFilter(self)
        if self.active:
            self.layout()

    def layout(self, *_: object) -> None:
        if self._closing or not self.active or self._laying_out or not shiboken6.isValid(self.host):
            return
        self._laying_out = True
        try:
            page, stack = self.host.shortcut_owner(), self.host._viewport_stack
            if not shiboken6.isValid(page) or not shiboken6.isValid(stack):
                return
            rect = QRect(page.mapTo(stack, QPoint(0, 0)), page.size()).adjusted(8, 8, -8, -8)
            # Native groups are painted at their top-level offset times the
            # device ratio. At 125% or 150% a fractional offset or size leaves
            # the on-screen window a device pixel off its own render (and a
            # strip of the 3D view showing): keep both on whole device pixels.
            step = self._device_step(stack.devicePixelRatioF())
            origin = stack.mapTo(stack.window(), QPoint(0, 0))
            top_rects = []
            # The bottom-right group (the minimap) scales with the view: its
            # size hint, bounded, is what the bottom-left group must clear.
            right_width = max((w.sizeHint().expandedTo(w.minimumSize()).boundedTo(w.maximumSize()).width()
                               for w, a in self.groups
                               if a == "bottom-right" and shiboken6.isValid(w) and not w.isHidden()), default=0)
            bottom_corner_rects: list[QRect] = []
            # Bottom-center needs both corners' final positions even if it was added first.
            layout_order: list[tuple[QWidget, str]] = sorted(
                self.groups, key=lambda group: group[1] == "bottom-center",
            )
            for widget, anchor in layout_order:
                if not shiboken6.isValid(widget):
                    continue
                size = widget.sizeHint().expandedTo(widget.minimumSize()).boundedTo(widget.maximumSize())
                room = max(1, rect.width())
                if anchor == "bottom-left" and right_width:
                    room = max(1, rect.width()-right_width-8)
                width, height = min(size.width(), room), min(size.height(), max(1, rect.height()))
                width = self._snap_length(width, step, widget.minimumWidth(), min(widget.maximumWidth(), room))
                if widget.hasHeightForWidth():
                    height = min(max(height, widget.heightForWidth(width)), max(1, rect.height()))
                height = self._snap_length(height, step, widget.minimumHeight(),
                                           min(widget.maximumHeight(), max(1, rect.height())))
                x = (rect.right() - width + 1 if anchor.endswith("right") else
                     rect.center().x() - width // 2 if anchor.endswith("center") else rect.left())
                if anchor == "center":
                    y = rect.center().y() - QRect(0, 0, width, height).center().y()
                else:
                    y = rect.bottom() - height + 1 if anchor.startswith("bottom") else rect.top()
                x = self._snap_offset(x, origin.x(), step, -1 if anchor.endswith(("right", "center")) else 1)
                y = self._snap_offset(y, origin.y(), step, -1 if anchor.startswith("bottom") else 1)
                if anchor.startswith("top"):
                    # At narrow widths the full layer vocabulary and camera
                    # labels cannot share a row. Keep every button clickable.
                    candidate = QRect(x, y, width, height)
                    for occupied in top_rects:
                        if candidate.intersects(occupied.adjusted(-4, -4, 4, 4)):
                            candidate.moveTop(self._snap_offset(occupied.bottom()+5, origin.y(), step, 1))
                    y = candidate.y()
                    if not widget.isHidden():
                        top_rects.append(candidate)
                geometry: QRect = QRect(x, y, width, height)
                is_visible: bool = not widget.isHidden()
                if is_visible and anchor in ("bottom-left", "bottom-right"):
                    bottom_corner_rects.append(geometry)
                elif is_visible and anchor == "bottom-center":
                    overlapping_tops: list[int] = [
                        corner.top() for corner in bottom_corner_rects if geometry.intersects(corner)
                    ]
                    if overlapping_tops:
                        lifted_top_px: int = min(overlapping_tops) - BOTTOM_OVERLAY_GAP_PX - height
                        snapped_top_px: int = self._snap_offset(lifted_top_px, origin.y(), step, -1)
                        overlay_top_px: int = self._snap_offset(rect.top(), origin.y(), step, 1)
                        geometry.moveTop(max(overlay_top_px, snapped_top_px))
                if widget.geometry() != geometry:
                    widget.setGeometry(geometry)
        finally:
            self._laying_out = False

    def set_active(self, active):
        if self.active == active:
            return
        self.active = active
        self._laying_out = True
        try:
            for widget, _ in self.groups:
                producer = getattr(widget, "set_active", None)
                if producer is not None:
                    producer(active)
                else:
                    widget.setVisible(active)
                    widget.setEnabled(active)
        finally:
            self._laying_out = False
        self._stack_dirty = True
        self.layout()
        self._raise_groups()

    def _raise_groups(self):
        if (self._stack_dirty and not self._closing and self.active and
                shiboken6.isValid(self.host) and self.host.three_d_active()):
            self._stack_dirty = False
            for widget, _ in self.groups:
                if shiboken6.isValid(widget) and widget.isVisible():
                    widget.raise_()
            self.host.raise_map_load_overlay()

    def _shutdown(self, *_):
        # QWidget native destruction sends geometry/native-id events while its
        # ancestors are already being torn down. Never map/raise during that.
        self._closing = True
        self.active = False

    def eventFilter(self, watched, event):
        if self._closing:
            return False
        kind = event.type()
        if kind in (QEvent.Type.Show, QEvent.Type.WinIdChange) or (
                watched is self.host.shortcut_owner() and kind == QEvent.Type.ZOrderChange):
            self._stack_dirty = True
        if kind == QEvent.Type.Show and not self.active and any(watched is w for w, _ in self.groups):
            watched.hide()
            return True
        if kind in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show, QEvent.Type.LayoutRequest,
                    QEvent.Type.ScreenChangeInternal, QEvent.Type.WinIdChange):
            self.layout()
        return False

    def release(self):
        if getattr(self, "_released", False):
            return
        self._released = True
        self.set_active(False)
        self.host.viewport_changed.disconnect(self.layout)
        self.host.viewport_presented.disconnect(self._raise_groups)
        self.host._viewport_stack.removeEventFilter(self)
        self.host.shortcut_owner().removeEventFilter(self)
        for widget, _ in self.groups:
            widget.removeEventFilter(self)
        self.groups.clear()
