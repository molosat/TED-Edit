"""The Classic status bar (the recorded test results): eleven directly positioned
labels in the window's status bar while Legacy is mounted.

It owns only presentation: every value comes from the window's existing
readouts (render stats, budget, object hover and count, the cursor readout,
session.modifiers) or the Win32 key state. Status messages
(statusBar().showMessage) replace the stats pane for MESSAGE_HOLD_MS.
Hidden wiring: mount() connects the window's signals through one Links; the
mouse panes use event filters on the two views; the lock-key panes poll the
key state on a timer (an application event filter cost every event a call).
"""

from __future__ import annotations

import re
import sys
from typing import TYPE_CHECKING

import shiboken6
from PySide6.QtCore import QEvent, QObject, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPaintEvent
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QWidget

from ..bindings import Links
from ..agent_indicator import AgentIndicator
from .style import (BASE_COLOUR, CHROME_STROKE_WIDTH_PX, STATUS_BAR_HEIGHT_PX,
                    STATUS_DIVIDER_COLOUR, STATUS_DIVIDER_HEIGHT_PX, STATUS_DIVIDER_TOP_PX, STATUS_PANE_WIDTHS_PX,
                    STATUS_NUM_TEXT_INSET_PX, STATUS_TEXT_INSET_PX, STATUS_TEXT_TOP_INSET_PX, apply_classic, mark_legacy_owned)

if TYPE_CHECKING:
    from ..shells.legacy import LegacyShell

ReadoutHit = tuple[float, float, float]    # x, y, height of the cursor's terrain pick

MESSAGE_HOLD_MS = 10_000          # MFC's fly-by text: a message holds the stats pane this long
# MFC sizes the fixed panes from these string templates (static-surfaces section 4).
CONTEXT_WIDTH_CHARACTERS = 44
PANES = (("classicStatsPane", ""), ("classicMousePane", "Mouse X: xxxx Y: xxxx"),
         ("classicHitPane", "3D Hit X: xxxx.xx Y: xxxx.xx Z: xxxx.xx"),
         ("classicContextPane", "X" * CONTEXT_WIDTH_CHARACTERS), ("classicIndexPane", "XXXXXXXX"),
         ("classicObjectsPane", "XXXXXXXXXX"), ("classicShiftPane", "SHIFT"),
         ("classicCtrlPane", "CNTRL"), ("classicCapsPane", "CAP"),
         ("classicNumPane", "NUM"), ("classicScrollPane", "SCRL"))
STRETCH = {"classicStatsPane": 1}
# Win32 virtual keys for the lock panes (GetKeyState's low bit is the toggle state).
LOCK_KEYS = (("classicCapsPane", 0x14, "CAP"), ("classicNumPane", 0x90, "NUM"), ("classicScrollPane", 0x91, "SCRL"))
WIDGET_SIZE_MAX_PX = 16777215      # Qt's QWIDGETSIZE_MAX (no maximum), which PySide does not export
LOCK_POLL_MS = 250                 # how soon a Caps/Num/Scroll Lock change shows
# The pointer left the view, or the view itself went (a workspace switch hides it).
POINTER_GONE_EVENTS = frozenset({QEvent.Type.Leave, QEvent.Type.Hide})


def lock_key_on(virtual_key: int) -> bool:
    """The toggle state of a Win32 lock key; False off Windows."""
    if sys.platform != "win32":
        return False
    import ctypes
    return bool(ctypes.windll.user32.GetKeyState(virtual_key) & 1)


class StatusPane(QLabel):
    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        painter: QPainter = QPainter(self)
        painter.fillRect(QRectF(0, 0, self.width(), CHROME_STROKE_WIDTH_PX), QColor(BASE_COLOUR))
        painter.fillRect(QRectF(0, CHROME_STROKE_WIDTH_PX, self.width(), CHROME_STROKE_WIDTH_PX),
                         QColor(STATUS_DIVIDER_COLOUR))
        if self.objectName() == "classicStatsPane":
            return
        painter.fillRect(QRectF(self.width() - CHROME_STROKE_WIDTH_PX,
                                STATUS_DIVIDER_TOP_PX,
                                CHROME_STROKE_WIDTH_PX, STATUS_DIVIDER_HEIGHT_PX),
                         QColor(STATUS_DIVIDER_COLOUR))


class ClassicStatusBar(QObject):
    """Created by the Legacy shell; mount() fills the bar, unmount() empties it."""

    def __init__(self, shell: LegacyShell) -> None:
        super().__init__(shell)
        self.shell = shell
        self.window = shell.window
        self.panes: dict[str, QLabel] = {}
        bar = self.window.statusBar()
        self._bar: QWidget = bar
        self._prior_height_bounds_px: tuple[int, int] = (bar.minimumHeight(), bar.maximumHeight())
        self._height_probe: QWidget = QWidget(bar)
        self._height_probe.setMaximumHeight(0)
        self._height_probe.hide()
        for name, width_template in PANES:
            pane: StatusPane = StatusPane(bar)
            pane.setObjectName(name)
            pane.setFrameShape(QLabel.Shape.NoFrame)
            pane.setAutoFillBackground(True)
            pane.setTextFormat(Qt.TextFormat.PlainText)
            text_inset_px: int = STATUS_NUM_TEXT_INSET_PX if name == "classicNumPane" else STATUS_TEXT_INSET_PX
            pane.setContentsMargins(text_inset_px, STATUS_TEXT_TOP_INSET_PX, 0, 0)
            if name in STRETCH:
                pane.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            pane.hide()
            # Legacy's own: Classic once, kept while the bar follows Modern.
            mark_legacy_owned(pane)
            apply_classic(pane)
            self.panes[name] = pane
        # The context pane re-elides its full text (the tooltip) when it resizes.
        self.panes["classicContextPane"].installEventFilter(self)
        stats_pane: QLabel = self.panes["classicStatsPane"]
        indicator_layout: QHBoxLayout = QHBoxLayout(stats_pane)
        indicator_layout.setContentsMargins(0, 0, 0, 0)
        indicator_layout.setSpacing(0)
        indicator_layout.addStretch(1)
        self.agent_indicator: AgentIndicator = AgentIndicator(self.window, stats_pane)
        indicator_layout.addWidget(self.agent_indicator)
        self.mounted = False
        self._render = ""
        self._message = ""
        self._readout = ""
        self._hit: ReadoutHit | None = None
        # False once the pointer left the views (or they hid), until it moves
        # over one again: a later readout (a Measure Backspace) may carry the
        # window's last hit, which then describes no current pick (§4.3).
        self._pointer_present = True
        self._links = Links()
        self._watched: list[QWidget] = []
        self._hidden_labels: list[QLabel] = []
        self._message_timer = QTimer(self)
        self._message_timer.setSingleShot(True)
        self._message_timer.setInterval(MESSAGE_HOLD_MS)
        self._message_timer.timeout.connect(self._message_expired)
        self._lock_timer = QTimer(self)
        self._lock_timer.setInterval(LOCK_POLL_MS)
        self._lock_timer.timeout.connect(self._sync_lock_keys)
        bar.installEventFilter(self)
        self.window.autosave_warning.installEventFilter(self)

    def widgets(self) -> list[QLabel]:
        return list(self.panes.values())

    # -- mount ----------------------------------------------------------------

    def mount(self) -> None:
        if self.mounted:
            return
        window = self.window
        bar = window.statusBar()
        # The window's own readout labels keep their data but leave the bar to
        # the panes (the object count appears once, LC-D6).
        self._hidden_labels = [label for label in (window.object_status, window.budget_status,
                                                   window.render_status, window.modifier_status, window.progress)
                               if not label.isHidden()]
        for label in self._hidden_labels:
            label.hide()
        for pane in self.panes.values():
            pane.setMaximumHeight(WIDGET_SIZE_MAX_PX)
            pane.show()
        # Native QStatusBar inserts margins and extra item frames. Direct children
        # retain its messaging API while matching MFC's contiguous pane boundaries.
        bar.setFixedHeight(STATUS_BAR_HEIGHT_PX)
        self._layout_panes()
        links = self._links
        links.connect(bar.messageChanged, self._message_changed)
        links.connect(window.budget_changed, self._budget_changed)
        objects = window.controllers.objects
        links.connect(objects.readout_changed, self._objects_changed)
        links.connect(objects.hidden_changed, self._objects_changed)
        links.connect(window.session.selection_changed, self._objects_changed)
        links.connect(window.controllers.session_controller.changed, self._session_changed)
        links.connect(window.view_host.viewport_changed, self._watch_views)
        self._lock_timer.start()
        self._watch_views()
        self.mounted = True
        self._render = window.render_status.text()
        self._budget_changed()
        self._objects_changed()
        self._session_changed("modifiers")
        self._sync_lock_keys()
        current = bar.currentMessage()
        self._message = ""
        if current:
            self._message_changed(current)
        self._show_stats()

    def unmount(self) -> None:
        if not self.mounted:
            return
        window = self.window
        self.mounted = False
        self._links.release()
        self._message_timer.stop()
        self._lock_timer.stop()
        self._unwatch_views()
        # The views are not watched while parked: no pick or pointer position
        # shown now is current when Legacy mounts again.
        self._clear_pointer()
        for pane in self.panes.values():
            if shiboken6.isValid(pane):
                pane.hide()
                pane.setMaximumHeight(0)
        for label in self._hidden_labels:
            if shiboken6.isValid(label):
                label.show()
        self._hidden_labels = []
        bar: QWidget = window.statusBar()
        bar.setMinimumHeight(self._prior_height_bounds_px[0])
        bar.setMaximumHeight(self._prior_height_bounds_px[1])
        # QStatusBar computes its own minimum height only when a widget joins or
        # leaves it, and the bounds restored above predate that; a zero-height
        # probe joins and leaves so Modern gets its natural height back.
        bar.addWidget(self._height_probe)
        bar.removeWidget(self._height_probe)
        self._height_probe.hide()

    def _layout_panes(self) -> None:
        bar: QWidget = self.window.statusBar()
        warning: QLabel = self.window.autosave_warning
        available_width_px: int = warning.x() if warning.isVisibleTo(bar) else bar.width()
        stats_width_px: int = max(0, available_width_px - sum(STATUS_PANE_WIDTHS_PX))
        left_px = 0
        for pane, width_px in zip(self.panes.values(), (stats_width_px, *STATUS_PANE_WIDTHS_PX)):
            pane.setGeometry(left_px, 0, width_px, STATUS_BAR_HEIGHT_PX)
            left_px += width_px

    # -- values ---------------------------------------------------------------

    def set_segment(self, name: str, text: str) -> None:
        """The window's render-stats hook (MainWindow._show_render_stats)."""
        if name == "render":
            self._render = text
            self._show_stats()

    def show_progress(self, text: str) -> None:
        if self.mounted and text:
            self.window.statusBar().showMessage(text, MESSAGE_HOLD_MS)

    def show_readout(self, text: str, hit: ReadoutHit | None) -> None:
        self._readout = text
        if not self._pointer_present:
            hit = None
        self._hit = hit
        self.panes["classicHitPane"].setText(
            "" if hit is None else f"3D Hit X: {hit[0]:.2f} Y: {hit[1]:.2f} Z: {hit[2]:.2f}")
        self._show_context()

    def context_text(self) -> str:
        return self.panes["classicContextPane"].toolTip()

    def _show_context(self) -> None:
        objects = self.window.controllers.objects
        name = objects.hover_name(objects.hovered_id)
        if name:
            name = "Object Name: " + name
        text = " | ".join(filter(None, (self._readout, name, objects.ruler_text())))
        self.panes["classicContextPane"].setToolTip(text)
        self._elide_context()

    def _elide_context(self) -> None:
        """Fit the context pane's full text (kept as its tooltip) to its width."""
        pane = self.panes["classicContextPane"]
        text = pane.toolTip()
        width = max(1, pane.contentsRect().width())
        pane.setText(pane.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, width)
                     if pane.isVisible() else text)

    def _objects_changed(self, *_args) -> None:
        objects = self.window.controllers.objects
        self.panes["classicIndexPane"].setText(objects.hover_index(objects.hovered_id))
        self.panes["classicObjectsPane"].setText(objects.count_text())
        self._show_context()

    def _budget_changed(self, *_args) -> None:
        budget = self.window.budget()
        tooltip: str = "" if budget is None else budget.tooltip
        self.panes["classicStatsPane"].setProperty("budgetTooltip", tooltip)
        self._show_stats()

    def stats_text(self) -> str:
        # The current render hook exposes draw calls and frame time, but no vertex
        # or pre-combining count. Leave those counters unknown rather than inventing them.
        match: re.Match[str] | None = re.match(r"(\d+) draws", self._render)
        if match is not None:
            return f"Verts —, DrawCalls: {match[1]} (— after combining)"
        return self._render

    def _show_stats(self) -> None:
        pane = self.panes["classicStatsPane"]
        if self._message:
            pane.setText(self._message)
            pane.setToolTip(self._message)
            return
        pane.setText(self.stats_text())
        pane.setToolTip(pane.property("budgetTooltip") or "")

    def _message_changed(self, text: str) -> None:
        if not text:
            # Qt clears the message when a timed message ends or a menu tip goes.
            self._message = ""
            self._message_timer.stop()
        else:
            self._message = text
            self._message_timer.start()
        self._show_stats()

    def _message_expired(self) -> None:
        """The hold ended. A message shown without a timeout stays in
        QStatusBar.currentMessage(), and showing the same text again emits no
        messageChanged, so the bar's message is cleared with the pane's."""
        expired, self._message = self._message, ""
        bar = self.window.statusBar()
        if expired and bar.currentMessage() == expired:
            bar.clearMessage()       # emits messageChanged("") -> _message_changed
        self._show_stats()

    def _session_changed(self, name: str) -> None:
        if name != "modifiers":
            return
        held = str(self.window.controllers.session_controller.get("modifiers") or "").split()
        self.panes["classicShiftPane"].setText("SHIFT" if "SHIFT" in held else "")
        self.panes["classicCtrlPane"].setText("CNTRL" if "CTRL" in held else "")

    def _sync_lock_keys(self) -> None:
        for name, key, text in LOCK_KEYS:
            self.panes[name].setText(text if lock_key_on(key) else "")

    # -- the mouse pane ---------------------------------------------------------

    def _view_targets(self) -> list[QWidget]:
        window = self.window
        targets = [window.view.viewport()]
        view = window.view_host.widget_3d()
        if view is not None:
            targets.append(view)
        return targets

    def _watch_views(self, *_args) -> None:
        targets = self._view_targets()
        if [id(t) for t in targets] == [id(t) for t in self._watched]:
            return
        if self._watched:
            self._clear_pointer()     # a replaced view has no current pick
        self._unwatch_views()
        for target in targets:
            target.installEventFilter(self)
        self._watched = targets

    def _unwatch_views(self) -> None:
        for target in self._watched:
            if shiboken6.isValid(target):
                target.removeEventFilter(self)
        self._watched = []

    def _clear_pointer(self) -> None:
        """No pointer over a view: the mouse and 3D-hit panes are empty (§4.3)."""
        self._hit = None
        self._pointer_present = False
        self.panes["classicMousePane"].setText("")
        self.panes["classicHitPane"].setText("")

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        kind = event.type()
        if watched is self._bar or watched is self.window.autosave_warning:
            if kind in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show, QEvent.Type.Hide) and self.mounted:
                self._layout_panes()
            return False
        if watched is self.panes["classicContextPane"]:
            if kind == QEvent.Type.Resize:
                self._elide_context()
            return False
        if any(watched is target for target in self._watched):
            if kind in (QEvent.Type.MouseMove, QEvent.Type.Enter):
                self._pointer_present = True
            if kind == QEvent.Type.MouseMove:
                point = event.position()
                self.panes["classicMousePane"].setText(f"Mouse X: {int(point.x())} Y: {int(point.y())}")
            elif kind in POINTER_GONE_EVENTS:
                self._clear_pointer()
        return False
