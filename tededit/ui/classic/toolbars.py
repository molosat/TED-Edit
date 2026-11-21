"""Legacy's toolbar presentation mirrors actions without decorating shared menus.
Bars are built outside interface transactions and retain Classic while parked.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject, QSize, Qt
from PySide6.QtGui import QAction, QActionGroup, QFont, QIcon, QKeySequence
from PySide6.QtWidgets import QSizePolicy, QToolBar, QToolButton, QWidget

from ...controllers.session_controller import _tool_available
from .template_layout import UNAVAILABLE_REASON
from ..bindings import Links
from ..timers import call_later
from .menus import TOOLBAR_SHORTCUT
from .pages import PAGES
from .style import (COMMAND_BAR_HEIGHT_PX, COMMAND_FONT_SIZE_PX, COMMAND_ICON_SIZE_PX,
                    apply_classic, mark_legacy_owned, COMMAND_FINAL_CAPTION_EXTENSION_PX)

if TYPE_CHECKING:
    from ...controllers import Controllers
    from ..shells.legacy import LegacyShell

COMMAND_FONT_STRETCH_PERCENT = 88
ICON_SIZE_PX = COMMAND_ICON_SIZE_PX
# Animation fills the original reserved slot; Cinematic remains the final face.
PANEL_TRAILING_SPACE_LOGICAL_PX = 0
PANEL_TRAILING_SPACE_PX = PANEL_TRAILING_SPACE_LOGICAL_PX - COMMAND_FINAL_CAPTION_EXTENSION_PX
ICON_DIRECTORY: Path = Path(__file__).with_name("icons")
STANDARD_COMMANDS: tuple[str | None, ...] = (
    "file.new_land",
    "file.open",
    "file.save",
    None,
    "objects.cut",
    "objects.copy",
    "objects.paste",
    None,
    "help.about",
)
STANDARD_ICONS = ("new", "open", "save", "cut", "copy", "paste", "about", "print", "help")
# The Animation command opens a dialog rather than a page, so its button icon is not a page id.
ANIMATION_ICON = "animation"
MODES = ("Draw", "Sample", "Fill", "Scatter", "Ruler")
PAGE_MODES: dict[str, tuple[str, ...]] = {
    "texture": ("Draw", "Sample", "Fill", "Ruler"),
    "height": ("Ruler",),
    "water": ("Ruler",),
    "objects": ("Draw", "Sample", "Scatter", "Ruler"),
}
OBJECT_MODES = {"Sample": "Eyedropper", "Scatter": "Scatter", "Ruler": "Ruler"}
OBJECT_DRAW_MODES = ("Select", "Place")
MEASURE_TOOL = "Measure"
PAINT_TEXTURE_TOOL = "Paint texture"


def load_classic_icon(name: str) -> QIcon:
    return QIcon(str(ICON_DIRECTORY / (name + ".svg")))


class CommandBar(QToolBar):
    row_width_px: int | None = None
    trailing_space_px = 0

    def sizeHint(self) -> QSize:
        hint: QSize = super().sizeHint()
        if self.row_width_px is not None:
            hint.setWidth(self.row_width_px)
        hint.setWidth(hint.width() + self.trailing_space_px)
        return hint


class ToolbarAction(QAction):
    def __init__(self, source: QAction, icon_name: str, bar: QToolBar) -> None:
        super().__init__(bar)
        self.source: QAction = source
        self.setData(source.data())
        self.setIcon(load_classic_icon(icon_name))
        self.copy_source_state()

    def _on_shared_action_changed(self) -> None:
        self.copy_source_state()

    def copy_source_state(self) -> None:
        source: QAction = self.source
        # Qt emits changed even for some equal setters; avoid multiplying a
        # shared refresh into toolbar layout and paint work on every swap.
        if self.text() != source.text():
            self.setText(source.text())
        if self.isEnabled() != source.isEnabled():
            self.setEnabled(source.isEnabled())
        if self.isCheckable() != source.isCheckable():
            self.setCheckable(source.isCheckable())
        if self.isChecked() != source.isChecked():
            self.setChecked(source.isChecked())
        if self.toolTip() != source.toolTip():
            self.setToolTip(source.toolTip())
        if self.statusTip() != source.statusTip():
            self.setStatusTip(source.statusTip())

    def _on_local_action_triggered(self, _checked: bool = False) -> None:
        self.source.trigger()
        # A controller can refuse a mode; its unchanged source must win over
        # the local check Qt applied before emitting triggered.
        self.copy_source_state()


class ClassicToolbars(QObject):
    def __init__(self, shell: LegacyShell) -> None:
        super().__init__(shell)
        self.shell: LegacyShell = shell
        self.links: Links = Links()
        self._state_links: Links = Links()
        self.bars: tuple[CommandBar, ...] = ()
        self.local_actions: list[ToolbarAction] = []
        self.mode_actions: dict[str, QAction] = {}
        self._objects_draw_mode = "Select"
        self._visibility: tuple[bool, ...] = (True, True, True)
        self._breaks: tuple[bool, ...] = (False, False, False)
        self._mounted = False
        self.toolbar_action: QAction = QAction("&Toolbar", self)
        self.toolbar_action.setObjectName("classicToolbarAction")
        self.toolbar_action.setCheckable(True)
        self.toolbar_action.setChecked(True)
        self.toolbar_action.setShortcut(QKeySequence(TOOLBAR_SHORTCUT))
        self.toolbar_action.setStatusTip("Show or hide the standard toolbar")
        group: QActionGroup = QActionGroup(self)
        for name in MODES:
            action: QAction = QAction(name, self)
            action.setData(name)
            action.setCheckable(True)
            group.addAction(action)
            self.mode_actions[name] = action
        self._register_handlers()
        self.sync()

    def _register_handlers(self) -> None:
        self.shell.window.installEventFilter(self)
        self.links.connect(self.toolbar_action.toggled, self._on_toolbar_action_toggled)
        for name, action in self.mode_actions.items():
            self.links.connect(
                action.triggered, partial(self._on_mode_action_triggered, name)
            )
        self.links.connect(
            self.shell.tool_pane.page_selected, self._on_pane_page_selected
        )
        controllers: Controllers = self.shell.window.controllers
        self.links.connect(
            controllers.session_controller.changed, self._on_session_changed
        )
        self.links.connect(controllers.texture.changed, self._on_texture_changed)
        # Remember Select/Place even while parked, without updating parked UI.
        self._state_links.connect(controllers.objects.changed, self._on_objects_changed)
        self.links.connect(
            self.shell.window.session.document_replaced,
            self._on_session_document_replaced,
        )

    def _register_bar_handlers(self) -> None:
        for action in self.local_actions:
            self.links.connect(action.source.changed, action._on_shared_action_changed)
            self.links.connect(action.triggered, action._on_local_action_triggered)
        self.links.connect(
            self.bars[0].visibilityChanged, self._on_standard_bar_visibility_changed
        )

    def ensure_built(self) -> None:
        if self.bars:
            return
        bars: list[CommandBar] = []
        for title, object_name in (
            ("Standard", "classicStandardBar"),
            ("Sub-mode", "classicModeBar"),
            ("Panels", "classicPanelBar"),
        ):
            bar: CommandBar = self.shell.create_widget(CommandBar, title, self.shell.window)
            bar.setObjectName(object_name)
            bar.setIconSize(QSize(ICON_SIZE_PX, ICON_SIZE_PX))
            bar.setFixedHeight(COMMAND_BAR_HEIGHT_PX)
            bar.setMovable(True)
            bar.hide()
            mark_legacy_owned(bar)
            bars.append(bar)
        self.bars = tuple(bars)
        standard: CommandBar
        modes: CommandBar
        panels: CommandBar
        standard, modes, panels = self.bars
        icon_names: Iterator[str] = iter(STANDARD_ICONS)
        for command_id in STANDARD_COMMANDS:
            if command_id is None:
                standard.addSeparator()
            else:
                self._add_action(
                    standard,
                    self.shell.window.command_actions[command_id],
                    next(icon_names),
                )
        for label, position in (("Print", standard.actions()[-1]), ("Help", None)):
            action: QAction = QAction(label, standard)
            action.setIcon(load_classic_icon(label.lower()))
            action.setEnabled(False)
            action.setToolTip(UNAVAILABLE_REASON)
            if position is not None:
                standard.insertAction(position, action)
            else:
                standard.addAction(action)
        # The spacer consumes the width explicitly allocated to Standard below;
        # an expanding action alone cannot stretch a QMainWindow toolbar row.
        spacer: QWidget = QWidget(standard)
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        standard.addWidget(spacer)
        standard.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        mode_group: QActionGroup = QActionGroup(modes)
        for name in MODES:
            mode_group.addAction(
                self._add_action(modes, self.mode_actions[name], name.lower())
            )
        panels.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        panel_group: QActionGroup = QActionGroup(panels)
        modes.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        caption_font: QFont = QFont("MS Shell Dlg")
        caption_font.setPixelSize(COMMAND_FONT_SIZE_PX)
        caption_font.setStretch(COMMAND_FONT_STRETCH_PERCENT)
        caption_font.setStyleStrategy(QFont.StyleStrategy.NoSubpixelAntialias)
        for bar in (modes, panels):
            bar.setFont(caption_font)
            bar.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        for spec in PAGES:
            if panels.actions():
                panels.addSeparator()
            if spec.id == "cinematics":
                self._add_action(panels, self.shell.window.animation_action, ANIMATION_ICON)
                panels.addSeparator()
            panel_group.addAction(
                self._add_action(
                    panels, self.shell.tool_pane.page_actions[spec.id], spec.id
                )
            )
        panels.trailing_space_px = PANEL_TRAILING_SPACE_PX
        self._register_bar_handlers()
        for bar in self.bars:
            apply_classic(bar)
            for button in bar.findChildren(QToolButton):
                button.setFont(caption_font)
                if button.defaultAction() is not None:
                    button.setMinimumWidth(button.sizeHint().width())

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() != QEvent.Type.Resize or not self._mounted:
            return False
        if not self.shell.window.interface_switcher.is_cursor_rasterisation_blocked:
            self._on_window_resized()
        return False

    def _on_window_resized(self) -> None:
        if not self._mounted or self.shell.window.interface_switcher.pending is not None:
            return
        standard: CommandBar
        modes: CommandBar
        panels: CommandBar
        standard, modes, panels = self.bars
        standard.row_width_px = None
        required_width_px: int = sum(bar.sizeHint().width() for bar in self.bars)
        should_wrap: bool = required_width_px > self.shell.window.width()
        has_break: bool = self.shell.window.toolBarBreak(modes)
        if should_wrap != has_break:
            if should_wrap:
                self.shell.window.insertToolBarBreak(modes)
            else:
                self.shell.window.removeToolBarBreak(modes)
        is_default_row: bool = all(self.shell.window.toolBarArea(bar) == Qt.ToolBarArea.TopToolBarArea
            and not self.shell.window.toolBarBreak(bar) for bar in self.bars)
        if not should_wrap and is_default_row and not standard.isHidden():
            right_width_px: int = sum(bar.sizeHint().width() for bar in (modes, panels) if not bar.isHidden())
            # A minimum width traps the window at its previous size. QMainWindow
            # distributes hints, so reserve spare row space without a minimum.
            standard.row_width_px = self.shell.window.contentsRect().width() - right_width_px
        standard.updateGeometry()

    def _add_action(
        self, bar: QToolBar, source: QAction, icon_name: str
    ) -> ToolbarAction:
        action: ToolbarAction = ToolbarAction(source, icon_name, bar)
        self.local_actions.append(action)
        bar.addAction(action)
        return action

    def mount(self) -> None:
        self._mounted = True
        for bar, visible, new_row in zip(self.bars, self._visibility, self._breaks):
            if new_row:
                self.shell.window.addToolBarBreak(Qt.ToolBarArea.TopToolBarArea)
            self.shell.window.addToolBar(Qt.ToolBarArea.TopToolBarArea, bar)
            bar.setVisible(visible)
        call_later(0, self, self._on_window_resized)

    def unmount(self) -> None:
        self._mounted = False
        if self.bars:
            self._visibility = tuple(not bar.isHidden() for bar in self.bars)
            # Removing a toolbar drops its rebar break; retain it so remount does
            # not need a whole-window restore just to recover the wrapped row.
            self._breaks = tuple(self.shell.window.toolBarBreak(bar) for bar in self.bars)
        for bar in self.bars:
            bar.hide()
            self.shell.window.removeToolBar(bar)

    def reset_layout(self) -> None:
        for bar in self.bars:
            self.shell.window.removeToolBarBreak(bar)
            self.shell.window.removeToolBar(bar)
        self._visibility = (True, True, True)
        self._breaks = (False, False, False)
        self.mount()

    def sync(self) -> None:
        self._sync_modes()
        for action in self.local_actions:
            action.copy_source_state()
        self._on_window_resized()

    def _sync_modes(self) -> None:
        controllers: Controllers = self.shell.window.controllers
        page_id: str = self.shell.tool_pane.current_page_id
        mode: str = controllers.objects.get("mode")
        if mode in OBJECT_DRAW_MODES:
            self._objects_draw_mode = mode
        checked = ""
        if page_id == "objects":
            checked = self._checked_object_mode(mode)
        elif controllers.tool() == MEASURE_TOOL:
            checked = "Ruler"
        elif page_id == "texture" and controllers.tool() == PAINT_TEXTURE_TOOL:
            checked = controllers.texture.get("mode")
        for name, action in self.mode_actions.items():
            reason: str = self.shell.tool_pane.page_reason(page_id) if page_id else ""
            if name not in PAGE_MODES.get(page_id, ()):
                reason = f"{name} has no meaning on this page"
            elif self.shell.window.session.map_document is None:
                reason = "Open a map to use this sub-mode"
            elif page_id != "objects":
                tool: str = MEASURE_TOOL if name == "Ruler" else PAINT_TEXTURE_TOOL
                # These two tools use the shared provider directly: enumerating every
                # tool also walks unrelated environment fields on each page visit.
                is_tool_available: bool = _tool_available(controllers.session_controller, tool, place=False)
                if controllers.tool() != tool and not is_tool_available:
                    reason = controllers.session_controller.tool_tooltip(tool) or f"{tool} is unavailable"
            tip: str = reason or name
            if action.isEnabled() != (not reason):
                action.setEnabled(not reason)
            if action.isChecked() != (name == checked):
                action.setChecked(name == checked)
            if action.toolTip() != tip:
                action.setToolTip(tip)
            if action.statusTip() != tip:
                action.setStatusTip(tip)

    def _checked_object_mode(self, mode: str) -> str:
        if mode in OBJECT_DRAW_MODES:
            return "Draw"
        return next((name for name, value in OBJECT_MODES.items() if value == mode), "")

    def _on_mode_action_triggered(self, name: str, _checked: bool = False) -> None:
        controllers: Controllers = self.shell.window.controllers
        page_id: str = self.shell.tool_pane.current_page_id
        if page_id == "objects":
            controllers.objects.set(
                "mode",
                self._objects_draw_mode if name == "Draw" else OBJECT_MODES[name],
            )
        elif name == "Ruler":
            controllers.session_controller.set("tool", MEASURE_TOOL)
        else:
            # Texture's Draw/Sample/Fill leave Measure or Passability without
            # changing the separate passability brush's retained mode.
            if (
                controllers.tool() == PAINT_TEXTURE_TOOL
                or controllers.session_controller.set("tool", PAINT_TEXTURE_TOOL)
            ):
                controllers.texture.set("mode", name)
        self._sync_modes()

    def _on_toolbar_action_toggled(self, visible: bool) -> None:
        if self.bars and self._mounted:
            self.bars[0].setVisible(visible)

    def _on_standard_bar_visibility_changed(self, _visible: bool) -> None:
        if self._mounted:
            self.toolbar_action.setChecked(not self.bars[0].isHidden())

    def _on_pane_page_selected(self, _page_id: str) -> None:
        self._sync_modes()

    def _on_session_changed(self, name: str) -> None:
        # page_selected runs once after batched routing has settled on the target page.
        if name == "tool" and not self.shell.tool_pane._selecting:
            self._sync_modes()

    def _on_texture_changed(self, name: str) -> None:
        if name == "mode":
            self._sync_modes()

    def _on_objects_changed(self, name: str) -> None:
        if name != "mode":
            return
        mode: str = self.shell.window.controllers.objects.get("mode")
        if mode in OBJECT_DRAW_MODES:
            self._objects_draw_mode = mode
        if not self.shell._parked:
            self._sync_modes()

    def _on_session_document_replaced(self, _kind: str, _document: object) -> None:
        self._sync_modes()

    def release(self) -> None:
        self.links.release()
        self._state_links.release()
