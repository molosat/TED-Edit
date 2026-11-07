"""The Classic style (the recorded test results): Qt's windowsvista style and its own
light palette, set widget by widget on Legacy's trees and, while Legacy is
mounted, on the shared chrome and the main window's top-level windows.

Never set on QApplication, never on a Modern-themed tree and never on the
window's workspace stack (the 3D view's render widget and native host).
Hidden wiring: while Legacy is mounted and no interface swap is running,
TopLevels is an application event filter (start_watching / stop_watching):
a widget polished under a Classic parent, and a window of the main window
polished or shown, takes Classic then. It is off during swaps, where every
widget gets several events and a Python call each cost tens of milliseconds;
the Legacy shell restyles what was built meanwhile (restyle_unstyled_descendants).
TopLevels also connects the menu bar's menus' aboutToShow, so a bar menu is
styled before it computes its size.
"""

from __future__ import annotations

import weakref
from collections.abc import Iterator
from dataclasses import dataclass

import shiboken6
from PySide6.QtCore import QEvent, QObject, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPalette
from PySide6.QtWidgets import QAbstractItemView, QApplication, QMenu, QProxyStyle, QStyle, QStyleFactory, QStyleOption, QStyleOptionToolButton, QTabBar, QToolBar, QWidget

from ..theme import THEME_PENDING_PROPERTY

# LC-D12: the native Windows look Qt ships; the fallbacks keep the walk usable
# where the Windows style plugin is missing (never the application's style).
CLASSIC_STYLE_NAMES = ("windowsvista", "Windows", "Fusion")
# windowsvista reads its metrics from the OS theme through a window handle; on
# the offscreen platform (the test suite) a shown window has no real handle,
# the theme lookup fails and every metric becomes 0 (a checkbox indicator of
# 0x0 that no click can hit). There the plain Windows style stands in.
THEMELESS_PLATFORMS = frozenset({"offscreen", "minimal"})
THEME_PROPERTY = "tedTheme"            # shared with the Modern theme ("modern")
CLASSIC_MARK = "classic"
PRIOR_PROPERTY = "tedClassicPrior"     # the widget's style and palette before apply_classic
EXEMPT_PROPERTY = "tedClassicExempt"   # a subtree the walk never enters (the workspace stack)
OWNER_PROPERTY = "tedClassicOwner"     # "legacy": a Legacy-owned tree (keeps Classic while parked)
LEGACY_OWNER = "legacy"
# The original editor's light face (the reference captures), set explicitly:
# windowsvista's standardPalette() follows the OS colour scheme, so under the
# Windows dark scheme it is dark (seen in the M1 captures; offscreen it is light).
FACE_COLOUR = "#f0f0f0"
HIGHLIGHT_COLOUR = "#0078d7"
BASE_COLOUR = "#ffffff"
TEXT_COLOUR = "#000000"
DISABLED_TEXT_COLOUR = "#808080"
TOOLTIP_COLOUR = "#ffffe1"
TOOL_BUTTON_PADDING_PX = 2
TOOLBAR_SEPARATOR_INSET_PX = 3
MENU_WATCHED_PROPERTY = "tedClassicMenuWatched"   # the menu's aboutToShow reaches TopLevels
DIALOG_WINDOW_TYPES = frozenset({Qt.WindowType.Window, Qt.WindowType.Dialog, Qt.WindowType.Tool,
                                 Qt.WindowType.Sheet})

_style: QStyle | None = None
_style_pointer: int | None = None      # the C++ style; outlives its Python wrapper (see classic_style)
_palette: QPalette | None = None       # built once per Legacy mount; a swap sets it on many widgets


@dataclass(frozen=True)
class _Prior:
    """What apply_classic changed on one widget, so remove_classic can put it back."""
    had_style: bool
    style: QStyle | None
    had_palette: bool
    palette: QPalette
    palette_set: bool          # apply_classic set the Classic palette on it
    viewport_role: QPalette.ColorRole | None = None


class ClassicStyle(QProxyStyle):
    """Keep native controls with compact command buttons and fixed selection colours."""

    def drawPrimitive(self, element: QStyle.PrimitiveElement, option: QStyleOption,
                      painter: QPainter, widget: QWidget | None = None) -> None:
        if element == QStyle.PrimitiveElement.PE_PanelItemViewItem and option.state & QStyle.StateFlag.State_Selected:
            # windowsvista uses a grey native selection for unfocused views.
            painter.fillRect(option.rect, QColor(HIGHLIGHT_COLOUR))
            return
        if element == QStyle.PrimitiveElement.PE_IndicatorToolBarSeparator:
            # windowsvista can omit separators when the toolbar has no themed
            # background. Legacy's reference rebar always draws a vertical line.
            painter.save()
            painter.setPen(option.palette.color(QPalette.ColorRole.Mid))
            painter.drawLine(option.rect.center().x(), option.rect.top() + TOOLBAR_SEPARATOR_INSET_PX,
                             option.rect.center().x(), option.rect.bottom() - TOOLBAR_SEPARATOR_INSET_PX)
            painter.restore()
            return
        if element == QStyle.PrimitiveElement.PE_FrameStatusBarItem:
            painter.save()
            painter.setPen(option.palette.color(QPalette.ColorRole.Mid))
            painter.drawLine(option.rect.topRight(), option.rect.bottomRight())
            painter.restore()
            return
        super().drawPrimitive(element, option, painter, widget)

    def sizeFromContents(self, kind: QStyle.ContentsType, option: QStyleOption,
                         size: QSize, widget: QWidget | None = None) -> QSize:
        is_command_button: bool = (kind == QStyle.ContentsType.CT_ToolButton
            and isinstance(option, QStyleOptionToolButton) and widget is not None
            and isinstance(widget.parentWidget(), QToolBar))
        if not is_command_button or option.toolButtonStyle != Qt.ToolButtonStyle.ToolButtonTextBesideIcon:
            return super().sizeFromContents(kind, option, size, widget)
        # Native drawing reserves an icon/text margin beyond our compact padding.
        # Keep that native content width or Qt elides captions in the paint path.
        native_size: QSize = super().sizeFromContents(kind, option, size, widget)
        height_px: int = max(option.fontMetrics.height(), option.iconSize.height())
        return QSize(native_size.width(),
                     height_px + TOOL_BUTTON_PADDING_PX)


def classic_style() -> QStyle:
    """The one shared Classic QStyle instance (created at first use).

    PySide's QWidget.setStyle makes the style a child of the widget's Python
    wrapper, so the wrapper is invalidated when the last widget styled with it
    is destroyed, while the C++ style lives on in every other widget. The style
    is parented to the application (C++ owns it, so it is never deleted early)
    and a lost wrapper is rebuilt from the pointer, never replaced by a second
    style: two Classic styles would make "is this widget Classic" ambiguous."""
    global _style, _style_pointer
    if _style is not None and shiboken6.isValid(_style):
        return _style
    if _style_pointer is not None:
        _style = shiboken6.wrapInstance(_style_pointer, QStyle)
        return _style
    available = {name.lower(): name for name in QStyleFactory.keys()}
    names = CLASSIC_STYLE_NAMES
    if QApplication.platformName() in THEMELESS_PLATFORMS:
        names = tuple(name for name in names if name != "windowsvista")
    name = next(available[key.lower()] for key in names if key.lower() in available)
    _style = ClassicStyle(QStyleFactory.create(name))
    _style.setParent(QApplication.instance())
    _style_pointer = shiboken6.getCppPointer(_style)[0]
    return _style


def has_classic_style(widget: QWidget) -> bool:
    """True when the widget's actual style is the Classic style (compared by
    the C++ object, since its Python wrapper can be rebuilt)."""
    classic_style()
    return shiboken6.getCppPointer(widget.style())[0] == _style_pointer


def classic_palette() -> QPalette:
    """The Classic palette: a light grey face, white bases, black text and the
    blue highlight, whatever the OS colour scheme. Built at first use after
    refresh_classic_palette."""
    global _palette
    if _palette is None:
        _palette = _build_classic_palette()
    return _palette


def refresh_classic_palette() -> bool:
    """Rebuild the fixed Legacy palette. Returns whether it changed, so the caller
    sets it again only on the widgets that keep Classic while parked."""
    global _palette
    previous: QPalette | None = _palette
    _palette = _build_classic_palette()
    return previous is not None and _palette != previous


def reapply_classic_palette(root: QWidget) -> None:
    """Set the current Classic palette again wherever apply_classic set it in
    ``root``'s tree (its root and its separate windows); the style stays."""
    for widget in (root, *root.findChildren(QWidget)):
        prior = widget.property(PRIOR_PROPERTY)
        if is_classic(widget) and isinstance(prior, _Prior) and prior.palette_set:
            widget.setPalette(_widget_palette(widget))


def _widget_palette(widget: QWidget) -> QPalette:
    is_viewport: bool = isinstance(widget.parentWidget(), QAbstractItemView) and widget.parentWidget().viewport() is widget
    if not isinstance(widget, QAbstractItemView) and not is_viewport:
        return classic_palette()
    palette: QPalette = QPalette(classic_palette())
    # Unavailable lists still represent white list fields, not grey dialog faces.
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, QColor(BASE_COLOUR))
    return palette


def _build_classic_palette() -> QPalette:
    face, base, text = QColor(FACE_COLOUR), QColor(BASE_COLOUR), QColor(TEXT_COLOUR)
    # QPalette(button, window) derives the bevel shades (light, mid, dark, shadow) from the face.
    palette = QPalette(face, face)
    roles = QPalette.ColorRole
    for role, colour in ((roles.WindowText, text), (roles.Text, text), (roles.ButtonText, text),
                         (roles.Base, base), (roles.AlternateBase, face.lighter(108)),
                         (roles.ToolTipBase, QColor(TOOLTIP_COLOUR)), (roles.ToolTipText, text),
                         (roles.PlaceholderText, QColor(DISABLED_TEXT_COLOUR)),
                         (roles.BrightText, base)):
        palette.setColor(role, colour)
    disabled = QPalette.ColorGroup.Disabled
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        palette.setColor(disabled, role, QColor(DISABLED_TEXT_COLOUR))
    palette.setColor(disabled, roles.Base, face)
    system = classic_style().standardPalette()
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive, disabled):
        for role in (roles.Highlight, roles.HighlightedText, roles.Link, roles.LinkVisited):
            palette.setColor(group, role, system.color(group, role))
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        palette.setColor(group, roles.Highlight, QColor(HIGHLIGHT_COLOUR))
        palette.setColor(group, roles.HighlightedText, base)
    return palette


def mark_exempt(widget: QWidget) -> None:
    widget.setProperty(EXEMPT_PROPERTY, True)


def mark_legacy_owned(widget: QWidget) -> None:
    widget.setProperty(OWNER_PROPERTY, LEGACY_OWNER)


def is_exempt(widget: QWidget) -> bool:
    """A tree Classic never enters: the workspace stack, a Modern tree, or one
    a theme batch has queued for Modern and not yet themed."""
    return (bool(widget.property(EXEMPT_PROPERTY)) or widget.property(THEME_PROPERTY) == "modern"
            or bool(widget.property(THEME_PENDING_PROPERTY)))


def _is_in_exempt_tree(widget: QWidget) -> bool:
    current = widget
    while current is not None:
        if is_exempt(current):
            return True
        current = current.parentWidget()
    return False


def _is_deferred_window(widget: QWidget) -> bool:
    """A hidden separate window not yet Classic waits for its own show (a menu,
    a popup, a new dialog: TopLevels styles it then). A hidden dialog already
    Classic (a dialog inside a dialog) is entered like the rest of the tree;
    a closed menu, even a Classic one, waits for its next show (§5.2)."""
    is_classic_dialog = is_classic(widget) and widget.windowType() in DIALOG_WINDOW_TYPES
    return widget.isWindow() and not widget.isVisible() and not is_classic_dialog


def is_classic(widget: QWidget) -> bool:
    return widget.property(THEME_PROPERTY) == CLASSIC_MARK


def is_legacy_owned(widget: QWidget) -> bool:
    """True when the widget, or an ancestor, is a root the Legacy shell owns (§5.3)."""
    current = widget
    while current is not None:
        if current.property(OWNER_PROPERTY) == LEGACY_OWNER:
            return True
        current = current.parentWidget()
    return False


def _style_widget(widget: QWidget, palette: bool) -> None:
    """The per-widget step: record the prior state once, then set the Classic
    style and, on a root or a separate window, the Classic palette (a palette
    does not propagate into a separate window)."""
    is_viewport: bool = isinstance(widget.parentWidget(), QAbstractItemView) and widget.parentWidget().viewport() is widget
    set_palette = palette or widget.isWindow() or isinstance(widget, QAbstractItemView) or is_viewport
    viewport_role: QPalette.ColorRole | None = (widget.viewport().backgroundRole()
        if isinstance(widget, QAbstractItemView) else None)
    had_style = widget.testAttribute(Qt.WidgetAttribute.WA_SetStyle)
    widget.setProperty(PRIOR_PROPERTY, _Prior(
        had_style, widget.style() if had_style else None,
        widget.testAttribute(Qt.WidgetAttribute.WA_SetPalette), QPalette(widget.palette()), set_palette, viewport_role))
    widget.setProperty(THEME_PROPERTY, CLASSIC_MARK)
    widget.setStyle(classic_style())
    if set_palette:
        widget.setPalette(_widget_palette(widget))
    if isinstance(widget, QAbstractItemView):
        # Scroll-area viewports can inherit the pane's face background role.
        widget.viewport().setBackgroundRole(QPalette.ColorRole.Base)


def restyle_unstyled_descendants(root: QWidget) -> list[QWidget]:
    """Style the descendants of a Classic tree that were built or shown while
    nothing watched it (Legacy away, or a swap running), as TopLevels would
    have. One flat listing (the docks hold about three thousand widgets); only
    a widget not yet Classic pays the walk up to ``root``. Returns the widgets
    styled."""
    styled: list[QWidget] = []
    for widget in root.findChildren(QWidget):
        if is_classic(widget) or _is_left_out(widget, root):
            continue
        styled.extend(apply_classic(widget, palette=False, skip_hidden_windows=True))
    return styled


def _is_left_out(widget: QWidget, root: QWidget) -> bool:
    """True when the widget, or an ancestor below ``root``, is exempt or a
    deferred window: the same two rules apply_classic's walk applies."""
    current = widget
    while current is not None and current is not root:
        if is_exempt(current) or _is_deferred_window(current):
            return True
        current = current.parentWidget()
    return False


def apply_classic(root: QWidget, *, palette: bool = True, skip_hidden_windows: bool = False) -> list[QWidget]:
    """Style ``root`` and its descendants, skipping exempt subtrees and widgets
    already Classic. The root gets the palette when ``palette``; every
    separate window in the walk always does. With ``skip_hidden_windows`` a
    deferred window below the root (_is_deferred_window: a closed menu) and
    its subtree are left for TopLevels to style when first shown: the shared
    chrome's thirty menus cost a swap more than everything else in it.
    Returns the widgets styled."""
    styled: list[QWidget] = []
    pending = [root]
    first = True
    while pending:
        widget = pending.pop()
        is_deferred = skip_hidden_windows and widget is not root and _is_deferred_window(widget)
        if is_exempt(widget) or is_deferred:
            first = False
            continue
        if not is_classic(widget):
            _style_widget(widget, palette and first)
            styled.append(widget)
        first = False
        # setStyle can materialise helpers (combo popups): list children after it.
        pending.extend(widget.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly))
    return styled


def _unstyle_widget(widget: QWidget) -> None:
    prior = widget.property(PRIOR_PROPERTY)
    widget.setProperty(THEME_PROPERTY, None)
    widget.setProperty(PRIOR_PROPERTY, None)
    if not isinstance(prior, _Prior):
        return
    # setStyle(None) gives the application's style back and clears WA_SetStyle,
    # so the widget follows a later application style again.
    if isinstance(widget, QAbstractItemView) and prior.viewport_role is not None:
        widget.viewport().setBackgroundRole(prior.viewport_role)
    widget.setStyle(prior.style if prior.had_style else None)
    if prior.had_palette:
        widget.setPalette(prior.palette)
    elif prior.palette_set:
        widget.setPalette(QPalette())     # an empty resolve mask clears WA_SetPalette
    widget.update()


WINDOW_PALETTE_PROPERTY = "tedClassicWindowPalette"   # the main window's palette before Legacy mounted


def apply_classic_palette(window: QWidget) -> None:
    """The Classic palette alone on the main window, while Legacy is mounted.
    Docks and the status bar do not fill their own background, so the main
    window's face shows through them and between them; under the OS dark
    scheme that face is dark. The window keeps the application's style."""
    if window.property(WINDOW_PALETTE_PROPERTY) is not None:
        return
    had_palette = window.testAttribute(Qt.WidgetAttribute.WA_SetPalette)
    window.setProperty(WINDOW_PALETTE_PROPERTY, _Prior(False, None, had_palette, QPalette(window.palette()), True))
    window.setPalette(classic_palette())


def remove_classic_palette(window: QWidget) -> None:
    prior = window.property(WINDOW_PALETTE_PROPERTY)
    if not isinstance(prior, _Prior):
        return
    window.setProperty(WINDOW_PALETTE_PROPERTY, None)
    window.setPalette(prior.palette if prior.had_palette else QPalette())


def remove_classic(root: QWidget) -> list[QWidget]:
    """Restore every Classic widget of ``root``'s tree to its recorded state.
    A Legacy-owned tree inside it (the status panes, the profile combo in the
    menu bar) keeps Classic, as the docks do (§5.3)."""
    restored: list[QWidget] = []
    pending = [root]
    while pending:
        widget = pending.pop()
        if is_exempt(widget):            # never styled, so never walked (Modern's trees are large)
            continue
        if widget is not root and widget.property(OWNER_PROPERTY) == LEGACY_OWNER:
            continue
        pending.extend(widget.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly))
        if is_classic(widget):
            _unstyle_widget(widget)
            restored.append(widget)
    return restored


def _walk(root: QWidget, exempt: tuple[QWidget, ...]) -> Iterator[QWidget]:
    skipped: set[QWidget] = set()
    for widget in exempt:
        if widget is not None:
            skipped.add(widget)
            skipped.update(widget.findChildren(QWidget))
    for widget in (root, *root.findChildren(QWidget)):
        if widget in skipped or bool(widget.property(EXEMPT_PROPERTY)) or widget.property(THEME_PROPERTY) == "modern":
            continue
        yield widget


def classic_widgets(root: QWidget, exempt: tuple[QWidget, ...] = ()) -> list[QWidget]:
    """The non-exempt widgets of root's tree whose actual style is NOT the Classic style."""
    return [widget for widget in _walk(root, exempt) if not has_classic_style(widget)]


def unclassic_widgets(root: QWidget, exempt: tuple[QWidget, ...] = ()) -> list[QWidget]:
    """The non-exempt widgets of root's tree whose actual style IS the Classic style."""
    return [widget for widget in _walk(root, exempt) if has_classic_style(widget)]


def _belongs_to(widget: QWidget, window: QWidget) -> bool:
    """True when the widget's parent chain, or its transient parent, leads to ``window``."""
    current = widget.parentWidget()
    while current is not None:
        if current is window:
            return True
        current = current.parentWidget()
    handle = widget.windowHandle()
    transient = handle.transientParent() if handle is not None else None
    return transient is not None and transient is window.windowHandle()


class TopLevels(QObject):
    """The main window's top-level windows follow the mounted shell (§5.3):
    styled after each Legacy mount (style_windows) and when polished or
    shown under Legacy, unstyled at each Legacy unmount. Windows inside Legacy-owned trees are
    never tracked here; as children of Classic widgets they are styled with
    their tree.

    The application filter runs only between start_watching (after a swap to
    Legacy settles) and stop_watching (the start of Legacy's unmount): Modern
    never pays it, and a swap does not pay a Python call per event."""

    def __init__(self, window: QWidget) -> None:
        super().__init__(window)
        self.window = window
        self.classic = False
        # The top-level windows this object styled, by C++ pointer: the
        # destroyed signal carries a plain QObject wrapper, never the widget's.
        self._styled: dict[int, weakref.ref] = {}
        # Windows whose destroyed signal already reaches _forget: connected
        # once per window lifetime, however many swaps restyle it.
        self._watching: set[int] = set()
        self.is_watching = False

    def _candidates(self, *, include_hidden_dialogs: bool) -> list[QWidget]:
        """The main window's top-level windows outside Legacy's trees: the open
        ones, and with ``include_hidden_dialogs`` the hidden dialogs and tool
        windows. Hidden popups (menus, combo lists, tooltips) are most of the
        application's top-level widgets and are left out: a menu is styled
        as it opens (aboutToShow), a combo list with its combo."""
        candidates: list[QWidget] = []
        for widget in QApplication.topLevelWidgets():
            is_listed = widget.isVisible() or (include_hidden_dialogs and widget.windowType() in DIALOG_WINDOW_TYPES)
            if is_listed and self._is_candidate(widget):
                candidates.append(widget)
        return candidates

    def _is_candidate(self, widget: QWidget) -> bool:
        """A window of the main window itself: parented to it (or to a dialog
        of it), or parentless and tied to it. A window parented to another
        widget (a combo's list, a tool button's menu) follows that widget
        instead (_style_arrived): a Modern tree built while Legacy is mounted
        (the idle prebuild) is not themed yet, and its popups must never take
        Classic."""
        is_other_window = widget is not self.window and shiboken6.isValid(widget)
        return (is_other_window and self._is_window_owned(widget) and _belongs_to(widget, self.window)
                and not is_legacy_owned(widget) and not is_exempt(widget))

    def _is_window_owned(self, widget: QWidget) -> bool:
        """Parented to the main window or to nothing, directly or through a
        chain of dialogs (a dialog opened from a dialog); never through a
        Modern-themed dialog, whose own dialogs stay Modern."""
        owner = widget.parentWidget()
        while owner is not None and owner is not self.window:
            is_dialog = owner.isWindow() and owner.windowType() in DIALOG_WINDOW_TYPES
            if not is_dialog or is_exempt(owner):
                return False
            owner = owner.parentWidget()
        return True

    def _watch_menus(self, menus: list[QMenu]) -> None:
        """Connect aboutToShow once per menu (the mark is a property, so it dies
        with the menu). Only the menu bar's own menus are listed at mount
        (walking every submenu's actions cost more than the rest of
        TopLevels); a submenu is connected when its parent opens."""
        for menu in menus:
            if not menu.property(MENU_WATCHED_PROPERTY):
                menu.setProperty(MENU_WATCHED_PROPERTY, True)
                menu.aboutToShow.connect(self._on_menu_about_to_show)

    def _on_menu_about_to_show(self) -> None:
        menu = self.sender()
        assert isinstance(menu, QMenu), "only _watch_menus connects this slot, to menus"
        if not self.classic:      # the connections stay while Modern is mounted; a menu opens plain there
            return
        self._watch_menus([action.menu() for action in menu.actions() if action.menu() is not None])
        if self._is_candidate(menu):
            self._style_window(menu)

    def start_watching(self) -> None:
        if not self.is_watching:
            QApplication.instance().installEventFilter(self)
            self.is_watching = True

    def stop_watching(self) -> None:
        if self.is_watching:
            QApplication.instance().removeEventFilter(self)
            self.is_watching = False

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        # Called for every event in the application: the type test comes first.
        kind = event.type()
        if kind != QEvent.Type.Polish and kind != QEvent.Type.Show:
            return False
        if isinstance(watched, QWidget) and self.classic and not is_classic(watched):
            self._style_arrived(watched)
        return False

    def _style_arrived(self, widget: QWidget) -> None:
        """A widget polished or shown under Legacy takes Classic when its owner
        is Classic (a control's context menu; a completer popup, which has no
        parent and names its line edit as focus proxy), when it is a dock tab
        strip QMainWindow made (it shows only Legacy's docks), or when it is
        another window of the main window (a dialog, a QMenu(window)). A
        window outside Legacy's trees is tracked, so unmount removes it."""
        parent = widget.parentWidget()
        owner = parent if parent is not None else widget.focusProxy()
        # A Classic owner inside a Modern or pending-Modern tree (a dialog a
        # theme batch has queued) does not pass Classic on.
        is_in_modern_tree = is_exempt(widget) or (owner is not None and _is_in_exempt_tree(owner))
        if is_in_modern_tree:
            return
        is_owner_classic = owner is not None and is_classic(owner)
        is_dock_tab_strip = isinstance(widget, QTabBar) and parent is self.window
        is_own_top_level = widget.isWindow() and self._is_candidate(widget)
        if not (is_owner_classic or is_dock_tab_strip or is_own_top_level):
            return
        if widget.isWindow() and not is_legacy_owned(widget):
            self._style_window(widget)
        else:
            apply_classic(widget, palette=False, skip_hidden_windows=True)

    def _style_window(self, widget: QWidget) -> None:
        if not is_classic(widget):
            apply_classic(widget, skip_hidden_windows=True)      # its closed menus wait for their show
            pointer = shiboken6.getCppPointer(widget)[0]
            self._styled[pointer] = weakref.ref(widget)
            if pointer not in self._watching:
                # Drop the entry when the window goes, not only at the next unmount.
                self._watching.add(pointer)
                widget.destroyed.connect(self._forget)

    def _forget(self, destroyed: QObject) -> None:
        pointer = shiboken6.getCppPointer(destroyed)[0]
        self._styled.pop(pointer, None)
        self._watching.discard(pointer)

    def mount(self) -> None:
        """Legacy mounted: style each menu bar menu as it opens. The open
        windows and hidden dialogs wait for style_windows, which the shell
        runs once the swap ends (at once outside a swap): a swap's timing
        then never pays the scan of every top-level widget."""
        self.classic = True
        bar_menus = [action.menu() for action in self.window.menuBar().actions() if action.menu() is not None]
        self._watch_menus(bar_menus)

    def style_windows(self) -> None:
        """Style the open windows and hidden dialogs of the main window, and
        the children added meanwhile to windows already Classic; the Legacy
        shell runs it after each mount, once the swap ends."""
        for widget in self._candidates(include_hidden_dialogs=True):
            if is_classic(widget):
                # A dialog inside it is scanned with it (_is_left_out enters hidden Classic windows).
                restyle_unstyled_descendants(widget)
            else:
                self._style_window(widget)

    def unmount(self) -> None:
        """Legacy unmounted (or rolled back): remove Classic from every window
        this object styled, open or hidden, and from any open one it did not."""
        self.stop_watching()
        self.classic = False
        windows = {id(widget): widget for widget in self._candidates(include_hidden_dialogs=False)}
        for ref in self._styled.values():
            widget = ref()
            if widget is not None and shiboken6.isValid(widget) and not is_legacy_owned(widget):
                windows[id(widget)] = widget
        self._styled.clear()
        for widget in windows.values():
            if is_classic(widget):
                remove_classic(widget)

    def tracked(self) -> list[QWidget]:
        return [widget for widget in (ref() for ref in self._styled.values())
                if widget is not None and shiboken6.isValid(widget)]
