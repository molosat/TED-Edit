"""Apply the Modern theme to one widget tree (§5, §8.6). Legacy is styled by
ui/classic/style.py, never by this module."""

from contextlib import contextmanager

import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDockWidget, QWidget

from .qss import stylesheet
from .style import modern_style
from .tokens import tokens as make_tokens

THEME_PROPERTY = "tedTheme"
# Set on a root apply_theme queued inside theme_batch, until the batch themes it:
# the Classic style (classic.style.is_exempt) must treat the tree as Modern already.
THEME_PENDING_PROPERTY = "tedThemePending"
# DwmSetWindowAttribute ids for the window caption (set_title_bar_dark).
DWMWA_USE_IMMERSIVE_DARK_MODE = 20   # Windows 10 20H1 and later
DWMWA_CAPTION_COLOR = 35             # Windows 11
DWMWA_TEXT_COLOR = 36                # Windows 11
DWM_COLOR_DEFAULT = 0xFFFFFFFF       # "the system's colour" for the two above
_pending = None
# The variant a tree gets when its caller names none (Decision 14, D10): the
# Modern shell sets it to the session's theme, so widgets built later (pages,
# hints, toasts, the palette) match the shell without passing it everywhere.
_default_variant = "dark"


def default_variant():
    return _default_variant


def set_default_variant(variant):
    global _default_variant
    make_tokens(variant)   # validates the name
    _default_variant = variant


def _resolve(widget, variant):
    if variant is not None:
        return variant
    parent = widget.parentWidget()
    inherited = parent.property("tedThemeVariant") if parent is not None else None
    return inherited or _default_variant


@contextmanager
def theme_batch():
    """Theme completed ownership trees, once, after nested factories finish.

    Qt widget construction runs on the UI thread. Nested batches share the
    outer queue; a failed constructor leaves cleanup to its allocation owner.
    """
    global _pending
    if _pending is not None:
        yield
        return
    pending = _pending = {}
    try:
        yield
    except BaseException:
        _pending = None
        _clear_pending_marks(pending)
        raise
    _pending = None
    try:
        _theme_pending_roots(pending)
    finally:
        _clear_pending_marks(pending)    # a root a failure left unthemed must not stay Classic-exempt


def _theme_pending_roots(pending: dict[QWidget, tuple[str, bool]]) -> None:
    """Theme the roots a batch queued. A root deleted before the batch ended
    is skipped; each mark is cleared just before its root's turn. A nested
    root may lose its mark before its queued ancestor's walk themes it, but
    stays exempt meanwhile: Classic checks the whole ancestor chain."""
    live_roots = {root: entry for root, entry in pending.items() if shiboken6.isValid(root)}
    for root, (variant, _independent) in live_roots.items():
        root.setProperty(THEME_PENDING_PROPERTY, None)
        parent = root.parentWidget()
        while parent is not None and live_roots.get(parent, (None,))[0] != variant:
            parent = parent.parentWidget()
        if parent is None:      # a nested root is themed by its queued ancestor's walk instead
            apply_theme(root, variant)
    for root, (variant, independent) in live_roots.items():
        if independent:
            apply_theme(root, variant, independent=True)


def _clear_pending_marks(pending: dict[QWidget, tuple[str, bool]]) -> None:
    for root in pending:
        if shiboken6.isValid(root):
            root.setProperty(THEME_PENDING_PROPERTY, None)


def themed(widget, variant=None):
    variant = _resolve(widget, variant)
    if widget.property(THEME_PROPERTY) == "modern" and widget.property("tedThemeVariant") == variant:
        return widget
    rethemed = widget.property(THEME_PROPERTY) == "modern"
    widget.setProperty(THEME_PROPERTY, "modern")
    widget.setProperty("tedThemeVariant", variant)
    parent = widget.parentWidget()
    # Let Qt inherit the ownership root's proxy style. Explicit styles on
    # every descendant force separate style propagation/polish on construction.
    # A re-theme keeps the proxy style it has: the variants share every metric
    # and hint, the colours come from the sheet, the root palette and the
    # tedThemeVariant property, and setStyle would re-polish the subtree once
    # more before the sheet does.
    if not rethemed and (widget.isWindow() or parent is None or parent.property("tedThemeVariant") != variant):
        widget.setStyle(modern_style(variant))
    return widget


def legacy_hosted(widget: QWidget) -> bool:
    """Whether ``widget`` lives in a dock: only Legacy has docks, and its
    panels keep the stock look even where they share Modern's builders
    (build_control, the Check and Gameplay panels)."""
    parent = widget
    while parent is not None:
        if isinstance(parent, QDockWidget):
            return True
        parent = parent.parentWidget()
    return False


def apply_theme(root, variant=None, *, independent=False):
    """Theme a new tree, or re-theme a themed one to another variant;
    independent roots retain QSS when reparented. A variant of None follows
    the parent's variant, else the default (set_default_variant). A tree
    inside a Legacy dock is left unthemed (legacy_hosted)."""
    variant = _resolve(root, variant)
    tokens = make_tokens(variant)
    if _pending is not None:
        previous = _pending.get(root, (None, False))
        _pending[root] = variant, independent or previous[1]
        root.setProperty(THEME_PENDING_PROPERTY, True)
        return tokens
    root.setProperty(THEME_PENDING_PROPERTY, None)
    if legacy_hosted(root):
        return tokens
    # Callers adding children to a themed tree theme only those new children.
    style = modern_style(variant)
    added = []
    if root.property(THEME_PROPERTY) != "modern" or root.property("tedThemeVariant") != variant:
        widgets = [root]
        while widgets:
            widget = widgets.pop()
            if widget.property(THEME_PROPERTY) == "modern" and widget.property("tedThemeVariant") == variant:
                continue
            themed(widget, variant)
            added.append(widget)
            # setStyle can materialize Qt helpers (notably combo popups).
            # Discover children after styling their parent, without revisiting.
            widgets.extend(widget.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly))
    parent = root.parentWidget()
    needs_sheet = independent or parent is None or parent.property("tedThemeVariant") != variant
    if needs_sheet and root.property("tedThemeSheet") != variant:
        root.setPalette(style.qpalette())
        root.setAutoFillBackground(True)
        root.setStyleSheet(stylesheet(tokens))
        root.setProperty("tedThemeSheet", variant)
        # Installing QSS can create combo popup/scroll helpers after the first
        # walk. Mark only those new subtrees; they inherit the root's style.
        # A descendant carrying a sheet of another variant (built under an
        # unthemed parent, as a page of a dialog is) keeps painting it unless
        # it is re-sheeted too: the walk above only retagged it.
        for child in root.findChildren(QWidget):
            if child.property("tedThemeVariant") != variant:
                apply_theme(child, variant)
            elif child.property("tedThemeSheet") not in (None, variant):
                apply_theme(child, variant, independent=True)
    elif added:
        # Inherited QSS may have cached a non-matching selector before the
        # dynamic theme properties were set. Refresh only the new subtree,
        # including combo views/popups, after every descendant is tagged.
        for widget in added:
            inherited_style = widget.style()
            inherited_style.unpolish(widget)
            inherited_style.polish(widget)
            widget.update()
    return tokens


def retag(root, variant):
    """Mark a themed tree as ``variant`` without polishing it: for a tree about
    to be reparented under a themed parent of that variant, whose reparent
    polish then reads the right properties (the sheet's selectors carry
    tedTheme), so apply_theme afterwards finds nothing to do. A widget
    carrying a sheet of another variant loses it (property and string), so
    the parent's sheet applies instead of the stale colours."""
    for widget in (root, *root.findChildren(QWidget)):
        widget.setProperty(THEME_PROPERTY, "modern")
        widget.setProperty("tedThemeVariant", variant)
        if widget.property("tedThemeSheet") not in (None, variant):
            widget.setProperty("tedThemeSheet", None)
            widget.setStyleSheet("")


def _colorref(colour: str | None) -> int:
    """A "#rrggbb" token as a Win32 COLORREF (0x00bbggrr); None is DWM's
    "use the system default" value."""
    if colour is None:
        return DWM_COLOR_DEFAULT
    red, green, blue = (int(colour[index:index + 2], 16) for index in (1, 3, 5))
    return red | green << 8 | blue << 16


def set_title_bar_dark(window: QWidget, dark: bool, caption: str | None = None, text: str | None = None) -> bool:
    """Ask Windows for a dark or light caption on ``window`` (the Modern
    variant's, Decision 14), painted ``caption`` with ``text`` ("#rrggbb";
    None keeps the system's colour). The dark-mode flag alone does not show
    under an accent-coloured caption, so the Modern shell passes its menu
    bar's colours too. False where that is unavailable (another platform,
    offscreen, an old Windows build)."""
    import sys
    from PySide6.QtGui import QGuiApplication
    if sys.platform != "win32" or QGuiApplication.platformName() != "windows":
        return False
    import ctypes
    try:
        handle = ctypes.c_void_p(int(window.winId()))
        dwm = ctypes.windll.dwmapi
        mode = ctypes.c_int(1 if dark else 0)
        if dwm.DwmSetWindowAttribute(handle, DWMWA_USE_IMMERSIVE_DARK_MODE, ctypes.byref(mode), ctypes.sizeof(mode)):
            return False
        # The colour attributes need Windows 11; an older build keeps the flag.
        for attribute, colour in ((DWMWA_CAPTION_COLOR, caption), (DWMWA_TEXT_COLOR, text)):
            value = ctypes.c_uint(_colorref(colour))
            dwm.DwmSetWindowAttribute(handle, attribute, ctypes.byref(value), ctypes.sizeof(value))
        return True
    except (AttributeError, OSError):
        return False


def system_dark() -> bool:
    """Whether the platform's own scheme is dark (Legacy's caption)."""
    from PySide6.QtGui import QGuiApplication
    return QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark


def unthemed_widgets(root, exempt=()):
    """Every widget in root's tree without the theme property, ignoring the
    exempt subtrees (the window's views) and Qt's own helpers (qt_*)."""
    skipped = set()
    for widget in exempt:
        if widget is not None:
            skipped.add(widget)
            skipped.update(widget.findChildren(QWidget))
    return [widget for widget in (root, *root.findChildren(QWidget))
            if widget not in skipped and not widget.objectName().startswith("qt_")
            and widget.property(THEME_PROPERTY) != "modern"]
