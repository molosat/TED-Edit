"""Apply the Modern theme to one widget tree; Legacy is never touched (§5, §8.6)."""

from contextlib import contextmanager

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget

from .qss import stylesheet
from .style import modern_style
from .tokens import tokens as make_tokens

THEME_PROPERTY = "tedTheme"
_pending = None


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
    finally:
        _pending = None
    for root, (variant, _independent) in pending.items():
        parent = root.parentWidget()
        while parent is not None and pending.get(parent, (None,))[0] != variant:
            parent = parent.parentWidget()
        if parent is None:
            apply_theme(root, variant)
    for root, (variant, independent) in pending.items():
        if independent:
            apply_theme(root, variant, independent=True)


def themed(widget, variant="dark"):
    if widget.property(THEME_PROPERTY) == "modern" and widget.property("tedThemeVariant") == variant:
        return widget
    widget.setProperty(THEME_PROPERTY, "modern")
    widget.setProperty("tedThemeVariant", variant)
    parent = widget.parentWidget()
    # Let Qt inherit the ownership root's proxy style. Explicit styles on
    # every descendant force separate style propagation/polish on construction.
    if widget.isWindow() or parent is None or parent.property("tedThemeVariant") != variant:
        widget.setStyle(modern_style(variant))
    return widget


def apply_theme(root, variant="dark", *, independent=False):
    """Theme a new tree; independent roots retain QSS when reparented."""
    tokens = make_tokens(variant)
    if _pending is not None:
        previous = _pending.get(root, (None, False))
        _pending[root] = variant, independent or previous[1]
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
        for child in root.findChildren(QWidget):
            if child.property("tedThemeVariant") != variant:
                apply_theme(child, variant)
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
