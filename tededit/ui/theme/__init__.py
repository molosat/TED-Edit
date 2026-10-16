"""Apply the Modern theme to one widget tree; Legacy is never touched (§5, §8.6)."""

from PySide6.QtWidgets import QWidget

from .qss import stylesheet
from .style import modern_style
from .tokens import tokens as make_tokens

THEME_PROPERTY = "tedTheme"


def themed(widget, variant="dark"):
    widget.setProperty(THEME_PROPERTY, "modern")
    widget.setProperty("tedThemeVariant", variant)
    widget.setStyle(modern_style(variant))
    return widget


def apply_theme(root, variant="dark"):
    tokens = make_tokens(variant)
    style = modern_style(variant)
    for widget in (root, *root.findChildren(QWidget)):
        themed(widget, variant)
    root.setPalette(style.qpalette())
    root.setAutoFillBackground(True)
    root.setStyleSheet(stylesheet(tokens))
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
