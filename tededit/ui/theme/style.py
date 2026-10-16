"""ModernStyle: a QProxyStyle over Fusion that reads the tokens."""

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QProxyStyle, QStyle, QStyleFactory

from .tokens import tokens as make_tokens

_STYLES = {}


class ModernStyle(QProxyStyle):
    def __init__(self, tokens):
        super().__init__(QStyleFactory.create("Fusion"))
        self.tokens = tokens

    def pixelMetric(self, metric, option=None, widget=None):
        s, r = self.tokens.spacing, self.tokens.radii
        overrides = {
            QStyle.PixelMetric.PM_DefaultFrameWidth: 1,
            QStyle.PixelMetric.PM_ButtonMargin: s[3],
            QStyle.PixelMetric.PM_LayoutHorizontalSpacing: s[3],
            QStyle.PixelMetric.PM_LayoutVerticalSpacing: s[3],
            QStyle.PixelMetric.PM_ToolBarIconSize: 20,
            QStyle.PixelMetric.PM_SmallIconSize: 16,
            QStyle.PixelMetric.PM_FocusFrameHMargin: r["small"],
        }
        if metric in overrides:
            return overrides[metric]
        return super().pixelMetric(metric, option, widget)

    def styleHint(self, hint, option=None, widget=None, data=None):
        # No animated effects beyond the shell's own property animations (§5).
        if hint in (QStyle.StyleHint.SH_Widget_Animation_Duration,):
            return 0
        return super().styleHint(hint, option, widget, data)

    def qpalette(self):
        p = self.tokens.palette
        palette = QPalette()
        for role, colour in ((QPalette.ColorRole.Window, p.window), (QPalette.ColorRole.Base, p.surface),
                             (QPalette.ColorRole.AlternateBase, p.surface_raised),
                             (QPalette.ColorRole.Button, p.surface_raised), (QPalette.ColorRole.Text, p.text),
                             (QPalette.ColorRole.WindowText, p.text), (QPalette.ColorRole.ButtonText, p.text),
                             (QPalette.ColorRole.PlaceholderText, p.text_muted),
                             (QPalette.ColorRole.Highlight, p.accent),
                             (QPalette.ColorRole.HighlightedText, p.accent_text),
                             (QPalette.ColorRole.ToolTipBase, p.surface_raised),
                             (QPalette.ColorRole.ToolTipText, p.text), (QPalette.ColorRole.Mid, p.border)):
            palette.setColor(role, QColor(colour))
        palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(p.text_muted))
        palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(p.text_muted))
        return palette


def modern_style(variant="dark"):
    style = _STYLES.get(variant)
    if style is None:
        style = ModernStyle(make_tokens(variant))
        app = QApplication.instance()
        if app is not None:
            style.setParent(app)   # outlives every themed widget
        _STYLES[variant] = style
    return style
