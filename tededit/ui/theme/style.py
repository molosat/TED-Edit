"""ModernStyle: a QProxyStyle over Fusion that reads the tokens."""

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QProxyStyle, QStyle, QStyleFactory

from .tokens import tokens as make_tokens

_STYLES = {}
_PM = QStyle.PixelMetric
_ANIMATION_DURATION = QStyle.StyleHint.SH_Widget_Animation_Duration


class ModernStyle(QProxyStyle):
    def __init__(self, tokens):
        super().__init__(QStyleFactory.create("Fusion"))
        self.tokens = tokens
        self._metrics = {
            _PM.PM_DefaultFrameWidth: 1,
            _PM.PM_ButtonMargin: tokens.spacing[3],
            _PM.PM_LayoutHorizontalSpacing: tokens.spacing[3],
            _PM.PM_LayoutVerticalSpacing: tokens.spacing[3],
            _PM.PM_ToolBarIconSize: 20,
            _PM.PM_SmallIconSize: 16,
            _PM.PM_FocusFrameHMargin: tokens.radii["small"],
        }

    def pixelMetric(self, metric, option=None, widget=None):
        if metric in self._metrics:
            return self._metrics[metric]
        return super().pixelMetric(metric, option, widget)

    def styleHint(self, hint, option=None, widget=None, data=None):
        # No animated effects beyond the shell's own property animations (§5).
        if hint == _ANIMATION_DURATION:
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
