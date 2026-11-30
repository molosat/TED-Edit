"""ModernStyle: a QProxyStyle over Fusion that reads the tokens."""

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QProxyStyle, QStyle, QStyleFactory, QStyleOption,
                               QStyleOptionComboBox, QStyleOptionComplex, QStyleOptionSpinBox, QWidget)

from .icons import paint_icon
from .tokens import FOCUS_RING_WIDTH_PX, Tokens, tokens as make_tokens

_STYLES = {}
_PM = QStyle.PixelMetric
_ANIMATION_DURATION = QStyle.StyleHint.SH_Widget_Animation_Duration
_PE = QStyle.PrimitiveElement
_CC = QStyle.ComplexControl
_STATE = QStyle.StateFlag
# Glyphs drawn from the icon set in the token colours (§5: no stock-styled
# widget): the steppers, the drop and menu arrows, check boxes and radios.
_UP = (_PE.PE_IndicatorSpinUp, _PE.PE_IndicatorSpinPlus, _PE.PE_IndicatorArrowUp)
_DOWN = (_PE.PE_IndicatorSpinDown, _PE.PE_IndicatorSpinMinus, _PE.PE_IndicatorArrowDown)
INDICATOR = 16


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
            _PM.PM_IndicatorWidth: INDICATOR,
            _PM.PM_IndicatorHeight: INDICATOR,
            _PM.PM_ExclusiveIndicatorWidth: INDICATOR,
            _PM.PM_ExclusiveIndicatorHeight: INDICATOR,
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

    def _tokens_for(self, widget: QWidget | None) -> Tokens:
        # A re-theme keeps the proxy it has (theme.themed): the widget's
        # variant property names the colours.
        variant = widget.property("tedThemeVariant") if widget is not None else None
        return make_tokens(variant) if variant in ("dark", "light") else self.tokens

    def drawPrimitive(self, element: QStyle.PrimitiveElement, option: QStyleOption, painter: QPainter,
                      widget: QWidget | None = None) -> None:
        if element in _UP or element in _DOWN:
            p = self._tokens_for(widget).palette
            enabled = bool(option.state & _STATE.State_Enabled)
            # The chevron is the middle 10/24 of its box: a 14 px box draws
            # a 6 px chevron, centred on Qt's (often narrower) arrow rect.
            rect = QRectF(option.rect)
            side = 14.
            glyph = QRectF(rect.center().x() - side/2, rect.center().y() - side/2, side, side)
            paint_icon(painter, "up" if element in _UP else "down", glyph,
                       p.text if enabled else p.text_muted, 1.6)
            return
        if element == _PE.PE_IndicatorCheckBox:
            self._draw_check(option, painter, widget)
            return
        if element == _PE.PE_IndicatorRadioButton:
            self._draw_radio(option, painter, widget)
            return
        super().drawPrimitive(element, option, painter, widget)

    def drawComplexControl(self, control: QStyle.ComplexControl, option: QStyleOptionComplex, painter: QPainter,
                           widget: QWidget | None = None) -> None:
        # Spin boxes and combos are drawn here whole, frame and all: the
        # sheet leaves them native (a sheet border would make Qt draw stock
        # bevelled stepper and drop-down buttons around the glyphs).
        if control == _CC.CC_SpinBox:
            self._draw_spin_box(option, painter, widget)
            return
        if control == _CC.CC_ComboBox:
            self._draw_combo(option, painter, widget)
            return
        super().drawComplexControl(control, option, painter, widget)

    def _field(self, option: QStyleOptionComplex, painter: QPainter, widget: QWidget | None,
               fill: str | None = None) -> Tokens:
        """A text field's rounded frame: surface fill, border in the focus,
        hover or rest colour; returns the tokens."""
        t = self._tokens_for(widget)
        p = t.palette
        state = option.state
        enabled = bool(state & _STATE.State_Enabled)
        has_focus: bool = bool(state & _STATE.State_HasFocus)
        if has_focus:
            border = p.focus
        elif state & _STATE.State_MouseOver and enabled:
            border = p.accent
        else:
            border = p.border
        painter.setRenderHint(painter.RenderHint.Antialiasing)
        border_width_px: int = FOCUS_RING_WIDTH_PX if has_focus else 1
        painter.setPen(QPen(QColor(border), border_width_px))
        painter.setBrush(QColor(fill or (p.surface_raised if enabled else p.window)))
        inset_px: float = border_width_px / 2
        frame: QRectF = QRectF(option.rect).adjusted(inset_px, inset_px, -inset_px, -inset_px)
        painter.drawRoundedRect(frame, t.radii["small"], t.radii["small"])
        return t

    def _draw_spin_box(self, option: QStyleOptionSpinBox, painter: QPainter, widget: QWidget | None) -> None:
        painter.save()
        t = self._field(option, painter, widget)
        p = t.palette
        if option.buttonSymbols != QAbstractSpinBox.ButtonSymbols.NoButtons:
            up = self.subControlRect(_CC.CC_SpinBox, option, QStyle.SubControl.SC_SpinBoxUp, widget)
            down = self.subControlRect(_CC.CC_SpinBox, option, QStyle.SubControl.SC_SpinBoxDown, widget)
            painter.setRenderHint(painter.RenderHint.Antialiasing, False)
            painter.setPen(QColor(p.border))
            painter.drawLine(up.left(), option.rect.top() + 3, up.left(), option.rect.bottom() - 3)
            enabled = bool(option.state & _STATE.State_Enabled)
            for rect, glyph, flag, sub in ((up, "up", QAbstractSpinBox.StepEnabledFlag.StepUpEnabled,
                                            QStyle.SubControl.SC_SpinBoxUp),
                                           (down, "down", QAbstractSpinBox.StepEnabledFlag.StepDownEnabled,
                                            QStyle.SubControl.SC_SpinBoxDown)):
                if (option.activeSubControls & sub and option.state & _STATE.State_MouseOver
                        and option.stepEnabled & flag):
                    painter.fillRect(rect.adjusted(1, 1, -1, -1), QColor(p.rail_active))
                live = enabled and bool(option.stepEnabled & flag)
                side = min(14., rect.height() + 4.)
                box = QRectF(rect.center().x() - side/2 + .5, rect.center().y() - side/2 + .5, side, side)
                paint_icon(painter, glyph, box, p.text if live else p.text_muted, 1.6)
        painter.restore()

    def _draw_combo(self, option: QStyleOptionComboBox, painter: QPainter, widget: QWidget | None) -> None:
        painter.save()
        t = self._tokens_for(widget)
        fill = None if option.editable else t.palette.surface_raised
        if not option.state & _STATE.State_Enabled:
            fill = t.palette.window
        t = self._field(option, painter, widget, fill)
        p = t.palette
        if option.subControls & QStyle.SubControl.SC_ComboBoxArrow:
            arrow = self.subControlRect(_CC.CC_ComboBox, option, QStyle.SubControl.SC_ComboBoxArrow, widget)
            side = 14.
            box = QRectF(arrow.center().x() - side/2 + .5, arrow.center().y() - side/2 + .5, side, side)
            paint_icon(painter, "down", box, p.text if option.state & _STATE.State_Enabled else p.text_muted, 1.6)
        painter.restore()

    def _box(self, option: QStyleOption) -> QRectF:
        rect = QRectF(option.rect)
        side = min(rect.width(), rect.height(), float(INDICATOR))
        return QRectF(rect.center().x() - side/2 + .5, rect.center().y() - side/2 + .5, side - 1, side - 1)

    def _draw_check(self, option: QStyleOption, painter: QPainter, widget: QWidget | None) -> None:
        t = self._tokens_for(widget)
        p = t.palette
        state = option.state
        on, partial = bool(state & _STATE.State_On), bool(state & _STATE.State_NoChange)
        enabled = bool(state & _STATE.State_Enabled)
        box = self._box(option)
        painter.save()
        painter.setRenderHint(painter.RenderHint.Antialiasing)
        border = p.focus if state & _STATE.State_HasFocus else p.accent if (on or partial) else p.track
        painter.setPen(QPen(QColor(border if enabled else p.border), 1))
        painter.setBrush(QColor(p.accent if (on or partial) and enabled else p.surface))
        painter.drawRoundedRect(box, t.radii["small"], t.radii["small"])
        if on or partial:
            pen = QPen(QColor(p.accent_text if enabled else p.text_muted), 1.8)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            x, y, w, h = box.x(), box.y(), box.width(), box.height()
            path = QPainterPath()
            if partial:
                path.moveTo(x + w*.27, y + h*.5)
                path.lineTo(x + w*.73, y + h*.5)
            else:
                path.moveTo(x + w*.24, y + h*.52)
                path.lineTo(x + w*.43, y + h*.71)
                path.lineTo(x + w*.77, y + h*.31)
            painter.drawPath(path)
        painter.restore()

    def _draw_radio(self, option: QStyleOption, painter: QPainter, widget: QWidget | None) -> None:
        p = self._tokens_for(widget).palette
        state = option.state
        on, enabled = bool(state & _STATE.State_On), bool(state & _STATE.State_Enabled)
        box = self._box(option)
        painter.save()
        painter.setRenderHint(painter.RenderHint.Antialiasing)
        border = p.focus if state & _STATE.State_HasFocus else p.accent if on else p.track
        painter.setPen(QPen(QColor(border if enabled else p.border), 1))
        painter.setBrush(QColor(p.surface))
        painter.drawEllipse(box)
        if on:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(p.accent if enabled else p.text_muted))
            painter.drawEllipse(box.adjusted(box.width()*.27, box.height()*.27, -box.width()*.27, -box.height()*.27))
        painter.restore()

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
