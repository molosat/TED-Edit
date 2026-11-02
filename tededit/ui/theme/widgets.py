"""Token-painted controls used by the Modern editing shell."""

from PySide6.QtCore import QEvent, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (QAbstractButton, QBoxLayout, QComboBox,
                              QHBoxLayout, QLayout, QLineEdit, QPushButton, QSizePolicy,
                              QSlider, QStyle, QStyleOptionFrame, QToolTip, QWidget)

from . import tokens as tk
from . import apply_theme


def _tokens(widget):
    # style() is Qt's stylesheet wrapper under a sheet, so read the variant property.
    return tk.tokens(widget.property("tedThemeVariant") or "dark")


class RailButton(QAbstractButton):
    """A 56 px rail entry: a two-letter mark, the active bar, a deferred dot."""

    def __init__(self, name, key, parent=None):
        super().__init__(parent)
        self.name, self.key = name, key
        self.deferred = False
        self.setCheckable(True)
        self.setToolTip(f"{name} ({key})" if key else name)
        self.setAccessibleName(name)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setObjectName(f"rail{name.replace(' ', '')}")

    def sizeHint(self):
        return QSize(tk.RAIL_WIDTH, 48)

    def paintEvent(self, event):
        t = _tokens(self)
        p = t.palette
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(t.spacing[2], t.spacing[1], -t.spacing[2], -t.spacing[1])
        fill = p.rail_active if self.isChecked() or self.underMouse() else p.rail
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(fill))
        painter.drawRoundedRect(rect, t.radii["medium"], t.radii["medium"])
        if self.isChecked():
            painter.setBrush(QColor(p.accent))
            painter.drawRect(QRectF(0, rect.top() + 6, 3, rect.height() - 12))
        if self.hasFocus():
            painter.setPen(QPen(QColor(p.focus), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect, t.radii["medium"], t.radii["medium"])
        font = QFont(t.font_family)
        font.setPixelSize(t.type_scale["title"])
        painter.setFont(font)
        painter.setPen(QColor(p.text if self.isEnabled() else p.text_muted))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.name[:2])
        if self.deferred:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(p.warning))
            painter.drawEllipse(QRectF(rect.right() - 8, rect.top() + 3, 5, 5))
        painter.end()


class StatusStrip(QWidget):
    """The Modern status bar: ordered text segments painted in one row. A
    segment may carry its own tooltip, shown over that segment only."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.segments = {}
        self.segment_tooltips = {}
        self._tip = None             # (key, rect, text) of the tooltip this strip may be showing
        self.setObjectName("modernStatus")

    def set_segment_tooltip(self, key, text):
        """``key``'s tooltip (no repaint: it is read at the hover only)."""
        self.segment_tooltips[key] = text

    def segment_tooltip(self, key):
        return self.segment_tooltips.get(key, "")

    def _font(self):
        t = _tokens(self)
        font = QFont(t.font_family)
        font.setPixelSize(t.type_scale["caption"])
        return t, font

    def _segment_rects(self):
        """Each shown segment's rectangle, laid out as paintEvent lays it."""
        t, font = self._font()
        metrics = QFontMetrics(font, self)   # the paint device paintEvent measures with
        rects, x = {}, t.spacing[4]
        for key, text in self.segments.items():
            if not text:
                continue
            width = metrics.horizontalAdvance(text)
            rects[key] = QRect(x, 0, width, self.height())
            x += width + t.spacing[6]
        return rects

    def segment_rect(self, key):
        return self._segment_rects().get(key)

    def _hit(self, point):
        """(key, tooltip, rect) of the segment under ``point``; (None, "", None) over none."""
        for key, rect in self._segment_rects().items():
            if rect.contains(point):
                return key, self.segment_tooltips.get(key, ""), rect
        return None, "", None

    def tooltip_at(self, point):
        """The tooltip of the segment under ``point`` ("" over none)."""
        return self._hit(point)[1]

    _LAYOUT_EVENTS = (QEvent.Type.Resize, QEvent.Type.StyleChange, QEvent.Type.FontChange)
    _THEME_PROPERTY = b"tedThemeVariant"

    def _owns_tip(self):
        """Whether the visible tooltip is still the one this strip showed; a
        tip Qt dismissed, or another widget's, clears the state instead."""
        if self._tip is not None and not (QToolTip.isVisible() and QToolTip.text() == self._tip[2]):
            self._tip = None
        return self._tip is not None

    def _hide_tip(self):
        if self._owns_tip():
            QToolTip.hideText()      # the segments moved: the shown rectangle is stale
        self._tip = None

    def event(self, event):
        kind = event.type()
        if kind == QEvent.Type.ToolTip:
            key, text, rect = self._hit(event.pos())
            if text:
                # The segment's rectangle: Qt hides the tip once the pointer leaves it.
                QToolTip.showText(event.globalPos(), text, self, rect)
                self._tip = key, rect, text
            else:
                QToolTip.hideText()
                self._tip = None
                event.ignore()
            return True
        if kind in (QEvent.Type.Leave, QEvent.Type.Hide):
            self._tip = None         # Qt hides the tip itself; this strip no longer owns one
        elif self._tip is not None and (kind in self._LAYOUT_EVENTS or kind == QEvent.Type.DynamicPropertyChange
                                        and bytes(event.propertyName()) == self._THEME_PROPERTY):
            self._hide_tip()
        return super().event(event)

    def set_segment(self, key, text):
        # Readouts repeat on every controller notification; an unchanged
        # segment must not schedule another paint of the window.
        if key in self.segments and self.segments[key] == text:
            return
        self.segments[key] = text
        # Only while this strip shows a tip: an earlier segment's new text can
        # move the tip's segment, whose old rectangle Qt still holds.
        if self._tip is not None and self._owns_tip() and self.segment_rect(self._tip[0]) != self._tip[1]:
            self._hide_tip()
        self.update()

    def segment(self, key):
        return self.segments.get(key, "")

    def sizeHint(self):
        return QSize(400, tk.STATUS_HEIGHT)

    def minimumSizeHint(self):
        return QSize(0, tk.STATUS_HEIGHT)

    def paintEvent(self, event):
        t = _tokens(self)
        p = t.palette
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(p.surface))
        painter.setPen(QColor(p.border))
        painter.drawLine(0, 0, self.width(), 0)
        _t, font = self._font()
        painter.setFont(font)
        painter.setPen(QColor(p.text_muted))
        x = t.spacing[4]
        for text in self.segments.values():
            if not text:
                continue
            width = painter.fontMetrics().horizontalAdvance(text)
            painter.drawText(x, 0, width, self.height(), Qt.AlignmentFlag.AlignVCenter, text)
            x += width + t.spacing[6]
        painter.end()


class BoundControl(QWidget):
    """Composite value editor. Draft capture never asks Qt to finish editing."""
    edited = Signal()
    committed = Signal()
    cancelled = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._draft = False
        self._value = None
        from ...controllers.schema import ValueState
        self._state = ValueState.CONCRETE
        self.edited.connect(self._mark_draft)

    def _mark_draft(self):
        self._draft = True

    def clear_draft(self):
        self._draft = False

    def draft_focus_widget(self):
        return self

    def capture_draft(self, key):
        from ..bindings import ControlDraft, freeze_value
        if not self._draft:
            return None
        try:
            return ControlDraft(freeze_value(self.binding_value()), self._state, None)
        except (ValueError, TypeError) as exc:
            return ControlDraft(None, self._state, str(exc))

    def set_value_state(self, state):
        self._state = state
        self.setProperty("valueState", state.value)
        self.update()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
            self.cancelled.emit()
            return True
        return super().eventFilter(watched, event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(_tokens(self).palette.window))


class _SegmentButton(QAbstractButton):
    """Token-painted segment/swatch with Qt's keyboard and accessibility behavior."""
    def __init__(self, text="", parent=None):
        super().__init__(parent)
        self.setText(text)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def sizeHint(self):
        return QSize(max(28, self.fontMetrics().horizontalAdvance(self.text())+20), 28)

    def paintEvent(self, event):
        t = _tokens(self)
        p = t.palette
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(p.focus if self.hasFocus() else p.accent if self.isChecked() else p.border)))
        painter.setBrush(QColor(p.rail_active if self.isChecked() or self.underMouse() else p.surface))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), t.radii["small"], t.radii["small"])
        if not self.icon().isNull():
            self.icon().paint(painter, self.rect().adjusted(5, 5, -5, -5))
        else:
            painter.setPen(QColor(p.text if self.isEnabled() else p.text_muted))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text())


class ValueSlider(BoundControl):
    def __init__(self, minimum, maximum, decimals=2, parent=None):
        super().__init__(parent)
        self.minimum, self.maximum, self.decimals = minimum, maximum, decimals
        self.inner = QLineEdit(self)
        self.inner.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self._wrap_slider = False
        self.slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setRange(0, 1000)
        self.slider.setMinimumWidth(32)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.inner)
        layout.addWidget(self.slider)
        self.inner.installEventFilter(self)
        self.inner.textEdited.connect(self.edited)
        self.inner.editingFinished.connect(self.finish)
        self.slider.valueChanged.connect(self._slide)
        self.slider.installEventFilter(self)
        self.slider.sliderReleased.connect(self.finish)
        self._size_value_field()

    def sizeHint(self):
        # Overflow budgeting must let the track shrink before moving the whole
        # setting into More. The numeric field remains at its measured width.
        return QSize(self.minimumSizeHint().width(), super().sizeHint().height())

    def _size_value_field(self):
        field = self.inner
        option = QStyleOptionFrame()
        field.initStyleOption(option)
        margins = field.textMargins()
        samples = (f"{v:.{self.decimals}f}" for v in (self.minimum, self.maximum))
        width = max(field.fontMetrics().horizontalAdvance(text) for text in samples)
        size = field.style().sizeFromContents(QStyle.CT_LineEdit, option,
            QSize(width + margins.left() + margins.right() + 4, field.fontMetrics().height()), field)
        field.setFixedWidth(size.width())
        self.setMinimumWidth(size.width())
        self.setMaximumWidth(max(172, size.width() + 36))
        self._arrange_slider()

    def set_wrapping(self, enabled):
        self._wrap_slider = enabled
        self._arrange_slider()

    def _arrange_slider(self):
        tight = self.width() < self.inner.width() + self.layout().spacing() + self.slider.sizeHint().width()
        direction = (QBoxLayout.Direction.TopToBottom if self._wrap_slider and tight
                     else QBoxLayout.Direction.LeftToRight)
        self.layout().setDirection(direction)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._arrange_slider()

    def eventFilter(self, watched, event):
        if watched is self.inner and event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange,
                                                     QEvent.Type.Polish, QEvent.Type.ContentsRectChange):
            self._size_value_field()
        return super().eventFilter(watched, event)

    def _slide(self, position):
        value = self.minimum + (self.maximum - self.minimum) * position / 1000
        self.inner.setText(f"{value:.{self.decimals}f}")
        self.edited.emit()
        if not self.slider.isSliderDown():
            self.finish()

    def text(self):
        return self.inner.text()

    def set_text(self, text):
        self.inner.setText(text)
        self.edited.emit()

    def finish(self):
        if self._draft:
            self.committed.emit()

    def binding_value(self):
        import math
        value = float(self.text())
        if not math.isfinite(value):
            raise ValueError("Expected a finite number")
        return int(value) if self.decimals == 0 else value

    def set_binding_value(self, value):
        self._value = value
        self.inner.setText("" if value is None else f"{value:.{self.decimals}f}")
        self._sync_slider(value)

    def set_binding_range(self, minimum, maximum):
        # Bindings resynchronise every range on each mount; measuring the
        # field is only needed when the bounds actually change.
        changed = (minimum, maximum) != (self.minimum, self.maximum)
        self.minimum, self.maximum = minimum, maximum
        if changed:
            self._size_value_field()
        try:
            value = self.binding_value()
        except ValueError:
            value = self._value
        self._sync_slider(value)

    def _sync_slider(self, value):
        if value is not None and self.maximum > self.minimum:
            blocked = self.slider.blockSignals(True)
            self.slider.setValue(round((value-self.minimum)/(self.maximum-self.minimum)*1000))
            self.slider.blockSignals(blocked)

    def set_value_state(self, state):
        super().set_value_state(state)
        if state.value != "concrete":
            self.inner.clear()
            self.inner.setPlaceholderText(state.value.title())

    def draft_focus_widget(self):
        return self.inner


class ToggleSwitch(BoundControl):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.installEventFilter(self)
        self.setFixedSize(42, 24)

    def binding_value(self):
        return bool(self._value)

    def set_binding_value(self, value):
        self._value = value
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._toggle()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return):
            self._toggle()
        else:
            super().keyPressEvent(event)

    def _toggle(self):
        self._value = not self._value
        self.edited.emit()
        self.committed.emit()
        self.update()

    def paintEvent(self, event):
        p = _tokens(self).palette
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(p.focus if self.hasFocus() else p.border)))
        painter.setBrush(QColor(p.accent if self._value else p.surface))
        painter.drawRoundedRect(QRectF(1, 3, 39, 18), 9, 9)
        painter.setBrush(QColor(p.text))
        if self._state.value == "mixed":
            painter.drawRoundedRect(QRectF(14, 10, 14, 4), 2, 2)
        else:
            painter.drawEllipse(QRectF(23 if self._value else 4, 6, 12, 12))


class _ChoiceCombo(QComboBox):
    """SearchableChoice's combo. Its list promises uniform item sizes, and
    Qt then gives every row the width of one measured item, at least the
    viewport's: a long type name would be cut at the popup's edge. The popup
    opens at least as wide as its widest row (measured once per item set,
    font and screen density, a few ms for the 2222 object types)."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self._row_width = None

    def forget_row_width(self):
        self._row_width = None

    def showPopup(self):
        view = self.view()
        screen = self.screen()
        # Text widths in pixels follow the font and the screen's density: a
        # window moved to another monitor measures again.
        key = (view.font().key(), screen.logicalDotsPerInch() if screen is not None else 0.,
               self.devicePixelRatioF())
        if self._row_width is None or self._row_width[0] != key:
            metrics = view.fontMetrics()
            widest = max(range(self.count()), key=lambda i: metrics.horizontalAdvance(self.itemText(i)), default=None)
            width = 0 if widest is None else view.sizeHintForIndex(self.model().index(widest, 0)).width()
            self._row_width = (key, width)
        view.setMinimumWidth(self._row_width[1] + view.verticalScrollBar().sizeHint().width() + 2 * view.frameWidth())
        super().showPopup()


class SearchableChoice(BoundControl):
    def __init__(self, choices=(), parent=None):
        super().__init__(parent)
        self.combo = _ChoiceCombo(self)
        self.combo.setEditable(True)
        self.combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.combo.setMinimumContentsLength(6)
        self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        # Every item is one line of text in one font. Without the promise the
        # list measures each item again at every style change: with the
        # 2222 object types, a reparent or re-theme of the Objects bar page
        # cost about 135 ms (natively; 7 ms with it), 70 ms of each theme
        # switch's park and again at its reattach.
        self.combo.view().setUniformItemSizes(True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.combo)
        self._choices = ()
        self.replace_choices(tuple(choices), None)
        self.combo.activated.connect(self._activate)
        self.combo.lineEdit().textEdited.connect(self.edited)
        self.combo.lineEdit().editingFinished.connect(self.committed)
        self.combo.lineEdit().installEventFilter(self)

    def _activate(self, index):
        if 0 <= index < len(self._choices) and self._choices[index].enabled:
            self.set_binding_value(self._choices[index].value)
            self.edited.emit()
            self.committed.emit()
        else:
            self.set_binding_value(self._value)

    def choice_items(self):
        return self._choices

    def replace_choices(self, choices, current):
        text = self.combo.currentText() if self._draft else None
        blocked = self.combo.blockSignals(True)
        choices = tuple(choices)
        # Thousands of object types: refill the combo only when they changed.
        if choices != self._choices or self.combo.count() != len(choices):
            self._choices = choices
            self.combo.clear()
            self.combo.forget_row_width()
            for choice in self._choices:
                self.combo.addItem(choice.label, choice.value)
                item = self.combo.model().item(self.combo.count()-1)
                item.setEnabled(choice.enabled)
                item.setToolTip(choice.reason)
        self.set_binding_value(current)
        if text is not None:
            self.combo.setEditText(text)
        self.combo.blockSignals(blocked)

    def binding_value(self):
        text = self.combo.currentText()
        match = next((c for c in self._choices if c.label == text), None)
        if match is None:
            raise ValueError("Choose an available value")
        if not match.enabled and self._draft:
            raise ValueError(match.reason or "This choice is unavailable")
        return match.value

    def set_binding_value(self, value):
        self._value = value
        self.combo.setCurrentIndex(next((i for i, c in enumerate(self._choices) if c.value == value), -1))
        if self.combo.currentIndex() < 0:
            self.combo.setEditText("")

    def draft_focus_widget(self):
        return self.combo.lineEdit()

    def set_value_state(self, state):
        super().set_value_state(state)
        if state.value != "concrete":
            self.combo.setCurrentIndex(-1)
            self.combo.setEditText("")
            self.combo.lineEdit().setPlaceholderText(state.value.title())


class _SegmentGrid(QLayout):
    """Height-for-width grid: one natural row, then compact wrapped columns."""
    def __init__(self):
        super().__init__()
        self.items = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(4)

    def addItem(self, item):
        self.items.append(item)
        self.invalidate()

    def count(self):
        return len(self.items)

    def itemAt(self, index):
        return self.items[index] if 0 <= index < len(self.items) else None

    def takeAt(self, index):
        item = self.items.pop(index) if 0 <= index < len(self.items) else None
        self.invalidate()
        return item

    def _sizes(self):
        return [item.sizeHint() for item in self.items if not item.isEmpty()]

    def sizeHint(self):
        sizes = self._sizes()
        return QSize(sum(s.width() for s in sizes) + max(0, len(sizes)-1)*self.spacing(),
                     max((s.height() for s in sizes), default=0))

    def minimumSize(self):
        sizes = self._sizes()
        return QSize(max((s.width() for s in sizes), default=0),
                     max((s.height() for s in sizes), default=0))

    def hasHeightForWidth(self):
        return True

    def _columns(self, width):
        sizes = self._sizes()
        if not sizes or self.sizeHint().width() <= width:
            return max(1, len(sizes))
        for columns in range((len(sizes)+1)//2, 1, -1):
            if sum(self._column_widths(columns)) + (columns-1)*self.spacing() <= width:
                return columns
        return 1

    def _column_widths(self, columns):
        widths = [0]*columns
        for index, size in enumerate(self._sizes()):
            column = index % columns
            widths[column] = max(widths[column], size.width())
        return widths

    def heightForWidth(self, width):
        count = len(self._sizes())
        rows = (count+self._columns(width)-1) // self._columns(width)
        return rows*self.minimumSize().height() + max(0, rows-1)*self.spacing()

    def setGeometry(self, rect):
        super().setGeometry(rect)
        items = [item for item in self.items if not item.isEmpty()]
        columns = self._columns(rect.width())
        natural = self.sizeHint().width() <= rect.width()
        widths = self._column_widths(columns)
        if not natural:
            extra = max(0, rect.width()-sum(widths)-(columns-1)*self.spacing())
            widths = [width + extra//columns + (column < extra % columns)
                      for column, width in enumerate(widths)]
        height = self.minimumSize().height()
        for index, item in enumerate(items):
            row, column = divmod(index, columns)
            x = rect.x()+sum(widths[:column])+column*self.spacing()
            item.setGeometry(QRect(x, rect.y()+row*(height+self.spacing()), widths[column], height))


class SegmentedControl(SearchableChoice):
    """Visible segments share stable-value choice semantics with searchable choices."""
    def __init__(self, choices=(), parent=None):
        self.buttons = []
        super().__init__(choices, parent)
        self.combo.hide()

    def set_wrapping(self):
        old = self.layout()
        items = [old.takeAt(0) for _ in range(old.count())]
        # Moving the old layout to a temporary owner releases this widget's
        # layout without deleting the bound controls or their signal links.
        owner = QWidget()
        owner.setLayout(old)
        layout = _SegmentGrid()
        self.setLayout(layout)
        for item in items:
            layout.addItem(item)
        owner.deleteLater()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if isinstance(self.layout(), _SegmentGrid):
            # QFormLayout can retain the previous row height while its scroll
            # viewport changes width. Publish the new grid height as a minimum.
            self.setMinimumHeight(self.layout().heightForWidth(self.width()))

    def replace_choices(self, choices, current):
        super().replace_choices(choices, current)
        for button in self.buttons:
            self.layout().removeWidget(button)
            button.deleteLater()
        self.buttons = []
        for index, choice in enumerate(self._choices):
            button = _SegmentButton(choice.label, self)
            button.setCheckable(True)
            button.setChecked(choice.value == current)
            button.setEnabled(choice.enabled)
            button.setToolTip(choice.reason)
            button.clicked.connect(lambda _checked=False, i=index: self._activate(i))
            self.layout().addWidget(button)
            self.buttons.append(button)
            apply_theme(button)

    def set_binding_value(self, value):
        super().set_binding_value(value)
        for button, choice in zip(self.buttons, self._choices):
            button.setChecked(choice.value == value)

    def _activate(self, index):
        if 0 <= index < len(self._choices) and self._choices[index].enabled:
            self.set_binding_value(self._choices[index].value)
            self.edited.emit()
            self.committed.emit()

    def draft_focus_widget(self):
        return next((b for b in self.buttons if b.isChecked()), self)

    def set_value_state(self, state):
        super().set_value_state(state)
        if state.value != "concrete":
            for button in self.buttons:
                button.setChecked(False)


class SwatchStrip(SearchableChoice):
    """A bounded row of swatches with all named slots in the searchable picker."""
    def __init__(self, choices=(), parent=None):
        self.buttons = []
        self._thumbnail_source = None
        self._decorated = None
        super().__init__(choices, parent)
        self.setMinimumWidth(150)
        self.setMaximumWidth(260)
        from PySide6.QtCore import QSize
        from PySide6.QtWidgets import QCompleter
        self.combo.setIconSize(QSize(32, 16))
        # Search (X2): typing part of a slot's name lists every match.
        completer = self.combo.completer()
        completer.setFilterMode(Qt.MatchContains)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)

    def set_thumbnail_source(self, controller):
        """The controller whose slot thumbnails decorate the list (X2); the
        three quick-pick buttons keep the colour swatch."""
        self._thumbnail_source = controller
        self.redecorate()

    def redecorate(self):
        from ..bindings import _swatch, decoration_generation
        source = self._thumbnail_source
        generation = decoration_generation(source) if source is not None else None
        if generation == self._decorated:
            return
        self._decorated = generation
        for index, choice in enumerate(self._choices):
            self.combo.setItemIcon(index, _swatch(choice.value, source))

    def replace_choices(self, choices, current):
        super().replace_choices(choices, current)
        from ..bindings import _swatch
        for button in self.buttons:
            self.layout().removeWidget(button)
            button.deleteLater()
        self.buttons = []
        for index, choice in enumerate(self._choices[:3]):
            button = _SegmentButton(parent=self)
            button.setFixedSize(26, 26)
            button.setIcon(_swatch(choice.value))
            button.setToolTip(choice.reason or choice.label)
            button.setEnabled(choice.enabled)
            button.setCheckable(True)
            button.setChecked(choice.value == current)
            button.clicked.connect(lambda _checked=False, i=index: self._activate(i))
            self.layout().insertWidget(index, button)
            self.buttons.append(button)
            apply_theme(button)
        source = getattr(self, "_thumbnail_source", None)
        for index, choice in enumerate(self._choices):
            self.combo.setItemIcon(index, _swatch(choice.value, source))
        if source is not None:
            from ..bindings import decoration_generation
            self._decorated = decoration_generation(source)

    def set_binding_value(self, value):
        super().set_binding_value(value)
        for button, choice in zip(self.buttons, self._choices):
            button.setChecked(choice.value == value)


class ColourSwatch(BoundControl):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.button = QPushButton("Colour…", self)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.button)
        self.button.clicked.connect(self.choose_colour)
        self.button.installEventFilter(self)

    def binding_value(self):
        return self._value

    def set_binding_value(self, value):
        self._value = tuple(value) if value is not None else None
        if value is not None:
            self.button.setIcon(self._icon(QColor.fromRgbF(*value)))
        else:
            from PySide6.QtGui import QIcon
            self.button.setIcon(QIcon())

    def set_value_state(self, state):
        super().set_value_state(state)
        self.button.setText("Colour…" if state.value == "concrete" else state.value.title())

    @staticmethod
    def _icon(colour):
        from PySide6.QtGui import QIcon, QPixmap
        pixmap = QPixmap(18, 18)
        pixmap.fill(colour)
        return QIcon(pixmap)

    def set_preview_source(self, controller, field):
        """The controller and kernel field a live preview routes through
        (build_control sets it); None previews the swatch alone."""
        self._preview_source = (controller, field)

    def choose_colour(self):
        """Open the live-preview colour dialog (I11): OK commits one entry
        through the binding, Cancel restores the bound value."""
        from ..colour_dialog import ColourPreviewer
        controller, field = getattr(self, "_preview_source", (None, None))
        self._previewer = ColourPreviewer(self, controller, field, paint=self._paint, commit=self._commit,
                                          restore=self._restore)
        self._previewer.open(self._value or (0., 0., 0.))

    @property
    def dialog(self):
        previewer = getattr(self, "_previewer", None)
        return previewer.dialog if previewer is not None else None

    def _paint(self, rgb):
        self.button.setIcon(self._icon(QColor.fromRgbF(*rgb)))

    def _commit(self, rgb):
        self._value = tuple(rgb)
        self.edited.emit()
        self.committed.emit()

    def _restore(self):
        self.set_binding_value(self._value)

    def draft_focus_widget(self):
        return self.button
