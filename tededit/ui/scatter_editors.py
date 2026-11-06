"""The density scatter's filter editors (W5), shared by both shells: an
optional number (a height bound, off or a value) and the allowed passability
codes. Each is a binder control: ``binding_value`` reads the setting's value,
``committed`` sets it."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..scatter import CODE_NAMES
from .theme import apply_theme


class _Control:
    def capture_draft(self, key): return None
    def clear_draft(self): pass
    def draft_focus_widget(self): return self
    def set_value_state(self, state): pass


class OptionalNumber(_Control, QWidget):
    """A checkbox (the bound is on) and its value in world units; None when off."""
    # Classic opts into its precise spin without changing the shared default.
    float_spin_class: type[QDoubleSpinBox] = QDoubleSpinBox
    edited = Signal()
    committed = Signal()
    cancelled = Signal()

    def __init__(self, label, parent=None, *, low=-5000.0, high=5000.0):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.check = QCheckBox(label, self)
        self.spin: QDoubleSpinBox = self.float_spin_class(self)
        self.spin.setRange(low, high)
        if self.float_spin_class is QDoubleSpinBox:
            self.spin.setDecimals(1)
        self.spin.setKeyboardTracking(False)
        self.spin.setEnabled(False)
        row.addWidget(self.check)
        row.addWidget(self.spin, 1)
        self.check.toggled.connect(self._toggled)
        self.spin.valueChanged.connect(self._value_changed)

    def _toggled(self, on):
        self.spin.setEnabled(on)
        self.edited.emit()
        self.committed.emit()

    def _value_changed(self, _value):
        if self.check.isChecked():
            self.edited.emit()
            self.committed.emit()

    def binding_value(self):
        return float(self.spin.value()) if self.check.isChecked() else None

    def set_binding_value(self, value):
        for widget in (self.check, self.spin):
            widget.blockSignals(True)
        try:
            self.check.setChecked(value is not None)
            self.spin.setEnabled(value is not None)
            if value is not None:
                self.spin.setValue(float(value))
        finally:
            for widget in (self.check, self.spin):
                widget.blockSignals(False)


class CodeChecklist(_Control, QWidget):
    """One checkbox per passability code; the value is the frozenset of the
    checked codes."""
    edited = Signal()
    committed = Signal()
    cancelled = Signal()

    def __init__(self, parent=None, *, columns=1):
        super().__init__(parent)
        box = QVBoxLayout(self) if columns == 1 else QHBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        self.checks = {}
        for code, name in CODE_NAMES:
            check = QCheckBox(name, self)
            check.setObjectName(f"passabilityCode{code}")
            check.setProperty("passabilityCode", code)
            check.toggled.connect(self._toggled)
            box.addWidget(check)
            self.checks[code] = check

    def _toggled(self, _on):
        self.edited.emit()
        self.committed.emit()

    def binding_value(self):
        return frozenset(code for code, check in self.checks.items() if check.isChecked())

    def set_binding_value(self, value):
        value = frozenset(value or ())
        for code, check in self.checks.items():
            blocked = check.blockSignals(True)
            check.setChecked(code in value)
            check.blockSignals(blocked)


class ChoiceChecklist(_Control, QWidget):
    """One checkbox per choice of the setting (texture slots, AI zones: the
    mask filters, X1); the value is the frozenset of the checked values.
    The rows are rebuilt from the setting's choices on refresh, so a choice
    that no longer exists (an emptied slot, a removed zone) drops out."""
    edited = Signal()
    committed = Signal()
    cancelled = Signal()

    def __init__(self, choices=(), parent=None):
        super().__init__(parent)
        self._box = QVBoxLayout(self)
        self._box.setContentsMargins(0, 0, 0, 0)
        self.checks = {}
        self._choices = ()
        self.replace_choices(tuple(choices), frozenset())

    def choice_items(self):
        return self._choices

    def replace_choices(self, choices, current):
        current = frozenset(current or ())
        for check in self.checks.values():
            self._box.removeWidget(check)
            check.deleteLater()
        self.checks = {}
        self._choices = tuple(choices)
        for choice in self._choices:
            check = QCheckBox(choice.label, self)
            check.setObjectName(f"choice{choice.value}")
            check.setChecked(choice.value in current)
            check.toggled.connect(self._toggled)
            self._box.addWidget(check)
            self.checks[choice.value] = check

    def _toggled(self, _on):
        self.edited.emit()
        self.committed.emit()

    def binding_value(self):
        return frozenset(value for value, check in self.checks.items() if check.isChecked())

    def set_binding_value(self, value):
        value = frozenset(value or ())
        for code, check in self.checks.items():
            blocked = check.blockSignals(True)
            check.setChecked(code in value)
            check.blockSignals(blocked)


class PolygonSummary(_Control, QLabel):
    """The mask polygon's state (row 1.7), read-only: "None" or its corner
    count. Draw mask polygon and Clear mask polygon change it."""
    edited = Signal()
    committed = Signal()
    cancelled = Signal()

    def __init__(self, parent=None):
        super().__init__("None", parent)
        self._value = ()

    def binding_value(self):
        return self._value

    def set_binding_value(self, value):
        self._value = tuple(value or ())
        self.setText(f"{len(self._value)} corners" if self._value else "None")


def _bespoke(make):
    def build(scope, key, setting, parent):
        control = make(setting, parent)
        scope.bind(control, key)
        apply_theme(control)
        return control
    return build


def _optional_number(setting, parent):
    """The setting's own range when it gives one (Fixed height, the mask
    height bounds), else the scatter's +-5000."""
    low, high = setting.range if isinstance(setting.range, tuple) else (-5000.0, 5000.0)
    return OptionalNumber("On", parent, low=low, high=high)


optional_number = _bespoke(_optional_number)
passability_codes = _bespoke(lambda setting, parent: CodeChecklist(parent))
mask_polygon = _bespoke(lambda setting, parent: PolygonSummary(parent))


def _choice_set(scope, key, setting, parent):
    controller = scope._binder.registry.setting(key)[0]
    control = ChoiceChecklist(setting.choice_list(controller), parent)
    scope.bind(control, key)
    apply_theme(control)
    return control


choice_set = _choice_set
