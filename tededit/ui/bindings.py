"""Two-way bindings between shell widgets and controller settings (§2.2).

Generated controls bind by widget type; bespoke editors register under their
setting key so coverage checks can find them. A shell owns one Binder and
releases it when the shell is retired, so no signal reaches a retired widget.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass
from functools import partial
from math import isfinite, isnan
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from PySide6.QtCore import QEvent, QObject, QSize, Qt, SignalInstance
from PySide6.QtGui import QAction, QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QDockWidget, QAbstractButton, QAbstractSlider, QAbstractSpinBox, QCheckBox, QComboBox, QDoubleSpinBox,
                               QLineEdit, QScrollArea, QSpinBox, QWidget)

from ..controllers.schema import Applicability, CommitPolicy, StateSource, ValueState

if TYPE_CHECKING:
    from ..document import MapDocument
    from ..raster import RGBA
    from ..controllers.base import ToolController
    from ..controllers.schema import Command


SWATCH = 16
THUMBNAIL_ICON = QSize(2 * SWATCH, SWATCH)     # the colour swatch, then the slot's thumbnail (X2)
_ChoiceSignature = tuple[tuple[object, str, bool, str], ...]


def _swatch(slot: int, controller: ToolController | None = None, *, palette: RGBA | None = None) -> QIcon:
    """The slot's colour swatch (16 x 16), followed by its texture thumbnail
    (32 x 16 in all) when ``controller`` has one for the slot."""
    from ..raster import slot_palette
    colour: QColor = QColor(*map(int, (slot_palette() if palette is None else palette)[slot]))
    thumbnail = getattr(controller, "thumbnail", None)
    image = thumbnail(slot) if thumbnail is not None and slot is not None else None
    if image is None:
        pixmap = QPixmap(SWATCH, SWATCH)
        pixmap.fill(colour)
        return QIcon(pixmap)
    from PySide6.QtGui import QImage, QPainter
    import numpy as np
    rgba = np.ascontiguousarray(image[..., :4], dtype=np.uint8)
    picture = QImage(rgba.data, rgba.shape[1], rgba.shape[0], rgba.shape[1] * 4, QImage.Format_RGBA8888).copy()
    pixmap = QPixmap(THUMBNAIL_ICON)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    try:
        painter.fillRect(0, 0, SWATCH, SWATCH, colour)
        painter.drawImage(SWATCH, 0, picture.scaled(SWATCH, SWATCH))
    finally:
        painter.end()
    return QIcon(pixmap)


# Choice decorations: callables of (value, controller).
DECORATIONS = {"layer_swatches": _swatch}


def decoration_generation(controller):
    """What a decorated combo was last decorated for (the thumbnails, X2)."""
    return getattr(controller, "thumbnail_generation", 0)


def _write_text(editor, value):
    text = "" if value is None else str(value)
    # setText resets the cursor and undo history even when the text matches.
    # Controller notifications also reach the editor that produced the value.
    if editor.text() != text:
        editor.setText(text)


class PendingInputError(ValueError):
    def __init__(self, widget, key, reason):
        super().__init__(reason)
        self.widget, self.key = widget, key


def freeze_value(value):
    """Detach values from widgets and mutable controller containers."""
    from collections.abc import Mapping
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze_value(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze_value(item) for item in value)
    if isinstance(value, set):
        return frozenset(freeze_value(item) for item in value)
    return deepcopy(value)


@dataclass(frozen=True)
class ControlDraft:
    value: object
    state: ValueState
    error: str | None


@runtime_checkable
class BoundControl(Protocol):
    """Value and draft contract for composites, independent of their Qt base."""
    edited: object
    committed: object
    cancelled: object

    def binding_value(self) -> object: ...
    def set_binding_value(self, value: object) -> None: ...
    def set_value_state(self, state: ValueState) -> None: ...
    def capture_draft(self, key: str) -> ControlDraft | None: ...
    def clear_draft(self) -> None: ...
    def draft_focus_widget(self): ...


@runtime_checkable
class ChoiceControl(Protocol):
    def replace_choices(self, choices: tuple, current: object) -> None: ...
    def choice_items(self) -> tuple: ...


@dataclass(frozen=True)
class PendingIdentity:
    document: object | None
    field: str
    target: tuple[tuple[str, object], ...] = ()


@dataclass
class PendingEdit:
    widget: object
    key: str
    validate: object  # () -> None; must not change any live document
    commit: object    # () -> object; fixed document/record/value, never reread widgets
    identity: PendingIdentity
    value: object
    document: object = None
    stage: object = None  # map: collect operations without opening a document
    validate_shared: object = None  # sidecars: share one scratch per document


def read_pending(widget, key):
    if isinstance(widget, QDoubleSpinBox) and getattr(widget, "presentation", None) is not None:
        if not widget.check_number_draft():
            raise PendingInputError(widget, key, f"{key}: invalid pending input")
        return widget.read_number_draft()
    if isinstance(widget, (QLineEdit, QAbstractSpinBox)) and not widget.hasAcceptableInput():
        raise PendingInputError(widget, key, f"{key}: invalid pending input")
    if isinstance(widget, QAbstractSpinBox):
        value = widget.valueFromText(widget.cleanText())
        return int(value) if isinstance(widget, QSpinBox) or widget.decimals() == 0 else value
    return widget.text() if isinstance(widget, QLineEdit) else widget.currentData()


def values_equal(left, right):
    """Compare editor values, including independently decoded NaN components."""
    from collections.abc import Mapping
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(values_equal(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        return len(left) == len(right) and all(values_equal(a, b) for a, b in zip(left, right))
    return left == right or (isinstance(left, Real) and isinstance(right, Real)
                             and isnan(left) and isnan(right))


def model_text(widget, value, *, choices=False):
    """Format a live model value exactly as populating this editor would.

    Use Qt's rounding before custom textFromValue overrides as setValue does;
    Python round has different tie behaviour. Never mutate the live editor.
    """
    if isinstance(widget, QAbstractSpinBox):
        value = 0 if value is None else value
        if isinstance(widget, QDoubleSpinBox) and (
                not isfinite(value) or not widget.minimum() <= value <= widget.maximum()):
            # Let Qt apply its own exceptional-value clamping (NaN displays at
            # the maximum). Query only the numeric value, then use the live
            # editor's formatter, including any textFromValue override.
            scratch = QDoubleSpinBox()
            scratch.setLocale(widget.locale())
            scratch.setDecimals(widget.decimals())
            scratch.setRange(widget.minimum(), widget.maximum())
            scratch.setValue(value)
            value = scratch.value()
        else:
            value = min(widget.maximum(), max(widget.minimum(), value))
        if isinstance(widget, QDoubleSpinBox):
            value = widget.locale().toDouble(QDoubleSpinBox.textFromValue(widget, value))[0]
        if value == widget.minimum() and widget.specialValueText():
            return widget.specialValueText()
        return widget.prefix() + widget.textFromValue(value) + widget.suffix()
    text = "" if value is None else str(value)
    if isinstance(widget, QComboBox) and not widget.isEditable():
        index = widget.findData(value) if choices else widget.findText(text)
        return widget.itemText(index) if index >= 0 else ""
    return text


def display_matches(widget, value, *, choices=False):
    if hasattr(widget, "matches_value"):
        return widget.matches_value(value)
    if isinstance(widget, (QLineEdit, QAbstractSpinBox)):
        text = widget.text()
    elif isinstance(widget, QComboBox):
        if choices and not widget.isEditable():
            return values_equal(widget.currentData(), value)
        text = widget.currentText()
    else:
        return values_equal(widget.isChecked() if isinstance(widget, QAbstractButton) else widget.value(), value)
    return text == model_text(widget, value, choices=choices)


def pending_value(widget, key, current, *, choices=False):
    """Validate first, preserving the exact model value for unchanged text."""
    value = read_pending(widget, key)
    return current if display_matches(widget, current, choices=choices) else value


def prepare_record_edit(widget: QWidget, key: str, controller: ToolController, value: object, *,
                        refresh: Callable[[], None] | None = None) -> PendingEdit:
    name = key.split(".", 1)[1]
    field = controller.field_for(name)
    document = controller.map_document
    value = deepcopy(value)
    def operation(doc: MapDocument, _row: int | None) -> bool | None:
        if not values_equal(value, fields_read(doc, field)):
            if hasattr(controller, "apply_record_field"):
                return controller.apply_record_field(doc, field, value)
            return doc.set_field(field, None, value)
    def fields_read(doc: MapDocument, name: str) -> object:
        from .. import fields
        return fields.read_value(doc, name)
    return document_edit(widget, key, controller, document, "map", operation,
                         identity=PendingIdentity(document, field), value=freeze_value(value), refresh=refresh)


def document_edit(widget, key, controller, document, kind, operation, *, identity, value, row=None, slot=None, record_key=None,
                  refresh=None):
    # Freeze the record identity before any frame edit can reorder the table.
    record = (document.key(slot, row) if kind == "cinematic" else document.entry(row)) if row is not None else None

    def apply(target):
        index = row
        if target is document and record is not None:
            records = target.slot(slot).records if kind == "cinematic" else target.entries
            index = next(i for i, candidate in enumerate(records) if candidate is record)
        return operation(target, index)

    def stage():
        # These adapters only call set_field/move_object/rotate_object. Reuse
        # their operation construction, stopping before history or staging.
        target, operations = copy(document), []
        def capture_field(name: str, selector: dict[str, int] | None, value: object, *,
                          original_bounds: tuple[float, float] | None = None) -> None:
            operations.append(document._field_operation(name, selector, value, original_bounds=original_bounds))

        target.set_field = capture_field

        def capture_objects(ops, label):
            if not document.objects_editable:
                from .. import kernel
                raise kernel.WriteRefusal("read-only-map", "Object editing is unavailable on this map")
            operations.extend(ops)

        target._apply_objects = capture_objects
        apply(target)
        return operations

    def validate_shared(context):
        if document not in context:
            if kind == "cinematic":
                scratch = type(document).from_bytes(document.tec.to_bytes())
                pairs = [(a, b) for original, cloned in zip(document.tec.slots, scratch.tec.slots)
                         for a, b in zip(original.records, cloned.records)]
            else:
                scratch = type(document).from_bytes(document.to_bytes(), is_space=document.is_space)
                pairs = zip(document.entries, scratch.entries)
            context[document] = scratch, {id(a): b for a, b in pairs}
        scratch, records = context[document]
        index = row
        if record is not None:
            candidates = scratch.slot(slot).records if kind == "cinematic" else scratch.entries
            index = next(i for i, candidate in enumerate(candidates) if candidate is records[id(record)])
        operation(scratch, index)

    def validate():
        if kind == "map":
            from .. import kernel
            kernel.stage_operations(document.preview_bytes, stage())
        else:
            validate_shared({})

    def commit():
        selected = controller.session.record(record_key, -1) if record_key is not None else -1
        if kind == "cinematic" and controller.session.record("cinematic.slot") != slot:
            selected = -1
        records = document.slot(slot).records if kind == "cinematic" else getattr(document, "entries", ())
        selected_record = records[selected] if 0 <= selected < len(records) else None
        result = controller.apply_pending(document, kind, apply)
        if record_key is not None and selected_record is not None:
            # Sorting may move either the edited record or a later selection.
            controller.session.set_record(record_key, next(
                i for i, candidate in enumerate(records) if candidate is selected_record))
        if refresh is not None:
            refresh()  # reload the current target, never install captured display values
        return result

    return PendingEdit(widget, key, validate, commit, identity, freeze_value(value), document,
                       stage if kind == "map" else None,
                       validate_shared if kind != "map" else None)


class Links:
    """Signal connections owned by one object; release() disconnects them all."""

    def __init__(self):
        self._items = []
        self._paused = False

    def connect(self, signal, slot):
        if not self._paused:
            signal.connect(slot)
        self._items.append((signal, slot))

    def pause(self):
        if self._paused:
            return
        for signal, slot in self._items:
            signal.disconnect(slot)
        self._paused = True

    def resume(self):
        if not self._paused:
            return
        for signal, slot in self._items:
            signal.connect(slot)
        self._paused = False

    def release(self, *, destroyed=False):
        # Qt has already disconnected a destroyed sender's signals. A slot on a
        # receiver Qt already deleted raises SystemError; its link is gone too.
        for signal, slot in (() if destroyed or self._paused else self._items):
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError, SystemError):
                pass
        self._items.clear()
        self._paused = False


class _Binding:
    def __init__(self, widget, key, controller, setting, read, write):
        self.widget, self.key = widget, key
        self.controller, self.setting = controller, setting
        self.read, self.write = read, write
        self.hidden_by_binder = False
        self.pending = False
        self.pending_value = None
        self.edited = False
        self.value_state = None
        editor = widget.lineEdit() if isinstance(widget, QAbstractSpinBox) else widget
        self.placeholder = editor.placeholderText() if hasattr(editor, "placeholderText") else ""
        self.button_text = widget.text() if isinstance(widget, QAbstractButton) else ""
        self.tristate = widget.isTristate() if isinstance(widget, QCheckBox) else False
        self.base_tooltip = ""          # the control's own tooltip (bind fills it)
        self.applied_tooltip = None     # the applicability text the binder last set, if any
        # A plain spin or slider whose range is a provider: an incremental
        # refresh compares its bounds with the ones last applied.
        self.provided_range = (callable(setting.range) and isinstance(widget, (QAbstractSpinBox, QAbstractSlider))
                               and not hasattr(widget, "set_binding_range"))
        self.shown_bounds = None
        self.scope: _BindingScope | None = None
        self.stale = True
        self.choice_signature: _ChoiceSignature | None = None
        self.applied_state: Applicability | None = None
        self.tracks_numeric_target: bool = (getattr(widget, "presentation", None) is not None
                                            and setting.state_source is StateSource.RECORDS)
        self.numeric_target: tuple[object, tuple[int, ...]] | None = None


def _matches_committed_display(binding: _Binding, current: object) -> bool:
    widget: QWidget = binding.widget
    # Spin boxes display zero for None, but an edit can commit a concrete zero.
    is_unset_spin_value: bool = current is None and isinstance(widget, QAbstractSpinBox)
    if is_unset_spin_value and binding.edited:
        return False
    return display_matches(widget, current, choices=binding.setting.choices is not None)


def _discard_draft_if_target_changed(binding: _Binding) -> bool:
    if not binding.tracks_numeric_target:
        return False
    controller: ToolController = binding.controller
    document_kind: str = binding.setting.target_document or "map"
    target: tuple[object, tuple[int, ...]] = (
        controller.session.document(document_kind), controller.get_numeric_record_indices(binding.setting.name),
    )
    # Direct document/record replacement can skip pending-edits validation.
    # Input captured for the previous target must never edit its successor.
    if target == binding.numeric_target:
        return False
    binding.numeric_target = target
    binding.edited = binding.pending = False
    binding.widget.clear_draft()
    return True


class _BindingScope:
    """One dock's registrations in a shared Binder."""

    def __init__(self, binder: Binder, owner: QObject, active: Callable[[], bool] | None = None,
                 parent_scope: _BindingScope | None = None) -> None:
        self._binder = binder
        self._active = active
        self._parent_scope = parent_scope
        self._stale = True
        self._releases = set()
        self._links = Links()
        self._links.connect(owner.destroyed, lambda: self.release(_destroyed=True))

    def scope(self, owner: QObject) -> _BindingScope:
        return self._binder.scope(owner, active=self._active, parent_scope=self)

    def contains(self, scope: _BindingScope | None) -> bool:
        while scope is not None:
            if scope is self:
                return True
            scope = scope._parent_scope
        return False

    def is_gated(self) -> bool:
        # Only Classic page scopes defer work while their presentation is inactive.
        return self._active is not None

    def is_active(self) -> bool:
        return self._active is None or self._active()

    def connect(self, signal: SignalInstance, slot: Callable[..., object]) -> None:
        """Connect a listener for the lifetime of this scope."""
        self._links.connect(signal, slot)

    def draft_widgets(self) -> set[QWidget]:
        """Bound widgets in this scope with unfinished input."""
        return {binding.widget for binding in self._binder._bindings
                if binding.scope is self and (binding.edited or binding.pending)}

    def bind(self, widget, key, **kwargs):
        return self._binder.bind(widget, key, _scope=self, **kwargs)

    def bind_command(self, trigger, command_id, **kwargs):
        return self._binder.bind_command(trigger, command_id, _scope=self, **kwargs)

    def register_editor(self, key, widget, **kwargs):
        return self._binder.register_editor(key, widget, _scope=self, **kwargs)

    def refresh(self, *_events: object) -> None:
        # Gated pages catch up synchronously only when stale; ungated docks keep
        # request_refresh coalescing so Modern retains its existing update order.
        if not self.is_gated():
            self._binder.request_refresh()
        elif any(scope._stale for scope in self._binder._scopes if self.contains(scope)):
            self._binder.refresh(scope=self)

    def release(self, *, _destroyed=False):
        self._links.release(destroyed=_destroyed)
        for release in tuple(self._releases):
            release(destroyed=_destroyed)
        self._binder._scopes.discard(self)


class _SpinFocus(QObject):
    """Keep Qt from interpreting an untouched indeterminate display as a number."""

    def __init__(self, binding, parent):
        super().__init__(parent)
        self.binding = binding

    def eventFilter(self, watched, event):
        binding = self.binding
        if event.type() is QEvent.Type.FocusOut:
            _record_spin_display(binding)
        if event.type() in (QEvent.Type.ShowToParent, QEvent.Type.FocusIn, QEvent.Type.FocusOut) \
                and binding.value_state is not ValueState.CONCRETE and not binding.edited:
            # QAbstractSpinBox restores its hidden value on focus in and fixes
            # empty input on focus out. Neither is a user edit.
            binding.widget.lineEdit().clear()
            return event.type() in (QEvent.Type.FocusIn, QEvent.Type.FocusOut)
        return False


def _record_spin_display(binding):
    # Qt formats steps with line-edit signals blocked. The first step can also
    # restore the hidden number without valueChanged. FocusIn/ShowToParent keep
    # untouched placeholders empty, so a filled display here records an edit.
    if binding.value_state is not ValueState.CONCRETE and binding.widget.lineEdit().text():
        binding.edited = True


def _reader(widget, setting):
    if hasattr(widget, "binding_value"):
        return widget.binding_value
    if isinstance(widget, QComboBox):
        if widget.isEditable():
            return widget.currentText
        return widget.currentData if setting.choices is not None else widget.currentText
    if isinstance(widget, QAbstractButton):
        return widget.isChecked
    if isinstance(widget, QLineEdit):
        return widget.text
    if isinstance(widget, (QAbstractSpinBox, QAbstractSlider)):
        return widget.value
    raise TypeError(f"No generated binding for {type(widget).__name__}")


def _writer(widget, setting):
    if hasattr(widget, "set_binding_value"):
        return widget.set_binding_value
    if isinstance(widget, QComboBox):
        if widget.isEditable():
            return lambda value: _write_text(widget.lineEdit(), value)
        if setting.choices is not None:
            return lambda value: widget.setCurrentIndex(widget.findData(value))
        return lambda value: widget.setCurrentIndex(widget.findText("" if value is None else str(value)))
    if isinstance(widget, QAbstractButton):
        return lambda value: widget.setChecked(bool(value))
    if isinstance(widget, QLineEdit):
        return lambda value: _write_text(widget, value)
    if isinstance(widget, (QAbstractSpinBox, QAbstractSlider)):
        return lambda value: widget.setValue(0 if value is None else value)
    raise TypeError(f"No generated binding for {type(widget).__name__}")


def _signal(widget, setting):
    if hasattr(widget, "capture_draft"):
        return widget.edited if setting.commit_policy is CommitPolicy.PREVIEW else widget.committed
    if isinstance(widget, QComboBox):
        return widget.currentTextChanged if widget.isEditable() else widget.currentIndexChanged
    if isinstance(widget, QCheckBox):
        return widget.checkStateChanged
    if isinstance(widget, QAbstractButton):
        return widget.toggled
    if isinstance(widget, QLineEdit):
        return (widget.editingFinished if setting.commit_policy is CommitPolicy.EDITING_FINISHED
                else widget.textChanged)
    if isinstance(widget, QAbstractSpinBox):
        # Disabled keyboard tracking already defers typed values; valueChanged
        # must still deliver committed text, setValue() and spin steps.
        if setting.commit_policy is CommitPolicy.EDITING_FINISHED and widget.keyboardTracking():
            return widget.editingFinished
        return widget.valueChanged
    if isinstance(widget, QAbstractSlider):
        return widget.valueChanged
    raise TypeError(f"No generated binding for {type(widget).__name__}")


class Binder(QObject):
    def __init__(self, registry, parent=None):
        super().__init__(parent)
        self.registry = registry
        self.widgets, self.triggers, self.editors = {}, {}, {}
        self._bindings, self._commands = [], []
        self._command_scopes: dict[object, _BindingScope] = {}
        self._command_states: dict[object, Applicability] = {}
        self._editor_preparers = []
        self._prepared = None
        self._links = Links()
        self._watched = set()
        self._writing = 0
        self._spin_filters = []
        self._releases = set()
        self._scopes = set()
        self.deferred = False
        self._suspended = False
        self._resync = False
        self._dirty = set()
        # batched(): refresh requests only collect their controllers.
        self._batch = 0
        self._batch_requested = False
        # While hold() is true (a document notification is being sent),
        # requests collect as in a batch and schedule() asks the owner for
        # its coalesced turn, which refreshes them inside batched().
        self.hold = None
        self.schedule = None

    def scope(self, owner: QObject, *, active: Callable[[], bool] | None = None,
              parent_scope: _BindingScope | None = None) -> _BindingScope:
        scope: _BindingScope = _BindingScope(self, owner, active, parent_scope)
        self._scopes.add(scope)
        return scope

    @staticmethod
    def _unregister(index, key, widget):
        items = index[key]
        items.remove(widget)
        if not items:
            del index[key]

    def _track(self, widget, links, cleanup, scope):
        def release(*_, destroyed=False):
            if release not in self._releases:
                return
            self._releases.remove(release)
            if scope is not None:
                scope._releases.discard(release)
            links.release(destroyed=destroyed)
            cleanup()

        self._releases.add(release)
        if scope is not None:
            scope._releases.add(release)
        links.connect(widget.destroyed, lambda: release(destroyed=True))

    def _watch(self, controller):
        if id(controller) in self._watched:
            return
        self._watched.add(id(controller))
        self._links.connect(controller.changed, lambda name, c=controller: self._controller_changed(c, name))
        self._links.connect(controller.availability_changed, lambda c=controller: self.request_refresh(c))
        self._links.connect(controller.view_availability_changed, lambda c=controller: self._view_moved(c))

    def bind(self, widget, key, *, read=None, write=None, signal=None, _scope=None):
        controller, setting = self.registry.setting(key)
        self._watch(controller)
        binding = _Binding(widget, key, controller, setting,
                           read or _reader(widget, setting), write or _writer(widget, setting))
        binding.scope = _scope
        self._bindings.append(binding)
        self.widgets.setdefault(key, []).append(widget)
        if hasattr(widget, "toolTip") and not widget.toolTip():
            widget.setToolTip(setting.tooltip or setting.label)   # every bound control has one (A15)
        binding.base_tooltip = widget.toolTip() if hasattr(widget, "toolTip") else ""
        links = Links()
        focus_filter = None
        if hasattr(widget, "capture_draft"):
            links.connect(widget.edited, lambda *_, b=binding: self._mark_edited(b))
            links.connect(widget.cancelled, lambda *_, k=key: self.cancel_pending(k))
            if setting.commit_policy is CommitPolicy.PREVIEW:
                links.connect(widget.committed, lambda *_, b=binding: self._finish_bound_preview(b))
        elif isinstance(widget, QLineEdit):
            links.connect(widget.textEdited, lambda *_, b=binding: self._mark_edited(b))
        elif isinstance(widget, QAbstractSpinBox):
            links.connect(widget.lineEdit().textEdited,
                                lambda *_, b=binding: self._mark_edited(b))
            if setting.value_state is not None:
                focus_filter = _SpinFocus(binding, self)
                widget.installEventFilter(focus_filter)
                widget.lineEdit().installEventFilter(focus_filter)
                self._spin_filters.append(focus_filter)
            links.connect(widget.editingFinished, lambda b=binding: self._finish_spin(b))
        spin_finished = (isinstance(widget, QAbstractSpinBox) and signal is None
                         and setting.commit_policy is CommitPolicy.EDITING_FINISHED
                         and widget.keyboardTracking())
        if not spin_finished:
            links.connect(signal if signal is not None else _signal(widget, setting),
                                lambda *_, b=binding: self._from_widget(b))

        def cleanup():
            self._bindings.remove(binding)
            self._unregister(self.widgets, key, widget)
            if focus_filter is not None:
                self._spin_filters.remove(focus_filter)
                try:
                    widget.removeEventFilter(focus_filter)
                    widget.lineEdit().removeEventFilter(focus_filter)
                except RuntimeError:
                    pass  # the widget may be in its destroyed signal
                import shiboken6
                if shiboken6.isValid(focus_filter):
                    focus_filter.deleteLater()
            if binding.pending and setting.commit_policy is CommitPolicy.PREVIEW:
                binding.pending = False
                controller.cancel_preview(setting.name)

        self._track(widget, links, cleanup, _scope)
        if not self.deferred and (_scope is None or _scope.is_active()):
            self._sync_choices(binding)
            self._to_widget(binding)
            self._apply(binding)
        return widget

    def bind_command(self, trigger, command_id, *, run=True, _scope=None):
        controller, command = self.registry.command(command_id)
        self._watch(controller)
        self.triggers.setdefault(command_id, []).append(trigger)
        if hasattr(trigger, "toolTip") and not trigger.toolTip():
            trigger.setToolTip(command.description)                # every bound trigger has one (A15)
        if isinstance(trigger, QAction) and not trigger.statusTip():
            trigger.setStatusTip(command.description)
        registration = (trigger, controller, command)
        self._commands.append(registration)
        if _scope is not None:
            self._command_scopes[trigger] = _scope
        links = Links()
        if run:
            signal = trigger.triggered if isinstance(trigger, QAction) else trigger.clicked
            links.connect(signal, lambda *_, c=command_id: None if self._suspended else self.registry.run(c))

        def cleanup():
            self._commands.remove(registration)
            self._command_scopes.pop(trigger, None)
            self._command_states.pop(trigger, None)
            self._unregister(self.triggers, command_id, trigger)

        self._track(trigger, links, cleanup, _scope)
        if not self.deferred and (_scope is None or _scope.is_active()):
            self._apply_scoped_command(trigger, controller, command, _scope)
        return trigger

    def register_editor(self, key, widget, *, prepare=None, _scope=None):
        self.editors.setdefault(key, []).append(widget)
        registration = (key, widget, prepare)
        if prepare is not None:
            self._editor_preparers.append(registration)

        def cleanup():
            self._unregister(self.editors, key, widget)
            if prepare is not None:
                self._editor_preparers.remove(registration)

        self._track(widget, Links(), cleanup, _scope)
        return widget

    def suspend(self):
        self._suspended = True
        self._links.pause()

    def resume(self):
        self._suspended = False
        self._resync = True
        self._links.resume()

    def _holding(self):
        if self.hold is None or not self.hold():
            return False
        if self.schedule is not None:
            self.schedule()
        return True

    def request_refresh(self, controller=None):
        self._dirty.update(self.registry.controllers() if controller is None else (controller,))
        if self._batch:
            self._batch_requested = True
        elif self._holding():
            self._batch_requested = True
        elif not self.deferred and not self._suspended:
            self.refresh()

    @contextmanager
    def batched(self):
        """Collect refresh requests (each controller's availability signal
        asks for one) and refresh their bindings once at the end."""
        self._batch += 1
        try:
            yield
        finally:
            self._batch -= 1
            if not self._batch and self._batch_requested and not self._holding():
                self._batch_requested = False
                if not self.deferred and not self._suspended and self._dirty:
                    self.refresh()

    def refresh(self, *_events: object, scope: _BindingScope | None = None) -> None:
        if self.deferred or self._suspended:
            return
        dirty: set[ToolController] = self._dirty
        resync: bool = self._resync
        # A page-only catch-up must leave dirty/resync pending for other scopes.
        if scope is None:
            self._dirty = set()
            self._resync = False
        # An explicit refresh remains a full invalidation. Availability signals
        # only invalidate their controller, leaving unrelated inputs alone.
        all_bindings: bool = resync or not dirty
        states: dict[tuple[ToolController, object], Applicability] = {}
        for binding in self._bindings:
            if scope is not None and not scope.contains(binding.scope):
                continue
            if binding.scope is not None and not binding.scope.is_active():
                binding.stale = True
                binding.scope._stale = True
                continue
            needs_controller_refresh: bool = all_bindings or binding.controller in dirty
            needs_binding_refresh: bool = scope is not None or binding.stale or needs_controller_refresh
            if not needs_binding_refresh:
                continue
            choices_changed: bool = self._sync_choices(binding)
            self._sync_composite_range(binding)
            state_changed: bool = binding.value_state is not binding.setting.state_of(binding.controller)
            bounds_changed: bool = (binding.provided_range
                                    and binding.setting.bounds(binding.controller) != binding.shown_bounds)
            target_changed: bool = _discard_draft_if_target_changed(binding)
            needs_reload: bool = (binding.stale or resync or choices_changed or state_changed
                                  or bounds_changed or target_changed)
            if needs_reload:
                self._to_widget(binding)
            self._apply(binding, states)
        for trigger, controller, command in self._commands:
            command_scope: _BindingScope | None = self._command_scopes.get(trigger)
            if scope is not None and not scope.contains(command_scope):
                continue
            if command_scope is not None and not command_scope.is_active():
                command_scope._stale = True
                continue
            stale_command: bool = (command_scope is not None and command_scope.is_gated()
                                   and command_scope._stale)
            needs_command_refresh: bool = scope is not None or stale_command or all_bindings or controller in dirty
            if not needs_command_refresh:
                continue
            # Modern shares controls with other writers and must reapply its gates.
            # Classic skips unchanged enabled/visibility/tooltip writes; writes made
            # outside the binder are not repaired.
            if command_scope is not None and command_scope.is_gated():
                state: Applicability = command.state(controller)
                if self._command_states.get(trigger) == state:
                    continue
            self._apply_scoped_command(trigger, controller, command, command_scope)
        for registered_scope in self._scopes:
            is_included: bool = scope is None or scope.contains(registered_scope)
            if is_included and registered_scope.is_active():
                registered_scope._stale = False

    def release(self):
        self.cancel_pending()
        for scope in tuple(self._scopes):
            scope.release()
        for release in tuple(self._releases):
            release()
        self._links.release()
        self._watched.clear()
        self._bindings.clear()
        self._commands.clear()
        self._editor_preparers.clear()
        self._prepared = None

    def _controller_changed(self, controller, name):
        if self.deferred:
            self._resync = True
            self.request_refresh()
            return
        key = f"{controller.id}.{name}"
        for binding in self._bindings:
            if binding.key == key:
                if binding.scope is not None and not binding.scope.is_active():
                    binding.stale = True
                    binding.scope._stale = True
                    continue
                self._sync_choices(binding)
                self._to_widget(binding)
        # One setting can gate another (the tool gates Target height), in any
        # controller, so a change re-syncs everything unless the setting is
        # local: then only its own controller's providers can read it.
        setting = controller._settings.get(name)
        self.request_refresh(controller if setting is not None and setting.local else None)

    def _view_moved(self, controller):
        """Re-check only the controller's commands that read the view; a
        refresh that is held or batched takes the whole controller later."""
        if self.deferred or self._suspended or self._batch or self._holding():
            self.request_refresh(controller)
            return
        for trigger, owner, command in self._commands:
            scope: _BindingScope | None = self._command_scopes.get(trigger)
            if scope is not None and not scope.is_active():
                continue
            if owner is controller and command.reads_view:
                self._apply_scoped_command(trigger, owner, command, scope)

    def _mark_edited(self, binding):
        if not self._writing:
            binding.edited = True

    def _finish_bound_preview(self, binding):
        if self._writing or self._suspended or not binding.pending:
            return
        draft = binding.widget.capture_draft(binding.key)
        if draft is not None and draft.error:
            return
        if binding.controller.commit_preview(binding.setting.name) is False:
            return
        binding.pending = binding.edited = False
        binding.widget.clear_draft()
        self._to_widget(binding)

    def _finish_spin(self, binding):
        _record_spin_display(binding)
        # valueChanged does not fire when the user enters the hidden previous
        # value. Steps do not emit textEdited, so also finish a changed concrete
        # number. Untouched mixed/unset displays must keep their hidden values.
        changed = (binding.value_state is ValueState.CONCRETE
                   and not display_matches(binding.widget, binding.controller.get(binding.setting.name),
                                           choices=binding.setting.choices is not None))
        if (binding.edited or changed) and binding.widget.hasAcceptableInput():
            self._from_widget(binding)

    def _commit_drafts(self, key=None):
        """Apply explicit drafts or finish previews, optionally for one setting."""
        for binding in self._bindings:
            if not binding.pending or key is not None and binding.key != key:
                continue
            binding.pending = False
            if binding.setting.commit_policy is CommitPolicy.PREVIEW:
                accepted = binding.controller.commit_preview(binding.setting.name)
            else:
                accepted = binding.controller.set(binding.setting.name, binding.pending_value)
            if not accepted:
                binding.pending = True
                return False
            self._to_widget(binding)
        return True

    def cancel_pending(self, key=None):
        """Discard explicit drafts and restore the value before a preview."""
        for binding in self._bindings:
            if key is not None and binding.key != key:
                continue
            if not binding.pending and not binding.edited and not hasattr(binding.widget, "capture_draft"):
                continue
            binding.pending = False
            binding.edited = False
            if hasattr(binding.widget, "clear_draft"):
                binding.widget.clear_draft()
            if binding.setting.commit_policy is CommitPolicy.PREVIEW:
                binding.controller.cancel_preview(binding.setting.name)
            self._to_widget(binding)

    def _from_widget(self, binding):
        if self._writing or self._suspended:
            return
        if _discard_draft_if_target_changed(binding):
            self._to_widget(binding)
            return
        widget, setting, controller = binding.widget, binding.setting, binding.controller
        if isinstance(widget, (QLineEdit, QAbstractSpinBox)) and not widget.hasAcceptableInput():
            return
        if binding.value_state is not ValueState.CONCRETE:
            if isinstance(widget, QCheckBox) and widget.checkState() is Qt.CheckState.PartiallyChecked:
                return
            if isinstance(widget, QLineEdit) and setting.commit_policy is CommitPolicy.EDITING_FINISHED \
                    and not binding.edited:
                return
            if isinstance(widget, QAbstractSpinBox) and not widget.lineEdit().text():
                return
            if isinstance(widget, QComboBox) and not widget.isEditable() and widget.currentIndex() < 0:
                return
        try:
            value = binding.read()
        except (ValueError, TypeError):
            return
        if binding.value_state is ValueState.CONCRETE and setting.commit_policy is not CommitPolicy.EXPLICIT:
            current: object = controller.get(setting.name)
            is_unchanged: bool = (values_equal(value, current) if hasattr(widget, "capture_draft") else
                                  _matches_committed_display(binding, current))
            if is_unchanged:
                binding.edited = False
                if hasattr(widget, "clear_draft"):
                    widget.clear_draft()
                return
        binding.edited = False
        if hasattr(widget, "clear_draft") and setting.commit_policy is not CommitPolicy.PREVIEW:
            widget.clear_draft()
        if setting.commit_policy is CommitPolicy.EXPLICIT:
            binding.pending, binding.pending_value = True, value
            if getattr(widget, "presentation", None) is not None:
                self._to_widget(binding)
        elif setting.commit_policy is CommitPolicy.PREVIEW:
            error = setting.check(controller, value)
            if error:
                controller.report("warning", f"{setting.label}: {error}")
                self._to_widget(binding)
                return
            binding.pending = True
            if controller.preview(setting.name, value) is False:
                self._to_widget(binding)
        elif not controller.set(setting.name, value):
            self._to_widget(binding)
        elif binding.value_state is not setting.state_of(controller):
            # An explicit edit can resolve mixed/unset to the same stored
            # number, in which case the controller need not emit changed.
            self._to_widget(binding)
        if hasattr(widget, "set_value_state") and not binding.pending:
            widget.set_value_state(setting.state_of(controller))

    @staticmethod
    def _sync_composite_range(binding):
        widget = binding.widget
        # Composite bounds can change while its editor holds unfinished text.
        # Range synchronization must neither replace nor commit that draft.
        if hasattr(widget, "set_binding_range"):
            bounds = binding.setting.bounds(binding.controller)
            if bounds is not None:
                widget.set_binding_range(*bounds)

    def _to_widget(self, binding):
        widget = binding.widget
        _discard_draft_if_target_changed(binding)
        self._sync_composite_range(binding)
        if hasattr(widget, "capture_draft") and widget.capture_draft(binding.key) is not None:
            return
        if (binding.edited and isinstance(widget, (QAbstractSpinBox, QLineEdit))
                and binding.setting.commit_policy is CommitPolicy.EDITING_FINISHED):
            return
        self._writing += 1
        blocked = widget.blockSignals(True)
        try:
            binding.stale = False
            bounds = binding.setting.bounds(binding.controller)
            binding.shown_bounds = bounds
            if bounds is not None and isinstance(widget, (QAbstractSpinBox, QAbstractSlider)) \
                    and (widget.minimum(), widget.maximum()) != tuple(bounds):
                widget.setRange(*bounds)
            state = binding.setting.state_of(binding.controller)
            binding.value_state = state
            binding.edited = False
            widget.setProperty("valueState", state.value)
            # A draft is already an explicit edit; refresh must not replace it
            # with the controller's old value or a selection placeholder.
            if binding.pending and binding.setting.commit_policy is CommitPolicy.EXPLICIT:
                binding.write(binding.pending_value)
                return
            if hasattr(widget, "set_value_state"):
                binding.write(binding.controller.get(binding.setting.name))
                widget.set_value_state(state)
                return
            placeholder = binding.placeholder if state is ValueState.CONCRETE else state.value.title()
            if isinstance(widget, QCheckBox):
                widget.setTristate(binding.tristate or state is ValueState.MIXED)
                text: str = binding.button_text + (" (Unset)" if state is ValueState.UNSET else "")
                if widget.text() != text:
                    widget.setText(text)
                if state is not ValueState.CONCRETE:
                    widget.setCheckState(Qt.CheckState.PartiallyChecked if state is ValueState.MIXED
                                         else Qt.CheckState.Unchecked)
                    return
            elif isinstance(widget, QComboBox):
                widget.setPlaceholderText(placeholder)
                if state is not ValueState.CONCRETE:
                    widget.setCurrentIndex(-1)
                    if widget.isEditable():
                        widget.setEditText("")
                    return
            elif isinstance(widget, (QLineEdit, QAbstractSpinBox)):
                editor = widget.lineEdit() if isinstance(widget, QAbstractSpinBox) else widget
                editor.setPlaceholderText(placeholder)
                if state is not ValueState.CONCRETE:
                    editor.clear()
                    return
            binding.write(binding.controller.get(binding.setting.name))
        finally:
            widget.blockSignals(blocked)
            self._writing -= 1

    def _sync_choices(self, binding):
        """Rebuild a choice combo whose items differ from the setting's choices."""
        widget, setting = binding.widget, binding.setting
        if hasattr(widget, "replace_choices") and setting.choices is not None:
            choices = setting.choice_list(binding.controller)
            if widget.choice_items() == choices:
                redecorate = getattr(widget, "redecorate", None)
                if redecorate is not None:
                    redecorate()            # thumbnails arrived (X2); no-op when current
                return False
            widget.replace_choices(choices, binding.controller.get(setting.name))
            return True
        if not isinstance(widget, QComboBox) or widget.isEditable() or setting.choices is None:
            return False
        choices = setting.choice_list(binding.controller)
        signature: _ChoiceSignature = tuple((choice.value, choice.label, choice.enabled, choice.reason) for choice in choices)
        previous: _ChoiceSignature | None = binding.choice_signature
        # Only value/label changes rebuild items; enabled/reason changes restyle in place.
        rebuild: bool = previous is None or tuple(item[:2] for item in previous) != tuple(item[:2] for item in signature)
        decorate = DECORATIONS.get(setting.editor_id)
        generation = decoration_generation(binding.controller) if decorate is not None else None
        redecorate = decorate is not None and widget.property("decorationGeneration") != generation
        if signature == previous and not redecorate:
            return False
        is_classic_swatch: bool = binding.scope is not None and binding.scope.is_gated() and decorate is _swatch
        if is_classic_swatch:
            from ..raster import slot_palette
            # One Classic combo needs one palette, rather than regenerating it per item.
            decorate = partial(_swatch, palette=slot_palette())
        self._writing += 1
        blocked = widget.blockSignals(True)
        try:
            if decorate is not None and widget.iconSize() != THUMBNAIL_ICON:
                widget.setIconSize(THUMBNAIL_ICON)
            if rebuild:
                widget.clear()
                for choice in choices:
                    if decorate is not None:
                        widget.addItem(decorate(choice.value, binding.controller), choice.label, choice.value)
                    else:
                        widget.addItem(choice.label, choice.value)
            elif redecorate:
                for index, choice in enumerate(choices):
                    widget.setItemIcon(index, decorate(choice.value, binding.controller))
            if decorate is not None:
                widget.setProperty("decorationGeneration", generation)
            for index, choice in enumerate(choices):
                item = widget.model().item(index)
                item.setEnabled(choice.enabled)
                item.setToolTip(choice.reason)
        finally:
            widget.blockSignals(blocked)
            self._writing -= 1
        binding.choice_signature = signature
        return rebuild

    @staticmethod
    def _apply(binding, states=None):
        key = (binding.controller, binding.setting.applicability)
        if states is None:
            state = binding.setting.applies(binding.controller)
        else:
            if key not in states:
                states[key] = binding.setting.applies(binding.controller)
            state = states[key]
        # Modern shares controls with other writers and must reapply its gates.
        # Classic skips unchanged enabled/visibility/tooltip writes; writes made
        # outside the binder are not repaired.
        if binding.scope is not None and binding.scope.is_gated():
            if binding.applied_state == state:
                return
            binding.applied_state = state
        widget = binding.widget
        if state.hidden:
            if not widget.isHidden():
                binding.hidden_by_binder = True
                widget.hide()
        elif binding.hidden_by_binder:
            binding.hidden_by_binder = False
            widget.show()
        if widget.testAttribute(Qt.WidgetAttribute.WA_ForceDisabled) == state.enabled:
            widget.setEnabled(state.enabled)
        if isinstance(widget, QLineEdit):
            widget.setReadOnly(not state.enabled)
        # Keep the gate inspectable even when an informative tooltip takes precedence.
        status: str = "" if state.enabled else state.reason
        if widget.statusTip() != status:
            widget.setStatusTip(status)
        # The applicability's tooltip, else its reason while disabled; when
        # neither applies the control's own tooltip returns (A15: a control
        # never ends up without one). A tooltip set by the dock meanwhile is
        # left alone.
        tip = state.tooltip or ("" if state.enabled else state.reason)
        applied = getattr(binding, "applied_tooltip", None)
        if tip:
            if widget.toolTip() != tip:
                widget.setToolTip(tip)
            binding.applied_tooltip = tip
        elif applied is not None:
            if widget.toolTip() == applied:
                widget.setToolTip(getattr(binding, "base_tooltip", "") or binding.setting.label)
            binding.applied_tooltip = None

    def _apply_scoped_command(self, trigger: QAction | QWidget, controller: ToolController,
                              command: Command, scope: _BindingScope | None) -> None:
        is_gated_widget: bool = (scope is not None and scope.is_gated()
                                 and isinstance(trigger, QWidget))
        if is_gated_widget:
            # Collapsed Classic groups disable children by inheritance. Store
            # the command's own gate before expansion can reveal the control.
            state: Applicability = command.state(controller)
            if trigger.testAttribute(Qt.WidgetAttribute.WA_ForceDisabled) == state.enabled:
                trigger.setEnabled(state.enabled)
        # Cache the actual applied state, including view moves, for refresh's comparison.
        self._command_states[trigger] = self._apply_command(trigger, controller, command)

    @staticmethod
    def _apply_command(trigger: QAction | QWidget, controller: ToolController, command: Command) -> Applicability:
        state: Applicability = command.state(controller)
        is_enabled: bool = trigger.isEnabled()
        if is_enabled != state.enabled:
            trigger.setEnabled(state.enabled)
        # Only a gate is a status tip: an enabled trigger's description on hover
        # would flood Modern's status strip, which mirrors the status bar.
        status: str = "" if state.enabled else state.reason
        if trigger.statusTip() != status:
            trigger.setStatusTip(status)
        tip = state.tooltip or ("" if state.enabled else state.reason) or command.description
        if trigger.toolTip() != tip:
            trigger.setToolTip(tip)
        return state


    def pending_invalid(self):
        """The first bound field holding input that cannot be committed, as
        (widget, key, reason), or None (§2.4 step 2)."""
        self._prepared = None
        for binding in self._bindings:
            widget = binding.widget
            if binding.value_state is not ValueState.CONCRETE and not binding.edited:
                continue
            if isinstance(widget, (QLineEdit, QAbstractSpinBox)) and widget.isEnabled() \
                    and not widget.hasAcceptableInput():
                text = widget.text() if isinstance(widget, QLineEdit) else widget.lineEdit().text()
                return widget, binding.key, f"{binding.setting.label}: {text!r} is not a valid value"
        prepared = []
        # Capture and check generated fields before any commit can refresh a
        # neighbouring editor. An edited flag alone is not a concrete change.
        for binding in tuple(self._bindings):
            widget, setting, controller = binding.widget, binding.setting, binding.controller
            if not widget.isEnabled():
                continue
            if _discard_draft_if_target_changed(binding):
                self._to_widget(binding)
                continue
            value = None
            focus = widget
            if hasattr(widget, "capture_draft"):
                draft = widget.capture_draft(binding.key)
                if draft is None and not binding.pending:
                    continue
                focus = widget.draft_focus_widget()
                if draft is not None and draft.error:
                    return focus, binding.key, f"{setting.label}: {draft.error}"
                value = (draft.value if draft is not None else binding.pending_value
                         if setting.commit_policy is CommitPolicy.EXPLICIT else freeze_value(binding.read()))
            elif binding.pending:
                value = binding.pending_value if setting.commit_policy is CommitPolicy.EXPLICIT else binding.read()
            elif setting.commit_policy is CommitPolicy.EDITING_FINISHED \
                    and isinstance(widget, (QAbstractSpinBox, QLineEdit)) \
                    and (binding.value_state is ValueState.CONCRETE or binding.edited):
                value = read_pending(widget, binding.key)
                if binding.value_state is ValueState.CONCRETE:
                    current: object = controller.get(setting.name)
                    if values_equal(value, current) or _matches_committed_display(binding, current):
                        continue
            else:
                continue
            error = setting.check(controller, value)
            if error:
                return focus, binding.key, f"{setting.label}: {error}"
            if setting.choices is not None:
                choice = next((c for c in setting.choice_list(controller) if values_equal(c.value, value)), None)
                if choice is None or not choice.enabled:
                    return focus, binding.key, (choice.reason if choice else "This choice is no longer available")
            if setting.state_source is StateSource.RECORDS and hasattr(controller, "field_for"):
                record_value: object = freeze_value(setting.coerce(value))
                prepared.append(prepare_record_edit(focus, binding.key, controller, record_value))
            else:
                value = freeze_value(value)
                def commit(b=binding, v=value):
                    # Captured previews commit the captured value, never a sibling-refreshed widget.
                    if b.pending and b.setting.commit_policy is CommitPolicy.PREVIEW:
                        accepted = b.controller.preview(b.setting.name, v) is not False
                        accepted = accepted and b.controller.commit_preview(b.setting.name)
                    else:
                        accepted = b.controller.set(b.setting.name, v)
                    if not accepted:
                        raise ValueError(f"{b.setting.label}: edit refused")
                    b.pending = b.edited = False
                    if hasattr(b.widget, "clear_draft"):
                        b.widget.clear_draft()
                    self._to_widget(b)
                prepared.append(PendingEdit(focus, binding.key, lambda: None, commit,
                                           PendingIdentity(None, binding.key), value))
        for key, root, prepare in tuple(self._editor_preparers):
            try:
                prepared.extend(prepare())  # read every editor before any live edit refreshes/deletes widgets
            except PendingInputError as exc:
                return exc.widget, exc.key, str(exc)
            except Exception as exc:
                return root, key, f"{key}: {exc}"
        unique = {}
        for edit in prepared:
            previous = unique.get(edit.identity)
            if previous is not None:
                if not values_equal(previous.value, edit.value):
                    return edit.widget, edit.key, f"{edit.key}: Conflicting pending values"
            else:
                unique[edit.identity] = edit
        prepared = list(unique.values())
        context, maps = {}, {}
        for edit in prepared:
            try:
                if edit.stage is not None:
                    operations = edit.stage()
                    if operations:
                        maps.setdefault(edit.document, []).append((edit, operations))
                elif edit.validate_shared is not None:
                    edit.validate_shared(context)
                else:
                    edit.validate()
            except Exception as exc:
                return edit.widget, edit.key, f"{edit.key}: {exc}"
        from .. import kernel
        for document, edits in maps.items():
            active = edits[0][0]

            def operations():
                nonlocal active
                for active, ops in edits:
                    yield from ops

            try:
                # One sequential scratch staging per map. The lazy stream
                # identifies the offending editor if a kernel gate refuses.
                kernel.stage_operations(document.preview_bytes, operations())
            except Exception as exc:
                return active.widget, active.key, f"{active.key}: {exc}"
        self._prepared = prepared
        return None


    def commit_pending(self, key=None):
        """Commit captured unfinished input, retaining explicit Apply/preview support."""
        if self._prepared is None:
            invalid = self.pending_invalid()
            if invalid is not None:
                raise PendingInputError(*invalid)
        prepared, self._prepared = self._prepared, None
        committed = []
        for edit in prepared:
            if key is not None and edit.key != key:
                continue
            try:
                result = edit.commit()
                # Object drafts distinguish a refused frozen target from a no-op.
                # Other record adapters may return False for equal encoded values.
                if result is False and edit.key == "objects.properties":
                    raise ValueError("Pending edit refused")
            except Exception as exc:
                raise PendingInputError(edit.widget, edit.key, f"{edit.key}: {exc}") from exc
            committed.append(edit.key)
        for binding in self._bindings:
            if binding.key in committed:
                binding.pending = binding.edited = False
                if hasattr(binding.widget, "clear_draft"):
                    binding.widget.clear_draft()
                self._to_widget(binding)
        return committed


def widget_row(widgets, columns=None):
    """A layout of widgets: one row (Legacy docks), or a grid of ``columns``
    for Modern Tool Details' narrow panel."""
    from PySide6.QtWidgets import QGridLayout, QHBoxLayout
    if columns is None:
        layout = QHBoxLayout()
        for widget in widgets:
            layout.addWidget(widget)
        return layout
    layout = QGridLayout()
    for index, widget in enumerate(widgets):
        layout.addWidget(widget, index // columns, index % columns)
    return layout


def dock_context(parent, controllers=None, binder=None):
    """The hub and binder a dock binds to: given ones, its parent's, or a
    private pair stored on the parent so sibling docks share it (tests build
    docks on a bare QMainWindow)."""
    if controllers is None:
        controllers = getattr(parent, "controllers", None)
    if controllers is None:
        from ..controllers import Controllers
        from ..session import Session
        from .prompts import QtPrompts
        controllers = Controllers(Session(parent), prompts=QtPrompts(parent))
        if parent is not None:
            parent.controllers = controllers
    if binder is None:
        binder = getattr(parent, "binder", None)
    if binder is None:
        binder = Binder(controllers.registry, parent)
        if parent is not None:
            parent.binder = binder
    return controllers, binder


class DockScroll(QScrollArea):
    """Scrolls a dock's body vertically. Stacked docks then add a small minimum
    height to the Legacy window, not their forms' full heights; the body keeps
    its minimum width, so dock columns size as they did unscrolled."""

    def __init__(self, body=None):
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        if body is not None:
            self.setWidget(body)

    def minimumSizeHint(self):
        hint, body = super().minimumSizeHint(), self.widget()
        if body is None:
            return hint
        width = body.minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width() + 2 * self.frameWidth()
        return QSize(max(hint.width(), width), hint.height())

    def event(self, event):
        if event.type() == QEvent.Type.LayoutRequest:
            self.updateGeometry()  # the body's minimum width changed
        return super().event(event)


class ForwardingDock(QDockWidget):
    """A Legacy dock around a shared editor widget (the recorded test results): the
    editor owns the state and logic both shells use; attribute access that the
    dock lacks goes to the editor, so callers keep the dock's old interface."""

    def _mount(self, editor_class, *args, **kwargs):
        # Hold the editor before its __init__ runs, so release() reaches an
        # editor whose construction raised after connecting callbacks.
        editor = editor_class.__new__(editor_class)
        self.__dict__["editor"] = editor
        editor_class.__init__(editor, *args, **kwargs)
        self.setWidget(DockScroll(editor))

    def __getattr__(self, name):
        editor = self.__dict__.get("editor")
        if editor is None or name == "editor":
            raise AttributeError(name)
        return getattr(editor, name)

    def release(self):
        editor = self.__dict__.get("editor")
        if editor is not None:
            editor.release()
