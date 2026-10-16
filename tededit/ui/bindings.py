"""Two-way bindings between shell widgets and controller settings (§2.2).

Generated controls bind by widget type; bespoke editors register under their
setting key so coverage checks can find them. A shell owns one Binder and
releases it when the shell is retired, so no signal reaches a retired widget.
"""

from PySide6.QtCore import QObject, Qt
from PySide6.QtGui import QAction, QColor, QIcon, QPixmap
from PySide6.QtWidgets import QAbstractButton, QAbstractSlider, QAbstractSpinBox, QCheckBox, QComboBox, QLineEdit

from ..controllers.schema import CommitPolicy, ValueState


def _swatch(slot):
    from ..raster import slot_palette
    pixmap = QPixmap(14, 14)
    pixmap.fill(QColor(*map(int, slot_palette()[slot])))
    return QIcon(pixmap)


DECORATIONS = {"layer_swatches": _swatch}


class Links:
    """Signal connections owned by one object; release() disconnects them all."""

    def __init__(self):
        self._items = []

    def connect(self, signal, slot):
        signal.connect(slot)
        self._items.append((signal, slot))

    def release(self):
        for signal, slot in self._items:
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        self._items.clear()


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


def _reader(widget, setting):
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
    if isinstance(widget, QComboBox):
        if widget.isEditable():
            return lambda value: widget.setEditText("" if value is None else str(value))
        if setting.choices is not None:
            return lambda value: widget.setCurrentIndex(widget.findData(value))
        return lambda value: widget.setCurrentIndex(widget.findText("" if value is None else str(value)))
    if isinstance(widget, QAbstractButton):
        return lambda value: widget.setChecked(bool(value))
    if isinstance(widget, QLineEdit):
        return lambda value: widget.setText("" if value is None else str(value))
    if isinstance(widget, (QAbstractSpinBox, QAbstractSlider)):
        return lambda value: widget.setValue(0 if value is None else value)
    raise TypeError(f"No generated binding for {type(widget).__name__}")


def _signal(widget, setting):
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
        self._editor_preparers = []
        self._prepared = None
        self._links = Links()
        self._watched = set()
        self._writing = 0

    def _watch(self, controller):
        if id(controller) in self._watched:
            return
        self._watched.add(id(controller))
        self._links.connect(controller.changed, lambda name, c=controller: self._controller_changed(c, name))
        self._links.connect(controller.availability_changed, self.refresh)

    def bind(self, widget, key, *, read=None, write=None, signal=None):
        controller, setting = self.registry.setting(key)
        self._watch(controller)
        binding = _Binding(widget, key, controller, setting,
                           read or _reader(widget, setting), write or _writer(widget, setting))
        self._bindings.append(binding)
        self.widgets.setdefault(key, []).append(widget)
        if isinstance(widget, QLineEdit):
            self._links.connect(widget.textEdited, lambda *_, b=binding: self._mark_edited(b))
        elif isinstance(widget, QAbstractSpinBox):
            self._links.connect(widget.lineEdit().textEdited,
                                lambda *_, b=binding: self._mark_edited(b))
        self._links.connect(signal if signal is not None else _signal(widget, setting),
                            lambda *_, b=binding: self._from_widget(b))
        self._sync_choices(binding)
        self._to_widget(binding)
        self._apply(binding)
        return widget

    def bind_command(self, trigger, command_id, *, run=True):
        controller, command = self.registry.command(command_id)
        self._watch(controller)
        self.triggers.setdefault(command_id, []).append(trigger)
        self._commands.append((trigger, controller, command))
        if run:
            signal = trigger.triggered if isinstance(trigger, QAction) else trigger.clicked
            self._links.connect(signal, lambda *_, c=command_id: self.registry.run(c))
        self._apply_command(trigger, controller, command)
        return trigger

    def register_editor(self, key, widget, *, prepare=None):
        self.editors.setdefault(key, []).append(widget)
        if prepare is not None:
            self._editor_preparers.append((key, widget, prepare))
        return widget

    def refresh(self, *_):
        for binding in self._bindings:
            choices_changed = self._sync_choices(binding)
            if choices_changed or binding.value_state is not binding.setting.state_of(binding.controller):
                self._to_widget(binding)
            self._apply(binding)
        for trigger, controller, command in self._commands:
            self._apply_command(trigger, controller, command)

    def release(self):
        self.cancel_pending()
        self._links.release()
        self._watched.clear()
        self._bindings.clear()
        self._commands.clear()
        self._editor_preparers.clear()
        self._prepared = None

    def _controller_changed(self, controller, name):
        key = f"{controller.id}.{name}"
        for binding in self._bindings:
            if binding.key == key:
                self._sync_choices(binding)
                self._to_widget(binding)
        # One setting can gate another (the tool gates Target height).
        self.refresh()

    def _mark_edited(self, binding):
        if not self._writing:
            binding.edited = True

    def commit_pending(self, key=None):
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
            if not binding.pending or key is not None and binding.key != key:
                continue
            binding.pending = False
            if binding.setting.commit_policy is CommitPolicy.PREVIEW:
                binding.controller.cancel_preview(binding.setting.name)
            self._to_widget(binding)

    def _from_widget(self, binding):
        if self._writing:
            return
        widget, setting, controller = binding.widget, binding.setting, binding.controller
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
        value = binding.read()
        if setting.commit_policy is CommitPolicy.EXPLICIT:
            binding.pending, binding.pending_value = True, value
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

    def _to_widget(self, binding):
        widget = binding.widget
        self._writing += 1
        blocked = widget.blockSignals(True)
        try:
            bounds = binding.setting.bounds(binding.controller)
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
            placeholder = binding.placeholder if state is ValueState.CONCRETE else state.value.title()
            if isinstance(widget, QCheckBox):
                widget.setTristate(binding.tristate or state is ValueState.MIXED)
                widget.setText(binding.button_text + (" (Unset)" if state is ValueState.UNSET else ""))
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
        if not isinstance(widget, QComboBox) or widget.isEditable() or setting.choices is None:
            return False
        choices = setting.choice_list(binding.controller)
        current = [(widget.itemData(i), widget.itemText(i)) for i in range(widget.count())]
        rebuild = current != [(choice.value, choice.label) for choice in choices]
        decorate = DECORATIONS.get(setting.editor_id)
        self._writing += 1
        blocked = widget.blockSignals(True)
        try:
            if rebuild:
                widget.clear()
                for choice in choices:
                    if decorate is not None:
                        widget.addItem(decorate(choice.value), choice.label, choice.value)
                    else:
                        widget.addItem(choice.label, choice.value)
            for index, choice in enumerate(choices):
                item = widget.model().item(index)
                item.setEnabled(choice.enabled)
                item.setToolTip(choice.reason)
        finally:
            widget.blockSignals(blocked)
            self._writing -= 1
        return rebuild

    @staticmethod
    def _apply(binding):
        state = binding.setting.applies(binding.controller)
        widget = binding.widget
        if state.hidden:
            if not widget.isHidden():
                binding.hidden_by_binder = True
                widget.hide()
        elif binding.hidden_by_binder:
            binding.hidden_by_binder = False
            widget.show()
        widget.setEnabled(state.enabled)
        if isinstance(widget, QLineEdit):
            widget.setReadOnly(not state.enabled)
        if state.tooltip is not None:
            widget.setToolTip(state.tooltip)

    @staticmethod
    def _apply_command(trigger, controller, command):
        state = command.state(controller)
        trigger.setEnabled(state.enabled)
        if state.tooltip is not None:
            trigger.setToolTip(state.tooltip)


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
