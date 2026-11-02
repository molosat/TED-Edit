"""Real-widget regressions for the setting binding contract."""

from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit, QPushButton, QSpinBox

from tededit.controllers.base import ToolController
from tededit.controllers.schema import Choice, CommitPolicy, Registry, Setting, ValueState
from tededit.session import Session
from tededit.ui.bindings import Binder
from test_controller_base import app  # noqa: F401


def test_availability_refresh_leaves_other_controllers_applicability_alone(app):
    calls = []

    class Controller(ToolController):
        SETTINGS = (Setting("value", int, 10, "Value", "Test", 0,
                            applicability=lambda c: calls.append(c.id) or c.state),)

    from tededit.controllers.schema import Applicability
    first = Controller(SimpleNamespace(session=Session(), host=None))
    second = Controller(SimpleNamespace(session=Session(), host=None))
    first.id, second.id = "first", "second"
    first.state = second.state = Applicability()
    registry = Registry()
    registry.add(first)
    registry.add(second)
    binder = Binder(registry)
    spins = QSpinBox(), QSpinBox(), QSpinBox()
    binder.bind(spins[0], "first.value")
    binder.bind(spins[1], "first.value")
    binder.bind(spins[2], "second.value")
    calls.clear()
    first.state = Applicability.when(False, "disabled")
    first.refresh()
    assert calls == ["first"]  # shared provider evaluated once; second's inputs did not change
    assert not spins[0].isEnabled() and not spins[1].isEnabled() and spins[2].isEnabled()
    binder.release()


def test_an_incremental_refresh_syncs_a_provided_spin_and_slider_range(app):
    """A range provider that changes with no value or choice change (a land
    map opened under a bound height spin) reaches a plain spin and slider on
    the controller's availability refresh, without a full refresh; an
    unchanged range does not rewrite the widget."""
    from PySide6.QtWidgets import QDoubleSpinBox, QSlider

    class Controller(ToolController):
        id = "ranged"
        SETTINGS = (Setting("height", float, 0.0, "Height", "Test", 0, decimals=3, range=lambda c: c.bounds),
                    Setting("step", int, 0, "Step", "Test", 1, range=lambda c: c.steps))

    controller = Controller(SimpleNamespace(session=Session(), host=None))
    controller.bounds, controller.steps = (0.0, 99.99), (0, 10)
    registry = Registry()
    registry.add(controller)
    binder = Binder(registry)
    spin, slider = QDoubleSpinBox(), QSlider()
    spin.setDecimals(3)
    binder.bind(spin, "ranged.height")
    binder.bind(slider, "ranged.step")
    assert (spin.minimum(), spin.maximum()) == (0.0, 99.99) and (slider.minimum(), slider.maximum()) == (0, 10)
    writes = []
    original = Binder._to_widget
    binder._to_widget = lambda binding: writes.append(binding.key) or original(binder, binding)
    controller.refresh()                # nothing changed: no widget rewrite
    assert writes == []
    controller.bounds, controller.steps = (-1600.0, 1599.951), (-5, 50)
    controller.refresh()
    assert (spin.minimum(), spin.maximum()) == (-1600.0, 1599.951)
    assert (slider.minimum(), slider.maximum()) == (-5, 50)
    assert sorted(writes) == ["ranged.height", "ranged.step"]
    binder.release()


def test_a_local_setting_re_syncs_only_its_controller_and_a_shared_one_every_controller(app):
    """Setting.local (the playback frame): its change leaves the other
    controllers' bindings and commands alone, while a change to a shared
    setting still reaches a provider in another controller that reads it."""
    from tededit.controllers.schema import Applicability, Command
    calls = []

    class Owner(ToolController):
        id = "owner"
        SETTINGS = (Setting("frame", int, 0, "Frame", "Test", 0, local=True,
                            applicability=lambda c: calls.append(("owner", "frame")) or Applicability()),
                    Setting("mode", str, "a", "Mode", "Test", 1))
        COMMANDS = (Command("owner.go", "Go", "go",
                            availability=lambda c: calls.append(("owner", "go")) or Applicability()),)

        def go(self):
            return True

    class Reader(ToolController):
        id = "reader"
        SETTINGS = (Setting("value", int, 0, "Value", "Test", 0,
                            applicability=lambda c: calls.append(("reader", "value")) or Applicability.when(
                                c.hub.owner.get("mode") == "a", "Mode b")),)
        COMMANDS = (Command("reader.go", "Go", "go",
                            availability=lambda c: calls.append(("reader", "go")) or Applicability()),)

        def go(self):
            return True

    hub = SimpleNamespace(session=Session(), host=None)
    owner, reader = Owner(hub), Reader(hub)
    hub.owner = owner
    registry = Registry()
    registry.add(owner)
    registry.add(reader)
    binder = Binder(registry)
    frame, value = QSpinBox(), QSpinBox()
    frame.setRange(0, 1000)
    binder.bind(frame, "owner.frame")
    binder.bind(value, "reader.value")
    buttons = QPushButton(), QPushButton()
    binder.bind_command(buttons[0], "owner.go")
    binder.bind_command(buttons[1], "reader.go")
    calls.clear()
    assert owner.set("frame", 12)
    assert frame.value() == 12
    assert calls and {who for who, _ in calls} == {"owner"}       # the reader was not re-synced
    calls.clear()
    assert owner.set("mode", "b")                                  # shared: the reader follows
    assert ("reader", "value") in calls and ("reader", "go") in calls and not value.isEnabled()
    binder.release()


def bound(setting, widget):
    class Controller(ToolController):
        id = "sample"
        SETTINGS = (setting,)

        def __init__(self, hub):
            super().__init__(hub)
            self.state = ValueState.CONCRETE
            self.options = (Choice("a", "A"), Choice("b", "B"))
            self.calls = []

        def set(self, name, value, **kwargs):
            self.calls.append(("set", value))
            self.state = ValueState.CONCRETE
            return super().set(name, value, **kwargs)

        def preview(self, name, value):
            self.calls.append(("preview", value))
            return super().preview(name, value)

        def commit_preview(self, name):
            self.calls.append(("commit", name))
            return super().commit_preview(name)

        def cancel_preview(self, name):
            self.calls.append(("cancel", name))
            return super().cancel_preview(name)

    controller = Controller(SimpleNamespace(session=Session(), host=None))
    registry = Registry()
    registry.add(controller)
    binder = Binder(registry)
    return controller, binder


def type_text(widget, text):
    widget.selectAll()
    QTest.keyClicks(widget, text)


@pytest.mark.parametrize("tracking", [False, True])
def test_editing_finished_text_and_spin_policies(app, tracking):
    line = QLineEdit()
    controller, binder = bound(Setting("value", str, "old", "Value", "Test", 0,
                                      commit_policy=CommitPolicy.EDITING_FINISHED), line)
    binder.bind(line, "sample.value")
    type_text(line, "new")
    assert controller.get("value") == "old"
    QTest.keyClick(line, Qt.Key.Key_Return)
    assert controller.get("value") == "new" and controller.calls == [("set", "new")]
    binder.release()

    spin = QSpinBox()
    spin.setKeyboardTracking(tracking)
    controller, binder = bound(Setting("value", int, 10, "Value", "Test", 0,
                                      commit_policy=CommitPolicy.EDITING_FINISHED), spin)
    binder.bind(spin, "sample.value")
    type_text(spin.lineEdit(), "20")
    assert controller.get("value") == 10
    QTest.keyClick(spin, Qt.Key.Key_Return)
    assert controller.get("value") == 20
    if not tracking:
        spin.setValue(30)
        assert controller.get("value") == 30
        spin.stepUp()
        assert controller.get("value") == 31
    binder.release()


def test_explicit_text_waits_for_apply_and_can_cancel(app):
    line = QLineEdit()
    controller, binder = bound(Setting("value", str, "old", "Value", "Test", 0,
                                      commit_policy=CommitPolicy.EXPLICIT), line)
    binder.bind(line, "sample.value")
    type_text(line, "draft")
    assert controller.get("value") == "old" and controller.calls == []
    QTest.keyClick(line, Qt.Key.Key_Return)
    controller.refresh()
    assert line.text() == "draft" and controller.get("value") == "old"
    cancel = QPushButton("Cancel")
    cancel.clicked.connect(lambda: binder.cancel_pending("sample.value"))
    cancel.click()
    assert line.text() == "old" and controller.calls == []
    type_text(line, "saved")
    apply = QPushButton("Apply")
    apply.clicked.connect(lambda: binder.commit_pending("sample.value"))
    apply.click()
    assert controller.get("value") == "saved" and controller.calls == [("set", "saved")]
    binder.release()


def test_preview_spin_routes_preview_commit_and_cancel(app):
    spin = QSpinBox()
    controller, binder = bound(Setting("value", int, 10, "Value", "Test", 0,
                                      commit_policy=CommitPolicy.PREVIEW), spin)
    binder.bind(spin, "sample.value")
    spin.stepUp()
    assert controller.calls == [("preview", 11)] and controller.get("value") == 11
    binder.cancel_pending("sample.value")
    assert spin.value() == controller.get("value") == 10
    assert controller.calls[-1] == ("cancel", "value")
    spin.stepUp()
    assert binder.commit_pending("sample.value")
    assert controller.calls[-1] == ("commit", "value")
    controller.close_transients()
    assert spin.value() == controller.get("value") == 11
    spin.stepUp()
    binder.release()
    assert controller.get("value") == 11


@pytest.mark.parametrize("state", [ValueState.MIXED, ValueState.UNSET])
@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("kind", ["check", "text", "spin", "choice"])
def test_nonconcrete_values_render_without_committing(app, state, refresh, kind):
    widget = {"check": QCheckBox, "text": QLineEdit, "spin": QSpinBox,
              "choice": QComboBox}[kind]()
    value_type, default = {"check": (bool, False), "text": (str, "old"),
                           "spin": (int, 10), "choice": (str, "a")}[kind]
    setting = Setting("value", value_type, default, "Value", "Test", 0,
                      value_state=lambda c: c.state,
                      choices=(Choice("a", "A"), Choice("b", "B")) if kind == "choice" else None,
                      commit_policy=CommitPolicy.EDITING_FINISHED if kind == "text" else CommitPolicy.IMMEDIATE)
    controller, binder = bound(setting, widget)
    if not refresh:
        controller.state = state
    binder.bind(widget, "sample.value")
    if refresh:
        controller.state = state
        controller.refresh()
    assert widget.property("valueState") == state.value
    if kind == "check":
        assert widget.checkState() == (Qt.CheckState.PartiallyChecked if state is ValueState.MIXED
                                       else Qt.CheckState.Unchecked)
    elif kind == "choice":
        assert widget.currentIndex() == -1 and widget.placeholderText() == state.value.title()
    else:
        editor = widget.lineEdit() if kind == "spin" else widget
        assert editor.text() == "" and editor.placeholderText() == state.value.title()
        widget.editingFinished.emit()  # focus alone must not apply the placeholder
    controller.refresh()
    assert controller.calls == [] and controller.get("value") == default
    if kind == "check":
        widget.click()
        assert controller.get("value") is True
    elif kind == "choice":
        QTest.keyClick(widget, Qt.Key.Key_Down)
        assert controller.get("value") in ("a", "b")
    else:
        type_text(editor, "25" if kind == "spin" else "edited")
        QTest.keyClick(widget, Qt.Key.Key_Return)
        assert controller.get("value") == (25 if kind == "spin" else "edited")
    assert controller.calls and all(call[0] == "set" for call in controller.calls)
    controller.state = ValueState.CONCRETE
    controller.refresh()
    assert widget.property("valueState") == "concrete"
    binder.release()


def test_choice_refresh_disables_reasons_and_reenables(app):
    combo = QComboBox()
    controller, binder = bound(Setting("value", str, "a", "Value", "Test", 0,
                                      choices=lambda c: c.options), combo)
    binder.bind(combo, "sample.value")
    controller.options = (Choice("a", "A"), Choice("b", "B", False, "Unavailable"))
    controller.refresh()
    item = combo.model().item(1)
    assert not item.isEnabled() and item.toolTip() == "Unavailable"
    controller.options = (Choice("a", "A"), Choice("b", "B", False, "Still unavailable"))
    controller.refresh()
    assert combo.model().item(1).toolTip() == "Still unavailable"
    controller.options = (Choice("a", "A"), Choice("b", "B", True, "Available again"))
    controller.refresh()
    assert combo.model().item(1).isEnabled()
    assert combo.model().item(1).toolTip() == "Available again"
    assert combo.currentData() == "a" and controller.calls == []
    binder.release()


@pytest.mark.parametrize("options", [
    (Choice("a", "Same"), Choice("b", "Same")),
    (Choice("a", "Renamed"), Choice("b", "Renamed")),
    (Choice("b", "Same"), Choice("a", "Same")),
], ids=["duplicate-labels", "renamed", "reordered"])
def test_choice_edits_compare_item_identity(app, options):
    combo = QComboBox()
    controller, binder = bound(Setting("value", str, "a", "Value", "Test", 0,
                                      choices=lambda c: c.options), combo)
    binder.bind(combo, "sample.value")
    try:
        controller.options = options
        controller.refresh()
        assert combo.currentData() == "a" and controller.calls == []
        combo.setCurrentIndex(combo.findData("b"))
        assert controller.get("value") == "b" and controller.calls == [("set", "b")]
        controller.refresh()
        assert combo.currentData() == "b" and controller.calls == [("set", "b")]
    finally:
        binder.release()


def test_editable_choice_edits_compare_text(app):
    combo = QComboBox()
    combo.setEditable(True)
    combo.addItem("a", "unrelated-data")
    controller, binder = bound(Setting("value", str, "a", "Value", "Test", 0,
                                      choices=lambda c: c.options), combo)
    binder.bind(combo, "sample.value")
    try:
        combo.setEditText("a")
        assert controller.calls == []
        combo.setEditText("edited")
        assert controller.get("value") == "edited" and controller.calls == [("set", "edited")]
    finally:
        binder.release()
