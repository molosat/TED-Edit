"""Playback leaves no control stale (Setting.local, Command.reads_view).

A playback frame re-syncs only the cinematic controller's bindings and
commands, and a view move re-checks only the commands that read the view.
Whatever a provider reads, directly or through the session, the view or a
helper, the outcome must be what a full refresh shows: on land and space,
in both shells, with a placement type configured and look-through moving
the 3D camera, every bound control and command trigger shows the state a
full re-evaluation gives, after every frame, a key step, pause and stop.
"""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QSpinBox

from tededit.controllers.schema import Setting
from tededit.d3d.camera import EditorCamera
from tededit.ui import d3d_view, main_window
from tededit.ui.bindings import Binder
from tededit.ui.classic.lazy_dock import LazyDock
from editing_helpers import (TerrainPickingD3DView, app, fake_3d, fake_provider,  # noqa: F401
                             make_window, object_map)
from test_d3d_view_lifecycle import FakeRenderer
from test_ui_interface_switch import switch


def binders(window):
    return [binder for binder in window.findChildren(Binder) if not binder.deferred and not binder._suspended]


def shown_value(binding):
    """The value the control shows; an editor showing no acceptable value
    (an empty searchable choice) says so instead, and that is compared too."""
    try:
        return repr(binding.read())
    except ValueError as exc:
        return f"unreadable: {exc}"


def _bound(widget, name):
    value = getattr(widget, name, None)
    return value() if callable(value) else value


def shown_choices(widget):
    """The choices a control offers, each with its availability and reason."""
    if hasattr(widget, "choice_items"):
        return tuple(widget.choice_items())
    if isinstance(widget, QComboBox):
        model = widget.model()
        return tuple((widget.itemData(i), widget.itemText(i),
                      bool(model.flags(model.index(i, 0)) & Qt.ItemFlag.ItemIsEnabled),
                      widget.itemData(i, Qt.ItemDataRole.ToolTipRole))
                     for i in range(widget.count()))
    return None


def presented(binding):
    """Everything the binder presents for one setting: availability (enabled,
    hidden, tooltip), the value and its value state, the choices with their
    availability, and the numeric bounds of a spin, slider or composite."""
    widget = binding.widget
    return (binding.key, widget.isEnabled(), binding.hidden_by_binder, widget.toolTip(), shown_value(binding),
            binding.value_state, widget.property("valueState"), shown_choices(widget),
            _bound(widget, "minimum"), _bound(widget, "maximum"))


def displayed(binder):
    """What every bound control and command trigger shows."""
    controls = tuple(presented(binding) for binding in binder._bindings)
    commands = tuple((command.id, trigger.isEnabled(), trigger.toolTip())
                     for trigger, _controller, command in binder._commands)
    return controls, commands


def evaluate_every_provider(hub):
    """Every registered provider in the current state; an exception fails."""
    for _, (controller, setting) in hub.registry.settings():
        setting.applies(controller)
        setting.choice_list(controller)
        setting.bounds(controller)
        setting.state_of(controller)
        controller.label_for(setting.name)
    for _, (controller, command) in hub.registry.commands():
        command.state(controller)


def settle(window, app):
    """One full refresh of every binder, so later comparisons see only what
    happens after it. Only an injected provider needs it (its state changes
    with no announcement); opening a map and setting up playback leave every
    display current without one, and placement_window checks that."""
    app.processEvents()
    for binder in binders(window):
        binder._resync = True
        binder.request_refresh()


def assert_current(window, app, label):
    app.processEvents()                 # the posted view-move check runs in its own turn
    evaluate_every_provider(window.controllers)
    checked = 0
    for binder in binders(window):
        shown = displayed(binder)
        binder._resync = True           # a full refresh: every binding and command, values too
        binder.request_refresh()
        fresh = displayed(binder)
        for kind, before, after in (("control", shown[0], fresh[0]), ("command", shown[1], fresh[1])):
            stale = [(b, a) for b, a in zip(before, after) if b != a]
            assert not stale, f"{label}: stale {kind}s {stale}"
        checked += len(shown[0]) + len(shown[1])
    assert checked, label
    return checked


def centre_trigger_enabled(window):
    states = [trigger.isEnabled() for binder in binders(window)
              for trigger, _controller, command in binder._commands if command.id == "objects.place_at_centre"]
    assert states
    assert len(set(states)) == 1
    return states[0]


def placement_window(make_window, app, monkeypatch, kind, shell):
    """A map with objects and a placement type, a cinematic whose look-through
    camera sees the map at frame 0 and looks at the sky from frame 100, and
    the 3D view current."""
    # The real D3D9 view (camera, look-through, centre pick) without GPU work.
    monkeypatch.setattr(d3d_view, "Renderer", FakeRenderer)
    monkeypatch.setattr(main_window, "create_terrain_view", TerrainPickingD3DView)
    window = make_window()
    monkeypatch.setattr(window, "_check_terrain_context", lambda: None)
    document = object_map(kind)
    window.show_document(document)
    window.view_host.show_workspace("3d")
    app.processEvents()
    window.template_provider = fake_provider(document)
    window.type_names = window.template_provider.names
    hub = window.controllers
    hub.objects.provider = window.template_provider
    if shell == "modern":
        assert switch(window, app, "modern")[0]
    else:
        # This consistency check includes the editors that were eager before M2.
        for dock in window.shell.docks.values():
            if isinstance(dock, LazyDock):
                dock.ensure_built()
        # Compare each command's own availability without a collapsed
        # checkable container imposing an unrelated disabled state.
        for page in window.shell.tool_pane.pages.values():
            for group in page.groups.values():
                if group.isCheckable():
                    group.setChecked(True)
        window.placement_dock.show()
        window.cinematics_dock.show()
        app.processEvents()
    assert isinstance(window.terrain_view, TerrainPickingD3DView), window.renderer_failure
    window.terrain_view.camera = EditorCamera((320, 320, 0), 80, 0, 900)
    assert hub.objects.set("placement_type", hub.objects.provider.choices()[0])
    hub.registry.run("cinematic.new")
    tec = hub.session.cinematic_document
    eye = (300., 300., 500.)
    for slot, positions in ((0, (eye, eye)), (1, ((320., 320., 0.), (300., 300., 1000.)))):
        for row, (frame, position) in enumerate(zip((0, 100), positions)):
            tec.add_key(slot, frame)
            tec.set_key_field(slot, row, "position", position)
    hub.cinematics.set("slot", 0)
    hub.cinematics.set("end_frame", 200)
    hub.cinematics.set("look_through", True)
    app.processEvents()                 # no full refresh: the open itself must leave every display current
    return window


@pytest.mark.parametrize("kind", ["land", "space"])
@pytest.mark.parametrize("shell", ["legacy", "modern"])
def test_every_control_is_current_through_playback(make_window, app, monkeypatch, kind, shell):
    window = placement_window(make_window, app, monkeypatch, kind, shell)
    hub = window.controllers
    cinematics, clock = hub.cinematics, hub.cinematics.clock
    assert_current(window, app, "before playback")
    assert hub.registry.run("cinematic.play") and clock.state == "playing"
    clock._timer.stop()                 # frames come from tick() here, not wall time
    seen = set()
    while clock.tick(4 / 30.):          # four frames a tick, to the End frame (200)
        assert_current(window, app, f"frame {cinematics.get('frame')}")
        seen.add(centre_trigger_enabled(window))
    assert clock.state == "paused" and cinematics.get("frame") == 200
    assert seen == {True, False}        # the look-through camera left the map and the trigger followed
    assert_current(window, app, "paused at the end")
    assert hub.registry.run("cinematic.previous_key")
    assert cinematics.get("frame") == 100
    assert_current(window, app, "previous key")
    assert hub.registry.run("cinematic.stop") and clock.state == "stopped"
    assert_current(window, app, "stopped")
    assert hub.registry.run("cinematic.play")
    clock._timer.stop()
    clock.tick(10 / 30.)
    assert hub.registry.run("cinematic.pause") and clock.state == "paused"
    assert_current(window, app, "paused")
    hub.cinematics.set("look_through", False)
    assert_current(window, app, "look-through off")


def test_place_at_view_centre_follows_the_look_through_camera(make_window, app, monkeypatch):
    """with look-through on, frames whose camera sees no
    map disable Place at view centre, through the pause after them."""
    window = placement_window(make_window, app, monkeypatch, "land", "modern")
    hub = window.controllers
    app.processEvents()
    assert centre_trigger_enabled(window) and hub.registry.state("objects.place_at_centre").enabled
    assert hub.registry.run("cinematic.play")
    clock = hub.cinematics.clock
    clock._timer.stop()
    clock.tick(150 / 30.)               # frame 150: the camera looks at the sky
    app.processEvents()
    assert not hub.registry.state("objects.place_at_centre").enabled
    assert not centre_trigger_enabled(window)
    assert hub.registry.run("cinematic.pause")
    app.processEvents()
    assert not centre_trigger_enabled(window)
    hub.cinematics.set("frame", 0)      # back over the map
    app.processEvents()
    assert centre_trigger_enabled(window)


def test_view_moves_re_check_only_the_view_commands_once_a_turn(make_window, app, monkeypatch):
    """Navigation emits many camera changes a turn: one re-check follows,
    of the commands that read the view and nothing else."""
    window = placement_window(make_window, app, monkeypatch, "land", "modern")
    hub = window.controllers
    app.processEvents()
    moved, applied = [], []
    original_moved = hub.view_moved
    monkeypatch.setattr(hub, "view_moved", lambda: moved.append(True) or original_moved())
    original_apply = Binder._apply_command

    def spy(trigger, controller, command):
        applied.append(command.id)
        return original_apply(trigger, controller, command)
    monkeypatch.setattr(Binder, "_apply_command", staticmethod(spy))
    hub.cinematics.set("look_through", False)
    app.processEvents()
    moved.clear()
    applied.clear()
    view = window.terrain_view
    for distance in (700, 800, 900, 1000, 1100):
        view.camera = EditorCamera((320, 320, 0), 80, 0, distance)
    bar = window.view.horizontalScrollBar()
    bar.setValue(bar.value() + 5)
    assert not moved                    # posted, not run inside the move
    app.processEvents()
    assert moved == [True]
    assert applied and set(applied) == {"objects.place_at_centre"}


def test_a_view_move_posted_before_close_is_dropped(make_window, app, monkeypatch):
    """The close releases the binders; a view move posted before it, or one
    arriving after it, never reaches the controllers."""
    window = placement_window(make_window, app, monkeypatch, "land", "legacy")
    hub = window.controllers
    app.processEvents()
    moved = []
    monkeypatch.setattr(hub, "view_moved", lambda: moved.append(True))
    window._view_moved()                # posted
    window._detach_tasks()              # the close marks the window closed, then releases
    window._view_moved()                # after the close: not even posted
    app.processEvents()
    assert not moved and not window._view_move_pending


def _sequence_controller(controller):
    return controller.id in ("cinematics", "events")


def _frame_through_snapshot(hub):
    """The cinematic frame as an indirect reader sees it: a session snapshot."""
    return dict(hub.session.snapshot().playback)["cinematic"]


@pytest.mark.parametrize("presentation", ["bounds", "choices"])
def test_the_outcome_check_catches_an_indirect_frame_read(make_window, app, monkeypatch, presentation):
    """A provider of another controller that reads the frame through a session
    snapshot (no get, no playback lookup) is not re-synced by a frame change;
    the outcome check must see the stale bounds or choices, not let the
    forced refresh correct them silently."""
    window = placement_window(make_window, app, monkeypatch, "land", "legacy")
    hub = window.controllers
    bindings = [binding for binder in binders(window) for binding in binder._bindings
                if not _sequence_controller(binding.controller)]
    if presentation == "bounds":
        target = next(b for b in bindings if isinstance(b.widget, (QSpinBox, QDoubleSpinBox))
                      and b.setting.range is not None and not callable(b.setting.range))
        original = Setting.bounds

        def bounds(self, controller):
            if self is target.setting:
                low, high = original(self, controller)
                return low, high + _frame_through_snapshot(hub)
            return original(self, controller)
        monkeypatch.setattr(Setting, "bounds", bounds)
    else:
        target = next(b for b in bindings if b.setting.choices is not None
                      and len(b.setting.choice_list(b.controller)) >= 2)
        original = Setting.choice_list

        def choice_list(self, controller):
            choices = original(self, controller)
            if self is target.setting and _frame_through_snapshot(hub) == 0:
                current = controller.get(self.name)
                spare = next(c for c in reversed(choices) if c.value != current)
                return tuple(c for c in choices if c is not spare)
            return choices
        monkeypatch.setattr(Setting, "choice_list", choice_list)
    settle(window, app)                             # the injected provider's frame-0 state is shown
    assert_current(window, app, "frame 0")
    assert hub.registry.run("cinematic.play")
    clock = hub.cinematics.clock
    clock._timer.stop()
    clock.tick(4 / 30.)
    assert hub.cinematics.get("frame") == 4
    with pytest.raises(AssertionError, match=f"frame 4: stale controls .*{target.key}"):
        assert_current(window, app, "frame 4")
