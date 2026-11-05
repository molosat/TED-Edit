"""Setting.local: no other controller's provider reads a local setting.

A binder re-syncs only the owning controller when a local setting changes
(ui/bindings.py _controller_changed), so the playback frame does not re-sync
every binding and command of the editor 30 times a second. That is only
correct while every applicability, choices, range, value state and command
availability provider of the other controllers leaves the value alone; this
walks all of them, across every tool and with a map, objects, a cinematic
and a replay open, and records each read of another controller's setting.

Read tracking sees reads through get, _values and the playback mapping, not
every indirect path (a copied snapshot, a helper elsewhere). The outcome is
pinned by tests/test_playback_display_consistency.py: during playback every
displayed control equals a full refresh. This walk names the culprit early.
"""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")

from tededit.replay import ReplayDocument
from editing_helpers import app, fake_3d, make_window, object_map  # noqa: F401


class _Probe:
    """The controller whose providers are being evaluated, and what they read."""

    def __init__(self):
        self.reader = None
        self.reads = set()

    def note(self, owner, name):
        if self.reader is not None and owner is not self.reader:
            self.reads.add((self.reader.id, owner.id, name))


class _TrackedValues(dict):
    def __init__(self, values, probe, owner, names=None):
        super().__init__(values)
        self._probe, self._owner, self._names = probe, owner, names or {}

    def _noted(self, key):
        self._probe.note(self._owner(key) if callable(self._owner) else self._owner, self._names.get(key, key))

    def __getitem__(self, key):
        self._noted(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._noted(key)
        return super().get(key, default)

    def __contains__(self, key):
        self._noted(key)
        return super().__contains__(key)

    # Whole-mapping reads (a session snapshot copies items()) read every key.
    def _all(self):
        for key in super().keys():
            self._noted(key)

    def items(self):
        self._all()
        return super().items()

    def values(self):
        self._all()
        return super().values()

    def keys(self):
        self._all()
        return super().keys()

    def __iter__(self):
        self._all()
        return super().__iter__()

    def copy(self):
        self._all()
        return dict(super().items())


def _track(hub, probe, monkeypatch):
    for controller in hub.all():
        original = controller.get

        def get(name, _controller=controller, _original=original):
            probe.note(_controller, name)
            return _original(name)
        monkeypatch.setattr(controller, "get", get)
        controller._values = _TrackedValues(controller._values, probe, controller)
    # The playback frames live on the session, keyed by document kind.
    owners = {c.kind: c for c in hub.all() if getattr(c, "kind", "") in hub.session.playback}
    session = hub.session
    session.playback = _TrackedValues(session.playback, probe, owners.__getitem__,
                                      {kind: "frame" for kind in owners})


def _evaluate(controller):
    """Every provider a binder or a command trigger evaluates for controller."""
    evaluated = 0
    for setting in controller.SETTINGS:
        for provider in (setting.applies, setting.choice_list, setting.bounds, setting.state_of,
                         lambda c, name=setting.name: c.label_for(name)):
            provider(controller)        # a provider that raises fails the test
            evaluated += 1
    for command in controller.COMMANDS:
        command.state(controller)
        evaluated += 1
    return evaluated


def _walk(hub, probe):
    evaluated = 0
    for controller in hub.all():
        probe.reader = controller
        try:
            evaluated += _evaluate(controller)
        finally:
            probe.reader = None
    return evaluated


def test_no_provider_reads_another_controllers_local_setting(make_window, app, monkeypatch):
    window = make_window()
    hub = window.controllers
    local = {(controller.id, setting.name) for _, (controller, setting) in hub.registry.settings()
             if setting.local}
    assert ("cinematics", "frame") in local and ("events", "frame") in local
    probe = _Probe()
    _track(hub, probe, monkeypatch)
    evaluated = _walk(hub, probe)                                     # no map
    window.show_document(object_map())
    app.processEvents()
    hub.registry.run("cinematic.new")
    hub.events.set_document(ReplayDocument.new("objects.ted", frame_count=600))
    window._set_selection((11,))
    hub.cinematics.set("slot", 0)
    hub.cinematics.set("frame", 10)
    hub.cinematics.add_key()
    hub.events.set("frame", 5)
    tools = [choice.value for choice in hub.session_controller.choices("tool")]
    assert len(tools) > 5
    for tool in tools:
        hub.session_controller.set("tool", tool)
        app.processEvents()
        evaluated += _walk(hub, probe)
    hub.cinematics.clock.play()
    try:
        evaluated += _walk(hub, probe)                                # while playing
    finally:
        hub.cinematics.clock.stop()
    assert evaluated > 1000
    # The walk sees cross-controller reads (the tool gates many settings), so
    # it would see a read of a local setting the same way.
    assert any(owner == "session" and name == "tool" for _, owner, name in probe.reads)
    offending = sorted(read for read in probe.reads if read[1:] in local)
    assert not offending, f"providers read another controller's local setting: {offending}"


def test_the_tracker_sees_a_frame_read_through_a_session_snapshot(make_window, monkeypatch):
    """Session.snapshot() copies the playback frames with items(): a provider
    reading the frame that way is recorded like a direct read."""
    hub = make_window().controllers
    probe = _Probe()
    _track(hub, probe, monkeypatch)
    probe.reader = hub.objects
    try:
        dict(hub.session.snapshot().playback)
    finally:
        probe.reader = None
    assert {("objects", "cinematics", "frame"), ("objects", "events", "frame")} <= probe.reads


def test_only_the_sequence_controllers_read_the_playback_frames():
    """The walk sees the branches its states reach; this source check covers
    the rest for the playback frames, which live on the session."""
    import re
    from pathlib import Path
    import tededit.controllers as controllers
    pattern = re.compile(r"""playback|\.get\(\s*["']frame["']""")
    found = [f"{path.name}:{number}" for path in sorted(Path(controllers.__file__).parent.glob("*.py"))
             if path.name != "sequences.py"
             for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
             if pattern.search(line) and not line.lstrip().startswith("#")]
    assert not found, found


def test_a_playback_frame_re_syncs_only_the_cinematic_controls(make_window, app, monkeypatch):
    """The playback tick: a frame change re-syncs the cinematic controller's
    bindings and commands (the timeline, Previous/Next Key) and no others,
    while a tool change still gates another controller's field."""
    from tededit.ui.bindings import Binder
    from test_ui_interface_switch import switch
    window = make_window()
    window.show_document(object_map())
    hub = window.controllers
    hub.registry.run("cinematic.new")
    assert switch(window, app, "modern")[0]
    assert window.shell.activate_entry("Cinematics")
    for _ in range(5):   # the view's move announcement (Cinematics folds the browser) lands first
        app.processEvents()
    hub.cinematics.set("slot", 0)
    hub.cinematics.add_key()                                          # a key at frame 0
    synced = []
    for name in ("_apply_command", "_apply"):
        original = getattr(Binder, name)

        def spy(*args, _original=original, **kwargs):
            controller = args[1] if len(args) > 2 else args[0].controller
            synced.append(controller.id)
            return _original(*args, **kwargs)
        monkeypatch.setattr(Binder, name, staticmethod(spy))
    synced.clear()
    hub.cinematics.set("frame", 30)
    app.processEvents()
    assert synced and set(synced) == {"cinematics"}
    assert hub.registry.state("cinematic.previous_key").enabled
    assert window.shell.activate_entry("Height")
    app.processEvents()
    target = window.shell.binder.widgets["height.target"][0]
    hub.session_controller.set("tool", "Raise")
    app.processEvents()
    assert not target.isEnabled()
    hub.session_controller.set("tool", "Set height")
    app.processEvents()
    assert target.isEnabled() and "height" in synced                  # shared: every controller follows
