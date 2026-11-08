"""The backdrop and planet helper, both shells (Phase 8 M9 verification criteria, Decision 7;
X9, E11, Review Focus 5): Tools > "Place backdrop or planet..." reads the
type list on a worker, the dialog's number boxes keep OK disabled for text
that is no in-range number, Preview moves the camera to the game's space pose
and shows a ghost (view state only), Cancel restores the camera, and Place
writes one "Place backdrop" entry at the previewed position bit for bit. Every
refusal leaves the map byte-identical. The dialog is driven through its
widgets with ``exec`` stubbed; the list job through a recorded
``run_background``."""

import hashlib
import os
import threading

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu, QDialog, QDialogButtonBox, QLabel

from tededit import camera_math, kernel, space_backdrop, space_props
from tededit.d3d import overlays
from tededit.ui import backdrop_dialog
from tededit.ui.transfer_dialogs import NumberBox
from editing_helpers import app, fake_3d, fake_provider, make_window, object_map  # noqa: F401
from gameplay_helpers import crc, space_gameplay_map, space_provider_for
from test_ui_interface_switch import switch

COMMAND = "space.backdrop"
ALDERAAN = "Alderaan_Backdrop_Large"


@pytest.fixture(params=["legacy", "modern"])
def shell(request):
    return request.param


def state(doc):
    return hashlib.sha256(doc.preview_bytes).hexdigest(), doc.history.entries(), doc.dirty


class Rig:
    """A window on a space map with the space catalogue; background jobs
    recorded as (name, operation, deliver); statuses collected."""

    def __init__(self, window, doc, monkeypatch):
        self.window, self.doc, self.hub = window, doc, window.controllers
        self.jobs, self.statuses, self.dialogs = [], [], []
        monkeypatch.setattr(window, "run_background",
                            lambda name, operation, deliver: self.jobs.append((name, operation, deliver)))
        self.hub.backdrop.status.connect(lambda level, text: self.statuses.append((level, text)))

    def deliver_all(self):
        """Run every recorded job (on the test thread) and deliver it, in order."""
        jobs, self.jobs[:] = list(self.jobs), []
        for _name, operation, deliver in jobs:
            try:
                result = operation()
            except Exception as exc:
                result = exc
            deliver(result)

    def open(self, monkeypatch, script):
        """Trigger the menu action; ``script(dialog)`` runs in place of the
        modal loop and returns nothing (the dialog's own buttons close it)."""
        def exec_(dialog):
            self.dialogs.append(dialog)
            dialog.show()
            script(dialog)
            dialog.hide()
            return dialog.result()
        monkeypatch.setattr(backdrop_dialog.BackdropDialog, "exec", exec_)
        opened = len(self.dialogs)
        self.window._update_actions()
        action = self.window.command_actions[COMMAND]
        assert action.isEnabled()
        action.trigger()
        assert len(self.dialogs) == opened + 1


def open_space(make_window, app, shell, monkeypatch, *, document=None, xml=True):
    window = make_window()
    doc = document if document is not None else space_gameplay_map()
    window.show_document(doc)
    provider = space_provider_for(doc, xml=xml)
    window.template_provider = provider
    window.controllers.objects.provider = provider
    app.processEvents()
    window._update_actions()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    return Rig(window, doc, monkeypatch)


@pytest.fixture
def rig(make_window, app, shell, monkeypatch):
    return open_space(make_window, app, shell, monkeypatch)


def ok_button(dialog):
    return dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)


def click(button):
    QTest.mouseClick(button, Qt.LeftButton)


def replace_text(box, text):
    edit = box.lineEdit()
    QTest.keyClick(edit, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    if text:
        QTest.keyClicks(edit, text)
    else:
        QTest.keyClick(edit, Qt.Key.Key_Delete)


def preview_pose(window):
    table = camera_math.game_table(window.game_data, space=True)
    return space_backdrop.preview_camera((0.0, 0.0), table)


def bits(values):
    return np.asarray(values, dtype=np.float32).view(np.uint32).tolist()


def ghost_lists(window):
    """The 2D view's pushed ghost and the ghost list both 3D views draw."""
    state_2d = window.view._object_overlays
    return state_2d.backdrop_ghost, overlays.ghost_list(state_2d)


# -- the command ------------------------------------------------------------------------

def test_command_gates(make_window, app, shell, monkeypatch):
    rig = open_space(make_window, app, shell, monkeypatch)
    window, hub = rig.window, rig.hub
    assert COMMAND in window.shell.reachable()
    action = window.command_actions[COMMAND]
    menu: QMenu = (window.shell.classic_menus.ted_edit_menus["tools"]
            if window.shell.name == "legacy" else window.tools_menu)
    assert action in menu.actions() and action.text() == "Place backdrop or planet..."
    assert hub.backdrop.command_state(COMMAND).enabled

    def gated(reason):
        got = hub.backdrop.command_state(COMMAND)
        assert not got.enabled and got.reason == reason
        window._update_actions()
        assert not window.command_actions[COMMAND].isEnabled()
        opened = []
        monkeypatch.setattr(backdrop_dialog.BackdropDialog, "exec", lambda dialog: opened.append(dialog) or 0)
        hub.backdrop.open_dialog()        # the handler itself refuses too
        assert opened == [] and rig.jobs == []

    # An open stroke.
    rig.doc.begin_stroke("Held")
    gated("Finish the stroke first")
    rig.doc.history.cancel_stroke()
    # A read-only map.
    rig.doc.errors["objects"] = "damaged"
    gated("Object editing is unavailable on this map")
    del rig.doc.errors["objects"]
    assert hub.backdrop.command_state(COMMAND).enabled
    # No game XML.
    hub.objects.provider.xml = None
    gated("Needs the game XML (Settings > Game folder)")
    # A land map.
    doc = object_map()
    window.show_document(doc)
    provider = fake_provider(doc)
    window.template_provider = hub.objects.provider = provider
    app.processEvents()
    gated("Backdrops and planets are space map objects")


def test_types_on_a_worker_and_stale_dropped(rig, monkeypatch):
    """Review Focus 5: the list loads only through the recorded job, off the
    GUI thread; a game switch drops the old job's delivery and runs a new
    one; an older job's failure is silent and the latest one's reports."""
    window, hub = rig.window, rig.hub
    threads, real_read = [], space_props.read

    def read(catalogue, name):
        threads.append(threading.current_thread())
        return real_read(catalogue, name)
    monkeypatch.setattr(space_props, "read", read)

    def on_a_worker(job):
        out = {}

        def run():
            try:
                out["result"] = job[1]()
            except Exception as exc:
                out["result"] = exc
        worker = threading.Thread(target=run)
        worker.start()
        worker.join()
        return out["result"]

    seen = {}

    def script(dialog):
        assert not dialog.type_box.isEnabled() and "Reading backdrop types..." in dialog.list_note.text()
        assert not ok_button(dialog).isEnabled() and dialog.values() is None
        assert [name for name, _op, _d in rig.jobs] == ["backdrop.types"] and threads == []
        old = rig.jobs.pop()
        old_result = on_a_worker(old)
        # A game switch while the list is loading: the old delivery is dropped.
        window._game_generation += 1
        hub.backdrop.game_changed()
        assert [name for name, _op, _d in rig.jobs] == ["backdrop.types"]
        old[2](old_result)
        assert not dialog.type_box.isEnabled() and hub.backdrop.types() is None
        new = rig.jobs.pop()
        new[2](on_a_worker(new))
        assert dialog.type_box.isEnabled() and dialog.type_box.count() == 5
        assert [t.name for t in hub.backdrop.types()][0] == ALDERAAN
        # Two more switches, the second under the same generation (the same
        # key): the older job's failure is silent, the latest one's reports.
        window._game_generation += 1
        hub.backdrop.game_changed()
        older = rig.jobs.pop()
        hub.backdrop.game_changed()
        latest = rig.jobs.pop()
        assert rig.jobs == []
        older[2](RuntimeError("old failure"))
        seen["after old"] = list(rig.statuses)
        latest[2](RuntimeError("new failure"))
        seen["after new"] = list(rig.statuses)
        seen["note"] = dialog.list_note.text()
        seen["enabled"] = dialog.type_box.isEnabled()
        click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))

    rig.open(monkeypatch, script)
    assert threads and all(thread is not threading.main_thread() for thread in threads)
    assert seen["after old"] == []
    assert seen["after new"] == [("error", "Backdrop types: RuntimeError: new failure")]
    assert "new failure" in seen["note"] and not seen["enabled"]


def test_cached_list_needs_no_job(rig, monkeypatch):
    """The cache, the job and the delivery share one key: a second open
    under the same game and catalogue starts no job."""
    def first(dialog):
        rig.deliver_all()
        click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))
    rig.open(monkeypatch, first)

    def second(dialog):
        assert rig.jobs == [] and dialog.type_box.isEnabled() and dialog.type_box.count() == 5
        click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))
    rig.open(monkeypatch, second)
    # A new catalogue (same game generation) is a new key.
    rig.hub.objects.provider.xml = space_provider_for(rig.doc).xml

    def third(dialog):
        assert [name for name, _op, _d in rig.jobs] == ["backdrop.types"] and not dialog.type_box.isEnabled()
        click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))
    rig.open(monkeypatch, third)


def test_catalogue_swap_while_loading_reads_the_new_one(rig, monkeypatch):
    """A new catalogue under the same game while the list is loading: the
    delivery's key no longer matches, so it is dropped and the current
    catalogue's job runs."""
    seen = {}

    def script(dialog):
        (old,) = rig.jobs
        rig.jobs.clear()
        rig.hub.objects.provider.xml = space_provider_for(rig.doc).xml
        old[2](old[1]())
        seen["after old"] = (dialog.type_box.isEnabled(), rig.hub.backdrop.types())
        seen["new jobs"] = [name for name, _op, _d in rig.jobs]
        rig.deliver_all()
        seen["after new"] = dialog.type_box.count()
        click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))

    rig.open(monkeypatch, script)
    assert seen["after old"] == (False, None)
    assert seen["new jobs"] == ["backdrop.types"] and seen["after new"] == 5


# -- the dialog -------------------------------------------------------------------------

BAD_TEXTS = [("bearing", text) for text in ("-", "1e", "")] + \
            [("distance", text) for text in ("-", "1e", "", "2.5")] + \
            [("offset", text) for text in ("-", "1e", "")] + \
            [("heading", text) for text in ("-", "1e", "")]


def test_numberboxes_keep_ok_disabled(rig, monkeypatch):
    """Review Focus 5: '-', '1e', an empty box and 2.5 in the 0-2 distance
    never enable OK; Enter is swallowed and nothing changes."""
    before = state(rig.doc)
    seen = []

    def script(dialog):
        rig.deliver_all()
        ok = ok_button(dialog)
        assert ok.isEnabled() and ok.text() == "Place"
        for name, text in BAD_TEXTS:
            box = getattr(dialog, name)
            kept = box.lineEdit().text()
            replace_text(box, text)
            seen.append((name, text, ok.isEnabled(), dialog.values(), box.lineEdit().text()))
            QTest.keyClick(box, Qt.Key.Key_Return)
            assert dialog.result() != QDialog.DialogCode.Accepted and dialog.isVisible()
            replace_text(box, kept)
            assert ok.isEnabled(), (name, kept)
        click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))

    rig.open(monkeypatch, script)
    for name, text, enabled, values, shown in seen:
        assert not enabled and values is None and shown == text, (name, text)
    assert state(rig.doc) == before and rig.doc.history.labels == ()
    assert rig.hub.backdrop.ghost == ()


def test_no_scale_field(rig, monkeypatch):
    seen = {}

    def script(dialog):
        rig.deliver_all()
        boxes = dialog.findChildren(NumberBox)
        seen["boxes"] = sorted(box.objectName() for box in boxes)
        seen["labels"] = [label.text() for label in dialog.findChildren(QLabel)]
        dialog.type_box.setCurrentIndex(1)            # Coruscant_Backdrop
        seen["coruscant"] = [label.text() for label in dialog.findChildren(QLabel)]
        dialog.type_box.setCurrentIndex(2)            # Moon_Small: its own defaults
        seen["moon"] = (dialog.bearing.value(), dialog.distance.value(), dialog.offset.value())
        click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))

    rig.open(monkeypatch, script)
    assert seen["boxes"] == ["bearingBox", "distanceBox", "headingBox", "offsetBox"]
    assert not any("scale" in name.casefold() for name in seen["boxes"])
    assert "Scale_Factor 500 (XML, read-only)" in seen["labels"] and "Layer depth -2500" in seen["labels"]
    # E9 observed the game camera at yaw 0 looking toward +y (M13 R8): the note says so, not THEORY.
    assert backdrop_dialog.CAMERA_NOTE in seen["labels"] and "OBSERVED, E9" in backdrop_dialog.CAMERA_NOTE
    assert not any("THEORY" in text for text in seen["labels"])
    assert "Scale_Factor 75 (XML, read-only)" in seen["coruscant"] and "Layer depth -1300" in seen["coruscant"]
    assert seen["moon"] == (0.0, 1.2, -3000.0)


def test_preview_then_cancel_restores(rig, monkeypatch):
    window, hub = rig.window, rig.hub
    before_pose = hub.camera.current()
    before = state(rig.doc)
    expected = preview_pose(window)
    assert not camera_math.same_pose(before_pose, expected)
    ghost = ((crc(ALDERAAN), (0.0, 1000.0, -4000.0), 0.0),)
    seen = {}

    def script(dialog):
        rig.deliver_all()
        click(dialog.preview_button)
        seen["pose"] = hub.camera.current()
        seen["ghost"] = hub.backdrop.ghost
        seen["lists"] = ghost_lists(window)
        seen["readout"] = dialog.readout.text()
        # A box change while previewing moves the ghost (and keeps the pose).
        replace_text(dialog.bearing, "90.0")
        seen["moved"] = hub.backdrop.ghost
        click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))

    rig.open(monkeypatch, script)
    assert camera_math.same_pose(seen["pose"], expected)
    assert seen["ghost"] == ghost
    pushed, listed = seen["lists"]
    assert pushed == ghost and set(ghost) <= set(listed)
    assert "(0, 1000, -4000)" in seen["readout"]
    (_crc, (x, y, z), _h), = seen["moved"]
    assert (x, round(y, 3), z) == (1000.0, 0.0, -4000.0)
    # Cancel: no ghost anywhere, the pose before the first Preview, the map untouched.
    assert hub.backdrop.ghost == () and ghost_lists(window)[0] == ()
    assert camera_math.same_pose(hub.camera.current(), before_pose)
    assert state(rig.doc) == before and rig.dialogs[-1].result() == QDialog.DialogCode.Rejected


def test_box_change_while_previewing_keeps_the_moved_camera(rig, monkeypatch):
    """M9 deferred minor: once previewing, a box change moves the ghost
    only; a camera the user moved since Preview stays where it is."""
    hub, seen = rig.hub, {}

    def script(dialog):
        rig.deliver_all()
        click(dialog.preview_button)
        moved = camera_math.orbit(hub.camera.current(), 40, 0)
        hub.camera.set_pose(moved)
        seen["moved"] = hub.camera.current()
        replace_text(dialog.bearing, "90.0")
        seen["after"] = hub.camera.current()
        seen["ghost"] = hub.backdrop.ghost
        click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))

    rig.open(monkeypatch, script)
    assert camera_math.same_pose(seen["after"], seen["moved"])
    (_crc, (x, y, _z), _h), = seen["ghost"]
    assert (x, round(y, 3)) == (1000.0, 0.0)


def test_place_after_edits_while_previewing_equals_the_ghost(rig, monkeypatch):
    """Preview, then box edits (the ghost follows, the camera stays), then
    Place: the placed object is the last ghost, bit for bit."""
    hub, seen = rig.hub, {}

    def script(dialog):
        rig.deliver_all()
        dialog.type_box.setCurrentIndex(1)
        click(dialog.preview_button)
        replace_text(dialog.bearing, "71.5")
        replace_text(dialog.distance, "0.61")
        replace_text(dialog.offset, "-321.0")
        replace_text(dialog.heading, "-14.0")
        seen["ghost"] = hub.backdrop.ghost
        click(ok_button(dialog))

    rig.open(monkeypatch, script)
    (type_crc, position, heading), = seen["ghost"]
    assert rig.dialogs[-1].result() == QDialog.DialogCode.Accepted
    (placed,) = rig.doc.objects
    assert placed.type_crc == type_crc
    assert bits(placed.position) == bits(position)
    assert placed.rotation[2] == pytest.approx(heading)


def test_type_list_redelivery_keeps_the_typed_values(rig, monkeypatch):
    """M9 deferred minor: a re-delivery of the type list (the same type
    still chosen) keeps the bearing, distance and offset typed; choosing
    another type still writes its defaults."""
    seen = {}

    def script(dialog):
        rig.deliver_all()
        dialog.type_box.setCurrentIndex(dialog.type_box.count() - 1)     # not the first item
        assert dialog.type_box.currentIndex() > 0
        replace_text(dialog.bearing, "45.0")
        replace_text(dialog.distance, "1.5")
        replace_text(dialog.offset, "-100.0")
        chosen = dialog.type_box.currentText()
        rig.hub.backdrop.types_changed.emit()
        seen["kept"] = (dialog.type_box.currentText() == chosen, dialog.bearing.value(), dialog.distance.value(),
                        dialog.offset.value())
        other = next(i for i in range(dialog.type_box.count()) if dialog.type_box.itemText(i) != chosen)
        dialog.type_box.setCurrentIndex(other)
        defaults = space_backdrop.defaults_for(dialog.type_box.currentText())
        seen["other"] = ((dialog.bearing.value(), dialog.distance.value(), dialog.offset.value()),
                         (defaults.bearing, defaults.distance, defaults.offset))
        click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))

    rig.open(monkeypatch, script)
    assert seen["kept"] == (True, 45.0, 1.5, -100.0)
    assert seen["other"][0] == pytest.approx(seen["other"][1])


def test_preview_from_the_tactical_preview_then_cancel(rig, monkeypatch):
    """M11 final review 1: a pose captured while the tactical preview is on
    never outlives it. Preview ends the tactical preview with a restore
    before it keeps its pose, so Cancel returns the pose held before the
    tactical preview (no Hor+, no tactical far clip), never the posed
    tactical camera."""
    window, hub = rig.window, rig.hub
    from dataclasses import replace
    pose = replace(hub.camera.current(), yaw_deg=33.0, distance=640.0)
    hub.camera.set_pose(pose)
    pose = hub.camera.current()
    before = state(rig.doc)
    tac = hub.tactical
    assert tac.set_preview(True) and hub.camera.current().hor_plus
    seen = {}

    def script(dialog):
        rig.deliver_all()
        click(dialog.preview_button)
        seen["active"] = tac.active()
        seen["pose"] = hub.camera.current()
        seen["saved"] = hub.backdrop._saved_pose
        click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))

    rig.open(monkeypatch, script)
    assert seen["active"] is False
    assert camera_math.same_pose(seen["pose"], preview_pose(window))
    assert camera_math.same_pose(seen["saved"], pose) and not seen["saved"].hor_plus
    final = hub.camera.current()
    assert camera_math.same_pose(final, pose)
    assert not final.hor_plus and final.far == pose.far
    assert not tac.active() and state(rig.doc) == before


def test_place_equals_the_preview(rig, monkeypatch):
    """Review Focus 5: one "Place backdrop" entry at the previewed ghost's
    (x, y, z) bit for bit, selected; the camera stays at the preview."""
    window, hub = rig.window, rig.hub
    seen = {}

    def script(dialog):
        rig.deliver_all()
        dialog.type_box.setCurrentIndex(1)            # Coruscant_Backdrop
        replace_text(dialog.bearing, "33.3")
        replace_text(dialog.distance, "0.77")
        replace_text(dialog.offset, "-1234.5")
        replace_text(dialog.heading, "12.5")
        click(dialog.preview_button)
        seen["ghost"] = hub.backdrop.ghost
        click(ok_button(dialog))

    rig.open(monkeypatch, script)
    (type_crc, position, heading), = seen["ghost"]
    assert rig.dialogs[-1].result() == QDialog.DialogCode.Accepted
    assert rig.doc.history.labels == ("Place backdrop",) and rig.doc.dirty
    (placed,) = rig.doc.objects
    assert placed.type_crc == type_crc == crc("Coruscant_Backdrop")
    assert bits(placed.position) == bits(position)
    assert position[2] == space_props.field_z(-1300.0, -1234.5)
    assert hub.objects.selected_ids() == (placed.objectid,)
    assert camera_math.same_pose(hub.camera.current(), preview_pose(window))
    assert hub.backdrop.ghost == () and ghost_lists(window)[0] == ()
    assert any(level == "info" and "Coruscant_Backdrop" in text for level, text in rig.statuses)


def _outside(rig, dialog, monkeypatch):
    replace_text(dialog.distance, "2.00")             # 2 x 2000 = 4000 > 2500


def _unplaceable(rig, dialog, monkeypatch):
    def refuse(choice):
        raise kernel.WriteRefusal("no-template", f"Missing XML type: {choice.name}")
    monkeypatch.setattr(rig.hub.objects.provider, "resolve", refuse)


def _stroke(rig, dialog, monkeypatch):
    rig.doc.begin_stroke("Held")


def _edited(rig, dialog, monkeypatch):
    from tededit.controllers.prefabs import choice_for
    provider = rig.hub.objects.provider
    rig.doc.place_object(provider, choice_for(provider, "Black_hole", {}), 0.0, 0.0, z=0.0, label="Other edit")


REFUSALS = {
    "outside the extent": (_outside, "lies outside the map's space extent"),
    "unplaceable type": (_unplaceable, "Missing XML type"),
    "stroke opened after Preview": (_stroke, "Finish the stroke first"),
    "map edited after the dialog opened": (_edited, "The map changed while the dialog was open"),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_refusals_byte_identical(rig, monkeypatch, case):
    """Review Focus 5: each refusal reports and leaves bytes, entries and
    dirty unchanged; the dialog stays open."""
    setup, reason = REFUSALS[case]
    seen = {}

    def script(dialog):
        rig.deliver_all()
        click(dialog.preview_button)
        setup(rig, dialog, monkeypatch)
        seen["before"] = state(rig.doc)
        click(ok_button(dialog))
        seen["after"] = state(rig.doc)
        seen["result"] = dialog.result()
        seen["open"] = dialog.isVisible()
        rig.doc.history.cancel_stroke()
        click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))

    rig.open(monkeypatch, script)
    assert seen["result"] != QDialog.DialogCode.Accepted and seen["open"]
    assert any(level == "warning" and reason in text for level, text in rig.statuses), rig.statuses
    assert seen["after"] == seen["before"]
    assert not any(obj.type_crc == crc(ALDERAAN) for obj in rig.doc.objects)


# -- a review ------------------------------------------------------------

def test_preview_refused_while_look_through_drives_the_view(rig, monkeypatch, app):
    """while cinematic Look Through drives the
    rendered camera, Preview is refused with its reason in the dialog and the
    status bar; the camera and the ghost are untouched. With Look Through off
    (the same real toggle), Preview shows the game pose."""
    from tededit.controllers.backdrop import LOOK_THROUGH
    window, hub = rig.window, rig.hub
    hub.registry.run("cinematic.new")
    assert hub.session.cinematic_document is not None
    # The real toggle: the V command (the Cinematics tool's viewport key, its
    # menu entry and the dock's checkbox all set this one setting).
    assert hub.registry.state("cinematic.toggle_look_through").enabled
    hub.registry.run("cinematic.toggle_look_through")
    app.processEvents()
    assert hub.cinematics.get("look_through")
    if window.shell.name == "legacy":
        assert window.cinematics_dock.look_through.isChecked()
    before_pose = hub.camera.current()
    seen = {}

    def refused(dialog):
        rig.deliver_all()
        click(dialog.preview_button)
        seen["pose"], seen["ghost"] = hub.camera.current(), hub.backdrop.ghost
        seen["note"], seen["shown"] = dialog.preview_note.text(), dialog.preview_note.isVisible()
        seen["previewing"] = dialog.previewing
        click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))

    rig.open(monkeypatch, refused)
    assert camera_math.same_pose(seen["pose"], before_pose) and seen["ghost"] == ()
    assert seen["note"] == LOOK_THROUGH and seen["shown"] and not seen["previewing"]
    assert ("warning", LOOK_THROUGH) in rig.statuses
    assert hub.cinematics.get("look_through")                  # Preview never changes it
    hub.registry.run("cinematic.toggle_look_through")
    app.processEvents()
    assert not hub.cinematics.get("look_through")

    def shown(dialog):
        rig.deliver_all()
        click(dialog.preview_button)
        seen["pose"], seen["note"] = hub.camera.current(), dialog.preview_note.text()
        seen["ghost"] = hub.backdrop.ghost
        click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))

    rig.open(monkeypatch, shown)
    assert camera_math.same_pose(seen["pose"], preview_pose(window))
    assert seen["note"] == "" and seen["ghost"]


@pytest.mark.parametrize("close", ["cancel", "place"])
def test_the_dialog_drops_its_revision(rig, monkeypatch, close):
    """a review (non-blocking): the revision read before the dialog (and
    with it the document) is not held once the dialog has closed."""
    seen = {}

    def script(dialog):
        rig.deliver_all()
        seen["held"] = rig.hub.backdrop._revision
        button = ok_button(dialog) if close == "place" else dialog.buttons.button(
            QDialogButtonBox.StandardButton.Cancel)
        click(button)

    rig.open(monkeypatch, script)
    assert seen["held"] is not None and seen["held"][0] is rig.doc
    assert rig.hub.backdrop._revision is None
    assert (rig.doc.history.labels == ("Place backdrop",)) == (close == "place")


def test_a_new_catalogue_never_reuses_the_cached_list(rig, monkeypatch):
    """the list's key holds the catalogue itself, never
    its id(), which a later catalogue can reuse once the old one is freed
    (simulated: every object at one address)."""
    from tededit.controllers import backdrop as module
    monkeypatch.setattr(module, "id", lambda _obj: 1, raising=False)

    def first(dialog):
        rig.deliver_all()
        click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))

    rig.open(monkeypatch, first)
    assert rig.hub.backdrop.types()
    rig.hub.objects.provider.xml = space_provider_for(rig.doc).xml
    assert rig.hub.backdrop.types() is None and rig.hub.backdrop.unknown_count() == 0
