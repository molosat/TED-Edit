"""M1 document-targeted history labels and jump."""
from editing_helpers import app, fake_3d, make_window, object_map  # noqa: F401  (fixtures)
from tededit.controllers import Controllers
from tededit.session import Session
from tededit.cinematic import CinematicDocument
from tededit.replay import ReplayDocument


def test_entries_and_jump(app):
    hub=Controllers(Session());doc=object_map();hub.session.set_document("map",doc)
    states=[doc.preview_bytes]
    for heading in (30,60,90):
        hub.objects.rotate_object(11,heading); states.append(doc.preview_bytes)
    assert doc.history.entries() == (("Rotate objects",)*3,())
    assert hub.session.history_entries("map") == (["Rotate objects"]*3,3)
    assert hub.session.jump("map",1) and doc.preview_bytes == states[1]
    assert doc.history.entries() == (("Rotate objects",),("Rotate objects",)*2)
    assert hub.session.history_entries("map") == (["Rotate objects"]*3,1)
    assert hub.session.jump("map",3) and doc.preview_bytes == states[3]
    assert not hub.session.selection


def test_jump_refused_mid_stroke(app):
    hub=Controllers(Session());doc=object_map();hub.session.set_document("map",doc)
    hub.objects.rotate_object(11,30);doc.begin_stroke("open");raw=doc.preview_bytes
    assert not hub.session.jump("map",0) and doc.preview_bytes == raw
    doc.history.cancel_stroke()


def test_cinematic_edit_labels(app):
    hub=Controllers(Session()); cinematic=CinematicDocument.new();replay=ReplayDocument.new("map.ted")
    hub.session.set_document("cinematic",cinematic);hub.session.set_document("replay",replay)
    cinematic.add_key(0,10);cinematic.add_key(0,20)
    replay.add_entry("Move",5,0,[])
    assert hub.session.history_entries("cinematic") == (["Edit 1","Edit 2"],2)
    assert hub.session.history_entries("replay") == (["Edit 1"],1)
    assert hub.session.jump("cinematic",1)


def test_history_notifications_commit_undo_redo_cancel_and_detach(app):
    session = Session()
    doc = object_map()
    session.set_document("map", doc)
    notifications = []
    session.history_changed.connect(lambda kind, changed: notifications.append((kind, changed.history.entries())))
    doc.begin_stroke("Explicit")
    doc.rotate_object(11, 30)
    assert not notifications
    doc.end_stroke()
    assert notifications[-1] == ("map", (("Explicit",), ()))
    assert doc.undo()
    assert notifications[-1] == ("map", ((), ("Explicit",)))
    assert doc.redo()
    assert notifications[-1] == ("map", (("Explicit",), ()))
    doc.begin_stroke("Cancelled")
    doc.rotate_object(11, 60)
    doc.history.cancel_stroke()
    assert len(notifications) == 4
    assert notifications[-1] == ("map", (("Explicit",), ()))
    session.set_document("map", object_map())
    assert not doc.history.callbacks
    doc.rotate_object(11, 90)
    assert len(notifications) == 4


def test_dropped_entries_are_freed_by_release_not_by_the_call_that_drops_them():
    """A new edit drops the redo branch and an undo drops the previous
    undo's record; their entries (and the trees their checks pin) live until
    release_dropped, which the window calls when edits go quiet."""
    import gc
    import weakref
    doc = object_map()
    history = doc.history
    assert doc.rotate_objects({11: 30.}) and doc.rotate_objects({11: 60.})
    assert doc.undo()
    undone = weakref.ref(history._redo[-1])
    assert doc.rotate_objects({11: 90.})                 # the redo branch goes
    assert doc.undo()                                    # and the record of the last undo
    gc.collect()
    assert undone() is not None
    assert history.release_dropped() >= 2
    gc.collect()
    assert undone() is None and history.release_dropped() == 0
    # The cap: a batch past DROPPED_HELD frees the oldest at once.
    from tededit import history as history_module
    for _ in range(history_module.DROPPED_HELD + 3):
        history._drop((object(),))
    assert len(history._dropped) == history_module.DROPPED_HELD


def test_the_window_settle_releases_dropped_entries(make_window, app):
    window = make_window()
    window.show_document(object_map())
    history = window.document.history
    assert window.document.rotate_objects({11: 30.}) and window.document.undo()
    assert window.document.rotate_objects({11: 60.})      # drops the redo branch
    assert history._dropped
    window._settled()
    assert history._dropped == []


def test_a_gesture_or_dialog_holds_the_release_until_it_ends(make_window, app, monkeypatch):
    """Freeing dropped entries is GUI-thread work: a settle during a held
    drag or an open dialog leaves them, and a window-owned poll frees them
    once the gesture or dialog ends."""
    window = make_window()
    window.show_document(object_map())
    history = window.document.history
    assert window.document.rotate_objects({11: 30.}) and window.document.undo()
    assert window.document.rotate_objects({11: 60.})      # drops the redo branch
    assert history.dropped_pending
    blocked = [True]
    monkeypatch.setattr(window, "_sweep_blocked", lambda: blocked[0])
    window._settled()
    assert history.dropped_pending and window._release_timer.isActive()
    window._release_dropped()                             # the poll, still blocked
    assert history.dropped_pending and window._release_timer.isActive()
    blocked[0] = False
    window._release_dropped()                             # the gesture ended
    assert not history.dropped_pending and history._dropped == []
    window._release_timer.stop()
    window._release_dropped()                             # nothing pending: no poll
    assert not window._release_timer.isActive()


def test_closing_stops_the_release_poll(make_window, app, monkeypatch):
    window = make_window()
    window.show_document(object_map())
    assert window.document.rotate_objects({11: 30.}) and window.document.undo()
    assert window.document.rotate_objects({11: 60.})
    monkeypatch.setattr(window, "_sweep_blocked", lambda: True)
    window._settled()
    assert window._release_timer.isActive()
    monkeypatch.setattr(window, "_confirm_unsaved", lambda: True)
    window.close()
    assert not window._release_timer.isActive()
