"""M1 document-targeted history labels and jump."""
from editing_helpers import app, object_map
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
