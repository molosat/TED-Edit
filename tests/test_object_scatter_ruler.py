"""M1 scatter cadence, transient ruler and clipboard aliases."""
import math
import random
import pytest
from editing_helpers import app, object_map, fake_provider
from tededit.controllers import Controllers
from tededit.session import Session


@pytest.fixture
def objects(app):
    hub = Controllers(Session()); hub.session.set_document("map",object_map())
    hub.objects.provider = fake_provider(hub.session.map_document)
    return hub.objects


def test_scatter_rate_and_one_entry(objects, monkeypatch):
    from inspect import signature
    from tededit.controllers.object_tools import ScatterStroke
    assert tuple(signature(ScatterStroke).parameters) == ("centre","radius","rate","rng")
    from tededit.controllers import objects as module
    monkeypatch.setattr(module,"monotonic",lambda: 0)
    choice = next(c for c in objects.provider.choices() if c.source == "map")
    objects.set("placement_type",choice); objects.set("mode","Scatter")
    objects.set("scatter_radius",20); objects.rng = random.Random(7)
    doc = objects.session.map_document; before = doc.preview_bytes
    objects.begin_scatter((300,300,0))
    for now,count in ((0,1),(.8,2),(1.6,3),(2.4,4)):
        objects.tick_scatter(now)
        assert len(doc.objects) == 6+count
    objects.end_scatter()
    assert doc.history.labels == ("Scatter objects",)
    assert len(objects.session.selection) == 4
    assert all(math.hypot(o.position[0]-300,o.position[1]-300)<=20 for o in doc.objects[6:])
    assert doc.undo() and doc.preview_bytes == before and not objects.session.selection


def test_scatter_requires_type(objects):
    reports=[];objects.status.connect(lambda level,text:reports.append(text))
    assert not objects.set("mode","Scatter") and objects.get("mode") == "Select"
    assert reports[-1] == "Choose a type to scatter"
    assert not objects.begin_scatter((300,300,0))


def test_ruler_click_cycle(objects):
    objects.ruler_click((0,0,0));objects.ruler_hover((60,80,75))
    assert objects.ruler_text() == "Ruler: 125.00 (2D 100.00) · 6.25 cells"
    objects.ruler_click((60,80,75)); objects.ruler_hover((200,200,0))
    assert objects.ruler.fixed and objects.ruler.end == (60,80,75)
    objects.ruler_click((10,20,0)); assert objects.ruler.start == (10,20,0) and not objects.ruler.fixed
    objects.ruler_clear(); assert objects.ruler_text() == ""


def test_ruler_never_dirties(objects):
    doc=objects.session.map_document; raw=doc.preview_bytes
    objects.ruler_click((0,0,0)); objects.ruler_hover((60,80,75)); objects.ruler_click((60,80,75))
    objects.hub.end_stroke()
    assert doc.preview_bytes == raw and not doc.history.labels and not doc.dirty and not objects.session.selection


def test_hover_and_count_text(objects):
    assert objects.hover_text(13) == "PROP_A · 3 of 3"
    assert objects.hover_text(None) == "" and objects.count_text() == "6 Objects"


def test_clipboard_aliases_registered(objects):
    registry=objects.hub.registry
    for key,cid in (("Shift+Del","objects.cut"),("Ctrl+Ins","objects.copy"),("Shift+Ins","objects.paste")):
        assert (cid,"global") in registry.bindings()[key]
    assert not registry.conflicts()
