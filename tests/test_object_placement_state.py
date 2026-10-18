"""M1 transient placement and Add List acceptance."""
from types import SimpleNamespace
import random
import pytest
from editing_helpers import app, object_map, fake_provider
from tededit.controllers import Controllers
from tededit.document import MapDocument
from tededit.session import Session
from tededit.templates import TemplateChoice


@pytest.fixture
def objects(app):
    hub = Controllers(Session(), host=SimpleNamespace(view_centre_point=lambda: (120,120,0)))
    hub.session.set_document("map", object_map())
    hub.objects.provider = fake_provider(hub.session.map_document)
    hub.objects.set("placement_type", next(c for c in hub.objects.provider.choices() if c.source == "map"))
    hub.objects.set("mode", "Place")
    return hub.objects


def test_ghost_never_in_document_or_saved_bytes(objects, tmp_path):
    doc = objects.session.map_document; objects.move_object(11, 80,80)
    expected = doc.objects; before = doc.preview_bytes
    objects.ghost_at((120,120,0)); objects.begin_place((120,120,0),line=False)
    assert doc.objects == expected and doc.preview_bytes == before and doc.history.stroke is None
    doc.save(tmp_path / "ghost.ted")
    assert MapDocument(doc.path).objects == expected and doc.object(11).position[:2] == (80,80)


def test_place_press_release_one_entry(objects):
    doc = objects.session.map_document; raw = doc.preview_bytes
    assert objects.begin_place((120,120,0),line=False)
    assert doc.preview_bytes == raw and not doc.history.labels
    assert objects.end_place()
    assert doc.history.labels == ("Place object",) and len(doc.objects) == 7
    assert objects.session.selection == (17,) and len(objects.get("add_list")) == 1
    doc.undo(); assert doc.preview_bytes == raw and not objects.session.selection


@pytest.mark.parametrize("end,heading", [((420,120,0),270), ((120,420,0),0)])
def test_drag_after_press_sets_facing(objects, end, heading):
    objects.begin_place((120,120,0),line=False); objects.drag_place(end); objects.end_place()
    assert objects.session.map_document.object(17).rotation[2] == heading
    assert objects.session.map_document.history.labels == ("Place object",)


def test_line_place_one_entry(objects):
    doc = objects.session.map_document
    points, heading, _ = objects.placement_geometry(6,6,11,6,True)
    objects.begin_place((120,120,0),line=True); objects.drag_place((220,120,0))
    assert len(doc.objects) == 6 and len(objects.placement.points) == len(points)
    assert objects.end_place() and len(doc.objects) == 6+len(points)
    assert doc.history.labels == ("Place line",)


@pytest.mark.parametrize("path", ["escape", "focus", "tool", "end_stroke", "pre_save"])
def test_cancel_paths_leave_nothing(objects, path):
    doc = objects.session.map_document; raw = doc.preview_bytes
    objects.ghost_at((120,120,0)); objects.begin_place((120,120,0),line=False)
    if path in ("escape", "focus"): objects.cancel_place()
    elif path == "tool": objects.hub.session_controller.set("tool", "Select")
    else: objects.hub.end_stroke()
    assert doc.preview_bytes == raw and not doc.history.labels
    assert objects.placement.ghost is None and objects.placement.pressed is None


def test_mode_change_cancels_placement_scatter_drag(objects, monkeypatch):
    calls = []; original = objects.hub.end_stroke
    def end(): calls.append(True); return original()
    monkeypatch.setattr(objects.hub, "end_stroke", end)
    objects.begin_place((120,120,0),line=False); objects.set("mode", "Scatter")
    assert calls and objects.placement.pressed is None
    if hasattr(objects, "begin_scatter"):
        objects.begin_scatter((120,120,0)); objects.set("mode", "Ruler")
        assert objects.scatter is None
    objects.set("mode", "Select"); objects.select([11]); objects.begin_drag(2,3)
    objects.move_drag(3,3,True); objects.set("mode", "Eyedropper")
    assert objects._drag_origin is None and objects.session.map_document.history.stroke is None
    assert not objects.session.map_document.history.labels


def test_add_list_cycles_and_falls_back(objects):
    values = tuple(objects.provider.choices()); objects.set("add_list", values[:3])
    objects.set("placement_type",values[0])
    for direction,index in ((1,1),(1,2),(1,0),(-1,2),(-1,1)):
        objects.cycle_add_list(direction); assert objects.get("placement_type") == values[index]
    objects.set("add_list", values[:1]); objects.cycle_placement(1)
    assert objects.get("placement_type") in values
    for i in range(12): objects.set("placement_type", TemplateChoice(f"TYPE_{i}","index")); objects._remember_choice()
    assert len(objects.get("add_list")) == 10


def test_random_angle(objects):
    objects.rng = random.Random(7); objects.set("random_angle",True)
    objects.begin_place((120,120,0),line=False); objects.end_place()
    assert 0 < objects.session.map_document.object(17).rotation[2] < 360


@pytest.mark.parametrize("source", ["index", "game", "xml", None])
def test_delete_last_instance_reconciles_add_list(objects, source, monkeypatch):
    provider = objects.provider; doc = objects.session.map_document
    map_choice = next(c for c in provider.choices() if c.source == "map" and c.name == "PROP_B")
    fallback = TemplateChoice("PROP_B",source) if source else None
    original = provider.choices; calls = []
    def choices():
        calls.append(True)
        return [c for c in original() if c.name != "PROP_B" or c.source == "map"] + ([fallback] if fallback else [])
    monkeypatch.setattr(provider,"choices",choices)
    objects.set("placement_type",map_choice); objects.set("add_list",(map_choice,)); calls.clear()
    doc.delete_objects([14,15,16])
    entry = objects.get("add_list")[0]
    assert len(calls) == 1
    assert objects.get("placement_type") == entry
    if source: assert entry == fallback
    else:
        assert not objects.add_list_choices()[0].enabled
        assert objects.add_list_choices()[0].reason == "The map no longer has this type and no other source offers it"
    doc.undo(); assert objects.get("add_list")[0] == map_choice and len(calls) == 2


def test_eyedrop_sets_type_and_returns(objects):
    objects.set("mode","Eyedropper"); objects.eyedrop(14,keep=False)
    assert objects.get("placement_type").name == "PROP_B" and objects.get("mode") == "Select"
    objects.set("mode","Eyedropper"); objects.eyedrop(11,keep=True)
    assert objects.get("mode") == "Eyedropper"


@pytest.mark.parametrize("kind", ["land", "space"])
def test_place_at_centre_land_space_and_miss(objects, kind):
    objects.session.set_document("map", object_map(kind)); objects.provider = fake_provider(objects.session.map_document)
    assert objects.place_at_centre()
    assert objects.session.map_document.history.labels == ("Place object",)
    assert objects.session.map_document.object(17).position == (120,120,0)
    objects.host.view_centre_point = lambda: None
    assert objects.hub.registry.state("objects.place_at_centre").reason == "The view centre is not over the map"
    objects.set("placement_type",None)
    assert objects.hub.registry.state("objects.place_at_centre").reason == "Choose a type to place"


def test_choose_objects_restores_last_mode(objects):
    objects.set("mode","Ruler"); objects.hub.session_controller.set("tool","Raise")
    objects.hub.registry.run("tool.objects"); assert objects.get("mode") == "Ruler" and objects.hub.tool() == "Select"
    hub = Controllers(Session()); hub.registry.run("tool.objects")
    assert hub.objects.get("mode") == "Select"


def test_view_centre_hook_space_playable_bounds(objects,monkeypatch):
    from PySide6.QtCore import QPointF
    from tededit.ui.main_window import MainWindow
    from tededit.d3d.camera import EditorCamera
    doc=object_map("space");objects.session.set_document("map",doc)
    host=objects.host;host.document=doc;host.terrain_view=None
    host.view_host=SimpleNamespace(three_d_active=lambda:False)
    host.view=SimpleNamespace(mapToScene=lambda _:QPointF(6,-6),
        viewport=lambda:SimpleNamespace(rect=lambda:SimpleNamespace(center=lambda:None)))
    raw=doc.preview_bytes
    monkeypatch.setattr(doc,"playable_bounds",lambda:((-50,-50),(50,50)))
    assert MainWindow.view_centre_point(host) is None
    monkeypatch.setattr(doc,"playable_bounds",lambda:((200,200),(0,0)))
    assert MainWindow.view_centre_point(host) == (120,120,0)
    host.terrain_view=SimpleNamespace(width=lambda:800,height=lambda:600,
        effective_camera=EditorCamera((120,120,0),80,0,900))
    host.view_host.three_d_active=lambda:True
    assert MainWindow.view_centre_point(host) == pytest.approx((120,120,0),abs=.001)
    assert doc.preview_bytes == raw and not doc.history.labels and not objects.session.selection


def test_centre_availability_never_resolves_terrain_height(monkeypatch):
    # Availability is evaluated on every refresh; on a real map the kernel height
    # lookup cost about 50 ms per call, so it must stay out of that path.
    from tededit import kernel
    from tededit.ui.main_window import MainWindow
    calls = []
    monkeypatch.setattr(kernel, "object_position", lambda *a, **k: calls.append(a) or (0., 0., 0.))
    host = SimpleNamespace(document=SimpleNamespace(kind="land", width=11, height=11, tree=None, heights=None),
                           view_host=SimpleNamespace(three_d_active=lambda: False), terrain_view=None)
    host.view = SimpleNamespace(
        mapToScene=lambda point: SimpleNamespace(x=lambda: 5., y=lambda: -5.),
        viewport=lambda: SimpleNamespace(rect=lambda: SimpleNamespace(center=lambda: None)))
    host.view_centre_point = lambda **k: MainWindow.view_centre_point(host, **k)
    assert MainWindow.view_centre_hit(host) is True
    assert calls == []
    assert MainWindow.view_centre_point(host) == (0., 0., 0.) and len(calls) == 1
