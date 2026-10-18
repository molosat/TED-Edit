"""M1 selection contracts against real controllers and kernel records."""
import pytest
from editing_helpers import app, object_map, fake_provider, make_window, fake_3d
from tededit.controllers import Controllers
from tededit.session import Session
from tededit.document import MapDocument


@pytest.fixture
def objects(app):
    hub = Controllers(Session())
    hub.session.set_document("map", object_map())
    hub.objects.provider = fake_provider(hub.session.map_document)
    return hub.objects


def test_ctrl_toggle_adds_and_removes(objects):
    objects.select([11]); objects.select([12], mode="toggle"); objects.select([11], mode="toggle")
    assert objects.selected_ids() == (12,)
    objects.select([11]); objects.select([12], mode="toggle")
    assert objects.selected_ids() == (11, 12) and objects.primary() == 12


def test_plain_click_on_selected_sets_primary_only(objects):
    doc = objects.session.map_document; before = doc.preview_bytes
    objects.select([11, 12]); objects.select([11], mode="primary")
    assert objects.selected_ids() == (12, 11)
    assert doc.preview_bytes == before and not doc.history.labels


def test_rect_replace_and_additive(objects):
    objects.hub.view.set("faction_filter", frozenset({0}))
    objects.select_in_rect([11, 12], additive=False)
    objects.select_in_rect([13, 14], additive=True)
    assert objects.selected_ids() == (11, 13)


def test_select_type_of_visible_only(objects):
    objects.hub.view.set("faction_filter", frozenset({0}))
    objects.select_type_of(11)
    assert objects.selected_ids() == (13, 11)


def test_hiding_drops_selection_and_refuses_edits(objects):
    doc = objects.session.map_document; before = doc.preview_bytes; reports = []
    objects.status.connect(lambda level, text: reports.append((level, text)))
    objects.select([11, 12]); objects.hub.view.set("objects_visible", False)
    assert not objects.selected_ids() and not doc.selection
    for operation in (lambda: objects.delete([11]), lambda: objects.rotate(15, objectids=[11]),
                      lambda: objects.move_object(11, 70, 70)):
        operation()
        assert reports[-1][0] == "warning" and "Hidden objects cannot be edited" in reports[-1][1]
    assert doc.preview_bytes == before and not doc.history.labels


def test_faction_filter_is_view_only(objects, tmp_path):
    doc = objects.session.map_document; raw = doc.preview_bytes
    state = (doc.preview_bytes, list(doc.pending_operations), doc.history.labels, doc.dirty)
    objects.hub.view.set("faction_filter", frozenset({0}))
    assert objects.hidden_ids() == frozenset({12, 14, 16})
    objects.hub.view.set("faction_filter", frozenset())
    assert (doc.preview_bytes, list(doc.pending_operations), doc.history.labels, doc.dirty) == state
    assert not hasattr(doc, "faction_filter")
    objects.move_object(11, 80, 80); doc.save(tmp_path / "filtered.ted")
    control = MapDocument.from_bytes(raw, tmp_path / "control.ted")
    control.move_object(11, 80, 80); control.save()
    assert doc.path.read_bytes() == control.path.read_bytes()


def test_ctrl_h_toggles_objects_layer(objects):
    command = objects.hub.registry.command("view.toggle_objects")[1]
    assert command.shortcut == ("Ctrl+H",)
    objects.hub.registry.run(command.id)
    assert not objects.hub.view.get("objects_visible")


def test_selection_reconciled_after_delete_undo_and_replace(objects):
    doc = objects.session.map_document
    objects.select([13, 11, 12]); doc.delete_object(11)
    assert objects.session.selection == (13, 12) and doc.selection == {13, 12}
    doc.undo(); assert objects.session.selection == (13, 12)
    oid = doc.duplicate_objects(objects.provider, [12])[0]; objects.select([13, oid]); doc.undo()
    assert objects.session.selection == (13,) and doc.selection == {13}
    objects.session.set_document("map", object_map())
    assert objects.session.selection == () and objects.session.map_document.selection == set()


def test_delete_representative_keeps_choice_placeable(objects):
    doc = objects.session.map_document; choice = next(c for c in objects.provider.choices() if c.source == "map")
    doc.delete_object(11)
    assert objects.provider.resolve(choice)[1].type_name == "PROP_A"
    oid = doc.place_object(objects.provider, choice, 120, 120)
    assert doc.object(oid).type_crc == doc.object(12).type_crc
    doc.undo(); doc.undo(); assert objects.provider.resolve(choice)


def test_object_refresh_incremental_and_type_choices_stable(objects):
    changes = []; objects.objects_changed.connect(changes.append)
    doc = objects.session.map_document
    objects.move_object(11, 80, 80)
    assert changes[-1] == frozenset({11})
    assert objects._map_types == frozenset(o.type_crc for o in doc.objects)


def test_legacy_dock_refreshes_only_changed_rows_and_type_sets(make_window,app,monkeypatch):
    w=make_window();doc=object_map();w.show_document(doc);app.processEvents()
    item=w.objects_dock.table.item(1,2);refreshes=[]
    original=w._refresh_templates
    def refresh(): refreshes.append(True);return original()
    monkeypatch.setattr(w,"_refresh_templates",refresh)
    w.controllers.objects.move_object(11,80,80);app.processEvents()
    assert w.objects_dock.table.item(1,2) is item and not refreshes
    w.controllers.objects.select([11]);w.controllers.objects.set_field("health",10);app.processEvents()
    assert w.objects_dock.table.item(1,2) is item and not refreshes
    doc.delete_objects([14,15,16]);app.processEvents()
    assert len(refreshes) == 1
    doc.undo();app.processEvents();assert len(refreshes) == 2


def test_hidden_drag_refuses_whole_target(objects):
    doc=objects.session.map_document;objects.select([11,12]);objects.begin_drag(2,3)
    objects.hub.view.set("faction_filter",frozenset({0}));raw=doc.preview_bytes;messages=[]
    objects.status.connect(lambda level,text:messages.append(text))
    objects.move_drag(4,5,True)
    assert doc.preview_bytes == raw and not doc.history.labels and doc.history.stroke is None
    assert messages and "Hidden objects cannot be edited" in messages[-1]


def test_owner_edit_recomputes_hidden_mask(objects):
    doc=objects.session.map_document;raw=doc.preview_bytes;masks=[]
    objects.hub.view.set("faction_filter",frozenset({0}));objects.select([11])
    objects.hidden_changed.connect(masks.append)
    assert objects.set_field("owner",3)
    assert masks[-1] == frozenset({11,12,14,16}) and not objects.session.selection
    assert doc.preview_bytes != raw and doc.history.labels == ("Edit Player Owner",)
    assert doc.undo() and doc.preview_bytes == raw and masks[-1] == frozenset({12,14,16})


def test_map_replacement_rebinds_provider_without_add_list(objects):
    replacement=object_map(count=3);raw=replacement.preview_bytes
    objects.select([11,12]);objects.session.set_document("map",replacement)
    assert objects.provider.document is replacement
    assert not any(c.source == "map" and c.name == "PROP_B" for c in objects.provider.choices())
    assert replacement.preview_bytes == raw and not replacement.history.labels and not objects.session.selection
def test_read_only_model_selection_stays_in_session(app):
    from types import SimpleNamespace
    model = object_map().to_model()
    hub = Controllers(Session(), host=SimpleNamespace(model=model))
    hub.objects.select([11, 12])
    assert hub.session.selection == (11, 12) and hub.objects.primary() == 12
    hub.view.set("faction_filter", frozenset({0}))
    assert hub.session.selection == (11,)
    assert hub.objects.hidden_ids() == frozenset(o.objectid for o in model.objects if o.owner not in (0, None))
    assert hub.session.map_document is None
