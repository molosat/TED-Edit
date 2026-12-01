"""Phase 3 (objects) retained behaviour: frozen edit targets, the Selected
Object field gates and the rows Phase 3 deferred."""
import pytest
from editing_helpers import app, object_map, fake_provider
from tededit.controllers import Controllers
from tededit.session import Session
from tededit.object_fields import FIELDS, PreparedTarget


def test_m1_frozen_target_selection_and_history(app):
    hub=Controllers(Session());doc=object_map();hub.session.set_document("map",doc)
    hub.objects.provider=fake_provider(doc);hub.objects.select([11,12])
    target=PreparedTarget(id(doc),(11,12));raw=doc.preview_bytes;other=doc.object(13)
    hub.objects.select([13]); assert hub.objects.set_field("angle_z",90,target=target)
    assert doc.field_values([11,12],"angle_z") == 90 and doc.object(13) == other
    assert hub.session.selection == (13,) and doc.history.labels == ("Edit Z Angle",)
    assert hub.session.jump("map",0) and doc.preview_bytes == raw


G16_GATES = {"vertical_offset": "Layer_Z_Adjust needs the game XML",
             "starting_object": "Not a build pad",
             "marker_hint": ""}


@pytest.mark.parametrize("key", G16_GATES)
def test_m3_g16_gate_reasons(app, key):
    """Phase 6 M3 built the three fields: on a plain map the Marker Hint is
    writable, the others refuse with their own reason (no game XML, not a
    pad); the verification gates' reasons are pinned in test_object_fields.py::
    test_behaviour_fields_report_their_gates_while_unverified."""
    hub=Controllers(Session());hub.session.set_document("map",object_map());hub.objects.select([11,12])
    assert hub.objects.field_state(key)[:2] == (not G16_GATES[key], G16_GATES[key])


def test_m1_g19_deferred_reason():
    """G19 is delivered by Phase 6 M2 on top of the company members: a member
    pick resolves to its company (test_viewport_objects.py::
    test_member_pick_selects_company). Members are never file objects, so
    the roster still has no membership mapping; selection stays keyed by
    objectid."""
    from dataclasses import fields
    from tededit.model import ObjectInfo
    assert not {"team_id","team_members"} & {f.name for f in fields(ObjectInfo)}
    from tededit.ui.d3d_view import D3DTerrainView
    assert callable(getattr(D3DTerrainView, "member_anchors", None))


DEFERRED = {
 "G19": "The roster has no team-membership mapping; selection is keyed by objectid",
 "planet-filter": "The planet filter is optional and not scheduled",   # Phase 5 (Phase 4 Deferred list)
}


@pytest.mark.parametrize("row", DEFERRED, ids=DEFERRED)
def test_phase3_deferred_row_reason(app, row):
    reason = DEFERRED[row]
    hub = Controllers(Session())
    keys = {key for key, _ in hub.registry.settings()} | {key for key, _ in hub.registry.commands()}
    if row == "G19":
        from dataclasses import fields
        from tededit.model import ObjectInfo
        assert not {"team_id", "team_members"} & {f.name for f in fields(ObjectInfo)}, reason
    else:
        assert row == "planet-filter"
        assert not [k for k in keys if "planet" in k], reason
