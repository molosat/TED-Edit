"""M1 exit list. View enforcement and Modern object chrome belong to M3/M4.

Live field comparison, native timing, a review and merge are lead-run gates.
They are deliberately not represented as passing offscreen tests.
"""
import ast
from pathlib import Path
import pytest
from editing_helpers import app, object_map, fake_provider
from tededit.controllers import Controllers
from tededit.session import Session
from tededit.object_fields import FIELDS, PreparedTarget

M1_EXIT = {
 "G1": ("test_object_categories.py", "test_browser_chip_precedence"),
 "G2": ("test_object_placement_state.py", "test_delete_last_instance_reconciles_add_list"),
 "G3-K27": ("test_object_placement_state.py", "test_ghost_never_in_document_or_saved_bytes"),
 "G4": ("test_object_placement_state.py", "test_drag_after_press_sets_facing"),
 "G5": ("test_object_placement_state.py", "test_line_place_one_entry"),
 "G7": ("test_object_placement_state.py", "test_random_angle"),
 "G9": ("test_selection_model.py", "test_ctrl_toggle_adds_and_removes"),
 "G10": ("test_selection_model.py", "test_rect_replace_and_additive"),
 "G12": ("test_selection_model.py", "test_select_type_of_visible_only"),
 "G13": ("test_object_placement_state.py", "test_eyedrop_sets_type_and_returns"),
 "G14": ("test_object_scatter_ruler.py", "test_scatter_rate_and_one_entry"),
 "G15-D14": ("test_object_scatter_ruler.py", "test_ruler_click_cycle"),
 "G16": ("test_object_fields.py", "test_rotation_gate_mirror_invalid"),
 "G17": ("test_ui_objects.py", "test_space_z_prepared_target"),
 "G18-K24": ("test_object_fields.py", "test_mixed_place_field_place_survives_save"),
 "G22-K20": ("test_selection_model.py", "test_hiding_drops_selection_and_refuses_edits"),
 "D7-K18": ("test_ui_shells.py", "test_faction_filter_ui_both_shells"),
 "D15": ("test_object_scatter_ruler.py", "test_hover_and_count_text"),
 "C4": ("test_object_scatter_ruler.py", "test_clipboard_aliases_registered"),
 "view-mask-storage": ("test_ui_shells.py", "test_hidden_mask_reaches_every_view"),
 "retained-routing": ("test_viewport_input.py", "test_shift_wheel_cycles_placement_only_in_place"),
 "production-rows": ("test_shortcut_registry.py", "test_object_gesture_rows_never_overlap"),
 "history": ("test_history_entries.py", "test_entries_and_jump"),
 "frozen-drafts": ("test_ui_objects.py", "test_draft_target_captured_at_first_edit"),
}


@pytest.mark.parametrize("row,owner", M1_EXIT.items(), ids=M1_EXIT)
def test_m1_exit_has_named_acceptance(row,owner):
    filename,name=owner
    tree=ast.parse(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
    assert any(isinstance(node,ast.FunctionDef) and node.name == name for node in tree.body), (row,owner)


def test_m1_frozen_target_selection_and_history(app):
    hub=Controllers(Session());doc=object_map();hub.session.set_document("map",doc)
    hub.objects.provider=fake_provider(doc);hub.objects.select([11,12])
    target=PreparedTarget(id(doc),(11,12));raw=doc.preview_bytes;other=doc.object(13)
    hub.objects.select([13]); assert hub.objects.set_field("angle_z",90,target=target)
    assert doc.field_values([11,12],"angle_z") == 90 and doc.object(13) == other
    assert hub.session.selection == (13,) and doc.history.labels == ("Edit Z Angle",)
    assert hub.session.jump("map",0) and doc.preview_bytes == raw


@pytest.mark.parametrize("key", ["vertical_offset","marker_hint","starting_object"])
def test_m1_deferred_g16_reason(app,key):
    hub=Controllers(Session());hub.session.set_document("map",object_map());hub.objects.select([11,12])
    assert hub.objects.field_state(key)[:2] == (False,"No verified kernel writer for this field")


def test_m1_g19_deferred_reason():
    reason="The roster has no team-membership mapping; selection is keyed by objectid"
    from dataclasses import fields
    from tededit.model import ObjectInfo
    assert not {"team_id","team_members"} & {f.name for f in fields(ObjectInfo)}, reason
