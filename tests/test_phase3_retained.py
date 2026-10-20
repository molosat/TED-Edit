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


# Phase 3 delivered-set matrix (verification criteria). One id per delivered-set row of the
# plan, citing the owning task's acceptance tests. The M1 exit list above stays
# as recorded; these rows cite the shell/renderer delivery from M3/M4/M5.
# Native-only halves (OpenGL pixel assertions and full-catalogue timings) are
# verification criteria's lead-run gates and are deliberately not cited as offscreen passes.
DELIVERED = {
 "G1": (("test_ui_asset_browser.py", "test_chip_and_search_filter"),
        ("test_ui_right_tabs.py", "test_outliner_groups_and_select")),
 "G2": (("test_viewport_objects.py", "test_shift_wheel_cycles_add_list_without_zoom"),
        ("test_ui_objects_2d.py", "test_2d_q_e_rotate"),
        ("test_object_placement_state.py", "test_delete_last_instance_reconciles_add_list")),
 "G3-K27": (("test_viewport_objects.py", "test_save_map_and_swap_cancel_placement"),
            ("test_ui_object_overlays.py", "test_browser_only_type_ghost_on_empty_map"),
            ("test_ui_objects_2d.py", "test_2d_place_preview_ghost_marker")),
 "G4": (("test_object_placement_state.py", "test_drag_after_press_sets_facing"),
        ("test_ui_objects_2d.py", "test_2d_drag_facing_one_entry")),
 "G5": (("test_object_placement_state.py", "test_line_place_one_entry"),
        ("test_ui_objects_2d.py", "test_2d_ctrl_line_preview_and_commit")),
 "G7": (("test_object_placement_state.py", "test_random_angle"),),
 "G9": (("test_selection_model.py", "test_ctrl_toggle_adds_and_removes"),
        ("test_ui_objects_2d.py", "test_2d_marquee_and_ctrl_toggle")),
 "G10": (("test_viewport_objects.py", "test_marquee_selects_visible_inside"),
         ("test_viewport_objects.py", "test_marquee_release_outside_and_focus_loss")),
 "G11": (("test_viewport_objects.py", "test_drag_moves_selection_one_entry"),),
 "G12": (("test_viewport_objects.py", "test_double_click_selects_type"),
         ("test_ui_objects_2d.py", "test_2d_double_click_type")),
 "G13": (("test_viewport_objects.py", "test_eyedropper_cursor_and_return"),
         ("test_ui_objects_2d.py", "test_2d_eyedropper")),
 "G14": (("test_viewport_objects.py", "test_scatter_timer_ticks_through_router"),
         ("test_ui_objects_2d.py", "test_2d_scatter_one_entry")),
 "G15-D14": (("test_viewport_objects.py", "test_ruler_clicks_update_status"),
             ("test_ui_objects_2d.py", "test_2d_ruler_status"),
             ("test_ui_modern_objects.py", "test_status_texts_both_shells")),
 "G16": (("test_object_fields.py", "test_rotation_gate_mirror_invalid"),
         ("test_ui_right_tabs.py", "test_selection_tab_mixed_and_disabled_reasons")),
 "G17": (("test_ui_right_tabs.py", "test_frozen_target_fields_and_positions"),
         ("test_ui_right_tabs.py", "test_space_z_multi_selection_absolute")),
 "G18-K24": (("test_object_fields.py", "test_mixed_place_field_place_survives_save"),),
 "G22-K20-D3": (("test_ui_object_overlays.py", "test_hidden_foreground_does_not_block_visible_behind"),
                ("test_ui_object_overlays.py", "test_hidden_foreground_does_not_block_visible_behind_gl"),
                ("test_ui_objects_2d.py", "test_hidden_foreground_does_not_block_visible_behind"),
                ("test_ui_object_overlays.py", "test_hidden_owner_particles_removed"),
                ("test_ui_right_tabs.py", "test_outliner_hidden_not_selectable"),
                ("test_ui_right_tabs.py", "test_pending_draft_refused_after_hide_or_replace")),
 "D7-K18": (("test_ui_shells.py", "test_faction_filter_ui_both_shells"),),
 "D15": (("test_ui_modern_objects.py", "test_status_texts_both_shells"),),
 "G25": (("test_ui_asset_browser.py", "test_preview_open_close_and_shell_swap_bounded"),),
 "C4": (("test_object_scatter_ruler.py", "test_clipboard_aliases_registered"),),
 "A14-objects": (("test_viewport_objects.py", "test_eyedropper_cursor_and_return"),),
 "3.2-place-at-centre": (("test_object_placement_state.py", "test_place_at_centre_land_space_and_miss"),
                         ("test_ui_asset_browser.py", "test_place_at_centre_from_card")),
 "3.2-textures": (("test_ui_asset_browser.py", "test_assign_texture_one_entry"),
                  ("test_ui_asset_browser.py", "test_double_click_never_edits")),
 "4-thumbnails": (("test_thumbnail_worker.py", "test_worker_crash_hang_and_garbage_are_isolated"),
                  ("test_thumbnail_worker.py", "test_reindex_mid_run_discards_stale_results"),
                  ("test_thumbnail_identity.py", "test_retail_patch_xml_ignored_under_live_policy"),
                  ("test_ui_modern_objects.py", "test_progress_pill_tracks_manager"),
                  ("test_ui_asset_browser.py", "test_settings_retry_and_rebuild")),
 "3-right-panel": (("test_ui_right_tabs.py", "test_selection_tab_multi_edit"),
                   ("test_ui_right_tabs.py", "test_outliner_incremental_changed_ids"),
                   ("test_ui_right_tabs.py", "test_history_jump_and_selector")),
 "3-palette": (("test_ui_asset_browser.py", "test_palette_object_type_selects_card"),
               ("test_ui_modern_scaling.py", "test_palette_reaches_every_phase3_command")),
 "8.5-opengl": (("test_ui_object_overlays.py", "test_gl_matches_d3d_object_gestures"),
                ("test_ui_object_overlays.py", "test_gl_selection_highlight_drawn"),
                ("test_ui_editing_capability.py", "test_recovery_requires_object_capabilities")),
 "8-performance": (("test_object_edit_cost.py", "test_incremental_roster_decodes_only_touched_records"),
                   ("test_ui_right_tabs.py", "test_outliner_incremental_changed_ids"),
                   ("test_ui_asset_browser.py", "test_chip_and_search_filter")),
 "8.2-coverage": (("test_ui_shells.py", "test_phase3_keys_reachable_in_both_shells"),
                  ("test_ui_shells.py", "test_phase3_deferred_rows_show_their_reasons")),
 "8.7-keyboard-scaling": (("test_ui_modern_scaling.py", "test_keyboard_reaches_objects_chrome_from_viewport"),
                          ("test_ui_modern_scaling.py", "test_enter_on_focused_card_selects_it"),
                          ("test_ui_modern_scaling.py", "test_objects_minimum_window_child"),
                          ("test_ui_golden.py", "test_modern_golden")),
}

# Native halves owned by verification criteria (lead-run on a real window), named so the
# matrix states them; they are not offscreen passes.
NATIVE_GATES = {
 "8.5-opengl": "Native OpenGL selection-highlight, ghost-marker and marquee pixels (verification criteria)",
 "8-performance": "Full-catalogue real-map timings against the verification criteria baseline (verification criteria)",
 "G16": "Live per-field comparison with the original editor (verification criteria, lead-run)",
}

DELIVERED_ROWS = {"G1", "G2", "G3-K27", "G4", "G5", "G7", "G9", "G10", "G11", "G12", "G13", "G14",
                  "G15-D14", "G16", "G17", "G18-K24", "G22-K20-D3", "D7-K18", "D15", "G25", "C4",
                  "A14-objects", "3.2-place-at-centre", "3.2-textures", "4-thumbnails", "3-right-panel",
                  "3-palette", "8.5-opengl", "8-performance"}


def _defined(filename, name):
    tree = ast.parse(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
    return any(isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body)


@pytest.mark.parametrize("row,owners", DELIVERED.items(), ids=DELIVERED)
def test_phase3_delivered_row_has_owning_tests(row, owners):
    missing = [owner for owner in owners if not _defined(*owner)]
    assert owners and not missing, (row, missing)


def test_phase3_matrix_covers_every_delivered_row():
    assert DELIVERED_ROWS <= set(DELIVERED)
    assert set(NATIVE_GATES) <= set(DELIVERED)


DEFERRED = {
 "G16-fields": "No verified kernel writer for this field",
 "G19": "The roster has no team-membership mapping; selection is keyed by objectid",
 "G20": "Hide/lock layers and the Object Overview dialog stay in parity Phase 6",
 "chips-decals-tracks": "Decal and track browsing arrives with the Decals and Tracks tools (Phase 4)",
 "planet-filter": "Optional; deferred to Phase 4 with the environment editors",
 "A14-artwork": "Distinct eyedropper artwork is Phase 5; Phase 3 uses stock Qt cursor shapes",
}


@pytest.mark.parametrize("row", DEFERRED, ids=DEFERRED)
def test_phase3_deferred_row_reason(app, row):
    reason = DEFERRED[row]
    hub = Controllers(Session())
    keys = {key for key, _ in hub.registry.settings()} | {key for key, _ in hub.registry.commands()}
    if row == "G16-fields":
        hub.session.set_document("map", object_map()); hub.objects.select([11, 12])
        for key in ("vertical_offset", "marker_hint", "starting_object"):
            assert hub.objects.field_state(key)[:2] == (False, reason)
        assert _defined("test_ui_shells.py", "test_phase3_deferred_rows_show_their_reasons")
    elif row == "G19":
        from dataclasses import fields
        from tededit.model import ObjectInfo
        assert not {"team_id", "team_members"} & {f.name for f in fields(ObjectInfo)}, reason
    elif row == "G20":
        assert not [k for k in keys if k.startswith(("objects.layer", "objects.lock", "objects.overview"))], reason
    elif row == "chips-decals-tracks":
        from tededit.ui import asset_browser
        assert reason in Path(asset_browser.__file__).read_text(encoding="utf-8")
        assert _defined("test_ui_shells.py", "test_phase3_deferred_rows_show_their_reasons")
    elif row == "planet-filter":
        assert not [k for k in keys if "planet" in k], reason
    else:
        from PySide6.QtCore import Qt
        from tededit.ui import viewport_input
        source = Path(viewport_input.__file__).read_text(encoding="utf-8")
        assert "ForbiddenCursor" in source and not hasattr(Qt.CursorShape, "EyedropperCursor"), reason
