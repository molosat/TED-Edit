"""Phase 5 delivered-set matrix (plan verification criteria), grown per milestone.

Each delivered row cites the acceptance tests that assert its behaviour in
the Legacy shell (docks and the 2D view), in Modern (bars, Tool Details and
the 3D router) and in the controllers both shells share. Pixel and timing
halves on a real renderer are native gates (verification criteria), named here and not
counted as offscreen passes. The spec's section 8.1 drag-then-Undo-and-Save
test lives here because it spans both shells.
"""
import ast
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest

from editing_helpers import app, fake_3d, make_window, object_map  # noqa: F401
from tededit.controllers.session_controller import SEQUENCE_EDITS
from test_ui_interface_switch import switch

DELIVERED = {
 "I2": (("test_ui_cinematic_editing.py", "test_key_strip_ticks_colours_and_click_jumps"),
        ("test_ui_cinematic_editing.py", "test_camera_to_target_distance"),
        ("test_ui_cinematic_editing.py", "test_strip_repaint_budget"),
        ("test_ui_cinematic_editing.py", "test_frames_and_options_in_both_shells")),
 "I3": (("test_cinematic_tools.py", "test_seed_path_is_one_entry_at_the_current_frame"),
        ("test_cinematic_tools.py", "test_markers_list_current_keys_and_event"),
        ("test_cinematic_tools.py", "test_drag_key_marker_commits_one_entry_and_selects"),
        ("test_cinematic_tools.py", "test_drag_current_marker_edits_key_at_frame"),
        ("test_cinematic_tools.py", "test_preserve_z_and_shift_z_only"),
        ("test_cinematic_tools.py", "test_linked_and_opaque_and_look_through_rules"),
        ("test_cinematic_tools.py", "test_cancel_restores_without_entry"),
        ("test_viewport_cinematics.py", "test_cinematic_rows_never_overlap"),
        ("test_viewport_cinematics.py", "test_press_on_empty_ground_seeds_then_drags_the_key_marker"),
        ("test_viewport_cinematics.py", "test_shift_drag_moves_only_z"),
        ("test_viewport_cinematics.py", "test_marker_drag_cancels_without_entry"),
        ("test_viewport_cinematics.py", "test_overlay_follows_document_state"),
        ("test_viewport_cinematics.py", "test_paths_are_resampled_only_when_a_document_changes"),
        ("test_viewport_cinematics.py", "test_look_through_refuses_marker_press"),
        ("test_ui_feature_overlays.py", "test_cinematic_overlay_lines_colours_and_box"),
        ("test_ui_feature_overlays.py", "test_gl_cinematic_rows_rebuild_on_change_not_per_frame"),
        ("test_ui_feature_overlays.py", "test_d3d_overlay_scene_draws_cinematic_lines"),
        ("test_ui_feature_overlays.py", "test_legacy_2d_seed_and_drag"),
        ("test_phase5_retained.py", "test_marker_drag_then_undo_and_save_in_both_shells")),
 "I5-move-drag": (("test_cinematic_tools.py", "test_event_destination_drag_one_rec_entry"),
                  ("test_viewport_cinematics.py", "test_event_marker_drag_targets_rec")),
 "I6": (("test_ui_cinematic_editing.py", "test_v_c_t_keep_viewport_focus"),
        ("test_ui_cinematic_editing.py", "test_letters_typed_in_a_field_never_reach_v_c_t"),
        ("test_ui_cinematic_editing.py", "test_look_through_at_frame_zero_renders_the_scene")),
 "I7": (("test_ui_cinematic_editing.py", "test_v_c_t_keep_viewport_focus"),
        ("test_ui_cinematic_editing.py", "test_letters_typed_in_a_field_never_reach_v_c_t")),
 "I8": (("test_cinematic_tools.py", "test_link_object_through_gesture"),
        ("test_viewport_cinematics.py", "test_ctrl_click_links_hovered_object")),
 "I17": (("test_cinematic_tools.py", "test_drag_without_key_at_frame_follows_auto_key_frame"),
         ("test_cinematic_tools.py", "test_preserve_z_and_shift_z_only"),
         ("test_cinematic_tools.py", "test_frame_settings_keep_span"),
         ("test_ui_cinematic_editing.py", "test_frames_and_options_in_both_shells"),
         ("test_ui_cinematic_editing.py", "test_total_frames_survive_tool_entry_and_follow_a_replay_open"),
         ("test_ui_shells.py", "test_schema_coverage_in_both_shells")),
 # M2 (verification criteria): playback and capture.
 "I4": (("test_playback.py", "test_play_advances_on_a_time_base_and_pauses_at_end"),
        ("test_playback.py", "test_previous_next_keys_on_every_track"),
        ("test_playback.py", "test_swap_pauses_and_resumes_playback"),
        ("test_playback.py", "test_playback_commands_in_both_shells")),
 "I5-playback": (("test_playback.py", "test_replay_playback_to_total_frames"),
                 ("test_playback.py", "test_playback_commands_in_both_shells")),
 "I9": (("test_tga.py", "test_tga_round_trip_and_layout"),
        ("test_capture.py", "test_capture_writes_numbered_frames_and_checks_the_first"),
        ("test_capture.py", "test_capture_refuses_unwritable_folder_and_reports_partial_runs"),
        ("test_capture.py", "test_capture_controls_in_both_shells")),
 "K19": (("test_playback.py", "test_playback_never_reloads_or_edits_the_map"),
         ("test_capture.py", "test_capture_leaves_every_document_unchanged")),
 "K25": (("test_playback.py", "test_playback_never_reloads_or_edits_the_map"),),
 "K26": (("test_playback.py", "test_playback_never_reloads_or_edits_the_map"),
         ("test_playback.py", "test_replay_playback_to_total_frames")),
 "K40": (("test_capture.py", "test_capture_refuses_unwritable_folder_and_reports_partial_runs"),),
 "K41": (("test_capture.py", "test_capture_leaves_every_document_unchanged"),),
 # M3 (verification criteria): parity dialogs and polish.
 "J1": (("test_parity_dialogs.py", "test_ctrl_m_shows_map_settings_in_both_shells"),
        ("test_parity_dialogs.py", "test_map_properties_refuses_inverted_bounds")),
 "J7": (("test_parity_dialogs.py", "test_compute_shadows_is_one_undoable_entry_and_the_next_save_bakes"),),
 "J8": (("test_parity_dialogs.py", "test_save_never_removes_teams"),),       # N/A (Decision 10): the evidence
 "G20": (("test_parity_dialogs.py", "test_objects_dock_category_column_filter_and_centre"),
         ("test_parity_dialogs.py", "test_modern_outliner_already_has_g20"),
         ("test_ui_right_tabs.py", "test_outliner_groups_and_select")),
 "F27": (("test_water_labels.py", "test_water_labels_follow_render_mode_in_both_shells"),
         ("test_water_labels.py", "test_unused_water_fields_keep_their_values")),
 "A15": (("test_tooltips_status.py", "test_every_dock_and_page_control_has_a_tooltip"),),
 "A21": (("test_tooltips_status.py", "test_menu_actions_have_status_tips"),),
 "D11": (("test_tooltips_status.py", "test_render_stats_segment"),
         ("test_terrain3d_editing.py", "test_gl_outline_uploads_reference_arrays")),
 "D16": (("test_tooltips_status.py", "test_modifier_segment"),),
 "I11": (("test_colour_preview.py", "test_overridable_fields_are_the_renderer_reads"),
         ("test_colour_preview.py", "test_preview_changes_view_not_document"),
         ("test_colour_preview.py", "test_preview_in_both_shells"),
         ("test_colour_preview.py", "test_preview_cancelled_by_swap_or_map_replacement"),
         ("test_terrain_lighting_overrides.py", "test_override_reads_for_the_shown_environment_only"),
         ("test_terrain_lighting_overrides.py", "test_water_override_has_no_environment_and_defaults_stay")),
 "A14-artwork": (("test_parity_dialogs.py", "test_eyedropper_cursor_is_drawn"),
                 ("test_viewport_objects.py", "test_eyedropper_cursor_and_return")),
 "K36": (("test_parity_dialogs.py", "test_cut_roll_key_shows_warning"),),    # reproduced deliberately (O11)
 # M4 (verification criteria): theme, goldens and banner.
 "D10": (("test_ui_theme_variant.py", "test_variant_switch_rethemes_every_root_and_leaves_legacy_alone"),
         ("test_ui_theme_variant.py", "test_variant_persists_and_restores"),
         ("test_ui_theme_variant.py", "test_palette_built_in_legacy_follows_the_theme"),
         ("test_ui_theme_variant.py", "test_thumbnail_settings_dialog_follows_the_theme"),
         ("test_ui_theme_variant.py", "test_closing_one_of_two_windows_keeps_the_default"),
         ("test_ui_theme.py", "test_dark_and_light_define_every_colour")),
 "8.7": (("test_ui_golden.py", "test_modern_golden"),
         ("test_ui_golden.py", "test_every_scene_builds_its_modern_state")),
 "D9": (("test_ui_banner.py", "test_banner_shows_once_and_resets"),
        ("test_ui_banner.py", "test_banner_fits_minimum_window"),
        ("test_ui_banner.py", "test_banner_fits_minimum_window_at_200_percent")),
 # M5 (verification criteria): the matrix itself; verification criteria (native gates, the flip) are named in NATIVE_GATES
 # and test_ui_interface_switch.
 "9": (("test_phase5_retained.py", "test_hazard_row_is_pinned"),
       ("test_phase5_retained.py", "test_no_retained_row_is_deferred"),
       ("test_phase5_retained.py", "test_both_shells_reach_every_phase5_key"),
       ("test_ui_modern_scaling.py", "test_keyboard_and_scaling_reach_phase5_controls")),
}

# the recorded test results: every editor hazard (H1-H41) with its status in TED-Edit and the
# tests that pin it. Phase 5 re-pins the rows that were "N/A (Phase n)" while their feature
# was unbuilt: the feature now exists, so the test that proves the hazard absent is named.
AVOIDED = "Avoided"
HAZARDS = {
 "K1": (AVOIDED, (("test_ui_editor.py", "test_save_refusal_dialog_keeps_dirty"),
                  ("test_document_save.py", "test_gate_failure_preserves_file_and_document"))),
 "K2": (AVOIDED, (("test_new_map.py", "test_untitled_save_requires_path_then_writes_exact_bytes"),
                  ("test_ui_new_map.py", "test_save_action_asks_for_path_and_writes_clean_untitled"))),
 "K3": (AVOIDED, (("test_parity_dialogs.py", "test_save_never_removes_teams"),)),
 "K4": (AVOIDED, (("test_ui_editor.py", "test_revert_reloads_saved_bytes"),
                  ("test_phase5_retained.py", "test_open_of_a_bad_path_keeps_the_current_map"))),
 "K5": (AVOIDED, (("test_ui_editor.py", "test_save_refusal_dialog_keeps_dirty"),)),
 "K6": (AVOIDED, (("test_ui_session.py", "test_autosave_job_leaves_document_alone"),
                  ("test_ui_session.py", "test_timed_autosave_writes_sidecar_without_touching_map"))),
 "K7": (AVOIDED, (("test_brushes_history.py", "test_stroke_restores_exact_planes_and_only_stores_bounds"),
                  ("test_history_entries.py", "test_history_notifications_commit_undo_redo_cancel_and_detach"))),
 "K8": (AVOIDED, (("test_document_save.py", "test_height_save_exact_and_backup_undo_after_save"),
                  ("test_map_transform.py", "test_settings_and_height_edits_survive_transform_history"))),
 "K9": ("Avoided for the map (Qt's default overwrite prompt)",
        (("test_phase5_retained.py", "test_hazard_source_pins"),
         ("test_ui_editor.py", "test_save_as_uses_source_bytes_and_preserves_original"))),
 "K10": ("Avoided (Phase 3: F19 is iterative and bounded)",
         (("test_texture_modes.py", "test_fill_200x200_region_is_iterative_bounded_and_one_entry"),)),
 "K11": (AVOIDED, (("test_ui_new_map.py", "test_land_custom_size_and_dialog_cancel"),)),
 "K12": ("Avoided (Phase 3: the lock is enforced, O8)",
         (("test_texture_modes.py", "test_locked_slot_refuses_paint_fill_and_material_load"),
          ("test_ui_command_dispatch.py", "test_dispatch_locked_material_and_denied_resize_are_noops"))),
 "K13": ("Avoided (O7: no Animation tool; nothing writes AnimationSFXMaps.txt)",
         (("test_phase5_retained.py", "test_hazard_source_pins"),)),
 "K14": (AVOIDED, (("test_ui_session.py", "test_recovered_document_keeps_path_and_saves_through_kernel"),)),
 "K15": (AVOIDED, (("test_map_transform.py", "test_zero_shift_keeps_redo_and_unstaged_paint"),
                   ("test_map_transform.py", "test_direct_parity_reload_undo_redo_save"))),
 "K16": ("Warned and undoable", (("test_ui_map_transform.py", "test_dialog_ranges_defaults_and_caveats"),
                                 ("test_ui_map_transform.py", "test_rotate_dialog_calls_document_and_reports_deletions"))),
 "K17": ("Avoided (Phase 2: a size mismatch asks first; the resize is one undoable entry)",
         (("test_height_map.py", "test_png_of_other_size_asks_and_cancel_is_a_no_op"),
          ("test_height_map.py", "test_image_mismatch_resize_refresh_undo_redo_save"))),
 "K18": ("Avoided (Phase 4: D7 is view-only)",
         (("test_selection_model.py", "test_faction_filter_is_view_only"),
          ("test_ui_shells.py", "test_faction_filter_ui_both_shells"))),
 "K19": ("Avoided (Phase 5: I4 never reloads)",
         (("test_playback.py", "test_playback_never_reloads_or_edits_the_map"),)),
 "K20": ("Avoided (Phase 3/4: hidden objects are neither selectable nor editable)",
         (("test_selection_model.py", "test_hiding_drops_selection_and_refuses_edits"),
          ("test_ui_right_tabs.py", "test_outliner_hidden_not_selectable"),
          ("test_ui_right_tabs.py", "test_pending_draft_refused_after_hide_or_replace"))),
 "K21": ("Avoided (Phase 2: E8 never touches the stored camera)",
         (("test_camera_math.py", "test_space_hold_preserves_game_latch_and_saved_pose"),
          ("test_ui_d3d_wiring.py", "test_home_restores_saved_camera"))),
 "K22": (AVOIDED, (("test_ui_right_tabs.py", "test_outliner_fresh_after_new_open_revert"),
                   ("test_ui_settings.py", "test_callbacks_detach_when_switching_documents"))),
 "K23": (AVOIDED, (("test_features.py", "test_zone_geometry_stage_replay_save_undo"),)),
 "K24": ("Avoided (Phase 3/4: field edits are history entries; G16's unwritable fields refuse with the reason)",
         (("test_object_fields.py", "test_mixed_place_field_place_survives_save"),
          ("test_phase3_retained.py", "test_m3_g16_gate_reasons"))),
 "K25": ("Avoided (Phase 5: leaving the tool after playback)",
         (("test_playback.py", "test_playback_never_reloads_or_edits_the_map"),
          ("test_playback.py", "test_swap_pauses_and_resumes_playback"))),
 "K26": (AVOIDED, (("test_playback.py", "test_playback_never_reloads_or_edits_the_map"),
                   ("test_playback.py", "test_replay_playback_to_total_frames"))),
 "K27": ("Avoided (Phase 3: the ghost is a view overlay)",
         (("test_object_placement_state.py", "test_ghost_never_in_document_or_saved_bytes"),
          ("test_viewport_objects.py", "test_ghost_never_in_document_or_saved_bytes"))),
 "K28": (AVOIDED, (("test_ui_right_tabs.py", "test_outliner_incremental_changed_ids"),
                   ("test_ui_right_tabs.py", "test_outliner_reindexes_categories_in_place"))),
 "K29": (AVOIDED, (("test_phase4_retained.py", "test_feature_combos_read_only_in_both_shells"),)),
 "K30": ("Avoided (Phase 3: F19 is iterative and bounded)",
         (("test_texture_modes.py", "test_fill_200x200_region_is_iterative_bounded_and_one_entry"),)),
 "K31": ("Avoided (Phase 2: the wheel clamps; no Tactical Overview)",
         (("test_camera_math.py", "test_wheel_five_notches_900_to_650_and_clamps"),
          ("test_camera_math.py", "test_overhead_perspective_restores_exact_pose"))),
 "K32": (AVOIDED, (("test_phase5_retained.py", "test_open_of_a_bad_path_keeps_the_current_map"),)),
 "K33": (AVOIDED, (("test_document_save.py", "test_source_change_refuses_and_save_as_backs_up_destination"),
                   ("test_ui_editor.py", "test_save_as_uses_source_bytes_and_preserves_original"))),
 "K34": (AVOIDED, (("test_phase2_retained.py", "test_open_uses_saved_camera"),
                   ("test_d3d_camera.py", "test_saved_camera_reads_actual_kernel_record"))),
 "K35": (AVOIDED, (("test_ui_features.py", "test_switching_documents_clears_overlays_and_lists"),
                   ("test_feature_preview.py", "test_feature_tasks_ignore_stale_maps_games_and_clear_folder"))),
 "K36": ("Reproduced deliberately (O11: the preview copies the engine; the editor warns)",
         (("test_parity_dialogs.py", "test_cut_roll_key_shows_warning"),
          ("test_cinematic_eval.py", "test_scalar_cut_and_roll_raw_radian_quirk"))),
 "K37": (AVOIDED, (("test_viewport_input.py", "test_tool_switch_mid_stroke_closes_it"),
                   ("test_ui_testgame.py", "test_ends_active_stroke_before_prompt"))),
 "K38": (AVOIDED, (("test_selection_model.py", "test_plain_click_on_selected_sets_primary_only"),)),
 "K39": (AVOIDED, (("test_ui_session.py", "test_cancelled_exit_keeps_sidecar"),
                   ("test_ui_session.py", "test_clean_exit_after_save_removes_sidecar_and_lock"))),
 "K40": ("Avoided (Phase 5: the folder comes from a dialog and is checked)",
         (("test_capture.py", "test_capture_refuses_unwritable_folder_and_reports_partial_runs"),)),
 "K41": ("Avoided (Phase 5: capture and playback never reset the device; a reset recreates the view)",
         (("test_capture.py", "test_capture_leaves_every_document_unchanged"),
          ("test_d3d_view_lifecycle.py", "test_window_lost_from_native_call_recreates_without_failure"))),
}

# Settings and commands Phase 5 added (M1-M4), reachable in both shells.
PHASE5_KEYS = {
 *(f"cinematic.{name}" for name in ("add_key", "camera_track", "capture", "choose_capture_folder", "delete_key",
                                    "link_key", "next_key", "pause", "play", "previous_key", "redo", "stop",
                                    "target_track", "toggle_look_through", "undo", "unlink_key")),
 *(f"replay.{name}" for name in ("add_event", "delete_event", "new", "objects_from_selection", "open", "pause",
                                 "play", "position_from_selection", "redo", "save", "save_as", "stop",
                                 "target_from_selection", "undo")),
 "map.compute_shadows", "map.properties", "map.resize", "map.rotate", "map.shift",
 "theme.dark", "theme.light", "hints.reset",
 *(f"cinematics.{name}" for name in ("auto_key", "capture_folder", "capture_height", "capture_name",
                                     "capture_width", "end_frame", "preserve_z", "start_frame")),
 "events.total_frames", "session.modifiers", "session.theme",
}

# Native halves on a real Direct3D9 and OpenGL view (verification criteria, lead-run).
NATIVE_GATES = {
 "I3": "Marker, path and selection-box pixels on both renderers; the Decision 3 drag budgets on the real map",
 "I2": "Strip repaint under 2 ms with 200 keys on a real window",
 "I6": "Look-through at frame 0 renders the terrain, never a white frame, on both renderers",
 "I4": "300 playback frames on the real map with the tick budget (Decision 18) and the map identity asserted",
 "I9": "A 10-frame 320 x 200 capture on both renderers: TGAs that are not one flat colour, no marker crosses, "
       "the terrain present, no device reset, at least 2 frames per second at 1024 x 768 on D3D9",
 "I11": "On the real D3D9 view the terrain pixels follow a previewed sun diffuse and water colour before OK "
        "and return on Cancel; on OpenGL the swatch alone changes (Q5)",
 "D11": "frame_stats() on the real D3D9 and OpenGL views after a presented frame: draw calls above zero and the "
        "frame time of that frame, shown in both status bars within one poll (250 ms)",
}


def _defined(filename, name):
    tree = ast.parse(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
    return any(isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body)


@pytest.mark.parametrize("row,owners", DELIVERED.items(), ids=DELIVERED)
def test_phase5_delivered_row_has_owning_tests(row, owners):
    missing = [owner for owner in owners if not _defined(*owner)]
    assert owners and not missing, (row, missing)


def test_native_gates_name_delivered_rows():
    assert set(NATIVE_GATES) <= set(DELIVERED)


@pytest.mark.parametrize("row", HAZARDS, ids=HAZARDS)
def test_hazard_row_is_pinned(row):
    """Section 9: every editor hazard has a status and, unless it is reproduced
    deliberately, at least one test that proves it absent; none stays N/A."""
    status, owners = HAZARDS[row]
    assert "N/A" not in status and "not applicable" not in status.lower(), (row, status)
    missing = [owner for owner in owners if not _defined(*owner)]
    assert owners and not missing, (row, missing)


def test_hazards_cover_every_parity_row():
    assert set(HAZARDS) == {f"K{n}" for n in range(1, 42)}


def test_hazard_source_pins():
    """K9: no save dialog disables Qt's overwrite prompt. K13: nothing in the
    package writes the shared AnimationSFXMaps.txt (O7)."""
    package = Path(__file__).resolve().parents[1] / "tededit"
    sources = [path for path in package.rglob("*.py")]
    assert sources
    for path in sources:
        text = path.read_text(encoding="utf-8")
        assert "DontConfirmOverwrite" not in text, path
        assert "AnimationSFXMaps" not in text, path


def test_open_of_a_bad_path_keeps_the_current_map(make_window, app, tmp_path, monkeypatch):
    """K4, K32: Open validates before it tears anything down. A missing or
    unreadable path (the command line's or the dialog's) reports and leaves the
    current document, its history and the window as they were."""
    from tededit.ui import main_window
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    hub = window.controllers
    tool = hub.tool()
    before = (doc.preview_bytes, doc.history.labels, doc.dirty, doc.path)
    reports = []
    monkeypatch.setattr(main_window.QMessageBox, "critical", lambda *args: reports.append(args[2]))
    bad = tmp_path / "missing.ted"
    assert window.open_map(str(bad)) is False
    garbage = tmp_path / "garbage.ted"
    garbage.write_bytes(b"not a map at all")
    assert window.open_map(str(garbage)) is False
    app.processEvents()
    assert len(reports) == 2 and all(report for report in reports)
    assert window.document is doc
    assert (doc.preview_bytes, doc.history.labels, doc.dirty, doc.path) == before
    assert hub.tool() == tool and window.isVisible()


def test_no_retained_row_is_deferred(make_window, app):
    """Section 9 exit: the only deferred rows are the three with a 'not a
    retained row' reason, and Modern defers only the Legacy 2D view's colouring."""
    from test_phase3_retained import DEFERRED as phase3
    from test_phase4_retained import DEFERRED as phase4
    from tededit.ui.shells.modern import DEFERRED_REASON
    assert set(phase3) == {"G19", "planet-filter"}   # G16's fields landed in Phase 6 M3
    assert set(phase4) == {"planet-filter"}
    for table in (phase3, phase4):
        for row, reason in table.items():
            assert reason and reason[0].isupper(), (row, reason)
    assert phase3["planet-filter"] == phase4["planet-filter"]
    window = make_window()
    window.show_document(object_map())
    assert switch(window, app, "modern")[0]
    assert window.shell.deferred() == {"view.elevation": DEFERRED_REASON}


def test_both_shells_reach_every_phase5_key(make_window, app):
    window = make_window()
    window.show_document(object_map())
    registry = window.controllers.registry
    keys = {key for key, _ in registry.settings()} | {key for key, _ in registry.commands()}
    assert PHASE5_KEYS <= keys, sorted(PHASE5_KEYS - keys)
    assert PHASE5_KEYS <= window.shell.reachable(), sorted(PHASE5_KEYS - window.shell.reachable())
    assert switch(window, app, "modern")[0]
    shell = window.shell
    assert PHASE5_KEYS <= shell.reachable(), sorted(PHASE5_KEYS - shell.reachable())
    # The theme toggle is a Settings control of the context bar, bound to session.theme.
    shell.activate_entry("Settings"); app.processEvents()
    combo = shell.theme_combo
    assert combo.isVisibleTo(shell.context_bar) and combo.currentData() == "dark"
    combo.setCurrentIndex(combo.findData("light")); app.processEvents()
    assert window.controllers.session_controller.get("theme") == "light" and shell.variant == "light"
    assert combo.property("tedThemeVariant") == "light"
    registry.run("theme.dark"); app.processEvents()
    assert combo.currentData() == "dark" and shell.variant == "dark"


def _legacy_drag(window, app, tec):
    """Seed and drag the camera key marker through the Legacy 2D view."""
    view = window.view
    app.processEvents()

    def at(gx, gy):
        scene = view.grid_to_scene(gx, gy)
        view.centerOn(scene)
        app.processEvents()
        return view.mapFromScene(scene)

    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=at(10, 10))
    app.processEvents()
    seed = tec.key(0, 0).position
    start = at(10, 10)
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    moved = QPointF(start) + QPointF(10, 0)
    view.object_input.move(QMouseEvent(QMouseEvent.Type.MouseMove, moved, moved, Qt.NoButton, Qt.LeftButton,
                                       Qt.NoModifier))
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=start + QPoint(10, 0))
    app.processEvents()
    return seed


def _modern_drag(window, app, tec):
    """Seed and drag the camera key marker through the controller the Modern
    3D router drives (its gestures are covered in test_viewport_cinematics)."""
    c = window.controllers.cinematics
    assert c.seed_at(200., 200., 0.)
    seed = tec.key(0, 0).position
    marker = next(m for m in c.markers() if m.kind == "key" and m.slot == 0)
    assert c.begin_marker_drag(marker)
    c.drag_marker_to(240., 200., 0.)
    assert c.end_marker_drag()
    app.processEvents()
    return seed


@pytest.mark.parametrize("shell_name", ("legacy", "modern"))
def test_marker_drag_then_undo_and_save_in_both_shells(make_window, app, tmp_path, shell_name):
    """the recorded test results: a marker drag followed immediately by Undo and
    Save. Save, Undo, Redo and the History selector target the .tec; the
    cinematic edit is undone and saved to its own path; the map's bytes, dirty
    state, path and history never change."""
    window = make_window()
    doc = object_map()
    window.show_document(doc)
    hub, session = window.controllers, window.controllers.session
    if shell_name == "modern":
        assert switch(window, app, "modern")[0]
        assert window.shell.activate_entry("Cinematics")
        window.shell.hint.close_hint()
    else:
        assert hub.session_controller.set("tool", "Cinematics")
    app.processEvents()
    hub.registry.run("cinematic.new")
    tec = session.cinematic_document
    path = tmp_path / "shot.tec"
    assert hub.cinematics.save_as(path) and tec.path == path
    # A prior map edit: the map history is non-empty and dirty, so a retarget would show.
    assert hub.session_controller.set("tool", "Raise")
    assert hub.strokes.begin(4, 4)
    hub.end_stroke()
    map_before = (doc.preview_bytes, doc.history.labels, doc.dirty, doc.path)
    assert map_before[1] and map_before[2] and session.target == "map"
    assert hub.session_controller.set("tool", "Cinematics")
    app.processEvents()

    seed = (_legacy_drag if shell_name == "legacy" else _modern_drag)(window, app, tec)
    dragged = tec.key(0, 0).position
    assert dragged[0] > seed[0] + 5. and len(tec._undo) == 2        # seed, then the drag
    assert session.target == "cinematic"
    assert hub.session_controller.undo_text() == f"Undo {SEQUENCE_EDITS['cinematic']}"
    assert window.undo_action.text() == hub.session_controller.undo_text()
    if shell_name == "modern":
        panel = window.shell.right_panel
        assert panel.history.document_selector.currentData() == "cinematic"
        assert panel.target_text() == "Cinematic: shot.tec (unsaved)"
    window.undo_action.trigger()                                      # Edit > Undo / Ctrl+Z
    app.processEvents()
    assert tec.key(0, 0).position == pytest.approx(seed) and tec.can_redo
    assert hub.session_controller.redo_text() == f"Redo {SEQUENCE_EDITS['cinematic']}"
    assert (doc.preview_bytes, doc.history.labels, doc.dirty, doc.path) == map_before
    assert hub.registry.run("cinematic.save")
    assert path.read_bytes() == tec.tec.to_bytes() and not tec.dirty and tec.path == path
    assert session.target == "cinematic"                              # a save is not an edit
    assert (doc.preview_bytes, doc.history.labels, doc.dirty, doc.path) == map_before
    if shell_name == "modern":
        assert panel.target_text() == "Cinematic: shot.tec"
        assert panel.history.document_selector.currentData() == "cinematic"
    window.redo_action.trigger()
    app.processEvents()
    assert tec.key(0, 0).position == pytest.approx(dragged) and tec.dirty
    assert (doc.preview_bytes, doc.history.labels, doc.dirty, doc.path) == map_before
