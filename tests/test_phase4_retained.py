"""Phase 4 delivered-set matrix and Deferred list (plan verification criteria).

Each delivered row cites the acceptance tests that assert its behaviour in the
Legacy shell (docks and the 2D view), in Modern (bars, Tool Details and the 3D
router) and in the controllers both shells share. Pixel and timing halves on a
real renderer are native gates (tests/test_native_tools.py), named here and not
counted as offscreen passes. The Deferred rows assert that Modern shows no
control for them and that Legacy's stand-ins stay reachable in both shells.
"""
import ast
import re
from pathlib import Path

import pytest

from editing_helpers import app, fake_3d, make_window  # noqa: F401
from test_features import feature_map, settings_map  # noqa: F401
from test_ui_interface_switch import switch

DELIVERED = {
 "H1": (("test_decal_tools.py", "test_picker_without_atlas"),
        ("test_ui_modern_tools.py", "test_decal_cell_opens_picker_and_names_missing_atlas"),
        ("test_ui_asset_browser.py", "test_browser_cards_without_atlas_or_textures")),
 "H2": (("test_decal_tools.py", "test_render_mode_names_store_same_index"),
        ("test_ui_features.py", "test_decal_click_drag_delete_and_history"),
        ("test_phase4_retained.py", "test_render_mode_names_in_both_shells")),
 "H3-H7": (("test_decal_tools.py", "test_fields_without_selection_never_write"),
           ("test_phase4_retained.py", "test_feature_combos_read_only_in_both_shells")),
 "H4": (("test_decal_tools.py", "test_place_world_one_entry_and_selects"),
        ("test_decal_tools.py", "test_legacy_2d_shift_place_ctrl_toggle_and_delete"),
        ("test_viewport_features.py", "test_decal_click_ctrl_drag_and_shift_place"),
        ("test_decal_tools.py", "test_decal_at_uses_rotated_footprint"),
        ("test_ui_feature_overlays.py", "test_feature_overlay_lines_colours")),
 "H5": (("test_decal_tools.py", "test_ctrl_toggle_drag_and_delete_selection"),
        ("test_decal_tools.py", "test_decal_selection_reconciles_after_delete_undo_and_replace"),
        ("test_decal_tools.py", "test_drag_cancel_restores_without_entry"),
        ("test_decal_tools.py", "test_legacy_2d_shift_place_ctrl_toggle_and_delete"),
        ("test_ui_features.py", "test_decal_click_drag_delete_and_history"),
        ("test_viewport_features.py", "test_decal_click_ctrl_drag_and_shift_place"),
        ("test_viewport_features.py", "test_feature_gestures_cancel_without_partial_edits"),
        ("test_phase4_retained.py", "test_delete_and_escape_reach_features_from_modern_3d")),
 "H6": (("test_decal_tools.py", "test_scale_lock_sets_both_in_one_entry"),
        ("test_phase4_retained.py", "test_scale_lock_in_both_shells")),
 "H8": (("test_track_tools.py", "test_start_extend_finish_one_entry"),
        ("test_track_tools.py", "test_start_refused_while_pending_has_points"),
        ("test_track_tools.py", "test_extend_without_pending_appends_to_current_track"),
        ("test_track_tools.py", "test_point_drag_one_entry_and_cancel"),
        ("test_track_tools.py", "test_cancel_command_discards_pending"),
        ("test_track_tools.py", "test_legacy_2d_ctrl_shift_start_and_shift_extend"),
        ("test_ui_track_create.py", "test_place_finish_cancel_escape"),
        ("test_ui_features.py", "test_each_tool_selects_overlay_and_gates_authoring"),
        ("test_viewport_features.py", "test_track_ctrl_shift_start_shift_extend_and_point_drag"),
        ("test_terrain3d_editing.py", "test_gl_pick_track_nearest_point"),
        ("test_ui_modern_tools.py", "test_feature_bars_fit_at_1024"),
        ("test_phase4_retained.py", "test_delete_and_escape_reach_features_from_modern_3d")),
 "H9-H10-H12-H13": (("test_track_tools.py", "test_delete_key_never_removes_point"),
                    ("test_ui_features.py", "test_dock_reads_all_properties_and_current_point"),
                    ("test_features.py", "test_every_wired_command_stage_save_reparse_undo"),
                    ("test_ui_track_create.py", "test_river_passability_button_type_and_raster"),
                    ("test_river_passability.py", "test_apply_exact_cells_history_save"),
                    ("test_ui_modern_tools.py", "test_feature_commands_reachable")),
 "H14": (("test_zone_tools.py", "test_ctrl_click_create_has_no_cells_and_default_name"),
         ("test_zone_tools.py", "test_legacy_2d_shift_paint_shift_erase_ctrl_create"),
         ("test_ui_features.py", "test_add_zone_uses_viewport_centre_and_editor_default_name"),
         ("test_ui_d3d_wiring.py", "test_view_centre_uses_active_workspace"),
         ("test_viewport_features.py", "test_zone_ctrl_click_centre_create_and_shift_middle_erase")),
 "H15": (("test_zone_tools.py", "test_stroke_paints_unowned_only_one_entry"),
         ("test_zone_tools.py", "test_cancel_stroke_writes_nothing"),
         ("test_zone_tools.py", "test_zone_gestures_without_selection_or_gate"),
         ("test_zone_tools.py", "test_legacy_2d_shift_paint_shift_erase_ctrl_create"),
         ("test_ui_features.py", "test_zone_drag_commits_one_command_on_release"),
         ("test_ui_features.py", "test_zone_modes_mutually_exclusive_and_runtime_disabled_tooltips"),
         ("test_viewport_features.py", "test_zone_shift_drag_one_entry"),
         ("test_viewport_features.py", "test_zone_mode_rows"),
         ("test_viewport_features.py", "test_zone_ctrl_click_centre_create_and_shift_middle_erase"),
         ("test_viewport_features.py", "test_feature_gestures_cancel_without_partial_edits")),
 "H16": (("test_zone_tools.py", "test_ctrl_click_inside_selected_moves_centre"),
         ("test_ui_features.py", "test_zone_set_centre_uses_ground_height"),
         ("test_viewport_features.py", "test_zone_ctrl_click_centre_create_and_shift_middle_erase")),
 "H17": (("test_zone_tools.py", "test_click_cell_by_mode"),
         ("test_zone_tools.py", "test_delete_zone_clears_mode_and_select_clears_connect"),
         ("test_ui_features.py", "test_zone_cells_select_colour_highlight_and_bounded_overlay_items"),
         ("test_ui_features.py", "test_zone_connect_click_toggles_only_selected_bit"),
         ("test_ui_modern_tools.py", "test_zone_mode_segment_matches_legacy_toggles")),
 "H18-H19-H20": (("test_ui_features.py", "test_generate_button_zero_zones_and_warning"),
                 ("test_ui_features.py", "test_hint_add_and_value_buttons"),
                 ("test_ui_features.py", "test_dock_reads_all_properties_and_current_point"),
                 ("test_ui_features.py", "test_zone_modes_mutually_exclusive_and_runtime_disabled_tooltips"),
                 ("test_features.py", "test_generate_roundtrip"),
                 ("test_features.py", "test_hint_replace_intent_and_duplicates_are_atomic"),
                 ("test_ui_modern_tools.py", "test_feature_commands_reachable"),
                 ("test_ui_palette.py", "test_palette_ai_data_alias_and_assets")),
 "H21": (("test_ui_feature_overlays.py", "test_zone_tint_mesh_cells_and_selected_colour"),
         ("test_ui_feature_overlays.py", "test_zone_overlay_scene_draws_tint_before_objects_and_rebuilds_on_change"),
         ("test_ui_feature_overlays.py", "test_modern_passes_feature_tools_and_zones_to_3d"),
         ("test_ui_feature_overlays.py", "test_zone_chip_toggles_tint"),
         ("test_ui_feature_overlays.py", "test_gl_feature_vertices_match_d3d_rows"),
         ("test_ui_features.py", "test_zone_cells_select_colour_highlight_and_bounded_overlay_items"),
         ("test_ui_features.py", "test_oriented_rectangles_track_points_and_centres_use_y_up")),
 "I1-I8": (("test_ui_tool_details.py", "test_sequence_edits_in_modern_match_legacy"),
           ("test_ui_tool_details.py", "test_cinematics_and_environment_bars"),
           ("test_ui_tool_details.py", "test_pinned_editor_targets_its_document"),
           ("test_shared_editors.py", "test_two_instances_share_controller_state"),
           ("test_ui_cinematics.py", "test_dock_builds_add_edit_undo_redo_and_overlay"),
           ("test_ui_cinematics.py", "test_link_only_with_one_selected_map_object_and_unlink"),
           ("test_ui_cinematics.py", "test_camera_only_look_through_reaches_terrain_view"),
           ("test_ui_cinematics.py", "test_main_window_actor_context_replay_changes_frame_and_missing_data"),
           ("test_phase4_retained.py", "test_cinematic_page_controls_in_modern")),
 "I5-I16": (("test_ui_events.py", "test_dock_buttons_fields_history_and_overlay"),
            ("test_ui_events.py", "test_objects_target_and_position_from_selection"),
            ("test_ui_events.py", "test_new_save_header_folder_and_space_map_context"),
            ("test_ui_events.py", "test_unsaved_open_replace_and_close"),
            ("test_ui_tool_details.py", "test_events_through_cinematics_and_palette"),
            ("test_shared_editors.py", "test_build_control_builds_every_sequence_and_environment_editor"),
            ("test_ui_shells.py", "test_schema_coverage_in_both_shells"),
            ("test_phase4_retained.py", "test_replay_page_file_commands_in_modern")),
 "I10": (("test_ui_tool_details.py", "test_pinned_editor_targets_its_document"),
         ("test_ui_tool_details.py", "test_undo_action_follows_a_pinned_edit_and_a_map_save_keeps_it"),
         ("test_ui_right_tabs.py", "test_history_tab_filters_sequence_document_edits"),
         ("test_ui_cinematics.py", "test_legacy_edit_undo_follows_the_last_edited_document"),
         ("test_ui_events.py", "test_unsaved_open_replace_and_close"),
         ("test_controllers_sequences.py", "test_cinematic_keys_rows_and_unsaved_prompt")),
 "I12": (("test_ui_environments.py", "test_buttons_current_combo_target_and_history"),
         ("test_ui_environments.py", "test_save_exports_preview_with_tee_suffix"),
         ("test_ui_environments.py", "test_load_merge_file_dialog_and_target_counts"),
         ("test_controllers_environment.py", "test_field_targets_survive_page_and_dock_reconstruction"),
         ("test_ui_tool_details.py", "test_cinematics_and_environment_bars"),
         ("test_ui_tool_details.py", "test_environment_page_follows_a_new_map_and_prebuilds_at_idle"),
         ("test_ui_tool_details.py", "test_switch_right_after_a_settings_edit_keeps_it"),
         ("test_ui_shells.py", "test_schema_coverage_in_both_shells"),
         ("test_phase4_retained.py", "test_environment_page_targets_and_files_in_modern")),
 "3-tool-details": (("test_ui_tool_details.py", "test_pinned_editor_targets_its_document"),
                    ("test_ui_tool_details.py", "test_undo_action_follows_a_pinned_edit_and_a_map_save_keeps_it"),
                    ("test_ui_modern_scaling.py", "test_tools_minimum_window_child")),
 "3-browser": (("test_ui_asset_browser.py", "test_decal_and_track_chips_set_pending_only"),
               ("test_ui_asset_browser.py", "test_browser_cards_without_atlas_or_textures"),
               ("test_ui_asset_browser.py", "test_feature_card_double_click_never_edits")),
 "3-palette": (("test_ui_palette.py", "test_palette_ai_data_alias_and_assets"),
               ("test_ui_tool_details.py", "test_events_through_cinematics_and_palette"),
               ("test_ui_cinematics.py", "test_legacy_replay_events_command_shows_the_events_dock")),
 "3.2-place-decal-at-centre": (("test_decal_tools.py", "test_place_centre_refuses_off_terrain"),
                               ("test_ui_asset_browser.py", "test_decal_card_places_at_view_centre"),
                               ("test_ui_d3d_wiring.py", "test_view_centre_uses_active_workspace")),
 "7-hints": (("test_ui_hints.py", "test_hint_shows_three_times_per_tool"),
             ("test_ui_hints.py", "test_dont_show_again_and_reset"),
             ("test_ui_hints.py", "test_hints_cover_delivered_tools_and_theme"),
             ("test_ui_hints.py", "test_key_hint_strip_names_feature_gestures"),
             ("test_ui_hints.py", "test_hints_reset_command_and_legacy_never_shows")),
 "8.5-opengl": (("test_terrain3d_editing.py", "test_gl_pick_track_nearest_point"),
                ("test_terrain3d_editing.py", "test_gl_capabilities_match_delivered"),
                ("test_ui_feature_overlays.py", "test_gl_feature_vertices_match_d3d_rows"),
                ("test_ui_feature_overlays.py", "test_gl_feature_rows_rebuild_on_change_not_per_frame"),
                ("test_ui_editing_capability.py", "test_recovery_refuses_view_missing_zone_overlays")),
 "8-performance": (("test_viewport_features.py", "test_zone_shift_drag_one_entry"),
                   ("test_zone_tools.py", "test_stroke_decodes_zones_once"),
                   ("test_decal_tools.py", "test_decal_edit_rereads_only_decals"),
                   ("test_terrain3d_editing.py", "test_gl_feature_edit_keeps_the_texture_array"),
                   ("test_ui_feature_overlays.py", "test_zone_overlay_scene_draws_tint_before_objects_and_rebuilds_on_change"),
                   ("test_ui_feature_overlays.py", "test_gl_feature_rows_rebuild_on_change_not_per_frame"),
                   ("test_ui_tool_details.py", "test_tool_details_open_budget"),
                   ("test_ui_tool_details.py", "test_hidden_environment_page_refreshes_once_at_idle")),
 "8.7-keyboard-scaling": (("test_ui_modern_scaling.py", "test_keyboard_reaches_phase4_tool_chrome"),
                          ("test_ui_modern_scaling.py", "test_rail_digits_and_scene_key_reach_phase4_entries"),
                          ("test_ui_modern_scaling.py", "test_tools_minimum_window_child"),
                          ("test_ui_modern_tools.py", "test_theme_leak_tools"),
                          ("test_ui_golden.py", "test_every_scene_builds_its_modern_state")),
}

# Native halves on a real Direct3D9 and OpenGL view (verification criteria, lead-run).
NATIVE_GATES = {
 "H21": "Zone tint, selected magenta, footprint, track markers and decal outline pixels",
 "8.5-opengl": "OpenGL decal, track and zone gestures with undo and save/reopen on the real map",
 "8-performance": "Decision 12 budgets on the real map (zone stroke, decal and point drags, Tool Details)",
}


def _defined(filename, name):
    tree = ast.parse(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
    return any(isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body)


@pytest.mark.parametrize("row,owners", DELIVERED.items(), ids=DELIVERED)
def test_phase4_delivered_row_has_owning_tests(row, owners):
    missing = [owner for owner in owners if not _defined(*owner)]
    assert owners and not missing, (row, missing)


def test_native_gates_name_delivered_rows():
    assert set(NATIVE_GATES) <= set(DELIVERED)


def _modern(make_window, app, document):
    window = make_window()
    window.show_document(document)
    assert switch(window, app, "modern")[0]
    app.processEvents()
    return window


# Rows the matrix found without a shell-level test; asserted here in both shells.

def test_render_mode_names_in_both_shells(make_window, app, feature_map):
    from tededit.controllers.features import DECAL_RENDER_MODES
    window = make_window()
    window.show_document(feature_map[0])
    hub = window.controllers
    names = [choice.label for choice in hub.decals.choices("render_mode")]
    assert names[:len(DECAL_RENDER_MODES)] == list(DECAL_RENDER_MODES) and len(names) == 14
    legacy = window.features_dock.controls["decals"]["render_mode"]
    assert [legacy.itemText(i) for i in range(legacy.count())] == list(DECAL_RENDER_MODES)
    assert switch(window, app, "modern")[0]
    assert window.shell.activate_entry("Decals")
    modern = window.shell.context_bar.controls["decals.render_mode"]
    assert [choice.label for choice in modern.choice_items()] == names
    assert hub.decals.set("render_mode", 4) and hub.decals.get("render_mode") == 4


def test_feature_combos_read_only_in_both_shells(make_window, app, feature_map):
    """H3: typed text never reaches Decal placement. Legacy's combo is
    read-only; Modern's searchable combo rejects text that names no mode."""
    from PySide6.QtTest import QTest
    window = make_window()
    window.show_document(feature_map[0])
    hub = window.controllers
    hub.decals.select_record(0)
    assert not window.features_dock.controls["decals"]["render_mode"].isEditable()
    assert switch(window, app, "modern")[0]
    assert window.shell.activate_entry("Decals")
    modern = window.shell.context_bar.controls["decals.render_mode"]
    before = hub.decals.get("render_mode")
    line = modern.combo.lineEdit()
    line.setFocus()
    line.selectAll()
    QTest.keyClicks(line, "not a mode")
    with pytest.raises(ValueError):
        modern.binding_value()
    line.editingFinished.emit()
    app.processEvents()
    assert hub.decals.get("render_mode") == before
    entries = len(window.document.history.labels)
    assert hub.decals.place_world(30, 30)
    assert len(window.document.history.labels) == entries + 1


def test_scale_lock_in_both_shells(make_window, app, feature_map):
    window = make_window()
    window.show_document(feature_map[0])
    hub = window.controllers
    hub.decals.select_record(0)
    for shell_name in ("legacy", "modern"):
        if shell_name == "modern":
            assert switch(window, app, "modern")[0]
            assert window.shell.activate_entry("Decals")
            assert "decals.scale_lock" in window.shell.context_bar.controls
        assert "decals.scale_lock" in window.shell.reachable()
        assert hub.decals.set("scale_lock", True)
        before = len(window.document.history.labels)
        assert hub.decals.set("scale_x", 22.0 if shell_name == "legacy" else 24.0)
        assert hub.decals.get("scale_y") == hub.decals.get("scale_x")
        assert hub.registry.run("decals.set")   # the staged fields commit as one entry
        assert len(window.document.history.labels) == before + 1
        assert hub.decals.set("scale_lock", False)


def test_cinematic_page_controls_in_modern(make_window, app, feature_map):
    window = _modern(make_window, app, feature_map[0])
    shell = window.shell
    assert shell.activate_entry("Cinematics")
    shell.right_panel.focus_details("cinematics")
    editor = shell.right_panel.controls["cinematics.keys"]
    for attr in ("timeline", "current_frame", "add_button", "delete_button", "link_button", "unlink_button",
                 "look_through", "preview_actor_animations", "tracks"):
        assert getattr(editor, attr).isVisibleTo(shell.right_panel), attr
    window.controllers.registry.run("cinematic.new")
    window.controllers.registry.run("cinematic.add_key")
    assert editor.table.rowCount() == 1
    window.controllers.cinematics.prompts.ask = lambda *args, **kwargs: "Discard"


def test_replay_page_file_commands_in_modern(make_window, app, feature_map, tmp_path, monkeypatch):
    window = _modern(make_window, app, feature_map[0])
    shell, hub = window.shell, window.controllers
    assert hub.registry.run("tool.events")
    editor = shell.right_panel.controls["events.entries"]
    for attr in ("save_button", "save_as_button", "add_button", "objects_button", "target_button", "position_button"):
        assert getattr(editor, attr).isVisibleTo(shell.right_panel), attr
    hub.registry.run("replay.new")
    assert hub.session.document("replay") is not None
    assert shell.right_panel.target_text().startswith("Replay: untitled")
    path = tmp_path / "events.rec"
    assert hub.registry.run("replay.save_as", path=path)
    assert path.is_file() and shell.right_panel.target_text() == "Replay: events.rec"


def test_environment_page_targets_and_files_in_modern(make_window, app, feature_map):
    window = _modern(make_window, app, feature_map[0])
    shell, hub = window.shell, window.controllers
    assert shell.activate_entry("Environment")
    shell.right_panel.focus_details("environment")
    editor = shell.right_panel.controls["environment.fields"]
    assert editor.selectors and all(s.isEnabled() for s in editor.selectors.values())
    for cid in ("environment.save", "environment.load", "environment.merge", "materials.save", "materials.load"):
        assert cid in shell.reachable(), cid
    selector = next(iter(editor.selectors.values()))
    if selector.count() > 1:
        selector.setCurrentIndex(1)
        group = next(iter(editor.selectors))
        assert hub.environment.get("targets")[group] == selector.itemData(1)


DEFERRED = {
 "I2": "The timeline key-tick strip is deferred to Phase 5",
 "I3": "Dragging cinematic markers in the view is deferred to Phase 5",
 "I4": "Cinematic playback is deferred to Phase 5; the timeline slider stands in",
 "I6": "The V key is deferred to Phase 5",
 "I7": "The C and T keys are deferred to Phase 5",
 "I9": "Camera capture is deferred to Phase 5; Look Through stands in",
 "I11": "Live colour preview is deferred to Phase 5",
 "I17": "Auto Key Frame and Preserve Z are deferred to Phase 5",
 "I5-playback": "Replay playback is deferred to Phase 5",
 "planet-filter": "The planet filter is optional and not scheduled",
}
# Words a delivered control for the row would carry in its key or label.
DEFERRED_WORDS = {"I2": ("tick",), "I3": ("drag_marker", "marker_drag"), "I4": ("play",), "I6": (), "I7": (),
                  "I9": ("capture",), "I11": ("colour_preview", "color_preview"), "I17": ("auto_key", "preserve_z"),
                  "I5-playback": ("play",), "planet-filter": ("planet",)}
STAND_INS = {"I4": "timeline", "I9": "look_through"}


@pytest.mark.parametrize("row", DEFERRED, ids=DEFERRED)
def test_phase4_deferred_row(make_window, app, feature_map, row):
    reason = DEFERRED[row]
    window = make_window()
    window.show_document(feature_map[0])
    registry = window.controllers.registry
    entries = [(key, setting.label) for key, (_, setting) in registry.settings()]
    entries += [(cid, command.label) for cid, (_, command) in registry.commands()]
    def tokens(text):   # whole words only: "play" never matches "replay" or "display"
        return "_" + "_".join(re.split(r"[^a-z0-9]+", text.lower())) + "_"
    words = DEFERRED_WORDS[row]
    assert not [key for key, label in entries
                if any(f"_{word}_" in tokens(key) or f"_{word}_" in tokens(label) for word in words)], reason
    if row in ("I6", "I7"):
        keys = {"I6": ("V",), "I7": ("C", "T")}[row]
        bound = {key for cid, (_, command) in registry.commands() if cid.startswith(("cinematic", "cinematics."))
                 for key in (command.shortcut or ())}
        assert not set(keys) & bound, reason
    stand_in = STAND_INS.get(row)
    if stand_in is not None:   # Legacy's stand-in, and the same stand-in in Modern
        assert getattr(window.cinematics_dock.editor if hasattr(window.cinematics_dock, "editor")
                       else window.cinematics_dock, stand_in) is not None, reason
        assert switch(window, app, "modern")[0]
        assert window.shell.activate_entry("Cinematics")
        window.shell.right_panel.focus_details("cinematics")
        assert getattr(window.shell.right_panel.controls["cinematics.keys"], stand_in).isVisibleTo(
            window.shell.right_panel), reason


def test_delete_and_escape_reach_features_from_modern_3d(make_window, app, monkeypatch, feature_map):
    """H5 and H8 in Modern's 3D view: Delete removes the selected decals and
    Escape discards a pending track while the view has focus."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from tededit.ui import main_window
    from test_ui_modern_scaling import FocusableTerrainView
    monkeypatch.setattr(main_window, "create_terrain_view", FocusableTerrainView)
    window = _modern(make_window, app, feature_map[0])
    shell, hub = window.shell, window.controllers
    view = window.terrain_view
    window.activateWindow()
    assert shell.activate_entry("Decals"); shell.hint.close_hint()
    count = len(window.document.decals)
    hub.decals.select_record(0)
    view.setFocus(); app.processEvents()
    assert QApplication.focusWidget() is view
    QTest.keyClick(view, Qt.Key_Delete)
    app.processEvents()
    assert len(window.document.decals) == count - 1
    assert len(window.document.history.labels) == 1
    assert shell.activate_entry("Tracks"); shell.hint.close_hint()
    assert hub.tracks.start_at(300., 300.) and hub.tracks.extend_at(340., 300.)
    view.setFocus(); app.processEvents()
    QTest.keyClick(view, Qt.Key_Escape)
    app.processEvents()
    assert not hub.tracks.pending.points
