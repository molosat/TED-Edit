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
