"""Exercise temporary spline member visibility through the window and views."""

# ruff: noqa: F811

from types import SimpleNamespace

import pytest
from editing_helpers import layered, object_map
from test_ui_shaping import shell  # noqa: F401
from test_ui_spline import app, fake_3d, make_window, place_spline_group, spline_window  # noqa: F401

from tededit.object_layers import UserLayer
from tededit.ui.main_window import MainWindow
from tededit.ui.terrain3d import Terrain3DView

DRAFT_REPLACEMENT_INTERVAL_WORLD = 100.0
RANGE_RADIUS_WORLD = 100.0


def _visible_map_ids(window: MainWindow) -> set[int]:
    return {
        marker.data(1).objectid for marker in window.view.markers if marker.isVisible()
    }


def test_reopening_hides_members_and_placing_shows_them(
    spline_window: MainWindow,
) -> None:
    window = spline_window
    objects = window.controllers.objects
    group = place_spline_group(window)
    assert set(group.member_ids) <= _visible_map_ids(window)
    assert objects.spline_edit(group.group_id)
    assert not _visible_map_ids(window).intersection(group.member_ids)
    assert set(objects.selected_ids()) == set(group.member_ids)
    assert objects.spline_apply()
    assert set(objects.selected_ids()) <= _visible_map_ids(window)


def test_cancel_and_undo_show_members_again(spline_window: MainWindow) -> None:
    window = spline_window
    objects = window.controllers.objects
    original = place_spline_group(window)
    assert objects.spline_edit(original.group_id)
    assert not _visible_map_ids(window).intersection(original.member_ids)
    assert objects.spline_cancel()
    assert set(original.member_ids) <= _visible_map_ids(window)
    assert objects.spline_edit(original.group_id)
    assert objects.set("spline_interval", DRAFT_REPLACEMENT_INTERVAL_WORLD)
    assert objects.spline_apply()
    assert objects.spline_edit(original.group_id)
    assert window.document.undo()
    assert set(original.member_ids) <= _visible_map_ids(window)
    assert objects.spline.draft_member_ids == frozenset()


@pytest.mark.parametrize("view_kind", ["2d", "d3d"])
def test_draft_members_lose_range_rings_until_cancel(
    spline_window: MainWindow, monkeypatch: pytest.MonkeyPatch, view_kind: str
) -> None:
    window = spline_window
    group = place_spline_group(window)
    member_positions = {
        tuple(window.document.object(member_id).position)
        for member_id in group.member_ids
    }
    radii = {item.type_crc: RANGE_RADIUS_WORLD for item in window.document.objects}
    monkeypatch.setattr(window, "cached_range_radii", lambda types: (radii, 0))
    terrain_view = window.terrain_view
    monkeypatch.setattr(
        terrain_view,
        "_types",
        lambda: {
            type_crc: SimpleNamespace(range_radius=radius)
            for type_crc, radius in radii.items()
        },
    )
    window.controllers.view.set("ranges_visible", True)
    rings = window.view.range_rings if view_kind == "2d" else terrain_view._range_rings
    before = {tuple(position) for position, _radius in rings()}
    assert member_positions <= before
    objects = window.controllers.objects
    assert objects.spline_edit(group.group_id)
    assert {
        tuple(position) for position, _radius in rings()
    } == before - member_positions
    assert objects.spline_cancel()
    assert {tuple(position) for position, _radius in rings()} == before


def test_map_replaced_while_drafting_clears_draft_hiding(
    spline_window: MainWindow,
) -> None:
    window = spline_window
    objects = window.controllers.objects
    group = place_spline_group(window)
    assert objects.spline_edit(group.group_id)
    assert objects.spline.draft_member_ids == frozenset(group.member_ids)
    window.show_document(object_map())
    assert objects.spline.draft_member_ids == frozenset()
    assert _visible_map_ids(window) == {
        item.objectid for item in window.document.objects
    }


def test_user_hidden_set_is_untouched(spline_window: MainWindow) -> None:
    window = spline_window
    document = window.document
    objects = window.controllers.objects
    group = place_spline_group(window)
    user_hidden_ids = (document.objects[0].objectid, group.member_ids[0])
    layered(document, layers=[UserLayer("User hidden", user_hidden_ids, hidden=True)])
    before = objects.hidden_ids()
    assert objects.spline_edit(group.group_id)
    assert objects.spline_cancel()
    assert before == objects.hidden_ids() == frozenset(user_hidden_ids)
    assert not _visible_map_ids(window).intersection(user_hidden_ids)


@pytest.mark.parametrize("shell", ["legacy"])
def test_legacy_shell_also_hides_draft_members(
    spline_window: MainWindow, shell: str
) -> None:
    window = spline_window
    assert window.shell.name == shell
    objects = window.controllers.objects
    group = place_spline_group(window)
    assert objects.spline_edit(group.group_id)
    assert not _visible_map_ids(window).intersection(group.member_ids)
    assert window.terrain_view.draft_hidden_objects == frozenset(group.member_ids)
    assert not set(window.terrain_view._selection_boxes()).intersection(
        group.member_ids
    )


def test_opengl_draft_members_are_removed_from_object_markers(
    spline_window: MainWindow,
) -> None:
    window = spline_window
    group = place_spline_group(window)
    view = Terrain3DView()
    view.set_model(window.document.to_model())
    window._bind_object_visibility(view)
    assert set(group.member_ids) <= set(view.object_pick_boxes())
    assert window.controllers.objects.spline_edit(group.group_id)
    assert not set(view.object_pick_boxes()).intersection(group.member_ids)
    assert window.controllers.objects.spline_cancel()
    assert set(group.member_ids) <= set(view.object_pick_boxes())
    view.close()
