"""Exercise bookmark records and their sidecar format without opening a view."""

import json
from dataclasses import replace

import pytest

from tededit import camera_bookmarks, sidecar
from tededit.camera_bookmarks import BOOKMARKS_FORMAT, Bookmark, Pose3D, bookmark_in, with_bookmark, without_bookmark
from tededit.sidecar import Sidecar

UNSAFE_2D_SCALE_RATIO = 1e308
ZOOMED_OUT_FIT_SCALE_RATIO = 0.001


def test_bookmarks_round_trip_through_sidecar_json() -> None:
    mark = Bookmark(3, (1200.0, 800.0), 0.5, Pose3D((1200.0, 800.0, 40.0), 50.0, 30.0, 900.0))
    value: Sidecar = camera_bookmarks.with_bookmark(Sidecar(), mark)
    restored: Sidecar
    messages: tuple[str, ...]
    restored, messages = sidecar.from_json(json.loads(json.dumps(sidecar.to_json(value))))
    assert restored.bookmarks == (mark,) and messages == ()
    assert not value.empty


def test_zero_distance_bookmark_round_trips_with_another_slot() -> None:
    pose = Pose3D((1200.0, 800.0, 40.0), 50.0, 30.0, 900.0)
    first = Bookmark(1, None, None, replace(pose, distance=0.0))
    second = Bookmark(2, (1200.0, 800.0), ZOOMED_OUT_FIT_SCALE_RATIO, pose)
    stored = Sidecar(bookmarks=(first, second))
    restored: Sidecar
    messages: tuple[str, ...]
    restored, messages = sidecar.from_json(json.loads(json.dumps(sidecar.to_json(stored))))
    assert restored.bookmarks == (first, second) and messages == ()


def test_out_of_range_bookmark_scale_is_kept_verbatim() -> None:
    payload: dict[str, object] = {"format": sidecar.FORMAT, "bookmarks": {"format": BOOKMARKS_FORMAT, "items": [
        {"slot": 1, "centre_2d": [0.0, 0.0], "scale_2d": UNSAFE_2D_SCALE_RATIO, "pose_3d": None},
    ]}}
    restored: Sidecar
    messages: tuple[str, ...]
    restored, messages = sidecar.from_json(payload)
    assert not restored.bookmarks and messages
    assert sidecar.to_json(restored)["bookmarks"] == payload["bookmarks"]


def test_saving_a_slot_replaces_it_and_clearing_removes_it() -> None:
    value: Sidecar = with_bookmark(Sidecar(), Bookmark(1, (0.0, 0.0), 1.0, None))
    value = with_bookmark(value, Bookmark(1, (5.0, 5.0), 2.0, None))
    mark: Bookmark | None = bookmark_in(value, 1)
    assert mark is not None and mark.centre_2d == (5.0, 5.0)
    cleared: Sidecar = without_bookmark(value, 1)
    assert cleared.bookmarks == ()
    assert cleared.empty and "bookmarks" not in sidecar.to_json(cleared)


def test_newer_bookmarks_format_is_kept_verbatim() -> None:
    data = {"format": 1, "bookmarks": {"format": BOOKMARKS_FORMAT + 1, "items": []}}
    value: Sidecar
    messages: tuple[str, ...]
    value, messages = sidecar.from_json(data)
    assert sidecar.section_unreadable(value, "bookmarks") and messages
    assert sidecar.to_json(value)["bookmarks"] == data["bookmarks"]


def test_bookmarks_with_nonfinite_numbers_are_kept_verbatim() -> None:
    data = {"format": 1, "bookmarks": {"format": BOOKMARKS_FORMAT, "items": [
        {"slot": 1, "centre_2d": [0.0, 0.0], "scale_2d": float("inf"), "pose_3d": None},
    ]}}
    value: Sidecar
    messages: tuple[str, ...]
    value, messages = sidecar.from_json(data)
    assert sidecar.section_unreadable(value, "bookmarks") and messages
    assert sidecar.to_json(value)["bookmarks"] == data["bookmarks"]


def test_slot_outside_one_to_nine_is_refused() -> None:
    with pytest.raises(ValueError):
        Bookmark(0, (0.0, 0.0), 1.0, None)
