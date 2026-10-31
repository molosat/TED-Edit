"""one rule for every
M9 idle or background refresh that shows derived state (the arrival lines,
a pending field's fill, the backdrop ghost), and M10's generator previews
(erosion and auto-paint). A refresh that fails shows
nothing, never the previous or a partial result, in the controller and in
the views; it says why through the controller's report; and nothing is
raised out of the idle callback or the dialog's slot. Both shells."""

import os
import sys

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialogButtonBox

from tededit import generators, kernel, scatter, space_guides
from editing_helpers import app, fake_3d, make_window  # noqa: F401
from gameplay_helpers import space_gameplay_map
import test_ui_arrival as arrival
import test_ui_backdrop as backdrop
import test_ui_generators as generator
import test_ui_scatter_field as field
from test_ui_scatter_field import close_views  # noqa: F401

BROKEN = "broken on purpose"


@pytest.fixture(params=["legacy", "modern"])
def shell(request):
    return request.param


def broken(*_args, **_kwargs):
    raise RuntimeError(BROKEN)


def arrival_case(make_window, app, shell, monkeypatch, close_views, tmp_path):
    window = make_window()
    document = space_gameplay_map([make() for make in arrival.OBJECTS])
    panel = arrival.open_space(window, app, document, shell)
    arrival.layer_on(window, app, panel)
    controller = window.controllers.gameplay
    statuses = []
    controller.status.connect(lambda level, text: statuses.append((level, text)))

    def shown():
        return controller.shown_arrival(), window.view._feature_overlays.arrival
    before = shown()
    monkeypatch.setattr(space_guides, "overlay", broken)
    window.document.move_objects({arrival.FIELD: (-300., 0.)})
    arrival.idle(app)
    after = shown()
    window.document.move_objects({arrival.FIELD: (-200., 0.)})
    arrival.idle(app)                              # the same failure again: reported once
    assert sum(BROKEN in text for _level, text in statuses) == 1 and shown() == after
    return before, after, statuses


def field_case(make_window, app, shell, monkeypatch, close_views, tmp_path):
    window, objects, drive = field.open_field(make_window, monkeypatch, app, shell, "2d", "space")
    close_views.append(window)
    doc = window.document
    statuses = field.statuses(objects)
    drive.click(*field.RINGS["space"][0])
    drive.click(*field.RINGS["space"][1])
    field.idle(app)

    def shown():
        return objects.scatter_ghosts, window.view._object_overlays.scatter_ghosts
    before = shown()
    real = scatter.area_points

    def partial(*args, **kwargs):
        claim, claimed = kwargs["claim"], []

        def failing(x, y, pick):
            claimed.append((x, y))
            if len(claimed) > 3:
                raise RuntimeError(BROKEN)     # after three placements: a partial fill
            return claim(x, y, pick)
        kwargs["claim"] = failing
        return real(*args, **kwargs)
    monkeypatch.setattr(scatter, "area_points", partial)
    unchanged = field.state(doc)
    assert objects.set("scatter_density", 3.0)     # an input change: the fill is computed at idle
    field.idle(app)
    after = shown()
    # Enter never places the partial result: it replays, fails and refuses,
    # and leaves the field stale, so a second Enter replays (and refuses) too.
    drive.key(Qt.Key_Return)
    drive.key(Qt.Key_Return)
    assert field.state(doc) == unchanged and objects.density.field_pending()
    assert shown() == ((), ())
    return before, after, statuses


def backdrop_case(make_window, app, shell, monkeypatch, close_views, tmp_path):
    rig = backdrop.open_space(make_window, app, shell, monkeypatch)
    real, seen = kernel.space_extent, {}

    def ghosts():
        return rig.hub.backdrop.ghost, backdrop.ghost_lists(rig.window)[0]

    def script(dialog):
        rig.deliver_all()
        backdrop.click(dialog.preview_button)
        seen["before"] = ghosts()
        monkeypatch.setattr(kernel, "space_extent", broken)
        backdrop.replace_text(dialog.bearing, "90.0")      # the readout and the ghost follow at once
        seen["after"] = ghosts()
        seen["readout"] = dialog.readout.text()
        backdrop.click(dialog.preview_button)             # Preview itself refuses with the reason
        seen["note"] = dialog.preview_note.text()
        seen["again"] = ghosts()
        monkeypatch.setattr(kernel, "space_extent", real)
        backdrop.click(dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel))

    rig.open(monkeypatch, script)
    assert BROKEN in seen["readout"] and BROKEN in seen["note"] and seen["again"] == ((), ())
    return seen["before"], seen["after"], rig.statuses


def generator_case(kind, job):
    """A shown preview, then a parameter change whose recompute fails: the
    preview went at the change and nothing comes back; the failure is
    reported once per inputs."""
    def case(make_window, app, shell, monkeypatch, close_views, tmp_path):
        rig = generator.open_rig(make_window, app, shell, monkeypatch,
                                 generator.generator_map(tmp_path, objects=generator.OBJECTS))
        gen = rig.gen

        def shown():
            return gen.preview(kind), gen.image(kind)
        generator.show(rig, kind)
        before = shown()
        monkeypatch.setattr(generators, job, broken)
        generator.nudge(rig, kind, 1)
        assert generator.fire(rig.window, kind)
        assert generator.Jobs.deliver(rig.jobs.take(kind)) is False
        after = shown()
        assert gen.set_preview(kind, False) and gen.set_preview(kind, True)     # the same inputs again
        assert generator.Jobs.deliver(rig.jobs.take(kind)) is False
        assert sum(BROKEN in text for _level, text in rig.statuses) == 1 and shown() == after
        return before, after, rig.statuses
    return case


CASES = {"arrival lines": arrival_case, "field fill": field_case, "backdrop ghost": backdrop_case,
         "erosion preview": generator_case("erosion", "erosion_job"),
         "auto-paint preview": generator_case("autopaint", "paint_job")}


@pytest.mark.parametrize("case", list(CASES))
def test_a_failed_refresh_shows_nothing_stale(make_window, app, shell, monkeypatch, close_views, tmp_path, case):
    raised = []
    monkeypatch.setattr(sys, "excepthook", lambda *args: raised.append(args))
    before, after, statuses = CASES[case](make_window, app, shell, monkeypatch, close_views, tmp_path)
    assert all(before), before                      # something was shown, in the controller and a view
    assert not any(after), after                    # now nothing, anywhere
    assert any(level in ("warning", "error") and BROKEN in text for level, text in statuses), statuses
    assert raised == []
