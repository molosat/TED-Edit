"""The generator controller (Phase 8 X10, M10 Decision 5) in both shells:
Preview, the background job and its delivery, Apply as one undo entry,
refusals that change nothing, Cancel, progress, the freshness of a shown
preview against every change that moves its inputs, and the rule-set
commands. Jobs run through the recorded ``run_background``; debounces are
held and fired by the tests."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from collections.abc import Callable
import dataclasses
import json
import re
import statistics
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import SIGNAL
from PySide6.QtGui import QMouseEvent

from tededit import erosion, generators, kernel, paint_rules
from tededit.controllers import generators as gc
from tededit.controllers.base import Prompts
from tededit.document import MapDocument
from tededit.paint_rules import PaintRule
from tededit.sidecar import ProtectRegion, Sidecar
from editing_helpers import app, fake_3d, make_window, make_map, object_offsets  # noqa: F401
from gameplay_helpers import space_gameplay_map
from generator_helpers import Jobs, doc_state, fire, generator_map, jobs
from test_document_save import fx
from test_ui_interface_switch import switch
from test_ui_objects_2d import event
from test_ui_shaping import shell  # noqa: F401

KINDS = gc.KINDS
OBJECTS = (fx.modern_object_record(11, 123, (320.0, 200.0, 0.0), (0, 0, 0)),
           fx.modern_object_record(12, 123, (420.0, 480.0, 0.0), (0, 0, 0)))
THERMAL = dataclasses.replace(erosion.default_for(erosion.THERMAL), talus=20.0, iterations=12)
RULES = (PaintRule("rock", slope_min=20.0), PaintRule("sand", height_max=0.0))
SQUARE = ((100.0, 100.0), (540.0, 100.0), (540.0, 540.0), (100.0, 540.0))
POLYGON_SCOPE = {"erosion": "Plateau polygon", "autopaint": "Fill texture polygon"}


def open_rig(make_window, app, shell, monkeypatch, doc):
    window = make_window()
    window.controllers.prompts = Prompts()
    window.show_document(doc)
    window.view_host.show_workspace("2d")
    app.processEvents()
    if shell == "modern":
        assert switch(window, app, "modern") == (True, "")
    window.view.fit()
    app.processEvents()
    hub = window.controllers
    statuses = []
    for controller in hub.all():
        controller.status.connect(lambda level, text: statuses.append((level, text)))
    assert hub.session_controller.set("tool", "Raise")
    hub.height.set("strength", 5.0)
    rig = SimpleNamespace(window=window, doc=doc, hub=hub, gen=hub.generators, statuses=statuses, app=app,
                          jobs=jobs(window, monkeypatch), shell=shell)
    rig.gen.set_erosion_params(THERMAL)
    rig.gen.set_paint_rules(RULES)
    return rig


@pytest.fixture
def rig(make_window, app, shell, monkeypatch, tmp_path):
    rig = open_rig(make_window, app, shell, monkeypatch, generator_map(tmp_path, objects=OBJECTS))
    rig.tmp_path = tmp_path
    return rig


def own(rig):
    """The generator jobs recorded so far (other background jobs left out)."""
    return [name for name in rig.jobs.names() if name.startswith("generators.")]


def start(rig, kind):
    """Preview on: exactly one job, taken and not delivered."""
    assert rig.gen.set_preview(kind, True)
    assert own(rig) == [f"generators.{kind}"]
    return rig.jobs.take(kind)


def show(rig, kind):
    """Preview on and its job delivered: the preview shown."""
    assert Jobs.deliver(start(rig, kind))
    preview = rig.gen.preview(kind)
    assert preview is not None and preview.changed > 0
    return preview


def stroke_view(rig):
    return (rig.window, rig.doc, rig.hub, rig.window.view)


def press(rig, x=320.0, y=320.0):
    event(stroke_view(rig), QMouseEvent.Type.MouseButtonPress, x, y)
    rig.app.processEvents()


def release(rig, x=320.0, y=320.0):
    event(stroke_view(rig), QMouseEvent.Type.MouseButtonRelease, x, y)
    rig.app.processEvents()


def raise_at(rig, x=320.0, y=320.0):
    press(rig, x, y)
    release(rig, x, y)


def errors(rig):
    return [text for level, text in rig.statuses if level in ("warning", "error")]


# --- Preview, Apply, Undo and Redo ----------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
def test_preview_then_apply_is_one_entry(rig, kind):
    gen, doc = rig.gen, rig.doc
    before = doc_state(doc)
    job = start(rig, kind)
    assert gen.preview(kind) is None and gen.state(kind) == "running"
    assert Jobs.deliver(job)
    preview = gen.preview(kind)
    assert preview is not None and gen.image(kind) is not None and gen.state(kind) == "done"
    assert ("info", preview.summary) in rig.statuses
    assert doc_state(doc) == before                     # a preview is view state
    offsets = object_offsets(doc)
    grounds = tuple(o.position[2] for o in sorted(doc.objects, key=lambda o: o.objectid))
    passability = doc.passability.copy()
    assert gen.apply(kind)
    assert doc.history.labels == before[1] + (gc.LABELS[kind],)
    if kind == "erosion":
        assert np.array_equal(doc.heights, preview.heights) and doc.heights.dtype == np.int16
        assert np.array_equal(doc.passability, passability)          # Update passability is off
        # Reseated as Round heights reseats: each object keeps its height above the ground.
        assert object_offsets(doc) == pytest.approx(offsets, abs=1e-3)
        moved = tuple(o.position[2] for o in sorted(doc.objects, key=lambda o: o.objectid))
        reseated = sum(a != b for a, b in zip(moved, grounds))
        assert reseated == len(OBJECTS)                 # both test objects stand on eroded ground
        message = f"Erosion applied: {preview.changed:,} vertices, {reseated} objects reseated"
        assert ("info", message) in rig.statuses
    else:
        assert np.array_equal(doc.layers, preview.layers) and doc.layers.dtype == np.uint8
        assert ("info", f"Auto-paint applied: {preview.changed:,} vertices") in rig.statuses
    assert not gen.preview_on(kind) and gen.preview(kind) is None and gen.image(kind) is None
    after = doc_state(doc)
    assert own(rig) == [] and not gen._timers[kind].isActive()
    for _ in range(3):
        rig.window.undo()
        assert doc_state(doc)[:2] == before[:2] and doc_state(doc)[3] == before[3]
        rig.window.redo()
        assert doc_state(doc) == after
    assert own(rig) == []                               # Preview is off: nothing recomputes


def test_main_window_close_releases_the_generator_windows(rig):
    """M10 deferred minor: closing the main window releases each open
    generator window (Preview off, the job cancelled, the controller no
    longer followed), not only the jobs' stop_runs."""
    gen = rig.gen
    windows = {kind: rig.window.generator_window(kind) for kind in KINDS}
    job = start(rig, "erosion")
    progress = gen._progress["erosion"]
    assert all(window._listening for window in windows.values())
    assert rig.window.close()
    assert not any(window._listening for window in windows.values())
    assert not any(window.isVisible() for window in windows.values())
    assert rig.window._generator_windows == {}
    assert not gen.preview_on("erosion") and progress.cancelled() and gen.state("erosion") == "idle"
    assert not Jobs.deliver(job)


def test_apply_passes_the_protection_hook(make_window, app, shell, monkeypatch, tmp_path):
    """The preview already keeps protected vertices, so the protect hook in
    ``_apply_plane`` changes nothing of what Apply commits."""
    region = ((0.0, 0.0), (640.0, 0.0), (640.0, 300.0), (0.0, 300.0))
    doc = generator_map(tmp_path, protect=(region,))
    rig = open_rig(make_window, app, shell, monkeypatch, doc)
    protected = doc.protected.copy()
    for kind in KINDS:
        old = (doc.heights if kind == "erosion" else doc.layers).copy()
        preview = show(rig, kind)
        new = preview.heights if kind == "erosion" else preview.layers
        assert np.array_equal(new[protected], old[protected])
        assert rig.gen.apply(kind)
        plane = doc.heights if kind == "erosion" else doc.layers
        assert np.array_equal(plane, new)


def test_heights_near_the_limits(make_window, app, shell, monkeypatch, tmp_path):
    """Review Focus 2 (ruling): a conserving pass cannot leave the
    local range, so heights near +-32767 give no NaN, Apply commits the
    preview bit for bit, and any clamp is reported."""
    heights = np.full((33, 33), 32000, np.int16)
    heights[:, 16:] = -32000
    heights[10, 10] = 32767
    heights[20, 20] = -32768
    rig = open_rig(make_window, app, shell, monkeypatch, generator_map(tmp_path, heights=heights))
    for params in (THERMAL, dataclasses.replace(erosion.default_for(erosion.HYDRAULIC), iterations=20, rain=5.0,
                                                solubility=0.5)):
        assert rig.gen.set_erosion_params(params)
        preview = show(rig, "erosion")
        assert np.isfinite(preview.lowest) and np.isfinite(preview.highest)
        assert np.isfinite(preview.vertices).all()
        if preview.clamps:
            assert "clamped at the height limits" in preview.summary
        assert rig.gen.apply("erosion")
        assert np.array_equal(rig.doc.heights, preview.heights)


# --- the stale-delivery table (Review Focus 1) -------------------------------------------

def polygon(rig, kind, scope=True):
    """A pending polygon for ``kind``'s polygon scope (the Plateau's, or the
    Fill texture's), and the scope set to it when ``scope``."""
    hub = rig.hub
    if kind == "erosion":
        assert hub.session_controller.set("tool", "Plateau")
    else:
        assert hub.session_controller.set("tool", "Paint texture")
        assert hub.texture.set("mode", "Polygon")
    for x, y in SQUARE[:3]:
        assert hub.shape.add_point(x, y)
    assert rig.gen._polygon(kind) is not None
    if scope:
        assert rig.gen.set_scope(kind, POLYGON_SCOPE[kind])


def other_kind(kind):
    return "autopaint" if kind == "erosion" else "erosion"


def esc_change(rig, kind):
    """Esc acts while some preview is shown (the other kind's here): it ends
    every Preview that is on, this kind's pending job included."""
    assert rig.gen.preview(other_kind(kind)) is not None and rig.gen.preview(kind) is None
    assert rig.gen.escape()
    assert not rig.gen.preview_on(other_kind(kind))
    return "ended", None


def other_shell(rig):
    return "legacy" if rig.shell == "modern" else "modern"


def stroke_change(rig, kind):
    revision = rig.doc.revision
    press(rig)
    assert rig.doc.history.stroke is not None and rig.doc.revision > revision
    return "wait", lambda: release(rig)


def lasso_change(rig, kind):
    shape = rig.hub.shape
    assert shape.begin_lasso(200.0, 200.0)

    def finish():
        for point in ((400.0, 200.0), (400.0, 400.0), (200.0, 400.0)):
            shape.extend_lasso(*point)
        assert shape.end_lasso()
    return "wait", finish


def redeliver_change(rig, kind):
    """A redelivery after a failed dispatch moves the revision while
    notifying only the callbacks that missed it."""
    doc = rig.doc
    heard = []
    doc.callbacks.append(heard.append)
    doc._missed.add(heard.append)
    revision = doc.revision
    doc.redeliver()
    assert doc.revision > revision and heard == [doc]
    doc.callbacks.remove(heard.append)
    return "job", None


def parameter_change(rig, kind):
    if kind == "erosion":
        assert rig.gen.set_erosion_params(dataclasses.replace(THERMAL, iterations=13))
    else:
        assert rig.gen.set_paint_rules(RULES + (PaintRule("snow", height_min=40.0),))
    return "job", None


def seed_change(rig, kind):
    assert rig.gen.set_paint_seed(rig.gen.paint_seed() + 1) if kind == "autopaint" else True
    if kind == "erosion":
        assert rig.gen.set_erosion_params(dataclasses.replace(THERMAL, talus=21.0))
    return "job", None


def mask_change(rig, kind):
    family = rig.hub.height if kind == "erosion" else rig.hub.texture
    assert family.set("mask_invert", True)
    return "job", None


def tool_change(rig, kind):
    assert rig.hub.session_controller.set("tool", "Raise")
    assert rig.gen._polygon(kind) is None
    return "refused", None


def shell_change(rig, kind):
    if rig.window.shell.name == rig.shell:
        assert switch(rig.window, rig.app, other_shell(rig)) == (True, "")
    assert ("info", f"{gc.LABELS[kind]} preview ended (interface switch)") in rig.statuses
    return "ended", None


def map_change(rig, kind):
    other = generator_map(rig.tmp_path / "other")
    rig.window.show_document(other)
    rig.app.processEvents()
    return "ended", None


# change -> (setup before Preview on, the change returning (expect, finish))
CHANGES = {
    "stroke": (None, stroke_change),
    "undo": (lambda rig, kind: raise_at(rig), lambda rig, kind: (rig.window.undo(), ("job", None))[1]),
    "redo": (lambda rig, kind: (raise_at(rig), rig.window.undo()),
             lambda rig, kind: (rig.window.redo(), ("job", None))[1]),
    "save": (lambda rig, kind: raise_at(rig),
             lambda rig, kind: (rig.doc.save(rig.doc.path, backup=False), ("job", None))[1]),
    "sidecar": (None, lambda rig, kind: (rig.doc.set_sidecar(Sidecar(protect=(ProtectRegion(
        "Keep", ((0.0, 0.0), (100.0, 0.0), (100.0, 100.0))),)), label="Protect region"), ("job", None))[1]),
    "object move": (None, lambda rig, kind: (rig.doc.move_objects({11: (300.0, 220.0)}), ("job", None))[1]),
    "parameter or rule": (None, parameter_change),
    "seed": (None, seed_change),
    "scope": (lambda rig, kind: polygon(rig, kind, scope=False),
              lambda rig, kind: (rig.gen.set_scope(kind, POLYGON_SCOPE[kind]), ("job", None))[1]),
    "mask filter": (None, mask_change),
    "tool drops the polygon": (polygon, tool_change),
    "corner added": (polygon, lambda rig, kind: (rig.hub.shape.add_point(*SQUARE[3]), ("job", None))[1]),
    "lasso": (polygon, lasso_change),
    "map switch": (None, map_change),
    "shell switch": (None, shell_change),
    "Esc, the other kind's preview shown": (lambda rig, kind: show(rig, other_kind(kind)), esc_change),
    "Cancel": (None, lambda rig, kind: (rig.gen.cancel(kind), ("ended", None))[1]),
    "window closed": (None, lambda rig, kind: (rig.gen.window_closed(kind), ("ended", None))[1]),
    "redeliver": (None, redeliver_change),
}


def no_2d_tint(rig, kind):
    """The 2D map shows no tint image for ``kind`` (Decision 8)."""
    view = rig.window.view
    return view._tint_items.get(kind) is None and kind not in view._tint_images


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("change", list(CHANGES))
def test_stale_delivery_table(rig, kind, change):
    """A job taken but not delivered, then the change, then the delivery:
    nothing is shown, Apply refuses with the document unchanged, and the
    change scheduled at most one new job, which one debounce starts (after
    a stroke's release or a lasso's end); the ends start none."""
    gen = rig.gen
    setup, act = CHANGES[change]
    if setup is not None:
        setup(rig, kind)
    job = start(rig, kind)
    expect, finish = act(rig, kind)
    assert gen.preview(kind) is None and gen.image(kind) is None
    assert no_2d_tint(rig, kind)
    assert Jobs.deliver(job) is False
    assert gen.preview(kind) is None and gen.image(kind) is None
    assert no_2d_tint(rig, kind)
    state = doc_state(rig.window.document)
    assert not gen.apply(kind)
    assert doc_state(rig.window.document) == state
    assert own(rig) == []                               # nothing starts before the debounce
    if expect == "ended":
        assert not gen.preview_on(kind) and not fire(rig.window, kind) and own(rig) == []
        return
    assert gen.preview_on(kind)
    if expect == "wait":
        assert fire(rig.window, kind)                   # re-armed: the stroke or lasso is open
        assert own(rig) == [] and gen._timers[kind].isActive()
        finish()
    assert fire(rig.window, kind)
    if expect == "refused":
        assert own(rig) == [] and gen.state(kind) == "failed"
        assert any(gc.NO_POLYGON[kind] in text for text in errors(rig))
        return
    assert own(rig) == [f"generators.{kind}"]
    assert Jobs.deliver(rig.jobs.take(kind))
    assert gen.preview(kind) is not None and gen.preview(kind).inputs == gen._inputs(kind)
    assert rig.window.view._tint_images[kind] is gen.image(kind)        # the current one is drawn
    assert not fire(rig.window, kind) and own(rig) == []


def end_each(method):
    def end(rig):
        for kind in KINDS:
            getattr(rig.gen, method)(kind)
    return end


def esc_one_shown(rig):
    """Esc acts only while a preview is shown: auto-paint's is shown again
    while erosion's recompute is still pending."""
    show(rig, "autopaint")
    assert rig.gen._timers["erosion"].isActive()
    assert rig.gen.escape()


# Each ends both previews.
ENDS = {"Esc, one preview shown": esc_one_shown, "Cancel": end_each("cancel"),
        "window closed": end_each("window_closed"),
        "shell switch": lambda rig: [shell_change(rig, kind) for kind in KINDS],
        "map switch": lambda rig: map_change(rig, None)}


@pytest.mark.parametrize("end", list(ENDS))
def test_ends_stop_a_pending_recompute(rig, end):
    """An end while a recompute is debounced (after an invalidation) stops
    it: Preview is off and no job ever starts."""
    gen = rig.gen
    for kind in KINDS:
        show(rig, kind)
    raise_at(rig, 200.0, 420.0)                         # both previews go; both debounces armed
    assert all(gen._timers[kind].isActive() and gen.preview(kind) is None for kind in KINDS)
    ENDS[end](rig)
    for kind in KINDS:
        assert not gen.preview_on(kind) and not fire(rig.window, kind)
    assert own(rig) == []


@pytest.mark.parametrize("kind", KINDS)
def test_two_requests_the_first_delivered_last(rig, kind):
    gen = rig.gen
    first = start(rig, kind)
    assert gen.set_preview(kind, False) and gen.set_preview(kind, True)
    second = rig.jobs.take(kind)
    assert Jobs.deliver(second)
    shown = gen.preview(kind)
    assert Jobs.deliver(first) is False and gen.preview(kind) is shown
    assert gen.apply(kind)


def test_first_stamp_clears_a_shown_preview(rig):
    """Review Focus 1: the session holds a stroke's stamps back until the
    release, but the document's own first notification clears the shown
    preview; nothing is computed while the stroke is open, and the release
    brings exactly one job."""
    gen = rig.gen
    for kind in KINDS:
        show(rig, kind)
    revision = rig.doc.revision
    press(rig, 200.0, 420.0)
    assert rig.doc.history.stroke is not None and rig.doc.revision > revision
    for kind in KINDS:
        assert gen.preview(kind) is None and gen.image(kind) is None
        assert fire(rig.window, kind) and own(rig) == []        # re-armed while the stroke is open
    release(rig, 200.0, 420.0)
    for kind in KINDS:
        assert fire(rig.window, kind)
    assert sorted(own(rig)) == ["generators.autopaint", "generators.erosion"]
    for kind in KINDS:
        assert Jobs.deliver(rig.jobs.take(kind)) and gen.preview(kind) is not None


# --- failures --------------------------------------------------------------------------

def nudge(rig, kind, step):
    """A parameter (erosion) or seed (auto-paint) change: an invalidation."""
    if kind == "erosion":
        assert rig.gen.set_erosion_params(dataclasses.replace(THERMAL, iterations=12 + step))
    else:
        assert rig.gen.set_paint_seed(5 + step)


def failures(rig, kind):
    return [text for level, text in rig.statuses
            if level == "error" and text.startswith(f"{gc.LABELS[kind]} preview failed")]


@pytest.mark.parametrize("kind", KINDS)
def test_failed_job_shows_nothing_and_reports_once(rig, kind):
    gen = rig.gen
    show(rig, kind)
    broken = RuntimeError("broken on purpose")
    nudge(rig, kind, 1)                                 # an invalidation: the earlier preview goes
    assert gen.preview(kind) is None and gen.image(kind) is None
    assert fire(rig.window, kind)
    assert Jobs.deliver(rig.jobs.take(kind), broken) is False
    assert gen.preview(kind) is None and gen.image(kind) is None and gen.state(kind) == "failed"
    assert failures(rig, kind) == [f"{gc.LABELS[kind]} preview failed: {kernel.error_message(broken)}"]
    # The same failure on the same inputs is not reported again.
    assert gen.set_preview(kind, False) and gen.set_preview(kind, True)
    assert Jobs.deliver(rig.jobs.take(kind), broken) is False
    assert len(failures(rig, kind)) == 1 and gen.preview(kind) is None
    # After an invalidation (even back to the same inputs) it is reported again.
    nudge(rig, kind, 2)
    nudge(rig, kind, 1)
    assert fire(rig.window, kind)
    assert Jobs.deliver(rig.jobs.take(kind), broken) is False
    assert len(failures(rig, kind)) == 2 and gen.preview(kind) is None
    state = doc_state(rig.doc)
    assert not gen.apply(kind) and doc_state(rig.doc) == state


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("fault", ["dtype", "shape"])
def test_result_must_match_the_map(rig, kind, fault):
    gen = rig.gen
    job = start(rig, kind)
    preview, image = job[1]()
    name = "heights" if kind == "erosion" else "layers"
    plane = getattr(preview, name)
    bad = plane.astype(np.float64) if fault == "dtype" else plane[:-1]
    assert Jobs.deliver(job, (dataclasses.replace(preview, **{name: bad}), image)) is False
    assert gen.preview(kind) is None and gen.image(kind) is None and gen.state(kind) == "failed"
    assert len(failures(rig, kind)) == 1 and f"the {name} do not match the map" in failures(rig, kind)[0]
    state = doc_state(rig.doc)
    assert not gen.apply(kind) and doc_state(rig.doc) == state


@pytest.mark.parametrize("kind", KINDS)
def test_redeliver_clears_a_shown_preview(rig, kind):
    """A redelivery moves the revision without this controller hearing:
    Apply notices, refuses, clears the stale preview at once and debounces
    exactly one recompute, so the preview is never left stuck."""
    gen = rig.gen
    show(rig, kind)
    redeliver_change(rig, kind)
    state = doc_state(rig.doc)
    assert not gen.apply(kind)
    assert ("warning", f"{gc.LABELS[kind]}: {gc.STALE}") in rig.statuses
    assert gen.preview(kind) is None and gen.image(kind) is None and doc_state(rig.doc) == state
    assert own(rig) == [] and fire(rig.window, kind)
    assert own(rig) == [f"generators.{kind}"]
    assert Jobs.deliver(rig.jobs.take(kind)) and gen.preview(kind) is not None
    # Preview on again over a stale shown preview: the same invalidation.
    redeliver_change(rig, kind)
    assert gen.set_preview(kind, True) and gen.preview(kind) is None
    assert own(rig) == [] and fire(rig.window, kind) and own(rig) == [f"generators.{kind}"]
    assert Jobs.deliver(rig.jobs.take(kind)) and gen.apply(kind)


def test_preview_on_during_a_stroke_waits(rig):
    """Preview on while a stroke is open launches nothing; the debounce
    re-arms until the release, then starts one job."""
    gen = rig.gen
    press(rig)
    assert rig.doc.history.stroke is not None
    assert gen.set_preview("erosion", True) and gen.preview_on("erosion") and own(rig) == []
    assert fire(rig.window, "erosion") and own(rig) == []
    release(rig)
    assert fire(rig.window, "erosion") and own(rig) == ["generators.erosion"]


def covers_passability(plane):
    return plane is None or plane == "passability" or (isinstance(plane, tuple) and "passability" in plane)


def test_apply_updates_passability(make_window, app, shell, monkeypatch, tmp_path):
    """Update passability on: the preview's passability is committed bit for
    bit in the same entry, Undo and Redo restore it, and the 2D passability
    raster is asked to redraw."""
    doc = generator_map(tmp_path)
    rig = open_rig(make_window, app, shell, monkeypatch, doc)
    assert rig.gen.set_erosion_params(dataclasses.replace(THERMAL, update_passability=True))
    preview = show(rig, "erosion")
    assert preview.passability is not None and not np.array_equal(preview.passability, doc.passability)
    before = doc_state(doc)
    rendered = []
    real = rig.window._render_rasters

    def render(window=None, plane=None):
        rendered.append(plane)
        return real(window, plane)
    monkeypatch.setattr(rig.window, "_render_rasters", render)
    windows = []                                        # the pending window each notification sees

    def heard(_document):
        windows.append(rig.hub.pending_window)
    doc.callbacks.insert(0, heard)
    try:
        assert rig.gen.apply("erosion")
    finally:
        doc.callbacks.remove(heard)
    assert np.array_equal(doc.passability, preview.passability) and doc.passability.dtype == np.uint16
    assert np.array_equal(doc.heights, preview.heights)
    assert doc.history.labels == before[1] + ("Erosion",)
    # The pending window names both planes (as a Ramp or Plateau commit), and
    # the 2D passability raster is redrawn.
    assert windows and all(window is not None and covers_passability(window[1]) for window in windows), windows
    assert rendered and covers_passability(rendered[0]), rendered
    after = doc_state(doc)
    for _ in range(3):
        rig.window.undo()
        assert doc_state(doc)[1] == before[1] and doc_state(doc)[3] == before[3]
        rig.window.redo()
        assert doc_state(doc) == after


@pytest.mark.parametrize("kind", KINDS)
def test_apply_keeps_what_is_not_editable(make_window, app, shell, monkeypatch, tmp_path, kind):
    """Review Focus 2: under a polygon scope, an inverted mask and a protect
    region, Apply changes nothing outside the editable vertices."""
    region = ((0.0, 300.0), (640.0, 300.0), (640.0, 640.0), (0.0, 640.0))
    doc = generator_map(tmp_path, protect=(region,))
    rig = open_rig(make_window, app, shell, monkeypatch, doc)
    polygon(rig, kind)
    family = rig.hub.height if kind == "erosion" else rig.hub.texture
    assert family.set("mask_height_min", 40.0) and family.set("mask_invert", True)    # below 40 only
    inputs = rig.gen._inputs(kind)
    editable = generators.editable_mask(generators.take_snapshot(doc, frozenset()), inputs.polygon,
                                        inputs.filters)
    assert editable.any() and not editable.all() and not editable[doc.protected].any()
    name = "heights" if kind == "erosion" else "layers"
    old = getattr(doc, name).copy()
    preview = show(rig, kind)
    assert rig.gen.apply(kind)
    new = getattr(doc, name)
    assert np.array_equal(new, getattr(preview, name))
    assert np.array_equal(new[~editable], old[~editable]) and (new[editable] != old[editable]).any()


def test_an_unnamed_locked_slot_is_kept(make_window, app, shell, monkeypatch, tmp_path):
    """a locked slot with no texture name is still locked, so
    Apply leaves every vertex holding it as it was."""
    layers = np.zeros((33, 33), dtype=np.uint8)
    layers[::2] = 1
    doc = generator_map(tmp_path, slots=("grass", "", "rock", "sand"), locked=(1,), layers=layers)
    rig = open_rig(make_window, app, shell, monkeypatch, doc)
    assert rig.gen._locked_slots(doc) == frozenset({1})
    assert rig.gen.set_paint_rules((PaintRule("rock"),))
    old = doc.layers.copy()
    show(rig, "autopaint")
    assert rig.gen.apply("autopaint")
    held = old == 1
    assert np.array_equal(doc.layers[held], old[held]) and (doc.layers[~held] == 2).all()


@pytest.mark.parametrize("kind", KINDS)
def test_a_failed_write_changes_nothing(rig, monkeypatch, kind):
    """The write refusing (as the kernel would) is reported, leaves the
    document byte-identical with no entry, and resets the pending window."""
    show(rig, kind)
    doc, hub = rig.doc, rig.hub
    seen = []

    def refuse(*args, **kwargs):
        seen.append(hub.pending_window)
        raise kernel.WriteRefusal("refused-on-purpose", "refused on purpose")
    monkeypatch.setattr(doc, "apply_shape" if kind == "erosion" else "_apply_plane", refuse)
    state = doc_state(doc)
    assert not rig.gen.apply(kind)
    assert seen and seen[0] is not None and hub.pending_window is None
    assert any(text.startswith(f"{gc.LABELS[kind]} refused: ") and "refused on purpose" in text
               for text in errors(rig))
    assert doc_state(doc) == state


# --- refusals (Review Focus 2) ----------------------------------------------------------

def read_only(rig, request):
    doc, _ = request.getfixturevalue("make_map")(33, 33, kind=2)
    rig.window.show_document(doc)
    return lambda: rig.gen.set_preview("erosion", True), gc.OPEN_MAP


def space(rig, request):
    rig.window.show_document(space_gameplay_map())
    return lambda: rig.gen.set_preview("autopaint", True), gc.OPEN_MAP


def no_polygon(rig, request):
    assert rig.gen.set_scope("erosion", "Plateau polygon")
    return lambda: rig.gen.set_preview("erosion", True), gc.NO_POLYGON["erosion"]


def no_rules(rig, request):
    assert rig.gen.set_paint_rules(())
    return lambda: rig.gen.set_preview("autopaint", True), gc.NO_RULES


def unknown_texture(rig, request):
    assert rig.gen.set_paint_rules((RULES[0], PaintRule("lava")))
    return (lambda: rig.gen.set_preview("autopaint", True),
            "Rule 2: the texture lava has no slot on this map (give it a slot in Layer materials first)")


def locked_slot(rig, request):
    doc = generator_map(rig.tmp_path / "locked", locked=(1,))
    rig.window.show_document(doc)
    assert rig.gen.set_paint_rules(RULES)
    return lambda: rig.gen.set_preview("autopaint", True), "Rule 1: slot 1 (rock) is locked"


def invalid_parameter(rig, request):
    params = rig.gen.erosion_params()

    def act():
        refused = rig.gen.set_erosion_params(dataclasses.replace(params, talus=95.0))
        assert rig.gen.erosion_params() == params
        return refused
    return act, "Talus angle must be between 0 and 89 degrees"


def invalid_rule(rig, request):
    assert rig.gen.set_paint_rules((PaintRule("rock", height_min=5.0, height_max=1.0),))
    return lambda: rig.gen.set_preview("autopaint", True), "Rule 1: Height min is above Height max"


def apply_without_preview(rig, request):
    return lambda: rig.gen.apply("erosion"), gc.NO_PREVIEW


def apply_in_stroke(rig, request):
    show(rig, "autopaint")
    rig.doc.begin_stroke("Raise")

    def act():
        try:
            return rig.gen.apply("autopaint")
        finally:
            rig.doc.history.cancel_stroke()
    return act, gc.STROKE


def apply_stale(rig, request):
    """A redelivery moves the revision without this controller hearing: the
    shown preview is no longer current, and Apply says so."""
    show(rig, "erosion")
    redeliver_change(rig, "erosion")
    return lambda: rig.gen.apply("erosion"), gc.STALE


def apply_twice(rig, request):
    show(rig, "erosion")
    assert rig.gen.apply("erosion")
    return lambda: rig.gen.apply("erosion"), gc.NO_PREVIEW


REFUSALS = {"read-only map": read_only, "space map": space, "polygon scope without a polygon": no_polygon,
            "no rules": no_rules, "unknown texture": unknown_texture, "locked slot": locked_slot,
            "invalid parameter": invalid_parameter, "invalid rule": invalid_rule,
            "Apply with no preview": apply_without_preview, "Apply while a stroke is open": apply_in_stroke,
            "Apply a stale preview": apply_stale, "Apply twice": apply_twice}


@pytest.mark.parametrize("row", list(REFUSALS))
def test_refusals_change_nothing(rig, request, row):
    act, text = REFUSALS[row](rig, request)
    doc = rig.window.document
    state = doc_state(doc) if isinstance(doc, MapDocument) and doc.heights is not None else None
    count = len(errors(rig))
    assert act() is False
    assert any(text in message for message in errors(rig)[count:]), errors(rig)[count:]
    if state is not None:
        assert doc_state(doc) == state
    assert own(rig) == []


# --- Cancel and progress (Review Focus 3) ---------------------------------------------------

def test_cancel_is_quick_and_clean(make_window, app, monkeypatch, tmp_path):
    """Cancel costs at most 16 ms of GUI CPU and the worker stops at its next
    step (at most one step after the cancel, counted, not timed: a wall
    bound flakes under ``-n 4``; ``test_generator_cancel_latency`` is the
    native wall gate); nothing is shown and the late delivery is dropped."""
    rig = open_rig(make_window, app, "legacy", monkeypatch, generator_map(tmp_path, n=129))
    gen = rig.gen
    assert gen.set_erosion_params(dataclasses.replace(erosion.default_for(erosion.HYDRAULIC), iterations=2000))
    before = doc_state(rig.doc)
    costs = []
    for _ in range(5):
        job = start(rig, "erosion")
        progress = gen._progress["erosion"]
        results = []
        worker = threading.Thread(target=lambda: results.append(job[1]()), daemon=True)
        worker.start()
        deadline = time.monotonic() + 5.0
        while progress.done < 2 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert progress.done >= 2 and worker.is_alive()
        began = time.thread_time()
        assert gen.cancel("erosion")
        costs.append(time.thread_time() - began)
        steps = progress.done                           # a step past this one saw the cancel
        worker.join(30.0)                               # bounded: a bug cannot hang the suite
        assert not worker.is_alive()
        assert progress.done <= steps + 1, f"the worker ran {progress.done - steps} steps after Cancel"
        assert Jobs.deliver(job, results[0]) is False   # the late delivery is dropped
        assert gen.preview("erosion") is None and not gen.preview_on("erosion")
        assert doc_state(rig.doc) == before
    assert statistics.median(costs) <= 0.016, costs
    assert ("info", "Erosion cancelled") in rig.statuses


@pytest.mark.parametrize("kind", KINDS)
def test_progress_polls_while_running(rig, kind):
    gen = rig.gen
    seen = []
    gen.progress_changed.connect(lambda *args: seen.append(args))
    job = start(rig, kind)
    progress = gen._progress[kind]
    assert gen._progress_timer.isActive() and gen._progress_timer.interval() == gc.PROGRESS_MS
    progress.step()
    progress.step()                                     # the worker's count
    gen._poll_progress()
    assert seen[-1] == (kind, 2, progress.total)
    seen.clear()
    assert Jobs.deliver(job)
    assert seen == [(kind, 0, 0)] and not gen._progress_timer.isActive()
    gen._poll_progress()
    assert seen == [(kind, 0, 0)]                       # idle: emitted once


def test_inputs_are_built_once(rig, monkeypatch):
    gen = rig.gen
    calls = []
    real = gen._inputs

    def counted(kind):
        calls.append(kind)
        return real(kind)
    monkeypatch.setattr(gen, "_inputs", counted)
    for kind in KINDS:
        calls.clear()
        job = start(rig, kind)
        assert kind in calls                            # the launch
        calls.clear()
        assert Jobs.deliver(job)
        assert kind in calls                            # the delivery check
        calls.clear()
        nudge(rig, kind, 3)
        assert kind in calls                            # the invalidation
        assert fire(rig.window, kind)
        assert Jobs.deliver(rig.jobs.take(kind))
        calls.clear()
        assert gen.apply(kind)
        assert kind in calls                            # Apply's check
    root = Path(generators.__file__).parent
    owners = sorted(path.relative_to(root).as_posix() for path in root.rglob("*.py")
                    if re.search(r"\bJobInputs\(", path.read_text(encoding="utf-8")))
    assert owners == ["generators.py"]


def test_editor_and_agent_callers_use_job_input_factory(
        rig: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    from tededit.agent import AgentContext
    from tededit.agent.tools_paint import compute_auto_paint
    from tededit.agent.tools_terrain import compute_erode
    from tededit import headless
    from tededit.scatter import Filters

    calls: list[generators.JobInputs] = []
    original_factory: Callable[..., generators.JobInputs] = generators.make_job_inputs

    def counted(document: MapDocument, kind: str, scope: str,
                polygon: tuple[tuple[float, float], ...] | None,
                filters: Filters, params: object) -> generators.JobInputs:
        inputs: generators.JobInputs = original_factory(document, kind, scope, polygon, filters, params)
        calls.append(inputs)
        return inputs

    monkeypatch.setattr(generators, "make_job_inputs", counted)
    context: AgentContext = AgentContext(rig.doc, None, headless.provider_for(rig.doc, None))
    editor_inputs: list[generators.JobInputs] = [rig.gen._inputs(kind) for kind in KINDS]
    erosion_preview: generators.ErosionPreview = compute_erode(context, {"preset": "light", "iterations": 1})
    paint_preview: generators.PaintPreview = compute_auto_paint(context, {"rules": [{"texture": "sand"}]})
    expected: list[generators.JobInputs] = [*editor_inputs, erosion_preview.inputs, paint_preview.inputs]
    assert len(calls) == len(expected)
    assert all(actual is wanted for actual, wanted in zip(calls, expected))
    assert all(inputs.document() is rig.doc and inputs.revision == rig.doc.revision for inputs in calls)


def spy(monkeypatch, controller, name, reached):
    real = getattr(controller, name)

    def called(*args, **kwargs):
        reached.add((controller.id, name))
        return real(*args, **kwargs)
    monkeypatch.setattr(controller, name, called)


def test_no_catalogue_term(rig, monkeypatch):
    """Neither job reads the game or the catalogue (design call): a game
    switch and a catalogue change leave a shown preview shown. The real
    paths run: set_game_folder calls the game_changed of the controllers
    that read the game (this one has none), _refresh_templates the
    catalogue_changed of those that read the catalogue."""
    shown = {kind: show(rig, kind) for kind in KINDS}
    hub, reached = rig.hub, set()
    expected = {(hub.overlays, "game_changed"), (hub.transfer, "game_changed"), (hub.backdrop, "game_changed"),
                (hub.overlays, "catalogue_changed"), (hub.objects, "catalogue_changed")}
    for controller, name in expected:
        spy(monkeypatch, controller, name, reached)
    assert not hasattr(rig.gen, "game_changed") and not hasattr(rig.gen, "catalogue_changed")
    rig.window.set_game_folder(None)
    rig.app.processEvents()
    rig.window._refresh_templates()
    rig.app.processEvents()
    assert reached == {(controller.id, name) for controller, name in expected}
    for kind in KINDS:
        assert rig.gen.preview(kind) is shown[kind]


# --- parameters and rule sets ----------------------------------------------------------------

def test_erosion_params_persist_strictly(make_window, app, monkeypatch):
    reports = []
    real = gc.GeneratorController.report

    def report(self, level, text):
        reports.append((level, text))
        return real(self, level, text)
    monkeypatch.setattr(gc.GeneratorController, "report", report)
    window = make_window()
    params = dataclasses.replace(erosion.default_for(erosion.HYDRAULIC), iterations=321, rain=2.5,
                                 update_passability=True)
    assert window.controllers.generators.set_erosion_params(params)
    assert json.loads(window.settings.value(gc.SETTINGS_KEY)) == dataclasses.asdict(params)
    assert make_window().controllers.generators.erosion_params() == params
    assert reports == []
    for text in ("{not json", json.dumps({**dataclasses.asdict(params), "talus": 95.0}),
                 json.dumps({**dataclasses.asdict(params), "extra": 1}), json.dumps([1, 2])):
        window.settings.setValue(gc.SETTINGS_KEY, text)
        reports.clear()
        fresh = make_window()
        app.processEvents()
        assert fresh.controllers.generators.erosion_params() == erosion.DEFAULTS
        assert reports == [("warning", gc.UNREADABLE_SETTINGS)], text


def test_rule_set_commands(rig):
    """Review Focus 4: save (named through ``prompts``), load and delete
    through the controller; the loaded rules are the stored ones (their
    unknown keys survive a re-save); a read-only library changes nothing."""
    gen, prompts = rig.gen, rig.hub.prompts
    path = paint_rules.path_of()
    gen.load_library()
    assert gen.rule_sets().names() == ()
    rules = (PaintRule("rock", slope_min=25.0, extra=(("future", '"kept"'),)), PaintRule("sand", blend=40.0))
    assert gen.set_paint_rules(rules) and gen.set_paint_seed(42)
    prompts.answers = ["Hills"]
    assert gen.save_rule_set()
    assert gen.rule_sets().names() == ("Hills",)
    assert gen.set_paint_rules(()) and gen.set_paint_seed(1)
    assert gen.load_rule_set("hills")
    stored = gen.rule_sets().get("Hills")
    assert gen.paint_rules() == rules and gen.paint_seed() == 42
    assert all(a is b for a, b in zip(gen.paint_rules(), stored.rules))
    assert gen.save_rule_set()                          # the default name is the loaded set's
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [s["name"] for s in data["rule_sets"]] == ["Hills"]
    assert data["rule_sets"][0]["rules"][0]["future"] == "kept"
    prompts.answers = ["Cancel"]
    assert not gen.delete_rule_set("Hills") and gen.rule_sets().names() == ("Hills",)
    prompts.answers = ["Delete"]
    assert gen.delete_rule_set("Hills") and gen.rule_sets().names() == ()
    # A library that cannot be read is read-only, with its reason, and never rewritten.
    path.write_text("{not json", encoding="utf-8")
    gen.load_library()
    reason = gen.rule_sets().reason
    assert not gen.rule_sets().writable and reason
    count = len(errors(rig))
    prompts.answers = ["Hills"]
    assert not gen.save_rule_set() and not gen.delete_rule_set("Hills")
    assert path.read_text(encoding="utf-8") == "{not json"
    assert any(reason in text for text in errors(rig)[count:])
    assert gen.set_paint_rules(RULES)
    show(rig, "autopaint")                              # never blocks Preview or Apply
    assert gen.apply("autopaint")


def test_refusal_changed_only_when_the_reason_moves(rig):
    """The controller owns what moves Preview's availability: with Preview
    off, a stroke's stamps leave the reason unchanged and emit nothing; a
    change that moves it emits once per kind it moves."""
    heard = []
    rig.gen.refusal_changed.connect(heard.append)
    rig.gen.prime_refusals()                            # as an opening window does
    calls = []
    real = rig.gen.refusal
    rig.gen.refusal = lambda kind: calls.append(kind) or real(kind)
    notified = []

    def note(doc):
        notified.append(doc.history.stroke is None)
    rig.doc.callbacks.append(note)
    try:
        raise_at(rig)
        assert rig.doc.history.labels and heard == []
        # One refusal per notification outside the stroke (the stamps' wait
        # for its close; auto-paint hears only the map's own notifications
        # here; erosion also hears the height family's changed).
        assert False in notified and True in notified
        assert calls.count("autopaint") == notified.count(True)
        assert rig.gen.set_scope("erosion", POLYGON_SCOPE["erosion"])
        assert heard == ["erosion"]
        raise_at(rig, 300.0, 300.0)
        assert heard == ["erosion"] and own(rig) == []
    finally:
        del rig.gen.refusal


# --- final review fixes ------------------------------------------------------------------

def nothing_shown(rig, kind, state):
    """Preview on with nothing shown: a job running, a failed one, or the
    debounce waiting after an invalidation."""
    gen = rig.gen
    job = start(rig, kind)
    if state == "failed":
        assert Jobs.deliver(job, RuntimeError("broken on purpose")) is False
        assert gen.state(kind) == "failed"
    elif state == "waiting":
        nudge(rig, kind, 1)
        assert gen._timers[kind].isActive()
    assert gen.preview_on(kind) and all(gen.preview(k) is None for k in KINDS)
    return job


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("state", ["running", "failed", "waiting"])
def test_esc_with_nothing_shown_does_nothing(rig, kind, state):
    """Final review (controller ruling): Esc acts only while a preview is
    shown. With nothing shown it returns False (the key goes on to its
    other behaviours) and Preview, the job and the debounce are kept."""
    gen = rig.gen
    job = nothing_shown(rig, kind, state)
    assert gen.escape() is False
    assert gen.preview_on(kind) and gen.state(kind) == {"waiting": "idle"}.get(state, state)
    if state == "running":
        assert Jobs.deliver(job) and gen.preview(kind) is not None     # the job was kept
    elif state == "waiting":
        assert fire(rig.window, kind) and own(rig) == [f"generators.{kind}"]


@pytest.mark.parametrize("kind", KINDS)
def test_failure_reason_has_one_owner(rig, kind):
    """Final review (Minor 3): the last failure's reason is kept while the
    state is "failed" and cleared by an invalidation and by every end; the
    status line still reports it once per (text, inputs)."""
    gen = rig.gen
    broken = RuntimeError("broken on purpose")
    assert gen.failure(kind) == ""
    assert Jobs.deliver(start(rig, kind), broken) is False
    assert gen.state(kind) == "failed" and gen.failure(kind) == kernel.error_message(broken)
    assert len(failures(rig, kind)) == 1
    nudge(rig, kind, 1)                                 # an invalidation: the failure was for other inputs
    assert gen.state(kind) == "idle" and gen.failure(kind) == ""
    assert fire(rig.window, kind)
    assert Jobs.deliver(rig.jobs.take(kind), broken) is False
    assert gen.failure(kind) == kernel.error_message(broken) and len(failures(rig, kind)) == 2
    assert gen.cancel(kind)
    assert gen.state(kind) == "idle" and gen.failure(kind) == ""
    # A refused start keeps its reason too.
    assert gen.set_scope(kind, POLYGON_SCOPE[kind])
    polygon(rig, kind)
    assert gen.set_preview(kind, True)
    rig.jobs.take(kind)
    assert rig.hub.session_controller.set("tool", "Raise")         # the polygon goes
    assert fire(rig.window, kind)
    assert gen.state(kind) == "failed" and gen.failure(kind) == gc.NO_POLYGON[kind]
    assert gen.set_preview(kind, False) and gen.failure(kind) == ""


def counted_refusals(monkeypatch, gen):
    calls = []
    real = gen.refusal

    def counted(kind):
        calls.append(kind)
        return real(kind)
    monkeypatch.setattr(gen, "refusal", counted)
    return calls


def test_no_refusal_check_inside_a_stroke(rig, monkeypatch):
    """Final review (Minor 6): a stroke's stamps run no refusal check; the
    checks they held back run once the stroke closes."""
    gen = rig.gen
    show(rig, "erosion")                                # Preview on: the checks are not skipped for that
    calls = counted_refusals(monkeypatch, gen)
    revision = rig.doc.revision
    press(rig, 200.0, 420.0)
    assert rig.doc.history.stroke is not None and rig.doc.revision > revision
    assert calls == []
    release(rig, 200.0, 420.0)
    assert set(calls) == set(KINDS)


def test_a_stroke_that_changes_nothing_still_rechecks(rig, monkeypatch):
    """History notifies at every close, a stroke that sent no closing change
    included: a check held back inside it runs then."""
    gen = rig.gen
    assert gen.set_preview("erosion", True)
    calls = counted_refusals(monkeypatch, gen)
    rig.doc.begin_stroke("Nothing")
    assert gen.set_paint_seed(9)                        # a trigger inside the open stroke
    assert calls == [] and gen._unchecked == {"autopaint"}
    rig.doc.end_stroke()
    assert calls == ["autopaint"] and gen._unchecked == set()


CLOSES = {"end": lambda doc: doc.end_stroke(), "cancel": lambda doc: doc.history.cancel_stroke(),
          "abandon": lambda doc: doc.history.abandon_stroke()}


@pytest.mark.parametrize("close", list(CLOSES))
def test_a_reader_primed_inside_a_stroke_is_checked_at_its_close(rig, monkeypatch, close):
    """M10 residual minor: a window opening inside an open stroke marks the
    forgotten reasons unchecked, so the stroke's close checks them (and no
    later trigger has to), however the stroke closes."""
    gen = rig.gen
    assert gen.receivers(SIGNAL("refusal_changed(QString)")) == 0
    raise_at(rig)                                       # no reader: the reasons are forgotten
    assert all(gen._reasons[kind] is None for kind in KINDS)
    heard = []
    gen.refusal_changed.connect(heard.append)
    calls = counted_refusals(monkeypatch, gen)
    rig.doc.begin_stroke("Open")
    gen.prime_refusals()                                # as an opening window does
    assert calls == [] and gen._unchecked == set(KINDS)
    CLOSES[close](rig.doc)
    assert rig.doc.history.stroke is None
    assert set(calls) == set(KINDS) and gen._unchecked == set()     # a cancel's restore may refresh again
    assert all(gen._reasons[kind] == gen.refusal(kind) for kind in KINDS)


def test_no_refusal_check_without_a_reader(rig, monkeypatch):
    """Final review (Minor 6): with no window open and every Preview off,
    an Undo runs no refusal check (it can parse the map); a window opened
    afterwards shows the current reason, and follows the next change."""
    gen = rig.gen
    assert gen.receivers(SIGNAL("refusal_changed(QString)")) == 0
    assert rig.doc.set_field("terrain.layer_lock", {"slot": 1}, 1)       # "rock" is locked
    calls = counted_refusals(monkeypatch, gen)
    rig.window.undo()                                   # the lock goes
    rig.window.redo()                                   # the lock is back
    assert calls == []
    from tededit.ui.generator_windows import AutoPaintWindow
    window = AutoPaintWindow(gen, rig.window)
    try:
        assert window.reason.text() == "Rule 1: slot 1 (rock) is locked"
        rig.window.undo()
        assert window.reason.text() == "" and "autopaint" in calls
    finally:
        window.release()
        window.deleteLater()


def rename_slot(doc, slot, name):
    """The slot names as a Layer materials commit leaves them, then its
    notification (``set_field`` refuses here: the synthetic layer table has
    no 0x13 normal mini)."""
    names = list(doc.layer_names)
    names[slot] = name
    doc.layer_names = tuple(names)
    doc._notify()


def test_slot_names_change_tells_the_windows(rig):
    """Final review (Minor 4): a Layer materials change of the slot names
    emits state_changed("autopaint") even when the refusal stays the same."""
    gen = rig.gen
    heard, moved = [], []
    gen.state_changed.connect(heard.append)
    gen.refusal_changed.connect(moved.append)
    gen.prime_refusals()                                # as an opening window does
    before = gen.refusal("autopaint")
    rename_slot(rig.doc, 3, "ice")                      # "snow": no rule names it
    assert rig.doc.layer_names[3] == "ice"
    assert gen.refusal("autopaint") == before and "autopaint" not in moved
    assert "autopaint" in heard
    heard.clear()
    raise_at(rig)                                       # the names are unchanged
    assert "autopaint" not in heard


def test_unchanged_images_are_not_set_again(rig, monkeypatch):
    """Final review (Minor 8): a push sets a kind's 2D image only when it is
    not the one the map holds."""
    gen, view = rig.gen, rig.window.view
    for kind in KINDS:
        show(rig, kind)
    calls = []
    real = view.set_tint_image

    def counted(key, image):
        calls.append(key)
        return real(key, image)
    monkeypatch.setattr(view, "set_tint_image", counted)
    rig.window._push_generators()
    assert calls == []
    assert gen.set_preview("erosion", False)            # preview_changed pushes: one image changed
    assert calls == ["erosion"] and "erosion" not in view._tint_images
    assert view._tint_images["autopaint"] is gen.image("autopaint")
