"""Whole-file work budgets for F12 on a synthetic map with many objects."""

from collections.abc import Iterable
from time import perf_counter

import numpy as np
import pytest

from tededit import fields, kernel
from tededit.controllers import Controllers
from tededit.document import MapDocument
from tededit.session import Session
from editing_helpers import app, make_map, fx, make_editable_map, seated_map  # noqa: F401


@pytest.fixture
def populated_land(make_map, tmp_path):
    _, source = make_map(14, 14, lighting=True)
    tree = kernel.import_kernel_module("ted_format").parse(source)
    span = tree.find_all((("c", 1), ("c", 0x100)))[0].src_span
    # Four objects move, four in the brush's bounding square stay unchanged.
    positions = [(2560 + x, 2560 + y, z) for x, y, z in
                 ((0, 0, 0), (10, 0, 75), (0, 10, 20), (-10, 0, 100),
                  (100, 100, 0), (-100, 100, 0), (100, -100, 0), (-100, -100, 0))]
    positions += [(100 + x * 180, 100 + y * 180, 25) for y in range(20) for x in range(20)
                  if abs(100 + x * 180 - 2560) > 200 or abs(100 + y * 180 - 2560) > 200]
    count = 257 * 257
    raw = fx.land_map(
        *(fx.modern_object_record(i + 1, 123, position, (0, 0, 0))
          for i, position in enumerate(positions)),
        grid=fx.height_grid(257, 257, cells=[0] * count,
                            layers=fx.layer_list(fx.retail_like_names())),
        extra_terrain=fx.passability_chunk([1] * count)
        + source[span.offset:span.offset + span.length]
        + fx.chunk(0x7FFF, b"\0" * (4 * 1024 * 1024)))
    return MapDocument.from_bytes(raw, tmp_path / "populated.ted")


@pytest.mark.parametrize("warm_reads", [False, True])
def test_stroke_whole_map_work_budget(populated_land, app, monkeypatch, warm_reads):
    doc = populated_land
    hub = Controllers(Session())
    hub.session.set_document("map", doc)
    hub.configure_tools(doc, kernel.known_passability_codes())
    hub.session_controller.set("tool", "Raise")
    hub.height.set("radius", 100)

    def settings_refresh(document):
        assert document.environment_count() == 1
        assert document.current_environment() == 0
        fields.view(document)

    # Opening the settings dock usually warms these. Also cover a cold first
    # press, which may parse for the read-only view but must never stage a move.
    if warm_reads:
        settings_refresh(doc)
    doc.callbacks.append(settings_refresh)
    fmt = kernel.import_kernel_module("ted_format")
    edit = kernel.import_kernel_module("ted_edit")
    build, stage, apply = fmt._build_node, kernel.stage_object_operations, kernel._apply_object_edits
    counts = dict(parse=0, stage=0, apply=0, moves=0)

    def counted_build(*args, **kwargs):
        if args[6] == (("c", 1),):
            counts["parse"] += 1
        return build(*args, **kwargs)

    def counted_stage(raw, operations):
        counts["stage"] += 1
        counts["moves"] += len(operations)
        return stage(raw, operations)

    def counted_apply(*args, **kwargs):
        counts["apply"] += 1
        return apply(*args, **kwargs)

    monkeypatch.setattr(fmt, "_build_node", counted_build)
    monkeypatch.setattr(kernel, "stage_object_operations", counted_stage)
    monkeypatch.setattr(kernel, "_apply_object_edits", counted_apply)
    before = doc.heights.copy(), doc.objects, doc.preview_bytes
    measured = {}
    for name, operation in (("press", lambda: hub.strokes.begin(128, 128)),
                            ("release", hub.end_stroke)):
        counts.update(parse=0, stage=0, apply=0, moves=0)
        start = perf_counter()
        assert operation()
        measured[name] = dict(counts, ms=round((perf_counter() - start) * 1000, 2))
    print(f"RESEAT warm={warm_reads} bytes={len(before[2])} objects={len(doc.objects)} {measured}")
    after = doc.heights.copy(), doc.objects, doc.preview_bytes
    assert doc.history.labels == ("Raise",)
    assert sum(a.position != b.position for a, b in zip(before[1], after[1])) == 4
    assert doc.undo()
    np.testing.assert_array_equal(doc.heights, before[0])
    assert (doc.objects, doc.preview_bytes) == before[1:]
    assert doc.redo()
    np.testing.assert_array_equal(doc.heights, after[0])
    assert (doc.objects, doc.preview_bytes) == after[1:]
    # A cold settings refresh reads env_count/current_env once each.
    assert measured["press"]["parse"] <= (0 if warm_reads else 3)
    assert measured["press"]["stage"] == measured["press"]["apply"] == 0
    # The batched reseat parses nothing: planning uses the cached parse of
    # its input, and the kernel's local path (RT3) returns the edited tree
    # for the roster, leaving its whole-file read-back to the idle verifier
    # (one parse before RT3, three before perf/object-edits, six before
    # an earlier kernel change).
    assert measured["release"]["parse"] == 0
    assert measured["release"]["stage"] == measured["release"]["apply"] == 1
    assert measured["release"]["moves"] == 4


@pytest.mark.parametrize("repeat", ["steps", "smooth_hold", "build_up_hold"])
def test_objects_preflighted_once_per_stroke(populated_land, app, monkeypatch, repeat):
    from collections import Counter

    doc = populated_land
    hub = Controllers(Session())
    hub.session.set_document("map", doc)
    hub.configure_tools(doc, kernel.known_passability_codes())
    hub.session_controller.set("tool", "Raise")
    hub.height.set("radius", 100)
    hub.height.set("build_up", repeat == "build_up_hold")
    # Give held Smooth actual height work throughout the repeated stamps.
    if repeat == "smooth_hold":
        doc.heights[128, 128] = 4096
    preflight = kernel.preflight_object_moves
    checked = Counter()

    def counted_preflight(view, objectids):
        ids = tuple(objectids)
        checked.update(ids)
        return preflight(view, ids)

    monkeypatch.setattr(kernel, "preflight_object_moves", counted_preflight)
    mode = "smooth" if repeat == "smooth_hold" else "primary"
    assert hub.strokes.begin(128, 128, mode=mode)
    initial = doc.heights.copy()
    first = checked.copy()
    assert len(first) >= 4 and set(first.values()) == {1}
    for _ in range(30):
        if repeat == "steps":
            hub.strokes.step(hub.strokes.position)
        else:
            assert hub.strokes.hold(60) == 0
            assert hub.strokes.hold(40) == 1
    assert not np.array_equal(doc.heights, initial)
    assert checked == first
    assert hub.end_stroke()
    assert not hub.strokes.preflighted_objects
    # A new stroke must check the same objects again.
    assert hub.strokes.begin(128, 128, mode=mode)
    assert checked == Counter({oid: 2 for oid in first})
    hub.end_stroke()
    assert not hub.strokes.preflighted_objects


def test_stroke_preflights_share_one_field_view(populated_land, app, monkeypatch):
    """Stamps that reach new objects preflight them on the stroke's one field
    view: a stroke changes the heights, never the preview bytes the view
    reads. A view rebuilt per stamp re-walked the object table, about 40 ms
    of each such stamp on the 1971-object real map."""
    doc = populated_land
    hub = Controllers(Session())
    hub.session.set_document("map", doc)
    hub.configure_tools(doc, kernel.known_passability_codes())
    hub.session_controller.set("tool", "Raise")
    hub.height.set("radius", 100)
    preflight = kernel.preflight_object_moves
    views: list[object] = []

    def recorded_preflight(view: object, objectids: Iterable[int]) -> None:
        views.append(view)
        return preflight(view, objectids)

    monkeypatch.setattr(kernel, "preflight_object_moves", recorded_preflight)
    lattice_spacing_grid = 9        # populated_land's 180-unit object lattice, in grid units
    assert hub.strokes.begin(128, 128)
    for stamp in range(1, 6):
        hub.strokes.move(128 + stamp * lattice_spacing_grid, 128)
    hub.end_stroke()
    assert len(views) >= 2
    assert all(view is views[0] for view in views)


@pytest.mark.parametrize("refusal", ["oracle", "read_only", "duplicate_id"])
def test_real_kernel_preflight_refuses_before_first_stamp(tmp_path, app, monkeypatch, refusal):
    from dataclasses import replace

    records = [fx.modern_object_record(11, 123, (320, 320, 0), (0, 0, 0))]
    if refusal == "duplicate_id":
        records.append(fx.modern_object_record(11, 123, (20, 20, 0), (0, 0, 0)))
    doc = make_editable_map(tmp_path, np.zeros((33, 33), dtype=np.int16), objects=records)
    edit = kernel.import_kernel_module("ted_edit")
    if refusal == "oracle":
        monkeypatch.setattr(edit, "OBJECT_WRITES_VERIFIED", False)
    elif refusal == "read_only":
        registry = kernel.import_kernel_module("ted_fields").REGISTRY
        monkeypatch.setitem(registry, "object.position", replace(registry["object.position"], access="read-only"))
    hub = Controllers(Session())
    hub.session.set_document("map", doc)
    hub.configure_tools(doc, kernel.known_passability_codes())
    hub.session_controller.set("tool", "Raise")
    reports = []
    hub.height.status.connect(lambda level, text: reports.append((level, text)))
    before = doc.heights.tobytes(), doc.preview_bytes, doc.objects
    assert not hub.strokes.begin(16, 16)
    assert (doc.heights.tobytes(), doc.preview_bytes, doc.objects) == before
    assert doc.history.stroke is None and doc.history.labels == () and not doc.dirty
    assert reports[-1][0] == "error"
    # The kernel writer must reject the same actual record/gate.
    with pytest.raises(edit.TedEditError):
        kernel.stage_object_operations(doc.preview_bytes, [kernel.ObjectOperation("move", 11, (320, 320, 1))])


def test_cancelled_height_delta_does_not_stage_objects(populated_land, app, monkeypatch):
    doc = populated_land
    reference_before: tuple[float, float] = doc.height_reference_range
    hub = Controllers(Session())
    hub.session.set_document("map", doc)
    hub.configure_tools(doc, kernel.known_passability_codes())
    hub.session_controller.set("tool", "Raise")
    before = doc.heights.copy(), doc.objects, doc.preview_bytes

    def unexpected_stage(*_):
        pytest.fail("Unchanged z must never enter the object writer")

    monkeypatch.setattr(kernel, "stage_object_operations", unexpected_stage)
    assert hub.strokes.begin(128, 128)
    hub.strokes.set_modifier(True)
    hub.strokes.step(hub.strokes.position)
    np.testing.assert_array_equal(doc.heights, before[0])
    assert not hub.end_stroke()
    assert doc.height_reference_range == reference_before
    assert (doc.objects, doc.preview_bytes) == before[1:]
    assert doc.history.labels == () and not doc.dirty


@pytest.mark.parametrize("case, calls", [("independent", 1), ("same_target", 2), ("mixed", 2)])
def test_move_batch_preserves_sequential_results(seated_map, monkeypatch, case, calls):
    operations = [kernel.ObjectOperation("move", 11, (320, 320, 25), batch=1)]
    operations.append(kernel.ObjectOperation(
        "rotate" if case == "mixed" else "move", 11 if case == "same_target" else 12,
        (0, 0, 45) if case == "mixed" else (330, 320, 100),
        batch=1 if case == "independent" else 2))
    raw = seated_map.preview_bytes
    expected = raw
    for op in operations:
        expected = kernel.stage_object_operations(expected, [op])
    apply = kernel._apply_object_edits
    applied = []

    def counted_apply(before, tree, edits, kind):
        applied.append(len(edits))
        return apply(before, tree, edits, kind)

    monkeypatch.setattr(kernel, "_apply_object_edits", counted_apply)
    assert kernel.stage_object_operations(raw, operations) == expected
    assert len(applied) == calls and sum(applied) == 2
