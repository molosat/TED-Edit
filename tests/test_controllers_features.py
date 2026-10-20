"""Decals, Tracks and AI Zones controllers: gates, record loading, explicit apply."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

pytest.importorskip("PySide6")

from tededit import features
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.controllers.features import BUTTONS
from tededit.session import Session
from test_features import feature_map, settings_map  # noqa: F401
from test_ui_editor import app, window  # noqa: F401


@pytest.fixture
def feature_hub(app, feature_map):
    doc, raw = feature_map
    hub = Controllers(Session(), prompts=Prompts())
    hub.session.set_document("map", doc)
    for family in ("decals", "tracks", "zones"):
        hub.by_id(family).configure_model(doc.to_model(), editable_land=doc.editable)
    return hub, doc, raw


def test_command_gates_follow_kernel_capabilities(feature_hub):
    hub, doc, _ = feature_hub
    for family, buttons in BUTTONS.items():
        assert hub.by_id(family).record == 0
        for label, command in buttons.items():
            state = hub.registry.state(f"{family}.{command}")
            if command in ("finish_track", "cancel_track"):
                assert not state.enabled, command
                continue
            if command in ("apply_river_passability", "generate", "reset_connections", "auto_connect",
                           "remove_hint", "replace_hint", "set_hint_value", "move_point", "delete_point",
                           "set_point", "set_width"):
                continue  # extra selection rules; covered by the UI suites
            gate = features.capability(family, doc.kind, command)
            assert state.enabled == gate.enabled, command
            if not gate.enabled:
                assert state.tooltip == gate.reason


def test_record_values_load_and_explicit_apply(feature_hub):
    hub, doc, raw = feature_hub
    zones = hub.zones
    assert zones.get("name") == (doc.zones[0].name or "")
    assert zones.get("counts") == f"{len(doc.zones[0].cells)} / {doc.zones[0].hint_count}"
    zones.set("name", "Renamed")
    assert doc.preview_bytes == raw  # nothing applies until the command runs
    enabled = hub.registry.state("zones.set").enabled
    result = hub.registry.run("zones.set")
    if enabled:
        assert doc.zones[0].name == "Renamed" and doc.can_undo
    else:
        assert result is None and doc.preview_bytes == raw
    zones.select_record(-1)
    assert zones.get("name") == "" and zones.get("token") == features.HINT_TOKENS[0]
    assert not hub.registry.state("zones.delete").enabled


def test_pending_track_gates_finish_and_cancel(feature_hub):
    hub, doc, _ = feature_hub
    tracks = hub.tracks
    assert not hub.registry.state("tracks.cancel_track").enabled
    tracks.pending.active = True
    tracks.pending.points.extend([(40.0, 60.0), (60.0, 80.0)])
    tracks.refresh()
    assert hub.registry.state("tracks.cancel_track").enabled
    assert not hub.registry.state("tracks.finish_track").enabled
    assert hub.registry.state("tracks.finish_track").tooltip in (
        "Place at least three points", features.capability("tracks", doc.kind, "new_track").reason)
    tracks.pending.points.append((80.0, 100.0))
    assert hub.registry.state("tracks.finish_track").enabled == \
        features.capability("tracks", doc.kind, "new_track").enabled
    hub.registry.run("tracks.cancel_track")
    # Phase 4 (§3.2): Cancel discards the controller's pending points; views redraw from it.
    assert not tracks.pending.active and not tracks.pending.points


def test_zone_mode_clears_when_its_gate_closes(feature_hub):
    hub, doc, _ = feature_hub
    zones = hub.zones
    if not features.capability("zones", doc.kind, "paint_cells").enabled:
        assert hub.registry.run("zones.paint_cells") is None and zones.get("zone_mode") == ""
        return
    hub.registry.run("zones.paint_cells")
    assert zones.get("zone_mode") == "paint_cells"
    zones.select_record(-1)
    assert zones.get("zone_mode") == ""


def test_features_dock_is_a_view_of_the_controllers(window, feature_map):
    doc, _ = feature_map
    window.show_document(doc)
    dock, zones = window.features_dock, window.controllers.zones
    assert window.view.pending_track is window.controllers.tracks.pending
    dock.controls["zones"]["name"].setText("Typed")
    assert zones.get("name") == "Typed"
    zones.set("cell_radius", 3)
    assert dock.controls["zones"]["cell_radius"].value() == 3 and window.view.zone_radius == 3
    dock.editable_land = False
    assert not zones.editable_land
    dock.select("zones", 0)
    assert dock.selectors["zones"].currentIndex() == zones.record == 0
