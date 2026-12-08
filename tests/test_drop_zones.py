"""Reinforcement zones (in-game session 2, E4 and E12): the radius read from
each type's XML (through a marker's target types), the overlay, the
view-only layer and its idle push, and the drawing in 2D and 3D."""
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from tededit import drop_zones, gameplay, space_guides
from tededit.d3d import overlays as ov
from tededit.document import MapDocument
from tededit.overlay_shapes import Polyline, drop_zone_shapes, is_dashed_guide
from tededit.terrain_surface import D3D
from tededit.ui.viewport_input import FeatureOverlays
from editing_helpers import app, fake_3d, make_window  # noqa: F401
from gameplay_helpers import FACTIONS, catalogue, gameplay_map, record, space_gameplay_map
from test_ui_arrival import click_box, idle, open_space
from test_ui_gameplay import show_panel

ZONE_XML = b"""<?xml version="1.0"?>
<GameObjectFiles>
  <Marker Name="Reinforcement_Point"><Behavior>MARKER</Behavior><Reinforcement_Enabling_Radius>250.0</Reinforcement_Enabling_Radius><Capture_Point_Radius>100</Capture_Point_Radius></Marker>
  <Marker Name="Reinforcement_Point_Plus2_Cap"><Variant_Of_Existing_Type>Reinforcement_Point</Variant_Of_Existing_Type></Marker>
  <Marker Name="Reinforcement_Point_Rebel"><Behavior>MARKER</Behavior><Reinforcement_Enabling_Radius>300</Reinforcement_Enabling_Radius></Marker>
  <Marker Name="Team_00_Reinforcement_Point_Plus2_Cap"><Behavior>MARKER</Behavior><Marker_For_Specific_Object_Type>Missing_Type, Reinforcement_Point_Rebel, Reinforcement_Point</Marker_For_Specific_Object_Type></Marker>
  <Marker Name="Team_01_Reinforcement_Point_Plus2_Cap"><Behavior>MARKER</Behavior><Marker_For_Specific_Object_Type>Reinforcement_Point_Plus2_Cap</Marker_For_Specific_Object_Type></Marker>
  <Marker Name="Disabled_Capture_Point"><Variant_Of_Existing_Type>Reinforcement_Point</Variant_Of_Existing_Type><Capture_Point_Radius>0</Capture_Point_Radius></Marker>
  <Marker Name="Disabled_Drop_Point"><Variant_Of_Existing_Type>Reinforcement_Point</Variant_Of_Existing_Type><Reinforcement_Enabling_Radius>0</Reinforcement_Enabling_Radius></Marker>
  <Marker Name="Capture_Only_Point"><Capture_Point_Radius>100</Capture_Point_Radius></Marker>
  <Marker Name="Broken_Point"><Reinforcement_Enabling_Radius>wide</Reinforcement_Enabling_Radius></Marker>
  <Marker Name="Underscore_Point"><Reinforcement_Enabling_Radius>1_000</Reinforcement_Enabling_Radius></Marker>
  <Marker Name="Infinite_Point"><Reinforcement_Enabling_Radius>inf</Reinforcement_Enabling_Radius></Marker>
  <StarBase Name="Skirmish_Rebel_Star_Base_1"><Reinforcement_Prevention_Radius>2000</Reinforcement_Prevention_Radius><Reinforcement_Enabling_Radius>77</Reinforcement_Enabling_Radius><Capture_Point_Radius>100</Capture_Point_Radius></StarBase>
  <SpaceStructure Name="Skirmish_Merchant_Dock"><Reinforcement_Prevention_Radius>800</Reinforcement_Prevention_Radius></SpaceStructure>
  <SpaceStructure Name="Team_01_Space_Station"><Behavior>MARKER</Behavior><Marker_For_Specific_Object_Type>Skirmish_Rebel_Star_Base_1</Marker_For_Specific_Object_Type></SpaceStructure>
  <Props Name="Prop_Rock"><LandBehavior>LAND_OBSTACLE</LandBehavior></Props>
</GameObjectFiles>"""


def zone_catalogue():
    return catalogue(ZONE_XML, FACTIONS)


def test_radius_from_the_type_or_its_marker_targets():
    xml = zone_catalogue()
    assert drop_zones.radius(xml, "Reinforcement_Point", "land") == 250.
    assert drop_zones.radius(xml, "Reinforcement_Point_Plus2_Cap", "land") == 250.     # its variant chain
    # A marker takes the first listed type that has one (an unknown type is passed over).
    assert drop_zones.radius(xml, "Team_00_Reinforcement_Point_Plus2_Cap", "land") == 300.
    assert drop_zones.radius(xml, "Broken_Point", "land") is None                    # never guessed
    # The XML number rule (space_props): no Python-only numerals.
    assert drop_zones.radius(xml, "Underscore_Point", "land") is None
    assert drop_zones.radius(xml, "Infinite_Point", "land") is None
    assert drop_zones.radius(xml, "Prop_Rock", "land") is None
    assert drop_zones.radius(xml, "No_Such_Type", "land") is None
    # Space reads the prevention radius; land the enabling one.
    assert drop_zones.radius(xml, "Skirmish_Rebel_Star_Base_1", "space") == 2000.
    assert drop_zones.radius(xml, "Skirmish_Rebel_Star_Base_1", "land") == 77.
    assert drop_zones.radius(xml, "Skirmish_Merchant_Dock", "space") == 800.
    assert drop_zones.radius(xml, "Team_01_Space_Station", "space") == 2000.
    assert drop_zones.radius(xml, "Reinforcement_Point", "space") is None


def _types(document):
    from gameplay_helpers import provider_for
    provider = provider_for(document, xml=False)
    provider.xml = zone_catalogue()
    return gameplay.TypeTable(provider, document.kind)


def test_land_reinforcement_point_has_drop_and_capture_zones() -> None:
    land: MapDocument = gameplay_map([record(1, "Reinforcement_Point", (100., 200., 0.))])
    zones: tuple[drop_zones.Zone, ...] = drop_zones.zones(land, _types(land))
    kinds: set[tuple[str, float]] = {(zone.kind, zone.radius) for zone in zones}
    assert kinds == {(drop_zones.DROP, 250.0), (drop_zones.CAPTURE, 100.0)}

    overlay: drop_zones.ZoneOverlay = drop_zones.ZoneOverlay(zones)
    shapes: tuple[Polyline, ...] = drop_zone_shapes(overlay, None, D3D)
    drop, capture = shapes
    assert not is_dashed_guide(drop.role) and is_dashed_guide(capture.role)
    assert drop.stroke_argb == capture.stroke_argb
    rows: np.ndarray = ov.feature_overlay_lines(FeatureOverlays(drop_zones=overlay))
    vertices_per_segment = 2
    drop_segments: int = space_guides.CIRCLE_SEGMENTS
    capture_segments: int = drop_segments // ov.CAPTURE_DASH_PERIOD_SEGMENTS
    assert len(rows) == vertices_per_segment * (drop_segments + capture_segments)


def test_team_marker_takes_the_named_type_capture_radius() -> None:
    assert drop_zones.radius(zone_catalogue(), "Team_01_Reinforcement_Point_Plus2_Cap", "land",
                             drop_zones.CAPTURE_TAG) == 100.0
    assert drop_zones.radius(zone_catalogue(), "Disabled_Capture_Point", "land", drop_zones.CAPTURE_TAG) is None


@pytest.mark.parametrize("name", ["Disabled_Drop_Point", "Capture_Only_Point"])
def test_capture_circle_survives_a_missing_or_disabled_drop_radius(name: str) -> None:
    land: MapDocument = gameplay_map([record(1, name, (100.0, 200.0, 0.0))])
    assert drop_zones.zones(land, _types(land)) == (
        drop_zones.Zone(1, name.upper(), 100.0, 200.0, 100.0, drop_zones.CAPTURE),
    )


def test_space_maps_get_no_capture_circles() -> None:
    space: MapDocument = space_gameplay_map([record(1, "Skirmish_Rebel_Star_Base_1", (0., 0., 0.))])
    zones: tuple[drop_zones.Zone, ...] = drop_zones.zones(space, _types(space))
    assert zones and all(zone.kind == drop_zones.NO_ARRIVAL for zone in zones)


def test_zones_of_a_land_and_a_space_map():
    land = gameplay_map([record(1, "Reinforcement_Point", (100., 200., 0.), owner=2),
                         record(2, "Team_00_Reinforcement_Point_Plus2_Cap", (300., 300., 0.)),
                         record(3, "Prop_Rock", (50., 50., 0.)),
                         record(4, "Reinforcement_Point_Rebel", (float("nan"), 0., 0.), owner=0),
                         record(7, "Underscore_Point", (10., 10., 0.))])     # a 1_000 radius: no zone
    found = drop_zones.zones(land, _types(land))
    assert [(z.objectid, z.x, z.y, z.radius, z.kind) for z in found] == [
        (1, 100., 200., 250., "drop"), (1, 100., 200., 100., "capture"),
        (2, 300., 300., 300., "drop"), (2, 300., 300., 100., "capture")]
    space = space_gameplay_map([record(5, "Skirmish_Merchant_Dock", (239., 211., 0.)),
                                record(6, "Team_01_Space_Station", (1500., 1500., 0.))])
    found = drop_zones.overlay(space, _types(space)).zones
    assert [(z.objectid, z.radius, z.kind) for z in found] == [(5, 800., "no-arrival"), (6, 2000., "no-arrival")]
    assert drop_zones.overlay(gameplay_map([record(3, "Prop_Rock", (0., 0., 0.))]), _types(land)) is None
    # Without the game XML nothing is read.
    from gameplay_helpers import provider_for
    assert drop_zones.overlay(land, gameplay.TypeTable(provider_for(land, xml=False), "land")) is None


def test_layer_off_by_default_drawn_when_on(make_window, app):
    window = make_window()
    view = window.controllers.view
    controller = window.controllers.gameplay
    assert view.get("drop_zones_visible") is False and view.setting("drop_zones_visible").default is False
    document = space_gameplay_map([record(5, "Skirmish_Merchant_Dock", (239., 211., 0.)),
                                   record(6, "Team_01_Space_Station", (1500., 1500., 0.))])
    panel = open_space(window, app, document, "legacy", xml=zone_catalogue())
    idle(app)
    assert controller.zones_overlay() is None and window.view._feature_overlays.drop_zones is None
    check = panel.zones_check
    assert check.isVisible() and not check.isChecked() and check.toolTip() == drop_zones.NOTE
    # In-game session 3 (2026-11-03): the Hutt base's radius roughly, other types THEORY, and the own-base
    # observation credited to session 2, pinned independently of NOTE.
    assert ("a Hutt asteroid base's 1000 roughly, about 1000 to 1300, OBSERVED in session 3; other types "
            "THEORY)") in check.toolTip()
    assert check.toolTip().endswith("refuses arrival near enemy stations and neutral structures, not round its "
                                    "own base (session 2); every zone is drawn here")
    click_box(check)
    assert view.get("drop_zones_visible") is True
    idle(app)
    overlay = controller.shown_zones()
    assert overlay is not None and overlay is controller.zones_overlay()
    assert window.view._feature_overlays.drop_zones is overlay
    # 2D: one cached path per kind, built once per overlay.
    window.view.viewport().repaint()
    cached = window.view._zone_paths
    assert cached[0] is overlay and set(cached[1]) == {drop_zones.NO_ARRIVAL}
    window.view.viewport().repaint()
    assert window.view._zone_paths is cached
    # 3D: a 64-segment circle per zone, flat at FEATURE_LIFT on space.
    rows = ov.feature_overlay_lines(window.view._feature_overlays, None)
    segments = space_guides.CIRCLE_SEGMENTS
    assert len(rows) == 2 * 2 * segments
    np.testing.assert_allclose(rows[:, 2], ov.FEATURE_LIFT)
    assert set(rows[:, 3].view(np.uint32).tolist()) == {ov.ZONES["no-arrival"]} == {0xFFE050E0}
    dock = rows[:2 * segments, :2]
    np.testing.assert_allclose(np.hypot(dock[:, 0] - 239., dock[:, 1] - 211.), 800., atol=1e-3)
    # A move follows at the next idle push; the toggle never edits the map.
    revision = window.document.revision
    window.document.move_objects({5: (0., 0.)})
    idle(app)
    moved = controller.shown_zones()
    assert moved is not overlay and (moved.zones[0].x, moved.zones[0].y) == (0., 0.)
    click_box(check)
    idle(app)
    assert controller.shown_zones() is None and window.view._feature_overlays.drop_zones is None
    assert window.view._zone_paths is None
    assert window.document.revision == revision + 1
    # A land map shows its drop and capture rings.
    window.show_document(gameplay_map([record(1, "Reinforcement_Point", (100., 200., 0.), owner=2)], path="land.ted"))
    window.template_provider.xml = zone_catalogue()
    window._refresh_templates()
    view.set("drop_zones_visible", True)
    idle(app)
    panel = show_panel(window, app)
    zones: tuple[drop_zones.Zone, ...] = controller.shown_zones().zones
    assert [(zone.objectid, zone.radius, zone.kind) for zone in zones] == [
        (1, 250., "drop"), (1, 100., "capture"),
    ]
    assert panel.zones_check.isChecked()
