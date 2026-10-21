"""The D3D lighting reader honours a live colour preview (I11) only for the
shown environment; water colours have no environment."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest

from tededit import fields
from tededit.d3d.terrain_lighting import _read, current_environment
from tededit.document import MapDocument
from test_settings import settings_map, fx  # noqa: F401

RED = (1., 0., 0.)


def test_override_reads_for_the_shown_environment_only(settings_map):
    doc, _raw = settings_map
    shown = current_environment(doc)
    other = 1 - shown                                   # the fixture has two environments
    stored = {env: fields.read_value(doc, "env.sun_diffuse", {"env": env}) for env in (shown, other)}
    assert _read(doc, "env.sun_diffuse", {"env": shown}, None) == stored[shown]
    doc.colour_overrides["env.sun_diffuse"] = RED
    assert _read(doc, "env.sun_diffuse", {"env": shown}, None) == RED
    assert _read(doc, "env.sun_diffuse", {"env": other}, None) == stored[other]
    assert _read(doc, "env.sun_ambient", {"env": shown}, None) == fields.read_value(doc, "env.sun_ambient", {"env": shown})
    doc.colour_overrides.clear()
    assert _read(doc, "env.sun_diffuse", {"env": shown}, None) == stored[shown]
    assert fields.read_value(doc, "env.sun_diffuse", {"env": shown}) == stored[shown]   # never written


def test_water_override_has_no_environment_and_defaults_stay(settings_map):
    doc, _raw = settings_map
    doc.colour_overrides["terrain.water_color_1"] = RED
    assert _read(doc, "terrain.water_color_1", None, None) == RED
    assert _read(None, "terrain.water_color_1", None, "default") == "default"
    space = MapDocument.from_bytes(fx.space_map(), "space.ted")
    assert _read(space, "env.weather", {"env": 0}, "default") == "default"       # an absent field reads the default
