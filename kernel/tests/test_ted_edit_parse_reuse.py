"""apply_edits parses its input once and its output once (2026-10-17).

A batched object move used to re-parse the whole map six times; on a 5 MB
land map that froze TED-Edit for seconds per drag. The goldens below were
captured from the pre-change implementation (kernel the reference revision): every scenario
must keep its exact output bytes, results, or refusal type and message.

Regenerate (only after an intended behaviour change) with
``py -3.12 tools/tests/test_ted_edit_parse_reuse.py`` and EAW_INSTALL set.
"""
import hashlib
import os
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ted_fixtures  # noqa: E402
from eaw_formats import meg_format, ted_edit, ted_format, ted_objects  # noqa: E402
from eaw_formats import ted_family_edit as families  # noqa: E402
from eaw_formats.ted_edit import (  # noqa: E402
    DeleteObject, MoveObject, RotateObject, SetField,
)
from ted_fixtures import chunk, mini, object_record, team_entry  # noqa: E402


# --- map sources ------------------------------------------------------------

def _land_three():
    return ted_fixtures.land_map(
        object_record(1001, 0xAA, (10.0, 20.0, 0.0), (0.0, 0.0, 0.0)),
        object_record(1002, 0xBB, (30.0, 40.0, 5.0), (0.0, 0.0, 45.0)),
        object_record(1003, 0xCC, (50.0, 60.0, 0.0), (0.0, 0.0, 0.0)),
        team_entries=(team_entry(1001), team_entry(1003, key=2)))


def _land_one():
    return ted_fixtures.land_map(
        object_record(1001, 0xAA, (10.0, 20.0, 0.0), (0.0, 0.0, 0.0)),
        team_entries=(team_entry(1001),))


def _land_panel_fields():
    return ted_fixtures.land_map(
        object_record(1001, 0xAA, (10.0, 20.0, 0.0), (0.0, 0.0, 0.0),
                      panel_fields={}),
        object_record(1002, 0xBB, (30.0, 40.0, 5.0), (0.0, 0.0, 45.0),
                      panel_fields={"owner": 2}),
        team_entries=(team_entry(1002),))


def _space_three():
    return ted_fixtures.space_map(
        object_record(67669, 0xAA, (-271.0, -259.0, 0.0), (0.0, 0.0, 0.0)),
        object_record(40328, 0xBB, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        object_record(2763, 0xCC, (100.0, 200.0, -141.0), (0.0, 0.0, 0.0)),
        dims=(13000.0, 13000.0))


def _family_image():
    from test_ted_edit_families import image
    return chunk(0, mini(8, "Original".encode("utf-16le") + b"\0\0")) + image()


def _markers(*, seeded=True):
    """Base-position markers; seeded maps already carry the c:3 root."""
    from test_ted_base_positions import marker
    data = ted_fixtures.land_map(
        marker(1, 0, 10.0, 20.0), marker(2, 0, 30.0, 40.0),
        marker(3, 1, 50.0, 60.0), team_entries=(team_entry(1),))
    if not seeded:
        return data
    from eaw_formats import ted_base_positions
    ted = ted_format.parse(data)
    ted_base_positions.apply(ted)
    return ted.to_bytes()


def _fog():
    from test_ted_edit import _fog_map
    return _fog_map()


def _bump():
    from test_ted_layer_bump_companion import _map
    return _map()


def _zones():
    from test_ted_edit_families import pass30_image
    return pass30_image()


def _autoconnect():
    from test_ted_zone_autoconnect import autoconnect_image
    return autoconnect_image()


def _truncated():
    return struct.pack("<II", 1, 64) + b"\x00" * 8


def _decal_expected(raw):
    from test_ted_edit_families import decal_expected
    return decal_expected(raw)


FIXTURES = {
    "land_three": _land_three,
    "land_one": _land_one,
    "land_panel": _land_panel_fields,
    "space_three": _space_three,
    "wind": lambda: ted_fixtures.wind_env_map(heading=10.0),
    "families": _family_image,
    "truncated": _truncated,
    "markers": _markers,
    "markers_unseeded": lambda: _markers(seeded=False),
    "fog": _fog,
    "bump": _bump,
    "zones": _zones,
    "autoconnect": _autoconnect,
}

_REAL = {
    "corellia": ("GameData", "_MP_LAND_CORELLIA.TED"),
    "muunilinst": ("corruption", "_LAND_PLANET_MUUNILINST_01.TED"),
    "space_kuat": ("corruption", "_SPACE_PLANET_KUAT_01.TED"),
}


def _install_root():
    root = os.environ.get("EAW_INSTALL")
    return Path(root) if root else None


_REAL_CACHE = {}


def _real_map(name):
    if name not in _REAL_CACHE:
        root = _install_root()
        if root is None or not root.exists():
            pytest.skip("set EAW_INSTALL to run the real-map goldens")
        game, entry = _REAL[name]
        data = None
        # Last archive wins: patch megs override maps.meg.
        for archive in ("maps.meg", "patch.meg", "patch2.meg"):
            matches = [p for p in (root / game / "Data").iterdir()
                       if p.name.lower() == archive]
            if not matches:
                continue
            meg = meg_format.parse(matches[0].read_bytes())
            for e in meg.entries:
                if e.name.upper().endswith("\\" + entry):
                    data = meg.read(e)
        if data is None:
            pytest.skip(f"{entry} not found under {root / game}")
        _REAL_CACHE[name] = data
    return _REAL_CACHE[name]


def _source(name):
    return FIXTURES[name]() if name in FIXTURES else _real_map(name)


# --- op builders (deterministic from the before image) ----------------------

def _roster(data):
    return [o for o in ted_objects.objects_roster(ted_format.parse(data))
            if o.position is not None and o.rotation is not None]


def _spread(objects, count):
    step = max(1, len(objects) // count)
    return objects[::step][:count]


def _moves(count):
    def build(data):
        return [MoveObject(o.objectid, to=(o.position[0] + 5.0,
                                           o.position[1] - 3.0, o.position[2]))
                for o in _spread(_roster(data), count)]
    return build


def _relative(data):
    first, second, third = _spread(_roster(data), 3)
    return [MoveObject(first.objectid, by=(-12.5, 7.0, 0.0)),
            RotateObject(second.objectid, by=(0.0, 0.0, 90.0)),
            MoveObject(third.objectid, by=(0.0, 0.0, 2.0))]


def _satisfied(data):
    o = _roster(data)[0]
    return [MoveObject(o.objectid, to=o.position)]


def _delete_teamed(data):
    roster = _roster(data)
    teamed = [o for o in roster if o.has_team_entry] or roster
    return [DeleteObject(teamed[0].objectid)]


def _delete_and_move(data):
    # Move the record before the deleted one: occurrence paths after a
    # deletion shift, which readback refuses (pinned by fx_land_delete_*).
    roster = _roster(data)
    deleted = ([o for o in roster[1:] if o.has_team_entry] or roster[1:])[0]
    return [DeleteObject(deleted.objectid),
            MoveObject(roster[0].objectid, to=(1.0, 2.0, 3.0))]


def _delete_then_move_later(data):
    roster = _roster(data)
    return [DeleteObject(roster[0].objectid),
            MoveObject(roster[-1].objectid, to=(1.0, 2.0, 3.0))]


def _delete_all(data):
    return [DeleteObject(o.objectid) for o in _roster(data)]


def _panel(data):
    o = _roster(data)[1]
    return [SetField("object.owner", {"objectid": o.objectid}, 1),
            MoveObject(o.objectid, to=(o.position[0], o.position[1] + 1.0,
                                       o.position[2]))]


def _env(data):
    return [SetField("env.wind_heading", {"env": 0}, 33.0),
            SetField("env.wind_size", {"env": 0}, 640.0)]


def _fog(data):
    return [SetField("env.fog_start", {"env": 0}, 90.0),
            SetField("env.sun_intensity", {"env": 0}, 0.5)]


def _name(data):
    return [SetField("map.name", None, "Parse Once")]


def _layer_color(data):
    return [SetField("terrain.layer_color", {"slot": 0}, "PARSEONCE.TGA")]


def _first_decal(data):
    expected = _decal_expected(data)
    return [ted_edit.SetDecal(0, expected, "position", (11.0, 22.0, 0.0)),
            ted_edit.SetDecal(0, expected, "angle", 0.5)]


def _add_decal(data):
    return [ted_edit.AddDecal((100.0, 200.0, 0.0), picker=(3, 2))]


def _family_mix(data):
    o = _roster(data)[0]
    return [ted_edit.AddDecal((100.0, 200.0, 0.0)),
            SetField("map.name", None, "Parse Once"),
            MoveObject(o.objectid, to=(o.position[0] + 1.0, o.position[1],
                                       o.position[2]))]


def _family_batch(data):
    expected = _decal_expected(data)
    return [ted_edit.SetDecal(0, expected, "scale", (7, 8)),
            ted_edit.DeleteTrack(0), ted_edit.SetPointWidth(1, 1, 12),
            ted_edit.SetHintValue(7, "Base", 4),
            SetField("map.name", None, "Longer Name"),
            ted_edit.AddDecal((1, 2, 0))]


def _track_width(data):
    return [ted_edit.SetTrackWidth(0, 1, 54)]


def _generate_zones(data):
    return [ted_edit.GenerateZones()]


def _move_first_marker(data):
    return [MoveObject(1, to=(7.0, 8.0, 9.0)), MoveObject(3, to=(1.0, 2.0, 0.0))]


def _delete_first_marker(data):
    return [DeleteObject(1)]


def _fog_controls(data):
    return [SetField("env.fog_enabled", {"env": 0}, 0),
            SetField("env.fog_start", {"env": 0}, 777.0),
            SetField("env.fog_end", {"env": 0}, 4321.0)]


def _bump_catalog(data):
    return [SetField("terrain.layer_color", {"slot": 0}, "grass",
                     texture_catalog=frozenset({"grass_bump"}))]


def _bump_no_catalog(data):
    return [SetField("terrain.layer_color", {"slot": 0}, "grass")]


def _zone_geometry(data):
    return [ted_edit.PaintZoneCells(7, ((3, 3), (4, 2))),
            ted_edit.EraseZoneCells(8, ((2, 2),)),
            ted_edit.ConnectZones(7, 9, 4),
            ted_edit.DisconnectZones(7, 8, 32),
            ted_edit.SetZoneCentre(9, (5.0, 6.0, 7.0))]


def _zone_membership(data):
    return [ted_edit.DeleteZone(8), ted_edit.AddZone((1.25, -2.5, 3.75), name="New")]


def _zone_reset(data):
    return [ted_edit.ResetZoneConnections()]


def _auto_connect(data):
    return [ted_edit.AutoConnectZones()]


def _duplicate_target(data):
    o = _roster(data)[0]
    return [MoveObject(o.objectid, to=(1.0, 1.0, 1.0)),
            MoveObject(o.objectid, to=(2.0, 2.0, 2.0))]


def _missing_object(data):
    return [MoveObject(987654321, to=(1.0, 1.0, 1.0))]


def _move_deleted(data):
    o = _roster(data)[0]
    return [MoveObject(o.objectid, to=(7.0, 8.0, 9.0)), DeleteObject(o.objectid)]


def _to_and_by(data):
    return [MoveObject(1001, to=(1.0, 1.0, 1.0), by=(1.0, 1.0, 1.0))]


def _blind_move(data):
    return [MoveObject(1001, to=(1.0, 1.0, 1.0))]


def _blind_relative(data):
    return [MoveObject(1001, by=(1.0, 1.0, 1.0))]


# (scenario id, map source, kind, op builder)
SCENARIOS = [
    ("fx_land_move_batch", "land_three", "land", _moves(3)),
    ("fx_land_relative", "land_three", "land", _relative),
    ("fx_land_satisfied", "land_three", "land", _satisfied),
    ("fx_land_delete_teamed", "land_three", "land", _delete_teamed),
    ("fx_land_delete_and_move", "land_three", "land", _delete_and_move),
    ("fx_land_delete_last", "land_one", "land", _delete_all),
    ("fx_land_delete_all", "land_three", "land", _delete_all),
    ("fx_land_delete_then_move_later", "land_three", "land", _delete_then_move_later),
    ("fx_land_panel", "land_panel", "land", _panel),
    ("fx_space_move_batch", "space_three", "space", _moves(3)),
    ("fx_space_relative", "space_three", "space", _relative),
    ("fx_wind", "wind", "land", _env),
    ("fx_family_decal", "families", "land", _first_decal),
    ("fx_family_batch", "families", "land", _family_batch),
    ("fx_family_track", "families", "land", _track_width),
    ("fx_family_space_kind", "families", "space", _track_width),
    ("fx_markers_move", "markers", "land", _move_first_marker),
    ("fx_markers_delete", "markers", "land", _delete_first_marker),
    ("fx_markers_delete_all", "markers", "land", _delete_all),
    ("fx_markers_create_root", "markers_unseeded", "land", _move_first_marker),
    ("fx_fog", "fog", "land", _fog_controls),
    ("fx_bump_catalog", "bump", "land", _bump_catalog),
    ("fx_bump_no_catalog", "bump", "land", _bump_no_catalog),
    ("fx_zone_geometry", "zones", "land", _zone_geometry),
    ("fx_zone_membership", "zones", "land", _zone_membership),
    ("fx_zone_reset", "zones", "land", _zone_reset),
    ("fx_zone_autoconnect", "autoconnect", "land", _auto_connect),
    ("fx_zone_generate", "autoconnect", "land", _generate_zones),
    ("fx_refuse_duplicate", "land_three", "land", _duplicate_target),
    ("fx_refuse_missing", "land_three", "land", _missing_object),
    ("fx_refuse_move_deleted", "land_three", "land", _move_deleted),
    ("fx_refuse_to_and_by_unparseable", "truncated", "land", _to_and_by),
    ("fx_refuse_unparseable", "truncated", "land", _blind_move),
    ("fx_refuse_relative_unparseable", "truncated", "land", _blind_relative),
    ("real_corellia_move_batch", "corellia", "land", _moves(3)),
    ("real_corellia_move_spread", "corellia", "land", _moves(12)),
    ("real_corellia_relative", "corellia", "land", _relative),
    ("real_corellia_satisfied", "corellia", "land", _satisfied),
    ("real_corellia_delete_teamed", "corellia", "land", _delete_teamed),
    ("real_corellia_delete_and_move", "corellia", "land", _delete_and_move),
    ("real_corellia_panel", "corellia", "land", _panel),
    ("real_corellia_env", "corellia", "land", _env),
    ("real_corellia_fog", "corellia", "land", _fog),
    ("real_corellia_name", "corellia", "land", _name),
    ("real_corellia_layer_color", "corellia", "land", _layer_color),
    ("real_corellia_add_decal", "corellia", "land", _add_decal),
    ("real_corellia_family_mix", "corellia", "land", _family_mix),
    ("real_corellia_generate_zones", "corellia", "land", _generate_zones),
    ("real_corellia_refuse_duplicate", "corellia", "land", _duplicate_target),
    ("real_muunilinst_move_batch", "muunilinst", "land", _moves(8)),
    ("real_space_move_batch", "space_kuat", "space", _moves(3)),
    ("real_space_relative", "space_kuat", "space", _relative),
]


def _outcome(before, ops, kind):
    """Canonical text of one apply_edits call: output digest and results,
    or the refusal type and message."""
    try:
        after, results = ted_edit.apply_edits(before, ops, kind=kind)
    except Exception as exc:  # noqa: BLE001 -- the refusal is the outcome
        return f"refused {type(exc).__name__}: {exc}"
    return f"applied {hashlib.sha256(after).hexdigest()} {results!r}"


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


class _ParseRecorder:
    """Count every structural parse (ted_format._parse) and keep the trees."""

    def __init__(self, monkeypatch):
        self.calls = []
        original = ted_format._parse

        def recording(data, grammar):
            tree = original(data, grammar)
            self.calls.append((bytes(data), tree))
            return tree

        monkeypatch.setattr(ted_format, "_parse", recording)


GOLDENS = {
    'fx_land_move_batch': '532abb21987ac58677ca1a08c9cb0c64',  # applied
    'fx_land_relative': 'd54ae48004bd8c3a56f498c9ed1122c2',  # applied
    'fx_land_satisfied': 'f9e057978f5cb44e713cfabc2c9087e6',  # applied
    'fx_land_delete_teamed': 'bff3d431798de8fc34846808c6e04181',  # applied
    'fx_land_delete_and_move': '10fb6762fa77f301291c8849d7f52274',  # applied
    'fx_land_delete_last': '23dc9b557a2207be3b6c8692fb846c84',  # applied
    'fx_land_delete_all': '509991f2801730f71d613cf77c2e7a83',  # applied
    'fx_land_delete_then_move_later': '061b9e280deaac4c08283c2c8689be81',  # refused PostconditionFailed
    'fx_land_panel': 'e14a8906a29786b91a1eabfceb2cf840',  # applied
    'fx_space_move_batch': '47be3670aa8279e0ad82149caa2ccac0',  # applied
    'fx_space_relative': '45a6fc8350111389b99950b94a443f3a',  # applied
    'fx_wind': 'cb714169daef92c0c3ea22ebbd5d47ed',  # applied
    'fx_family_decal': 'd33b1b1d0388815d132e8bc1b25e46c3',  # applied
    'fx_family_batch': '6ec1d02ce97204b47c2c8ad87ef735a6',  # applied
    'fx_family_track': '924277f34e8648e4e301c49d267a017b',  # applied
    'fx_family_space_kind': '1805b22f57409185c9aaf18bc4e60cd5',  # refused FieldInapplicable
    'fx_markers_move': '0f0a7b7226ad00255475be45cae8c128',  # applied
    'fx_markers_delete': 'f2b6ed67eb375ad012de130abef964d1',  # applied
    'fx_markers_delete_all': '4530c3e09c18d39ad9cb767c6d0b29e2',  # applied
    'fx_markers_create_root': '0f0a7b7226ad00255475be45cae8c128',  # applied
    'fx_fog': 'a0ad276862788d9e8b1ae602c86a0295',  # applied
    'fx_bump_catalog': '2c9e9ab7e37b92310424b9c88fb843e7',  # applied
    'fx_bump_no_catalog': '045f09ddf2b30facd02adb131a63e1c7',  # applied
    'fx_zone_geometry': '92e7024699b79871cded6e1936da88f7',  # applied
    'fx_zone_membership': '54c1c3099ed07ed13c24155a50b82c46',  # applied
    'fx_zone_reset': 'b0d1964d7c064990779a93c924883f57',  # applied
    'fx_zone_autoconnect': 'b24f6a3b10a63fedab64261c822fd843',  # applied
    'fx_zone_generate': 'add7e07241c9cf8e8076ff8a564cda56',  # applied
    'fx_refuse_duplicate': '1f4582c309863171e0cdea3e1bb55801',  # refused ConflictingOps
    'fx_refuse_missing': '32959503f4dc85ac877cc2b91b7f1dae',  # refused ObjectResolutionError
    'fx_refuse_move_deleted': 'a370cbbe1724395de9fc0e5446b72508',  # refused ConflictingOps
    'fx_refuse_to_and_by_unparseable': 'a1011dd6bc21b589c6f5fb08e3f9a5c6',  # refused ConstraintViolation
    'fx_refuse_unparseable': '3ca89954d3da4d2c641eac364869da96',  # refused TedParseError
    'fx_refuse_relative_unparseable': '3ca89954d3da4d2c641eac364869da96',  # refused TedParseError
    'real_corellia_move_batch': '351a92987886a25d233eb58c81956aa7',  # applied
    'real_corellia_move_spread': '85bf3ee21c71ebf6eaf11154e5c3371d',  # applied
    'real_corellia_relative': '02e4c62137b189b2fbce97def128e468',  # applied
    'real_corellia_satisfied': 'f04f9c17d00582eddfed898b5d6ef062',  # applied
    'real_corellia_delete_teamed': '99cb02c20d64b763072bf6112bd78455',  # applied
    'real_corellia_delete_and_move': '6a9ac320cf5d7da5a2f57bfa65cd54ae',  # applied
    'real_corellia_panel': 'df0a19f1b315f58089b1cf3194c8f38c',  # applied
    'real_corellia_env': '5cb16d22c87d60cf47d9478c6331d7da',  # applied
    'real_corellia_fog': 'b9042052ffd80333c960e03f9b4bf4c0',  # applied
    'real_corellia_name': '500bda0a1fed3c583d42c3e9e1554d73',  # applied
    'real_corellia_layer_color': '1967f0ab49428d79d5b8c18c5c51502f',  # applied
    'real_corellia_add_decal': '1900d853044b653e9c3fc4b0b2e0f19a',  # applied
    'real_corellia_family_mix': '50c36ab794021cc1f4432d259e9fbf0c',  # applied
    'real_corellia_generate_zones': 'aca45fe3ee556eec33c099e48270c60a',  # applied
    'real_corellia_refuse_duplicate': '34801a03f3416479e7a5940fc3468895',  # refused ConflictingOps
    'real_muunilinst_move_batch': '956f5d354bd23f34bbed4aa3a78fb948',  # applied
    'real_space_move_batch': 'aea6d251dead55c6e8c3a986e76a31ca',  # applied
    'real_space_relative': '2050435ec66f9912abb004a7eef3c8d2',  # applied
}


@pytest.mark.parametrize("scenario,source,kind,build", SCENARIOS,
                         ids=[s[0] for s in SCENARIOS])
def test_outcome_matches_pre_change_golden(scenario, source, kind, build):
    before = _source(source)
    ops = build(before)
    text = _outcome(before, ops, kind)
    assert _digest(text) == GOLDENS[scenario], text


@pytest.mark.parametrize("scenario,source,kind,build", SCENARIOS,
                         ids=[s[0] for s in SCENARIOS])
def test_input_and_output_are_each_parsed_once(scenario, source, kind, build,
                                               monkeypatch):
    before = _source(source)
    ops = build(before)
    recorder = _ParseRecorder(monkeypatch)
    try:
        after, _ = ted_edit.apply_edits(before, ops, kind=kind)
    except Exception:  # noqa: BLE001 -- a refusal stops partway
        parsed = [data for data, _ in recorder.calls]
        assert parsed[:1] in ([], [before]) and len(parsed) <= 2
    else:
        assert [data for data, _ in recorder.calls] == [before, after]
    # Copy-on-write derivation: the shared before tree is still exactly the
    # pristine parse that readback verification compares against.
    monkeypatch.undo()
    if recorder.calls:
        before_tree = recorder.calls[0][1]
        assert before_tree == ted_format.parse(before)
        assert before_tree.to_bytes() == before


@pytest.mark.parametrize("scenario,source,kind,build", SCENARIOS,
                         ids=[s[0] for s in SCENARIOS])
def test_stepwise_public_api_agrees(scenario, source, kind, build):
    """plan_ops / derive_script / verify_* still work standalone (each
    parsing for itself) and agree with apply_edits."""
    before = _source(source)
    ops = build(before)
    try:
        after, _ = ted_edit.apply_edits(before, ops, kind=kind)
    except Exception as exc:  # noqa: BLE001
        try:
            requested = [ted_edit._normalize_object_op(before, op, kind)
                         for op in ops]
            remaining, _ = ted_edit.plan_ops(before, requested, kind)
            ted_edit.derive_script(before, remaining)
        except Exception as stepwise:  # noqa: BLE001
            assert (type(stepwise), str(stepwise)) == (type(exc), str(exc))
        else:
            # Planning and derivation passed: the refusal is verification's.
            assert isinstance(exc, ted_edit.PostconditionFailed)
        return
    requested = [ted_edit._normalize_object_op(before, op, kind) for op in ops]
    remaining, _ = ted_edit.plan_ops(before, requested, kind)
    script = ted_edit.derive_script(before, remaining)
    ted_edit.verify_identity(before, after, script)
    ted_edit.verify_readback(before, after, remaining, script)


if __name__ == "__main__":
    class _Skip(Exception):
        pass

    pytest.skip = lambda reason: (_ for _ in ()).throw(_Skip(reason))
    for scenario, source, kind, build in SCENARIOS:
        try:
            before = _source(source)
        except _Skip as exc:
            print(f"    # {scenario}: skipped ({exc})")
            continue
        text = _outcome(before, build(before), kind)
        print(f"    {scenario!r}: {_digest(text)!r},  # {text[:90]}")
