"""synthesize parses its input at most once and its output once (2026-10-19).

Placing objects re-parsed the whole map four times per synthesize call
(input, input again in kernel_gate, staged bytes in kernel_gate, staged
bytes again in registry_gate); TED-Edit placed objects one call at a time,
so a four-object commit on a 6 MB land map took about 16 s. The goldens
below were captured from the pre-change implementation (kernel the reference revision):
every scenario must keep its exact staged bytes and results, or its refusal
type, class and message.

Regenerate (only after an intended behaviour change) with
``py -3.12 tools/tests/test_ted_populate_parse_reuse.py`` and EAW_INSTALL set.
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
from eaw_formats import (  # noqa: E402
    meg_format, ted_format, ted_objects, ted_populate, ted_templates, ted_terrain,
)
from eaw_formats.crc import eaw_crc32  # noqa: E402
from ted_fixtures import (  # noqa: E402
    height_grid, land_map, modern_object_record, raw_root_c3, space_map,
)
from test_ted_populate import (  # noqa: E402
    BASE_RECORD, BUILD, EVIDENCE, INDEX, KUAT_SPACE, SPACE_INDEX, SPACE_RECORD,
    TEAM_INDEX, UTAPAU_LAND, _team_map,
)

MARKER = "TEAM_00_BASE_POSITION_MARKER"
DEFENDERS = "DEFENDING FORCES POSITION"  # a pinned team-assignable class


def _job(type_name="PROP_X", x=10.0, y=20.0, z=5.0, rotate=(0.0, 0.0, 90.0)):
    return ted_populate.ResolvedPlacement(
        type_name=type_name, x=x, y=y, z=z, rotate=rotate)


def _land_template(name, team_entry=False):
    record = modern_object_record(
        0, eaw_crc32(name), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    return ted_templates.Template(type_name=name, kind="land",
                                  record_bytes=record, team_entry=team_entry)


LAND_EXTRA = ted_templates.TemplateIndex(editor_build=BUILD, templates={
    "PROP_X": INDEX.templates["PROP_X"],
    MARKER: _land_template(MARKER),
    DEFENDERS: _land_template(DEFENDERS, team_entry=True),
})


def _in_map_index(data, name, kind, team_entry=False):
    """A template minted from one of the map's own records (the in-map
    duplicate path), renamed so its type CRC matches ``name``."""
    tree = ted_format.parse(data)
    records = tree.find_all(ted_populate.OBJECT_LIST_PATH)[0].body.children
    record = records[len(records) // 2]
    span = record.src_span
    normalized = ted_templates.normalize_record(
        data[span.offset:span.offset + span.length])
    wrapper, parsed = ted_templates.parse_record(normalized)
    for m in ted_templates.record_minis(parsed):
        if m.mini_id == 0x01:
            m.payload = struct.pack("<I", eaw_crc32(name))
    record_bytes = wrapper.to_bytes(use_cache=False)[24:]
    return ted_templates.TemplateIndex(editor_build=BUILD, templates={
        name: ted_templates.Template(type_name=name, kind=kind,
                                     record_bytes=record_bytes,
                                     team_entry=team_entry)})


# --- map sources ------------------------------------------------------------

FIXTURES = {
    "land_one": lambda: land_map(BASE_RECORD),
    "land_empty": lambda: land_map(),
    "land_grid": lambda: land_map(
        BASE_RECORD, grid=height_grid(4, 4, list(range(0, 4096, 256)))),
    "land_team": lambda: _team_map(BASE_RECORD),
    "utapau": lambda: UTAPAU_LAND,
    "land_marker_m": lambda: land_map(BASE_RECORD, modern_object_record(
        5, eaw_crc32("MARKER_M"), (8.0, 8.0, 0.0), (0.0, 0.0, 0.0))),
    "space_one": lambda: space_map(SPACE_RECORD),
    "space_c3": lambda: space_map(
        SPACE_RECORD, modern_object_record(
            3, eaw_crc32("TEAM_00_BASE_POSITION_MARKER"), (12.0, 34.0, 0.0),
            (0.0, 0.0, 0.0)),
        root_c3=raw_root_c3(struct.pack("<I2f", 1, 12.0, 34.0))),
    "kuat_space": lambda: KUAT_SPACE,
}

_REAL = {
    "corellia": ("GameData", "_MP_LAND_CORELLIA.TED"),
    "muunilinst": ("corruption", "_LAND_PLANET_MUUNILINST_01.TED"),
    "space_kuat": ("corruption", "_SPACE_PLANET_KUAT_01.TED"),
}
_REAL_CACHE = {}


def _real_map(name):
    if name not in _REAL_CACHE:
        root = os.environ.get("EAW_INSTALL")
        if not root or not Path(root).exists():
            pytest.skip("set EAW_INSTALL to run the real-map goldens")
        game, entry = _REAL[name]
        data = None
        # Last archive wins: patch megs override maps.meg.
        for archive in ("maps.meg", "patch.meg", "patch2.meg"):
            matches = [p for p in (Path(root) / game / "Data").iterdir()
                       if p.name.lower() == archive]
            if not matches:
                continue
            meg = meg_format.parse(matches[0].read_bytes())
            for e in meg.entries:
                if e.name.upper().endswith("\\" + entry):
                    data = meg.read(e)
        if data is None:
            pytest.skip(f"{entry} not found under {Path(root) / game}")
        _REAL_CACHE[name] = data
    return _REAL_CACHE[name]


def _source(name):
    return FIXTURES[name]() if name in FIXTURES else _real_map(name)


# --- job builders (deterministic from the before image) ---------------------

def _positions(data, count):
    roster = [o for o in ted_objects.objects_roster(ted_format.parse(data))
              if o.position is not None]
    step = max(1, len(roster) // count)
    return [o.position for o in roster[::step][:count]]


def _jobs(name, count, *, z="terrain", dx=3.0, dy=-2.0):
    def build(data):
        return [_job(name, x=p[0] + dx, y=p[1] + dy,
                     z=z if z != "same" else p[2], rotate=(0.0, 0.0, 30.0 * i))
                for i, p in enumerate(_positions(data, count))]
    return build


def _line(name, count, start, end, z):
    def build(data):
        return [_job(name, x=start[0] + (end[0] - start[0]) * i / (count - 1),
                     y=start[1] + (end[1] - start[1]) * i / (count - 1),
                     z=z, rotate=(0.0, 0.0, 15.0)) for i in range(count)]
    return build


def _fixed(*jobs):
    return lambda data: list(jobs)


def _real_line(name, count, z="terrain"):
    def build(data):
        a, b = _positions(data, 2)
        return _line(name, count, a, b, z)(data)
    return build


def _index(index):
    return lambda data: index


def _in_map(name, kind, team_entry=False):
    return lambda data: _in_map_index(data, name, kind, team_entry)


S1 = (("ted_templates", "S1_SPACE_TEMPLATES_VERIFIED", True),)
TT_OFF = (("ted_populate", "TEAM_TABLE_REGENERATION_VERIFIED", False),)
FIRST_OFF = (("ted_populate", "FIRST_RECORD_VERIFIED", False),)
E1_OFF = (("ted_terrain", "E1_OBJECT_FRAME_VERIFIED", False),)

# (scenario id, map source, index builder, job builder, patches, kwargs)
SCENARIOS = [
    ("fx_land_single", "land_one", _index(INDEX), _fixed(_job()), (), {}),
    ("fx_land_multi", "land_one", _index(INDEX), _fixed(
        _job("PROP_ROCK_A", x=1.0), _job("PROP_ROCK_B", x=2.0),
        _job("PROP_X", x=3.0, rotate=(0.0, 0.0, 0.1))), (), {}),
    ("fx_land_line", "land_one", _index(INDEX),
     _line("PROP_X", 9, (1.0, 2.0), (41.0, 52.5), 0.0), (), {}),
    ("fx_land_terrain", "land_grid", _index(INDEX), _fixed(
        _job(x=10.0, y=10.0, z="terrain"), _job(x=30.0, y=55.0, z="terrain"),
        _job(x=60.0, y=60.0, z="terrain")), (), {}),
    ("fx_land_terrain_outside", "land_grid", _index(INDEX), _fixed(
        _job(x=10.0, y=10.0, z="terrain"), _job(x=95.0, y=0.0, z="terrain")),
     (), {}),
    ("fx_land_terrain_e1_off", "land_one", _index(INDEX),
     _fixed(_job(z="terrain")), E1_OFF, {}),
    ("fx_land_team_flag_on", "land_team", _index(TEAM_INDEX), _fixed(
        _job("MARKER_M", x=40.0, y=20.0, z=0.0), _job("PROP_X", x=1.0, y=1.0, z=0.0),
        _job("MARKER_M", x=80.0, y=0.0, z=0.0)), (), {}),
    ("fx_land_team_flag_off", "land_team", _index(TEAM_INDEX), _fixed(
        _job("MARKER_M", x=40.0, y=20.0, z=0.0), _job("PROP_X", x=1.0, y=1.0, z=0.0),
        _job("MARKER_M", x=80.0, y=0.0, z=0.0)), TT_OFF, {}),
    ("fx_land_team_create_table", "land_one", _index(LAND_EXTRA), _fixed(
        _job(DEFENDERS, x=4.0, y=8.0, z=0.0)), (), {}),
    ("fx_land_team_create_flag_off", "land_one", _index(LAND_EXTRA), _fixed(
        _job(DEFENDERS, x=4.0, y=8.0, z=0.0)), TT_OFF, {}),
    ("fx_land_base_marker", "land_one", _index(LAND_EXTRA), _fixed(
        _job(MARKER, x=12.0, y=34.0, z=0.0), _job("PROP_X")), (), {}),
    ("fx_utapau_pads", "utapau", _index(LAND_EXTRA), _fixed(
        _job(DEFENDERS, x=20.0, y=20.0, z=0.0), _job("PROP_X", z=0.0)), (), {}),
    ("fx_land_empty_first", "land_empty", _index(INDEX),
     _fixed(_job(), _job(x=1.0)), (), {}),
    ("fx_land_empty_unverified", "land_empty", _index(INDEX),
     _fixed(_job()), FIRST_OFF, {}),
    ("fx_land_empty_unverified_dry", "land_empty", _index(INDEX),
     _fixed(_job()), FIRST_OFF, {"dry_run": True}),
    ("fx_land_nothing", "land_one", _index(INDEX), _fixed(), (), {}),
    ("fx_land_in_map", "land_one", _in_map("COPY_A", "land"),
     _fixed(_job("COPY_A", x=7.0), _job("COPY_A", x=8.0)), (), {}),
    ("fx_land_kind_assert", "land_one", _index(INDEX), _fixed(_job()), (),
     {"kind_assert": "space"}),
    ("fx_refuse_template_kind", "land_one", _index(SPACE_INDEX),
     _fixed(_job("ASTEROID_A")), (), {}),
    ("fx_refuse_no_template", "land_one", _index(INDEX),
     _fixed(_job(), _job("PROP_MISSING")), (), {}),
    ("fx_refuse_non_f32", "land_one", _index(INDEX),
     _fixed(_job(x=1e39)), (), {}),
    ("fx_space_single", "space_one", _index(SPACE_INDEX),
     _fixed(_job("ASTEROID_A", x=100.0, y=-200.0, z=-100.0)), S1, {}),
    ("fx_space_c3_preserved", "space_c3", _index(SPACE_INDEX),
     _fixed(_job("ASTEROID_A", x=100.0, y=-200.0, z=-100.0)), S1, {}),
    ("fx_space_out_of_bounds", "space_one", _index(SPACE_INDEX),
     _fixed(_job("ASTEROID_A", x=1.0, y=1.0, z=0.0),
            _job("ASTEROID_A", x=9000.0, y=0.0, z=0.0)), S1, {}),
    ("fx_space_terrain", "space_one", _index(SPACE_INDEX),
     _fixed(_job("ASTEROID_A", z="terrain")), S1, {}),
    ("fx_space_team_flag_on", "kuat_space", _index(SPACE_INDEX), _fixed(
        _job("MARKER_S", x=2500.0, y=-5000.0, z=0.0),
        _job("ASTEROID_A", x=1000.0, y=1000.0, z=-100.0)), S1, {}),
    ("fx_space_team_flag_off", "kuat_space", _index(SPACE_INDEX), _fixed(
        _job("MARKER_S", x=2500.0, y=-5000.0, z=0.0),
        _job("ASTEROID_A", x=1000.0, y=1000.0, z=-100.0)), S1 + TT_OFF, {}),
    ("fx_space_empty_jobs", "kuat_space", _index(SPACE_INDEX), _fixed(),
     S1, {}),
    ("real_corellia_single", "corellia", _in_map("COPY_A", "land"),
     _jobs("COPY_A", 1), (), {}),
    ("real_corellia_four", "corellia", _in_map("COPY_A", "land"),
     _jobs("COPY_A", 4), (), {}),
    ("real_corellia_line", "corellia", _in_map("COPY_A", "land"),
     _real_line("COPY_A", 12), (), {}),
    ("real_corellia_numeric_z", "corellia", _in_map("COPY_A", "land"),
     _jobs("COPY_A", 3, z="same"), (), {}),
    ("real_corellia_team", "corellia", _in_map(DEFENDERS, "land", True),
     _jobs(DEFENDERS, 2), (), {}),
    ("real_corellia_team_flag_off", "corellia", _in_map(DEFENDERS, "land", True),
     _jobs(DEFENDERS, 2), TT_OFF, {}),
    ("real_corellia_marker", "corellia", _in_map(MARKER, "land"),
     _jobs(MARKER, 1), (), {}),
    ("real_corellia_outside", "corellia", _in_map("COPY_A", "land"),
     _fixed(_job("COPY_A", x=1e6, y=1e6, z="terrain")), (), {}),
    ("real_muunilinst_four", "muunilinst", _in_map("COPY_A", "land"),
     _jobs("COPY_A", 4), (), {}),
    ("real_space_single", "space_kuat", _in_map("COPY_S", "space"),
     _jobs("COPY_S", 1, z="same"), S1, {}),
    ("real_space_three", "space_kuat", _in_map("COPY_S", "space"),
     _jobs("COPY_S", 3, z="same"), S1, {}),
    ("real_space_team", "space_kuat", _in_map(DEFENDERS, "space", True),
     _jobs(DEFENDERS, 2, z="same"), S1, {}),
    ("real_space_out_of_bounds", "space_kuat", _in_map("COPY_S", "space"),
     _fixed(_job("COPY_S", x=1e5, y=0.0, z=0.0)), S1, {}),
]

_MODULES = {"ted_templates": ted_templates, "ted_populate": ted_populate,
            "ted_terrain": ted_terrain}


def _patch(monkeypatch, patches):
    for module, name, value in patches:
        monkeypatch.setattr(_MODULES[module], name, value)


def _describe(result):
    expected = (None if result.expected_table is None else
                hashlib.sha256(b"".join(
                    struct.pack("<I", k) + v
                    for k, v in sorted(result.expected_table.items()))).hexdigest())
    return (f"applied {hashlib.sha256(result.staged_bytes).hexdigest()} "
            f"{result.placed!r} {result.prior_count} {result.prior_team_count} "
            f"{result.table_created} {result.team_entries} {expected}")


def _outcome(before, jobs, index, kwargs, **extra):
    """Canonical text of one synthesize call: staged digest and results, or
    the refusal type, class and message plus the receipt fields a gate
    refusal carries."""
    try:
        result = ted_populate.synthesize(before, jobs, index,
                                         evidence=EVIDENCE, **kwargs, **extra)
    except Exception as exc:  # noqa: BLE001 -- the refusal is the outcome
        return (f"refused {type(exc).__name__} "
                f"{getattr(exc, 'error_class', None)}: {exc} "
                f"{getattr(exc, 'placed', None)!r} "
                f"{getattr(exc, 'table_created', None)} "
                f"{getattr(exc, 'team_entries', None)}")
    return _describe(result)


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


class _ParseRecorder:
    """Count every whole-map structural parse (ted_format._parse), ignoring
    the template wrappers parse_record builds, and keep the trees."""

    def __init__(self, monkeypatch):
        self.calls = []
        original = ted_format._parse

        def recording(data, grammar):
            tree = original(data, grammar)
            if not (tree.roots and tree.roots[0].type_id == 0x01
                    and len(tree.roots) == 1 and not tree.tail
                    and bytes(data[8:16]) == struct.pack(
                        "<II", 0x102, (len(data) - 16) | 0x80000000)):
                self.calls.append((bytes(data), tree))
            return tree

        monkeypatch.setattr(ted_format, "_parse", recording)


GOLDENS = {
    'fx_land_single': 'f7b9375ca160e5a8965ca00558bc8dbb',  # applied
    'fx_land_multi': 'a90db6499e4d6104fff03c705f7b0f51',  # applied
    'fx_land_line': 'c05fd71cebdf3558db4dc09766a765ab',  # applied
    'fx_land_terrain': '6aa76e9bab001bcf16f75dc790e5aef8',  # applied
    'fx_land_terrain_outside': 'b4bce50c15594fcd33ddcec3bae8f41a',  # refused
    'fx_land_terrain_e1_off': '85e45d67d7ac0ed6997c97a04f3dd3c3',  # refused
    'fx_land_team_flag_on': '8675b9a1994cad1389e1ab97a02e4cef',  # applied
    'fx_land_team_flag_off': '3d0e2ffd05e9176991422911a0b13903',  # applied
    'fx_land_team_create_table': '0076c476b6d722da2ff649ff7158be34',  # applied
    'fx_land_team_create_flag_off': '3abb2e2da026d1c2c91d1ab0e174da5a',  # applied
    'fx_land_base_marker': 'bfdb5d7d9e7f84bcfd518e613f5a1c75',  # applied
    'fx_utapau_pads': 'e1b1fcb6cd97645ce8aabca5e5237a54',  # applied
    'fx_land_empty_first': 'a5faf38496ee6797915084dd74d700b2',  # applied
    'fx_land_empty_unverified': 'b72016775d706264fd60a9d3a6166bf0',  # refused
    'fx_land_empty_unverified_dry': 'ade95791a4ae851626f43a135642fcac',  # applied
    'fx_land_nothing': 'dc1bd05b7bbb0c820dd6149432e64186',  # applied
    'fx_land_in_map': '9aafc5c675d294ab55d6ecc4b54f06f5',  # applied
    'fx_land_kind_assert': '1e665ecdaf7f83df55bf8811e8a579e5',  # refused
    'fx_refuse_template_kind': 'e6d093bc40b0ed93aee32355c66c9ab8',  # refused
    'fx_refuse_no_template': 'f6454d965d9ef52d8f71f163e92a5e93',  # refused
    'fx_refuse_non_f32': '304e4dddb157780b9c04190c7556d2db',  # refused
    'fx_space_single': 'be05eacd8dc13d0fa5c3f06fd4bc1b51',  # applied
    'fx_space_c3_preserved': 'cec5fdb22e360f9cbdbf437918fc2084',  # applied
    'fx_space_out_of_bounds': '0f7f8d42a5d17040026f83ac1285c093',  # refused
    'fx_space_terrain': 'e49ad0fbd5223a9cf1d40879581e27bd',  # refused
    'fx_space_team_flag_on': '6642cc53812224edabe950f1c25ae334',  # applied
    'fx_space_team_flag_off': 'cc0061b42f19e0310e6661803442be20',  # applied
    'fx_space_empty_jobs': '8f61f5f42d92ebe7e22f1670e7f9f601',  # applied
    'real_corellia_single': 'e52a95218ba07e1fb69bf961ab249852',  # applied
    'real_corellia_four': '9f5db6c2919495644232287357609992',  # applied
    'real_corellia_line': '2551dc5013fa1341aaf6657355287e0f',  # applied
    'real_corellia_numeric_z': 'b891e64de2be987a0ff95e4287ae8842',  # applied
    'real_corellia_team': '97efea77f8943ffc2200b879a9cdac47',  # applied
    'real_corellia_team_flag_off': '70df3f437fdd4dcd8ac641881ea2e8d5',  # applied
    'real_corellia_marker': '78a2e0d2194fec6feb995044fa00d8eb',  # applied
    'real_corellia_outside': '44d4f936f2f480855d36ac97fd83324b',  # refused
    'real_muunilinst_four': 'aeb13c9dbb726ddb8feaf78e35da3555',  # applied
    'real_space_single': '9622117e267e608ad35e6843fb8f7f32',  # applied
    'real_space_three': 'c4958637d9e98607cb1966e4e27e54b6',  # applied
    'real_space_team': 'da199b0013b65ec0ffcbc58b508b59ad',  # applied
    'real_space_out_of_bounds': '542b7078404578ea5854a3580a390496',  # refused
}


@pytest.mark.parametrize("scenario,source,index,build,patches,kwargs",
                         SCENARIOS, ids=[s[0] for s in SCENARIOS])
def test_outcome_matches_pre_change_golden(scenario, source, index, build,
                                           patches, kwargs, monkeypatch):
    before = _source(source)
    _patch(monkeypatch, patches)
    text = _outcome(before, build(before), index(before), kwargs)
    assert _digest(text) == GOLDENS[scenario], text


@pytest.mark.parametrize("scenario,source,index,build,patches,kwargs",
                         SCENARIOS, ids=[s[0] for s in SCENARIOS])
def test_input_and_output_are_each_parsed_once(scenario, source, index, build,
                                               patches, kwargs, monkeypatch):
    before = _source(source)
    jobs, idx = build(before), index(before)
    _patch(monkeypatch, patches)
    recorder = _ParseRecorder(monkeypatch)
    try:
        result = ted_populate.synthesize(before, jobs, idx, evidence=EVIDENCE,
                                         **kwargs)
    except Exception:  # noqa: BLE001 -- a refusal stops partway
        parsed = [data for data, _ in recorder.calls]
        assert parsed[:1] == [before] and len(parsed) <= 2
        return
    calls = recorder.calls
    assert [data for data, _ in calls] == [before, result.staged_bytes]
    # Both gates read the one fresh parse of the staged bytes, which the
    # result hands back for callers to reuse read-only.
    assert result.staged_tree is calls[1][1]
    monkeypatch.undo()
    assert result.staged_tree == ted_format.parse(result.staged_bytes)


@pytest.mark.parametrize("scenario,source,index,build,patches,kwargs",
                         SCENARIOS, ids=[s[0] for s in SCENARIOS])
def test_a_supplied_tree_is_not_reparsed_or_mutated(scenario, source, index,
                                                    build, patches, kwargs,
                                                    monkeypatch):
    """A caller that already holds a parse of map_bytes passes it as
    ``tree``: synthesize derives on a copy-on-write view of it, leaves it
    exactly as parsed, and reaches the same golden outcome."""
    before = _source(source)
    jobs, idx = build(before), index(before)
    tree = ted_format.parse(before)
    _patch(monkeypatch, patches)
    recorder = _ParseRecorder(monkeypatch)
    text = _outcome(before, jobs, idx, kwargs, tree=tree)
    assert _digest(text) == GOLDENS[scenario], text
    parsed = [data for data, _ in recorder.calls]
    if text.startswith("applied"):
        # Only the staged bytes (equal to the input when nothing is placed).
        assert len(parsed) == 1
        assert hashlib.sha256(parsed[0]).hexdigest() == text.split()[1]
    else:
        assert before not in parsed and len(parsed) <= 1
    monkeypatch.undo()
    assert tree == ted_format.parse(before)
    assert tree.to_bytes() == before


def test_successive_calls_can_chain_the_staged_tree():
    """TED-Edit places one object per call; feeding each result's
    staged_tree into the next call equals parsing the bytes afresh."""
    before = _source("land_team")
    chained, fresh = before, before
    tree = None
    for job in (_job("MARKER_M", x=40.0, y=20.0, z=0.0),
                _job("PROP_X", x=1.0, y=1.0, z=0.0),
                _job("MARKER_M", x=80.0, y=0.0, z=0.0)):
        result = ted_populate.synthesize(chained, [job], TEAM_INDEX,
                                         evidence=EVIDENCE, tree=tree)
        chained, tree = result.staged_bytes, result.staged_tree
        fresh = ted_populate.synthesize(fresh, [job], TEAM_INDEX,
                                        evidence=EVIDENCE).staged_bytes
    assert chained == fresh


def _one_at_a_time(data, jobs, indexes):
    tree, placed = None, []
    for job, index in zip(jobs, indexes):
        result = ted_populate.synthesize(data, [job], index, evidence=EVIDENCE,
                                         tree=tree)
        data, tree = result.staged_bytes, result.staged_tree
        placed.extend(result.placed)
    return data, tuple(placed)


def _merged(indexes):
    templates = {}
    for index in indexes:
        templates.update(index.templates)
    return ted_templates.TemplateIndex(editor_build=BUILD, templates=templates)


def _single(name, template):
    return ted_templates.TemplateIndex(editor_build=BUILD, templates={name: template})


BATCHES = [
    ("land_team", [_job("MARKER_M", x=40.0, y=20.0, z=0.0),
                   _job("PROP_X", x=1.0, y=1.0, z=0.0),
                   _job("MARKER_M", x=80.0, y=0.0, z=0.0)], [TEAM_INDEX] * 3),
    # Paste: one single-template index per job, a team class among them.
    ("land_team", [_job("PROP_X", x=1.0, y=1.0, z=0.0),
                   _job(DEFENDERS, x=4.0, y=8.0, z=0.0),
                   _job(MARKER, x=12.0, y=34.0, z=0.0)],
     [_single("PROP_X", INDEX.templates["PROP_X"]),
      _single(DEFENDERS, LAND_EXTRA.templates[DEFENDERS]),
      _single(MARKER, LAND_EXTRA.templates[MARKER])]),
    # An index declaring a team class nothing places yet.
    ("land_one", [_job("PROP_X", x=1.0, y=1.0, z=0.0),
                  _job("PROP_X", x=2.0, y=1.0, z=0.0)],
     [LAND_EXTRA, _single("PROP_X", INDEX.templates["PROP_X"])]),
    # A resident record of a class only the second job's index declares:
    # the first one-object call leaves it unowned, the second owns it.
    ("land_marker_m", [_job("PROP_X", x=1.0, y=1.0, z=0.0),
                       _job("MARKER_M", x=40.0, y=20.0, z=0.0)],
     [_single("PROP_X", INDEX.templates["PROP_X"]), TEAM_INDEX]),
    ("land_empty", [_job(), _job(x=1.0)], [INDEX] * 2),
    ("land_grid", [_job(x=10.0, y=10.0, z="terrain"),
                   _job(x=30.0, y=55.0, z="terrain")], [INDEX] * 2),
    ("kuat_space", [_job("MARKER_S", x=2500.0, y=-5000.0, z=0.0),
                    _job("ASTEROID_A", x=1000.0, y=1000.0, z=-100.0)],
     [SPACE_INDEX] * 2),
]


@pytest.mark.parametrize("source,jobs,indexes", BATCHES)
def test_one_call_equals_one_object_calls_when_table_classes_have_records(
        source, jobs, indexes, monkeypatch):
    _patch(monkeypatch, S1)
    data = _source(source)
    assert ted_populate.table_classes_have_records(ted_format.parse(data))
    batch = ted_populate.synthesize(data, jobs, _merged(indexes),
                                    evidence=EVIDENCE)
    assert _one_at_a_time(data, jobs, indexes) == (batch.staged_bytes,
                                                   batch.placed)


def test_a_table_class_without_records_is_not_batch_safe():
    """An entry whose class no record carries: the first one-object call's
    rebuild drops it, so a later call may place that class with a template
    declaring no team entry, while one batched call refuses the
    contradiction. table_classes_have_records reports the map unsafe."""
    from ted_fixtures import team_entry
    orphan = "ORPHAN_T"
    data = land_map(BASE_RECORD, team_entries=(
        team_entry(1, key=111),
        team_entry(99, key=eaw_crc32(orphan))))
    index = ted_templates.TemplateIndex(editor_build=BUILD, templates={
        "PROP_X": INDEX.templates["PROP_X"], orphan: _land_template(orphan)})
    jobs = [_job("PROP_X", z=0.0), _job(orphan, x=2.0, z=0.0)]
    assert not ted_populate.table_classes_have_records(ted_format.parse(data))
    _one_at_a_time(data, jobs, [index] * 2)
    with pytest.raises(ted_populate.PopulateRefusal) as excinfo:
        ted_populate.synthesize(data, jobs, index, evidence=EVIDENCE)
    assert excinfo.value.error_class == "placement-bookkeeping-unverified"


def test_table_classes_have_records_is_false_when_the_table_is_unreadable():
    from ted_fixtures import chunk
    data = land_map(BASE_RECORD) + chunk(0x02, b"\x00\x01")
    data2 = _team_map(BASE_RECORD)
    tree = ted_format.parse(data2)
    tree.roots.append(ted_format.parse(chunk(0x02, b"")).roots[0])
    assert ted_populate.table_classes_have_records(ted_format.parse(data2))
    assert not ted_populate.table_classes_have_records(tree)  # two roots
    assert not ted_populate.table_classes_have_records(ted_format.parse(data))


@pytest.mark.timing
def test_per_object_cost_drops_when_a_batch_shares_one_call():
    """Real-map timing (EAW_INSTALL): synthesis now parses only its staged
    bytes, so the remaining per-call work is whole-map bookkeeping (the
    roster, team-table and height-grid reads, one encode). A batch pays it
    once: eight objects in one call cost well under half as much per
    object as one object per call. Measured 2026-10-19 on Corellia
    (4122 objects): 0.69 s per single call, 0.27 s per object at four.
    Before this change the input was parsed twice and the output twice per
    call: 3.9 s per single call, 1.1 s per object at four."""
    import time
    before = _real_map("corellia")
    index = _in_map_index(before, "COPY_A", "land")
    jobs = _jobs("COPY_A", 8)(before)
    tree = ted_format.parse(before)

    def best(run):
        times = []
        for _ in range(2):
            start = time.perf_counter()
            run()
            times.append(time.perf_counter() - start)
        return min(times)

    single = best(lambda: ted_populate.synthesize(
        before, jobs[:1], index, evidence=EVIDENCE, tree=tree))
    batch = best(lambda: ted_populate.synthesize(
        before, jobs, index, evidence=EVIDENCE, tree=tree))
    assert batch / len(jobs) < 0.5 * single, (single, batch)


def test_kernel_and_registry_gates_still_parse_bytes_standalone():
    result = ted_populate.synthesize(_source("land_one"), [_job()], INDEX,
                                     evidence=EVIDENCE)
    after = ted_populate.kernel_gate(_source("land_one"), result.staged_bytes)
    assert after == ted_format.parse(result.staged_bytes)
    ted_populate.registry_gate(result.staged_bytes, result.placed,
                               result.prior_count, owner_crcs=frozenset())
    ted_populate.registry_gate(after, result.placed, result.prior_count,
                               owner_crcs=frozenset())


if __name__ == "__main__":
    class _Skip(Exception):
        pass

    class _Patcher:
        def setattr(self, module, name, value):
            self.undo.append((module, name, getattr(module, name)))
            setattr(module, name, value)

    pytest.skip = lambda reason: (_ for _ in ()).throw(_Skip(reason))
    for scenario, source, index, build, patches, kwargs in SCENARIOS:
        try:
            before = _source(source)
        except _Skip as exc:
            print(f"    # {scenario}: skipped ({exc})")
            continue
        patcher = _Patcher()
        patcher.undo = []
        _patch(patcher, patches)
        try:
            text = _outcome(before, build(before), index(before), kwargs)
        finally:
            for module, name, value in reversed(patcher.undo):
                setattr(module, name, value)
        print(f"    {scenario!r}: {_digest(text)!r},  # {text[:90]}")
