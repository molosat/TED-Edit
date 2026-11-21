"""Generated-zone pure-function, planning, guards and independent replay checks."""
from dataclasses import FrozenInstanceError
from pathlib import Path
import importlib.util
import subprocess
import sys

import pytest

from eaw_formats import ted_edit as edit, ted_hint_zones as hints
from eaw_formats.ted_format import parse
from test_ted_zone_autoconnect import autoconnect_image


def _payload(raw):
    return parse(raw).find_all((("c", 1), ("c", 0x10B)))[0].body.payload


def _generated():
    result = hints.HintZones()
    zone = result.append_zone((20.0, 40.0, 0.0), "Generated", (1, 0, 0, 1), 1, 8)
    zone.paint_cells(((1, 2), (2, 2)))
    return result


def _stub(monkeypatch, *, guards=()):
    from eaw_formats import ted_zone_generate as generator
    monkeypatch.setattr(edit, "ZONE_GENERATE_WRITES_VERIFIED", True)
    calls = []

    def generate(ted, preserve=False, strict=False):
        calls.append((preserve, strict))
        return _generated(), list(guards)

    monkeypatch.setattr(generator, "generate_zones", generate)
    return calls


def test_operation_frozen_and_capability_names_gate():
    op = edit.GenerateZones()
    assert (op.preserve, op.strict) == (False, False)
    with pytest.raises(FrozenInstanceError):
        op.strict = True
    capability = edit.OPERATION_CAPABILITIES["GenerateZones"]
    assert edit.OPERATION_REGISTRY["GenerateZones"] is edit.GenerateZones
    assert capability["verification_flag"] == "ZONE_GENERATE_WRITES_VERIFIED"
    assert capability["path"] == (("c", 1), ("c", 0x10B))


def test_closed_gate_is_atomic(monkeypatch, tmp_path):
    monkeypatch.setattr(edit, "ZONE_GENERATE_WRITES_VERIFIED", False)
    before = autoconnect_image()
    path = tmp_path / "map.ted"
    path.write_bytes(before)
    with pytest.raises(edit.ZONE_GENERATE_WRITES_VERIFIEDBlocked):
        edit.apply_edits(before, [edit.GenerateZones()], "land")
    with pytest.raises(edit.ZONE_GENERATE_WRITES_VERIFIEDBlocked):
        edit.apply_file(path, [edit.GenerateZones()], kind="land", backup=True)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_edit_round_trip_freezes_complete_payload_and_reports_guards(monkeypatch):
    calls = _stub(monkeypatch, guards=("invalid-neighbour",))
    before = autoconnect_image()
    op = edit.GenerateZones(preserve=True)
    planned, _ = edit.plan_ops(before, [op], "land")
    assert planned[0].guards == ("invalid-neighbour",)
    script = edit.derive_script(before, planned)
    after, results = edit.apply_edits(before, [op], "land")
    assert _payload(after) == _generated().to_bytes()
    assert calls == [(True, False), (True, False)]
    assert results[0].guards == ("invalid-neighbour",)
    edit.verify_readback(before, after, planned, script)
    assert edit.apply_edits(before, [op], "land")[0] == after
    old, new = parse(before), parse(after)
    for path in ((("c", 1), ("c", 0x101)), (("c", 1), ("c", 0x10A)),
                 (("c", 1), ("c", 0x103)), (("c", 0x13),)):
        assert old.find_all(path)[0].body == new.find_all(path)[0].body


def test_readback_rejects_changed_zone_roster(monkeypatch):
    _stub(monkeypatch)
    before = autoconnect_image()
    planned, _ = edit.plan_ops(before, [edit.GenerateZones()], "land")
    after, _ = edit.apply_edits(before, [edit.GenerateZones()], "land")
    corrupt = parse(after)
    node = corrupt.find_all((("c", 1), ("c", 0x10B)))[0]
    collection = hints.parse(node.body.payload)
    collection.zones[0].minis[0].payload = (2).to_bytes(8, "little")
    node.body.payload = collection.to_bytes()
    with pytest.raises(edit.PostconditionFailed):
        edit.verify_readback(before, corrupt.to_bytes(), planned, edit.derive_script(before, planned))


@pytest.mark.parametrize("other", [edit.GenerateZones(), edit.AutoConnectZones(),
                                  edit.ResetZoneConnections(), edit.SetZoneName(7, "changed")])
def test_generator_cannot_share_zone_batch(monkeypatch, other):
    _stub(monkeypatch)
    with pytest.raises(edit.ConflictingOps):
        edit.apply_edits(autoconnect_image(), [edit.GenerateZones(), other], "land")


@pytest.mark.parametrize("op", [edit.GenerateZones(preserve=1), edit.GenerateZones(strict=None)])
def test_generator_rejects_non_bool_flags(monkeypatch, op):
    _stub(monkeypatch)
    with pytest.raises(edit.ConstraintViolation):
        edit.apply_edits(autoconnect_image(), [op], "land")


@pytest.mark.parametrize("kind", ["space", "galactic", "Unknown"])
def test_generator_requires_land_kind(monkeypatch, kind):
    _stub(monkeypatch)
    with pytest.raises(edit.FieldInapplicable):
        edit.apply_edits(autoconnect_image(), [edit.GenerateZones()], kind)


def test_generation_is_pure_and_deterministic_on_small_map():
    from eaw_formats.ted_zone_generate import generate_zones
    raw = autoconnect_image(size=(16, 16), hi=(300, 300, 0), roster=[], codes={})
    ted = parse(raw)
    first, first_guards = generate_zones(ted)
    second, second_guards = generate_zones(ted)
    assert first.to_bytes() == second.to_bytes()
    assert first_guards == second_guards
    assert ted.to_bytes() == raw


def test_preservation_retains_loaded_identity_and_exposes_unsaved_flag(monkeypatch):
    from eaw_formats.ted_zone_generate import generate_zones
    cells = tuple((x, y) for y in range(1, 15) for x in range(1, 15))
    raw = autoconnect_image(size=(16, 16), hi=(300, 300, 0),
                           roster=[(7, cells, ())], codes={})
    generated, guards = generate_zones(parse(raw), preserve=True, strict=True)
    zone = generated.zones[0]
    assert (zone.zone_id, zone.name, zone.centre) == (7, "Zone 7", (150, 150, 0))
    assert zone.hints == hints.parse(_payload(raw)).zones[0].hints
    assert generated.user_defined_flags == (True,)
    assert guards == []
    assert zone.cells == hints.parse(_payload(raw)).zones[0].cells
    # Verify the actual computation through the canonical edit/readback path.
    monkeypatch.setattr(edit, "ZONE_GENERATE_WRITES_VERIFIED", True)
    after, _ = edit.apply_edits(raw, [edit.GenerateZones(preserve=True, strict=True)], "land")
    assert _payload(after) == generated.to_bytes()
    fresh, guards = generate_zones(parse(raw), preserve=False)
    assert fresh.user_defined_flags == (False,) * len(fresh.zones)
    assert all(z.zone_id > 7 and not z.hints for z in fresh.zones)
    assert {(x, y) for z in fresh.zones for x, y, _ in z.cells} == set(cells)


@pytest.mark.parametrize("id_width", [4, 8])
def test_preservation_keeps_empty_and_exterior_zone_slots_byte_exact(
        monkeypatch: pytest.MonkeyPatch, id_width: int) -> None:
    from eaw_formats.ted_zone_generate import GeneratedZones, generate_zones
    from eaw_formats.ted_format import ChunkNode, TedFile

    map_cells_per_axis = 16
    split_column = 8
    left_cells: tuple[tuple[int, int], ...] = tuple(
        (x, y) for y in range(1, map_cells_per_axis - 1)
        for x in range(1, split_column))
    right_cells: tuple[tuple[int, int], ...] = tuple(
        (x, y) for y in range(1, map_cells_per_axis - 1)
        for x in range(split_column, map_cells_per_axis - 1))
    source: TedFile = parse(autoconnect_image(
        width=id_width, size=(map_cells_per_axis, map_cells_per_axis),
        hi=(300, 300, 0), codes={},
        roster=[(7, (), ((8, 4),)), (8, left_cells, ((7, 4),)),
                (9, ((0, 1), (15, 15)), ((10, 4),)),
                (10, right_cells, ((9, 4),))]))
    node: ChunkNode = source.find_all((("c", 1), ("c", 0x10B)))[0]
    expected: hints.HintZones = hints.parse(node.body.payload)
    expected.zones[0].set_centre((-0.0, 2.0, 3.0))
    node.body.payload = expected.to_bytes()
    before: bytes = source.to_bytes()
    for zone in expected.zones:
        zone.clear_connections()
    expected.zones[1].set_centre((80.0, 150.0, 0.0))
    expected.zones[-1].set_centre((220.0, 150.0, 0.0))
    expected.zones[1].set_connection_bit(10, 1, id_width)
    expected.zones[-1].set_connection_bit(8, 1, id_width)

    generated: GeneratedZones
    guards: list[str]
    generated, guards = generate_zones(source, preserve=True, strict=True)
    assert generated.to_bytes() == expected.to_bytes()
    assert generated.user_defined_flags == (True, True, True, True)
    assert guards == []
    assert source.to_bytes() == before
    assert [zone.zone_id for zone in generated.zones] == [7, 8, 9, 10]
    assert [zone.list_index for zone in generated.zones] == [0, 1, 2, 3]
    assert [zone.zone_id_width for zone in generated.zones] == [id_width] * len(
        generated.zones)

    monkeypatch.setattr(edit, "ZONE_GENERATE_WRITES_VERIFIED", True)
    operations: list[edit.GenerateZones] = [edit.GenerateZones(preserve=True, strict=True)]
    planned: list[edit.PlannedOp]
    planned, _ = edit.plan_ops(before, operations, "land")
    after: bytes
    after, _ = edit.apply_edits(before, operations, "land")
    node.body.payload = expected.to_bytes()
    assert after == source.to_bytes()
    edit.verify_readback(before, after, planned, edit.derive_script(before, planned))


def test_empty_preserved_zones_keep_indices_before_new_generation() -> None:
    from eaw_formats.ted_zone_generate import GeneratedZones, generate_zones
    from eaw_formats.ted_format import TedFile

    source: TedFile = parse(autoconnect_image(
        size=(16, 16), hi=(300, 300, 0), codes={},
        roster=[(7, (), ((9, 4),)), (8, ((0, 1),), ((9, 4),)),
                (9, ((8, 8),), ((7, 4),))]))
    before: bytes = source.to_bytes()
    generated: GeneratedZones
    guards: list[str]
    generated, guards = generate_zones(source, preserve=True)
    retained_count = 3
    retained_ids: list[int | None] = [zone.zone_id for zone in generated.zones[:retained_count]]
    new_zones: list[hints.Zone] = generated.zones[retained_count:]
    assert retained_ids == [7, 8, 9]
    assert new_zones
    assert generated.user_defined_flags == ((True,) * retained_count
                                            + (False,) * len(new_zones))
    assert [zone.list_index for zone in generated.zones] == list(range(len(generated.zones)))
    assert generated.zones[0].connections == generated.zones[1].connections == []
    generated_ids: set[int | None] = {zone.zone_id for zone in new_zones}
    assert min(generated_ids) > max(retained_ids)
    assert {edge.target_id for edge in generated.zones[retained_count - 1].connections} == generated_ids
    assert all(edge.target_id in retained_ids + list(generated_ids)
               for zone in generated.zones for edge in zone.connections)
    assert source.to_bytes() == before


@pytest.mark.parametrize("cells", [(), ((0, 1),)])
def test_empty_preserved_zones_do_not_bypass_strict_region_guards(
        cells: tuple[tuple[int, int], ...]) -> None:
    from eaw_formats.ted_zone_generate import ZoneGenerateRefusal, generate_zones
    from eaw_formats.ted_format import TedFile

    source: TedFile = parse(autoconnect_image(
        size=(16, 16), hi=(300, 300, 0), codes={}, roster=[(7, cells, ())]))
    before: bytes = source.to_bytes()
    with pytest.raises(ZoneGenerateRefusal) as refused:
        generate_zones(source, preserve=True, strict=True)
    assert refused.value.check == "invalid-neighbour"
    assert source.to_bytes() == before


def test_cell_map_order_matches_shared_editor_hash_across_growth():
    from eaw_formats.ted_zone_generate import _cell_order
    from eaw_formats.ted_zone_autoconnect import umap_insert
    keys = [(y << 16) | x for y in range(12) for x in range(13)]
    keys = keys[::2] + keys[1::2] + keys[:10]
    assert _cell_order(keys) == umap_insert([], keys)


@pytest.mark.parametrize("loaded_name,first_name", [("Zone 7", "New Zone 1"),
                                                   ("new ZONE 1", "New Zone 2")])
def test_generated_names_skip_case_insensitive_collisions(loaded_name, first_name):
    from eaw_formats.ted_zone_generate import generate_zones
    ted = parse(autoconnect_image(size=(16, 16), hi=(300, 300, 0),
                                 roster=[(7, ((2, 2),), ())], codes={}))
    node = ted.find_all((("c", 1), ("c", 0x10B)))[0]
    loaded = hints.parse(node.body.payload)
    loaded.zones[0].set_name(loaded_name)
    node.body.payload = loaded.to_bytes()
    generated, _ = generate_zones(ted, preserve=True)
    assert generated.zones[0].name == loaded_name
    assert generated.zones[1].name == first_name
    assert generated.user_defined_flags[0] is True
    assert all(flag is False for flag in generated.user_defined_flags[1:])


@pytest.mark.parametrize("width,height,size,expected", [
    (160, 160, 20, (7, 8)), (180, 180, 20, (9, 8)),
    (159, 159, 20, (7, 6)), (30, 24, 6, (5, 4)),
])
def test_region_counts_use_opposite_axis_parity(width, height, size, expected):
    from eaw_formats.ted_zone_generate import region_counts
    guards = []
    assert region_counts(width, height, size, strict=True, guards=guards) == expected
    assert guards == []


def test_region_count_zero_guard_and_named_strict_refusal():
    from eaw_formats.ted_zone_generate import ZoneGenerateRefusal, region_counts
    guards = []
    assert region_counts(20, 20, 20, guards=guards) == (1, 1)
    assert guards == ["divide-by-zero"]
    with pytest.raises(ZoneGenerateRefusal) as refused:
        region_counts(20, 20, 20, strict=True)
    assert refused.value.check == refused.value.error_class == "divide-by-zero"


def test_single_column_missing_neighbour_refusal_and_guard():
    from eaw_formats.ted_zone_generate import ZoneGenerateRefusal, generate_zones
    # Fourteen playable cells per axis produce one column and two rows.
    # FUN_140044870's last-column group asks for the region before index 0;
    # FUN_140041A00 dereferences it for the clear construct's left edge.
    ted = parse(autoconnect_image(size=(16, 16), hi=(300, 300, 0), roster=[], codes={}))
    with pytest.raises(ZoneGenerateRefusal) as refused:
        generate_zones(ted, strict=True)
    assert refused.value.check == "invalid-neighbour"
    assert "region -1" in str(refused.value)
    generated, guards = generate_zones(ted)
    assert guards == ["invalid-neighbour"]
    assert generated.zones


def test_small_map_zero_vertical_region_count_refusal_and_guard():
    from eaw_formats.ted_zone_generate import ZoneGenerateRefusal, generate_zones
    # Playable cells 1..6 give six rows. Initial region size is six;
    # vertical parity rounds quotient 1 down to zero in FUN_140042240.
    ted = parse(autoconnect_image(size=(8, 8), hi=(140, 140, 0), roster=[], codes={}))
    with pytest.raises(ZoneGenerateRefusal) as refused:
        generate_zones(ted, strict=True)
    assert refused.value.check == "divide-by-zero"
    generated, guards = generate_zones(ted, strict=False)
    assert "divide-by-zero" in guards
    assert generated.to_bytes() == generate_zones(ted, strict=False)[0].to_bytes()


def test_oracle_replay_when_capture_folder_exists():
    root = Path(__file__).resolve().parents[2]
    path = root / "ted_zone_generate_check.py"
    if not path.is_file():
        # The oracle script is optional local evidence.
        pytest.skip("the zone-generate oracle script is not in this checkout")
    spec = importlib.util.spec_from_file_location("ted_zone_generate_check", path)
    evidence = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evidence)
    if not evidence.CAPTURE_ROOT.is_dir():
        pytest.skip("editor captures are not installed")
    result = subprocess.run([sys.executable, str(path)], cwd=root,
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
