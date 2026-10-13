import struct

import pytest

from eaw_formats import ted_base_positions as B, ted_edit, ted_objects, ted_populate
from eaw_formats.crc import eaw_crc32
from eaw_formats.ted_format import MiniNode, SrcSpan, parse
from ted_fixtures import land_map, modern_object_record, team_entry
from test_ted_populate import make_index, job


NAMES = [f"TEAM_{i:02d}_BASE_POSITION_MARKER" for i in range(3)]


def marker(oid, index, x, y):
    return modern_object_record(oid, eaw_crc32(NAMES[index]),
                                (x, y, 0.0), (0.0, 0.0, 0.0))


def payload(data):
    roots = [r for r in parse(data).roots if r.type_id == 3]
    return roots[0].body.payload if roots else None


def test_place_markers_in_index_order_first_object_only():
    result = ted_populate.synthesize(land_map(), [job(NAMES[1], x=30, y=40),
        job(NAMES[0], x=10, y=20), job(NAMES[0], x=50, y=60)], make_index(*NAMES))
    assert payload(result.staged_bytes) == struct.pack("<I4f", 2, 10, 20, 30, 40)
    assert parse(result.staged_bytes).find_all(ted_objects.OBJECT_LIST_PATH)[0].raw_size_word & 0x80000000


def test_gap_stops_at_first_missing_index_and_matching_root_is_untouched():
    ted = parse(land_map(marker(1, 0, 10, 20), marker(2, 2, 30, 40)))
    B.apply(ted)
    root = ted.roots[1]
    assert root.body.payload == struct.pack("<I2f", 1, 10, 20)
    before = ted.to_bytes()
    B.apply(ted)
    assert ted.roots[1] is root and ted.to_bytes() == before


@pytest.mark.parametrize("oid,expected", [(1, (7, 8)), (2, (10, 20))])
def test_move_first_marker_changes_payload_second_does_not(oid, expected):
    ted = parse(land_map(marker(1, 0, 10, 20), marker(2, 0, 30, 40)))
    B.apply(ted)
    after, _ = ted_edit.apply_edits(ted.to_bytes(), [ted_edit.MoveObject(oid, (7, 8, 9))], kind="land")
    assert payload(after) == struct.pack("<I2f", 1, *expected)


def test_delete_last_marker_and_all_objects_clears_bookkeeping():
    ted = parse(land_map(marker(1, 0, 10, 20), team_entries=(team_entry(1),)))
    B.apply(ted)
    after, _ = ted_edit.apply_edits(ted.to_bytes(), [ted_edit.DeleteObject(1)], kind="land")
    assert [r.type_id for r in parse(after).roots] == [0, 1]
    assert parse(after).find_all(ted_objects.OBJECT_LIST_PATH)[0].raw_size_word == 0


@pytest.mark.parametrize("present", [False, True])
def test_header_flag_only_when_present_and_root_order(present):
    ted = parse(land_map(marker(1, 0, 10, 20), team_entries=(team_entry(1),)))
    if present:
        ted.roots[0].body.minis.append(MiniNode(0x12, b"\x00", SrcSpan(0, 0)))
    header = ted.roots[0].body.minis[:]
    B.apply(ted)
    assert [r.type_id for r in ted.roots] == [0, 3, 2, 1]
    assert ted.roots[0].body.minis == header
    flags = ted.find_all((("c", 0), ("m", 0x12)))
    assert [m.payload for m in flags] == ([b"\x01"] if present else [])
    ted.find_all(ted_objects.OBJECT_LIST_PATH)[0].body.children.clear()
    B.apply(ted)
    assert [m.payload for m in flags] == ([b"\x00"] if present else [])


def test_empty_land_e2_and_first_record_gates_remain(monkeypatch):
    monkeypatch.setattr(ted_populate, "E2_TRANSPLANT_VERIFIED", False)
    with pytest.raises(ted_populate.PopulateRefusal, match="object list is empty"):
        ted_populate.preflight(parse(land_map()))
    monkeypatch.setattr(ted_populate, "E2_TRANSPLANT_VERIFIED", True)
    monkeypatch.setattr(ted_populate, "FIRST_RECORD_VERIFIED", False)
    with pytest.raises(ted_populate.PopulateRefusal, match="FIRST record"):
        ted_populate.synthesize(land_map(), [job(NAMES[0])], make_index(*NAMES))


def test_move_creates_missing_root_and_script_accounts_for_it():
    before = land_map(marker(1, 0, 10, 20))
    ops = [ted_edit.MoveObject(1, to=(7, 8, 9))]
    remaining, _ = ted_edit.plan_ops(before, ops, "land")
    script = ted_edit.derive_script(before, remaining)
    after, _ = ted_edit.apply_edits(before, iter(ops), kind="land")
    ted_edit.verify_identity(before, after, script)
    ted_edit.verify_readback(before, after, remaining, script)
    assert payload(after) == struct.pack("<I2f", 1, 7, 8)


def test_delete_last_marker_preserves_remaining_list_framing():
    prop = modern_object_record(2, eaw_crc32("PROP_X"),
                                (1, 2, 3), (0, 0, 0))
    ted = parse(land_map(marker(1, 0, 10, 20), prop, team_entries=(team_entry(1),)))
    B.apply(ted)
    after, _ = ted_edit.apply_edits(ted.to_bytes(), [ted_edit.DeleteObject(1)], kind="land")
    assert payload(after) is None
    assert [r.type_id for r in parse(after).roots] == [0, 1]
    assert parse(after).find_all(ted_objects.OBJECT_LIST_PATH)[0].raw_size_word & 0x80000000
