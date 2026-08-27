import struct

from tools.eaw_formats.ted_format import parse
from tools.eaw_formats import ted_objects as O
from tools.tests import ted_fixtures as fx


def _map():
    return fx.object_map(
        fx.object_record(1001, 0xAA, (1.0, 2.0, 3.0), (0.0, 0.0, 90.0)),
        fx.object_record(1002, 0xBB, (4.0, 5.0, 6.0), (0.0, 0.0, 45.0)),
        team_entries=(fx.team_entry(1001),),
    )


def test_roster_lists_objects_with_transform_and_coupling():
    roster = O.objects_roster(parse(_map()))
    assert [o.objectid for o in roster] == [1001, 1002]
    assert roster[0].position == (1.0, 2.0, 3.0)
    assert roster[1].rotation == (0.0, 0.0, 45.0)
    assert roster[0].has_team_entry is True
    assert roster[1].has_team_entry is False


def test_resolve_objectid_returns_occurrence_index():
    ted = parse(_map())
    assert O.resolve_objectid(ted, 1002) == 1


def test_resolve_missing_objectid_raises_not_found():
    import pytest
    with pytest.raises(O.ObjectNotFound):
        O.resolve_objectid(parse(_map()), 9999)


def test_absent_object_list_is_empty_roster_not_error():
    # a properties-only map with no 0x102
    data = fx.file(fx.properties_chunk(fx.mini(0x08, b"\x00\x00")),
                   fx.chunk(0x01, b"", container_bit=True))
    assert O.objects_roster(parse(data)) == []
