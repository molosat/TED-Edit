import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_templates
from eaw_formats.crc import eaw_crc32
from ted_fixtures import chunk, mini, modern_object_record

CLASS_NAME = "PROP_TATOOINE_ROCK_01"
CLASS_CRC = eaw_crc32(CLASS_NAME)


def normalized_record(type_crc=CLASS_CRC):
    """A record exactly as harvest normalization leaves it: zero position,
    rotation, mirrors, object id, and pointer slots; CRC kept."""
    return modern_object_record(0, type_crc, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def test_canonical_type_name_uppercases():
    assert ted_templates.canonical_type_name("prop_x") == "PROP_X"
    assert ted_templates.canonical_type_name("PROP_X") == "PROP_X"


def test_parse_record_round_trips_one_record():
    record = normalized_record()
    ted, node = ted_templates.parse_record(record)
    assert node.type_id == ted_templates.RECORD_TYPE
    minis = {m.mini_id for m in ted_templates.record_minis(node)}
    assert {0x00, 0x01, 0x04, 0x05, 0x12, 0x15, 0x06} <= minis


def test_parse_record_refuses_non_44c_bytes():
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.parse_record(chunk(0x123, b"\x00" * 4))
    assert excinfo.value.check == "record-parse"
    assert excinfo.value.error_class == "invalid-template-index"


def test_parse_record_refuses_trailing_bytes():
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.parse_record(normalized_record() + b"\x00")
    assert excinfo.value.check == "record-parse"


def test_parse_record_refuses_two_records():
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.parse_record(normalized_record() + normalized_record())
    assert excinfo.value.check == "record-parse"


def test_normalize_record_zeroes_rewrite_set_and_pointer_slots_only():
    live = modern_object_record(
        42, CLASS_CRC, (10.0, 20.0, 30.0), (0.0, 0.0, 90.0),
        ptr_454=(b"\x11" * 8, b"\x22" * 8), ptr_4b0=b"\x33" * 8)
    normalized = ted_templates.normalize_record(live)
    assert normalized == normalized_record()


def test_normalize_record_is_idempotent():
    once = ted_templates.normalize_record(normalized_record())
    assert once == normalized_record()


import base64
import hashlib
import json

from ted_fixtures import land_map

BUILD = "Version 1.1, Copyright 2023 Petroglyph"


def make_index_doc(records=None, *, build=BUILD, schema=ted_templates.SCHEMA_ID,
                   team_entry=False, kind="land"):
    if records is None:
        records = {CLASS_NAME: normalized_record()}
    return {
        "schema": schema,
        "editor_build": build,
        "session_id": "mint_test",
        "templates": {
            name: {
                "kind": kind,
                "editor_build": build,
                "team_entry": team_entry,
                "record_b64": base64.b64encode(data).decode("ascii"),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            for name, data in records.items()
        },
    }


def write_doc(tmp_path, doc, name="index.json"):
    path = tmp_path / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_load_index_happy_path_and_get_template(tmp_path):
    path = write_doc(tmp_path, make_index_doc())
    index = ted_templates.load_index(path, proven_build=BUILD)
    assert index.editor_build == BUILD
    template = ted_templates.get_template(index, "prop_tatooine_rock_01")
    assert template.type_name == CLASS_NAME
    assert template.kind == "land"
    assert template.record_bytes == normalized_record()


def test_get_template_missing_class_raises_no_template(tmp_path):
    path = write_doc(tmp_path, make_index_doc())
    index = ted_templates.load_index(path, proven_build=BUILD)
    with pytest.raises(ted_templates.NoTemplate) as excinfo:
        ted_templates.get_template(index, "PROP_MISSING")
    assert excinfo.value.error_class == "no-template"
    assert excinfo.value.type_name == "PROP_MISSING"


def test_load_index_default_build_is_the_e2_piloted_editor(tmp_path):
    # E2 (2026-09-02 mint pilot): the proven build is the ted-editor-mod
    # binary identified by product version AND exe sha256; an index
    # recorded against any other build string still refuses.
    proven = ted_templates.E2_PROVEN_EDITOR_BUILD
    assert proven.startswith("EAW Terrain Editor 1.6.1.8 sha256:")
    assert len(proven.rsplit(":", 1)[1]) == 64
    path = write_doc(tmp_path, make_index_doc())
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path)
    assert excinfo.value.check == "editor-build"
    path = write_doc(tmp_path, make_index_doc(build=proven))
    index = ted_templates.load_index(path)
    assert index.editor_build == proven


def test_load_index_refuses_when_no_build_is_proven(tmp_path, monkeypatch):
    monkeypatch.setattr(ted_templates, "E2_PROVEN_EDITOR_BUILD", None)
    path = write_doc(tmp_path, make_index_doc())
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path)
    assert excinfo.value.check == "editor-build"


def test_template_team_entry_field_is_required_and_boolean(tmp_path):
    # E3 bookkeeping field (schema freeze): every template declares whether
    # its class carries a root c:2 team entry (harvester-observed).
    doc = make_index_doc(team_entry=True)
    index = ted_templates.load_index(write_doc(tmp_path, doc), proven_build=BUILD)
    assert ted_templates.get_template(index, CLASS_NAME).team_entry is True
    doc = make_index_doc(team_entry=False)
    index = ted_templates.load_index(write_doc(tmp_path, doc), proven_build=BUILD)
    assert ted_templates.get_template(index, CLASS_NAME).team_entry is False
    for bad in ("true", 1, None):
        doc = make_index_doc()
        doc["templates"][CLASS_NAME]["team_entry"] = bad
        with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
            ted_templates.load_index(write_doc(tmp_path, doc), proven_build=BUILD)
        assert excinfo.value.check == "team-entry"
    doc = make_index_doc()
    del doc["templates"][CLASS_NAME]["team_entry"]
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(write_doc(tmp_path, doc), proven_build=BUILD)
    assert excinfo.value.check == "team-entry"


def test_write_index_records_team_entry_flags(tmp_path):
    path = tmp_path / "index.json"
    ted_templates.write_index(
        path, editor_build=BUILD, session_id="mint_test",
        kind="land",
        records={"PROP_A": normalized_record(eaw_crc32("PROP_A")),
                 "MARKER_B": normalized_record(eaw_crc32("MARKER_B"))},
        team_entries={"MARKER_B"})
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["templates"]["PROP_A"]["team_entry"] is False
    assert doc["templates"]["MARKER_B"]["team_entry"] is True
    index = ted_templates.load_index(path, proven_build=BUILD)
    assert index.templates["MARKER_B"].team_entry is True
    assert index.templates["PROP_A"].team_entry is False


def record_with_transform_minis(mutate):
    """Rebuild the normalized record with mutated c:4B0 minis via fixtures."""
    minis_by_id = {
        0x00: struct.pack("<I", 0), 0x01: struct.pack("<I", CLASS_CRC),
        0x04: b"\x00" * 12, 0x05: b"\x00" * 12, 0x12: b"\x00" * 12,
        0x15: b"\x00" * 12, 0x06: b"\x00" * 8, 0x36: b"\x00" * 4,
        0x37: b"\x00" * 4, 0x3B: b"\x00" * 4,
    }
    minis_by_id = mutate(minis_by_id)
    body = b"".join(mini(mid, payload)
                    for mid, payload in minis_by_id.items()
                    if payload is not None)
    c459 = chunk(0x459, chunk(0x4B0, body), container_bit=True)
    c454 = chunk(0x454, mini(0x00, b"\x00" * 8) + mini(0x01, b"\x00" * 8))
    return chunk(0x44C, c454 + c459, container_bit=True)


def _drop(mini_id):
    def mutate(minis):
        minis[mini_id] = None
        return minis
    return mutate


def _set(mini_id, payload):
    def mutate(minis):
        minis[mini_id] = payload
        return minis
    return mutate


REJECTED_RECORDS = [
    # (label, expected check, record bytes builder)
    ("missing-position", "rewrite-surface", lambda: record_with_transform_minis(_drop(0x04))),
    ("short-position", "rewrite-surface", lambda: record_with_transform_minis(_set(0x04, b"\x00" * 4))),
    ("missing-id", "rewrite-surface", lambda: record_with_transform_minis(_drop(0x00))),
    ("nonzero-position", "normalized-zero", lambda: record_with_transform_minis(_set(0x04, b"\x01" + b"\x00" * 11))),
    ("nonzero-id", "normalized-zero", lambda: record_with_transform_minis(_set(0x00, b"\x01\x00\x00\x00"))),
    ("legacy-4-byte-pointer", "pointer-slot", lambda: record_with_transform_minis(_set(0x06, b"\x00" * 4))),
    ("missing-pointer-06", "rewrite-surface", lambda: record_with_transform_minis(_drop(0x06))),
    ("nonzero-pointer-06", "normalized-zero", lambda: record_with_transform_minis(_set(0x06, b"\x11" * 8))),
    ("missing-modern-36", "modern-mini", lambda: record_with_transform_minis(_drop(0x36))),
    ("missing-modern-3b", "modern-mini", lambda: record_with_transform_minis(_drop(0x3B))),
    ("wrong-crc", "crc", lambda: normalized_record(type_crc=CLASS_CRC ^ 1)),
]


@pytest.mark.parametrize("label,check,builder", REJECTED_RECORDS,
                         ids=[case[0] for case in REJECTED_RECORDS])
def test_rewrite_surface_failures_refuse_invalid_template_index(
        tmp_path, label, check, builder):
    path = write_doc(tmp_path, make_index_doc({CLASS_NAME: builder()}))
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path, proven_build=BUILD)
    assert excinfo.value.check == check
    assert excinfo.value.error_class == "invalid-template-index"


def test_legacy_4_byte_454_pointer_slot_refuses(tmp_path):
    minis_4b0 = (mini(0x00, b"\x00" * 4) + mini(0x01, struct.pack("<I", CLASS_CRC))
                 + mini(0x04, b"\x00" * 12) + mini(0x05, b"\x00" * 12)
                 + mini(0x12, b"\x00" * 12) + mini(0x15, b"\x00" * 12)
                 + mini(0x06, b"\x00" * 8) + mini(0x36, b"\x00" * 4)
                 + mini(0x37, b"\x00" * 4) + mini(0x3B, b"\x00" * 4))
    c459 = chunk(0x459, chunk(0x4B0, minis_4b0), container_bit=True)
    c454 = chunk(0x454, mini(0x00, b"\x00" * 4) + mini(0x01, b"\x00" * 8))
    record = chunk(0x44C, c454 + c459, container_bit=True)
    path = write_doc(tmp_path, make_index_doc({CLASS_NAME: record}))
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path, proven_build=BUILD)
    assert excinfo.value.check == "pointer-slot"


INDEX_LEVEL_CASES = [
    ("bad-schema", "schema",
     lambda doc: {**doc, "schema": "ted-template-index/0"}),
    ("build-mismatch", "editor-build",
     lambda doc: {**doc, "editor_build": "Other Build"}),
    ("templates-not-object", "schema",
     lambda doc: {**doc, "templates": []}),
]


@pytest.mark.parametrize("label,check,mutate", INDEX_LEVEL_CASES,
                         ids=[case[0] for case in INDEX_LEVEL_CASES])
def test_index_level_failures(tmp_path, label, check, mutate):
    path = write_doc(tmp_path, mutate(make_index_doc()))
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path, proven_build=BUILD)
    assert excinfo.value.check == check


def test_non_json_index_refuses(tmp_path):
    path = tmp_path / "index.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path, proven_build=BUILD)
    assert excinfo.value.check == "json"


def test_missing_index_file_refuses(tmp_path):
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(tmp_path / "absent.json", proven_build=BUILD)
    assert excinfo.value.check == "json"


def test_per_template_build_mismatch_refuses(tmp_path):
    doc = make_index_doc()
    doc["templates"][CLASS_NAME]["editor_build"] = "Other Build"
    path = write_doc(tmp_path, doc)
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path, proven_build=BUILD)
    assert excinfo.value.check == "editor-build"


def test_bad_base64_refuses(tmp_path):
    doc = make_index_doc()
    doc["templates"][CLASS_NAME]["record_b64"] = "!!!not-base64!!!"
    path = write_doc(tmp_path, doc)
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path, proven_build=BUILD)
    assert excinfo.value.check == "base64"


def test_sha256_mismatch_refuses(tmp_path):
    doc = make_index_doc()
    doc["templates"][CLASS_NAME]["sha256"] = "0" * 64
    path = write_doc(tmp_path, doc)
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path, proven_build=BUILD)
    assert excinfo.value.check == "sha256"


def test_lowercase_key_refuses_key_case(tmp_path):
    doc = make_index_doc()
    doc["templates"]["prop_lowercase"] = doc["templates"].pop(CLASS_NAME)
    path = write_doc(tmp_path, doc)
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path, proven_build=BUILD)
    assert excinfo.value.check == "key-case"


def test_collision_after_uppercase_refuses_key_collision(tmp_path):
    other = "PROP_OTHER"
    doc = make_index_doc({
        CLASS_NAME: normalized_record(),
        other: normalized_record(type_crc=eaw_crc32(other)),
    })
    # A second spelling of CLASS_NAME that collides after uppercasing.
    entry = dict(doc["templates"][CLASS_NAME])
    doc["templates"][CLASS_NAME.lower()] = entry
    path = write_doc(tmp_path, doc)
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path, proven_build=BUILD)
    assert excinfo.value.check == "key-collision"


def test_declared_space_kind_refuses_while_s1_is_off(tmp_path, monkeypatch):
    # Explicit flag-off case: the production default
    # became True with S1 (2026-09-02).
    monkeypatch.setattr(ted_templates, "S1_SPACE_TEMPLATES_VERIFIED", False)
    doc = make_index_doc()
    doc["templates"][CLASS_NAME]["kind"] = "space"
    path = write_doc(tmp_path, doc)
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path, proven_build=BUILD)
    assert excinfo.value.check == "kind"


def test_declared_space_kind_loads_by_default_after_s1(tmp_path):
    # Flag-on counterpart at the shipped default (no monkeypatch).
    assert ted_templates.S1_SPACE_TEMPLATES_VERIFIED is True
    doc = make_index_doc()
    doc["templates"][CLASS_NAME]["kind"] = "space"
    path = write_doc(tmp_path, doc)
    index = ted_templates.load_index(path, proven_build=BUILD)
    assert index.templates[CLASS_NAME].kind == "space"


def test_write_index_round_trips_through_load(tmp_path):
    path = tmp_path / "written.json"
    ted_templates.write_index(
        path, editor_build=BUILD, session_id="mint_test",
        kind="land",
        records={CLASS_NAME: normalized_record()}, team_entries=set())
    index = ted_templates.load_index(path, proven_build=BUILD)
    assert set(index.templates) == {CLASS_NAME}


def test_write_index_requires_an_explicit_team_entries_set(tmp_path):
    # The bookkeeping flag is a semantic input of the harvester; a caller
    # that does not say which classes own team entries must not get a
    # schema-valid index that silently declares none of them do.
    with pytest.raises(TypeError, match="team_entries"):
        ted_templates.write_index(
            tmp_path / "written.json", editor_build=BUILD,
            session_id="mint_test", kind="land",
            records={CLASS_NAME: normalized_record()})
    assert not (tmp_path / "written.json").exists()


def test_declared_space_kind_refusal_names_the_s1_gate(tmp_path, monkeypatch):
    # Explicit flag-off case: S1 flipped the production
    # default to True on 2026-09-02; the refusal branch stays covered here.
    monkeypatch.setattr(ted_templates, "S1_SPACE_TEMPLATES_VERIFIED", False)
    path = write_doc(tmp_path, make_index_doc(kind="space"))
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path, proven_build=BUILD)
    assert excinfo.value.check == "kind"
    assert "space entries are not verified until S1" in str(excinfo.value)


def test_declared_space_kind_loads_once_s1_is_on(tmp_path, monkeypatch):
    monkeypatch.setattr(ted_templates, "S1_SPACE_TEMPLATES_VERIFIED", True)
    path = write_doc(tmp_path, make_index_doc(kind="space"))
    index = ted_templates.load_index(path, proven_build=BUILD)
    assert index.templates[CLASS_NAME].kind == "space"


def test_space_entries_still_need_the_effective_proven_build(
        tmp_path, monkeypatch):
    monkeypatch.setattr(ted_templates, "S1_SPACE_TEMPLATES_VERIFIED", True)
    path = write_doc(tmp_path, make_index_doc(kind="space"))
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path, proven_build="another build")
    assert excinfo.value.check == "editor-build"


def test_unknown_declared_kind_refuses_kind(tmp_path):
    path = write_doc(tmp_path, make_index_doc(kind="orbital"))
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path, proven_build=BUILD)
    assert excinfo.value.check == "kind"


def test_missing_per_entry_kind_refuses_kind(tmp_path):
    doc = make_index_doc()
    del doc["templates"][CLASS_NAME]["kind"]
    path = write_doc(tmp_path, doc)
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path, proven_build=BUILD)
    assert excinfo.value.check == "kind"


def test_mixed_kinds_in_one_index_refuse_after_all_entries(
        tmp_path, monkeypatch):
    monkeypatch.setattr(ted_templates, "S1_SPACE_TEMPLATES_VERIFIED", True)
    doc = make_index_doc(records={
        "PROP_A": normalized_record(eaw_crc32("PROP_A")),
        "PROP_B": normalized_record(eaw_crc32("PROP_B"))})
    doc["templates"]["PROP_B"]["kind"] = "space"
    path = write_doc(tmp_path, doc)
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path, proven_build=BUILD)
    assert excinfo.value.check == "kind"
    assert "templates do not all share one kind" in str(excinfo.value)


def test_empty_templates_object_loads_as_an_empty_index(tmp_path):
    path = write_doc(tmp_path, make_index_doc(records={}))
    index = ted_templates.load_index(path, proven_build=BUILD)
    assert index.templates == {}


def test_write_index_requires_a_valid_kind_and_writes_it(tmp_path):
    with pytest.raises(TypeError, match="kind"):
        ted_templates.write_index(
            tmp_path / "written.json", editor_build=BUILD,
            session_id="mint_test",
            records={CLASS_NAME: normalized_record()}, team_entries=set())
    with pytest.raises(ValueError):
        ted_templates.write_index(
            tmp_path / "written.json", editor_build=BUILD,
            session_id="mint_test", kind="orbital",
            records={CLASS_NAME: normalized_record()}, team_entries=set())
    assert not (tmp_path / "written.json").exists()
    path = tmp_path / "space.json"
    ted_templates.write_index(
        path, editor_build=BUILD, session_id="mint_test", kind="space",
        records={CLASS_NAME: normalized_record()}, team_entries=set())
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["templates"][CLASS_NAME]["kind"] == "space"


def test_write_index_round_trips_space_entries_through_load(
        tmp_path, monkeypatch):
    monkeypatch.setattr(ted_templates, "S1_SPACE_TEMPLATES_VERIFIED", True)
    path = tmp_path / "space.json"
    record = normalized_record()
    ted_templates.write_index(
        path, editor_build=BUILD, session_id="mint_test", kind="space",
        records={CLASS_NAME: record}, team_entries={CLASS_NAME})
    index = ted_templates.load_index(path, proven_build=BUILD)
    template = index.templates[CLASS_NAME]
    assert template.kind == "space"
    assert template.record_bytes == record
    assert template.team_entry is True


def test_no_template_message_names_the_local_harvester(tmp_path):
    path = write_doc(tmp_path, make_index_doc())
    index = ted_templates.load_index(path, proven_build=BUILD)
    with pytest.raises(ted_templates.NoTemplate) as excinfo:
        ted_templates.get_template(index, "PROP_MISSING")
    message = str(excinfo.value)
    assert "local evidence scripts" in message
    assert "ted_editor_drive" not in message


def test_extract_new_record_attributes_by_new_id():
    base = modern_object_record(1, 111, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    minted = modern_object_record(2, CLASS_CRC, (5.0, 6.0, 7.0), (0.0, 0.0, 0.0))
    before = land_map(base)
    after = land_map(base, minted)
    assert ted_templates.extract_new_record(before, after) == minted


def test_extract_new_record_refuses_when_count_does_not_grow_by_one():
    base = modern_object_record(1, 111, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    with pytest.raises(ted_templates.TemplateIndexError):
        ted_templates.extract_new_record(land_map(base), land_map(base))


def test_extract_new_record_survives_pointer_churn_in_prior_records():
    # The editor rewrites pointer minis on every save (ASLR noise);
    # attribution is by the NEW objectid, not byte identity.
    base_before = modern_object_record(
        1, 111, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ptr_4b0=b"\x11" * 8)
    base_after = modern_object_record(
        1, 111, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ptr_4b0=b"\x22" * 8)
    minted = modern_object_record(9, CLASS_CRC, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0))
    extracted = ted_templates.extract_new_record(
        land_map(base_before), land_map(base_after, minted))
    assert extracted == minted


def test_extract_new_record_refuses_degraded_object_list():
    from ted_fixtures import chunk as fx_chunk
    obj_list = fx_chunk(0x01, b"\x01\x02\x03", container_bit=True)
    objects = fx_chunk(0x102, fx_chunk(0x00, b"") + obj_list
                       + fx_chunk(0x08, b""), container_bit=True)
    degraded = fx_chunk(0x01, objects, container_bit=True)
    good = land_map(modern_object_record(1, 111, (0, 0, 0), (0, 0, 0)))
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.extract_new_record(degraded, good)
    assert excinfo.value.check == "record-parse"


def test_collision_beats_key_case_regardless_of_member_order(tmp_path):
    doc = make_index_doc()
    entry = dict(doc["templates"][CLASS_NAME])
    reordered = {
        "schema": doc["schema"],
        "editor_build": doc["editor_build"],
        "session_id": doc["session_id"],
        "templates": {CLASS_NAME.lower(): entry, CLASS_NAME: entry},
    }
    path = write_doc(tmp_path, reordered)
    with pytest.raises(ted_templates.TemplateIndexError) as excinfo:
        ted_templates.load_index(path, proven_build=BUILD)
    assert excinfo.value.check == "key-collision"
