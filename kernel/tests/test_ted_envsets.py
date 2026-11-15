"""Dialog 134 operations on hand-built fixtures; no game/capture data."""
import math
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaw_formats import ted_envsets as env, ted_edit
from eaw_formats.ted_format import parse
from ted_fixtures import chunk, env_body, env_record_body, file, fog_blob, mini, properties_chunk

ENV = (("c", 1), ("c", 0x100))
LIST = ENV + (("c", 4),)
TPROPS = (("c", 1), ("c", 0x101), ("c", 0))


def f(value):
    return struct.pack("<f", value)


def u(value):
    return struct.pack("<I", value)


def f32(value):
    return struct.unpack("<f", f(value))[0]


def record(number=0, **overrides):
    values = {
        0x14: f"Synthetic {number}".encode() + b"\0",
        0x13: u(number % 5),
        0x08: f(0.75), 0x09: f(1.25), 0x0B: f(0.3), 0x0C: f(-0.2),
        0x0F: struct.pack("<3f", 0.25, 0.5, 0.75), 0x10: bytes((number % 2,)),
        0x11: f(100.0 + number), 0x12: f(1000.0 + number),
        0x2B: f(0.0), 0x2C: f(3.0 + number), 0x2D: f(400.0 + number),
        0x2E: f(10.0 + number), 0x2F: f"cloud_{number}".encode() + b"\0",
        0x28: u(1), 0xE1: b"opaque\0\xff",
    }
    values.update({int(key, 16): value for key, value in overrides.items()})
    return env_record_body(*(mini(ident, value) for ident, value in values.items()))


def cells(body):
    # Independent mini framing for the fixture's mirror values.
    out, pos = {}, 0
    while pos < len(body):
        size = body[pos + 1]
        out[body[pos]] = body[pos + 2:pos + 2 + size]
        pos += size + 2
    return out


def map_bytes(*records, current=0, mask=128, kind=1, mirrors=None,
              marker=None, list_bytes=None, sentinel=True):
    records = records or (record(),)
    values = cells(mirrors if mirrors is not None else records[current])
    fog = fog_blob(color=struct.unpack("<3f", values[0x0F]),
                   enabled=values[0x10][0], start=struct.unpack("<f", values[0x11])[0],
                   end=struct.unpack("<f", values[0x12])[0])
    speed = struct.unpack("<f", values[0x2E])[0]
    props = (mini(0x0E, values[0x2F]) + mini(0x0F, values[0x2D])
             + mini(0x10, struct.pack("<3f", speed, 0.0, 0.0))
             + mini(0xDA, b"terrain opaque"))
    marker = marker if marker is not None else mini(0x25, u(current)) + mini(0x2A, u(0xFFFFFFFF)) + mini(0x51, b"keep")
    if list_bytes is None:
        list_bytes = b"".join(chunk(6, r) for r in records)
        if sentinel:
            list_bytes += chunk(5, b"")
    environment = chunk(0x100, chunk(4, list_bytes) + chunk(2, fog) + chunk(8, marker))
    return file(properties_chunk(mini(1, u(kind)), mini(4, u(mask)), mini(0xD1, b"header opaque")),
                chunk(1, environment + chunk(0x101, chunk(0, props)) + chunk(0xEE, b"unrelated\xff"), container_bit=True),
                chunk(0xEF, b"root opaque"), b"end")


def record_nodes(raw):
    return parse(raw).find_all(LIST + (("c", 6),))


def payloads(raw, index=0):
    return {m.mini_id: m.payload for m in record_nodes(raw)[index].body.minis}


def list_body(raw):
    ted = parse(raw)
    listing = ted.find_all(LIST)[0]
    return raw[listing.src_span.offset + 8:listing.src_span.offset + listing.src_span.length]


def weather_mask(raw):
    return struct.unpack("<I", parse(raw).find_all((("c", 0), ("m", 4)))[0].payload)[0]


def assert_mirrors(raw, values):
    ted = parse(raw)
    props = {m.mini_id: m.payload for m in ted.find_all(TPROPS)[0].body.minis}
    assert props[0x0E] == values[0x2F]
    assert props[0x0F] == values[0x2D]
    assert props[0x10] == struct.pack("<3f", struct.unpack("<f", values[0x2E])[0], 0, 0)
    blob = ted.find_all(ENV + (("c", 2),))[0].body.payload
    assert blob[10:22] == values[0x0F]
    assert blob[24:25] == values[0x10]
    assert blob[27:31] == values[0x11]
    assert blob[33:37] == values[0x12]


def test_read_and_export_exact_list_body_with_sentinel():
    raw = map_bytes(record(0), record(1), current=1)
    assert env.env_count(raw) == 2
    assert env.current_env(raw) == 1
    assert env.export_tee(raw) == list_body(raw)
    assert env.export_tee(raw).endswith(chunk(5, b""))
    assert parse(raw).to_bytes(use_cache=False) == raw


def test_add_appends_constructor_record_selects_it_and_keeps_weather_mask():
    raw = map_bytes(record())
    result = env.add_env(raw)
    assert env.env_count(result) == 2
    assert env.current_env(result) == 1
    assert payloads(result) == payloads(raw)
    defaults = payloads(result, 1)
    assert defaults[0x14] == b"Environment 2\0"
    assert defaults[0x28] == f(0.0)
    assert len(record_nodes(result)[1].body.minis) == 40
    assert record_nodes(result)[1].src_span.length == 317
    assert defaults[0x00] == struct.pack("<3f", 1, 1, 1)
    assert defaults[0x05] == f(0.75)
    assert defaults[0x13] == u(0)
    assert defaults[0x2B] == f(0)
    assert defaults[0x2C] == f(2)
    assert defaults[0x2D] == f(500)
    assert defaults[0x2E] == f(30)
    assert defaults[0x2F] == b"W_Clouds00\0"
    # Constructor's two-step conversion differs from f32(deg*pi/180).
    assert defaults[0x0A] == u(1080726144)
    assert defaults[0x0C] == u(3190995139)
    assert defaults[0x19] == defaults[0x1A] == defaults[0x29] == b"\0"
    assert_mirrors(result, defaults)
    assert weather_mask(result) == 128
    again = env.add_env(result)
    assert env.current_env(again) == 2
    assert payloads(again, 2)[0x14] == b"Environment 3\0"
    assert env.remove_env(again) == result


@pytest.mark.parametrize("index", [0, 1, 3])
def test_remove_current_preserves_other_records_and_refreshes_new_current(index):
    records = [record(n) for n in range(4)]
    raw = map_bytes(*records, current=index)
    result = env.remove_env(raw)
    remaining = records[:index] + records[index + 1:]
    new_index = max(index - 1, 0)
    assert result == map_bytes(*remaining, current=new_index)
    assert env.env_count(result) == 3
    assert env.current_env(result) == new_index
    assert weather_mask(result) == 128


def test_remove_last_record_refused():
    raw = map_bytes(record())
    with pytest.raises(env.EnvSetRefusal) as exc:
        env.remove_env(raw)
    assert exc.value.error_class == "last-environment"
    assert raw == map_bytes(record())


@pytest.mark.parametrize("index", [0, 1, 2])
def test_select_changes_only_current_marker_and_mirrors(index):
    records = [record(n) for n in range(3)]
    raw = map_bytes(*records, current=0)
    result = env.select_env(raw, index)
    assert result == map_bytes(*records, current=index)
    assert env.current_env(result) == index
    assert env.export_tee(result) == env.export_tee(raw)


@pytest.mark.parametrize("index", [-1, 1, 1.0, True, "0", None])
def test_invalid_selection_has_clear_category(index):
    with pytest.raises(env.EnvSetRefusal) as exc:
        env.select_env(map_bytes(record()), index)
    assert exc.value.error_class == "invalid-index"


def test_select_same_record_repairs_stale_mirrors():
    raw = map_bytes(record(1), mirrors=record(2))
    result = env.select_env(raw, 0)
    assert result == map_bytes(record(1))


def expected_mirror(z, tilt, r2d=57.295776):
    degrees = f32(f32(z) * f32(r2d))
    a = f32(degrees + 180.0)
    if a >= 360:
        a = f32(a - 360)
    return f(f32(a * f32(math.pi / 180))), f(f32(f32(-f32(f32(tilt) * f32(r2d))) * f32(math.pi / 180)))


@pytest.mark.parametrize("z,tilt", [(0, 0), (0.75, 0.3), (math.pi, 0.7), (5.5, -0.7)])
def test_mirror_sun_binary32_arithmetic_changes_only_two_current_minis(z, tilt):
    before = record(1, **{"08": f(z), "0b": f(tilt)})
    raw = map_bytes(record(0), before, current=1, mirrors=record(3))
    expected_z, expected_tilt = expected_mirror(z, tilt)
    after = record(1, **{"08": f(z), "0b": f(tilt), "09": expected_z, "0c": expected_tilt})
    # Mirrors deliberately stale: Mirror Sun must leave every one untouched.
    assert env.mirror_sun(raw) == map_bytes(record(0), after, current=1, mirrors=record(3))


def test_mirror_sun_uses_executable_r2d_not_180_over_pi():
    z, tilt = f32(5.0), f32(0.1)
    expected = expected_mirror(z, tilt)
    conventional = expected_mirror(z, tilt, 180 / math.pi)
    assert expected != conventional
    output = payloads(env.mirror_sun(map_bytes(record(**{"08": f(z), "0b": f(tilt)}))))
    assert (output[9], output[0x0C]) == expected


def test_mirror_sun_360_boundary_wraps_and_preserves_negative_zero_tilt():
    # f32(pi)*the exe constant rounds to 179.9999847, then +180 to 360.
    raw = map_bytes(record(**{"08": f(math.pi), "0b": f(0)}))
    result = payloads(env.mirror_sun(raw))
    assert result[9] == f(0)
    assert result[0x0C] == f(-0.0)


@pytest.mark.parametrize("current", [0, 1, 3])
def test_load_verbatim_records_keeps_valid_current_and_clamps_theory(current):
    imported = [record(4), record(0)]
    tee = b"".join(chunk(6, r, container_bit=True) for r in imported) + chunk(5, b"")
    raw = map_bytes(*(record(n) for n in range(4)), current=current)
    result = env.load_tee(raw, tee)
    new_index = min(current, 1)
    assert env.current_env(result) == new_index
    assert env.env_count(result) == 2
    assert env.export_tee(result) == tee
    assert weather_mask(result) == 17
    assert_mirrors(result, cells(imported[new_index]))
    # Exact map equality also checks unrelated roots, tail and marker minis.
    assert result == map_bytes(*imported, current=new_index, mask=17, list_bytes=tee)


@pytest.mark.parametrize("sentinel", [False, True])
def test_record_only_tee_is_valid_and_retains_destination_terminator(sentinel):
    raw = map_bytes(record(3), sentinel=sentinel)
    tee = chunk(6, record(1))
    result = env.load_tee(raw, tee)
    assert result == map_bytes(record(1), mask=2, sentinel=sentinel)
    assert env.export_tee(result) == tee + (chunk(5, b"") if sentinel else b"")


@pytest.mark.parametrize("current", [0, 1])
def test_merge_resets_only_four_imported_fields_keeps_current_and_ors_weather(current):
    original = [record(3), record(1)]
    imported = [record(4, **{"2b": f(123), "2f": b"arbitrary long texture\0"}), record(0)]
    tee = b"".join(chunk(6, r, container_bit=True) for r in imported) + chunk(5, b"")
    raw = map_bytes(*original, current=current)
    result = env.merge_tee(raw, tee)
    reset = [record(4, **{"2b": f(0), "2c": f(2), "2d": f(500), "2f": b"W_Clouds00\0"}),
             record(0, **{"2b": f(0), "2c": f(2), "2d": f(500), "2f": b"W_Clouds00\0"})]
    expected_list = (b"".join(chunk(6, r) for r in original)
                     + b"".join(chunk(6, r, container_bit=True) for r in reset) + chunk(5, b""))
    assert result == map_bytes(*original, *reset, current=current, mask=27, list_bytes=expected_list)
    assert env.env_count(result) == 4
    assert env.current_env(result) == current
    for index, source in enumerate(imported, 2):
        actual, before = payloads(result, index), cells(source)
        for ident in before.keys() - {0x2B, 0x2C, 0x2D, 0x2F}:
            assert actual[ident] == before[ident]
    assert_mirrors(result, cells(original[current]))


@pytest.mark.parametrize("operation", [env.load_tee, env.merge_tee])
@pytest.mark.parametrize("tee", [
    b"", b"garbage", chunk(6, b"\x01\x04\0"), chunk(6, b""),
    chunk(7, record()), chunk(5, b""), chunk(6, record()) + b"x",
    chunk(6, record()) + chunk(5, b"x"),
    chunk(5, b"") + chunk(6, record()),
    chunk(6, record()) + chunk(5, b"") + chunk(5, b""),
    chunk(6, record())[:-1], None,
])
def test_invalid_tee_refused_without_mutating_input(operation, tee):
    raw = map_bytes(record())
    with pytest.raises(env.EnvSetRefusal) as exc:
        operation(raw, tee)
    assert exc.value.error_class == "invalid-tee"
    assert raw == map_bytes(record())


@pytest.mark.parametrize("operation", [env.load_tee, env.merge_tee])
def test_unknown_weather_refused(operation):
    tee = chunk(6, record(**{"13": u(32)}))
    with pytest.raises(env.EnvSetRefusal) as exc:
        operation(map_bytes(record()), tee)
    assert exc.value.error_class == "invalid-weather"


@pytest.mark.parametrize("marker", [mini(0x25, u(5)), mini(0x25, b"\0"),
                                     mini(0x25, u(0)) * 2, b"\x25\x04\0"])
def test_bad_current_marker_refused(marker):
    with pytest.raises(env.EnvSetRefusal) as exc:
        env.current_env(map_bytes(record(), marker=marker))
    assert exc.value.error_class == "structure-ambiguous"


def test_malformed_map_root_and_degraded_record_refused():
    with pytest.raises(env.EnvSetRefusal) as exc:
        env.env_count(chunk(1, b"abc")[:-1])
    assert exc.value.error_class == "parse-error"
    with pytest.raises(env.EnvSetRefusal) as exc:
        env.env_count(map_bytes(record(), list_bytes=chunk(6, b"\x11\x04\0")))
    assert exc.value.error_class == "structure-ambiguous"


def test_duplicate_required_record_mini_refused():
    duplicate = record() + mini(0x10, b"\0")
    with pytest.raises(env.EnvSetRefusal) as exc:
        env.select_env(map_bytes(duplicate), 0)
    assert exc.value.error_class == "structure-ambiguous"


def test_mirror_layout_drift_refused():
    raw = map_bytes(record())
    ted = parse(raw)
    blob = ted.find_all(ENV + (("c", 2),))[0].body
    blob.payload = blob.payload[:22] + b"\x99" + blob.payload[23:]
    with pytest.raises(env.EnvSetRefusal) as exc:
        env.add_env(ted.to_bytes())
    assert exc.value.error_class == "mirror-refused"


def test_same_paths_supported_for_space_otherwise_clear_refusal():
    raw = map_bytes(record(), kind=2)
    assert env.current_env(env.add_env(raw)) == 1
    tee = env.export_tee(map_bytes(record(1), record(3), kind=2))
    assert weather_mask(env.load_tee(raw, tee)) == 10
    incomplete = parse(raw)
    environment = incomplete.find_all(ENV)[0]
    environment.body.children = [c for c in environment.body.children if c.type_id != 2]
    missing = incomplete.to_bytes(use_cache=False)
    with pytest.raises(env.EnvSetRefusal) as exc:
        env.env_count(missing)
    assert exc.value.error_class == "unsupported-kind"


def test_registry_planner_is_used_for_all_current_mirrors(monkeypatch):
    calls = []
    original = ted_edit._concomitant_writes

    def track(view, row, op, primary):
        calls.append(row.name)
        return original(view, row, op, primary)

    monkeypatch.setattr(ted_edit, "_concomitant_writes", track)
    env.add_env(map_bytes(record()))
    assert set(calls) == {"env.fog_color", "env.fog_enabled", "env.fog_start", "env.fog_end",
                          "env.wind_heading", "env.wind_size", "env.wind_speed2", "env.cloud_texture"}


def test_mirror_readback_gate_detects_corrupt_emission(monkeypatch):
    original = env._refresh

    def corrupt(ted, records, index):
        writes = original(ted, records, index)
        # Simulate a writer losing a planned mirror after planning it.
        props = ted.find_all(TPROPS)[0]
        next(m for m in props.body.minis if m.mini_id == 0x0F).payload = f(999)
        return writes

    monkeypatch.setattr(env, "_refresh", corrupt)
    with pytest.raises(env.EnvSetRefusal) as exc:
        env.add_env(map_bytes(record()))
    assert exc.value.error_class == "readback-failed"


def test_record_readback_gate_detects_corrupt_emission(monkeypatch):
    original = env._refresh

    def corrupt(ted, records, index):
        writes = original(ted, records, index)
        records[index].body.minis[0].payload = b"lost\0"
        return writes

    monkeypatch.setattr(env, "_refresh", corrupt)
    with pytest.raises(env.EnvSetRefusal) as exc:
        env.add_env(map_bytes(record()))
    assert exc.value.error_class == "readback-failed"


@pytest.mark.parametrize("ident,value", [("08", math.nan), ("0b", math.inf), ("08", -math.inf)])
def test_nonfinite_sun_angle_has_named_refusal(ident, value):
    with pytest.raises(env.EnvSetRefusal) as exc:
        env.mirror_sun(map_bytes(record(**{ident: f(value)})))
    assert exc.value.error_class == "invalid-value"


def test_parse_roundtrip_gate_refuses_changed_decode(monkeypatch):
    raw = map_bytes(record())

    def corrupt_parse(data):
        ted = parse(data)
        ted.tail = b"bad"
        return ted

    monkeypatch.setattr(env, "parse", corrupt_parse)
    with pytest.raises(env.EnvSetRefusal) as exc:
        env.env_count(raw)
    assert exc.value.error_class == "structure-ambiguous"


def test_weather_readback_gate_detects_corrupt_emission(monkeypatch):
    original = env._weather_mask

    def corrupt(ted, records):
        expected = original(ted, records)
        ted.find_all((("c", 0), ("m", 4)))[0].payload = u(0)
        return expected

    monkeypatch.setattr(env, "_weather_mask", corrupt)
    with pytest.raises(env.EnvSetRefusal) as exc:
        env.load_tee(map_bytes(record()), chunk(6, record(1)))
    assert exc.value.error_class == "readback-failed"
