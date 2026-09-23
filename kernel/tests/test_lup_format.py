"""Tests for the LUP / Lua 5.0 bytecode reader and byte-exact writer.

All fixtures here are synthesized in-process via `lup_format.emit` -- no
shipped game bytes are checked in. The real-install-gated tests at the
bottom of this file sweep whatever *.LUA the local retail install actually
ships (skipped automatically when no install is configured, via this
repo's `foc_data` fixture convention in tools/tests/conftest.py).
"""
from __future__ import annotations

import pytest

from eaw_formats import lup_format as lup

_TEST_NUMBER = (0).to_bytes(8, "little")  # header's sanity-check double, stored/emitted verbatim


def _str(s: str) -> lup.LuaStr:
    if not s:
        return lup.LuaStr(b"", 0)
    raw = s.encode("latin-1") + b"\x00"
    return lup.LuaStr(raw, len(raw))


def _header(is_lup: bool = True) -> lup.Header:
    return lup.Header(
        signature=b"\x1bLup" if is_lup else b"\x1bLua",
        version=0x51 if is_lup else 0x50,
        endian=1,
        size_int=4,
        size_size_t=4,
        size_instr=4,
        size_op=6,
        size_a=8,
        size_b=9,
        size_c=9,
        size_number=8,
        test_number=_TEST_NUMBER,
    )


def _leaf_proto(name: str = "", *, petro_int: int | None = 0, constants=None, code=None,
                 maxstack: int = 2, protos=None) -> lup.Proto:
    return lup.Proto(
        name=_str(name),
        line_defined=1,
        petro_int=petro_int,
        nups=0,
        nparams=0,
        is_vararg=0,
        maxstack=maxstack,
        constants=constants or [],
        protos=protos or [],
        code=code or [],
    )


def _getglobal(a: int, bx: int) -> int:
    return lup.OP_GETGLOBAL | (bx << 6) | (a << 24)


def _gettable(a: int, b: int, c_is_const: bool, c_val: int) -> int:
    c = c_val | (0x100 if c_is_const else 0)
    return lup.OP_GETTABLE | (c << 6) | (b << 15) | (a << 24)


def _call(a: int) -> int:
    return lup.OP_CALL | (a << 24)


def _loadk(a: int, bx: int) -> int:
    return lup.OP_LOADK | (bx << 6) | (a << 24)


def _closure(a: int, bx: int) -> int:
    return lup.OP_CLOSURE | (bx << 6) | (a << 24)


# --------------------------------------------------------------------------
# Round-trip / header
# --------------------------------------------------------------------------
def test_lup_header_round_trips_byte_exact():
    header = _header(is_lup=True)
    proto = _leaf_proto("root", constants=[("string", _str("hello"))],
                         code=[_getglobal(0, 0), _call(0)], maxstack=1)
    data = lup.emit(header, proto)
    h2, p2 = lup.parse(data)
    assert h2.is_lup and h2.version == 0x51
    assert lup.emit(h2, p2) == data


def test_stock_lua_header_round_trips_without_petro_int():
    header = _header(is_lup=False)
    proto = _leaf_proto("root", petro_int=None, maxstack=1)
    data = lup.emit(header, proto)
    h2, p2 = lup.parse(data)
    assert not h2.is_lup and h2.version == 0x50
    assert p2.petro_int is None
    assert lup.emit(h2, p2) == data


def test_nested_protos_round_trip():
    grandchild = _leaf_proto("grand")
    child = _leaf_proto("child", protos=[grandchild])
    root = _leaf_proto("root", protos=[child])
    data = lup.emit(_header(), root)
    header, parsed = lup.parse(data)
    assert lup.count_protos(parsed) == 3
    assert lup.emit(header, parsed) == data


def test_mutation_moves_bytes_and_constant_offset_tracks_it():
    proto = _leaf_proto("root", constants=[("string", _str("short")), ("string", _str("second"))])
    header = _header()
    data = lup.emit(header, proto)
    h2, p2 = lup.parse(data)

    old = p2.constants[0][1]
    grown = lup.LuaStr(old.raw[:-1] + b"XYZ\x00", old.size + 3)
    p2.constants[0] = ("string", grown)
    out = lup.emit(h2, p2)

    assert len(out) == len(data) + 3
    first_diff = next(i for i, (x, y) in enumerate(zip(out, data)) if x != y)
    assert first_diff >= lup.constant_offset(p2, 0)


def test_constant_offset_out_of_range_raises_indexerror():
    proto = _leaf_proto("root", constants=[("string", _str("only"))])
    with pytest.raises(IndexError):
        lup.constant_offset(proto, 5)


# --------------------------------------------------------------------------
# Instruction field decoding
# --------------------------------------------------------------------------
def test_instr_fields_decodes_lua50_positions():
    # A hand-built GETGLOBAL R0,K0 ; LOADK R1,K1 ; CALL R0(R1) sequence,
    # decoded with the Lua-5.0 (not 5.1) bit positions.
    op, a, b, c, bx = lup._instr_fields(_getglobal(0, 0))
    assert (op, a, bx) == (lup.OP_GETGLOBAL, 0, 0)
    op, a, b, c, bx = lup._instr_fields(_loadk(1, 1))
    assert (op, a, bx) == (lup.OP_LOADK, 1, 1)
    op, a, b, c, bx = lup._instr_fields(_call(0))
    assert (op, a) == (lup.OP_CALL, 0)


def test_instruction_invariant_violations_empty_for_valid_tree():
    proto = _leaf_proto("root", constants=[("string", _str("g"))],
                         code=[_getglobal(0, 0), _call(0)], maxstack=1)
    assert lup.instruction_invariant_violations(proto) == []


def test_instruction_invariant_violations_flags_out_of_range_bx():
    # Bx=5 indexes past the single constant -- exactly the class of bug the
    # Lua 5.1-vs-5.0 operand-position mixup produces.
    proto = _leaf_proto("root", constants=[("string", _str("g"))],
                         code=[_getglobal(0, 5)], maxstack=1)
    violations = lup.instruction_invariant_violations(proto)
    assert violations and "Bx=5" in violations[0]


def test_instruction_invariant_violations_flags_register_over_maxstack():
    proto = _leaf_proto("root", code=[_call(9)], maxstack=1)
    violations = lup.instruction_invariant_violations(proto)
    assert violations and "A=9" in violations[0]


# --------------------------------------------------------------------------
# strings() / call_sites()
# --------------------------------------------------------------------------
def test_strings_recurses_into_nested_protos():
    child = _leaf_proto("child", constants=[("string", _str("nested"))])
    root = _leaf_proto("root", constants=[("string", _str("top")), ("number", (1.0, b"\0" * 8))],
                        protos=[child])
    assert lup.strings(root) == ["top", "nested"]


def test_call_sites_records_plain_global_callee():
    proto = _leaf_proto(
        "root",
        constants=[("string", _str("Sleep"))],
        code=[_getglobal(0, 0), _call(0)],
        maxstack=1,
    )
    sites = lup.call_sites(proto)
    assert len(sites) == 1
    site = sites[0]
    assert site["callee"] == "Sleep"
    assert site["op"] == "GETGLOBAL"
    assert site["base_origin"] is None
    assert site["pc"] == 1
    assert site["function_index"] == 0


def test_call_sites_records_dotted_gettable_callee_with_base_origin():
    # R0 = Gbl["Object"]; R1 = R0["Land"]; CALL R1  ->  callee "Object.Land"
    proto = _leaf_proto(
        "root",
        constants=[("string", _str("Object")), ("string", _str("Land"))],
        code=[_getglobal(0, 0), _gettable(1, 0, True, 1), _call(1)],
        maxstack=2,
    )
    sites = lup.call_sites(proto)
    assert len(sites) == 1
    site = sites[0]
    assert site["callee"] == "Object.Land"
    assert site["op"] == "GETTABLE"
    assert site["base_origin"] == "GETGLOBAL"


def test_call_sites_function_index_is_dfs_preorder_and_disambiguates_pc():
    def _proto(callee: str, protos=None) -> lup.Proto:
        # Every proto's CALL is at pc=1, so pc alone cannot tell these call
        # sites apart -- function_index must.
        return _leaf_proto(callee, constants=[("string", _str(callee))],
                            code=[_getglobal(0, 0), _call(0)], maxstack=1, protos=protos)

    grandchild = _proto("G_Call")
    child_a = _proto("A_Call", [grandchild])
    child_b = _proto("B_Call")
    root = _proto("Root_Call", [child_a, child_b])

    sites = lup.call_sites(root)
    by_callee = {s["callee"]: s for s in sites}
    assert by_callee["Root_Call"]["function_index"] == 0
    assert by_callee["A_Call"]["function_index"] == 1
    assert by_callee["G_Call"]["function_index"] == 2
    assert by_callee["B_Call"]["function_index"] == 3
    assert all(s["pc"] == 1 for s in sites)
    keys = {(s["function_index"], s["pc"]) for s in sites}
    assert len(keys) == len(sites) == 4
    assert [s["callee"] for s in sites] == ["Root_Call", "A_Call", "G_Call", "B_Call"]


def test_call_sites_clears_tracking_on_intervening_write():
    # GETGLOBAL R0,K0("Sleep"); LOADK R0,K1 (overwrites R0); CALL R0 ->
    # R0 no longer tracked, so no call site is recorded.
    proto = _leaf_proto(
        "root",
        constants=[("string", _str("Sleep")), ("number", (1.0, b"\0" * 8))],
        code=[_getglobal(0, 0), _loadk(0, 1), _call(0)],
        maxstack=1,
    )
    assert lup.call_sites(proto) == []


def test_closure_bx_indexes_nested_protos():
    child = _leaf_proto("child")
    root = _leaf_proto("root", code=[_closure(0, 0)], protos=[child], maxstack=1)
    assert lup.instruction_invariant_violations(root) == []


# --------------------------------------------------------------------------
# Error paths
# --------------------------------------------------------------------------
def test_bad_signature_raises_luperror():
    data = lup.emit(_header(), _leaf_proto("root"))
    bad = b"XXXX" + data[4:]
    with pytest.raises(lup.LupError):
        lup.parse(bad)


def test_wrong_version_for_signature_raises_luperror():
    data = bytearray(lup.emit(_header(is_lup=True), _leaf_proto("root")))
    data[4] = 0x50  # stock-Lua version byte under a LUP signature
    with pytest.raises(lup.LupError):
        lup.parse(bytes(data))


def test_unsupported_endianness_raises_luperror():
    data = bytearray(lup.emit(_header(), _leaf_proto("root")))
    data[5] = 0  # big-endian byte; this reader only accepts little-endian (1)
    with pytest.raises(lup.LupError):
        lup.parse(bytes(data))


def test_trailing_bytes_raises_luperror():
    data = lup.emit(_header(), _leaf_proto("root"))
    with pytest.raises(lup.LupError):
        lup.parse(data + b"\x00")


def test_truncated_data_raises_luperror():
    data = lup.emit(_header(), _leaf_proto("root", constants=[("string", _str("hi"))]))
    with pytest.raises(lup.LupError):
        lup.parse(data[:-2])


def test_bad_constant_type_byte_raises_luperror():
    # Empty proto name so its on-disk size is just the 4-byte length-prefix
    # int (0) with no raw bytes, keeping the offset arithmetic below simple.
    data = bytearray(lup.emit(_header(), _leaf_proto("", constants=[("string", _str("x"))])))
    # Locate the constant's type-tag byte (root proto, LUP header, empty
    # name, no locals/upvalues/lines): header(22) + name-size-int(4) +
    # line_defined(4) + petro_int(4) + nups/nparams/is_vararg/maxstack(4) +
    # lines-count(4) + locals-count(4) + upvalues-count(4) +
    # constants-count(4) = 54, then the type byte.
    type_byte_offset = 22 + 4 + 4 + 4 + 4 + 4 + 4 + 4 + 4
    assert data[type_byte_offset] == lup.TSTRING
    data[type_byte_offset] = 0x7F  # not a recognized constant type tag
    with pytest.raises(lup.LupError):
        lup.parse(bytes(data))


def test_emit_missing_petro_int_on_lup_raises_luperror():
    proto = _leaf_proto("root", petro_int=None)
    with pytest.raises(lup.LupError):
        lup.emit(_header(is_lup=True), proto)


# --------------------------------------------------------------------------
# Real-install sweep (auto-skips without a configured retail install; see
# tools/tests/conftest.py's `install`/`foc_data` fixtures).
# --------------------------------------------------------------------------
def test_lua_scripts_in_config_meg_round_trip_when_lup_or_lua50(foc_data):
    from eaw_formats import meg_format as M

    config = foc_data / "config.meg"
    if not config.exists():
        pytest.skip("config.meg not present under the configured install")
    arch = M.parse(config.read_bytes())
    lua_entries = [e for e in arch.entries if e.name.upper().endswith(".LUA")]
    if not lua_entries:
        pytest.skip("no .LUA entries found in config.meg")

    checked = 0
    for entry in lua_entries:
        raw = arch.read(entry)
        if raw[:4] not in (b"\x1bLup", b"\x1bLua"):
            continue  # plain Lua source under this layer -- not this module's concern
        header, proto = lup.parse(raw)  # must not raise
        assert lup.emit(header, proto) == raw
        assert lup.instruction_invariant_violations(proto) == []
        checked += 1
    if checked == 0:
        pytest.skip("no LUP/Lua-5.0 bytecode .LUA entries found (this layer ships plain source)")
