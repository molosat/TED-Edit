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
    # Lua 5.0 RK encoding (lcode.c luaK_exp2RK): constant k is stored as
    # k + MAXSTACK (250); a value below MAXSTACK names a register. The 0x100
    # bit test is Lua 5.1's BITRK and does not apply here.
    c = c_val + 250 if c_is_const else c_val
    return lup.OP_GETTABLE | (c << 6) | (b << 15) | (a << 24)


def _call(a: int) -> int:
    return lup.OP_CALL | (a << 24)


def _abc(op: int, a: int, b: int = 0, c: int = 0) -> int:
    return op | (c << 6) | (b << 15) | (a << 24)


def _asbx(op: int, a: int, sbx: int) -> int:
    return op | ((sbx + lup.MAXARG_SBX) << 6) | (a << 24)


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


def test_call_sites_gettable_constant_uses_lua50_rk_offset():
    # Minimal fixture shaped like GalacticFreeStore's MoveUnit/On_Unit_Service:
    #   R1 = Gbl["FreeStore"]; R1 = R1["Move_Object"]; CALL R1   (K9, K10)
    #   R1 = Gbl["object_type"]; R1 = R1["Is_Hero"]; CALL R1     (K1, K3)
    # Under the Lua 5.1 BITRK rule, C=260 (250+10) reads as K[4] and C=253
    # (250+3) reads as register 253, so the first site came out as
    # "FreeStore.Find_Custom_Target" and the second vanished.
    names = ["dest_target", "object_type", "Get_Type", "Is_Hero", "Find_Custom_Target",
             "TestValid", "Is_Transport", "Find_Ground_Unit_Target", "Find_Space_Unit_Target",
             "FreeStore", "Move_Object"]
    proto = _leaf_proto(
        "root",
        constants=[("string", _str(n)) for n in names],
        code=[_getglobal(1, 9), _gettable(1, 1, True, 10), _call(1),
              _getglobal(1, 1), _gettable(1, 1, True, 3), _call(1)],
        maxstack=2,
    )
    assert _gettable(1, 1, True, 10) >> 6 & 0x1FF == 260
    assert [s["callee"] for s in lup.call_sites(proto)] == ["FreeStore.Move_Object", "object_type.Is_Hero"]
    assert lup.instruction_invariant_violations(proto) == []


def test_call_sites_gettable_register_key_is_not_a_field_name():
    # R0 = Gbl["T"]; R1 = R0[R0]; CALL R1 -- a register key (C < MAXSTACK) is
    # not a constant field name, so no call site is recorded.
    proto = _leaf_proto("root", constants=[("string", _str("T"))],
                         code=[_getglobal(0, 0), _gettable(1, 0, False, 0), _call(1)], maxstack=2)
    assert lup.call_sites(proto) == []


def test_instruction_invariant_violations_flags_rk_operand_in_gap_or_past_constants():
    # maxstack=2, one constant: C=5 is neither a register (< 2) nor a
    # constant (>= 250); C=251 is constant index 1, past the table.
    proto = _leaf_proto("root", constants=[("string", _str("T"))],
                         code=[_getglobal(0, 0), _gettable(1, 0, False, 5), _gettable(1, 0, True, 1)],
                         maxstack=2)
    violations = lup.instruction_invariant_violations(proto)
    assert len(violations) == 2
    assert "RK C=5" in violations[0] and "RK C=251" in violations[1]


def test_call_sites_call_result_register_is_not_the_callee_name():
    # Find_Hint(x).Get_Position():
    #   R0 = Gbl["Find_Hint"]; R1 = K1; CALL R0 B=2 C=2 (R0 := result)
    #   R0 = R0["Get_Position"]; CALL R0
    # R0 holds Find_Hint's *result* after the first CALL, so the second call
    # is not "Find_Hint.Get_Position".
    proto = _leaf_proto(
        "root",
        constants=[("string", _str("Find_Hint")), ("string", _str("x")), ("string", _str("Get_Position"))],
        code=[_getglobal(0, 0), _loadk(1, 1), _abc(lup.OP_CALL, 0, 2, 2),
              _gettable(0, 0, True, 2), _call(0)],
        maxstack=2,
    )
    assert [s["callee"] for s in lup.call_sites(proto)] == ["Find_Hint"]


def test_call_sites_call_clears_every_register_from_a_up():
    # R3 = Gbl["player"]; R0 = Gbl["pairs"]; R1 = Gbl["t"]; CALL R0 B=2 C=5
    # (R0..R3 := results); R4 = R3["Is_Category"]; CALL R4
    # -- R3 is `pairs`' fourth result, not the stale global "player".
    proto = _leaf_proto(
        "root",
        constants=[("string", _str(n)) for n in ("player", "pairs", "t", "Is_Category")],
        code=[_getglobal(3, 0), _getglobal(0, 1), _getglobal(1, 2), _abc(lup.OP_CALL, 0, 2, 5),
              _gettable(4, 3, True, 3), _call(4)],
        maxstack=5,
    )
    assert [s["callee"] for s in lup.call_sites(proto)] == ["pairs"]


def test_call_sites_tforprep_clears_loop_variable_registers():
    # `for k, v in t do v.Move_To() end` laid out as Lua 5.0's forbody emits it,
    # with R3 left holding a stale global from earlier code:
    #   0 GETGLOBAL R3 "player"   1 GETGLOBAL R0 "t"
    #   2 TFORPREP  R0 -> 5       (jumps forward to TFORLOOP)
    #   3 GETTABLE  R4 R3 "Move_To"   4 CALL R4      (loop body)
    #   5 TFORLOOP  R0 C=1        (fills k, v = R2, R3; exits past the JMP)
    #   6 JMP       -> 3          7 RETURN
    # The body only ever runs after TFORLOOP has written R3, so R3 is `v`.
    proto = _leaf_proto(
        "root",
        constants=[("string", _str(n)) for n in ("player", "t", "Move_To")],
        code=[_getglobal(3, 0), _getglobal(0, 1), _asbx(lup.OP_TFORPREP, 0, 2),
              _gettable(4, 3, True, 2), _abc(lup.OP_CALL, 4, 1, 1),
              _abc(lup.OP_TFORLOOP, 0, 0, 1), _asbx(lup.OP_JMP, 0, -4), _abc(lup.OP_RETURN, 0, 1)],
        maxstack=5,
    )
    assert lup.call_sites(proto) == []
    assert lup.instruction_invariant_violations(proto) == []


def test_call_sites_test_fall_through_reads_the_target_register():
    # `local f = FreeStore; local cond = Condition; f = cond and f.Move_Object()`
    # as Lua 5.0 emits it (TEST's A is f's register, patched in by exp2reg):
    #   0 GETGLOBAL R0 "FreeStore"   1 GETGLOBAL R1 "Condition"
    #   2 TEST R0 R1 C=0   3 JMP -> 7   (cond false: R0 := cond, jump)
    #   4 GETTABLE R2 R0 "Move_Object"   5 CALL R2   6 MOVE R0 R2   7 RETURN
    # The fall-through path reads R0 (still FreeStore) before refilling it.
    proto = _leaf_proto(
        "root",
        constants=[("string", _str(n)) for n in ("FreeStore", "Condition", "Move_Object")],
        code=[_getglobal(0, 0), _getglobal(1, 1), _abc(lup.OP_TEST, 0, 1, 0), _asbx(lup.OP_JMP, 0, 3),
              _gettable(2, 0, True, 2), _abc(lup.OP_CALL, 2, 1, 2), _abc(lup.OP_MOVE, 0, 2),
              _abc(lup.OP_RETURN, 0, 1)],
        maxstack=3,
    )
    assert [s["callee"] for s in lup.call_sites(proto)] == ["FreeStore.Move_Object"]


def test_call_sites_test_on_its_own_register_keeps_the_name():
    # `local t = FreeStore; if t then t.Move_Object() end`, t in R0:
    #   0 GETGLOBAL R0 "FreeStore"   1 TEST R0 R0 C=0   2 JMP -> 5
    #   3 GETTABLE R1 R0 "Move_Object"   4 CALL R1   5 RETURN
    # TEST R0 R0 leaves R0 unchanged on both paths, so R0 is still FreeStore.
    proto = _leaf_proto(
        "root",
        constants=[("string", _str("FreeStore")), ("string", _str("Move_Object"))],
        code=[_getglobal(0, 0), _abc(lup.OP_TEST, 0, 0, 0), _asbx(lup.OP_JMP, 0, 2),
              _gettable(1, 0, True, 1), _abc(lup.OP_CALL, 1, 1, 1), _abc(lup.OP_RETURN, 0, 1)],
        maxstack=2,
    )
    assert [s["callee"] for s in lup.call_sites(proto)] == ["FreeStore.Move_Object"]


def test_call_sites_forloop_clears_its_three_control_registers():
    # 0 GETGLOBAL R2 "Sleep"   1 FORLOOP R0 -> 2 (sBx 0)   2 CALL R2   3 RETURN
    # FORLOOP may coerce the step in R(A+2) = R2 in place, so R2 is no longer
    # the global it was loaded with.
    proto = _leaf_proto(
        "root",
        constants=[("string", _str("Sleep"))],
        code=[_getglobal(2, 0), _asbx(lup.OP_FORLOOP, 0, 0), _abc(lup.OP_CALL, 2, 1, 1),
              _abc(lup.OP_RETURN, 0, 1)],
        maxstack=3,
    )
    assert lup.call_sites(proto) == []


def test_instruction_invariant_violations_flags_missing_or_bad_upvalue_descriptors():
    # A child with 2 upvalues needs 2 MOVE/GETUPVAL descriptor words after
    # its CLOSURE (ldebug.c checks the same): one short, one of the wrong kind.
    child = _leaf_proto("child")
    child.nups = 2
    short = _leaf_proto("root", code=[_closure(0, 0), _abc(lup.OP_MOVE, 0, 0)], protos=[child], maxstack=1)
    violations = lup.instruction_invariant_violations(short)
    assert len(violations) == 1 and "upvalue descriptor" in violations[0]
    wrong = _leaf_proto("root", code=[_closure(0, 0), _abc(lup.OP_MOVE, 0, 0), _loadk(0, 0)],
                        constants=[("string", _str("k"))], protos=[child], maxstack=1)
    violations = lup.instruction_invariant_violations(wrong)
    assert len(violations) == 1 and "upvalue descriptor" in violations[0]
    ok = _leaf_proto("root", code=[_closure(0, 0), _abc(lup.OP_MOVE, 0, 0), _abc(lup.OP_GETUPVAL, 0, 0)],
                     protos=[child], maxstack=1)
    assert lup.instruction_invariant_violations(ok) == []


def test_call_sites_skips_closure_upvalue_descriptors():
    # `Sleep(function() return up end)` where `up` is the caller's local R2:
    #   0 GETGLOBAL R0 "Sleep"   1 CLOSURE R1 proto0 (1 upvalue)
    #   2 MOVE 0 R2   (upvalue descriptor, not an instruction: A is always 0)
    #   3 CALL R0 B=2 C=1
    # The VM skips the descriptor, so R0 still holds Sleep.
    child = _leaf_proto("child")
    child.nups = 1
    proto = _leaf_proto(
        "root",
        constants=[("string", _str("Sleep"))],
        code=[_getglobal(0, 0), _closure(1, 0), _abc(lup.OP_MOVE, 0, 2), _abc(lup.OP_CALL, 0, 2, 1)],
        maxstack=3,
        protos=[child],
    )
    assert [s["callee"] for s in lup.call_sites(proto)] == ["Sleep"]


@pytest.mark.parametrize("op, a, b, clobbered", [
    ("OP_SELF", 0, 5, 1),     # SELF writes R(A) and R(A+1)
    ("OP_LOADNIL", 0, 2, 1),  # LOADNIL writes R(A)..R(B)
    ("OP_CLOSURE", 1, 0, 1),  # CLOSURE writes R(A)
])
def test_call_sites_clears_every_register_an_instruction_writes(op, a, b, clobbered):
    # R1 = Gbl["Sleep"]; <op writing R1>; CALL R1 -> no call site.
    proto = _leaf_proto(
        "root",
        constants=[("string", _str("Sleep"))],
        code=[_getglobal(clobbered, 0), _abc(getattr(lup, op), a, b), _call(clobbered)],
        maxstack=6,
        protos=[_leaf_proto("child")],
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
