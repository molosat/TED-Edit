"""LUP / Lua 5.0 bytecode reader and byte-exact writer.

LUP is EaW/FoC's Petroglyph-variant Lua 5.0 bytecode: a stock Lua 5.0 dumped
chunk (see Lua 5.0's `lundump.c`/`lopcodes.h`) with one extra 32-bit int
threaded into every function record. Stock Lua 5.0 bytecode (no extra int)
is also accepted -- the two dialects share every other field and are told
apart by the header signature/version bytes.

Header layout (22 bytes, little-endian):
    4  signature        b"\\x1bLup" (EaW/FoC) or b"\\x1bLua" (stock Lua 5.0)
    1  version           0x51 for LUP, 0x50 for stock Lua 5.0
    1  endianness        1 = little (the only value this reader accepts)
    1  size_int          sizeof(int) on the writing platform (4)
    1  size_size_t       sizeof(size_t) on the writing platform (4)
    1  size_instr        sizeof(Instruction) (4)
    1  size_op           opcode field width, bits (6)
    1  size_a            A field width, bits (8)
    1  size_b            B field width, bits (9)
    1  size_c            C field width, bits (9)
    1  size_number       sizeof(lua_Number) on disk (8)
    8  test_number       raw bytes of the header's sanity-check double

`emit` never re-derives this header: it writes back exactly the 22 bytes
that were read (`Header.test_number` stores the raw 8-byte payload, not a
decoded float), so a file with an unusual-but-self-consistent header
round-trips unchanged.

Read order for a Proto (a Lua function prototype), all integers
little-endian 4-byte signed:
    String   name
    Int      line_defined
    [if LUP] Int petro_int          -- opaque per-function counter; stored
                                        and re-emitted verbatim, never
                                        regenerated
    Byte     nups
    Byte     nparams
    Byte     is_vararg
    Byte     maxstack
    Lines:     Int n, then n x Int
    Locals:    Int n, then n x (String name, Int startpc, Int endpc)
    Upvalues:  Int n, then n x String
    Constants: Int n, then n x (Byte type; TNIL=0 nothing; TBOOLEAN=1 Byte;
               TNUMBER=3 8-byte little-endian double; TSTRING=4 String)
    Functions: Int n, then n x Proto (recursive)
    Instructions: Int n, then n x Int (raw 4-byte instruction words)

Strings: an Int size, then `size` raw bytes (which include a trailing NUL
when non-empty -- an empty/omitted string is a bare `Int 0`). The raw bytes
are stored verbatim in `LuaStr.raw`/`LuaStr.size` and never recomputed, so
this reader/writer round-trips both a size-0 empty string and a size-1
lone-NUL string distinctly (`.text` decodes with latin-1 for display only
and is never used to reconstruct bytes).

Lua 5.0 instruction word layout (`lopcodes.h`: SIZE_OP=6, SIZE_C=9, SIZE_B=9,
SIZE_A=8, SIZE_Bx=18; POS_C=6, POS_B=15, POS_A=24, POS_Bx=6). This is *not*
the Lua 5.1 layout (POS_A=6, POS_C=14, POS_B=23): decoding Lua 5.0/LUP words
with the 5.1 positions produces operands well outside the constant table /
maxstack bounds, which is exactly what `instruction_invariant_violations`
checks for.
    op = i & 0x3F           (bits 0-5,   POS_C's base)
    C  = (i >> 6)  & 0x1FF  (bits 6-14)
    B  = (i >> 15) & 0x1FF  (bits 15-23)
    A  = (i >> 24) & 0xFF   (bits 24-31)
    Bx = (i >> 6)  & 0x3FFFF (bits 6-23, used by LOADK/GETGLOBAL/SETGLOBAL/CLOSURE)
    sBx = Bx - MAXARG_SBX   (MAXARG_SBX = (2**18-1)>>1 = 131071; signed jump
                             offset form, used by JMP/FORLOOP/FORPREP -- not
                             needed by call_sites, provided as a module
                             constant for completeness)
Field widths (8/9/9 for A/B/C) are unchanged from the 5.1 layout; only the
bit positions differ. RK operands (GETTABLE C; SETTABLE B and C; SELF C;
ADD/SUB/MUL/DIV/POW B and C; EQ/LT/LE B and C): the raw 9-bit field `x` names
register `x` when `x < MAXSTACK` and constant `x - MAXSTACK` otherwise, with
Lua 5.0's `MAXSTACK = 250` (llimits.h; lvm.c's `RKB`/`RKC`, lcode.c's
`luaK_exp2RK`). This is *not* Lua 5.1's `BITRK` rule (`x & 0x100` marks a
constant, index `x & 0xFF`): reading 5.0 operands with the 5.1 rule treats
constants 0-5 (x = 250..255) as registers and shifts every other constant
index down by 6, so a dotted callee gets the field name six constants too
early. Measured over 454 distinct bytecode scripts (retail FoC, base EaW and a
2018 FoC test build): under the 5.0 rule, all 20,718 RK operands are either a
register below the proto's maxstack or a constant within its constant table;
the 5.1 rule would put 3,638 of them in registers at or above maxstack.

Opcode table (numeric values only; full semantics are not implemented beyond
what `call_sites` needs):
    0 MOVE, 1 LOADK, 2 LOADBOOL, 3 LOADNIL, 4 GETUPVAL, 5 GETGLOBAL,
    6 GETTABLE, 7 SETGLOBAL, 8 SETUPVAL, 9 SETTABLE, 10 NEWTABLE, 11 SELF,
    12 ADD, 13 SUB, 14 MUL, 15 DIV, 16 POW, 17 UNM, 18 NOT, 19 CONCAT,
    20 JMP, 21 EQ, 22 LT, 23 LE, 24 TEST, 25 CALL, 26 TAILCALL, 27 RETURN,
    28 FORLOOP, 29 TFORLOOP, 30 TFORPREP, 31 SETLIST, 32 SETLISTO, 33 CLOSE,
    34 CLOSURE. Opcodes beyond CLOSURE are not needed by this module and are
    not enumerated.

A separate LUP converter converts EaW/FoC LUP <-> stock Lua 5.0 on disk; this module is an
independent decoder/encoder and does not shell out to it.

``call_sites`` limitations (deliberately simple / linear, no control-flow
analysis):
  - Per-proto register tracking of "this register currently holds a named
    global or a dotted global.field path" is maintained by a single linear
    scan over the instruction stream in program order. There is no handling
    of jumps, loops, or basic blocks: a register's tracked name from one
    point in a loop is assumed to still be live at the next linear
    instruction, which is correct for straight-line code but can be wrong
    across backward jumps that re-enter with a different register state.
  - GETGLOBAL (op 5): `R(A) = Gbl[Kst(Bx)]` -- if the constant at Bx is a
    string, track `A -> that name`.
  - GETTABLE (op 6): `R(A) = R(B)[RK(C)]` -- if RK(C) is a constant string
    (C >= RK_CONST_BASE, constant index C - RK_CONST_BASE; see above)
    and R(B) is currently tracked, track `A -> "<tracked>.<field>"`;
    otherwise A's tracking (if any) is cleared.
  - CALL (op 25): `R(A)(...)` -- if A is tracked at this point, record
    `{"callee": tracked_name, "pc": index, "function_index": ...,
    "op": producing_op, "base_origin": base_producing_op | None}`, where
    `producing_op` is `"GETGLOBAL"` or `"GETTABLE"` (whichever instruction
    last set A's tracking) and `base_origin` is the op that produced the
    *base* register of a dotted (GETTABLE) callee (`None` for a plain
    GETGLOBAL callee). After recording, CALL clears the tracking of every
    register from A up: its results overwrite R(A).., and the argument slots
    above them are dead temporaries. So in `Find_Hint(x).Get_Position()` the
    second callee is untracked (it is a method looked up on a call result),
    not "Find_Hint.Get_Position".
  - Every other instruction clears the tracking of each register it writes
    (Lua 5.0 lvm.c): R(A) for MOVE, LOADK, LOADBOOL, GETUPVAL, NEWTABLE,
    ADD..CONCAT and CLOSURE; R(A)..R(B) for LOADNIL; R(A) and R(A+1) for SELF;
    R(A)..R(A+2) for FORLOOP (it coerces the limit and step in place); R(A+2)
    up for TFORLOOP; and R(A) up for TFORPREP. TFORPREP jumps forward to
    TFORLOOP, which fills the generic-for loop variables before the body runs,
    so the linear scan must clear them at TFORPREP, before it reaches the
    body. TEST copies R(B) into R(A) on its jump path only, so it writes
    nothing on the fall-through path the linear scan follows: with A == B (a
    plain `if t then`) R(A) is unchanged on both paths, and with A != B (an
    and/or value) the fall-through path may still read R(A) -- `f = cond and
    f.Move_Object()` looks up f's register before filling it -- so the scan
    keeps R(A)'s tracking at TEST. At TEST's jump target R(A) holds R(B)'s
    value, which this linear model does not merge in (the no-control-flow
    limitation above): after `f = cond or f`, whose fall-through path leaves
    R(A) alone, the scan still names R(A) as f. Clearing is the conservative
    action even where the written value is not global-ish (ADD etc.).
    SETGLOBAL, SETTABLE, SETUPVAL, JMP, EQ, LT, LE, TEST, TAILCALL, RETURN,
    SETLIST, SETLISTO and CLOSE write no register on the path this model
    follows.
  - CLOSURE is followed by one upvalue descriptor per upvalue of the new
    function (a MOVE or GETUPVAL whose A is always 0, lparser.c pushclosure);
    the VM skips them (lvm.c OP_CLOSURE), so call_sites skips them too rather
    than reading them as writes to R0. instruction_invariant_violations checks
    that the descriptors are present and are MOVE or GETUPVAL, as ldebug.c's
    checker does.
  - Recurses into nested protos independently (each proto has its own
    register file in real Lua; this module never conflates a parent's
    tracked registers with a child's).

``function_index`` (used by `call_sites`) numbers the proto tree in DFS
pre-order: the root proto is 0, then each nested proto is numbered in
`proto.protos` list order, descending into a child fully before its next
sibling. `pc` is only unique within one proto (it resets to 0 in every
prototype), so the pair `(function_index, pc)` is what identifies exactly
one call site within a whole script.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

# --- opcode numbers actually referenced by this module -------------------
OP_MOVE = 0
OP_LOADK = 1
OP_LOADNIL = 3
OP_GETUPVAL = 4
OP_GETGLOBAL = 5
OP_GETTABLE = 6
OP_SETGLOBAL = 7
OP_SELF = 11
OP_JMP = 20
OP_TEST = 24
OP_CALL = 25
OP_RETURN = 27
OP_FORLOOP = 28
OP_TFORLOOP = 29
OP_TFORPREP = 30
OP_CLOSURE = 34

# Opcodes whose only register write is R(A) (used by call_sites' simple
# per-register tracking model; see module docstring).
_WRITES_A = frozenset({0, 1, 2, 4, 10, 12, 13, 14, 15, 16, 17, 18, 19})

TNIL = 0
TBOOLEAN = 1
TNUMBER = 3
TSTRING = 4

HEADER_SIZE = 22
MAXARG_SBX = (2**18 - 1) >> 1  # 131071
# Lua 5.0 MAXSTACK: an RK operand x >= this names constant x - RK_CONST_BASE,
# otherwise register x (see the module docstring).
RK_CONST_BASE = 250
# Lua 5.0 opcodes with RK operands, and which of their B/C fields are RK.
_RK_FIELDS = {6: "C", 9: "BC", 11: "C", 12: "BC", 13: "BC", 14: "BC", 15: "BC", 16: "BC",
              21: "BC", 22: "BC", 23: "BC"}
_U32_MASK = (1 << 32) - 1


class LupError(Exception):
    """Raised on malformed/truncated/unsupported LUP or Lua 5.0 data."""


@dataclass
class Header:
    signature: bytes
    version: int
    endian: int
    size_int: int
    size_size_t: int
    size_instr: int
    size_op: int
    size_a: int
    size_b: int
    size_c: int
    size_number: int
    test_number: bytes  # raw 8 bytes, verbatim from the file

    @property
    def is_lup(self) -> bool:
        return self.signature == b"\x1bLup"


@dataclass
class LuaStr:
    """A Lua string constant/name as stored on disk.

    `raw` is the exact byte payload written after the length-prefix Int
    (including a trailing NUL for non-empty strings). `size` is the exact
    length-prefix Int that was read; `emit` writes both verbatim and never
    recomputes either from the other.
    """

    raw: bytes
    size: int

    @property
    def text(self) -> str:
        """Display-only decode; never used to reconstruct bytes."""
        body = self.raw[:-1] if self.raw.endswith(b"\x00") else self.raw
        return body.decode("latin-1")


@dataclass
class Proto:
    name: LuaStr
    line_defined: int
    petro_int: int | None
    nups: int
    nparams: int
    is_vararg: int
    maxstack: int
    lines: list[int] = field(default_factory=list)
    locals: list[tuple[LuaStr, int, int]] = field(default_factory=list)
    upvalues: list[LuaStr] = field(default_factory=list)
    constants: list[tuple[str, object]] = field(default_factory=list)
    protos: "list[Proto]" = field(default_factory=list)
    code: list[int] = field(default_factory=list)


# --------------------------------------------------------------------------
# Reader
# --------------------------------------------------------------------------
class _Reader:
    def __init__(self, data: bytes, offset: int):
        self.data = data
        self.pos = offset

    def read(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.data):
            raise LupError(f"unexpected end of data at offset {self.pos} reading {n} bytes")
        out = self.data[self.pos:end]
        self.pos = end
        return out

    def read_byte(self) -> int:
        return self.read(1)[0]

    def read_int(self) -> int:
        (v,) = struct.unpack_from("<i", self.read(4))
        return v

    def read_number_raw(self) -> bytes:
        return self.read(8)

    def read_string(self) -> LuaStr:
        size = self.read_int()
        raw = self.read(size) if size > 0 else b""
        return LuaStr(raw, size)


def _read_header(r: _Reader) -> Header:
    sig = r.read(4)
    version = r.read_byte()
    endian = r.read_byte()
    size_int = r.read_byte()
    size_size_t = r.read_byte()
    size_instr = r.read_byte()
    size_op = r.read_byte()
    size_a = r.read_byte()
    size_b = r.read_byte()
    size_c = r.read_byte()
    size_number = r.read_byte()
    test_number = r.read_number_raw()

    if sig not in (b"\x1bLup", b"\x1bLua"):
        raise LupError(f"bad LUP/Lua signature: {sig!r}")
    is_lup = sig == b"\x1bLup"
    expect_version = 0x51 if is_lup else 0x50
    if version != expect_version:
        raise LupError(
            f"bad version for signature {sig!r}: expected 0x{expect_version:02x}, got 0x{version:02x}"
        )
    if endian != 1:
        raise LupError(f"unsupported endianness byte: {endian} (only little-endian=1 is supported)")

    return Header(
        signature=sig,
        version=version,
        endian=endian,
        size_int=size_int,
        size_size_t=size_size_t,
        size_instr=size_instr,
        size_op=size_op,
        size_a=size_a,
        size_b=size_b,
        size_c=size_c,
        size_number=size_number,
        test_number=test_number,
    )


def _read_lines(r: _Reader) -> list[int]:
    n = r.read_int()
    return [r.read_int() for _ in range(n)]


def _read_locals(r: _Reader) -> list[tuple[LuaStr, int, int]]:
    n = r.read_int()
    out = []
    for _ in range(n):
        name = r.read_string()
        start_pc = r.read_int()
        end_pc = r.read_int()
        out.append((name, start_pc, end_pc))
    return out


def _read_upvalues(r: _Reader) -> list[LuaStr]:
    n = r.read_int()
    return [r.read_string() for _ in range(n)]


def _read_constants(r: _Reader) -> list[tuple[str, object]]:
    n = r.read_int()
    out: list[tuple[str, object]] = []
    for _ in range(n):
        t = r.read_byte()
        if t == TNUMBER:
            raw8 = r.read_number_raw()
            (value,) = struct.unpack("<d", raw8)
            out.append(("number", (value, raw8)))
        elif t == TSTRING:
            out.append(("string", r.read_string()))
        elif t == TBOOLEAN:
            b = r.read_byte()
            out.append(("boolean", b != 0))
        elif t == TNIL:
            out.append(("nil", None))
        else:
            raise LupError(f"bad constant type byte: {t}")
    return out


def _read_instructions(r: _Reader) -> list[int]:
    n = r.read_int()
    out = []
    for _ in range(n):
        (v,) = struct.unpack_from("<I", r.read(4))
        out.append(v)
    return out


def _read_proto(r: _Reader, is_lup: bool) -> Proto:
    name = r.read_string()
    line_defined = r.read_int()
    petro_int = r.read_int() if is_lup else None
    nups = r.read_byte()
    nparams = r.read_byte()
    is_vararg = r.read_byte()
    maxstack = r.read_byte()
    lines = _read_lines(r)
    locs = _read_locals(r)
    upvalues = _read_upvalues(r)
    constants = _read_constants(r)
    n_protos = r.read_int()
    protos = [_read_proto(r, is_lup) for _ in range(n_protos)]
    code = _read_instructions(r)
    return Proto(
        name=name,
        line_defined=line_defined,
        petro_int=petro_int,
        nups=nups,
        nparams=nparams,
        is_vararg=is_vararg,
        maxstack=maxstack,
        lines=lines,
        locals=locs,
        upvalues=upvalues,
        constants=constants,
        protos=protos,
        code=code,
    )


def parse(data: bytes) -> tuple[Header, Proto]:
    r = _Reader(data, 0)
    header = _read_header(r)
    proto = _read_proto(r, header.is_lup)
    if r.pos != len(data):
        trailing = len(data) - r.pos
        raise LupError(f"trailing bytes after root proto: {trailing} byte(s) unconsumed")
    return header, proto


# --------------------------------------------------------------------------
# Writer
# --------------------------------------------------------------------------
class _Writer:
    def __init__(self):
        self.chunks: list[bytes] = []

    def write(self, b: bytes) -> None:
        self.chunks.append(b)

    def write_byte(self, v: int) -> None:
        self.chunks.append(bytes((v & 0xFF,)))

    def write_int(self, v: int) -> None:
        self.chunks.append(struct.pack("<i", v))

    def write_string(self, s: LuaStr) -> None:
        self.write_int(s.size)
        self.write(s.raw)

    def getvalue(self) -> bytes:
        return b"".join(self.chunks)


def _write_header(w: _Writer, h: Header) -> None:
    w.write(h.signature)
    w.write_byte(h.version)
    w.write_byte(h.endian)
    w.write_byte(h.size_int)
    w.write_byte(h.size_size_t)
    w.write_byte(h.size_instr)
    w.write_byte(h.size_op)
    w.write_byte(h.size_a)
    w.write_byte(h.size_b)
    w.write_byte(h.size_c)
    w.write_byte(h.size_number)
    w.write(h.test_number)


def _write_lines(w: _Writer, lines: list[int]) -> None:
    w.write_int(len(lines))
    for v in lines:
        w.write_int(v)


def _write_locals(w: _Writer, locs: list[tuple[LuaStr, int, int]]) -> None:
    w.write_int(len(locs))
    for name, start_pc, end_pc in locs:
        w.write_string(name)
        w.write_int(start_pc)
        w.write_int(end_pc)


def _write_upvalues(w: _Writer, ups: list[LuaStr]) -> None:
    w.write_int(len(ups))
    for u in ups:
        w.write_string(u)


def _write_constants(w: _Writer, constants: list[tuple[str, object]]) -> None:
    w.write_int(len(constants))
    for t, v in constants:
        if t == "number":
            w.write_byte(TNUMBER)
            _, raw8 = v
            w.write(raw8)
        elif t == "string":
            w.write_byte(TSTRING)
            w.write_string(v)
        elif t == "boolean":
            w.write_byte(TBOOLEAN)
            w.write_byte(1 if v else 0)
        elif t == "nil":
            w.write_byte(TNIL)
        else:
            raise LupError(f"bad constant type tag: {t!r}")


def _write_instructions(w: _Writer, code: list[int]) -> None:
    w.write_int(len(code))
    for v in code:
        w.write(struct.pack("<I", v & _U32_MASK))


def _write_proto(w: _Writer, p: Proto, is_lup: bool) -> None:
    w.write_string(p.name)
    w.write_int(p.line_defined)
    if is_lup:
        if p.petro_int is None:
            raise LupError(
                "proto has no petro_int but header is LUP; emit() never regenerates it -- "
                "did you forget to set petro_int on a hand-built or mutated Proto?"
            )
        w.write_int(p.petro_int)
    w.write_byte(p.nups)
    w.write_byte(p.nparams)
    w.write_byte(p.is_vararg)
    w.write_byte(p.maxstack)
    _write_lines(w, p.lines)
    _write_locals(w, p.locals)
    _write_upvalues(w, p.upvalues)
    _write_constants(w, p.constants)
    w.write_int(len(p.protos))
    for child in p.protos:
        _write_proto(w, child, is_lup)
    _write_instructions(w, p.code)


def emit(header: Header, proto: Proto) -> bytes:
    w = _Writer()
    _write_header(w, header)
    _write_proto(w, proto, header.is_lup)
    return w.getvalue()


# --------------------------------------------------------------------------
# Queries
# --------------------------------------------------------------------------
def strings(proto: Proto) -> list[str]:
    """All string constants in this proto and all nested protos, recursively,
    decoded as latin-1 (display only, per LuaStr.text)."""
    out: list[str] = []
    for t, v in proto.constants:
        if t == "string":
            out.append(v.text)
    for child in proto.protos:
        out.extend(strings(child))
    return out


def count_protos(proto: Proto) -> int:
    """This proto plus all nested protos, recursively (== number of
    Petroglyph ints in the stream for a LUP file)."""
    n = 1
    for child in proto.protos:
        n += count_protos(child)
    return n


def constant_offset(proto: Proto, idx: int) -> int:
    """Byte offset (from the start of the emitted file) of constant `idx`'s
    payload -- i.e. just past its Byte type tag, at the start of its
    length-prefix/value bytes.

    Root-only: `idx` indexes `proto.constants` directly (the proto passed
    in), never a nested proto's constant table. Raises IndexError if `idx`
    is out of range for this proto's own constants, rather than silently
    falling through to search nested protos.
    """
    if not (0 <= idx < len(proto.constants)):
        raise IndexError(f"constant index {idx} out of range for this proto ({len(proto.constants)} constants)")
    w = _Writer()
    is_lup = proto.petro_int is not None
    offset = _offset_of_constant(w, proto, idx, HEADER_SIZE, is_lup=is_lup)
    assert offset is not None  # guaranteed by the bounds check above
    return offset


def _offset_of_constant(w: _Writer, p: Proto, idx: int, base: int, is_lup: bool) -> int | None:
    # Re-walk the emit logic (using the same _write_* helpers as emit(), so
    # offsets stay accurate if the format ever changes), tracking byte
    # position to find the target constant's payload offset. Root-only:
    # does not recurse into p.protos (see constant_offset's docstring).
    def cur_len():
        return sum(len(c) for c in w.chunks)

    w.write_string(p.name)
    w.write_int(p.line_defined)
    if is_lup:
        if p.petro_int is None:
            raise LupError("proto has no petro_int but header is LUP")
        w.write_int(p.petro_int)
    w.write_byte(p.nups)
    w.write_byte(p.nparams)
    w.write_byte(p.is_vararg)
    w.write_byte(p.maxstack)
    _write_lines(w, p.lines)
    _write_locals(w, p.locals)
    _write_upvalues(w, p.upvalues)

    w.write_int(len(p.constants))
    target = None
    for i, (t, v) in enumerate(p.constants):
        if t == "number":
            w.write_byte(TNUMBER)
        elif t == "string":
            w.write_byte(TSTRING)
        elif t == "boolean":
            w.write_byte(TBOOLEAN)
        elif t == "nil":
            w.write_byte(TNIL)
        if i == idx:
            target = base + cur_len()
        if t == "number":
            _, raw8 = v
            w.write(raw8)
        elif t == "string":
            w.write_string(v)
        elif t == "boolean":
            w.write_byte(1 if v else 0)
    # Root-only (see constant_offset's docstring): never recurses into
    # p.protos. The caller bounds-checks idx against len(p.constants)
    # before calling, so `target` is always set by the loop above.
    return target


def _instr_fields(i: int) -> tuple[int, int, int, int, int]:
    """Decode a Lua 5.0 instruction word (lopcodes.h: SIZE_OP=6, SIZE_C=9,
    SIZE_B=9, SIZE_A=8, SIZE_Bx=18; POS_C=6, POS_B=15, POS_A=24, POS_Bx=6).
    Returns (op, A, B, C, Bx); `sBx = Bx - MAXARG_SBX` when a signed jump
    offset is needed (not returned here since call_sites doesn't need it)."""
    op = i & 0x3F
    c = (i >> 6) & 0x1FF
    b = (i >> 15) & 0x1FF
    a = (i >> 24) & 0xFF
    bx = (i >> 6) & 0x3FFFF
    return op, a, b, c, bx


def _clear_from(tracked: dict, first: int) -> None:
    for r in [r for r in tracked if r >= first]:
        del tracked[r]


def call_sites(proto: Proto) -> list[dict]:
    """Decode GETGLOBAL/GETTABLE/CALL patterns into a linear, per-register
    tracked-name walk. See the module docstring for the exact rules and
    limitations (no control-flow analysis). Recurses into nested protos.

    Each entry is ``{"callee", "pc", "function_index", "op", "base_origin"}``:
    ``op`` is the opcode ("GETGLOBAL" or "GETTABLE") that produced the register
    CALL used; ``base_origin`` is the op that produced the *base* register of a
    dotted (GETTABLE) callee -- e.g. for a two-level ``a.b`` it is whatever
    produced ``a`` (GETGLOBAL for a bare global base); ``None`` for a plain
    GETGLOBAL callee.

    ``pc`` is the per-proto instruction index (it resets to 0 in every
    prototype), so a bare ``(script, pc)`` pair is *not* unique within a
    script. ``function_index`` disambiguates it: see the module docstring's
    DFS pre-order definition. The pair ``(function_index, pc)`` therefore
    identifies exactly one call site within a script."""
    out: list[dict] = []
    # Mutable single-element list is the DFS pre-order counter shared across
    # the recursion: it is incremented on *entry* to each proto (root first),
    # so the number assigned to a proto is fixed before any of its children
    # are visited -- pre-order, not post-order.
    next_index = [0]

    def _walk(p: Proto) -> None:
        function_index = next_index[0]
        next_index[0] += 1
        tracked: dict[int, tuple[str, str, str | None]] = {}
        skip = 0
        for pc, instr in enumerate(p.code):
            if skip:
                skip -= 1  # a CLOSURE's upvalue descriptor, not an instruction
                continue
            op, a, b, c, bx = _instr_fields(instr)
            if op == OP_GETGLOBAL:
                name = None
                if 0 <= bx < len(p.constants):
                    t, v = p.constants[bx]
                    if t == "string":
                        name = v.text
                if name is not None:
                    tracked[a] = (name, "GETGLOBAL", None)
                else:
                    tracked.pop(a, None)
            elif op == OP_GETTABLE:
                k_idx = c - RK_CONST_BASE
                field_name = None
                if 0 <= k_idx < len(p.constants):
                    t, v = p.constants[k_idx]
                    if t == "string":
                        field_name = v.text
                base = tracked.get(b)
                if field_name is not None and base is not None:
                    tracked[a] = (f"{base[0]}.{field_name}", "GETTABLE", base[1])
                else:
                    tracked.pop(a, None)
            elif op == OP_CALL:
                if a in tracked:
                    name, op_name, base_origin = tracked[a]
                    out.append({"callee": name, "pc": pc, "function_index": function_index,
                                "op": op_name, "base_origin": base_origin})
                _clear_from(tracked, a)
            elif op == OP_TFORPREP:
                _clear_from(tracked, a)
            elif op == OP_TFORLOOP:
                _clear_from(tracked, a + 2)
            elif op == OP_LOADNIL:
                for r in range(a, b + 1):
                    tracked.pop(r, None)
            elif op == OP_SELF:
                tracked.pop(a, None)
                tracked.pop(a + 1, None)
            elif op == OP_FORLOOP:
                for r in range(a, a + 3):
                    tracked.pop(r, None)
            elif op == OP_CLOSURE:
                tracked.pop(a, None)
                if 0 <= bx < len(p.protos):
                    skip = p.protos[bx].nups
            elif op in _WRITES_A:
                tracked.pop(a, None)
            # else: SETGLOBAL/SETTABLE/SETUPVAL/TAILCALL/RETURN etc. write no
            # tracked register per the model above.
        for child in p.protos:
            _walk(child)

    _walk(proto)
    return out


def instruction_invariant_violations(proto: Proto, _path: str = "") -> list[str]:
    """Sanity-check the decoded instruction stream against the proto's own
    tables, recursively: every LOADK/GETGLOBAL/SETGLOBAL `Bx` must index
    `proto.constants`, every CLOSURE `Bx` must index `proto.protos`, every
    instruction's `A` must be `< proto.maxstack`, every RK operand must be
    a register `< proto.maxstack` or a constant (`>= RK_CONST_BASE`) that
    indexes `proto.constants`, and every CLOSURE must be followed by its
    child's `nups` upvalue descriptors, each a MOVE or GETUPVAL. Returns a list of human-readable violation
    descriptions (empty if none). This catches both Lua 5.1-vs-5.0 mixups:
    under the 5.1 operand positions most Bx/A values fall outside these
    bounds, and a 5.1-style RK decode shows up as an operand in the gap
    between maxstack and RK_CONST_BASE; call it
    after parsing untrusted data so a decoder regression fails loudly instead
    of silently producing wrong call sites."""
    violations: list[str] = []
    label = _path or (proto.name.text or "<root>")
    for pc, instr in enumerate(proto.code):
        op, a, b, c, bx = _instr_fields(instr)
        if a >= proto.maxstack:
            violations.append(f"{label} pc={pc}: op={op} A={a} >= maxstack={proto.maxstack}")
        if op in (OP_LOADK, OP_GETGLOBAL, OP_SETGLOBAL) and bx >= len(proto.constants):
            violations.append(f"{label} pc={pc}: op={op} Bx={bx} >= len(constants)={len(proto.constants)}")
        if op == OP_CLOSURE and bx >= len(proto.protos):
            violations.append(f"{label} pc={pc}: op=CLOSURE Bx={bx} >= len(protos)={len(proto.protos)}")
        elif op == OP_CLOSURE:
            nups = proto.protos[bx].nups
            descriptors = proto.code[pc + 1:pc + 1 + nups]
            if len(descriptors) < nups or any(d & 0x3F not in (OP_MOVE, OP_GETUPVAL) for d in descriptors):
                violations.append(f"{label} pc={pc}: op=CLOSURE needs {nups} upvalue descriptor(s) "
                                  f"(MOVE/GETUPVAL) after it")
        for fld in _RK_FIELDS.get(op, ""):
            x = b if fld == "B" else c
            if x < proto.maxstack:
                continue
            if x < RK_CONST_BASE:
                violations.append(f"{label} pc={pc}: op={op} RK {fld}={x} is neither a register "
                                  f"(maxstack={proto.maxstack}) nor a constant (>= {RK_CONST_BASE})")
            elif x - RK_CONST_BASE >= len(proto.constants):
                violations.append(f"{label} pc={pc}: op={op} RK {fld}={x} -> constant "
                                  f"{x - RK_CONST_BASE} >= len(constants)={len(proto.constants)}")
    for i, child in enumerate(proto.protos):
        violations.extend(instruction_invariant_violations(child, f"{label}/protos[{i}]"))
    return violations
