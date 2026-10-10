"""Hand-built .ted fixture bytes. No game data, ever.

Deliberately independent of eaw_formats.ted_format: fixtures are assembled
byte-by-byte so their true tree is known by construction, not by parser.
"""
import struct

_CHUNK = struct.Struct("<II")

# Concrete terrain-layer type id: the only layer-list child type in the
# shipped corpus (g3 census: 13,440/13,440 children are 0x03 across 439
# files). Typed-registry fixtures use this.
LAYER_ID = 0x03
# Foreign layer id for wildcard grammar-ROUTING coverage (spec: layer-list
# children reach the parser through the final-position wildcard, so ANY id
# must still decode). Routing fixtures use foreign_wrapped_map() below.
FOREIGN_LAYER_ID = 0x05


def chunk(type_id: int, body: bytes, *, container_bit: bool = False) -> bytes:
    word = len(body) | (0x80000000 if container_bit else 0)
    return _CHUNK.pack(type_id, word) + body


def chunk_with_word(type_id: int, size_word: int, body: bytes) -> bytes:
    """Header with a verbatim size word (for bit-31 / mismatch fixtures)."""
    return _CHUNK.pack(type_id, size_word) + body


def mini(mini_id: int, payload: bytes) -> bytes:
    assert len(payload) <= 255, "mini payload exceeds u8 length field"
    return bytes((mini_id, len(payload))) + payload


def terrain_body(
    *,
    water: bytes = b"WATER0.TGA\x00",
    color: bytes = b"GRASS.TGA\x00",
    normal: bytes = b"GRASSN.TGA\x00",
    layer_id: int = LAYER_ID,
) -> bytes:
    """terrain-props (0x00, water minis) + layer-list (0x02, one layer)."""
    props = chunk(0x00, mini(29, water))
    layer = chunk(layer_id, mini(12, color) + mini(19, normal))
    return props + chunk(0x02, layer)


def file(*chunks: bytes) -> bytes:
    """Concatenate root-level chunk byte-strings into a full file (test helper).
    Each argument is already a complete chunk() (or raw tail) byte-string."""
    return b"".join(chunks)


def wrapped_map() -> bytes:
    """Terrain wrapped under the 0x01 body wrapper."""
    return chunk(0x01, chunk(0x101, terrain_body()))


def foreign_wrapped_map() -> bytes:
    """Wrapped map whose single layer child carries FOREIGN_LAYER_ID —
    wildcard grammar-routing coverage. Deliberately a SEPARATE builder from
    wrapped_map() so an edit to the concrete fixture cannot silently erase
    foreign-id coverage."""
    return chunk(0x01, chunk(0x101, terrain_body(layer_id=FOREIGN_LAYER_ID)))


def direct_root_map() -> bytes:
    """Terrain chunk 0x101 directly at the root. Records 6-9 (the direct-root
    route) were RETIRED to raw 2026-08-26, so this now decodes as an opaque
    leaf, NOT a terrain container -- used only by the retirement tests that
    assert that raw behavior. Fixtures that need a cleanly-decoding terrain map
    use wrapped_map() / the wrapped fixture builders below."""
    return chunk(0x101, terrain_body())


ENV_LIST_ID = 0x4
ENV_RECORD_ID = 0x6
ENV_SENTINEL_ID = 0x5


def env_record_body(*minis_: bytes) -> bytes:
    """One 0x6 env record body: a concatenation of mini() byte-strings."""
    return b"".join(minis_)


def env_body(*records: bytes, global_37: bytes = b"\x00" * 37,
             const_12: bytes = b"\x00" * 12) -> bytes:
    """A 0x100 body: 0x4 env-list (records + 0x5 size-0 sentinel) + raw
    siblings 0x2 (37B per-map global) and 0x8 (12B constant)."""
    env_list = b"".join(chunk(ENV_RECORD_ID, r) for r in records)
    env_list += chunk(ENV_SENTINEL_ID, b"")
    return (chunk(ENV_LIST_ID, env_list)
            + chunk(0x02, global_37) + chunk(0x08, const_12))


def fog_blob(color=(0.9, 0.58, 0.29), enabled=1, start=1000.0, end=5000.0,
             enabled_tag=0x01, start_tag=0x02, end_tag=0x03) -> bytes:
    """The 37-byte 0x100/0x02 fog record: [u32 0][u32 29] then TLV fields
    tag0=color vec3, tag1=enabled u8, tag2=start f32, tag3=end f32 —
    the corpus-universal shape (381/381 maps, 2026-09-01 census). Tag
    overrides let tests model a layout-drifted blob."""
    body = (bytes((0x00, 0x0C)) + struct.pack("<3f", *color)
            + bytes((enabled_tag, 0x01, enabled))
            + bytes((start_tag, 0x04)) + struct.pack("<f", start)
            + bytes((end_tag, 0x04)) + struct.pack("<f", end))
    return struct.pack("<II", 0, len(body)) + body


def wrapped_env_map(*records: bytes, global_37: bytes = b"\x00" * 37) -> bytes:
    """A 0x01-wrapped map holding one 0x100 environment chunk."""
    if not records:
        records = (env_record_body(mini(0x19, b"DAY_BLUE_SKY\x00")),)
    return chunk(0x01, chunk(0x100, env_body(*records, global_37=global_37)))


def properties_chunk(*minis_: bytes) -> bytes:
    """A root-level map-properties chunk (0x00) holding the given minis."""
    return chunk(0x00, b"".join(minis_))


def wind_env_map(*, heading=0.0, speed=2.0, size=500.0, speed2=30.0,
                 vector=(30.0, 0.0, 0.0), mirror=500.0,
                 tprops_minis: bytes | None = None,
                 include_terrain: bool = True) -> bytes:
    """A 0x01-wrapped map with a 0x100 env chunk carrying the four wind
    minis (0x2B..0x2E) and a 0x101 terrain chunk whose props (0x00) carry
    the tprops wind vector (m:0x10 vec3) and cloud-size mirror (m:0x0F) —
    the i-series coupling shape. `tprops_minis` overrides the props body
    verbatim (absence / wrong-length fixtures); `include_terrain=False`
    drops the 0x101 chunk entirely."""
    record = env_record_body(
        mini(0x2B, struct.pack("<f", heading)),
        mini(0x2C, struct.pack("<f", speed)),
        mini(0x2D, struct.pack("<f", size)),
        mini(0x2E, struct.pack("<f", speed2)),
    )
    body = chunk(0x100, env_body(record))
    if include_terrain:
        if tprops_minis is None:
            tprops_minis = (mini(0x0F, struct.pack("<f", mirror))
                            + mini(0x10, struct.pack("<3f", *vector))
                            + mini(29, b"WATER0.TGA\x00"))
        layer = chunk(LAYER_ID, mini(12, b"GRASS.TGA\x00")
                      + mini(19, b"GRASSN.TGA\x00"))
        body += chunk(0x101, chunk(0x00, tprops_minis) + chunk(0x02, layer))
    return chunk(0x01, body)


def _f32x3(v):
    return struct.pack("<3f", *v)


def team_entry(objectid, *, key=0, vec=(0.0, 0.0)):
    body = (mini(0x0C, struct.pack("<I", objectid))
            + mini(0x0D, struct.pack("<I", key))
            + mini(0x0E, struct.pack("<f", vec[0]))
            + mini(0x0F, struct.pack("<f", vec[1])))
    return chunk(0x0B, body)


def object_record(objectid, type_crc, position, rotation, rot_mirror=True,
                  *, panel_fields=None):
    """A 0x44C object record. ``rot_mirror`` models the editor's 0x12
    rotation display mirror (byte-equal to 0x05 on every editor save):
    True mirrors ``rotation``, a tuple sets an explicit (stale) value, and
    None omits the mini entirely. ``panel_fields`` optionally adds the
    pass16 Object panel minis, with overrides of the synthetic defaults."""
    minis = (mini(0x00, struct.pack("<I", objectid))
             + mini(0x01, struct.pack("<I", type_crc))
             + mini(0x04, _f32x3(position))
             + mini(0x05, _f32x3(rotation)))
    if rot_mirror is True:
        minis += mini(0x12, _f32x3(rotation))
    elif rot_mirror is not None:
        minis += mini(0x12, _f32x3(rot_mirror))
    if panel_fields is not None:
        values = dict(owner=3, health=1.0, enable_level=0, ai_usable=1,
                      spawns_garrisons=0, render_flags=3)
        values.update(panel_fields)
        for name, mini_id, fmt in (
            ("owner", 0x02, "<I"), ("health", 0x03, "<f"),
            ("enable_level", 0x0B, "<B"), ("ai_usable", 0x28, "<B"),
            ("spawns_garrisons", 0x29, "<B"), ("render_flags", 0x34, "<B"),
        ):
            minis += mini(mini_id, struct.pack(fmt, values[name]))
    inner = chunk(0x4B0, minis)                        # mini body
    c459 = chunk(0x459, inner, container_bit=True)     # container
    c454 = chunk(0x454, mini(0x00, b"\x00" * 8) + mini(0x01, b"\x00" * 8))
    return chunk(0x44C, c454 + c459, container_bit=True)


OBJ_PTR_MARKER = b"\x00\x00\x01\x08"


def object_record_with_454(objectid, minis_454: bytes):
    """A 0x44C record with a caller-supplied 0x454 mini-body byte string
    (ASLR-pointer fixture surface); transform minis are fixed defaults."""
    c454 = chunk(0x454, minis_454)
    minis_4b0 = (mini(0x00, struct.pack("<I", objectid))
                 + mini(0x01, struct.pack("<I", 0xC0FFEE))
                 + mini(0x04, _f32x3((0.0, 0.0, 0.0)))
                 + mini(0x05, _f32x3((0.0, 0.0, 0.0))))
    c459 = chunk(0x459, chunk(0x4B0, minis_4b0), container_bit=True)
    return chunk(0x44C, c454 + c459, container_bit=True)


def object_record_with_pointer(objectid, pointer=b"\x02\x00\x00\x00\x00\x02"):
    """A 0x44C record whose 0x454 carries one marker + 6-byte ASLR pointer
    field fully inside a mini payload (the normalizable shape)."""
    assert len(pointer) == 6
    return object_record_with_454(
        objectid,
        mini(0x00, OBJ_PTR_MARKER + pointer) + mini(0x01, b"\x00" * 8))


def object_map(*records, team_entries=()):
    obj_list = chunk(0x01, b"".join(records), container_bit=True)
    objects = chunk(0x102, chunk(0x00, b"") + obj_list + chunk(0x08, b""),
                    container_bit=True)
    body = objects
    roots = [properties_chunk(mini(0x08, b"\x00\x00")), chunk(0x01, body, container_bit=True)]
    if team_entries:
        team = chunk(0x02, b"".join(team_entries), container_bit=True)
        roots.insert(1, team)
    return file(*roots)


# --- the design notes (procedural builder) fixture builders -----------------

def kind_header(kind=1):
    """Root map-properties chunk carrying the kind mini (c:0 m:0x01;
    1 = land, 2 = space; 2026-08-29 small-sites decode, 212/212 corpus)."""
    return properties_chunk(mini(0x01, struct.pack("<I", kind)))


def height_grid(width, height, samples=None, *, cells=None, layers=None):
    """A c:101 terrain chunk holding dims minis (c:0 m:0x00 = width
    vertices, m:0x01 = height vertices), an optional layer-list chunk
    (``layers``, raw bytes from layer_list()), and the c:5 heightfield (one
    u32 vertex per sample; world height = low s16 * 25/512, row-major
    iy*width+ix). ``samples`` are raw s16 values; default all zero. When
    ``cells`` is supplied, it contains full u32 samples and is packed
    verbatim, including texture and baked-light bytes."""
    expected = width * height
    if cells is not None:
        assert len(cells) == expected
        packed_cells = b"".join(struct.pack("<I", cell) for cell in cells)
    else:
        if samples is None:
            samples = [0] * expected
        assert len(samples) == expected
        packed_cells = b"".join(
            struct.pack("<I", sample & 0xFFFF) for sample in samples)
    dims = chunk(0x00, mini(0x00, struct.pack("<I", width))
                 + mini(0x01, struct.pack("<I", height)))
    body = dims
    if layers is not None:
        body += layers
    return chunk(0x101, body + chunk(0x05, packed_cells))


def layer_list(names, *, lock=None, hole=None, layer_id=LAYER_ID):
    """The c:101/c:2 layer-list container with one child per entry of
    ``names`` (retail: exactly 64). A ``str`` name is the m:0x0C color-texture
    ASCIIZ (the empty string writes an empty mini); ``None`` omits the mini.
    ``lock``/``hole`` are optional per-slot u8 sequences (None = omit)."""
    children = []
    for index, name in enumerate(names):
        minis = b""
        if name is not None:
            minis += mini(0x0C, name.encode("ascii") + b"\x00")
        if lock is not None and lock[index] is not None:
            minis += mini(0x0D, bytes((lock[index],)))
        if hole is not None and hole[index] is not None:
            minis += mini(0x23, bytes((hole[index],)))
        children.append(chunk(layer_id, minis))
    return chunk(0x02, b"".join(children), container_bit=True)


def retail_like_names(*overrides):
    """64 names 'L00'..'L63'; ``overrides`` are (index, value) pairs."""
    names = [f"L{i:02d}" for i in range(64)]
    for index, value in overrides:
        names[index] = value
    return names


def modern_object_record(objectid, type_crc, position, rotation, *,
                         pos_mirror=True, rot_mirror=True,
                         ptr_454=(b"\x00" * 8, b"\x00" * 8),
                         ptr_4b0=b"\x00" * 8):
    """A modern-generation (editor-migrated) 0x44C record: 8-byte pointer
    slots (c:454 m:0x00/0x01 and c:4B0 m:0x06) plus the v-series minis
    0x36/0x37/0x3B. ``pos_mirror``/``rot_mirror``: True mirrors the
    respective transform mini, a tuple sets an explicit (stale) value,
    and None omits the mirror mini entirely."""
    minis_ = (mini(0x00, struct.pack("<I", objectid))
              + mini(0x01, struct.pack("<I", type_crc))
              + mini(0x04, _f32x3(position))
              + mini(0x05, _f32x3(rotation)))
    if rot_mirror is True:
        minis_ += mini(0x12, _f32x3(rotation))
    elif rot_mirror is not None:
        minis_ += mini(0x12, _f32x3(rot_mirror))
    if pos_mirror is True:
        minis_ += mini(0x15, _f32x3(position))
    elif pos_mirror is not None:
        minis_ += mini(0x15, _f32x3(pos_mirror))
    minis_ += (mini(0x06, ptr_4b0) + mini(0x36, b"\x00" * 4)
               + mini(0x37, b"\x00" * 4) + mini(0x3B, b"\x00" * 4))
    c459 = chunk(0x459, chunk(0x4B0, minis_), container_bit=True)
    c454 = chunk(0x454, mini(0x00, ptr_454[0]) + mini(0x01, ptr_454[1]))
    return chunk(0x44C, c454 + c459, container_bit=True)


def land_map(*records, kind=1, grid=None, team_entries=(), extra_terrain=b""):
    """A full synthetic land map: kind header + 0x01 wrapper holding a
    c:101 height grid and the c:102 object chunk (c:0 + c:1 list + c:8),
    with an optional root c:2 team chunk. ``extra_terrain`` is raw chunk
    bytes spliced between the height grid and the object container (slice
    4: the c:10A passability grid, a sibling of c:101 in corpus order)."""
    if grid is None:
        grid = height_grid(4, 4)
    obj_list = chunk(0x01, b"".join(records), container_bit=True)
    objects = chunk(0x102, chunk(0x00, b"") + obj_list + chunk(0x08, b""),
                    container_bit=True)
    roots = [kind_header(kind),
             chunk(0x01, grid + extra_terrain + objects, container_bit=True)]
    if team_entries:
        roots.insert(1, chunk(0x02, b"".join(team_entries),
                              container_bit=True))
    return file(*roots)


# --- the design notes (passability) fixture builders ----------------

def passability_chunk(codes):
    """The c:10A raw chunk: u32 LE codes in STORAGE order (ix*height+iy)."""
    return chunk(0x10A, b"".join(struct.pack("<I", c) for c in codes))


def passability_map(codes=None, width=2, height=2, *, cells=None, extra_terrain=None):
    """A land map with a width x height heightfield and a c:1/c:10A grid of
    ``width*height`` codes (default all Clear 0x1). ``extra_terrain``
    overrides the passability chunk bytes entirely (b"" = no chunk; a short
    payload; two chunks) for structural refusal tests."""
    n = width * height
    if cells is None:
        cells = [(0xFE << 24) | i for i in range(n)]
    if extra_terrain is None:
        if codes is None:
            codes = [0x1] * n
        assert len(codes) == n
        extra_terrain = passability_chunk(codes)
    return land_map(grid=height_grid(width, height, cells=cells), extra_terrain=extra_terrain)


# --- the design notes (space placement) fixture builders -------------------

SPACE_CAMERA_BYTES = 270


def space_header(kind=2, dims=(10000.0, 10000.0)):
    """Root map-properties chunk with the kind mini and, when ``dims`` is
    given, the c:0 m:0x10/0x11 world dims (binary32). ``dims=None`` omits
    both; a ``None`` member omits that one mini (partial-header fixtures)."""
    body = mini(0x01, struct.pack("<I", kind))
    if dims is not None:
        width, height = dims
        if width is not None:
            body += mini(0x10, struct.pack("<f", width))
        if height is not None:
            body += mini(0x11, struct.pack("<f", height))
    return properties_chunk(body)


def space_bounds(outer=(5000.0, 5000.0), inset=(400.0, 400.0), z=5000.0):
    """The New Space c:103 bounds chunk (s-series): m:0x04/0x05 = the
    outer pair -/+(ox, oy, z); m:0x07/0x08 = the playable pair, outer
    inset by ``inset``. Callers override ``outer`` for asymmetric or
    disagreeing fixtures."""
    ox, oy = outer
    ix, iy = inset
    return chunk(0x103,
                 mini(0x04, _f32x3((-ox, -oy, -z)))
                 + mini(0x05, _f32x3((ox, oy, z)))
                 + mini(0x07, _f32x3((-ox + ix, -oy + iy, 0.0)))
                 + mini(0x08, _f32x3((ox - ix, oy - iy, 0.0))))


def space_camera(payload=None):
    """The raw 270-byte FoC space camera record c:1/c:105 (a raw grammar
    leaf; the kernel must carry it byte-identical)."""
    if payload is None:
        payload = bytes(range(256)) + b"\x00" * (SPACE_CAMERA_BYTES - 256)
    assert len(payload) == SPACE_CAMERA_BYTES
    return chunk(0x105, payload)


def raw_root_c3(payload=b"\x00" * 20):
    """The undecoded root c:3 raw record every retail _MP_SPACE_* map
    carries (20 or 28 bytes)."""
    return chunk(0x03, payload)


def space_map(*records, kind=2, dims=(10000.0, 10000.0), bounds="match",
              team_entries=(), root_c3=None, camera=True, extra_c1=b""):
    """A full synthetic space map: kind-2 header (with world dims by
    default) + 0x01 wrapper holding the c:102 object chunk (c:0 + c:1
    list + c:8), the c:103 bounds, the raw c:105 camera, and ``extra_c1``
    bytes verbatim; NO c:101 terrain. ``bounds="match"`` derives the outer
    pair from ``dims`` (w/2, h/2) when both are present and omits the
    chunk otherwise; ``bounds=b""`` omits it; other bytes are inserted
    verbatim. Optional root c:2 (``team_entries``) and raw root c:3."""
    if bounds == "match":
        if dims is not None and dims[0] is not None and dims[1] is not None:
            bounds = space_bounds(outer=(dims[0] / 2.0, dims[1] / 2.0))
        else:
            bounds = b""
    obj_list = chunk(0x01, b"".join(records), container_bit=True)
    objects = chunk(0x102, chunk(0x00, b"") + obj_list + chunk(0x08, b""),
                    container_bit=True)
    body = objects + bounds + (space_camera() if camera else b"") + extra_c1
    roots = [space_header(kind, dims), chunk(0x01, body, container_bit=True)]
    if root_c3 is not None:
        roots.insert(1, root_c3)
    if team_entries:
        # Immediately before the object-list root: the same slot the S2
        # creation path uses, so c:0,c:3,c:2,c:1 with both present.
        roots.insert(len(roots) - 1, chunk(0x02, b"".join(team_entries),
                                           container_bit=True))
    return file(*roots)


# --- ted_diff (differential-experiment differ) fixture builders -----------
# These build minimal, hand-assembled .ted byte images to exercise
# tools/ted_diff.py's site extraction without any game data.

def fixture_plain() -> bytes:
    """A minimal valid map (wrapped 0x01->0x101), for tests that append
    trailing tail bytes after a well-formed root structure."""
    return wrapped_map()


def fixture_with_mini_payload(payload: bytes) -> bytes:
    """Wrapped terrain map (0x01->0x101) whose terrain-props mini 29 payload
    is `payload`; the rest of terrain_body()'s defaults are kept."""
    return chunk(0x01, chunk(0x101, terrain_body(water=payload)))


def fixture_with_children(items: list[tuple[str, int, bytes]]) -> bytes:
    """A sequence of ROOT-level chunks, each an opaque (RawBody) payload:
    items is [(kind, type_id, raw_payload), ...]. Only kind "c" is
    supported -- root-level nodes are always chunks, never minis. Chunk
    type IDs outside the V1 grammar's {0x01, 0x101} default to "raw" per
    the grammar's wildcard fallback, so each item decodes as a standalone
    opaque leaf -- exactly what the differ's per-(kind, id) alignment
    tests need."""
    parts = []
    for kind, type_id, payload in items:
        if kind != "c":
            raise ValueError(f"fixture_with_children: only kind 'c' supported, got {kind!r}")
        parts.append(chunk(type_id, payload))
    return b"".join(parts)


def fixture_with_minis(mini_id: int, payloads: list[bytes]) -> bytes:
    """Wrapped terrain-props chunk (0x01/0x101/0x00, "minis" kind) holding
    one mini record per payload, all sharing `mini_id` -- duplicate-mini
    fixtures for the differ's per-ID alignment tests."""
    body = b"".join(mini(mini_id, p) for p in payloads)
    return chunk(0x01, chunk(0x101, chunk(0x00, body)))


def fixture_with_authorized_child_decoded() -> bytes:
    """Wrapped terrain chunk (0x01/0x101) whose body decodes cleanly
    (terrain_body())."""
    return chunk(0x01, chunk(0x101, terrain_body()))


def fixture_same_child_made_raw() -> bytes:
    """Same wrapped terrain chunk (0x01/0x101) as
    fixture_with_authorized_child_decoded(), but with a body that fails chunk
    tiling (3 bytes -- short of one 8-byte header) and so degrades to RawBody:
    a one-sided degradation pair (0x101 is "chunks" under the 0x01 wrapper, so
    an un-tileable body is a real degradation)."""
    return chunk(0x01, chunk(0x101, b"\x01\x02\x03"))


def fixture_wide_siblings(n: int, *, mutate_last: bool = False) -> bytes:
    """`n` zero-length layer children under chunk 0x101's layer-list (0x02)
    -- the kernel's legal-extreme sibling-count shape (test_ted_parse.py's
    65,537-chunk fixture), reused here for the differ's adversarial scale
    budget. Each layer has a distinct type ID and an empty ("minis" kind,
    zero records) body; with mutate_last, the final layer instead carries
    one mini record, producing a single localized insert deep in a wide
    tree."""
    layers = []
    for i in range(n):
        body = mini(1, b"Z") if (mutate_last and i == n - 1) else b""
        layers.append(chunk(i, body))
    layer_list = chunk(0x02, b"".join(layers))
    return chunk(0x01, chunk(0x101, chunk(0x00, mini(29, b"W")) + layer_list))


def fixture_wide_same_id_siblings(n: int, *, insert_mid: bool = False) -> bytes:
    """`n` ROOT-level chunks sharing ONE type ID (7), each an empty-payload
    RawBody -- the real per-(kind, id) alignment budget case: one massive
    align_run group, rather than fixture_wide_siblings' many one-element
    groups. With insert_mid, one extra same-id chunk (nonempty payload) is
    spliced into the middle on the B side: a single indel deep inside a
    65,537-element duplicate run, which align_run must localize via
    prefix/suffix trim in linear time."""
    chunks = [chunk(7, b"") for _ in range(n)]
    if insert_mid:
        mid = n // 2
        chunks = chunks[:mid] + [chunk(7, b"Z")] + chunks[mid:]
    return b"".join(chunks)


# --- the design notes (texture-layer paint) evidence fixture -------

def paint_evidence_docs(tmp_path):
    """Synthetic three-run paint manifest + source archive written under
    tmp_path (maps/first.ted 4x4, maps/second.ted 3x6). Returns
    (manifest_path, source_archive_path, first_map_path, manifest_doc)."""
    import base64, hashlib, json  # local: fixtures stay stdlib-only
    from eaw_formats import ted_paint, ted_terrain
    from eaw_formats.ted_format import parse
    from eaw_formats.ted_sculpt_evidence import canonical_json_bytes, canonical_json_sha256

    names = retail_like_names((0, "W_Snow_Sm"), (2, "W_Mnt00"), (5, "W_Ice_00"))
    first = land_map(grid=height_grid(4, 4, cells=[
        ((0xDD if i % 2 == 0 else 0xEE) << 24) | ((0 if i != 5 else 3) << 16) | i
        for i in range(16)], layers=layer_list(names)))
    second = land_map(grid=height_grid(3, 6, samples=[0] * 18, layers=layer_list(names)))
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    (maps_dir / "first.ted").write_bytes(first)
    (maps_dir / "second.ted").write_bytes(second)

    plans = [
        {"operations": [
            {"op": "paint", "region": {"shape": "rect", "x_min": 0, "y_min": 0,
                                       "x_max": 40, "y_max": 40}, "layer": "W_Mnt00"},
            {"op": "paint", "region": {"shape": "circle", "x": 20, "y": 20,
                                       "radius": 21}, "layer": 0}]},
        {"operations": [
            {"op": "replace", "region": {"shape": "circle", "x": 20, "y": 20,
                                         "radius": 30}, "layer": 5, "from": 0}]},
        {"operations": [
            {"op": "paint", "region": {"shape": "circle", "x": 20, "y": 40,
                                       "radius": 25}, "layer": "W_Ice_00"}]},
    ]

    def run_doc(run_id, raw, width, height, plan_doc, source_path):
        plan_bytes = canonical_json_bytes(plan_doc)
        ted = parse(raw)
        grid = ted_terrain.read_height_grid(ted)
        table = ted_paint.read_layer_table(ted)
        result = ted_paint.apply_operations(grid, table, ted_paint.validate_plan(plan_doc))
        staged = ted_terrain.write_layer_indices(ted, grid, result.new_b2).to_bytes(use_cache=False)
        changed = [i for i in range(len(grid.layer_indices)) if grid.layer_indices[i] != result.new_b2[i]]
        control = next(i for i in range(len(grid.layer_indices)) if i not in result.selected)
        probe = changed[0]
        return {
            "run_id": run_id, "artifact_id": f"artifact-{run_id}", "plan_id": f"plan-{run_id}",
            "map_family": "synthetic", "provenance": "synthetic test fixture",
            "source_path": source_path, "source_byte_length": len(raw),
            "pristine_sha256": hashlib.sha256(raw).hexdigest(),
            "width": width, "height": height, "sample_count": width * height,
            "plan_json_base64": base64.b64encode(plan_bytes).decode("ascii"),
            "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
            "layer_table_sha256": table.sha256,
            "expected_layers": [{"slot": op.layer.index, "texture": op.layer.color_texture}
                                for op in result.operations],
            "expected_counts": {"cells_selected": result.cells_selected,
                                "cells_changed": result.cells_changed,
                                "cells_already_target": result.cells_already_target},
            "expected_layers_written": list(result.layers_written),
            "expected_staged_sha256": hashlib.sha256(staged).hexdigest(),
            "expected_promoted_sha256": hashlib.sha256(staged).hexdigest(),
            "t2": {
                "canonical_artifact_name": f"artifact-{run_id}.ted",
                "probes": [{"name": "p", "x": (probe % width) * 20.0, "y": (probe // width) * 20.0,
                            "sample_index": probe,
                            "expected_pristine_slot": grid.layer_indices[probe],
                            "expected_slot": result.new_b2[probe]}],
                "control_probes": [{"name": "c", "x": (control % width) * 20.0,
                                    "y": (control // width) * 20.0, "sample_index": control}],
                "capture_procedure": {"kind": "foreground-verified-postmessage-capture/1",
                                      "steps": ["load", "capture"]},
                "oracle": {"load": "must-succeed", "capture": "must-succeed",
                           "visual_texture_confirmation": "target texture over unchanged geometry",
                           "recomputed_layer_relations": "all-must-pass"},
            },
        }

    rows = [run_doc("overlap", first, 4, 4, plans[0], "maps/first.ted"),
            run_doc("replace", first, 4, 4, plans[1], "maps/first.ted"),
            run_doc("nonsquare", second, 3, 6, plans[2], "maps/second.ted")]
    source_archive_doc = {
        "schema": "ted-heightfield-sculpt-source-archive/1",
        "maps": [
            {"pristine_sha256": hashlib.sha256(first).hexdigest(), "source_path": "maps/first.ted",
             "source_byte_length": len(first), "map_family": "synthetic",
             "provenance": "synthetic test fixture"},
            {"pristine_sha256": hashlib.sha256(second).hexdigest(), "source_path": "maps/second.ted",
             "source_byte_length": len(second), "map_family": "synthetic",
             "provenance": "synthetic test fixture"}]}
    manifest_doc = {
        "schema": "ted-layer-paint-manifest/1",
        "minimum_sample_count": 16,
        "editor": {"version": "synthetic-editor", "executable_path": "C:/synthetic/editor.exe",
                   "executable_sha256": "a" * 64},
        "game": {"foc_executable_path": "C:/synthetic/foc.exe", "foc_executable_sha256": "b" * 64,
                 "product_or_build_version": "synthetic-build", "launch_arguments": [],
                 "mod_root": "C:/synthetic/mod", "map_installation_path": "C:/synthetic/maps",
                 "scenario_or_menu_identity": "synthetic-scenario"},
        "source_archive_manifest_sha256": canonical_json_sha256(source_archive_doc),
        "coverage_contract": {k: True for k in (
            "paint_and_replace", "rect_and_circle", "name_and_index_addressing",
            "replace_unchanged_samples", "overlap_and_order", "multi_slot",
            "distinct_pristine_maps", "non_square_map", "byte013_preserved")},
        "runs": rows,
    }
    manifest_path = tmp_path / "manifest.json"
    archive_path = tmp_path / "source_archive.json"
    manifest_path.write_bytes(canonical_json_bytes(manifest_doc))
    archive_path.write_bytes(canonical_json_bytes(source_archive_doc))
    return manifest_path, archive_path, maps_dir / "first.ted", manifest_doc


# --- the design notes (passability) evidence fixture --------------

def passability_evidence_docs(tmp_path, *, target_name="Impassable", target_value=256):
    """Synthetic three-run passability manifest + source archive under
    tmp_path (maps/first.ted 4x4 with mixed codes, maps/second.ted 3x6 all
    Clear). Returns (manifest_path, source_archive_path, first_map_path,
    manifest_doc). ``target_name``/``target_value`` swap the Impassable
    target for the impassable_written negative."""
    import base64, hashlib, json  # local: fixtures stay stdlib-only
    from eaw_formats import ted_passability as tp, ted_terrain
    from eaw_formats.ted_format import parse
    from eaw_formats.ted_sculpt_evidence import canonical_json_bytes, canonical_json_sha256

    first_codes = [1] * 16
    first_codes[5] = 2      # vertex (1,1) Steep: op A of "overlap" changes it to Clear
    first_codes[15] = 32    # vertex (3,3) Water: outside every selection
    first = passability_map(first_codes, 4, 4, cells=[(0xDD << 24) | i for i in range(16)])
    second = passability_map([1] * 18, 3, 6)
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    (maps_dir / "first.ted").write_bytes(first)
    (maps_dir / "second.ted").write_bytes(second)

    plans = [
        {"operations": [
            {"op": "paint", "region": {"shape": "circle", "x": 20, "y": 20, "radius": 21},
             "code": "clear"},
            {"op": "paint", "region": {"shape": "rect", "x_min": 0, "y_min": 20,
                                       "x_max": 60, "y_max": 40}, "code": target_name}]},
        {"operations": [
            {"op": "replace", "region": {"shape": "circle", "x": 20, "y": 20, "radius": 30},
             "code": target_value, "from": 1}]},
        {"operations": [
            {"op": "paint", "region": {"shape": "circle", "x": 20, "y": 40, "radius": 25},
             "code": target_name}]},
    ]

    def code_doc(value):
        return None if value is None else {"value": value, "name": tp.KNOWN_CODES[value]}

    def run_doc(run_id, raw, width, height, plan_doc, source_path):
        plan_bytes = canonical_json_bytes(plan_doc)
        ted = parse(raw)
        hgrid = ted_terrain.read_height_grid(ted)
        pgrid = tp.read_passability_grid(ted, hgrid)
        result = tp.apply_operations(hgrid, pgrid, tp.validate_plan(plan_doc))
        staged = tp.write_passability_grid(ted, pgrid, result.new_codes).to_bytes(use_cache=False)
        changed = [p for p in range(len(pgrid.codes)) if pgrid.codes[p] != result.new_codes[p]]
        control = next(p for p in range(len(pgrid.codes)) if p not in result.selected)
        probe = changed[0]

        def xy(p):   # storage index -> world position, via tp.transpose_index
            # transpose_index(width, height, h) maps heightfield index h to
            # storage index p; swapping width/height recovers h from p
            # (p's own storage law read backwards), avoiding a second,
            # uncontrolled copy of ix*height+iy here.
            h = tp.transpose_index(height, width, p)
            return (h % width) * 20.0, (h // width) * 20.0

        return {
            "run_id": run_id, "artifact_id": f"artifact-{run_id}", "plan_id": f"plan-{run_id}",
            "map_family": "synthetic", "provenance": "synthetic test fixture",
            "source_path": source_path, "source_byte_length": len(raw),
            "pristine_sha256": hashlib.sha256(raw).hexdigest(),
            "width": width, "height": height, "sample_count": width * height,
            "plan_json_base64": base64.b64encode(plan_bytes).decode("ascii"),
            "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
            "passability_sha256": hashlib.sha256(tp.payload_bytes(pgrid)).hexdigest(),
            "expected_operations": [{"op": op.op, "code": code_doc(op.code),
                                     "from": code_doc(op.from_code)}
                                    for op in result.operations],
            "expected_counts": {"cells_selected": result.cells_selected,
                                "cells_changed": result.cells_changed,
                                "cells_already_target": result.cells_already_target},
            "expected_codes_written": [code_doc(c) for c in result.codes_written],
            "expected_staged_sha256": hashlib.sha256(staged).hexdigest(),
            "expected_promoted_sha256": hashlib.sha256(staged).hexdigest(),
            "t2": {
                "canonical_artifact_name": f"artifact-{run_id}.ted",
                "probes": [{"name": "p", "x": xy(probe)[0], "y": xy(probe)[1],
                            "sample_index": probe,
                            "expected_pristine_code": pgrid.codes[probe],
                            "expected_code": result.new_codes[probe]}],
                "control_probes": [{"name": "c", "x": xy(control)[0], "y": xy(control)[1],
                                    "sample_index": control}],
                "capture_procedure": {"kind": "foreground-verified-postmessage-capture/1",
                                      "steps": ["load", "capture"]},
                "oracle": {"load": "must-succeed", "capture": "must-succeed",
                           "recomputed_code_relations": "all-must-pass",
                           "movement_oracle": "deferred-to-movement-spec"},
            },
        }

    rows = [run_doc("overlap", first, 4, 4, plans[0], "maps/first.ted"),
            run_doc("replace", first, 4, 4, plans[1], "maps/first.ted"),
            run_doc("nonsquare", second, 3, 6, plans[2], "maps/second.ted")]
    source_archive_doc = {
        "schema": "ted-heightfield-sculpt-source-archive/1",
        "maps": [
            {"pristine_sha256": hashlib.sha256(first).hexdigest(), "source_path": "maps/first.ted",
             "source_byte_length": len(first), "map_family": "synthetic",
             "provenance": "synthetic test fixture"},
            {"pristine_sha256": hashlib.sha256(second).hexdigest(), "source_path": "maps/second.ted",
             "source_byte_length": len(second), "map_family": "synthetic",
             "provenance": "synthetic test fixture"}]}
    manifest_doc = {
        "schema": "ted-passability-manifest/1",
        "minimum_sample_count": 16,
        "editor": {"version": "synthetic-editor", "executable_path": "C:/synthetic/editor.exe",
                   "executable_sha256": "a" * 64},
        "game": {"foc_executable_path": "C:/synthetic/foc.exe", "foc_executable_sha256": "b" * 64,
                 "product_or_build_version": "synthetic-build", "launch_arguments": [],
                 "mod_root": "C:/synthetic/mod", "map_installation_path": "C:/synthetic/maps",
                 "scenario_or_menu_identity": "synthetic-scenario"},
        "source_archive_manifest_sha256": canonical_json_sha256(source_archive_doc),
        "coverage_contract": {k: True for k in (
            "paint_and_replace", "rect_and_circle", "name_and_value_addressing",
            "replace_unchanged_samples", "overlap_and_order", "multi_code",
            "impassable_written", "distinct_pristine_maps", "non_square_map",
            "heightfield_preserved")},
        "runs": rows,
    }
    manifest_path = tmp_path / "manifest.json"
    archive_path = tmp_path / "source_archive.json"
    manifest_path.write_bytes(canonical_json_bytes(manifest_doc))
    archive_path.write_bytes(canonical_json_bytes(source_archive_doc))
    return manifest_path, archive_path, maps_dir / "first.ted", manifest_doc


# --- movement-oracle (spec: passability movement oracle) fixture builders ---

class _DropSentinel:
    """Marker for passability_movement_docs overrides: assigning _DROP to a
    key removes it, so a test can build a document with a MISSING key
    (exact-key-set refusals) as well as a wrong one."""
    def __repr__(self):
        return "_DROP"


_DROP = _DropSentinel()


def land_bounds(pmin=(20.0, 20.0, 0.0), pmax=(760.0, 560.0, 0.0)):
    """The LAND c:1/c:103 playable-area chunk: m:0x05 = playable_min,
    m:0x06 = playable_max (ted_fields g3 rows; land-only layout). The
    movement oracle reads its corners through ted_views.MapView."""
    return chunk(0x103, mini(0x05, _f32x3(pmin)) + mini(0x06, _f32x3(pmax)))


def movement_map(width, height, *, codes=None, bounds=None, light=0xDD):
    """A land map with a width x height heightfield, a c:1/c:10A passability
    grid in STORAGE order (ix*height+iy) and a land c:1/c:103 playable rect.
    ``codes`` defaults to all Clear."""
    n = width * height
    if codes is None:
        codes = [0x1] * n
    assert len(codes) == n
    if bounds is None:
        bounds = land_bounds((20.0, 20.0, 0.0),
                             ((width - 2) * 20.0, (height - 2) * 20.0, 0.0))
    cells = [(light << 24) | i for i in range(n)]
    return land_map(grid=height_grid(width, height, cells=cells),
                    extra_terrain=passability_chunk(codes) + bounds)


# Recomputed geometry of the three synthetic movement rows. Regenerated by
# the snippet in verification criteria; see that step before editing.
_MOVEMENT_GEOMETRY = {
    "syn-barrier": {
        "expected_line_run": 5, "expected_max_run": 5,
        "expected_authored_line_run": 5, "expected_core_run": None,
        "expected_approach_units": 80, "expected_stage_units": 100,
        "expected_detour_units": 280},
    "syn-obstacle": {
        "expected_line_run": 21, "expected_max_run": 21,
        "expected_authored_line_run": 21, "expected_core_run": 19,
        "expected_approach_units": None, "expected_stage_units": 200,
        "expected_detour_units": 806},
    "syn-nonsquare-obstacle": {
        "expected_line_run": 21, "expected_max_run": 21,
        "expected_authored_line_run": 21, "expected_core_run": 19,
        "expected_approach_units": None, "expected_stage_units": 200,
        "expected_detour_units": 862},
}

_BARRIER_TOLERANCES = {
    "start": 40.0, "arrival": 20.0, "min_travel": 20.0,
    "max_sample_step": 60.0, "core_witnesses_min": None,
    "crossing_margin": 2, "detour_min": None, "detour_max_control": None,
    "crossing_run": None, "locality_slack": None,
    "blip_spread_max": 100.0, "blip_pixels_drop": 0.5,
}
_OBSTACLE_TOLERANCES = {
    "start": 40.0, "arrival": 20.0, "min_travel": 20.0,
    "max_sample_step": 60.0, "core_witnesses_min": 2,
    "crossing_margin": 2, "detour_min": 80.0, "detour_max_control": 40.0,
    "crossing_run": 3, "locality_slack": 60.0,
    "blip_spread_max": 100.0, "blip_pixels_drop": 0.5,
}
# Fixture-scale nominal fits: sx = 4.0, |sy| = 4.0 px/vertex with
# residual_tolerance_px 1.0 makes envelope_vertices exactly
# (1.0 + 2 + 1) / 4.0 = 1.0, so ceil(envelope) = 1 and crossing_margin 2
# satisfies movement-margin-thin (2 >= 2*1) at fixture scale. The REAL maps
# use 1.782/1.829 and 1.714/1.758 px/vertex with residual 2.0 (envelope
# 2.81 / 2.92, ceil 3, crossing_margin 6).
_MAP_A_FIT = {"sx": 4.0, "x0": 20.0, "sy": -4.0, "y0": 200.0}
_MAP_B_FIT = {"sx": 4.0, "x0": 20.0, "sy": -4.0, "y0": 220.0}
_MAP_A_MARKS = [(5, 6), (30, 10), (8, 22), (20, 25)]
_MAP_B_MARKS = [(6, 7), (24, 12), (9, 30), (22, 38)]
MOVEMENT_SCREEN = {"width": 400, "height": 320}
MOVEMENT_VISIBLE_RECT = {"left": 0, "top": 20, "right": 220, "bottom": 260}
MOVEMENT_PARK_PIXEL = {"px": 320, "py": 160}
MOVEMENT_WINDOW_RECT = {"left": 0, "top": 0, "right": 400, "bottom": 320}


def _barrier_band_operation(rows):
    """Run A's second operation as a single plain rect over `rows` (no gap,
    diagonal gap or oblique reshaping)."""
    rows = list(rows)
    return {"op": "paint", "code": "Impassable",
            "region": {"shape": "rect", "x_min": -20.0,
                       "y_min": rows[0] * 20.0 - 10.0, "x_max": 800.0,
                       "y_max": rows[-1] * 20.0 + 10.0}}


def _barrier_band_cells(rows, gap, diagonal_gap, oblique, notch=None):
    """Per-vertex cell set for a gapped, staircased, oblique or notched band.
    A plain band is ONE rect (see _barrier_band_operation above); a gap, a
    staircase, an oblique band or a notch needs per-vertex control, which the
    shipped plan grammar has no region for -- _spans_to_operations below
    turns the cell set into several rect operations instead.

    ``notch`` is an
    explicit iterable of (ix, iy) cells to carve OUT of an otherwise-plain
    band, landlocked (not touching a column the walk itself crosses and not
    reaching the band's own north/south face), so it caps the Chebyshev core
    depth of nearby authored vertices without opening a crossing tunnel
    (separates_promoted stays True)."""
    rows = list(rows)
    if oblique is not None:
        # ADAPTATION (task-3): anchored at (ix=10, iy=15) -- the walk's
        # original crossing point -- rather than the origin. |ix - iy| <=
        # oblique passes through (10, 10), which IS the default stage vertex
        # on this fixture (start/stage/target all share ix 10), so an
        # origin-anchored diagonal always swallows stage as an endpoint
        # violation before the band-thinness rule under test ever runs.
        return [(ix, iy) for ix in range(40) for iy in range(30)
                if abs((ix - 10) - (iy - 15)) <= oblique]
    cells = [(ix, iy) for iy in rows for ix in range(40)]
    if gap is not None:
        cells = [c for c in cells if c[0] != gap]
    if diagonal_gap is not None:
        holes = {(diagonal_gap + k, row) for k, row in enumerate(rows)}
        cells = [c for c in cells if c not in holes]
    if notch is not None:
        holes = set(notch)
        cells = [c for c in cells if c not in holes]
    return cells


def _spans_to_operations(cells):
    """Contiguous horizontal spans of `cells` as paint-Impassable rects."""
    by_row = {}
    for ix, iy in sorted(cells):
        by_row.setdefault(iy, []).append(ix)
    operations = []
    for iy, columns in sorted(by_row.items()):
        start = previous = columns[0]
        for column in columns[1:] + [None]:
            if column != (previous + 1 if previous is not None else None):
                operations.append({
                    "op": "paint", "code": "Impassable",
                    "region": {"shape": "rect",
                               "x_min": start * 20.0 - 5.0, "y_min": iy * 20.0 - 5.0,
                               "x_max": previous * 20.0 + 5.0, "y_max": iy * 20.0 + 5.0}})
                start = column
            previous = column
    return operations


def _movement_marks_artifact(raw, marks, half):
    """Independent reference implementation of ted_movement_evidence.
    marks_artifact: stamp every (2*half+1)^2 mark square with 0x100 through
    write_passability_grid. Kept here so the fixture can pin
    marks_artifact_sha256 WITHOUT importing the module under test; verification criteria
    asserts the module agrees with it."""
    from eaw_formats import ted_passability as tp, ted_terrain
    from eaw_formats.ted_format import parse
    ted = parse(raw)
    hgrid = ted_terrain.read_height_grid(ted)
    pgrid = tp.read_passability_grid(ted, hgrid)
    codes = list(pgrid.codes)
    for mark_ix, mark_iy in marks:
        for ix in range(mark_ix - half, mark_ix + half + 1):
            for iy in range(mark_iy - half, mark_iy + half + 1):
                codes[ix * pgrid.height + iy] = 0x100
    return tp.write_passability_grid(ted, pgrid, codes).to_bytes(use_cache=False)


MOVEMENT_MODEL_V2_DOC = {
    "blocked": {"ground-infantry": ["Steep", "Water", "Impassable"],
                "ground-vehicle": ["Steep", "Water", "InfantryOnly", "Impassable"]},
    "passable": {"ground-infantry": ["Clear", "InfantryOnly"],
                 "ground-vehicle": ["Clear"]}}
# The CURRENT ground model = the frozen /2 model plus the 0x4 amendment
# (Obstacle 0x4 measured-BLOCKED for ground infantry and vehicles, 2026-09-21). A /3 or
# /4 manifest must pin THIS to pass check_model_drift under --verify-only; it is
# the default fixture model so a default fixture is a valid, non-drifting
# manifest.
MOVEMENT_MODEL_CURRENT_DOC = {
    "blocked": {"ground-infantry": ["Steep", "Obstacle", "Water", "Impassable"],
                "ground-vehicle": ["Steep", "Obstacle", "Water", "InfantryOnly", "Impassable"]},
    "passable": {"ground-infantry": ["Clear", "InfantryOnly"],
                 "ground-vehicle": ["Clear"]}}
_MOVEMENT_SCHEMAS = ("ted-passability-manifest/2", "ted-passability-manifest/3",
                     "ted-passability-manifest/4")
_MODEL_SCHEMAS = _MOVEMENT_SCHEMAS[1:]


def passability_movement_docs(tmp_path, *, schema="ted-passability-manifest/2",
                              subjects=None, model=None, barrier_code="Impassable",
                              obstacle_code="Impassable",
                              overrides=None, calibration_overrides=None,
                              drop_calibrations=False, map_a_codes=None,
                              map_b_codes=None,
                              barrier_band_rows=range(15, 20),
                              barrier_band_gap=None, barrier_band_diagonal_gap=None,
                              barrier_band_oblique=None, barrier_band_notch=None,
                              obstacle_radius=210.0,
                              obstacle_is_a_band=False,
                              code_sources=None):
    """Synthetic three-run ``/2`` passability manifest + source archive under
    tmp_path (maps/mapa.ted 40x30, maps/mapb.ted 30x44, both with a land
    c:103 playable rect). Returns (manifest_path, source_archive_path,
    maps_dir, manifest_doc).

    ``schema`` ".../1" emits the shipped one-schema document (no calibrations,
    no movement, oracle sentinel "deferred-to-movement-spec") over the SAME
    maps, for the cross-schema refusal tests. ``overrides`` is a
    {run_id: {key: value}} patch applied to each run's ``movement`` object
    after it is built; ``calibration_overrides`` is a {pristine_sha256_index:
    {...}} patch keyed by 0 (map A) or 1 (map B); ``drop_calibrations`` removes
    the top-level array from a ".../2" document.

    ``schema`` ".../3" emits the Stage B document: each run's movement gains
    `subject` (`subjects` = {run_id: code name}, default every run
    "Impassable"), the root gains `model` (`model` = a names document, default
    MOVEMENT_MODEL_CURRENT_DOC) and DROPS coverage_contract. `barrier_code` is the
    code NAME run A's band operation writes; `obstacle_code` the code both
    obstacle discs write (run B by VALUE, run C by NAME, preserving the
    name/value addressing shape).

    ``schema`` ".../4" emits the natural-water document: /3 plus each run's
    movement ``code_source`` (``code_sources`` = {run_id: "authored" |
    "natural"}, default every run "authored"). A "natural" run is supported
    for ``syn-nonsquare-obstacle`` only (map B is its own): the obstacle disc
    is BAKED into map B's pristine plane and the run's plan becomes
    ``replace <obstacle_code> -> Clear`` over the same disc, so the promoted
    artifact is the cleared map; the pinned geometry is unchanged because the
    barrier plane (pristine) equals the authored row's promoted plane and the
    control plane (staged) the authored row's pristine plane.

    The remaining keywords reshape the synthetic geometry for the precheck
    refusal tests: ``map_a_codes`` replaces map A's pristine plane and
    ``map_b_codes`` map B's (applied BEFORE a natural disc is baked);
    ``barrier_band_*`` reshape run A's second operation (rows, a one-column
    gap, a diagonal staircase, an oblique |ix - iy| <= k band, or (``notch``)
    an explicit landlocked cell set carved out of the plain band -- each
    written as a list of rect operations); ``obstacle_radius`` resizes run
    B's disc and ``obstacle_is_a_band`` replaces it with a separating band.
    """
    import base64, hashlib, json
    from eaw_formats import ted_passability as tp, ted_terrain
    from eaw_formats.ted_format import parse
    from eaw_formats.ted_sculpt_evidence import canonical_json_bytes, canonical_json_sha256

    a_codes = [0x1] * 1200
    a_codes[2 * 30 + 2] = 0x2                     # vertex (2,2) Steep
    if map_a_codes is not None:
        a_codes = list(map_a_codes)
        assert len(a_codes) == 1200
    map_a = movement_map(40, 30, codes=a_codes, light=0xDD)
    b_codes = [0x1] * 1320
    b_codes[10 * 44 + 22] = 0x2                   # vertex (10,22) Steep pocket
    b_codes[20 * 44 + 22] = 0x2                   # vertex (20,22) Steep pocket
    if map_b_codes is not None:
        b_codes = list(map_b_codes)
        assert len(b_codes) == 1320
    b_bounds = land_bounds((20.0, 20.0, 0.0), (560.0, 840.0, 0.0))
    map_b = movement_map(30, 44, codes=b_codes, bounds=b_bounds, light=0xCC)
    v4 = schema == "ted-passability-manifest/4"
    code_sources = {"syn-barrier": "authored", "syn-obstacle": "authored",
                    "syn-nonsquare-obstacle": "authored", **(code_sources or {})}
    natural_runs = {run_id for run_id, source in code_sources.items()
                    if source == "natural"}
    assert natural_runs <= {"syn-nonsquare-obstacle"}, \
        "a natural fixture row is supported for syn-nonsquare-obstacle only (map B)"

    plans = {
        # run A (barrier): op0 paints Clear by NAME over ix 0..5, iy 0..16 --
        # it turns the (2,2) Steep vertex Clear (multi_code) and overlaps op1
        # on ix 0..5, iy 15..16, where swapping the two changes the plane
        # (overlap_and_order). op1 paints the full-width band iy 15..19.
        "syn-barrier": {"operations": [
            {"op": "paint", "region": {"shape": "rect", "x_min": 0.0, "y_min": 0.0,
                                       "x_max": 100.0, "y_max": 320.0},
             "code": "Clear"},
            {"op": "paint", "region": {"shape": "rect", "x_min": -20.0, "y_min": 300.0,
                                       "x_max": 800.0, "y_max": 380.0},
             "code": "Impassable"}]},
        # run B (obstacle): replace by VALUE over a r = 210 disc at (400, 300)
        # = vertex (20, 15), 10.5 vertices of radius.
        "syn-obstacle": {"operations": [
            {"op": "replace", "region": {"shape": "circle", "x": 400.0, "y": 300.0,
                                         "radius": 210.0},
             "code": 256, "from": 1}]},
        # run C (obstacle, non-square map): the same disc at (300, 440) =
        # vertex (15, 22); replace...from Clear leaves the two Steep vertices
        # inside the disc as ENCLOSED pockets.
        "syn-nonsquare-obstacle": {"operations": [
            {"op": "replace", "region": {"shape": "circle", "x": 300.0, "y": 440.0,
                                         "radius": 210.0},
             "code": "Impassable", "from": "Clear"}]},
    }
    movement_schema = schema in _MOVEMENT_SCHEMAS
    v3 = schema in _MODEL_SCHEMAS
    subjects = {"syn-barrier": "Impassable", "syn-obstacle": "Impassable",
                "syn-nonsquare-obstacle": "Impassable", **(subjects or {})}
    model = MOVEMENT_MODEL_CURRENT_DOC if model is None else model
    if barrier_band_gap is not None or barrier_band_diagonal_gap is not None \
            or barrier_band_oblique is not None or barrier_band_notch is not None:
        cells = _barrier_band_cells(barrier_band_rows, barrier_band_gap,
                                    barrier_band_diagonal_gap, barrier_band_oblique,
                                    barrier_band_notch)
        op0 = plans["syn-barrier"]["operations"][0]
        plans["syn-barrier"]["operations"] = [op0] + _spans_to_operations(cells)
    elif tuple(barrier_band_rows) != tuple(range(15, 20)):
        plans["syn-barrier"]["operations"][1] = _barrier_band_operation(barrier_band_rows)
    if obstacle_is_a_band:
        # A VERTICAL full-height band between stage (ix 5) and target (ix 35)
        # -- both sit on iy 15, so a horizontal band would swallow them; this
        # one separates ix<20 from ix>20 without touching either endpoint.
        plans["syn-obstacle"]["operations"] = [
            {"op": "replace", "region": {"shape": "rect", "x_min": 380.0,
                                         "y_min": -20.0, "x_max": 420.0,
                                         "y_max": 620.0},
             "code": 256, "from": 1}]
    elif obstacle_radius != 210.0:
        plans["syn-obstacle"]["operations"][0]["region"]["radius"] = obstacle_radius

    for op in plans["syn-barrier"]["operations"][1:]:
        op["code"] = barrier_code                                   # by NAME
    plans["syn-obstacle"]["operations"][0]["code"] = tp.resolve_code(obstacle_code, "obstacle_code")   # by VALUE
    plans["syn-nonsquare-obstacle"]["operations"][0]["code"] = obstacle_code                          # by NAME
    if "syn-nonsquare-obstacle" in natural_runs:
        # bake the authored disc into map B's pristine plane, then invert the
        # plan: the natural row CLEARS the body the pristine map carries.
        ted_b = parse(map_b)
        hgrid_b = ted_terrain.read_height_grid(ted_b)
        pgrid_b = tp.read_passability_grid(ted_b, hgrid_b)
        baked = tp.apply_operations(
            hgrid_b, pgrid_b, tp.validate_plan(plans["syn-nonsquare-obstacle"]))
        map_b = movement_map(30, 44, codes=list(baked.new_codes), bounds=b_bounds,
                             light=0xCC)
        op = plans["syn-nonsquare-obstacle"]["operations"][0]
        op["code"], op["from"] = "Clear", obstacle_code
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir(parents=True)
    (maps_dir / "mapa.ted").write_bytes(map_a)
    (maps_dir / "mapb.ted").write_bytes(map_b)

    movements = {
        "syn-barrier": {
            "class": "barrier",
            "start": {"x": 200.0, "y": 100.0}, "stage": {"x": 200.0, "y": 200.0},
            "target": {"x": 200.0, "y": 480.0},
            "unit": {"name": "syn-squad", "locomotor": "ground-infantry"},
            "tolerances": dict(_BARRIER_TOLERANCES),
            "deadline_s": 27, "stage_deadline_s": 21,
            "sample_interval_s": 3, "squad_count": 1},
        "syn-obstacle": {
            "class": "obstacle",
            "start": {"x": 100.0, "y": 100.0}, "stage": {"x": 100.0, "y": 300.0},
            "target": {"x": 700.0, "y": 300.0},
            "unit": {"name": "syn-squad", "locomotor": "ground-vehicle"},
            "tolerances": dict(_OBSTACLE_TOLERANCES),
            "deadline_s": 60, "stage_deadline_s": 24,
            "sample_interval_s": 3, "squad_count": 1},
        "syn-nonsquare-obstacle": {
            "class": "obstacle",
            "start": {"x": 100.0, "y": 100.0}, "stage": {"x": 300.0, "y": 100.0},
            "target": {"x": 300.0, "y": 780.0},
            "unit": {"name": "syn-squad", "locomotor": "ground-vehicle"},
            "tolerances": dict(_OBSTACLE_TOLERANCES),
            "deadline_s": 60, "stage_deadline_s": 24,
            "sample_interval_s": 3, "squad_count": 1},
    }
    for run_id, movement in movements.items():
        movement.update(_MOVEMENT_GEOMETRY[run_id])
        if v3:
            movement["subject"] = {"code": subjects[run_id]}
        if v4:
            movement["code_source"] = code_sources[run_id]
        if overrides and run_id in overrides:
            movement.update(overrides[run_id])
            movement = {k: v for k, v in movement.items() if v is not _DROP}
            movements[run_id] = movement

    def code_doc(value):
        return None if value is None else {"value": value, "name": tp.KNOWN_CODES[value]}

    def run_doc(run_id, raw, width, height, source_path):
        plan_doc = plans[run_id]
        plan_bytes = canonical_json_bytes(plan_doc)
        ted = parse(raw)
        hgrid = ted_terrain.read_height_grid(ted)
        pgrid = tp.read_passability_grid(ted, hgrid)
        result = tp.apply_operations(hgrid, pgrid, tp.validate_plan(plan_doc))
        staged = tp.write_passability_grid(ted, pgrid, result.new_codes).to_bytes(use_cache=False)
        changed = [p for p in range(len(pgrid.codes)) if pgrid.codes[p] != result.new_codes[p]]
        control = next(p for p in range(len(pgrid.codes)) if p not in result.selected)
        probe = changed[0]

        def xy(p):   # storage index -> world position, via tp.transpose_index
            # transpose_index(width, height, h) maps heightfield index h to
            # storage index p; swapping width/height recovers h from p
            # (p's own storage law read backwards), avoiding a second,
            # uncontrolled copy of ix*height+iy here.
            h = tp.transpose_index(height, width, p)
            return (h % width) * 20.0, (h // width) * 20.0

        oracle = {"load": "must-succeed", "capture": "must-succeed",
                  "recomputed_code_relations": "all-must-pass",
                  "movement_oracle": ("minimap-track/1" if movement_schema
                                      else "deferred-to-movement-spec")}
        doc = {
            "run_id": run_id, "artifact_id": f"artifact-{run_id}",
            "plan_id": f"plan-{run_id}", "map_family": "synthetic",
            "provenance": "synthetic test fixture", "source_path": source_path,
            "source_byte_length": len(raw),
            "pristine_sha256": hashlib.sha256(raw).hexdigest(),
            "width": width, "height": height, "sample_count": width * height,
            "plan_json_base64": base64.b64encode(plan_bytes).decode("ascii"),
            "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
            "passability_sha256": hashlib.sha256(tp.payload_bytes(pgrid)).hexdigest(),
            "expected_operations": [{"op": op.op, "code": code_doc(op.code),
                                     "from": code_doc(op.from_code)}
                                    for op in result.operations],
            "expected_counts": {"cells_selected": result.cells_selected,
                                "cells_changed": result.cells_changed,
                                "cells_already_target": result.cells_already_target},
            "expected_codes_written": [code_doc(c) for c in result.codes_written],
            "expected_staged_sha256": hashlib.sha256(staged).hexdigest(),
            "expected_promoted_sha256": hashlib.sha256(staged).hexdigest(),
            "t2": {"canonical_artifact_name": f"artifact-{run_id}.ted",
                   "probes": [{"name": "p", "x": xy(probe)[0], "y": xy(probe)[1],
                               "sample_index": probe,
                               "expected_pristine_code": pgrid.codes[probe],
                               "expected_code": result.new_codes[probe]}],
                   "control_probes": [{"name": "c", "x": xy(control)[0],
                                       "y": xy(control)[1], "sample_index": control}],
                   "capture_procedure": {
                       "kind": "foreground-verified-postmessage-capture/1",
                       "steps": ["load", "capture"]},
                   "oracle": oracle},
        }
        if movement_schema:
            doc["movement"] = movements[run_id]
        return doc

    rows = [run_doc("syn-barrier", map_a, 40, 30, "maps/mapa.ted"),
            run_doc("syn-obstacle", map_a, 40, 30, "maps/mapa.ted"),
            run_doc("syn-nonsquare-obstacle", map_b, 30, 44, "maps/mapb.ted")]
    source_archive_doc = {
        "schema": "ted-heightfield-sculpt-source-archive/1",
        "maps": [
            {"pristine_sha256": hashlib.sha256(map_a).hexdigest(),
             "source_path": "maps/mapa.ted", "source_byte_length": len(map_a),
             "map_family": "synthetic", "provenance": "synthetic test fixture"},
            {"pristine_sha256": hashlib.sha256(map_b).hexdigest(),
             "source_path": "maps/mapb.ted", "source_byte_length": len(map_b),
             "map_family": "synthetic", "provenance": "synthetic test fixture"}]}
    manifest_doc = {
        "schema": schema,
        "minimum_sample_count": 1200,
        "editor": {"version": "synthetic-editor",
                   "executable_path": "C:/synthetic/editor.exe",
                   "executable_sha256": "a" * 64},
        "game": {"foc_executable_path": "C:/synthetic/foc.exe",
                 "foc_executable_sha256": "b" * 64,
                 "product_or_build_version": "synthetic-build",
                 "launch_arguments": [], "mod_root": "C:/synthetic/mod",
                 "map_installation_path": "C:/synthetic/maps",
                 "scenario_or_menu_identity": "synthetic-scenario"},
        "source_archive_manifest_sha256": canonical_json_sha256(source_archive_doc),
        "coverage_contract": {k: True for k in (
            "paint_and_replace", "rect_and_circle", "name_and_value_addressing",
            "replace_unchanged_samples", "overlap_and_order", "multi_code",
            "impassable_written", "distinct_pristine_maps", "non_square_map",
            "heightfield_preserved")},
        "runs": rows,
    }
    if v3:
        del manifest_doc["coverage_contract"]
        manifest_doc["model"] = model
    if movement_schema and not drop_calibrations:
        calibrations = []
        for index, (raw, marks, fit) in enumerate((
                (map_a, _MAP_A_MARKS, _MAP_A_FIT), (map_b, _MAP_B_MARKS, _MAP_B_FIT))):
            entry = {"pristine_sha256": hashlib.sha256(raw).hexdigest(),
                     "half": 2,
                     "marks": [{"ix": ix, "iy": iy} for ix, iy in marks],
                     "marks_artifact_sha256": hashlib.sha256(
                         _movement_marks_artifact(raw, marks, 2)).hexdigest(),
                     "residual_tolerance_px": 1.0, "hidden_margin_px": 20,
                     "screen": dict(MOVEMENT_SCREEN), "nominal_fit": dict(fit)}
            if calibration_overrides and index in calibration_overrides:
                entry.update(calibration_overrides[index])
                entry = {k: v for k, v in entry.items() if v is not _DROP}
            calibrations.append(entry)
        manifest_doc["calibrations"] = calibrations
    manifest_path = tmp_path / "manifest.json"
    archive_path = tmp_path / "source_archive.json"
    manifest_path.write_bytes(canonical_json_bytes(manifest_doc))
    archive_path.write_bytes(canonical_json_bytes(source_archive_doc))
    return manifest_path, archive_path, maps_dir, manifest_doc


def _movement_sample(fit, vertex, t_s, *, pixels=12, blob_count=1, half_px=4,
                     hostile_pixels=0, hostile_nearest_px=None):
    px = fit["sx"] * vertex[0] + fit["x0"]
    py = fit["sy"] * vertex[1] + fit["y0"]
    return {"t_s": float(t_s), "px": float(px), "py": float(py), "pixels": pixels,
            "blob_count": blob_count,
            "bbox": {"left": round(px - half_px), "top": round(py - half_px),
                     "right": round(px + half_px), "bottom": round(py + half_px)},
            "hostile_pixels": hostile_pixels,
            "hostile_nearest_px": hostile_nearest_px}


def _movement_leg(fit, vertices, interval, deadline, *, pad_to_deadline=False, **kw):
    """Samples along `vertices`, strided so the last t_s fits the leg's
    deadline, and (for a leg that never arrives) padded with repeats of the
    last vertex until t_s reaches deadline - interval, so track-truncated does
    not fire on an honouring stall."""
    import math as _math
    span = max(len(vertices) - 1, 1)
    stride = max(1, _math.ceil(span * interval / deadline))
    chosen = list(vertices[::stride])
    if chosen[-1] != vertices[-1]:
        chosen.append(vertices[-1])
    if pad_to_deadline:
        while (len(chosen) - 1) * interval < deadline - interval:
            chosen.append(vertices[-1])
    return [_movement_sample(fit, vertex, index * interval, **kw)
            for index, vertex in enumerate(chosen)]


def movement_captures_doc(manifest_doc, *, marks_sha, tracks=None, patch=None,
                          screen=None, visible_rect=None, park_pixel=None):
    """A ted-passability-movement-captures/1 document matching a /2 manifest.

    Default tracks are the HONOURING ones: every stage leg walks the straight
    line from start to stage and arrives; the barrier promoted test leg walks
    to the last passable vertex before the band and stalls there to the
    deadline (PASS); every other test leg walks its class's expected route and
    arrives. ``tracks`` is a {(run_id, "promoted"|"control", "stage"|"test"):
    [(ix, iy), ...] | list-of-sample-dicts} patch; ``patch`` is a callable that
    mutates the finished document in place (the refusal tests)."""
    import hashlib as _hashlib
    fits = {}
    for entry in manifest_doc["calibrations"]:
        fits[entry["pristine_sha256"]] = entry["nominal_fit"]
    document = {
        "schema": "ted-passability-movement-captures/1",
        "game": dict(manifest_doc["game"]),
        "screen": dict(screen or MOVEMENT_SCREEN),
        "visible_rect": dict(visible_rect or MOVEMENT_VISIBLE_RECT),
        "park_pixel": dict(park_pixel or MOVEMENT_PARK_PIXEL),
        "calibrations": [],
        "rows": [],
    }
    for entry in manifest_doc["calibrations"]:
        fit = entry["nominal_fit"]
        sha = entry["pristine_sha256"]
        document["calibrations"].append({
            "pristine_sha256": sha,
            "baseline_slot_sha256": sha,
            "marks_slot_sha256": marks_sha[sha],
            "baseline_capture_sha256": _hashlib.sha256(b"baseline" + sha.encode()).hexdigest(),
            "marks_capture_sha256": _hashlib.sha256(b"marks" + sha.encode()).hexdigest(),
            "elapsed_s": 20.0,
            "baseline_window_rect": dict(MOVEMENT_WINDOW_RECT),
            "marks_window_rect": dict(MOVEMENT_WINDOW_RECT),
            "mark_blobs": [
                {"px": fit["sx"] * ix + fit["x0"], "py": fit["sy"] * iy + fit["y0"],
                 "pixels": round((2 * entry["half"] + 1) ** 2
                                 * abs(fit["sx"] * fit["sy"])),
                 "bbox": {"left": round(fit["sx"] * ix + fit["x0"]
                                        - entry["half"] * abs(fit["sx"])),
                          "top": round(fit["sy"] * iy + fit["y0"]
                                       - entry["half"] * abs(fit["sy"])),
                          "right": round(fit["sx"] * ix + fit["x0"]
                                         + entry["half"] * abs(fit["sx"])),
                          "bottom": round(fit["sy"] * iy + fit["y0"]
                                          + entry["half"] * abs(fit["sy"]))}}
                for ix, iy in ((m["ix"], m["iy"]) for m in entry["marks"])],
        })
    for run in manifest_doc["runs"]:
        movement = run["movement"]
        fit = fits[run["pristine_sha256"]]
        interval = movement["sample_interval_s"]
        vertex = lambda pt: (int(pt["x"] // 20), int(pt["y"] // 20))
        start, stage, target = (vertex(movement["start"]), vertex(movement["stage"]),
                                vertex(movement["target"]))
        row = {"run_id": run["run_id"], "owner_confirmed": True, "owner_note": "",
               "promoted": None, "control": None}
        for role, slot in (("promoted", run["expected_promoted_sha256"]),
                           ("control", run["pristine_sha256"])):
            legs = {}
            for leg, default in (("stage", _MOVEMENT_DEFAULT_STAGE),
                                 ("test", _MOVEMENT_DEFAULT_TEST)):
                key = (run["run_id"], role, leg)
                supplied = (tracks or {}).get(key)
                if supplied is not None and supplied and isinstance(supplied[0], dict):
                    legs[leg] = list(supplied)
                    continue
                vertices = (list(supplied) if supplied is not None
                            else default(run, role, start, stage, target))
                legs[leg] = _movement_leg(
                    fit, vertices, interval,
                    movement["stage_deadline_s"] if leg == "stage"
                    else movement["deadline_s"],
                    pad_to_deadline=(leg == "test" and role == "promoted"
                                     and movement["class"] == "barrier"))
            row[role] = {
                "slot_sha256": slot,
                "window_rect": dict(MOVEMENT_WINDOW_RECT),
                "squad_lost": False,
                "unit": dict(movement["unit"]),
                "captures_sha256": [
                    _hashlib.sha256(f"{run['run_id']}-{role}-{i}".encode()).hexdigest()
                    for i in range(len(legs["stage"]) + len(legs["test"]))],
                "legs": {"stage": legs["stage"], "test": legs["test"]},
            }
        document["rows"].append(row)
    if patch is not None:
        patch(document)
    return document


def _movement_line(a, b):
    """The fixture's own straight vertex walk (same rule as line_walk)."""
    dix, diy = b[0] - a[0], b[1] - a[1]
    n = max(abs(dix), abs(diy)) or 1
    return [(round(a[0] + k * dix / n), round(a[1] + k * diy / n)) for k in range(n + 1)]


def _MOVEMENT_DEFAULT_STAGE(run, role, start, stage, target):
    return _movement_line(start, stage)


def _MOVEMENT_DEFAULT_TEST(run, role, start, stage, target):
    """Barrier promoted: walk to the last passable vertex before the band and
    stall (the honouring PASS shape). Everything else: walk to the target,
    the obstacle promoted leg bowing around the disc."""
    movement = run["movement"]
    # The BARRIER-role slot is the one driven with the subject body standing:
    # "promoted" on an authored row, "control" (the pristine map) on a /4
    # natural row -- the slot binding itself never changes.
    barrier_role = "control" if movement.get("code_source") == "natural" else "promoted"
    if movement["class"] == "barrier" and role == barrier_role:
        line = _movement_line(stage, target)
        stop = movement["expected_max_run"]
        first_blocked = len(line) - 1
        for index, vertexpoint in enumerate(line):
            if index and _MOVEMENT_BAND_ROWS[0] <= vertexpoint[1] <= _MOVEMENT_BAND_ROWS[1]:
                first_blocked = index
                break
        return line[:first_blocked]
    if movement["class"] == "obstacle" and role == barrier_role:
        # a bow that clears the disc: out to the side, along, and back in.
        bow = 12
        if stage[1] == target[1]:                       # horizontal row
            apex_y = stage[1] + bow
            waypoints = [stage, (stage[0], apex_y), (target[0], apex_y), target]
        else:                                           # vertical row
            apex_x = stage[0] + bow
            waypoints = [stage, (apex_x, stage[1]), (apex_x, target[1]), target]
        route = []
        for a, b in zip(waypoints, waypoints[1:]):
            leg = _movement_line(a, b)
            route.extend(leg if not route else leg[1:])
        return route
    return _movement_line(stage, target)


_MOVEMENT_BAND_ROWS = (15, 19)


# --- the design notes (canvas) fixture builders ---------------------
# The editor's File > New Land / New Space product shapes (canvas design
# section 9), hand-assembled so the true tree is known by construction.

# The editor's own id order: 0x28 after 0x17, 0x29 after 0x1B (60/60 corpus
# maps and every C1-0 product, 2026-09-17).
CANVAS_CAMERA_IDS = (tuple(range(0x00, 0x18)) + (0x28,) + tuple(range(0x18, 0x1C))
                     + (0x29,) + tuple(range(0x1C, 0x28)))


def camera_stream(*, target=(0.0, 0.0, 0.0), pitch=50.0, yaw=0.0,
                  distance=460.0):
    """The 42-mini editor camera/view-state stream (ids 0x00-0x29 in the
    editor's order; 0x02/0x16/0x27 12 B, 0x17/0x1C 1 B, the rest 4 B =
    270 B). 0x00 pitch,
    0x01 yaw, 0x02 target, 0x03/0x04 the distance pair, 0x16 the session
    copy of the target; every other cell zero."""
    parts = []
    for mini_id in CANVAS_CAMERA_IDS:
        if mini_id in (0x02, 0x16):
            payload = _f32x3(target)
        elif mini_id == 0x27:
            payload = b"\x00" * 12
        elif mini_id in (0x17, 0x1C):
            payload = b"\x00"
        elif mini_id == 0x00:
            payload = struct.pack("<f", pitch)
        elif mini_id == 0x01:
            payload = struct.pack("<f", yaw)
        elif mini_id in (0x03, 0x04):
            payload = struct.pack("<f", distance)
        else:
            payload = b"\x00" * 4
        parts.append(mini(mini_id, payload))
    out = b"".join(parts)
    assert len(out) == 270
    return out


CANVAS_HEADER_DEFAULT = (0x00, 0x01, 0x02, 0x03, 0x0A, 0x0B, 0x10, 0x11, 0x12)


def canvas_header(ids, *, kind=1, world=(0.0, 0.0), num_players=2, levels=5,
                  flag=0):
    """The root c:0 header with the given mini ids in that order, encoded
    as the ted_fields rows do: 0x00 u32 513, 0x01 u32 kind, 0x02 u32,
    0x03 u32, 0x0A utf16z (empty), 0x0B u8 0, 0x10/0x11 f32, 0x12 u8."""
    body = b""
    for mini_id in ids:
        if mini_id == 0x00:
            body += mini(0x00, struct.pack("<I", 513))
        elif mini_id == 0x01:
            body += mini(0x01, struct.pack("<I", kind))
        elif mini_id == 0x02:
            body += mini(0x02, struct.pack("<I", num_players))
        elif mini_id == 0x03:
            body += mini(0x03, struct.pack("<I", levels))
        elif mini_id == 0x0A:
            body += mini(0x0A, b"\x00\x00")
        elif mini_id == 0x0B:
            body += mini(0x0B, b"\x00")
        elif mini_id == 0x10:
            body += mini(0x10, struct.pack("<f", world[0]))
        elif mini_id == 0x11:
            body += mini(0x11, struct.pack("<f", world[1]))
        elif mini_id == 0x12:
            body += mini(0x12, bytes((flag,)))
        else:
            raise ValueError(f"no encoding for header mini {mini_id:#04x}")
    return properties_chunk(body)


def canvas_land_template(m0, m1, *, header=CANVAS_HEADER_DEFAULT,
                         bounds=(640.0, 640.0, 640.0, 640.0), camera="42",
                         layer_slots=64, zone_list=True, flat=(0, 0, 0),
                         code=0x1, rim=None, cells=None, codes=None,
                         records=(), team_entries=(), camera_target=(0.0, 0.0, 0.0)):
    """The File > New Land product shape at m0 x m1 vertices: c:0 header +
    c:1{ c:100, c:101{ c:0 [0x00,0x01,0x04,0x05], c:7/c:8 raw 32 B, c:5
    heightfield, c:2 layer list, c:6/c:9 }, c:10A, c:102{ c:0, c:1, c:8 },
    c:103 [0x05,0x06], c:10B, c:10C } (+ an optional root c:2).
    ``flat=(low, b2, b3)`` fills every vertex; ``cells`` (u32, iy*m0+ix)
    overrides. ``code`` fills the passability plane in STORAGE order
    (ix*m1+iy); ``rim=(width, code)`` paints a border band; ``codes``
    overrides. ``bounds=(L, B, R, T)`` are the four margins in world units.
    ``camera`` is "42" (the stream), "raw28" (an untiling 28-byte body),
    None (omitted), or explicit body bytes."""
    n = m0 * m1
    if cells is None:
        low, b2, b3 = flat
        cells = [((b3 & 0xFF) << 24) | ((b2 & 0xFF) << 16) | (low & 0xFFFF)] * n
    assert len(cells) == n
    if codes is None:
        codes = [code] * n
        if rim is not None:
            width, rim_code = rim
            for ix in range(m0):
                for iy in range(m1):
                    if min(ix, iy, m0 - 1 - ix, m1 - 1 - iy) < width:
                        codes[ix * m1 + iy] = rim_code
    assert len(codes) == n
    tprops = chunk(0x00, mini(0x00, struct.pack("<I", m0))
                   + mini(0x01, struct.pack("<I", m1))
                   + mini(0x04, struct.pack("<I", n))
                   + mini(0x05, struct.pack("<I", layer_slots)))
    names = ["GRASS.TGA"] + [""] * (layer_slots - 1)
    terrain = chunk(0x101, tprops + chunk(0x07, b"\x00" * 32) + chunk(0x08, b"\x00" * 32)
                    + chunk(0x05, b"".join(struct.pack("<I", c) for c in cells))
                    + layer_list(names) + chunk(0x06, b"") + chunk(0x09, b""),
                    container_bit=True)
    obj_list = chunk(0x01, b"".join(records), container_bit=True)
    objects = chunk(0x102, chunk(0x00, b"") + obj_list + chunk(0x08, b""),
                    container_bit=True)
    left, bottom, right, top = bounds
    play = land_bounds((left, bottom, 0.0), (20.0 * m0 - right, 20.0 * m1 - top, 0.0))
    body = chunk(0x100, b"") + terrain + passability_chunk(codes) + objects + play
    if zone_list:
        body += chunk(0x10B, b"")
    if camera == "42":
        body += chunk(0x10C, camera_stream(target=camera_target))
    elif camera == "raw28":
        body += chunk(0x10C, b"\x01" * 28)
    elif camera is not None:
        body += chunk(0x10C, camera)
    roots = [canvas_header(header, kind=1, world=(20.0 * m0, 20.0 * m1))]
    if team_entries:
        roots.append(chunk(0x02, b"".join(team_entries), container_bit=True))
    roots.append(chunk(0x01, body, container_bit=True))
    return file(*roots)


def canvas_space_template(extent=(10000.0, 10000.0), *, inset=(400.0, 400.0),
                          z=5000.0, camera=None, header=(0x00, 0x01, 0x10, 0x11)):
    """The File > New Space product shape: c:0 (kind 2, world dims) +
    c:1{ c:100, c:102{ c:0, c:1, c:8 }, c:103 [0x04,0x05,0x07,0x08], c:105
    (the 270-byte camera stream as a raw blob) }."""
    w, h = extent
    obj_list = chunk(0x01, b"", container_bit=True)
    objects = chunk(0x102, chunk(0x00, b"") + obj_list + chunk(0x08, b""),
                    container_bit=True)
    blob = camera if camera is not None else camera_stream(distance=900.0, pitch=34.0)
    body = (chunk(0x100, b"") + objects
            + space_bounds(outer=(w / 2.0, h / 2.0), inset=inset, z=z)
            + chunk(0x105, blob))
    return file(canvas_header(header, kind=2, world=(w, h)),
                chunk(0x01, body, container_bit=True))
