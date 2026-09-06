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


def object_record(objectid, type_crc, position, rotation, rot_mirror=True):
    """A 0x44C object record. ``rot_mirror`` models the editor's 0x12
    rotation display mirror (byte-equal to 0x05 on every editor save):
    True mirrors ``rotation``, a tuple sets an explicit (stale) value, and
    None omits the mini entirely."""
    minis = (mini(0x00, struct.pack("<I", objectid))
             + mini(0x01, struct.pack("<I", type_crc))
             + mini(0x04, _f32x3(position))
             + mini(0x05, _f32x3(rotation)))
    if rot_mirror is True:
        minis += mini(0x12, _f32x3(rotation))
    elif rot_mirror is not None:
        minis += mini(0x12, _f32x3(rot_mirror))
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

        def xy(p):   # storage index -> world position (transposed law)
            return (p // height) * 20.0, (p % height) * 20.0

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
