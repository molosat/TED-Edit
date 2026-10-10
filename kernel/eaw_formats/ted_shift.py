"""Whole-vertex land-map shift (OBSERVED TED-Edit pass 23, 2026-10-10).

Grids and hint cells wrap; object positions and zone centres translate.
All validation and replacement encoding precede mutation of the TED tree.
"""
from __future__ import annotations

import math
import struct

from .ted_format import ChunkBody, MiniBody, RawBody, TedFile
from .ted_objects import ObjectListUnreadable, _object_records, _transform_minis, _u32
from . import ted_decals, ted_hint_zones, ted_tracks


def _path(*ids):
    return tuple(("c", ident) for ident in ids)


def _one(ted, path):
    nodes = ted.find_all(path)
    if len(nodes) != 1:
        label = "/".join(f"{kind}:{ident:#x}" for kind, ident in path)
        raise ValueError(f"missing or duplicate {label}")
    return nodes[0]


def _raw(ted, path):
    node = _one(ted, path)
    if not isinstance(node.body, RawBody):
        raise ValueError(f"{path!r} must have a raw payload")
    return node


def _mini(minis, ident, size, reason):
    matches = [m for m in minis if m.mini_id == ident]
    sizes = size if isinstance(size, tuple) else (size,)
    if len(matches) != 1 or len(matches[0].payload) not in sizes:
        raise ValueError(reason)
    return matches[0]


def _translate(payload, tx, ty):
    x, y = struct.unpack("<2f", payload[:8])
    try:
        # Keep z's exact bit pattern, including NaNs and signed zero.
        return ((struct.pack("<f", x + tx) if tx else payload[:4])
                + (struct.pack("<f", y + ty) if ty else payload[4:8])
                + payload[8:])
    except (OverflowError, struct.error) as exc:
        raise ValueError("translated position exceeds f32 range") from exc


def _roll(payload, n, rows, columns):
    stride = 4 * n
    cut = (-columns % n) * 4
    result = bytearray()
    for row in range(n):
        start = ((row - rows) % n) * stride
        source = payload[start:start + stride]
        result.extend(source[cut:] + source[:cut])
    return bytes(result)


def _shift_zones(payload, n, dx, dy, tx, ty):
    try:
        zones = ted_hint_zones.parse(payload)
        for chunk in zones.chunks:
            if chunk.chunk_id != 0:
                continue
            if not chunk.container_flag:
                raise ValueError("zone record must be a container")
            zone = ted_hint_zones.Zone(chunk)
            props = [c for c in zone.children if c.chunk_id == 0]
            if len(props) != 1 or props[0].minis is None:
                raise ValueError("zone must have one properties leaf")
            # Heap-pointer ids: 4 bytes in shipped maps, 8 in retail-editor saves.
            _mini(zone.minis, 2, (4, 8), "zone id must be a 4- or 8-byte mini 0x02")
            centre = _mini(zone.minis, 5, 12,
                           "zone centre must be a 12-byte mini 0x05")
            centre.payload = _translate(centre.payload, tx, ty)
            for child in zone.children:
                if child.chunk_id not in (7, 14):
                    continue
                if not child.container_flag:
                    if child.payload or child.minis:
                        raise ValueError("zone cells/connections must be containers")
                    continue  # empty leaf form, seen in 5 shipped maps
                for record in child.children:
                    if record.chunk_id != 0 or record.minis is None:
                        raise ValueError("zone cell/connection must be a mini leaf")
                    if child.chunk_id == 14:
                        _mini(record.minis, 1, (4, 8), "connection target must be u32 or u64")
                        _mini(record.minis, 2, 4, "connection code must be u32")
                    else:
                        xy = _mini(record.minis, 1, 4,
                                   "zone cell must have a 4-byte mini 0x01")
                        _mini(record.minis, 2, 1, "zone cell flag must be u8")
                        x, y = struct.unpack("<2H", xy.payload)
                        xy.payload = struct.pack("<2H", (x + dx) % n, (y + dy) % n)
        return zones.to_bytes()
    except (ValueError, struct.error) as exc:
        raise ValueError(f"malformed hint-zone payload: {exc}") from exc


def _shift_teams(root, objects, width, dx, dy, tx, ty):
    if not isinstance(root.body, ChunkBody):
        raise ValueError("team table must be a ChunkBody of 0x0B entries")
    replacements = []
    for entry in root.body.children:
        if entry.type_id != 0x0B or not isinstance(entry.body, MiniBody):
            raise ValueError("team entry must be a mini-framed 0x0B")
        minis = entry.body.minis
        if ([m.mini_id for m in minis] != [0x0C, 0x0D, 0x0E, 0x0F]
                or any(len(m.payload) != 4 for m in minis)):
            raise ValueError("team entry must contain exactly u32/u32/f32/f32 minis 0x0C..0x0F")
        matches = objects.get(struct.unpack("<I", minis[0].payload)[0], [])
        try:
            consistent = False
            if len(matches) == 1:
                old, new = matches[0]
                old_xy = struct.unpack("<2f", old[:8])
                try:
                    consistent = all(minis[axis + 2].payload == struct.pack("<f", value / width)
                                     for axis, value in enumerate(old_xy))
                except (OverflowError, struct.error):
                    # An unrepresentable old fraction cannot match stored f32 bytes.
                    consistent = False
            if consistent:
                new_xy = struct.unpack("<2f", new[:8])
                payload = b"".join(struct.pack("<f", value / width) if delta else m.payload
                                   for m, value, delta in zip(minis[2:], new_xy, (dx, dy)))
            else:
                payload = _translate(minis[2].payload + minis[3].payload,
                                     tx / width, ty / width)
        except (OverflowError, struct.error) as exc:
            raise ValueError("translated team position exceeds f32 range") from exc
        replacements.extend(((minis[2], payload[:4]), (minis[3], payload[4:])))
    return replacements


def _shift_pairs(root, tx, ty):
    if not isinstance(root.body, RawBody):
        raise ValueError("root 3 must have a raw payload")
    payload = root.body.payload
    if len(payload) < 4 or len(payload) != 4 + 8 * struct.unpack("<I", payload[:4])[0]:
        raise ValueError("root 3 length must be 4 + 8*count")
    return payload[:4] + b"".join(_translate(payload[offset:offset + 8], tx, ty)
                                  for offset in range(4, len(payload), 8))


def _shift_overlay(ted, ident, tx, ty):
    label = f"c:1/c:0x101/c:{ident}"
    try:
        node = _raw(ted, _path(1, 0x101, ident))
        if not node.body.payload:
            return None  # Empty overlays are a no-op, including their size word.
        if ident == 9:
            records = ted_tracks.parse_tracks(node.body.payload)
            for track in records.tracks:
                for leaf in track.chunks:
                    if leaf.chunk_id != 0x102:
                        continue
                    if leaf.container_flag or leaf.minis is None:
                        raise ValueError("track points must be a mini leaf")
                    for point in leaf.minis:
                        if point.mini_id == 7:
                            if len(point.payload) != 12:
                                raise ValueError("track point must be a 12-byte mini 0x07")
                            point.payload = _translate(point.payload, tx, ty)
            container = True
        else:
            records = ted_decals.parse_decals(node.body.payload)
            for decal in records.decals:
                position = _mini(decal.minis, 3, 12,
                                 "decal position must be a 12-byte mini 0x03")
                position.payload = _translate(position.payload, tx, ty)
            container = bool(records.decals)
        payload = records.to_bytes()
        if len(payload) > 0x7fffffff:
            raise ValueError("overlay body exceeds 31-bit size")
        return node, payload, len(payload) | (0x80000000 if container else 0)
    except (ValueError, struct.error) as exc:
        raise ValueError(f"malformed {label} payload: {exc}") from exc


def shift_map(ted: TedFile, dx: int, dy: int, *, with_tracks: bool = False,
              with_decals: bool = False) -> None:
    """Mutate a measured-envelope map by integer vertices, with abs(delta) <= N.

    A zero shift is a no-op. Refusals leave the tree and source cache untouched.
    Heap-pointer minis, zone ids, connections and all record order are preserved.
    Defaults match the editor, leaving tracks and decals at world coordinates.
    with_tracks/with_decals explicitly deviate: translate their x/y by the same
    world offset without wrapping, preserving z and every other overlay byte.
    Both flags must be bools; enabled malformed overlays refuse before mutation.
    """
    if type(dx) is not int or type(dy) is not int:
        raise ValueError("dx and dy must be ints")
    if type(with_tracks) is not bool or type(with_decals) is not bool:
        raise ValueError("with_tracks and with_decals must be bools")
    if dx == dy == 0:
        return
    root_ids = [r.type_id for r in ted.roots]
    if (len(set(root_ids)) != len(root_ids) or not {0, 1} <= set(root_ids)
            or not set(root_ids) <= {0, 1, 2, 3}):
        raise ValueError("root chunks must be 0 and 1, with optional 2 and 3")
    terrain = _raw(ted, _path(1, 0x101, 5))
    passability = _raw(ted, _path(1, 0x10A))
    hints = _raw(ted, _path(1, 0x10B))
    length = len(terrain.body.payload)
    n = math.isqrt(length // 4)
    if n == 0 or length != 4 * n * n:
        raise ValueError("terrain grid length must be 4*N*N for positive integer N")
    if len(passability.body.payload) != length:
        raise ValueError("passability grid length must match terrain grid")
    if abs(dx) > n or abs(dy) > n:
        raise ValueError("abs(dx) and abs(dy) must be <= N")
    size_nodes = [ted.find_all((("c", 0), ("m", ident))) for ident in (0x10, 0x11)]
    dimensions = []
    if not any(size_nodes):
        dimensions = [n * 20.0, n * 20.0]
    else:
        for ident in (0x10, 0x11):
            node = _one(ted, (("c", 0), ("m", ident)))
            if len(node.payload) != 4:
                raise ValueError("world_width/world_height must be f32")
            dimensions.append(struct.unpack("<f", node.payload)[0])
    width, height = dimensions
    scale = width / n
    if width != height or not math.isfinite(scale) or scale <= 0:
        raise ValueError("world_width must equal world_height; vertex scale must be finite and positive")
    # By default decals and tracks are left alone, matching the retail editor
    # (pass 23); the opt-in overlays are prepared below. A non-empty c:0x102/c:0
    # appears only in 15 legacy demo maps the retail editor cannot open, so it stays
    # refused, as does c:0x102/c:8 (never non-empty in shipped maps).
    for path in (_path(1, 0x102, 0), _path(1, 0x102, 8)):
        for node in ted.find_all(path):
            if not isinstance(node.body, RawBody) or node.body.payload:
                raise ValueError(f"non-empty unsupported chunk {path!r}")
    tx, ty = dx * scale, dy * scale
    positions = []
    objects = {}
    for path in (_path(1, 0x102), _path(1, 0x102, 1)):
        nodes = ted.find_all(path)
        if len(nodes) > 1 or any(not isinstance(node.body, ChunkBody) for node in nodes):
            raise ValueError(f"unreadable object records at {path!r}")
    try:
        records = _object_records(ted)
    except ObjectListUnreadable as exc:
        raise ValueError(f"unreadable object records: {exc}") from exc
    for index, record in enumerate(records):
        minis = _transform_minis(record)
        position = _mini(minis or [], 4, 12,
                         f"object record {index} lacks a 12-byte position mini 0x04")
        shifted = _translate(position.payload, tx, ty)
        positions.append((position, shifted))
        objects.setdefault(_u32(minis, 0), []).append((position.payload, shifted))
    team_positions = (_shift_teams(_one(ted, _path(2)), objects, width, dx, dy, tx, ty)
                      if 2 in root_ids else [])
    shifted_hints = _shift_zones(hints.body.payload, n, dx, dy, tx, ty)
    replacements = [(terrain, _roll(terrain.body.payload, n, dy, dx)),
                    (passability, _roll(passability.body.payload, n, dx, dy)),
                    (hints, shifted_hints)]
    if 3 in root_ids:
        pairs = _one(ted, _path(3))
        replacements.append((pairs, _shift_pairs(pairs, tx, ty)))
    overlays = []
    for ident, enabled in ((9, with_tracks), (6, with_decals)):
        if enabled:
            replacement = _shift_overlay(ted, ident, tx, ty)
            if replacement is not None:
                overlays.append(replacement)
    # Commit only after every validation and encoding has succeeded.
    for node, payload in replacements:
        node.body = RawBody(payload)
    for position, payload in positions + team_positions:
        position.payload = payload
    for node, payload, size_word in overlays:
        node.body = RawBody(payload)
        node.raw_size_word = size_word
    ted._source = None
