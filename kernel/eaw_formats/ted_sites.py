"""Site model, canonical JSON, digests, equality, and overlap.

Pure data module: no dependency on the .ted kernel (`ted_format.py`). This is
the shared digest foundation for the differ, the manifest grammar, and the
attribution engine — every consumer must get byte-identical canonical JSON
for the same `Site.record()`, so the serialization rules here are load-bearing
and must not drift.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

# The ten §4 relation tokens plus the four Piece-2 object relations
#, verbatim and in spec order.
RELATIONS: tuple[str, ...] = (
    "payload-same-length",
    "payload-length-change",
    "insert",
    "delete",
    "degradation-boundary",
    "header-flag",
    "derived-size-word",
    "tail",
    "ambiguous-segment",
    "sibling-order",
    "object-insert",
    "object-delete",
    "object-transform",
    "object-mutate",
)

# All relations except the DERIVED one.
PRIMARY_RELATIONS: frozenset[str] = frozenset(RELATIONS) - {"derived-size-word"}

# The OBJECTID-keyed object-list relations. Their
# locus is {parent_path, objectid}; overlap between two of them requires
# BOTH coordinates equal.
OBJECT_RELATIONS: frozenset[str] = frozenset(
    {"object-insert", "object-delete", "object-transform", "object-mutate"})


def seg(kind: str, id_: int, occ: int) -> dict:
    """Build one occurrence-path segment: {"kind", "id", "occ"}."""
    if kind not in ("c", "m"):
        raise ValueError(f"seg: kind must be 'c' or 'm', got {kind!r}")
    if not isinstance(id_, int) or isinstance(id_, bool) or id_ < 0:
        raise ValueError(f"seg: id_ must be a non-negative int, got {id_!r}")
    if not isinstance(occ, int) or isinstance(occ, bool) or occ < 0:
        raise ValueError(f"seg: occ must be a non-negative int, got {occ!r}")
    return {"kind": kind, "id": id_, "occ": occ}


@dataclass(frozen=True, eq=False)
class Site:
    """A single differential site. Identity is (relation, locus, delta);
    `spans` is report-only and excluded from `record()`, digests, equality,
    and hashing. `eq=False` disables the dataclass-generated `__eq__`
    (which would compare `spans` too, and whose generated `__hash__` would
    raise `TypeError` on the unhashable `locus`/`delta` dicts) in favor of
    the record-derived versions below."""
    relation: str
    locus: dict
    delta: object
    spans: tuple = field(default=())

    def record(self) -> dict:
        return {"relation": self.relation, "locus": self.locus, "delta": self.delta}

    def __eq__(self, other) -> bool:
        if not isinstance(other, Site):
            return NotImplemented
        return self.record() == other.record()

    def __hash__(self) -> int:
        return hash(_canonical_record(self))


def _assert_canonical_domain(obj) -> None:
    """Assert `obj` lies within the restricted canonical-JSON value domain:
    str/int/bool/list/dict only, ASCII strings, no floats, no None."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, int):
        return
    if isinstance(obj, str):
        try:
            obj.encode("ascii")
        except UnicodeEncodeError as e:
            raise ValueError(f"canonical_json: non-ASCII string {obj!r}") from e
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"canonical_json: non-str key {k!r}")
            try:
                k.encode("ascii")
            except UnicodeEncodeError as e:
                raise ValueError(f"canonical_json: non-ASCII key {k!r}") from e
            _assert_canonical_domain(v)
        return
    if isinstance(obj, list):
        for v in obj:
            _assert_canonical_domain(v)
        return
    raise ValueError(f"canonical_json: value outside restricted domain: {obj!r}")


def canonical_json(obj) -> bytes:
    """RFC-8785-style canonical JSON for the restricted domain used by site
    records and journal events: keys sorted at every level, no insignificant
    whitespace, base-10 ints, ASCII only."""
    _assert_canonical_domain(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _canonical_record(site: Site) -> bytes:
    # A Site is frozen and its interior locus/delta dicts are never mutated
    # (audited across ted_diff and every eaw_campaign consumer), so its canonical
    # JSON is a stable function of the object. The verifier hashes and digests the
    # same Site objects at every historical prefix (__hash__ for set membership,
    # site_digest for accepted_hashes / claimable_evidence), so memoizing the
    # canonical bytes on the instance -- a private field that record(), __eq__,
    # and __hash__ all ignore -- is transparent and turns O(prefixes)
    # canonical-JSON passes (each a full recursive domain walk of a megabyte-long
    # land-map delta) over one Site into one.
    cached = site.__dict__.get("_canon_cache")
    if cached is not None:
        return cached
    canon = canonical_json(site.record())
    object.__setattr__(site, "_canon_cache", canon)
    return canon


def site_digest(site: Site) -> str:
    cached = site.__dict__.get("_digest_cache")
    if cached is not None:
        return cached
    digest = hashlib.sha256(_canonical_record(site)).hexdigest()
    object.__setattr__(site, "_digest_cache", digest)
    return digest


def sites_equal(a: Site, b: Site) -> bool:
    return a.record() == b.record()


# --- §7 per-relation locus/delta schema -----------------------------------

def _is_path(v) -> bool:
    return isinstance(v, list) and all(
        isinstance(s, dict) and set(s.keys()) == {"kind", "id", "occ"} for s in v
    )


def _is_range(v) -> bool:
    return isinstance(v, dict) and set(v.keys()) == {"start", "end"}


def _is_range_list(v) -> bool:
    return isinstance(v, list) and all(_is_range(r) for r in v)


_HEX_CHARS = frozenset("0123456789abcdef")


def _is_hex_str(v) -> bool:
    if not isinstance(v, str) or len(v) % 2 != 0:
        return False
    # `frozenset.issuperset` consumes the string in C; identical result to the
    # per-char `all(c in ...)` but ~40x faster on the megabyte-long delta hex of
    # a land-map payload site, which `validate_site` scans on every diff.
    return _HEX_CHARS.issuperset(v)


def _is_sha256_hex(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and _is_hex_str(v)


def _is_delta_run_list(v) -> bool:
    if not isinstance(v, list):
        return False
    for entry in v:
        if not isinstance(entry, dict) or set(entry.keys()) != {"offset", "before", "after"}:
            return False
        if not isinstance(entry["offset"], int) or isinstance(entry["offset"], bool):
            return False
        if not (_is_hex_str(entry["before"]) and _is_hex_str(entry["after"])):
            return False
    return True


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_hex_str_list(v) -> bool:
    return isinstance(v, list) and all(_is_hex_str(x) for x in v)


def _is_kind_id_pair(v) -> bool:
    return (isinstance(v, list) and len(v) == 2
            and v[0] in ("c", "m") and _is_int(v[1]))


def _is_kind_id_pair_list(v) -> bool:
    return isinstance(v, list) and all(_is_kind_id_pair(x) for x in v)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def validate_site(site: Site) -> None:
    """Raise ValueError unless locus/delta keys exactly match the §7
    per-relation schema (no extras, none missing) and value shapes hold."""
    rel = site.relation
    locus = site.locus
    delta = site.delta
    _check(rel in RELATIONS, f"validate_site: unknown relation {rel!r}")
    _check(isinstance(locus, dict), "validate_site: locus must be a dict")

    if rel in ("payload-same-length", "payload-length-change"):
        _check(set(locus.keys()) == {"path_a", "path_b", "ranges_a", "ranges_b"},
               f"validate_site[{rel}]: locus keys must be path_a/path_b/ranges_a/ranges_b")
        _check(_is_path(locus["path_a"]) and _is_path(locus["path_b"]),
               f"validate_site[{rel}]: path_a/path_b must be occurrence paths")
        _check(_is_range_list(locus["ranges_a"]) and _is_range_list(locus["ranges_b"]),
               f"validate_site[{rel}]: ranges_a/ranges_b must be range lists")
        _check(_is_delta_run_list(delta), f"validate_site[{rel}]: delta must be a run list")

    elif rel in ("insert", "delete"):
        _check(set(locus.keys()) == {"parent_path", "id", "pos"},
               f"validate_site[{rel}]: locus keys must be parent_path/id/pos")
        _check(_is_path(locus["parent_path"]), f"validate_site[{rel}]: parent_path must be an occurrence path")
        _check(_is_int(locus["id"]) and locus["id"] >= 0, f"validate_site[{rel}]: id must be a non-negative int")
        _check(_is_int(locus["pos"]) and locus["pos"] >= 0, f"validate_site[{rel}]: pos must be a non-negative int")
        _check(isinstance(delta, dict) and set(delta.keys()) == {"node_sha256"},
               f"validate_site[{rel}]: delta must be {{node_sha256}}")
        _check(_is_hex_str(delta["node_sha256"]), f"validate_site[{rel}]: node_sha256 must be lowercase hex")

    elif rel in ("header-flag", "derived-size-word"):
        _check(set(locus.keys()) == {"path", "word"},
               f"validate_site[{rel}]: locus keys must be path/word")
        _check(_is_path(locus["path"]), f"validate_site[{rel}]: path must be an occurrence path")
        _check(_is_int(locus["word"]) and locus["word"] >= 0, f"validate_site[{rel}]: word must be a non-negative int")
        _check(isinstance(delta, dict) and set(delta.keys()) == {"before", "after"},
               f"validate_site[{rel}]: delta must be {{before, after}}")
        _check(_is_int(delta["before"]) and _is_int(delta["after"]),
               f"validate_site[{rel}]: before/after must be ints")

    elif rel == "degradation-boundary":
        _check(set(locus.keys()) == {"path"}, "validate_site[degradation-boundary]: locus keys must be path")
        _check(_is_path(locus["path"]), "validate_site[degradation-boundary]: path must be an occurrence path")
        _check(isinstance(delta, dict) and set(delta.keys()) == {"a_kind", "b_kind"},
               "validate_site[degradation-boundary]: delta must be {a_kind, b_kind}")
        _check(isinstance(delta["a_kind"], str) and isinstance(delta["b_kind"], str),
               "validate_site[degradation-boundary]: a_kind/b_kind must be strings")

    elif rel == "tail":
        _check(set(locus.keys()) == {"tail", "ranges_a", "ranges_b"},
               "validate_site[tail]: locus keys must be tail/ranges_a/ranges_b")
        _check(locus["tail"] is True, "validate_site[tail]: tail must be True")
        _check(_is_range_list(locus["ranges_a"]) and _is_range_list(locus["ranges_b"]),
               "validate_site[tail]: ranges_a/ranges_b must be range lists")
        _check(_is_delta_run_list(delta), "validate_site[tail]: delta must be a run list")

    elif rel == "ambiguous-segment":
        _check(set(locus.keys()) == {"parent_path", "id"},
               "validate_site[ambiguous-segment]: locus keys must be parent_path/id")
        _check(_is_path(locus["parent_path"]), "validate_site[ambiguous-segment]: parent_path must be an occurrence path")
        _check(_is_int(locus["id"]) and locus["id"] >= 0, "validate_site[ambiguous-segment]: id must be a non-negative int")
        _check(isinstance(delta, dict) and set(delta.keys()) == {"a_hashes", "b_hashes"},
               "validate_site[ambiguous-segment]: delta must be {a_hashes, b_hashes}")
        _check(_is_hex_str_list(delta["a_hashes"]) and _is_hex_str_list(delta["b_hashes"]),
               "validate_site[ambiguous-segment]: a_hashes/b_hashes must be lists of hex strings")

    elif rel == "sibling-order":
        _check(set(locus.keys()) == {"parent_path"}, "validate_site[sibling-order]: locus keys must be parent_path")
        _check(_is_path(locus["parent_path"]), "validate_site[sibling-order]: parent_path must be an occurrence path")
        _check(isinstance(delta, dict) and set(delta.keys()) == {"a_order", "b_order"},
               "validate_site[sibling-order]: delta must be {a_order, b_order}")
        _check(_is_kind_id_pair_list(delta["a_order"]) and _is_kind_id_pair_list(delta["b_order"]),
               "validate_site[sibling-order]: a_order/b_order must be lists of [kind, id] pairs")

    elif rel in ("object-insert", "object-delete"):
        _check(set(locus.keys()) == {"parent_path", "objectid"},
               f"validate_site[{rel}]: locus keys must be parent_path/objectid")
        _check(_is_path(locus["parent_path"]),
               f"validate_site[{rel}]: parent_path must be an occurrence path")
        _check(_is_int(locus["objectid"]) and locus["objectid"] >= 0,
               f"validate_site[{rel}]: objectid must be a non-negative int")
        _check(isinstance(delta, dict) and set(delta.keys()) == {"node_sha256"},
               f"validate_site[{rel}]: delta must be {{node_sha256}}")
        _check(_is_sha256_hex(delta["node_sha256"]),
               f"validate_site[{rel}]: node_sha256 must be 64 lowercase hex chars")

    elif rel in ("object-transform", "object-mutate"):
        _check(set(locus.keys()) == {"parent_path", "objectid"},
               f"validate_site[{rel}]: locus keys must be parent_path/objectid")
        _check(_is_path(locus["parent_path"]),
               f"validate_site[{rel}]: parent_path must be an occurrence path")
        _check(_is_int(locus["objectid"]) and locus["objectid"] >= 0,
               f"validate_site[{rel}]: objectid must be a non-negative int")
        _check(isinstance(delta, dict)
               and set(delta.keys()) == {"node_sha256_a", "node_sha256_b"},
               f"validate_site[{rel}]: delta must be {{node_sha256_a, node_sha256_b}}")
        _check(_is_sha256_hex(delta["node_sha256_a"])
               and _is_sha256_hex(delta["node_sha256_b"]),
               f"validate_site[{rel}]: node_sha256_a/b must be 64 lowercase hex chars")

    else:  # pragma: no cover - unreachable, RELATIONS is exhaustive
        raise ValueError(f"validate_site: unhandled relation {rel!r}")


# --- Overlap (§4 two-case matrix) ------------------------------------------

_RANGE_BEARING = frozenset({"payload-same-length", "payload-length-change", "tail", "insert", "delete"})


def _ranges_touch(ra: dict, rb: dict) -> bool:
    return ra["start"] <= rb["end"] and rb["start"] <= ra["end"]


def _any_ranges_touch(ranges_a: list, ranges_b: list) -> bool:
    return any(_ranges_touch(ra, rb) for ra in ranges_a for rb in ranges_b)


def _side_locus(site: Site, side: str):
    """Return (path_json, ranges) for one side ('a' or 'b') of a range-bearing
    site, or None if that site carries no locus on that side."""
    rel = site.relation
    locus = site.locus
    if rel in ("payload-same-length", "payload-length-change"):
        return canonical_json(locus[f"path_{side}"]), locus[f"ranges_{side}"]
    if rel == "tail":
        return canonical_json({"tail": True}), locus[f"ranges_{side}"]
    if rel == "insert":
        if side != "b":
            return None
        pos = locus["pos"]
        return canonical_json(locus["parent_path"]), [{"start": pos, "end": pos}]
    if rel == "delete":
        if side != "a":
            return None
        pos = locus["pos"]
        return canonical_json(locus["parent_path"]), [{"start": pos, "end": pos}]
    return None


def _mentioned_paths(site: Site) -> set:
    locus = site.locus
    paths = set()
    for key in ("path", "path_a", "path_b", "parent_path"):
        if key in locus:
            paths.add(canonical_json(locus[key]))
    if locus.get("tail") is True:
        paths.add(canonical_json({"tail": True}))
    return paths


def sites_overlap(a: Site, b: Site) -> bool:
    """§4 overlap matrix: same-relation range-bearing sites overlap per side
    on path equality + range touch; same-relation non-range sites overlap on
    locus equality; different relations overlap on occurrence-path
    colocation."""
    if a.relation == b.relation:
        if a.relation in _RANGE_BEARING:
            for side in ("a", "b"):
                sa = _side_locus(a, side)
                sb = _side_locus(b, side)
                if sa is None or sb is None:
                    continue
                path_a, ranges_a = sa
                path_b, ranges_b = sb
                if path_a == path_b and _any_ranges_touch(ranges_a, ranges_b):
                    return True
            return False
        return a.locus == b.locus
    if a.relation in OBJECT_RELATIONS and b.relation in OBJECT_RELATIONS:
        # Object sites are record-granular: different OBJECTIDs under the
        # same container are disjoint records.
        return (canonical_json(a.locus["parent_path"])
                == canonical_json(b.locus["parent_path"])
                and a.locus["objectid"] == b.locus["objectid"])
    return bool(_mentioned_paths(a) & _mentioned_paths(b))
