"""The object table (Phase 8 X7): objects written and read as CSV or JSON,
Qt-free.

The columns are the values Replace type and Place prefab carry (the raw
0x4B0 values, the Marker Hint and the Starting Object), the position, the
three angles and the team entry. An empty cell (or JSON null) means no
value. Floats are written with ``repr``, so binary32 positions read back
bit for bit. The ``id`` column is written and ignored on import (every
import gets new ids).

A file whose shape is wrong (not UTF-8, an unknown column or key, a newer
JSON format, the other map kind, too many rows) is refused whole
(``TableRefused``). A bad row is reported by the physical line it starts on
(CSV, quoted newlines counted) or as "object n" (JSON), and the good rows
are kept.
"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .collector import paused
from .document import CARRIED_NAMES, carried_raw

COLUMNS = ("id", "type", "x", "y", "z", "heading", "angle_x", "angle_y", "team_entry", "owner", "health",
           "enable_level", "render_flags", "spawns_garrisons", "ai_usable", "marker_hint", "starting_object")
# The raw 0x4B0 columns and their kernel field names (document._CARRIED_FIELDS).
FIELD_COLUMNS = {"owner": "object.owner", "health": "object.health", "enable_level": "object.enable_level",
                 "render_flags": "object.render_flags", "spawns_garrisons": "object.spawns_garrisons",
                 "ai_usable": "object.ai_usable"}
FLOAT_FIELDS = frozenset({"health"})
REQUIRED = ("type", "x", "y")
MAX_ROWS = 20000
FORMAT = 1
KINDS = ("land", "space")
SUFFIXES = (".csv", ".json")
_RAW_RANGE = range(-2 ** 31, 2 ** 32)       # a carried raw value is 32-bit in the map file (prefabs._raw)
_TOP_KEYS = frozenset({"format", "kind", "objects"})


class TableRefused(ValueError):
    """The whole file is refused; the text names why."""


@dataclass(frozen=True)
class ObjectRow:
    line: int
    type: str
    x: float
    y: float
    z: float | None              # None: on the ground (land), 0 (space)
    heading: float
    angle_x: float
    angle_y: float
    team_entry: bool | None
    raw: tuple                   # ((kernel field name, value), ...)
    marker_hint: str | None
    starting_object: int | None


@dataclass(frozen=True)
class RowProblem:
    line: int
    text: str


class _Bad(ValueError):
    pass


# -- writing ------------------------------------------------------------------

def records(document, ids, type_name) -> tuple[dict, ...]:
    """One dict per object of ``ids`` ({column: value or None}). An
    unreadable carried value raises ``kernel.WriteRefusal`` naming the
    object (``MapDocument.carried_values``)."""
    return records_from(snapshot(document, ids), type_name)


@paused          # thousands of small allocations: no collection rescans the map's heap meanwhile
def snapshot(document, ids) -> tuple:
    """What an export reads from the document, on the GUI thread: each
    object (``ObjectInfo``, immutable) and its (Marker Hint, Starting
    Object), the only values read from the document's parse;
    ``records_from`` reads the rest from the immutable objects in the
    worker. Raises ``kernel.WriteRefusal`` for an unreadable carried value,
    or for a value that is not finite (the import refuses nan and inf, so
    none is written)."""
    objects = tuple(document.object(oid) for oid in ids)
    behaviours = document.behaviours_of(objects)
    isfinite, kinds, names = math.isfinite, (float, np.floating), frozenset(CARRIED_NAMES)
    for obj in objects:
        # A nan or an inf makes the sum not finite; only then (or when finite
        # values overflow the sum) is each value checked.
        total = sum(obj.position) + sum(obj.rotation)
        for name, value in obj.fields:
            if isinstance(value, kinds) and name in names:
                total += value
        if isfinite(total):
            continue
        floats = (v for _name, v in carried_raw(obj) if isinstance(v, kinds))
        if not all(isfinite(v) for v in (*obj.position, *obj.rotation, *floats)):
            from .kernel import WriteRefusal
            raise WriteRefusal("not-finite", f"Object {obj.objectid} has a value that is not a finite number")
    return tuple(zip(objects, behaviours))


def name_function(table):
    """A ``type_name`` for ``records_from`` from a {crc: name} table copied
    on the GUI thread (``region_import.name_table``): an unnamed type is
    written as ``0x`` and its CRC."""
    def type_name(obj):
        name = table.get(obj.type_crc)
        return name.upper() if name else f"0x{obj.type_crc:08X}"
    return type_name


def records_from(objects, type_name) -> tuple[dict, ...]:
    """The rows of a ``snapshot`` (worker-safe: it reads no document)."""
    out = []
    by_kernel = {kernel_name: column for column, kernel_name in FIELD_COLUMNS.items()}
    for obj, (marker_hint, starting_object) in objects:
        row = dict.fromkeys(COLUMNS)
        row.update(id=int(obj.objectid), type=type_name(obj),
                   x=float(obj.position[0]), y=float(obj.position[1]), z=float(obj.position[2]),
                   angle_x=float(obj.rotation[0]), angle_y=float(obj.rotation[1]), heading=float(obj.rotation[2]),
                   team_entry=bool(obj.has_team_entry), marker_hint=marker_hint,
                   starting_object=starting_object)
        for kernel_name, value in carried_raw(obj):
            column = by_kernel.get(kernel_name)
            if column is not None:
                row[column] = value
        out.append(row)
    return tuple(out)


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return repr(float(value))
    return str(value)


def to_csv(rows) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    for row in rows:
        writer.writerow([_cell(row.get(column)) for column in COLUMNS])
    return out.getvalue()


def to_json(rows, kind) -> str:
    """``{"format": 1, "kind": ..., "objects": [...]}``, one object per line."""
    items = [json.dumps({column: row.get(column) for column in COLUMNS}, ensure_ascii=False) for row in rows]
    head = f'{{"format": {FORMAT}, "kind": {json.dumps(kind)}, "objects": ['
    if not items:
        return head + "]}\n"
    return head + "\n" + ",\n".join(items) + "\n]}\n"


# -- reading ------------------------------------------------------------------

def _number(column, value, *, text):
    """A finite float that stays finite in binary32."""
    if text:
        try:
            number = float(value)
        except ValueError:
            raise _Bad(f"{column} {value!r} is not a number") from None
    else:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _Bad(f"{column} {value!r} is not a number")
        try:
            number = float(value)
        except OverflowError:
            raise _Bad(f"{column} {value!r} does not fit binary32") from None
    if not math.isfinite(number):
        raise _Bad(f"{column} {value!r} is not a finite number")
    with np.errstate(over="ignore"):
        if not np.isfinite(np.float32(number)):
            raise _Bad(f"{column} {value!r} does not fit binary32")
    return number


def _integer(column, value, *, text):
    if text:
        try:
            number = int(value, 10)
        except ValueError:
            raise _Bad(f"{column} {value!r} is not a whole number") from None
    else:
        if isinstance(value, bool) or not isinstance(value, int):
            raise _Bad(f"{column} {value!r} is not a whole number")
        number = value
    if number not in _RAW_RANGE:
        raise _Bad(f"{column} {number} is outside the 32-bit range")
    return number


def _row(line, values, *, text):
    """An ObjectRow from {column: value} (absent or empty: no value)."""
    def get(column):
        value = values.get(column)
        if value is None or (text and value == ""):
            return None
        return value

    name = get("type")
    if name is None or not isinstance(name, str) or not name.strip():
        raise _Bad("the type is empty")
    for column in ("x", "y"):
        if get(column) is None:
            raise _Bad(f"{column} is empty")
    x, y = (_number(c, get(c), text=text) for c in ("x", "y"))
    z = None if get("z") is None else _number("z", get("z"), text=text)
    angles = [0.0 if get(c) is None else _number(c, get(c), text=text) for c in ("heading", "angle_x", "angle_y")]
    team = get("team_entry")
    if team is not None:
        if text:
            if team not in ("1", "0"):
                raise _Bad(f"team_entry {team!r} is not 1, 0 or empty")
            team = team == "1"
        elif not isinstance(team, bool):
            raise _Bad(f"team_entry {team!r} is not true, false or null")
    raw = []
    for column, kernel_name in FIELD_COLUMNS.items():
        value = get(column)
        if value is None:
            continue
        if column in FLOAT_FIELDS:
            raw.append((kernel_name, _number(column, value, text=text)))
        else:
            raw.append((kernel_name, _integer(column, value, text=text)))
    hint = get("marker_hint")
    if hint is not None and not isinstance(hint, str):
        raise _Bad(f"marker_hint {hint!r} is not text")
    start = get("starting_object")
    if start is not None:
        try:
            start = _integer("starting_object", start, text=text)
        except _Bad as error:
            raise _Bad(str(error).replace("starting_object", "starting object", 1)) from None
    return ObjectRow(line, name.strip(), x, y, z, *angles, team, tuple(raw), hint, start)


def _decode(path) -> str:
    try:
        data = Path(path).read_bytes()
    except OSError as error:
        raise TableRefused(f"The file could not be read: {error.strerror or error}") from None
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise TableRefused("The file is not UTF-8 text: save it as UTF-8") from None


def _read_csv(text):
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)    # malformed quoting refuses the file
    try:
        header = next(reader, None)
    except csv.Error as error:
        raise TableRefused(f"The CSV header cannot be read: {error}") from None
    if not header:
        raise TableRefused("The CSV file has no header row")
    header = [cell.strip() for cell in header]
    unknown = [cell for cell in header if cell not in COLUMNS]
    if unknown:
        raise TableRefused(f"Unknown column {unknown[0]!r}: the columns are {', '.join(COLUMNS)}")
    if len(set(header)) != len(header):
        raise TableRefused("A column is repeated in the header")
    missing = [column for column in REQUIRED if column not in header]
    if missing:
        raise TableRefused(f"The header has no {missing[0]!r} column")
    rows, problems, count = [], [], 0
    last = reader.line_num
    while True:
        try:
            cells = next(reader)
        except StopIteration:
            break
        except csv.Error as error:
            # The reader cannot go on: the rest of the file is unknown.
            raise TableRefused(f"The CSV cannot be read from line {last + 1}: {error}") from None
        line, last = last + 1, reader.line_num
        if not cells:
            continue           # a blank line
        count += 1
        if count > MAX_ROWS:
            raise TableRefused(f"The file has more than {MAX_ROWS} rows")
        if len(cells) != len(header):
            problems.append(RowProblem(line, f"line {line}: {len(cells)} cells where the header has {len(header)}"))
            continue
        try:
            rows.append(_row(line, dict(zip(header, cells)), text=True))
        except _Bad as error:
            problems.append(RowProblem(line, f"line {line}: {error}"))
    return tuple(rows), tuple(problems)


def _read_json(text, kind):
    try:
        data = json.loads(text)
    except ValueError as error:
        raise TableRefused(f"The file is not JSON: {error}") from None
    if not isinstance(data, dict):
        raise TableRefused("The JSON file is not an object table")
    unknown = sorted(set(data) - _TOP_KEYS)
    if unknown:
        raise TableRefused(f"Unknown key {unknown[0]!r} in the JSON file")
    version = data.get("format")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise TableRefused("The JSON file has no valid format number")
    if version > FORMAT:
        raise TableRefused(f"The JSON file is format {version}, written by a newer TED-Edit")
    if data.get("kind") not in KINDS:
        raise TableRefused("The JSON file names no map kind (land or space)")
    if data["kind"] != kind:
        raise TableRefused(f"The table is for a {data['kind']} map; this is a {kind} map")
    objects = data.get("objects")
    if not isinstance(objects, list):
        raise TableRefused("The JSON file has no objects list")
    if len(objects) > MAX_ROWS:
        raise TableRefused(f"The file has more than {MAX_ROWS} rows")
    for item in objects:
        if isinstance(item, dict):
            extra = sorted(set(item) - set(COLUMNS))
            if extra:
                raise TableRefused(f"Unknown key {extra[0]!r}: the keys are {', '.join(COLUMNS)}")
    rows, problems = [], []
    for number, item in enumerate(objects, 1):
        if not isinstance(item, dict):
            problems.append(RowProblem(number, f"object {number}: not a JSON object"))
            continue
        try:
            rows.append(_row(number, item, text=False))
        except _Bad as error:
            problems.append(RowProblem(number, f"object {number}: {error}"))
    return tuple(rows), tuple(problems)


def read_table(path, kind) -> tuple[tuple[ObjectRow, ...], tuple[RowProblem, ...]]:
    """The rows and the bad rows of a .csv or .json object table."""
    suffix = Path(path).suffix.lower()
    if suffix not in SUFFIXES:
        raise TableRefused(f"Unknown table type {suffix or '(no suffix)'}: use .csv or .json")
    text = _decode(path)
    return _read_csv(text) if suffix == ".csv" else _read_json(text, kind)
