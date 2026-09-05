"""Canonical hashing, strict schemas, and file-level sculpt evidence.

This module deliberately contains only pure data-boundary and recomputation
logic. It has no editor, game, or filesystem I/O; all inputs are supplied by
the caller and every byte/hash binding fails closed.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass
from typing import Any, Mapping

from . import ted_sculpt, ted_terrain
from .ted_format import TedParseError, parse
from .ted_populate import PlanError


_MANIFEST_SCHEMA = "ted-heightfield-sculpt-manifest/1"
_SOURCE_ARCHIVE_SCHEMA = "ted-heightfield-sculpt-source-archive/1"
_CAPTURE_PROCEDURE_KIND = "foreground-verified-postmessage-capture/1"
_RELATION_COMPARISONS = frozenset({
    "self-minus-reference-gte",
    "self-minus-reference-lte",
})
_COVERAGE_KEYS = frozenset({
    "non_square_map",
    "distinct_pristine_maps",
    "all_operations",
    "overlap_and_order",
    "unchanged_selected_samples",
    "saturation",
    "rect_and_circle",
    "byte2_diversity",
    "byte3_diversity",
})
_COVERAGE_ORDER = (
    "non_square_map",
    "distinct_pristine_maps",
    "all_operations",
    "overlap_and_order",
    "unchanged_selected_samples",
    "saturation",
    "rect_and_circle",
    "byte2_diversity",
    "byte3_diversity",
)


class EvidenceError(ValueError):
    """A fail-closed evidence input validation error."""

    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


def canonical_json_bytes(value: object) -> bytes:
    """Serialize *value* using the pinned evidence JSON representation."""
    serialized = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return (serialized + "\n").encode("utf-8")


def canonical_json_sha256(value: object) -> str:
    """Return the SHA-256 of :func:`canonical_json_bytes`."""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def is_sha256(value: object) -> bool:
    """Return whether *value* is exactly 64 lowercase hexadecimal digits."""
    return (isinstance(value, str)
            and re.fullmatch(r"[0-9a-f]{64}", value) is not None)


@dataclass(frozen=True)
class MapSource:
    pristine_sha256: str
    source_path: str
    source_byte_length: int
    map_family: str
    provenance: str


@dataclass(frozen=True)
class SourceArchive:
    schema: str
    maps: tuple[MapSource, ...]


@dataclass(frozen=True)
class Editor:
    version: str
    executable_path: str
    executable_sha256: str


@dataclass(frozen=True)
class Game:
    foc_executable_path: str
    foc_executable_sha256: str
    product_or_build_version: str
    launch_arguments: tuple[str, ...]
    mod_root: str
    map_installation_path: str
    scenario_or_menu_identity: str


@dataclass(frozen=True)
class CoverageContract:
    non_square_map: bool
    distinct_pristine_maps: bool
    all_operations: bool
    overlap_and_order: bool
    unchanged_selected_samples: bool
    saturation: bool
    rect_and_circle: bool
    byte2_diversity: bool
    byte3_diversity: bool


@dataclass(frozen=True)
class Range:
    minimum: int | float
    maximum: int | float


@dataclass(frozen=True)
class Viewpoint:
    name: str
    x: int | float
    y: int | float
    z: int | float
    yaw: int | float
    pitch: int | float


@dataclass(frozen=True)
class Relation:
    reference_probe: str
    comparison: str
    threshold: int


@dataclass(frozen=True)
class Probe:
    name: str
    x: int | float
    y: int | float
    sample_index: int
    relation: Relation


@dataclass(frozen=True)
class CaptureProcedure:
    kind: str
    steps: tuple[str, ...]


@dataclass(frozen=True)
class Oracle:
    load: str
    capture: str
    visual_relief_confirmation: str
    recomputed_height_relations: str


@dataclass(frozen=True)
class T2:
    canonical_artifact_name: str
    camera_viewpoints: tuple[Viewpoint, ...]
    probes: tuple[Probe, ...]
    capture_procedure: CaptureProcedure
    oracle: Oracle


@dataclass(frozen=True)
class ExpectedHeightWorldRange:
    before: Range
    after: Range


@dataclass(frozen=True)
class ExpectedCounts:
    cells_selected: int
    cells_changed: int
    clamped_cells: int


@dataclass(frozen=True)
class Run:
    run_id: str
    artifact_id: str
    plan_id: str
    map_family: str
    provenance: str
    source_path: str
    source_byte_length: int
    pristine_sha256: str
    width: int
    height: int
    sample_count: int
    plan_json_base64: str
    plan_sha256: str
    expected_counts: ExpectedCounts
    expected_height_world_range: ExpectedHeightWorldRange
    expected_staged_sha256: str
    expected_promoted_sha256: str
    t2: T2


@dataclass(frozen=True)
class Manifest:
    schema: str
    minimum_sample_count: int
    editor: Editor
    game: Game
    source_archive_manifest_sha256: str
    coverage_contract: CoverageContract
    runs: tuple[Run, ...]


@dataclass(frozen=True)
class RunPredicates:
    """The recomputed, file-bound facts for one sculpt run."""

    run_id: str
    pristine_sha256: str
    pristine_bytes: bytes
    grid: ted_terrain.HeightGrid
    plan: ted_sculpt.SculptPlan
    result: ted_sculpt.SculptResult
    changed_samples: frozenset[int]


@dataclass(frozen=True)
class RelationResult:
    """One typed T2 relation evaluated on both s16 planes."""

    probe_name: str
    reference_probe: str
    comparison: str
    threshold: int
    pristine_difference: int
    sculpted_difference: int
    pristine_passes: bool
    sculpted_passes: bool

    @property
    def passes(self) -> bool:
        """Whether this relation passes on the expected sculpted plane."""
        return self.sculpted_passes


@dataclass(frozen=True)
class T2Precheck:
    """All deterministic file-level facts required before an attended T2."""

    identity_tuple: tuple[str, str, str, str]
    expected_staged_sha256: str
    expected_promoted_sha256: str
    computed_staged_sha256: str
    cells_selected: int
    cells_changed: int
    clamped_cells: int
    before_range: tuple[float, float]
    after_range: tuple[float, float]
    changed_samples: frozenset[int]
    relations: tuple[RelationResult, ...]

    @property
    def passed(self) -> bool:
        """A successful precheck is only constructible after all gates pass."""
        return True


def _error(error_class: str, where: str, message: str) -> EvidenceError:
    return EvidenceError(error_class, f"{where}: {message}")


def _object(value: object, where: str) -> dict[str, Any]:
    if value is None:
        raise _error("invalid-null", where, "must not be null")
    if not isinstance(value, dict):
        raise _error("invalid-schema", where, "must be an object")
    return value


def _exact_keys(value: dict[str, Any], expected: frozenset[str],
                where: str) -> None:
    if set(value) != expected:
        raise _error(
            "invalid-schema",
            where,
            f"must contain exactly {sorted(expected)!r}",
        )


def _string_value(value: object, where: str) -> str:
    if value is None:
        raise _error("invalid-null", where, "must not be null")
    if not isinstance(value, str):
        raise _error("invalid-schema", where, "must be a string")
    return value


def _string(value: object, where: str) -> str:
    value = _string_value(value, where)
    if not value:
        raise _error("invalid-schema", where, "must be a nonempty string")
    return value


def _sha256(value: object, where: str) -> str:
    if value is None:
        raise _error("invalid-null", where, "must not be null")
    if not is_sha256(value):
        raise _error(
            "invalid-sha256",
            where,
            "must be 64 lowercase hexadecimal characters",
        )
    return value


def _finite_number(value: object, where: str) -> int | float:
    if value is None:
        raise _error("invalid-null", where, "must not be null")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _error("invalid-schema", where, "must be a finite number")
    if isinstance(value, float) and not math.isfinite(value):
        raise _error("invalid-number", where, "must be a finite number")
    return value


def _integer(value: object, where: str, *, minimum: int | None = None) -> int:
    if value is None:
        raise _error("invalid-null", where, "must not be null")
    if isinstance(value, float) and not math.isfinite(value):
        raise _error("invalid-number", where, "must be a finite integer")
    if type(value) is not int:
        raise _error("invalid-schema", where, "must be an integer")
    if minimum is not None and value < minimum:
        raise _error(
            "invalid-value",
            where,
            f"must be an integer greater than or equal to {minimum}",
        )
    return value


def _boolean_true(value: object, where: str) -> bool:
    if value is None:
        raise _error("invalid-null", where, "must not be null")
    if type(value) is not bool:
        raise _error("invalid-schema", where, "must be a boolean")
    if not value:
        raise _error("invalid-coverage-contract", where, "must be true")
    return value


def _nonempty_list(value: object, where: str) -> list[Any]:
    if value is None:
        raise _error("invalid-null", where, "must not be null")
    if not isinstance(value, list) or not value:
        raise _error("invalid-schema", where, "must be a nonempty array")
    return value


def _plan_bytes(value: object, where: str) -> bytes:
    encoded = _string(value, where)
    try:
        encoded.encode("ascii")
        decoded = base64.b64decode(encoded, validate=True)
    except (UnicodeEncodeError, ValueError, binascii.Error):
        raise _error(
            "invalid-base64",
            where,
            "must be standard RFC 4648 base64 without whitespace",
        ) from None

    # b64decode(validate=True) still accepts non-canonical encodings whose
    # trailing padding bits are non-zero (e.g. "e31=" decodes to the same
    # bytes as canonical "e30="). Re-encode and compare so the plan bytes have
    # exactly one accepted textual form — anything else fails closed.
    if base64.b64encode(decoded).decode("ascii") != encoded:
        raise _error(
            "invalid-base64",
            where,
            "must be canonical RFC 4648 base64 (non-canonical padding bits)",
        )

    try:
        plan_text = decoded.decode("utf-8")
        plan_value = json.loads(plan_text)
    except (UnicodeDecodeError, ValueError, json.JSONDecodeError):
        raise _error(
            "invalid-plan",
            where,
            "must decode to UTF-8 JSON plan bytes",
        ) from None
    _assert_finite_json(plan_value, where)
    return decoded


def _assert_finite_json(value: object, where: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise _error("invalid-number", where, "contains a non-finite number")
    if isinstance(value, dict):
        for key, child in value.items():
            _assert_finite_json(child, f"{where}[{key!r}]")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_finite_json(child, f"{where}[{index}]")


def _parse_map_source(value: object, index: int) -> MapSource:
    where = f"maps[{index}]"
    doc = _object(value, where)
    _exact_keys(doc, frozenset({
        "pristine_sha256", "source_path", "source_byte_length",
        "map_family", "provenance",
    }), where)
    return MapSource(
        pristine_sha256=_sha256(doc["pristine_sha256"], f"{where}.pristine_sha256"),
        source_path=_string(doc["source_path"], f"{where}.source_path"),
        source_byte_length=_integer(
            doc["source_byte_length"],
            f"{where}.source_byte_length",
            minimum=1,
        ),
        map_family=_string(doc["map_family"], f"{where}.map_family"),
        provenance=_string(doc["provenance"], f"{where}.provenance"),
    )


def parse_source_archive(doc: object) -> SourceArchive:
    """Parse a strict ``ted-heightfield-sculpt-source-archive/1`` object."""
    root = _object(doc, "source_archive")
    _exact_keys(root, frozenset({"schema", "maps"}), "source_archive")
    schema = _string(root["schema"], "source_archive.schema")
    if schema != _SOURCE_ARCHIVE_SCHEMA:
        raise _error(
            "invalid-schema",
            "source_archive.schema",
            f"must equal {_SOURCE_ARCHIVE_SCHEMA!r}",
        )
    maps_doc = _nonempty_list(root["maps"], "source_archive.maps")
    maps = tuple(_parse_map_source(value, index)
                 for index, value in enumerate(maps_doc))
    pristine_shas = [map_source.pristine_sha256 for map_source in maps]
    if len(pristine_shas) != len(set(pristine_shas)):
        raise _error(
            "duplicate-pristine-sha256",
            "source_archive.maps",
            "pristine_sha256 values must be unique",
        )
    return SourceArchive(schema=schema, maps=maps)


def _parse_editor(value: object) -> Editor:
    where = "manifest.editor"
    doc = _object(value, where)
    _exact_keys(doc, frozenset({
        "version", "executable_path", "executable_sha256",
    }), where)
    return Editor(
        version=_string(doc["version"], f"{where}.version"),
        executable_path=_string(doc["executable_path"],
                                f"{where}.executable_path"),
        executable_sha256=_sha256(doc["executable_sha256"],
                                  f"{where}.executable_sha256"),
    )


def _parse_game(value: object) -> Game:
    where = "manifest.game"
    doc = _object(value, where)
    _exact_keys(doc, frozenset({
        "foc_executable_path", "foc_executable_sha256",
        "product_or_build_version", "launch_arguments", "mod_root",
        "map_installation_path", "scenario_or_menu_identity",
    }), where)
    arguments = doc["launch_arguments"]
    if arguments is None:
        raise _error("invalid-null", f"{where}.launch_arguments",
                     "must not be null")
    if not isinstance(arguments, list):
        raise _error("invalid-schema", f"{where}.launch_arguments",
                     "must be an array of strings")
    parsed_arguments = tuple(
        _string_value(argument, f"{where}.launch_arguments[{index}]")
        for index, argument in enumerate(arguments)
    )
    return Game(
        foc_executable_path=_string(
            doc["foc_executable_path"], f"{where}.foc_executable_path"),
        foc_executable_sha256=_sha256(
            doc["foc_executable_sha256"], f"{where}.foc_executable_sha256"),
        product_or_build_version=_string(
            doc["product_or_build_version"],
            f"{where}.product_or_build_version"),
        launch_arguments=parsed_arguments,
        mod_root=_string(doc["mod_root"], f"{where}.mod_root"),
        map_installation_path=_string(
            doc["map_installation_path"], f"{where}.map_installation_path"),
        scenario_or_menu_identity=_string(
            doc["scenario_or_menu_identity"],
            f"{where}.scenario_or_menu_identity"),
    )


def _parse_coverage_contract(value: object) -> CoverageContract:
    where = "manifest.coverage_contract"
    doc = _object(value, where)
    _exact_keys(doc, _COVERAGE_KEYS, where)
    values = {
        key: _boolean_true(doc[key], f"{where}.{key}")
        for key in _COVERAGE_KEYS
    }
    return CoverageContract(**values)


def _parse_range(value: object, where: str) -> Range:
    doc = _object(value, where)
    _exact_keys(doc, frozenset({"minimum", "maximum"}), where)
    minimum = _finite_number(doc["minimum"], f"{where}.minimum")
    maximum = _finite_number(doc["maximum"], f"{where}.maximum")
    if minimum > maximum:
        raise _error("invalid-range", where, "minimum must not exceed maximum")
    return Range(minimum=minimum, maximum=maximum)


def _parse_viewpoint(value: object, index: int) -> Viewpoint:
    where = f"viewpoints[{index}]"
    doc = _object(value, where)
    _exact_keys(doc, frozenset({"name", "x", "y", "z", "yaw", "pitch"}),
                where)
    return Viewpoint(
        name=_string(doc["name"], f"{where}.name"),
        x=_finite_number(doc["x"], f"{where}.x"),
        y=_finite_number(doc["y"], f"{where}.y"),
        z=_finite_number(doc["z"], f"{where}.z"),
        yaw=_finite_number(doc["yaw"], f"{where}.yaw"),
        pitch=_finite_number(doc["pitch"], f"{where}.pitch"),
    )


def _parse_relation(value: object, where: str) -> Relation:
    doc = _object(value, where)
    _exact_keys(doc, frozenset({
        "reference_probe", "comparison", "threshold",
    }), where)
    reference_probe = _string(doc["reference_probe"],
                              f"{where}.reference_probe")
    comparison = _string(doc["comparison"], f"{where}.comparison")
    if comparison not in _RELATION_COMPARISONS:
        raise _error("invalid-relation", f"{where}.comparison",
                     "has an unsupported comparison")
    threshold = _integer(doc["threshold"], f"{where}.threshold", minimum=0)
    return Relation(
        reference_probe=reference_probe,
        comparison=comparison,
        threshold=threshold,
    )


def _parse_probe(value: object, index: int, sample_count: int) -> Probe:
    where = f"probes[{index}]"
    doc = _object(value, where)
    _exact_keys(doc, frozenset({
        "name", "x", "y", "sample_index", "relation",
    }), where)
    sample_index = doc["sample_index"]
    if sample_index is None:
        raise _error("invalid-null", f"{where}.sample_index",
                     "must not be null")
    if isinstance(sample_index, float) and not math.isfinite(sample_index):
        raise _error("invalid-number", f"{where}.sample_index",
                     "must be a finite integer")
    if type(sample_index) is not int or not 0 <= sample_index < sample_count:
        raise _error(
            "invalid-sample-index",
            f"{where}.sample_index",
            f"must be an integer in [0, {sample_count})",
        )
    return Probe(
        name=_string(doc["name"], f"{where}.name"),
        x=_finite_number(doc["x"], f"{where}.x"),
        y=_finite_number(doc["y"], f"{where}.y"),
        sample_index=sample_index,
        relation=_parse_relation(doc["relation"], f"{where}.relation"),
    )


def _parse_t2(value: object, sample_count: int) -> T2:
    where = "run.t2"
    doc = _object(value, where)
    _exact_keys(doc, frozenset({
        "canonical_artifact_name", "camera_viewpoints", "probes",
        "capture_procedure", "oracle",
    }), where)

    viewpoints_doc = _nonempty_list(doc["camera_viewpoints"],
                                    f"{where}.camera_viewpoints")
    viewpoints = tuple(_parse_viewpoint(value, index)
                       for index, value in enumerate(viewpoints_doc))
    viewpoint_names = [viewpoint.name for viewpoint in viewpoints]
    if len(viewpoint_names) != len(set(viewpoint_names)):
        raise _error("duplicate-viewpoint-name", f"{where}.camera_viewpoints",
                     "viewpoint names must be distinct")

    probes_doc = doc["probes"]
    if probes_doc is None:
        raise _error("invalid-null", f"{where}.probes", "must not be null")
    if not isinstance(probes_doc, list):
        raise _error("invalid-schema", f"{where}.probes", "must be an array")
    if len(probes_doc) < 2:
        raise _error("insufficient-probes", f"{where}.probes",
                     "must contain at least two probes")
    probes = tuple(_parse_probe(value, index, sample_count)
                   for index, value in enumerate(probes_doc))
    probe_names = [probe.name for probe in probes]
    if len(probe_names) != len(set(probe_names)):
        raise _error("duplicate-probe-name", f"{where}.probes",
                     "probe names must be distinct")
    probe_name_set = set(probe_names)
    for probe in probes:
        reference = probe.relation.reference_probe
        if reference not in probe_name_set or reference == probe.name:
            raise _error(
                "invalid-relation",
                f"{where}.probes[{probe.name!r}].relation.reference_probe",
                "must name a different probe in the same run",
            )

    procedure_where = f"{where}.capture_procedure"
    procedure_doc = _object(doc["capture_procedure"], procedure_where)
    _exact_keys(procedure_doc, frozenset({"kind", "steps"}), procedure_where)
    kind = _string(procedure_doc["kind"], f"{procedure_where}.kind")
    if kind != _CAPTURE_PROCEDURE_KIND:
        raise _error("invalid-schema", f"{procedure_where}.kind",
                     f"must equal {_CAPTURE_PROCEDURE_KIND!r}")
    steps_doc = _nonempty_list(procedure_doc["steps"],
                               f"{procedure_where}.steps")
    steps = tuple(_string(step, f"{procedure_where}.steps[{index}]")
                  for index, step in enumerate(steps_doc))

    oracle_where = f"{where}.oracle"
    oracle_doc = _object(doc["oracle"], oracle_where)
    _exact_keys(oracle_doc, frozenset({
        "load", "capture", "visual_relief_confirmation",
        "recomputed_height_relations",
    }), oracle_where)
    oracle_values = {
        "load": "must-succeed",
        "capture": "must-succeed",
        "visual_relief_confirmation": "must-succeed",
        "recomputed_height_relations": "all-must-pass",
    }
    for key, expected in oracle_values.items():
        actual = _string(oracle_doc[key], f"{oracle_where}.{key}")
        if actual != expected:
            raise _error("invalid-schema", f"{oracle_where}.{key}",
                         f"must equal {expected!r}")

    return T2(
        canonical_artifact_name=_string(
            doc["canonical_artifact_name"],
            f"{where}.canonical_artifact_name"),
        camera_viewpoints=viewpoints,
        probes=probes,
        capture_procedure=CaptureProcedure(kind=kind, steps=steps),
        oracle=Oracle(**oracle_values),
    )


def _parse_expected_counts(value: object, where: str) -> ExpectedCounts:
    doc = _object(value, where)
    _exact_keys(doc, frozenset({
        "cells_selected", "cells_changed", "clamped_cells",
    }), where)
    return ExpectedCounts(
        cells_selected=_integer(doc["cells_selected"],
                                 f"{where}.cells_selected", minimum=0),
        cells_changed=_integer(doc["cells_changed"],
                               f"{where}.cells_changed", minimum=0),
        clamped_cells=_integer(doc["clamped_cells"],
                               f"{where}.clamped_cells", minimum=0),
    )


def _parse_run(value: object, index: int, minimum_sample_count: int) -> Run:
    where = f"runs[{index}]"
    doc = _object(value, where)
    _exact_keys(doc, frozenset({
        "run_id", "artifact_id", "plan_id", "map_family", "provenance",
        "source_path", "source_byte_length", "pristine_sha256", "width",
        "height", "sample_count", "plan_json_base64", "plan_sha256",
        "expected_counts", "expected_height_world_range",
        "expected_staged_sha256", "expected_promoted_sha256", "t2",
    }), where)
    width = _integer(doc["width"], f"{where}.width", minimum=2)
    height = _integer(doc["height"], f"{where}.height", minimum=2)
    sample_count = _integer(doc["sample_count"], f"{where}.sample_count")
    if (sample_count < minimum_sample_count
            or sample_count != width * height):
        raise _error("invalid-sample-count", f"{where}.sample_count",
                     "must be at least minimum_sample_count and equal "
                     "width * height")
    plan_bytes = _plan_bytes(doc["plan_json_base64"],
                             f"{where}.plan_json_base64")
    plan_sha256 = _sha256(doc["plan_sha256"], f"{where}.plan_sha256")
    if hashlib.sha256(plan_bytes).hexdigest() != plan_sha256:
        raise _error("plan-hash-mismatch", f"{where}.plan_sha256",
                     "does not match decoded plan bytes")

    staged_sha256 = _sha256(doc["expected_staged_sha256"],
                            f"{where}.expected_staged_sha256")
    promoted_sha256 = _sha256(doc["expected_promoted_sha256"],
                              f"{where}.expected_promoted_sha256")
    if promoted_sha256 != staged_sha256:
        raise _error(
            "artifact-mismatch",
            f"{where}.expected_promoted_sha256",
            "must equal expected_staged_sha256",
        )

    range_doc = _object(doc["expected_height_world_range"],
                        f"{where}.expected_height_world_range")
    _exact_keys(range_doc, frozenset({"before", "after"}),
                f"{where}.expected_height_world_range")
    expected_range = ExpectedHeightWorldRange(
        before=_parse_range(
            range_doc["before"],
            f"{where}.expected_height_world_range.before"),
        after=_parse_range(
            range_doc["after"],
            f"{where}.expected_height_world_range.after"),
    )

    return Run(
        run_id=_string(doc["run_id"], f"{where}.run_id"),
        artifact_id=_string(doc["artifact_id"], f"{where}.artifact_id"),
        plan_id=_string(doc["plan_id"], f"{where}.plan_id"),
        map_family=_string(doc["map_family"], f"{where}.map_family"),
        provenance=_string(doc["provenance"], f"{where}.provenance"),
        source_path=_string(doc["source_path"], f"{where}.source_path"),
        source_byte_length=_integer(
            doc["source_byte_length"], f"{where}.source_byte_length", minimum=1),
        pristine_sha256=_sha256(doc["pristine_sha256"],
                                f"{where}.pristine_sha256"),
        width=width,
        height=height,
        sample_count=sample_count,
        plan_json_base64=doc["plan_json_base64"],
        plan_sha256=plan_sha256,
        expected_counts=_parse_expected_counts(
            doc["expected_counts"], f"{where}.expected_counts"),
        expected_height_world_range=expected_range,
        expected_staged_sha256=staged_sha256,
        expected_promoted_sha256=promoted_sha256,
        t2=_parse_t2(doc["t2"], sample_count),
    )


def parse_manifest(doc: object) -> Manifest:
    """Parse a strict ``ted-heightfield-sculpt-manifest/1`` object."""
    root = _object(doc, "manifest")
    _exact_keys(root, frozenset({
        "schema", "minimum_sample_count", "editor", "game",
        "source_archive_manifest_sha256", "coverage_contract", "runs",
    }), "manifest")
    schema = _string(root["schema"], "manifest.schema")
    if schema != _MANIFEST_SCHEMA:
        raise _error("invalid-schema", "manifest.schema",
                     f"must equal {_MANIFEST_SCHEMA!r}")
    minimum_sample_count = _integer(
        root["minimum_sample_count"], "manifest.minimum_sample_count")
    if minimum_sample_count != 16:
        raise _error(
            "invalid-minimum-sample-count",
            "manifest.minimum_sample_count",
            "must equal 16",
        )
    runs_doc = root["runs"]
    if runs_doc is None:
        raise _error("invalid-null", "manifest.runs", "must not be null")
    if not isinstance(runs_doc, list):
        raise _error("invalid-schema", "manifest.runs", "must be an array")
    if len(runs_doc) < 2:
        raise _error("insufficient-runs", "manifest.runs",
                     "must contain at least two runs")
    runs = tuple(_parse_run(value, index, minimum_sample_count)
                 for index, value in enumerate(runs_doc))
    run_ids = [run.run_id for run in runs]
    if len(run_ids) != len(set(run_ids)):
        raise _error("duplicate-run-id", "manifest.runs",
                     "run_id values must be unique")
    artifact_ids = [run.artifact_id for run in runs]
    if len(artifact_ids) != len(set(artifact_ids)):
        raise _error("duplicate-artifact-id", "manifest.runs",
                     "artifact_id values must be unique")
    artifact_names = [run.t2.canonical_artifact_name for run in runs]
    if len(artifact_names) != len(set(artifact_names)):
        raise _error("duplicate-artifact-name", "manifest.runs",
                     "canonical_artifact_name values must be unique")
    return Manifest(
        schema=schema,
        minimum_sample_count=minimum_sample_count,
        editor=_parse_editor(root["editor"]),
        game=_parse_game(root["game"]),
        source_archive_manifest_sha256=_sha256(
            root["source_archive_manifest_sha256"],
            "manifest.source_archive_manifest_sha256"),
        coverage_contract=_parse_coverage_contract(root["coverage_contract"]),
        runs=runs,
    )


def _lookup_bytes(
        values: Mapping[str, bytes], key: str, where: str) -> bytes:
    if not isinstance(values, Mapping):
        raise _error("invalid-input", where, "must be a SHA-256 keyed mapping")
    if key not in values:
        raise _error("missing-input", where, f"no bytes supplied for {key}")
    value = values[key]
    if not isinstance(value, bytes):
        raise _error("invalid-input", where, "must contain raw bytes values")
    return value


def _read_grid_bytes(raw_bytes: bytes, where: str) -> ted_terrain.HeightGrid:
    try:
        return ted_terrain.read_height_grid(parse(raw_bytes))
    except (TedParseError, ted_terrain.TerrainRefusal, struct.error,
            ValueError, TypeError) as exc:
        raise _error("invalid-pristine-map", where,
                     f"could not read height grid: {exc}") from exc


def _reject_plan_constant(value: str) -> None:
    raise ValueError(f"JSON numeric constant {value!r} is not permitted")


def _decode_plan_for_run(run: Run, plan_bytes: bytes,
                         where: str) -> ted_sculpt.SculptPlan:
    try:
        manifest_plan_bytes = _plan_bytes(run.plan_json_base64,
                                          f"{where}.plan_json_base64")
    except EvidenceError:
        raise
    if manifest_plan_bytes != plan_bytes:
        raise _error("plan-bytes-mismatch", where,
                     "supplied plan bytes differ from pinned plan bytes")
    if hashlib.sha256(plan_bytes).hexdigest() != run.plan_sha256:
        raise _error("plan-hash-mismatch", f"{where}.plan_sha256",
                     "does not match supplied plan bytes")
    try:
        plan_doc = json.loads(
            plan_bytes.decode("utf-8"), parse_constant=_reject_plan_constant)
        return ted_sculpt.validate_plan(plan_doc)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, PlanError) as exc:
        raise _error("invalid-plan", where,
                     f"could not decode and validate plan: {exc}") from exc


def _compute_run_from_bytes(
        run: Run, pristine_bytes: bytes, plan_bytes: bytes) -> RunPredicates:
    where = f"run[{run.run_id!r}]"
    if hashlib.sha256(pristine_bytes).hexdigest() != run.pristine_sha256:
        raise _error("pristine-hash-mismatch", f"{where}.pristine_sha256",
                     "does not match supplied pristine bytes")
    if len(pristine_bytes) != run.source_byte_length:
        raise _error("source-length-mismatch", f"{where}.source_byte_length",
                     "does not match supplied pristine bytes")
    grid = _read_grid_bytes(pristine_bytes, f"{where}.pristine_bytes")
    if (grid.width, grid.height) != (run.width, run.height):
        raise _error("grid-dimensions-mismatch", where,
                     "decoded dimensions differ from the manifest")
    if len(grid.s16_values) != run.sample_count:
        raise _error("sample-count-mismatch", where,
                     "decoded sample count differs from the manifest")
    plan = _decode_plan_for_run(run, plan_bytes, where)
    try:
        result = ted_sculpt.apply_operations(grid, plan)
    except (ValueError, TypeError, OverflowError) as exc:
        raise _error("sculpt-recompute-failed", where,
                     f"could not apply pinned plan: {exc}") from exc
    changed_samples = frozenset(
        index for index, (before, after)
        in enumerate(zip(grid.s16_values, result.new_s16))
        if before != after)
    return RunPredicates(
        run_id=run.run_id,
        pristine_sha256=run.pristine_sha256,
        pristine_bytes=pristine_bytes,
        grid=grid,
        plan=plan,
        result=result,
        changed_samples=changed_samples,
    )


def _compute_manifest_runs(
        manifest: Manifest,
        pristine_bytes_by_sha: Mapping[str, bytes],
        plan_bytes_by_sha: Mapping[str, bytes],
) -> tuple[RunPredicates, ...]:
    if not isinstance(manifest, Manifest):
        raise _error("invalid-input", "manifest", "must be a parsed Manifest")
    computed = []
    for run in manifest.runs:
        pristine = _lookup_bytes(
            pristine_bytes_by_sha, run.pristine_sha256,
            f"run[{run.run_id!r}].pristine_sha256")
        plan = _lookup_bytes(
            plan_bytes_by_sha, run.plan_sha256,
            f"run[{run.run_id!r}].plan_sha256")
        computed.append(_compute_run_from_bytes(run, pristine, plan))
    return tuple(computed)


def _pair_order_changes(computed: RunPredicates) -> bool:
    operations = computed.plan.operations
    selections = tuple(
        ted_sculpt.rasterize_region(computed.grid, operation.region)
        for operation in operations)
    for left in range(len(operations)):
        for right in range(left + 1, len(operations)):
            if not selections[left].intersection(selections[right]):
                continue
            # Order-sensitivity must be exhibited by the *actual pinned plan*:
            # swap this overlapping pair in place within the complete operation
            # list and re-apply. An isolated two-operation check is unsound
            # because a later operation can overwrite the pair's difference,
            # leaving the real plan's final plane order-independent at these
            # positions (a false positive for overlap_and_order).
            swapped = list(operations)
            swapped[left], swapped[right] = swapped[right], swapped[left]
            reordered = ted_sculpt.apply_operations(
                computed.grid, ted_sculpt.SculptPlan(tuple(swapped)))
            if computed.result.new_s16 != reordered.new_s16:
                return True
    return False


def _all_contract_values_true(contract: object) -> bool:
    if not isinstance(contract, CoverageContract):
        return False
    return all(
        type(getattr(contract, key, None)) is bool
        and getattr(contract, key) is True
        for key in _COVERAGE_ORDER)


def recompute_coverage(
        manifest: Manifest,
        pristine_bytes_by_sha: Mapping[str, bytes],
        plan_bytes_by_sha: Mapping[str, bytes],
) -> dict[str, bool]:
    """Recompute all nine breadth predicates from the pinned file inputs."""
    computed = _compute_manifest_runs(
        manifest, pristine_bytes_by_sha, plan_bytes_by_sha)
    operation_names = frozenset(
        operation.op
        for row in computed
        for operation in row.plan.operations)
    has_rect = any(
        isinstance(operation.region, ted_sculpt.RectRegion)
        for row in computed for operation in row.plan.operations)
    has_circle = any(
        isinstance(operation.region, ted_sculpt.CircleRegion)
        for row in computed for operation in row.plan.operations)
    byte2_values = {
        (cell >> 16) & 0xFF
        for row in computed for cell in row.grid.cells_u32
    }
    byte3_values = {
        (cell >> 24) & 0xFF
        for row in computed for cell in row.grid.cells_u32
    }
    return {
        "non_square_map": any(
            row.grid.width != row.grid.height for row in computed),
        "distinct_pristine_maps": len({
            row.pristine_sha256 for row in computed
        }) >= 2,
        "all_operations": operation_names == frozenset({
            "set", "raise", "lower",
        }),
        "overlap_and_order": any(
            _pair_order_changes(row) for row in computed),
        "unchanged_selected_samples": any(
            row.result.cells_selected > row.result.cells_changed
            for row in computed),
        "saturation": any(
            row.result.clamped_cells > 0 for row in computed),
        "rect_and_circle": has_rect and has_circle,
        "byte2_diversity": len(byte2_values) >= 2,
        "byte3_diversity": len(byte3_values) >= 2,
    }


def coverage_passes(
        manifest: Manifest,
        pristine_bytes_by_sha: Mapping[str, bytes],
        plan_bytes_by_sha: Mapping[str, bytes],
) -> bool:
    """Return true only when declared and recomputed coverage both pass."""
    if not _all_contract_values_true(
            getattr(manifest, "coverage_contract", None)):
        return False
    try:
        recomputed = recompute_coverage(
            manifest, pristine_bytes_by_sha, plan_bytes_by_sha)
    except EvidenceError:
        return False
    return all(
        type(recomputed.get(key)) is bool and recomputed[key]
        for key in _COVERAGE_ORDER)


def _stage_run(computed: RunPredicates) -> tuple[bytes, str]:
    where = f"run[{computed.run_id!r}]"
    try:
        staged = ted_terrain.write_height_grid(
            parse(computed.pristine_bytes), computed.grid,
            computed.result.new_s16).to_bytes(use_cache=False)
    except (TedParseError, ted_terrain.TerrainRefusal, struct.error,
            ValueError, TypeError) as exc:
        raise _error("staged-recompute-failed", where,
                     f"could not serialize expected sculpted bytes: {exc}") \
            from exc
    return staged, hashlib.sha256(staged).hexdigest()


def _relation_passes(comparison: str, difference: int, threshold: int) -> bool:
    if comparison == "self-minus-reference-gte":
        return difference >= threshold
    if comparison == "self-minus-reference-lte":
        return difference <= -threshold
    raise _error("invalid-relation", "relation.comparison",
                 "has an unsupported comparison")


def _relation_results(
        run: Run, computed: RunPredicates) -> tuple[RelationResult, ...]:
    probes = {probe.name: probe for probe in run.t2.probes}
    results = []
    for probe in run.t2.probes:
        relation = probe.relation
        reference = probes.get(relation.reference_probe)
        if reference is None or reference.name == probe.name:
            raise _error("invalid-relation",
                         f"run[{run.run_id!r}].t2.probes",
                         "relation must name a different probe")
        if type(relation.threshold) is not int or relation.threshold < 0:
            raise _error("invalid-relation",
                         f"run[{run.run_id!r}].t2.probes[{probe.name!r}]",
                         "threshold must be a non-negative integer")
        if relation.comparison not in _RELATION_COMPARISONS:
            raise _error("invalid-relation",
                         f"run[{run.run_id!r}].t2.probes[{probe.name!r}]",
                         "comparison is unsupported")
        pristine_difference = (
            computed.grid.s16_values[probe.sample_index]
            - computed.grid.s16_values[reference.sample_index])
        sculpted_difference = (
            computed.result.new_s16[probe.sample_index]
            - computed.result.new_s16[reference.sample_index])
        results.append(RelationResult(
            probe_name=probe.name,
            reference_probe=reference.name,
            comparison=relation.comparison,
            threshold=relation.threshold,
            pristine_difference=pristine_difference,
            sculpted_difference=sculpted_difference,
            pristine_passes=_relation_passes(
                relation.comparison, pristine_difference, relation.threshold),
            sculpted_passes=_relation_passes(
                relation.comparison, sculpted_difference, relation.threshold),
        ))
    return tuple(results)


def recompute_t2_relations(
        run: Run, pristine_bytes: bytes, plan_bytes: bytes) -> list[RelationResult]:
    """Evaluate every declared T2 relation on pristine and sculpted s16 planes."""
    if not isinstance(run, Run):
        raise _error("invalid-input", "run", "must be a parsed Run")
    computed = _compute_run_from_bytes(run, pristine_bytes, plan_bytes)
    return list(_relation_results(run, computed))


def _check_expected_counts(run: Run, computed: RunPredicates) -> None:
    actual = (
        computed.result.cells_selected,
        computed.result.cells_changed,
        computed.result.clamped_cells,
    )
    expected = (
        run.expected_counts.cells_selected,
        run.expected_counts.cells_changed,
        run.expected_counts.clamped_cells,
    )
    if actual != expected:
        raise _error("expected-count-mismatch", f"run[{run.run_id!r}]",
                     f"computed counts {actual!r} differ from {expected!r}")


def _check_expected_ranges(run: Run, computed: RunPredicates) -> None:
    expected = run.expected_height_world_range
    actual_before = tuple(computed.result.before_range)
    actual_after = tuple(computed.result.after_range)
    expected_before = (expected.before.minimum, expected.before.maximum)
    expected_after = (expected.after.minimum, expected.after.maximum)
    if actual_before != expected_before or actual_after != expected_after:
        raise _error(
            "expected-range-mismatch", f"run[{run.run_id!r}]",
            f"computed ranges {(actual_before, actual_after)!r} differ from "
            f"{(expected_before, expected_after)!r}")


def t2_precheck(
        run: Run, pristine_bytes: bytes, plan_bytes: bytes) -> T2Precheck:
    """Recompute and validate all deterministic file-level T2 predicates."""
    if not isinstance(run, Run):
        raise _error("invalid-input", "run", "must be a parsed Run")
    computed = _compute_run_from_bytes(run, pristine_bytes, plan_bytes)
    staged_bytes, computed_staged_sha256 = _stage_run(computed)

    identity_tuple = (
        run.run_id,
        run.pristine_sha256,
        run.plan_sha256,
        run.expected_staged_sha256,
    )
    if run.expected_promoted_sha256 != run.expected_staged_sha256:
        raise _error("artifact-mismatch", f"run[{run.run_id!r}]",
                     "expected promoted SHA-256 differs from staged SHA-256")
    if computed_staged_sha256 != run.expected_staged_sha256:
        raise _error("staged-hash-mismatch", f"run[{run.run_id!r}]",
                     "computed staged bytes do not match expected SHA-256")

    _check_expected_counts(run, computed)
    _check_expected_ranges(run, computed)

    for probe in run.t2.probes:
        if probe.sample_index not in computed.changed_samples:
            raise _error(
                "probe-not-changed",
                f"run[{run.run_id!r}].t2.probes[{probe.name!r}]",
                "sample_index is not in the recomputed changed-sample set")
        ix = probe.sample_index % computed.grid.width
        iy = probe.sample_index // computed.grid.width
        expected_xy = ted_terrain.grid_to_world(computed.grid, ix, iy)
        if (probe.x, probe.y) != expected_xy:
            raise _error(
                "probe-coordinate-mismatch",
                f"run[{run.run_id!r}].t2.probes[{probe.name!r}]",
                f"coordinates {(probe.x, probe.y)!r} do not equal "
                f"{expected_xy!r}")

    relations = _relation_results(run, computed)
    if not all(result.sculpted_passes for result in relations):
        raise _error("relation-failed", f"run[{run.run_id!r}].t2",
                     "at least one relation fails on the expected sculpted plane")
    if not any(
            result.threshold > 0
            and not result.pristine_passes
            and result.sculpted_passes
            for result in relations):
        raise _error(
            "missing-positive-relation-transition",
            f"run[{run.run_id!r}].t2",
            "requires a positive-threshold relation false on pristine and "
            "true on sculpted s16 planes")

    # Keep the local staged bytes live through the checks above. This explicit
    # binding documents that the reported digest is of the exact serialized
    # artifact that the hash gate accepted.
    if hashlib.sha256(staged_bytes).hexdigest() != computed_staged_sha256:
        raise _error("staged-hash-mismatch", f"run[{run.run_id!r}]",
                     "staged artifact digest changed during precheck")
    return T2Precheck(
        identity_tuple=identity_tuple,
        expected_staged_sha256=run.expected_staged_sha256,
        expected_promoted_sha256=run.expected_promoted_sha256,
        computed_staged_sha256=computed_staged_sha256,
        cells_selected=computed.result.cells_selected,
        cells_changed=computed.result.cells_changed,
        clamped_cells=computed.result.clamped_cells,
        before_range=tuple(computed.result.before_range),
        after_range=tuple(computed.result.after_range),
        changed_samples=computed.changed_samples,
        relations=relations,
    )


# ---- Public aliases for sibling evidence modules (slice 2 ruling 2) ----------
evidence_error = _error
expect_object = _object
expect_exact_keys = _exact_keys
expect_string = _string
expect_sha256 = _sha256
expect_integer = _integer
expect_boolean_true = _boolean_true
expect_nonempty_list = _nonempty_list
decode_plan_bytes = _plan_bytes
parse_editor = _parse_editor
parse_game = _parse_game
lookup_bytes = _lookup_bytes
read_grid_bytes = _read_grid_bytes
reject_plan_constant = _reject_plan_constant
