"""Transport-neutral tool replies, the store of whole results that read_result pages, and the per-tool summaries an
over-budget reply carries. registry.RESULT_SUMMARIES declares which tool uses which summary;
server.build_reply_storing_overflow applies the budget. Image encoding belongs to the render tools."""
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
import json
import math
from typing import Any

import numpy as np

# One budget for every reply's text; Claude Code stops showing results inline well above it.
REPLY_BUDGET_CHARACTERS = 20_000
READ_RESULT_PAGE_CHARACTERS = 16_000
# A server keeps the newest whole results; older ids are dropped and read_result refuses them.
STORED_RESULT_LIMIT = 32
# The generic outline shows a top-level value inline only when its JSON is at most this long.
OUTLINE_VALUE_MAX_CHARACTERS = 200
SUMMARY_TEXT_MAX_CHARACTERS = 1_500
CHILD_KEYS_SHOWN_MAX = 200
CHECK_FINDINGS_SHOWN_PER_RULE = 3
FINDING_OBJECTIDS_SHOWN_MAX = 10
SUMMARY_DECIMAL_PLACES = 4
KEY_PATH_SEPARATOR = "."
RESULT_ID_PREFIX = "result_"
COMPARISON_DEPARTURE_LISTS: tuple[str, ...] = ("far_outside_iqr", "near_outside_iqr")
# Measured fields each departure row takes from its metrics-table entry; reference_* appear on planet-judged metrics.
DEPARTURE_MEASUREMENT_KEYS: tuple[str, ...] = (
    "value", "p25", "p50", "p75", "reference_value", "reference_minimum_allowed", "reference_maximum_allowed")
GAMEPLAY_METRIC_PREFIX = "gameplay_"
GAMEPLAY_REQUIREMENT_KEYS: tuple[str, ...] = (
    "category", "count", "p25", "p50", "p75", "required_count", "missing_count", "optional")
BALANCE_SUMMARY_KEYS: tuple[str, ...] = (
    "cls", "mode", "spread", "spreads", "nearest_objective_spread_ratio", "fairness_tolerance_ratio", "warnings",
    "labels", "start_pairs", "table", "contested", "unreachable")

ResultSummarizer = Callable[[dict[str, Any]], dict[str, object]]


@dataclass(frozen=True)
class RenderedImage:
    # The legacy field name stays compatible with existing bridge consumers; MIME identifies its encoding.
    png: bytes
    caption: str
    mime_type: str = "image/png"


@dataclass(frozen=True)
class ToolResult:
    summary: str
    data: dict[str, object]
    images: tuple[RenderedImage, ...] = ()
    warning: str | None = None


def json_value(value: object) -> object:
    """Balance uses numpy paths, tuple map keys and infinity for unreachable paths."""
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): json_value(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(child) for child in value]
    return value


class ResultStore:
    """Whole results of over-budget replies, by result id, for one MCP server (one agent's session)."""

    def __init__(self) -> None:
        self._results: OrderedDict[str, dict[str, object]] = OrderedDict()
        self._next_number: int = 1

    def keep(self, data: dict[str, object]) -> str:
        result_id: str = f"{RESULT_ID_PREFIX}{self._next_number}"
        self._next_number += 1
        self._results[result_id] = data
        while len(self._results) > STORED_RESULT_LIMIT:
            self._results.popitem(last=False)
        return result_id

    def read(self, result_id: str) -> dict[str, object]:
        if result_id not in self._results:
            raise LookupError(f"No stored result {result_id!r}; only the newest {STORED_RESULT_LIMIT} are kept")
        return self._results[result_id]


def read_result_page(store: ResultStore, arguments: dict[str, object]) -> ToolResult:
    result_id: str = str(arguments["result_id"])
    key_path: str = str(arguments.get("key_path", ""))
    offset: int = int(arguments.get("offset", 0))
    value: object = _value_at_key_path(store.read(result_id), key_path)
    text: str = json.dumps(value)
    page: str = text[offset:offset + READ_RESULT_PAGE_CHARACTERS]
    end: int = offset + len(page)
    next_offset: int | None = end if end < len(text) else None
    page_data: dict[str, object] = {"result_id": result_id, "key_path": key_path, "offset": offset,
                                    "next_offset": next_offset, "total_characters": len(text)}
    if isinstance(value, dict):
        page_data["child_keys"] = list(value)[:CHILD_KEYS_SHOWN_MAX]
    elif isinstance(value, list):
        page_data["item_count"] = len(value)
    page_data["text"] = page
    continuation: str = f"; continue at offset {next_offset}" if next_offset is not None else ""
    return ToolResult(f"{result_id} {key_path or '(whole result)'}: characters {offset}-{end} of {len(text)}"
                      f"{continuation}", page_data)


def _value_at_key_path(data: dict[str, object], key_path: str) -> object:
    value: object = data
    for part in (part for part in key_path.split(KEY_PATH_SEPARATOR) if part):
        if isinstance(value, dict) and part in value:
            value = value[part]
            continue
        is_list_index: bool = isinstance(value, list) and part.isdigit() and int(part) < len(value)
        if not is_list_index:
            raise LookupError(f"key_path {key_path!r} has no {part!r}; {_describe_children(value)}")
        value = value[int(part)]
    return value


def _describe_children(value: object) -> str:
    if isinstance(value, dict):
        return "keys are " + ", ".join(list(value)[:CHILD_KEYS_SHOWN_MAX])
    if isinstance(value, list):
        return f"a list of {len(value)} items (indices from 0)"
    return "it is a single value"


def measure_key_characters(data: dict[str, object]) -> dict[str, int]:
    return {key: len(json.dumps(value)) for key, value in data.items()}


def outline_result(data: dict[str, Any]) -> dict[str, object]:
    """The generic summary for a tool without a declared one: its short top-level values."""
    return {key: value for key, value in data.items() if len(json.dumps(value)) <= OUTLINE_VALUE_MAX_CHARACTERS}


def round_numbers(value: object) -> object:
    if isinstance(value, float):
        return round(value, SUMMARY_DECIMAL_PLACES)
    if isinstance(value, dict):
        return {key: round_numbers(child) for key, child in value.items()}
    if isinstance(value, list):
        return [round_numbers(child) for child in value]
    return value


def summarize_census_comparison(data: dict[str, Any]) -> dict[str, object]:
    # Imported here: tools_review imports registry, which imports this module.
    from .tools_review import GateResult, read_census_gates

    requirements: dict[str, dict[str, Any]] = {
        GAMEPLAY_METRIC_PREFIX + requirement["category"]: requirement
        for requirement in data["gameplay_completeness"]["requirements"]}
    summary: dict[str, object] = {
        "comparison_count": data["comparison_count"], "frame_type": data["frame_type"],
        "unverified_metrics": data["unverified_metrics"],
        "gameplay_completeness": _summarize_gameplay_completeness(data["gameplay_completeness"])}
    for list_name in COMPARISON_DEPARTURE_LISTS:
        summary[list_name] = [_describe_departure(departure, data["metrics"], requirements)
                              for departure in data[list_name]]
    gates: tuple[GateResult, ...] = read_census_gates(data)
    summary["gates"] = {"passing_count": sum(gate.is_passing for gate in gates),
                        "failing": [gate.metric for gate in gates if not gate.is_passing]}
    return round_numbers(summary)


def _describe_departure(departure: dict[str, Any], metrics: dict[str, dict[str, Any]],
                        requirements: dict[str, dict[str, Any]]) -> dict[str, object]:
    metric: str = departure["metric"]
    described: dict[str, object] = {"metric": metric, "verdict": departure["verdict"],
                                    "distance_outside_iqr_ratio": departure["distance_outside_iqr_ratio"]}
    if metric in requirements:
        # Gameplay shortfalls are measured in gameplay_completeness, not the metrics table; count is the value.
        requirement: dict[str, Any] = requirements[metric]
        described.update({"value": requirement["count"], "p25": requirement["p25"], "p50": requirement["p50"],
                          "p75": requirement["p75"], "missing_count": requirement["missing_count"]})
    else:
        measured: dict[str, Any] = metrics.get(metric, {})
        described.update({key: measured[key] for key in DEPARTURE_MEASUREMENT_KEYS if key in measured})
    if "reason" in departure:
        described["reason"] = departure["reason"]
    described["hint"] = departure["hint"]
    return described


def _summarize_gameplay_completeness(completeness: dict[str, Any]) -> dict[str, object]:
    requirements: list[dict[str, object]] = []
    for requirement in completeness["requirements"]:
        row: dict[str, object] = {key: requirement[key] for key in GAMEPLAY_REQUIREMENT_KEYS}
        if requirement["missing_count"] > 0:
            row["hint"] = requirement["hint"]
        requirements.append(row)
    return {"is_complete": completeness["is_complete"], "limitation": completeness["limitation"],
            "requirements": requirements}


def summarize_reference_profile(data: dict[str, Any]) -> dict[str, object]:
    return round_numbers({"profiles": [_summarize_profile(profile) for profile in data["profiles"]]})


def _summarize_profile(profile: dict[str, Any]) -> dict[str, object]:
    terrain: dict[str, Any] = profile.get("terrain") or {}
    maps: list[dict[str, object]] = [
        {"map": row["map"], "planet": row["planet"], "size_world_units": row["size_world_units"],
         "frame_type": row.get("frame_type"), "playable_inset_world": row.get("playable_inset_world"),
         "relief_class": (row.get("layers") or {}).get("relief_class")}
        for row in profile["maps"]]
    layers: dict[str, Any] = profile.get("layers") or {}
    return {"kind": profile["kind"], "source": profile["source"], "area_hectares": profile["area_hectares"],
            "frame_type": terrain.get("frame_type"), "relief_class": terrain.get("relief_class"), "maps": maps,
            "layer_headlines": {name: _scalar_fields(layer) for name, layer in layers.items()
                                if isinstance(layer, dict)}}


def _scalar_fields(record: dict[str, Any]) -> dict[str, object]:
    return {key: value for key, value in record.items() if not isinstance(value, (dict, list))}


def summarize_map_census(data: dict[str, Any]) -> dict[str, object]:
    return {"maps": [_describe_census_row(row) for row in data["maps"]],
            "summary": round_numbers(data["summary"]), "skipped_count": len(data["skipped"])}


def _describe_census_row(row: dict[str, Any]) -> str:
    width, height = row["size_world_units"]
    relief_class: object = (row.get("layers") or {}).get("relief_class")
    return (f"{row['map']} ({row['source']}, {row['role']}, {row['kind']}) planet {row['planet']}, "
            f"{width:g}x{height:g}, {row['num_players']} players, "
            f"{row['gameplay_layout']['capture_point_count']} captures, symmetry {row['symmetry']['best']} "
            f"{row['symmetry']['score']:.2f}, density {row['density_per_hectare']:.3f}/ha, relief {relief_class}")


def summarize_check_map(data: dict[str, Any]) -> dict[str, object]:
    rules: dict[str, dict[str, Any]] = {}
    for finding in data["findings"]:
        rule: dict[str, Any] = rules.setdefault(finding["rule"], {"title": finding["title"], "count": 0, "first": []})
        rule["count"] += 1
        if len(rule["first"]) < CHECK_FINDINGS_SHOWN_PER_RULE:
            rule["first"].append(_describe_finding(finding))
    return {"rules": round_numbers(rules)}


def _describe_finding(finding: dict[str, Any]) -> dict[str, object]:
    return {"severity": finding["severity"], "message": finding["message"], "position": finding["position"],
            "objectids": finding["objectids"][:FINDING_OBJECTIDS_SHOWN_MAX],
            "objectid_count": len(finding["objectids"])}


def summarize_balance_report(data: dict[str, Any]) -> dict[str, object]:
    report: dict[str, Any] = data["report"]
    return round_numbers({"report": {key: report[key] for key in BALANCE_SUMMARY_KEYS if key in report}})


def summarize_environment_fields(data: dict[str, Any]) -> dict[str, object]:
    names: list[str] = list(dict.fromkeys(row["name"] for row in data["fields"]))
    return {"field_names": names, "current": data["current"], "count": data["count"]}
