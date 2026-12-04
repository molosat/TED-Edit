# Projects GC map markers onto battle captures and records evidence in an existing run folder.
"""Run with py -3.12 tools/gc_ingame_evidence.py <command> --run-folder DIR."""

from __future__ import annotations

import argparse
import base64
import importlib.util
import sys
from dataclasses import dataclass, replace
from html import escape
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from tededit.document import MapDocument
    from tededit.templates import TemplateProvider

CHECK_IDS: tuple[str, ...] = (
    "defenders_at_positions",
    "structures_on_slots",
    "attacker_at_entry",
    "reinforcements_at_points",
    "ai_defends",
)
_VERDICTS = ("pass", "fail")
OVERLAY_SCALE = 3
LEGEND_WIDTH_PX = 180
_LEGEND_INSET_PX = 16
_LEGEND_ROW_HEIGHT_PX = 24
_MARKER_RADIUS_PX = 7
_MARKER_STROKE_PX = 2
_MARKER_COLOURS: dict[str, str] = {
    "entry": "#00ffff",
    "reinforcement_point": "#00ff00",
    "defender_position": "#ff4040",
    "base_shield": "#589cff",
    "power_generator": "#ffff00",
    "in_base_special": "#ff9e40",
    "turbolaser": "#ff40ff",
    "out_base_special": "#ffffff",
}

type _PlayableBounds = tuple[tuple[float, float], tuple[float, float]]
type _MinimapRectPx = tuple[int, int, int, int]

_run_tool: ModuleType | None = sys.modules.get("gc_ingame_run")
if _run_tool is None:
    _run_spec = importlib.util.spec_from_file_location("gc_ingame_run", Path(__file__).with_name("gc_ingame_run.py"))
    assert _run_spec is not None and _run_spec.loader is not None
    _run_tool = importlib.util.module_from_spec(_run_spec)
    # Dataclasses resolve annotations through the defining module's name.
    sys.modules[_run_spec.name] = _run_tool
    _run_spec.loader.exec_module(_run_tool)
RunState = _run_tool.RunState
CheckRecord = _run_tool.CheckRecord
load_run = _run_tool.load_run
save_run = _run_tool.save_run


@dataclass(frozen=True)
class Marker:
    kind: str
    x_world: float
    y_world: float


def read_campaign_markers(document: MapDocument, provider: TemplateProvider) -> list[Marker]:
    from tededit.gameplay import ENTRY_NAME, GC_MARKER_TYPES, REINFORCEMENT_CAP_TYPES

    kinds: dict[str, str] = {
        name.casefold(): kind for kind, name in GC_MARKER_TYPES.items() if kind in _MARKER_COLOURS
    }
    kinds.update((name.casefold(), "reinforcement_point") for name in REINFORCEMENT_CAP_TYPES)
    kinds[ENTRY_NAME.casefold()] = "entry"
    markers: list[Marker] = []
    for placed in document.objects:
        type_name: str = provider.type_name(placed)
        kind: str | None = kinds.get(type_name.casefold())
        if kind is not None:
            x_world, y_world, _ = placed.position
            markers.append(Marker(kind, x_world, y_world))
    return markers


def project_to_minimap(
    x_world: float, y_world: float, playable: _PlayableBounds, minimap_rect_px: _MinimapRectPx,
) -> tuple[float, float]:
    (min_x_world, min_y_world), (max_x_world, max_y_world) = playable
    left_px, top_px, right_px, bottom_px = minimap_rect_px
    x_ratio: float = (x_world - min_x_world) / (max_x_world - min_x_world)
    # The minimap's screen Y increases toward the bottom of the capture.
    y_ratio: float = (max_y_world - y_world) / (max_y_world - min_y_world)
    return left_px + x_ratio * (right_px - left_px), top_px + y_ratio * (bottom_px - top_px)


def draw_minimap_overlay(
    capture: Image.Image, markers: list[Marker], playable: _PlayableBounds, minimap_rect_px: _MinimapRectPx,
) -> Image.Image:
    minimap: Image.Image = capture.crop(minimap_rect_px).convert("RGB")
    minimap = minimap.resize((minimap.width * OVERLAY_SCALE, minimap.height * OVERLAY_SCALE))
    marker_draw: ImageDraw.ImageDraw = ImageDraw.Draw(minimap)
    left_px, top_px, _, _ = minimap_rect_px
    radius_px: int = _MARKER_RADIUS_PX
    for marker in markers:
        client_x_px, client_y_px = project_to_minimap(marker.x_world, marker.y_world, playable, minimap_rect_px)
        x_px: float = (client_x_px - left_px) * OVERLAY_SCALE
        y_px: float = (client_y_px - top_px) * OVERLAY_SCALE
        marker_draw.ellipse(
            (x_px - radius_px, y_px - radius_px, x_px + radius_px, y_px + radius_px),
            outline=_MARKER_COLOURS[marker.kind], width=_MARKER_STROKE_PX,
        )

    overlay: Image.Image = Image.new("RGB", (minimap.width + LEGEND_WIDTH_PX, minimap.height), "#202020")
    overlay.paste(minimap, (0, 0))
    legend_draw: ImageDraw.ImageDraw = ImageDraw.Draw(overlay)
    for row_idx, (kind, colour) in enumerate(_MARKER_COLOURS.items()):
        x_px = minimap.width + _LEGEND_INSET_PX
        y_px = _LEGEND_INSET_PX + row_idx * _LEGEND_ROW_HEIGHT_PX
        legend_draw.ellipse(
            (x_px - radius_px, y_px - radius_px, x_px + radius_px, y_px + radius_px),
            outline=colour, width=_MARKER_STROKE_PX,
        )
        label: str = kind.replace("_", " ").capitalize()
        legend_draw.text((x_px + _LEGEND_INSET_PX, y_px), label, fill="white", anchor="lm")
    return overlay


def record_check(state: RunState, check_id: str, verdict: str, capture: str, note: str) -> RunState:
    if check_id not in CHECK_IDS:
        raise ValueError(f"Unknown check id: {check_id}")
    if verdict not in _VERDICTS:
        raise ValueError(f"Unknown verdict: {verdict}")
    checks: list[CheckRecord] = [check for check in state.checks if check["id"] != check_id]
    checks.append({"id": check_id, "verdict": verdict, "capture": capture, "note": note})
    return replace(state, checks=checks)


def render_report(state: RunState, run_folder: Path) -> str:
    checks: dict[str, CheckRecord] = {check["id"]: check for check in state.checks}
    rows: list[str] = []
    for check_id in CHECK_IDS:
        check: CheckRecord | None = checks.get(check_id)
        if check is None:
            rows.append(f'<tr><th scope="row">{check_id}</th><td>not run</td><td></td><td></td></tr>')
            continue
        capture_path: Path = run_folder / check["capture"]
        capture_base64: str = base64.b64encode(capture_path.read_bytes()).decode("ascii")
        rows.append(
            f'<tr><th scope="row">{check_id}</th><td>{escape(check["verdict"])}</td>'
            f'<td>{escape(check["note"])}</td>'
            f'<td><img src="data:image/png;base64,{capture_base64}" alt="Capture for {check_id}"></td></tr>'
        )
    recording_link: str = '<p><a href="battle.mp4">battle.mp4</a></p>' if state.recording else ""
    return "\n".join((
        "<!doctype html>", '<html lang="en">', '<meta charset="utf-8">',
        "<title>Galactic Conquest Test Evidence</title>",
        "<style>td, th { padding: .5rem; text-align: left; } img { max-width: 40vw; }</style>",
        f"<h1>Galactic Conquest Test Evidence for {escape(state.planet)}</h1>",
        f"<p>Map: {escape(state.ted_path)}</p>",
        recording_link,
        "<table>",
        "<thead><tr><th>Check</th><th>Verdict</th><th>Note</th><th>Capture</th></tr></thead>",
        "<tbody>", *rows, "</tbody>", "</table>", "</html>", "",
    ))


def _write_overlay(
    state: RunState, capture_path: Path, output_path: Path, minimap_rect: _MinimapRectPx,
) -> None:
    from tededit import headless
    from tededit.document import MapDocument

    with Image.open(capture_path) as capture:
        left, top, right, bottom = minimap_rect
        if not (0 <= left < right <= capture.width and 0 <= top < bottom <= capture.height):
            raise ValueError("The minimap rectangle must fit inside the capture.")
        document: MapDocument = MapDocument.open(Path(state.ted_path))
        playable: _PlayableBounds | None = document.playable_bounds()
        if playable is None:
            raise ValueError(f"Map has no playable bounds: {state.ted_path}")
        provider: TemplateProvider = headless.provider_for(document, headless.load_game(_run_tool._game_root()))
        markers: list[Marker] = read_campaign_markers(document, provider)
        draw_minimap_overlay(capture, markers, playable, minimap_rect).save(output_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    run_option = argparse.ArgumentParser(add_help=False)
    run_option.add_argument("--run-folder", type=Path, required=True, metavar="DIR")
    commands = parser.add_subparsers(dest="command", required=True)
    overlay_parser = commands.add_parser("overlay", parents=[run_option])
    overlay_parser.add_argument("capture", type=Path, metavar="capture.png")
    overlay_parser.add_argument("--out", type=Path, required=True, metavar="PNG")
    overlay_parser.add_argument("--minimap-rect", nargs=4, type=int, required=True,
                                metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    check_parser = commands.add_parser("check", parents=[run_option])
    check_parser.add_argument("check_id", choices=CHECK_IDS, metavar="id")
    check_parser.add_argument("verdict", choices=_VERDICTS)
    check_parser.add_argument("--capture", type=Path, required=True, metavar="PNG")
    check_parser.add_argument("--note", required=True, metavar="TEXT")
    report_parser = commands.add_parser("report", parents=[run_option])
    report_parser.add_argument("--out", type=Path, required=True, metavar="HTML", help="Write beside battle.mp4.")
    arguments: argparse.Namespace = parser.parse_args()

    try:
        state: RunState = load_run(arguments.run_folder)
        match arguments.command:
            case "overlay":
                _write_overlay(state, arguments.capture, arguments.out, tuple(arguments.minimap_rect))
            case "check":
                capture_path: Path = arguments.capture.resolve(strict=True)
                updated_state: RunState = record_check(
                    state, arguments.check_id, arguments.verdict, str(capture_path), arguments.note,
                )
                save_run(arguments.run_folder, updated_state)
            case "report":
                arguments.out.write_text(render_report(state, arguments.run_folder), encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    # Direct invocation starts with tools/ on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
