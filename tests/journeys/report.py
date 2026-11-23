"""The run report: compares every journey folder of a run folder with its approved baseline and
writes report.html into the run folder (hard failures, change groups with difference overlays,
every step, the videos side by side, the step durations). It runs nothing and approves nothing (approval.py does);
it is run by ``py -3.12 -m tests.journeys report <run folder>`` and at the end of ``run``.

visible_text is not compared: it is captured before the scene freeze and can hold toast or
tooltip text, so it only feeds the supervisor's identity scan."""

from __future__ import annotations

import html
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PySide6.QtCore import QRect
from PySide6.QtGui import QImage

from tededit.tools.golden import rgba_pixels

from .approval import APPROVED_FILE_NAME, SHORT_COMMIT_LENGTH, read_approval
from .compare_regions import (
    ChangeGroup,
    compare_step_regions,
    difference_mask,
    find_changed_regions,
    group_changes,
)
from .run_record import (
    JOURNEY_FILE_NAME,
    MS_PER_SECOND,
    VERDICT_OK,
    JourneyRecord,
    StepRecord,
    read_journey_record,
)
from .stills import REGIONS_FILE_SUFFIX

REPORT_FILE_NAME = "report.html"
# Difference overlays are written here, in the run folder beside the report.
OVERLAYS_FOLDER_NAME = "overlays"
OVERLAY_INDEX_DIGITS = 3
# A step slower than its baseline by more than this is flagged in the duration table.
SLOWDOWN_FLAG_PERCENT = 50
PERCENT = 100
# Changed pixels are blended towards this colour (RGB) by this ratio in the overlay.
OVERLAY_TINT_RGB: tuple[int, int, int] = (255, 0, 255)
OVERLAY_TINT_RATIO = 0.65
RGB_CHANNEL_COUNT = 3

NO_BASELINE_TEXT = "No approved baseline yet"
NOT_COMPARABLE_TEXT = "Baseline not comparable: the game inputs changed since it was approved"
# A setup failure: every baseline step would otherwise be listed as missing.
NO_STEPS_TEXT = "The run recorded no steps"

# Dark, phone-readable page: a 16 px side gutter, media never wider than the screen, wide tables scroll.
REPORT_CSS = """
body { background: #121417; color: #d8dce2; font: 15px/1.45 system-ui, sans-serif; margin: 0; padding: 16px; }
h1, h2, h3 { line-height: 1.2; } h2 { border-bottom: 1px solid #333a44; padding-bottom: 4px; margin-top: 32px; }
a { color: #8cc8ff; } code { color: #c9b8ff; }
img, video { max-width: 100%; height: auto; display: block; }
.media-row { display: flex; flex-wrap: wrap; gap: 8px; }
.media-row figure { flex: 1 1 280px; margin: 0; min-width: 0; }
figcaption { font-size: 13px; color: #98a0ab; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; }
th, td { border-bottom: 1px solid #2a3038; padding: 4px 6px; text-align: left; vertical-align: top; }
.thumb { width: 160px; max-width: 30vw; }
.failed, .environment { color: #ff8a80; } .ok { color: #8be28b; } .slow { color: #ffc45c; font-weight: 600; }
.change-group { border: 1px solid #333a44; border-radius: 6px; padding: 8px 12px; margin: 12px 0; }
"""


@dataclass
class JourneyComparison:
    """One journey folder of the run against its baseline."""

    folder: Path
    record: JourneyRecord
    # None when the journey has no approved baseline.
    baseline_folder: Path | None
    baseline_record: JourneyRecord | None
    # Why the stills were not compared, or "" when they were.
    not_compared_reason: str
    # Steps that do not line up with the baseline (name or count), listed and not diffed.
    structural_changes: list[str] = field(default_factory=list)
    change_groups: list[ChangeGroup] = field(default_factory=list)
    # Difference overlay per changed step index.
    overlays: dict[int, Path] = field(default_factory=dict)


@dataclass
class RunComparison:
    run_folder: Path
    baseline_root: Path
    journeys: list[JourneyComparison]
    # Journey folders the supervisor left without a journey.json.
    folders_without_record: list[str]


class MediaLinks:
    """Turns the report's media paths into links relative to the report and remembers each file it linked."""

    def __init__(self, run_folder: Path, baseline_root: Path) -> None:
        self.run_folder: Path = run_folder
        self.baseline_root: Path = baseline_root
        # {source file: its link from the report}
        self.linked_files: dict[Path, str] = {}

    def link(self, path: Path) -> str:
        relative_link: str = Path(os.path.relpath(path, self.run_folder)).as_posix()
        self.linked_files[path] = relative_link
        return quote(relative_link)


def build_report(run_folder: Path, baseline_root: Path) -> Path:
    """Compare the run with the baselines and write report.html into the run folder."""
    return write_report(compare_run(run_folder, baseline_root))


def write_report(run: RunComparison) -> Path:
    report_path: Path = run.run_folder / REPORT_FILE_NAME
    links = MediaLinks(run.run_folder, run.baseline_root)
    report_path.write_text(render_report(run, links), encoding="utf-8")
    return report_path


def compare_run(run_folder: Path, baseline_root: Path) -> RunComparison:
    """Every journey folder of ``run_folder`` against ``baseline_root``/<journey id>/."""
    overlays_folder: Path = run_folder / OVERLAYS_FOLDER_NAME
    # Last report's overlays are deleted; the target must stay inside the run folder.
    assert overlays_folder.resolve().parent == run_folder.resolve(), "the overlays folder must be in the run folder"
    if overlays_folder.exists():
        shutil.rmtree(overlays_folder)
    journeys: list[JourneyComparison] = []
    folders_without_record: list[str] = []
    for folder in sorted(path for path in run_folder.iterdir() if path.is_dir() and path != overlays_folder):
        if not (folder / JOURNEY_FILE_NAME).is_file():
            folders_without_record.append(folder.name)
            continue
        journeys.append(compare_journey(folder, baseline_root, overlays_folder))
    return RunComparison(run_folder, baseline_root, journeys, folders_without_record)


def compare_journey(folder: Path, baseline_root: Path, overlays_folder: Path) -> JourneyComparison:
    record: JourneyRecord = read_journey_record(folder)
    baseline_folder: Path = baseline_root / record.journey_id
    # approved.json is written last, so a baseline whose copy was cut short reads as none.
    if not (baseline_folder / APPROVED_FILE_NAME).is_file():
        return JourneyComparison(folder, record, None, None, NO_BASELINE_TEXT)
    baseline_record: JourneyRecord = read_journey_record(baseline_folder)
    if baseline_record.game_inputs_hash != record.game_inputs_hash:
        return JourneyComparison(folder, record, baseline_folder, baseline_record, NOT_COMPARABLE_TEXT)
    if not record.steps:
        return JourneyComparison(folder, record, baseline_folder, baseline_record, NO_STEPS_TEXT)
    comparison = JourneyComparison(folder, record, baseline_folder, baseline_record, "")
    matched_steps, comparison.structural_changes = match_steps(record, baseline_record)
    changes: list[tuple[int, str, np.ndarray]] = []
    for step, baseline_step in matched_steps:
        step_changes: list[tuple[str, QRect, np.ndarray]] = find_step_changes(step, baseline_step)
        if not step_changes:
            continue
        changes.extend((step.index, region, mask) for region, _rect, mask in step_changes)
        overlay_path: Path = overlays_folder / f"{folder.name}-{step.index:0{OVERLAY_INDEX_DIGITS}d}.png"
        write_difference_overlay(step.still_png, step_changes, overlay_path)
        comparison.overlays[step.index] = overlay_path
    comparison.change_groups = group_changes(changes)
    return comparison


def match_steps(record: JourneyRecord,
                baseline_record: JourneyRecord) -> tuple[list[tuple[StepRecord, StepRecord]], list[str]]:
    """Pairs of run and baseline steps with the same index and name and both stills, and a
    plain sentence for every step that does not pair up."""
    matched: list[tuple[StepRecord, StepRecord]] = []
    structural: list[str] = []
    baseline_steps: dict[int, StepRecord] = {step.index: step for step in baseline_record.steps}
    for step in record.steps:
        baseline_step: StepRecord | None = baseline_steps.pop(step.index, None)
        if baseline_step is None:
            structural.append(f"step {step.index} ({step.name}) is new: the baseline has no step {step.index}")
        elif baseline_step.name != step.name:
            structural.append(f"step {step.index} is '{step.name}'; in the baseline it is '{baseline_step.name}'")
        elif not (step.still_png.is_file() and baseline_step.still_png.is_file()):
            structural.append(f"step {step.index} ({step.name}) has no still in the run or the baseline")
        elif not step.still_png.with_suffix(REGIONS_FILE_SUFFIX).is_file():
            structural.append(f"step {step.index} ({step.name}) has no {REGIONS_FILE_SUFFIX}, so no region compares")
        elif QImage(str(step.still_png)).size() != QImage(str(baseline_step.still_png)).size():
            structural.append(f"step {step.index} ({step.name}): the still changed size, so no region compares")
        else:
            matched.append((step, baseline_step))
    for missing_step in baseline_steps.values():
        structural.append(f"step {missing_step.index} ({missing_step.name}) is missing: the run ended before it")
    return matched, structural


def find_step_changes(step: StepRecord, baseline_step: StepRecord) -> list[tuple[str, QRect, np.ndarray]]:
    """(region, rectangle, difference mask) of each region over the tolerance, with the
    regions the run measured for its still."""
    regions: dict[str, QRect] = read_regions(step.still_png)
    fractions: dict[str, float] = compare_step_regions(step.still_png, baseline_step.still_png, regions)
    actual_image: QImage = QImage(str(step.still_png))
    baseline_image: QImage = QImage(str(baseline_step.still_png))
    return [(region, regions[region], difference_mask(actual_image.copy(regions[region]),
                                                      baseline_image.copy(regions[region])))
            for region in find_changed_regions(fractions)]


def read_regions(still_png: Path) -> dict[str, QRect]:
    regions_path: Path = still_png.with_suffix(REGIONS_FILE_SUFFIX)
    stored: dict[str, list[int]] = json.loads(regions_path.read_text(encoding="utf-8"))
    return {name: QRect(*rectangle) for name, rectangle in stored.items()}


def write_difference_overlay(still_png: Path, step_changes: list[tuple[str, QRect, np.ndarray]],
                             overlay_path: Path) -> None:
    """The run's still with every changed pixel blended towards the tint colour."""
    pixels: np.ndarray = rgba_pixels(QImage(str(still_png))).astype(np.float32)
    changed: np.ndarray = np.zeros(pixels.shape[:2], dtype=bool)
    for _region, rect, mask in step_changes:
        changed[rect.y():rect.y() + rect.height(), rect.x():rect.x() + rect.width()] |= mask
    tint: np.ndarray = np.array(OVERLAY_TINT_RGB, dtype=np.float32)
    rgb: np.ndarray = pixels[..., :RGB_CHANNEL_COUNT]
    rgb[changed] = rgb[changed] * (1 - OVERLAY_TINT_RATIO) + tint * OVERLAY_TINT_RATIO
    overlay: np.ndarray = np.ascontiguousarray(pixels.round().astype(np.uint8))
    height, width = changed.shape
    image = QImage(overlay.data, width, height, overlay.strides[0], QImage.Format.Format_RGBA8888)
    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    if not image.save(str(overlay_path)):
        raise OSError(f"Could not write the difference overlay {overlay_path.name}")


def slowdown_percent(duration_ms: float, baseline_duration_ms: float) -> float:
    """How much slower than the baseline the step ran, in percent (negative when faster)."""
    return (duration_ms - baseline_duration_ms) / baseline_duration_ms * PERCENT


def render_report(run: RunComparison, links: MediaLinks) -> str:
    sections: list[str] = [
        render_hard_failures(run),
        render_summary(run),
        render_change_groups(run, links),
        render_steps(run, links),
        render_videos(run, links),
        render_durations(run),
    ]
    title: str = f"Journeys run {run.run_folder.name}"
    return (f"<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{html.escape(title)}</title><style>{REPORT_CSS}</style></head>\n"
            f"<body>\n<h1>{html.escape(title)}</h1>\n"
            + "\n".join(sections) + "\n</body></html>\n")


def render_summary(run: RunComparison) -> str:
    rows: list[str] = []
    for journey in run.journeys:
        baseline_text: str = journey.not_compared_reason or describe_baseline(journey)
        rows.append(f"<li>{html.escape(journey.folder.name)}: {verdict_span(journey.record.verdict)}; "
                    f"{html.escape(baseline_text)}; {len(journey.change_groups)} change group(s)</li>")
    return "<h2 id=\"journeys\">Journeys</h2>\n<ul>" + "".join(rows) + "</ul>"


def describe_baseline(journey: JourneyComparison) -> str:
    assert journey.baseline_folder is not None, "a compared journey has a baseline"
    approval: dict[str, object] = read_approval(journey.baseline_folder)
    short_commit: str = str(approval["commit"])[:SHORT_COMMIT_LENGTH]
    return f"compared with the baseline approved {approval['approved_utc']} at commit {short_commit}"


def render_hard_failures(run: RunComparison) -> str:
    items: list[str] = [f"<li>{html.escape(name)}: no journey.json (the supervisor did not finish it)</li>"
                        for name in run.folders_without_record]
    for journey in run.journeys:
        record: JourneyRecord = journey.record
        # An ok journey can still carry a message (the editor did not exit after it ended).
        if record.verdict != VERDICT_OK or record.message:
            items.append(f"<li><b>{html.escape(journey.folder.name)}</b>: {verdict_span(record.verdict)}"
                         f" - {html.escape(record.message)}</li>")
        items.extend(f"<li>{html.escape(journey.folder.name)} step {step.index} ({html.escape(step.name)}): "
                     f"{verdict_span(step.verdict)} - {html.escape(step.message)}</li>"
                     for step in record.steps if step.verdict != VERDICT_OK or step.message)
    body: str = "<ul>" + "".join(items) + "</ul>" if items else "<p>None.</p>"
    return f"<h2 id=\"hard-failures\">Hard failures</h2>\n{body}"


def render_change_groups(run: RunComparison, links: MediaLinks) -> str:
    parts: list[str] = ["<h2 id=\"change-groups\">Change groups</h2>"]
    for journey in run.journeys:
        parts.append(f"<h3>{html.escape(journey.folder.name)}</h3>")
        if journey.not_compared_reason:
            parts.append(f"<p>{html.escape(journey.not_compared_reason)}.</p>")
            continue
        if journey.structural_changes:
            change_items: str = "".join(f"<li>{html.escape(change)}</li>" for change in journey.structural_changes)
            parts.append(f"<p>Steps that do not line up with the baseline (not compared):</p><ul>{change_items}</ul>")
        if not journey.change_groups:
            parts.append("<p>No step changed.</p>")
        parts.extend(render_change_group(journey, group, links) for group in journey.change_groups)
    return "\n".join(parts)


def render_change_group(journey: JourneyComparison, group: ChangeGroup, links: MediaLinks) -> str:
    """One group: its steps, and the first step's baseline, run and overlay as an example."""
    assert journey.baseline_record is not None, "only a compared journey has change groups"
    steps: dict[int, StepRecord] = {step.index: step for step in journey.record.steps}
    baseline_steps: dict[int, StepRecord] = {step.index: step for step in journey.baseline_record.steps}
    first_index: int = group.step_indices[0]
    step_list: str = "".join(f"<li>step {index}: {html.escape(steps[index].name)}</li>" for index in group.step_indices)
    figures: str = "".join([
        render_figure(links.link(baseline_steps[first_index].still_png), f"baseline, step {first_index}"),
        render_figure(links.link(steps[first_index].still_png), f"this run, step {first_index}"),
        render_figure(links.link(journey.overlays[first_index]), "changed pixels tinted"),
    ])
    return (f"<div class=\"change-group\"><p><b>{html.escape(group.region)}</b> changed the same way in "
            f"{len(group.step_indices)} step(s):</p><ul>{step_list}</ul>"
            f"<div class=\"media-row\">{figures}</div></div>")


def render_figure(link: str, caption: str) -> str:
    return f"<figure><a href=\"{link}\"><img src=\"{link}\" alt=\"{html.escape(caption)}\"></a>" \
           f"<figcaption>{html.escape(caption)}</figcaption></figure>"


def render_steps(run: RunComparison, links: MediaLinks) -> str:
    parts: list[str] = ["<h2 id=\"steps\">Every step</h2>"]
    for journey in run.journeys:
        rows: list[str] = [render_step_row(step, links) for step in journey.record.steps]
        parts.append(f"<h3>{html.escape(journey.folder.name)}</h3><div class=\"scroll\"><table>"
                     "<tr><th>Still</th><th>Step</th><th>Coverage</th><th>Verdict</th><th>Duration</th></tr>"
                     + "".join(rows) + "</table></div>")
    return "\n".join(parts)


def render_step_row(step: StepRecord, links: MediaLinks) -> str:
    if step.still_png.is_file():
        still_link: str = links.link(step.still_png)
        still_cell: str = f"<a href=\"{still_link}\"><img class=\"thumb\" src=\"{still_link}\" alt=\"still\"></a>"
    else:
        still_cell = "no still"
    if step.real_frame_png is not None and step.real_frame_png.is_file():
        still_cell += f"<a href=\"{links.link(step.real_frame_png)}\">real frame</a>"
    coverage: str = ", ".join(f"<code>{html.escape(coverage_id)}</code>" for coverage_id in step.coverage_ids)
    return (f"<tr><td>{still_cell}</td><td>{step.index}. {html.escape(step.name)}</td><td>{coverage}</td>"
            f"<td>{verdict_span(step.verdict)}</td><td>{format_seconds(step.duration_ms)}</td></tr>")


def render_videos(run: RunComparison, links: MediaLinks) -> str:
    parts: list[str] = ["<h2 id=\"videos\">Videos</h2>"]
    for journey in run.journeys:
        baseline_video: Path | None = journey.baseline_record.video if journey.baseline_record else None
        figures: str = (render_video(baseline_video, "baseline", links)
                        + render_video(journey.record.video, "this run", links))
        parts.append(f"<h3>{html.escape(journey.folder.name)}</h3><div class=\"media-row\">{figures}</div>")
    return "\n".join(parts)


def render_video(video: Path | None, caption: str, links: MediaLinks) -> str:
    if video is None or not video.is_file():
        return f"<figure><p>No video.</p><figcaption>{html.escape(caption)}</figcaption></figure>"
    return (f"<figure><video controls preload=\"metadata\" src=\"{links.link(video)}\"></video>"
            f"<figcaption>{html.escape(caption)}</figcaption></figure>")


def render_durations(run: RunComparison) -> str:
    parts: list[str] = [(f"<h2 id=\"durations\">Step durations</h2><p>Flagged: slower than the baseline by more "
                        f"than {SLOWDOWN_FLAG_PERCENT}%.</p>")]
    for journey in run.journeys:
        baseline_steps: dict[int, StepRecord] = ({step.index: step for step in journey.baseline_record.steps}
                                                 if journey.baseline_record else {})
        rows: list[str] = [render_duration_row(step, baseline_steps.get(step.index)) for step in journey.record.steps]
        parts.append(f"<h3>{html.escape(journey.folder.name)}</h3><div class=\"scroll\"><table>"
                     "<tr><th>Step</th><th>This run</th><th>Baseline</th><th>Change</th></tr>"
                     + "".join(rows) + "</table></div>")
    return "\n".join(parts)


def render_duration_row(step: StepRecord, baseline_step: StepRecord | None) -> str:
    """A step's duration against the baseline step of the same index and name, if any."""
    is_same_step: bool = baseline_step is not None and baseline_step.name == step.name
    baseline_cell: str = format_seconds(baseline_step.duration_ms) if is_same_step else ""
    change_cell: str = ""
    # A baseline time of 0 ms has no percentage to compare with.
    if is_same_step and baseline_step.duration_ms > 0:
        percent: float = slowdown_percent(step.duration_ms, baseline_step.duration_ms)
        change_text: str = f"{percent:+.0f}%"
        change_cell = (f"<span class=\"slow\">slower: {change_text}</span>" if percent > SLOWDOWN_FLAG_PERCENT
                       else change_text)
    return (f"<tr><td>{step.index}. {html.escape(step.name)}</td><td>{format_seconds(step.duration_ms)}</td>"
            f"<td>{baseline_cell}</td><td>{change_cell}</td></tr>")


def format_seconds(duration_ms: float) -> str:
    return f"{duration_ms / MS_PER_SECOND:.1f} s"


def verdict_span(verdict: str) -> str:
    return f"<span class=\"{html.escape(verdict)}\">{html.escape(verdict)}</span>"

