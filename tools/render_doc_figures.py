"""Renders the docs figures (docs/diagrams/*.html) to dark and light PNGs under docs/images/,
with colours from the editor's Modern theme tokens and chart numbers measured from a separate
clone. It never edits the figure sources or the measured clone; it reads that clone's
git file list and runs pytest collection there.

    py -3.12 tools/render_doc_figures.py --repo <clone to measure> [--only NAME] [--check]

A figure names the FIGURE_DATA keys it reads in <meta name="figure-data" content="key key">;
only those keys are injected and hashed, so a code-size change leaves other figures fresh.
--check writes nothing: it lists the figures whose source, CSS, theme or data hash differs
from docs/images/figures.json and exits 1 when any does. The README screenshot tool also
uses strip_png_text_chunks.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

REPOSITORY: Path = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))  # run as a script, tools/ is sys.path[0], not the repo

from PySide6.QtCore import QEventLoop, Qt, QTimer, QUrl  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWebEngineCore import QWebEngineScript  # noqa: E402
# QtWebEngineWidgets must be imported before the QApplication exists.
from PySide6.QtWebEngineWidgets import QWebEngineView  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tededit.ui.theme.tokens import DARK, LIGHT, Palette  # noqa: E402

DIAGRAMS_DIR: Path = REPOSITORY / "docs" / "diagrams"
FIGURES_CSS: Path = DIAGRAMS_DIR / "figures.css"
IMAGES_DIR: Path = REPOSITORY / "docs" / "images"
FIGURE_HASHES_FILE_NAME = "figures.json"
PALETTES: dict[str, Palette] = {"dark": DARK, "light": LIGHT}

# GitHub's content column is 880 CSS px; the PNG is drawn at twice that for sharp text.
FIGURE_WIDTH_CSS_PX = 880
DEVICE_PIXEL_RATIO = 2
FIGURE_WIDTH_PX = FIGURE_WIDTH_CSS_PX * DEVICE_PIXEL_RATIO
INITIAL_VIEW_HEIGHT_PX = 200            # replaced by the measured page height before the grab
RESIZE_SETTLE_MS = 400                  # Chromium repaints at the new height before the grab
RENDER_TIMEOUT_MS = 30_000
READY_TITLE = "figure-fonts-ready"      # set by the page once its fonts have loaded
MAIN_WORLD_ID: int = QWebEngineScript.ScriptWorldId.MainWorld.value  # the page's own JavaScript world
# Chromium's GPU path under Qt's offscreen platform paints the background but no text.
SOFTWARE_RENDERING_FLAG = "--disable-gpu"

# A tededit/ subpackage smaller than this is counted under its group in TEDEDIT_GROUPS.
MIN_AREA_LINES = 5000
CODE_SUFFIXES: tuple[str, ...] = (".py", ".cpp", ".h", ".hlsl", ".fx")
TOP_LEVEL_AREAS: tuple[str, ...] = ("kernel", "native", "tools")
# The code-size chart's bars for tededit's top-level modules and small subpackages, by job, so no bar
# reads "other". A name missing here fails the count loudly: a new module must be given a group.
TEDEDIT_GROUPS: dict[str, tuple[str, ...]] = {
    "editor core": ("__init__", "__main__", "document", "history", "session", "changes", "model", "kernel",
                    "verify", "sidecar", "autosave", "collector", "checkpoints", "workers", "progress", "seeded",
                    "original_limits", "features", "fields"),
    "scripting and command line": ("cli", "headless", "scripting", "batch", "batch_worker", "snippets"),
    "terrain editing": ("brushes", "original_brushes", "brush_presets", "brush_outline", "shaping", "paths",
                        "masking", "protection", "erosion", "generators", "paint_rules", "raster_import",
                        "grey_images", "region_import", "slope_rule", "slot_tools", "terrain_noise", "symmetry",
                        "measure", "bounds_edit", "reference_image"),
    "map generators": ("canyon_generator", "canyon_measurements", "relief_generator", "relief_profile",
                       "relief_raster", "tier_cliffs", "tier_generator", "tier_profile", "layout_planner",
                       "district", "ramparts", "frame_builder", "forest_ground", "woodland", "sites",
                       "route_profile", "water_profile", "paint_profile", "massif_shape", "ridge_texture",
                       "landmarks", "game_templates"),
    "objects": ("placement_tools", "object_fields", "object_layers", "object_ops", "object_table",
                "object_categories", "prefabs", "palette", "palettes_builtin", "scatter", "arrange",
                "structure_facing", "footprints", "favourites", "templates", "catalogue", "space_backdrop",
                "space_guides", "space_props", "splines", "spline_groups", "blockers", "thumbnails"),
    "gameplay checks": ("lint", "gameplay", "balance", "symmetry_check", "openness", "slope_map", "drop_zones",
                        "tactical", "budget", "locomotion", "range_rings", "testgame"),
    "game files and assets": ("gamedata", "definitions", "alo", "particle_alo", "dds", "dds_write", "tga",
                              "animation_assets", "animation_events", "map_preview", "preview", "rendered_preview",
                              "user_library", "profiles"),
    "cinematics and replays": ("cinematic", "cinematic_actors", "cinematic_eval", "capture", "replay",
                               "replay_preview"),
    # "tools" here is the tededit/tools subpackage, not the top-level tools/ area.
    "view geometry and dev tools": ("terrain", "terrain_surface", "tint_drape", "camera_math", "compass",
                                    "grid_lines", "feature_preview", "raster", "overlay_shapes", "overlay_style",
                                    "tools"),
}
TEDEDIT_GROUP_BY_NAME: dict[str, str] = {name: group for group, names in TEDEDIT_GROUPS.items() for name in names}
COLLECT_TIMEOUT_SECONDS = 900
COLLECTED_COUNT_PATTERN = re.compile(r"^(\d+)(?:/\d+)? tests? collected", re.MULTILINE)
DATA_KEYS_PATTERN = re.compile(r'<meta name="figure-data" content="([^"]*)">')

PNG_SIGNATURE: bytes = b"\x89PNG\r\n\x1a\n"
PNG_LENGTH_BYTES = 4
PNG_TYPE_BYTES = 4
PNG_CRC_BYTES = 4
# Text and Exif chunks can carry paths, user names or tool versions into the public repo.
STRIPPED_CHUNK_TYPES: frozenset[bytes] = frozenset({b"tEXt", b"iTXt", b"zTXt", b"eXIf"})
OXIPNG_OPTIMISATION_LEVEL = 2          # oxipng --opt: lossless; higher levels are slower for little gain


def theme_css(variant: str) -> str:
    palette: Palette = PALETTES[variant]
    declarations: list[str] = [f"--{field.name.replace('_', '-')}:{getattr(palette, field.name)}"
                               for field in dataclasses.fields(palette)]
    return ":root{" + ";".join(declarations) + "}"


def find_git_common_dir(repo: Path) -> Path:
    listing = subprocess.run(["git", "-C", str(repo), "rev-parse", "--path-format=absolute",
                              "--git-common-dir"], check=True, capture_output=True, text=True, encoding="utf-8")
    return Path(listing.stdout.strip()).resolve()


def assert_separate_clone(repo: Path) -> None:
    # The charts describe what a reader clones, so they are measured from a clean clone of the
    # published history; this checkout and its worktrees hold files that clone does not.
    if find_git_common_dir(repo) == find_git_common_dir(REPOSITORY):
        raise ValueError(f"{repo} shares this repository's git folder; point --repo at a separate clone")


def list_tracked_files(repo: Path) -> list[str]:
    listing = subprocess.run(["git", "-C", str(repo), "ls-files", "-z"], check=True,
                             capture_output=True, text=True, encoding="utf-8")
    return [path for path in listing.stdout.split("\0") if path]


def find_code_area(relative_path: str) -> str | None:
    """The chart area a tracked file counts under, or None for tests and uncounted folders."""
    parts: tuple[str, ...] = PurePosixPath(relative_path).parts
    if "tests" in parts or not relative_path.endswith(CODE_SUFFIXES):
        return None
    if parts[0] in TOP_LEVEL_AREAS:
        return parts[0]
    if parts[0] != "tededit":
        return None
    is_in_subpackage = len(parts) > 2
    return f"tededit/{parts[1]}" if is_in_subpackage else find_tededit_group(PurePosixPath(parts[1]).stem)


def find_tededit_group(name: str) -> str:
    """The TEDEDIT_GROUPS bar for a top-level tededit module or a small subpackage, by its name."""
    group = TEDEDIT_GROUP_BY_NAME.get(name)
    if group is None:
        raise ValueError(f"tededit/{name} has no group; add it to the TEDEDIT_GROUPS entry for its job")
    return group


def count_code_lines(repo: Path) -> dict[str, int]:
    lines_per_area: dict[str, int] = {}
    for relative_path in list_tracked_files(repo):
        area = find_code_area(relative_path)
        if area is None:
            continue
        line_count = len((repo / relative_path).read_bytes().splitlines())
        lines_per_area[area] = lines_per_area.get(area, 0) + line_count
    return fold_small_subpackages(lines_per_area)


def fold_small_subpackages(lines_per_area: dict[str, int]) -> dict[str, int]:
    """A copy with each tededit/ subpackage under MIN_AREA_LINES moved into its TEDEDIT_GROUPS
    group, largest area first."""
    folded: dict[str, int] = {}
    for area, line_count in lines_per_area.items():
        is_small_subpackage = area.startswith("tededit/") and line_count < MIN_AREA_LINES
        chart_area = find_tededit_group(area.removeprefix("tededit/")) if is_small_subpackage else area
        folded[chart_area] = folded.get(chart_area, 0) + line_count
    return dict(sorted(folded.items(), key=lambda item: item[1], reverse=True))


def collect_test_count(repo: Path, pytest_arguments: list[str]) -> int:
    environment: dict[str, str] = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONPATH": str(repo),
                                   "PYTHONDONTWRITEBYTECODE": "1"}
    # no:cacheprovider keeps .pytest_cache out of the measured checkout.
    command: list[str] = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                          *pytest_arguments]
    collection = subprocess.run(command, cwd=repo, env=environment, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=COLLECT_TIMEOUT_SECONDS)
    output = collection.stdout + collection.stderr
    if collection.returncode != 0:
        raise RuntimeError(f"pytest collection failed in {repo} ({' '.join(pytest_arguments)}):\n{output}")
    count_match = COLLECTED_COUNT_PATTERN.search(output)
    if count_match is None:
        raise RuntimeError(f"pytest printed no collected count in {repo}:\n{output}")
    return int(count_match.group(1))


def count_tests(repo: Path) -> dict[str, int]:
    native_files: list[str] = sorted(path.relative_to(repo).as_posix()
                                     for path in repo.glob("tests/test_native_*.py"))
    offscreen_count = collect_test_count(repo, ["tests", "--ignore-glob=tests/test_native_*.py"])
    kernel_count = collect_test_count(repo, ["kernel/tests"])
    # With no file arguments pytest would collect every testpath, so no native files is zero tests.
    native_count = collect_test_count(repo, native_files) if native_files else 0
    return {"offscreen": offscreen_count, "kernel": kernel_count, "native": native_count}


def figure_inputs(repo: Path) -> dict[str, object]:
    return {"code_lines": count_code_lines(repo), "tests": count_tests(repo)}


def read_declared_data_keys(source: Path) -> list[str]:
    declaration = DATA_KEYS_PATTERN.search(source.read_text(encoding="utf-8"))
    return declaration.group(1).split() if declaration else []


def select_figure_data(source: Path, measured_inputs: dict[str, object]) -> dict[str, object]:
    declared_keys = read_declared_data_keys(source)
    unknown_keys = [key for key in declared_keys if key not in measured_inputs]
    if unknown_keys:
        raise ValueError(f"{source.name} declares figure-data {unknown_keys}, which are not measured")
    return {key: measured_inputs[key] for key in declared_keys}


def figure_hash(source: Path, css: Path, measured_inputs: dict[str, object]) -> str:
    figure_data = select_figure_data(source, measured_inputs)
    # Line endings are normalised: git may check the sources out with CRLF on one machine and LF on another.
    hashed_parts: list[bytes] = [source.read_bytes().replace(b"\r\n", b"\n"),
                                 css.read_bytes().replace(b"\r\n", b"\n"),
                                 *(theme_css(variant).encode("utf-8") for variant in PALETTES),
                                 json.dumps(figure_data, sort_keys=True).encode("utf-8")]
    return hashlib.sha256(b"\0".join(hashed_parts)).hexdigest()


def strip_png_text_chunks(png_path: Path) -> None:
    png_bytes: bytes = png_path.read_bytes()
    if not png_bytes.startswith(PNG_SIGNATURE):
        raise ValueError(f"{png_path} is not a PNG")
    kept_chunks: list[bytes] = [PNG_SIGNATURE]
    offset = len(PNG_SIGNATURE)
    while offset < len(png_bytes):
        data_length = int.from_bytes(png_bytes[offset:offset + PNG_LENGTH_BYTES], "big")
        type_start = offset + PNG_LENGTH_BYTES
        chunk_type = png_bytes[type_start:type_start + PNG_TYPE_BYTES]
        chunk_end = type_start + PNG_TYPE_BYTES + data_length + PNG_CRC_BYTES
        if chunk_type not in STRIPPED_CHUNK_TYPES:
            kept_chunks.append(png_bytes[offset:chunk_end])
        offset = chunk_end
    png_path.write_bytes(b"".join(kept_chunks))


def build_injection_script(variant: str, figure_data: dict[str, object]) -> str:
    """Page script run before the figure's own: FIGURE_DATA plus the theme as an adopted sheet,
    which exists before <head> is parsed, so the first layout already has the colours."""
    return ("(() => {"
            f"window.FIGURE_DATA = {json.dumps(figure_data)};"
            "const theme = new CSSStyleSheet();"
            f"theme.replaceSync({json.dumps(theme_css(variant))});"
            "document.adoptedStyleSheets = [theme];"
            "})();")


def enable_software_rendering() -> None:
    """Adds the software-rendering flag; Chromium reads it when the first page is created."""
    flags = os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "")
    if SOFTWARE_RENDERING_FLAG not in flags.split():
        os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = f"{flags} {SOFTWARE_RENDERING_FLAG}".strip()


class FigureCapture:
    """One page: load, wait for fonts, measure, resize to the content and grab.

    The page's own signals drive each step inside a local QEventLoop; nothing polls."""

    def __init__(self, source: Path, variant: str, figure_data: dict[str, object]) -> None:
        self.source = source
        self.view = QWebEngineView()
        # Both are needed for a transparent grab, so the card's rounded corners show the page behind.
        self.view.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.view.page().setBackgroundColor(Qt.GlobalColor.transparent)
        self.view.resize(FIGURE_WIDTH_PX, INITIAL_VIEW_HEIGHT_PX)
        self.view.setZoomFactor(DEVICE_PIXEL_RATIO)
        self.install_page_script(build_injection_script(variant, figure_data))
        self.loop = QEventLoop()
        self.settle_timer = QTimer()
        self.settle_timer.setSingleShot(True)
        self.timeout_timer = QTimer()
        self.timeout_timer.setSingleShot(True)
        self.image: QImage | None = None
        self.failure: str | None = None
        self.register_handlers()

    def install_page_script(self, script_source: str) -> None:
        script = QWebEngineScript()
        script.setName("figure-theme-and-data")
        script.setInjectionPoint(QWebEngineScript.InjectionPoint.DocumentCreation)
        script.setWorldId(QWebEngineScript.ScriptWorldId.MainWorld)
        script.setSourceCode(script_source)
        self.view.page().scripts().insert(script)

    def register_handlers(self) -> None:
        self.view.loadFinished.connect(self._on_view_load_finished)
        self.view.titleChanged.connect(self._on_view_title_changed)
        self.settle_timer.timeout.connect(self._on_settle_timer_timeout)
        self.timeout_timer.timeout.connect(self._on_timeout_timer_timeout)

    def capture(self) -> QImage:
        self.view.load(QUrl.fromLocalFile(str(self.source)))
        self.view.show()
        self.timeout_timer.start(RENDER_TIMEOUT_MS)
        self.loop.exec()
        self.timeout_timer.stop()
        self.view.close()
        if self.failure is not None:
            raise RuntimeError(f"{self.source.name}: {self.failure}")
        assert self.image is not None, "the capture loop ended without an image or a failure"
        return self.image

    def fail(self, reason: str) -> None:
        self.failure = reason
        self.loop.quit()

    def _on_view_load_finished(self, is_loaded: bool) -> None:
        if not is_loaded:
            self.fail("the page did not load")
            return
        self.view.page().runJavaScript(f"document.fonts.ready.then(() => {{ document.title = '{READY_TITLE}'; }});")

    def _on_view_title_changed(self, title: str) -> None:
        if title != READY_TITLE:
            return  # the figure's own <title>, set while the page parses
        # JSON text, because runJavaScript hands a JavaScript array back as an empty string.
        self.view.page().runJavaScript(
            "JSON.stringify([window.innerWidth, document.body.getBoundingClientRect().height])",
            MAIN_WORLD_ID, self._on_page_size_measured)

    def _on_page_size_measured(self, page_size_json: str) -> None:
        width_css_px, height_css_px = json.loads(page_size_json)
        if width_css_px != FIGURE_WIDTH_CSS_PX:
            self.fail(f"the page is {width_css_px} CSS px wide, not {FIGURE_WIDTH_CSS_PX}")
            return
        self.view.resize(FIGURE_WIDTH_PX, math.ceil(height_css_px * DEVICE_PIXEL_RATIO))
        self.settle_timer.start(RESIZE_SETTLE_MS)

    def _on_settle_timer_timeout(self) -> None:
        self.image = self.view.grab().toImage()
        self.loop.quit()

    def _on_timeout_timer_timeout(self) -> None:
        self.fail(f"no image after {RENDER_TIMEOUT_MS} ms")


def optimise_png(png_path: Path) -> None:
    oxipng = shutil.which("oxipng")
    if oxipng is None:
        return  # optional: main says once that it is missing
    subprocess.run([oxipng, "--quiet", "--opt", str(OXIPNG_OPTIMISATION_LEVEL), "--strip", "safe",
                    str(png_path)], check=True)


def render_figure(source: Path, variant: str, measured_inputs: dict[str, object], out_png: Path) -> None:
    assert QApplication.instance() is not None, "render_figure needs a QApplication"
    enable_software_rendering()
    image = FigureCapture(source, variant, select_figure_data(source, measured_inputs)).capture()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if not image.save(str(out_png), "PNG"):
        raise RuntimeError(f"could not write {out_png}")
    strip_png_text_chunks(out_png)
    optimise_png(out_png)


def list_figure_sources(only_name: str | None) -> list[Path]:
    sources: list[Path] = sorted(DIAGRAMS_DIR.glob("*.html"))
    if only_name is None:
        return sources
    chosen: list[Path] = [source for source in sources if source.stem == only_name]
    if not chosen:
        raise ValueError(f"no figure named {only_name!r} in {DIAGRAMS_DIR}")
    return chosen


def figure_png_paths(name: str) -> list[Path]:
    return [IMAGES_DIR / f"{name}-{variant}.png" for variant in PALETTES]


def read_recorded_hashes() -> dict[str, str]:
    hashes_file = IMAGES_DIR / FIGURE_HASHES_FILE_NAME
    if not hashes_file.exists():
        return {}
    return json.loads(hashes_file.read_text(encoding="utf-8"))


def write_recorded_hashes(current_hashes: dict[str, str]) -> None:
    """Merges the rendered figures' hashes into figures.json; other figures keep their entries."""
    recorded_hashes = {**read_recorded_hashes(), **current_hashes}
    hashes_text = json.dumps(dict(sorted(recorded_hashes.items())), indent=2) + "\n"
    (IMAGES_DIR / FIGURE_HASHES_FILE_NAME).write_text(hashes_text, encoding="utf-8")


def report_stale_figures(current_hashes: dict[str, str]) -> int:
    recorded_hashes = read_recorded_hashes()
    stale_names: list[str] = [name for name, current_hash in current_hashes.items()
                              if recorded_hashes.get(name) != current_hash
                              or not all(path.exists() for path in figure_png_paths(name))]
    source_names: set[str] = {source.stem for source in list_figure_sources(None)}
    orphan_names: list[str] = sorted(set(recorded_hashes) - source_names)
    for name in stale_names:
        print(f"stale: {name}")
    for name in orphan_names:
        print(f"orphan: {name} is in {FIGURE_HASHES_FILE_NAME} but has no source in {DIAGRAMS_DIR.name}/")
    if not stale_names and not orphan_names:
        print("every figure is up to date")
    return 1 if stale_names or orphan_names else 0


def render_figures(sources: list[Path], measured_inputs: dict[str, object]) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    # Held in a local: an unreferenced QApplication is destroyed at once.
    application = QApplication.instance() or QApplication([])  # noqa: F841
    if shutil.which("oxipng") is None:
        print("oxipng is not on PATH; the PNGs are not optimised")
    for source in sources:
        for variant, out_png in zip(PALETTES, figure_png_paths(source.stem)):
            render_figure(source, variant, measured_inputs, out_png)
            print(f"wrote {out_png.relative_to(REPOSITORY).as_posix()}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the docs figures to dark and light PNGs.")
    parser.add_argument("--repo", type=Path, required=True, help="separate clone the charts measure")
    parser.add_argument("--only", metavar="NAME", help="one figure, by its file name without .html")
    parser.add_argument("--check", action="store_true", help="list stale figures and write nothing")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    repo: Path = args.repo.resolve()
    assert_separate_clone(repo)
    sources = list_figure_sources(args.only)
    # Measuring runs pytest collection three times, so it is skipped when no chosen figure reads data.
    needs_measurements = any(read_declared_data_keys(source) for source in sources)
    measured_inputs: dict[str, object] = figure_inputs(repo) if needs_measurements else {}
    current_hashes: dict[str, str] = {source.stem: figure_hash(source, FIGURES_CSS, measured_inputs)
                                      for source in sources}
    if args.check:
        return report_stale_figures(current_hashes)
    render_figures(sources, measured_inputs)
    write_recorded_hashes(current_hashes)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
