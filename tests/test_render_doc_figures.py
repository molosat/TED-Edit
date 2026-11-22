"""Tests for tools/render_doc_figures.py: theme injection, the private-checkout
guard, the code and test counts, the render itself and the stale check.
The whole module skips without QtWebEngine, which the tool imports at load."""

import json
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("PySide6.QtWebEngineWidgets", reason="QtWebEngine is not installed")

from PySide6.QtWidgets import QApplication  # noqa: E402

from tools import render_doc_figures  # noqa: E402
from tools.render_doc_figures import PNG_CRC_BYTES, PNG_LENGTH_BYTES, PNG_SIGNATURE, PNG_TYPE_BYTES  # noqa: E402

REPOSITORY: Path = Path(__file__).resolve().parents[1]
BIG_PICTURE_SOURCE: Path = REPOSITORY / "docs" / "diagrams" / "big-picture.html"
FIGURE_WIDTH_PX = 1760
MIN_DISTINCT_COLOURS = 8
COLOUR_SAMPLE_STEP_PX = 4               # every fourth pixel each way is enough to count colours
FAKE_FIGURE_INPUTS: dict[str, object] = {"code_lines": {"kernel": 3}, "tests": {"offscreen": 1}}


@pytest.fixture
def app() -> QApplication:
    return QApplication.instance() or QApplication([])


def make_git_repo(root: Path, files: dict[str, str]) -> Path:
    for relative_path, text in files.items():
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    return root


def read_png_chunk_types(png_path: Path) -> list[str]:
    png_bytes: bytes = png_path.read_bytes()
    assert png_bytes.startswith(PNG_SIGNATURE)
    chunk_types: list[str] = []
    offset = len(PNG_SIGNATURE)
    while offset < len(png_bytes):
        data_length = int.from_bytes(png_bytes[offset:offset + PNG_LENGTH_BYTES], "big")
        type_start = offset + PNG_LENGTH_BYTES
        chunk_types.append(png_bytes[type_start:type_start + PNG_TYPE_BYTES].decode("ascii"))
        offset = type_start + PNG_TYPE_BYTES + data_length + PNG_CRC_BYTES
    return chunk_types


def point_check_at(images_dir: Path, recorded_hashes: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    images_dir.mkdir()
    (images_dir / "figures.json").write_text(json.dumps(recorded_hashes), encoding="utf-8")
    monkeypatch.setattr(render_doc_figures, "IMAGES_DIR", images_dir)
    monkeypatch.setattr(render_doc_figures, "figure_inputs", lambda repo: FAKE_FIGURE_INPUTS)


def test_theme_css_uses_editor_tokens() -> None:
    assert "--window:#16191d" in render_doc_figures.theme_css("dark")
    assert "--accent:#1f6fc5" in render_doc_figures.theme_css("light")
    assert "--surface-raised:" in render_doc_figures.theme_css("dark")


def test_refuses_this_repository(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="separate clone"):
        render_doc_figures.assert_separate_clone(render_doc_figures.REPOSITORY)
    render_doc_figures.assert_separate_clone(make_git_repo(tmp_path, {"a.py": "a = 1\n"}))


def test_count_code_lines_groups_areas(tmp_path: Path) -> None:
    large_module = "x = 1\n" * render_doc_figures.MIN_AREA_LINES
    repo = make_git_repo(tmp_path, {"kernel/a.py": "a = 1\nb = 2\nc = 3\n",
                                    "tededit/ui/x.py": large_module,
                                    "tededit/document.py": "a = 1\nb = 2\n",
                                    "tededit/thumbnails/cache.py": "a = 1\n",
                                    "tededit/scatter.py": "a = 1\nb = 2\n",
                                    "tests/test_a.py": "def test_a():\n    pass\n"})

    code_lines = render_doc_figures.count_code_lines(repo)

    expected = {"kernel": 3, "tededit/ui": render_doc_figures.MIN_AREA_LINES, "editor core": 2, "objects": 3}
    assert code_lines == expected


def test_count_code_lines_refuses_ungrouped_module(tmp_path: Path) -> None:
    repo = make_git_repo(tmp_path, {"tededit/new_system.py": "a = 1\n"})

    with pytest.raises(ValueError, match="new_system"):
        render_doc_figures.count_code_lines(repo)


def test_count_tests_raises_on_collection_error(tmp_path: Path) -> None:
    repo = make_git_repo(tmp_path, {"tests/test_bad.py": "import does_not_exist\n"})

    with pytest.raises(RuntimeError, match="does_not_exist"):
        render_doc_figures.count_tests(repo)


def test_render_is_not_blank(app: QApplication, tmp_path: Path) -> None:
    from PySide6.QtGui import QImage
    out_png = tmp_path / "big-picture-dark.png"

    render_doc_figures.render_figure(BIG_PICTURE_SOURCE, "dark", FAKE_FIGURE_INPUTS, out_png)

    image = QImage(str(out_png))
    assert image.width() == FIGURE_WIDTH_PX
    distinct_colours: set[int] = {image.pixel(x, y)
                                  for x in range(0, image.width(), COLOUR_SAMPLE_STEP_PX)
                                  for y in range(0, image.height(), COLOUR_SAMPLE_STEP_PX)}
    assert len(distinct_colours) > MIN_DISTINCT_COLOURS


def test_png_has_no_text_chunks(app: QApplication, tmp_path: Path) -> None:
    out_png = tmp_path / "big-picture-dark.png"

    render_doc_figures.render_figure(BIG_PICTURE_SOURCE, "dark", FAKE_FIGURE_INPUTS, out_png)

    chunk_types = read_png_chunk_types(out_png)
    assert "IHDR" in chunk_types
    assert not {"tEXt", "iTXt", "zTXt", "eXIf"} & set(chunk_types)


def test_check_reports_stale_figure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                    capsys: pytest.CaptureFixture[str]) -> None:
    images_dir = tmp_path / "images"
    point_check_at(images_dir, {"big-picture": "0" * 64}, monkeypatch)

    clone = make_git_repo(tmp_path / "clone", {"a.py": "a = 1\n"})
    exit_code = render_doc_figures.main(["--repo", str(clone), "--check"])

    assert exit_code == 1
    assert "big-picture" in capsys.readouterr().out
    assert sorted(path.name for path in images_dir.iterdir()) == ["figures.json"]


def test_check_reports_orphan_figure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                     capsys: pytest.CaptureFixture[str]) -> None:
    point_check_at(tmp_path / "images", {"removed-figure": "0" * 64}, monkeypatch)

    clone = make_git_repo(tmp_path / "clone", {"a.py": "a = 1\n"})
    exit_code = render_doc_figures.main(["--repo", str(clone), "--check"])

    assert exit_code == 1
    assert "orphan: removed-figure" in capsys.readouterr().out
