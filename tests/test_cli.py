"""The headless CLI (Phase 8 X6, M6 Decision 15): ``py -m tededit lint`` and
``preview``. They write no map, sidecar or setting, never fall back
silently, and a map file named ``lint`` still opens in the editor."""

import io
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from tededit import catalogue, cli, lint, preview
from tededit import __main__ as entry
from editing_helpers import MIRROR_OBJECTS, mirror_map, object_map

ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    return subprocess.run([sys.executable, "-m", "tededit", *map(str, args)], capture_output=True, env=env,
                          cwd=ROOT, timeout=120)


def lines(raw):
    return raw.decode("utf-8").splitlines()


def saved_object_map(folder, name="objects.ted"):
    path = Path(folder) / name
    path.write_bytes(object_map().preview_bytes)
    return path


def moved_mirror(tmp_path, **options):
    """mirror_map with the second PROP_A moved off its mirror image."""
    objects = ((11, "PROP_A", (100., 200., 0.)), (12, "PROP_A", (480., 260., 0.)), *MIRROR_OBJECTS[2:])
    return mirror_map(tmp_path, objects=objects, **options).path


def findings_of(capsys, *argv):
    code = cli.main(["lint", *map(str, argv), "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_lint_text_and_exit_codes(tmp_path, capsys, monkeypatch):
    path = mirror_map(tmp_path).path
    code = cli.main(["lint", str(path)])
    out = capsys.readouterr().out.splitlines()
    assert code == 0
    import re
    assert re.fullmatch(r"0 errors, \d+ warnings?, \d+ info", out[-1]), out[-1]
    assert any(line.startswith("info    C6   Map: Skipped") for line in out)
    outside = mirror_map(tmp_path, name="outside.ted", bounds=((200., 20.), (620., 620.))).path
    result = run_cli("lint", outside)
    assert result.returncode == 0, result.stderr
    text = lines(result.stdout)
    assert text[0].startswith("warning C1   100, 200: Object 11 lies outside the playable bounds")
    assert "1 warning," in text[-1] or "warnings," in text[-1]
    failing = lint.Finding("C2", "error", "OBSERVED", "Something is buried", (11,), (100.0, 200.0))
    monkeypatch.setattr(lint, "check_map", lambda *a, **k: (failing,))
    assert cli.main(["lint", str(path)]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "error   C2   100, 200: Something is buried" and out[-1].startswith("1 error,")


def test_lint_json_schema(tmp_path, capsys):
    folder = tmp_path / "carte é"
    folder.mkdir()
    path = mirror_map(folder, name="pré.ted", bounds=((200., 20.), (620., 620.))).path
    code, data = findings_of(capsys, path)
    assert code == 0
    assert set(data) == {"format", "map", "summary", "errors", "warnings", "info", "findings"}
    assert data["format"] == 1 and data["map"] == str(path) and "é" in data["map"]
    assert data["summary"] == f"{data['errors']} errors, {data['warnings']} warning{'s' if data['warnings'] != 1 else ''}, {data['info']} info"
    keys = {"rule", "title", "severity", "confidence", "message", "objectids", "position"}
    assert all(set(f) == keys for f in data["findings"])
    order = [(lint.SEVERITIES.index(f["severity"]), lint.RULES.index(f["rule"])) for f in data["findings"]]
    assert order == sorted(order)
    first = data["findings"][0]
    assert first["rule"] == "C1" and first["objectids"] == [11] and first["position"] == [100.0, 200.0]
    assert first["title"] == lint.TITLES["C1"]
    result = run_cli("lint", path, "--json")      # non-ASCII survives a real console pipe
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.decode("utf-8"))["map"] == str(path)


def test_lint_without_full_skips_c6_and_mirror_runs_c11(tmp_path, capsys, monkeypatch):
    path = moved_mirror(tmp_path)
    ran = []
    real_c6 = lint.CHECKS["C6"]
    monkeypatch.setitem(lint.CHECKS, "C6", lambda ctx: ran.append(True) or real_c6(ctx))
    _code, data = findings_of(capsys, path)
    c6 = [f for f in data["findings"] if f["rule"] == "C6"]
    assert len(c6) == 1 and c6[0]["severity"] == "info" and "runs only with --full" in c6[0]["message"]
    assert not any(f["rule"] == "C11" for f in data["findings"])
    _code, data = findings_of(capsys, path, "--mirror", "X")
    c11 = [f for f in data["findings"] if f["rule"] == "C11" and f["severity"] == "warning"]
    assert c11 and any(12 in f["objectids"] or 11 in f["objectids"] for f in c11)
    _code, data = findings_of(capsys, path, "--mirror", "Off")
    assert not any(f["rule"] == "C11" for f in data["findings"])
    assert ran == []                          # without --full the search never runs
    _code, data = findings_of(capsys, path, "--full")
    c6 = [f for f in data["findings"] if f["rule"] == "C6"]
    assert not any("runs only with --full" in f["message"] for f in c6)
    assert ran == [True]                      # --full runs C6 itself, not merely drops the note


def zoned_mirror(folder):
    """moved_mirror with a hint-zone leaf of at least the zone disk cache's
    minimum size (a cold open would write its decode)."""
    from tededit import features, kernel
    from test_features import fx, helper
    path = moved_mirror(folder)
    fmt = kernel.import_kernel_module("ted_format")
    zones = helper("test_ted_hint_zones")
    payload = zones.zone(zones.properties(1234, "Synthetic"),
                         cells=[(x, y, 0) for y in range(96) for x in range(96)])
    assert len(payload) >= features.ZONE_DISK_CACHE_MIN_BYTES
    tree = fmt.parse(path.read_bytes())
    tree.find_all((("c", 1),))[0].body.children.extend(fmt.parse(fx.chunk(0x10B, payload)).roots)
    path.write_bytes(tree.to_bytes(use_cache=False))
    return path


def tree_state(folder):
    return {p.relative_to(folder).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(folder.rglob("*")) if p.is_file()} if folder.exists() else {}


@pytest.mark.parametrize("command", ["lint", "preview"])
def test_the_cli_never_writes_or_prunes_the_zone_cache(tmp_path, command):
    """a cold open of a map with a large zone leaf wrote a
    zone cache entry and pruned older ones. The CLI reads the cache, never
    writes it: the whole cache folder is unchanged, as are the map's folder,
    the settings and the library."""
    from tededit import features
    folder = tmp_path / "maps"
    folder.mkdir()
    path = zoned_mirror(folder)
    assert MapDocument_zones(path)              # the leaf reads (and this open wrote nothing)
    cache = Path(os.environ["LOCALAPPDATA"]) / "TED-Edit" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for n in range(features.ZONE_DISK_CACHE_KEEP):      # a full cache: a write would prune the oldest
        old = cache / f"zones-{n:032x}-old-v{features.ZONE_DISK_CACHE_VERSION}.json"
        old.write_text("{}", encoding="utf-8")
        os.utime(old, ns=(n * 10**9, n * 10**9))
    out = tmp_path / "out" / "preview.png"
    out.parent.mkdir()
    before = tree_state(cache), tree_state(folder)
    settings = Path(os.environ["APPDATA"]).parent / "tededit.ini"
    settings_before = settings.read_bytes() if settings.exists() else None
    library = Path(os.environ["TEDEDIT_USER_LIBRARY"])
    library_before = sorted(library.rglob("*")) if library.exists() else []
    result = run_cli("lint", path) if command == "lint" else run_cli("preview", path, out, "--size", "64")
    # Exit 3 offscreen is a preview without a GL context, after the open.
    assert result.returncode in ((0, 1) if command == "lint" else (0, 3)), result.stderr
    assert (tree_state(cache), tree_state(folder)) == before
    assert (settings.read_bytes() if settings.exists() else None) == settings_before
    assert (sorted(library.rglob("*")) if library.exists() else []) == library_before


def MapDocument_zones(path):
    from tededit.document import MapDocument
    return MapDocument.open(path, persist_cache=False).zones


def test_lint_writes_nothing_and_imports_no_qt(tmp_path):
    folder = tmp_path / "maps"
    folder.mkdir()
    path = moved_mirror(folder)
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}
    settings = Path(os.environ["APPDATA"]).parent / "tededit.ini"
    settings_before = settings.read_bytes() if settings.exists() else None
    library = Path(os.environ["TEDEDIT_USER_LIBRARY"])
    library_before = sorted(library.rglob("*")) if library.exists() else []
    result = run_cli("lint", path, "--mirror", "X", "--full")
    assert result.returncode == 0, result.stderr
    after = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}
    assert after == before                   # the map untouched, no sidecar, nothing new
    assert (settings.read_bytes() if settings.exists() else None) == settings_before
    assert (sorted(library.rglob("*")) if library.exists() else []) == library_before
    code = ("import sys; from tededit import cli; cli.main(['lint', sys.argv[1]]); "
            "print('PySide6' in sys.modules)")
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    probe = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, env=env, cwd=ROOT,
                           timeout=120)
    assert lines(probe.stdout)[-1] == "False", probe.stderr


def test_lint_refusals(tmp_path, capsys, monkeypatch):
    bad = tmp_path / "bad.ted"
    bad.write_bytes(os.urandom(256))
    result = run_cli("lint", bad)
    assert result.returncode == 2 and result.stdout == b""
    assert f"Cannot open {bad}:" in result.stderr.decode("utf-8")
    path = mirror_map(tmp_path).path
    from tededit import gamedata
    monkeypatch.setattr(gamedata, "find_game_roots", lambda: [])
    assert cli.main(["lint", str(path), "--mod", str(tmp_path)]) == 2
    assert capsys.readouterr().err.strip() == "No game folder found; pass --game"
    assert cli.main(["lint", str(path), "--game", str(tmp_path / "missing")]) == 2
    assert capsys.readouterr().err.strip() == f"Game folder {tmp_path / 'missing'} does not exist"
    assert cli.main(["lint", str(path), "--mirror", "Z"]) == 2
    assert "invalid choice" in capsys.readouterr().err
    assert cli.main(["lint"]) == 2
    assert cli.main(["nonsense"]) == 2


def test_lint_unreadable_game_data_exits_2(tmp_path, capsys, monkeypatch):
    from tededit import headless
    path = mirror_map(tmp_path).path

    def broken(root, mod=None):
        raise OSError("no Data folder")
    monkeypatch.setattr(headless, "load_game", broken)
    assert cli.main(["lint", str(path), "--game", str(tmp_path)]) == 2
    err = capsys.readouterr().err.strip()
    assert err.startswith(f"Game data unavailable in {tmp_path}: ") and "no Data folder" in err


def test_map_named_lint_still_opens(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    from tededit.ui import main_window
    opened = []

    class Recorder:
        def __init__(self):
            pass

        def show(self):
            pass

        def offer_recovery(self):
            return False

        def open_map(self, path):
            opened.append(path)

        def apply_saved_interface(self):
            pass

    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(main_window, "MainWindow", Recorder)
    monkeypatch.setattr(type(app), "exec", lambda self: 0)
    assert entry.main([".\\lint"]) == 0 and opened == [".\\lint"]
    map_path = str(saved_object_map(tmp_path))
    assert entry.main([map_path]) == 0 and opened[-1] == map_path
    calls = []
    monkeypatch.setattr(cli, "main", lambda argv: calls.append(argv) or 0)
    assert entry.main(["lint", map_path]) == 0 and calls == [["lint", map_path]]
    assert entry.main(["preview", map_path, "x.png"]) == 0 and calls[-1][0] == "preview"


def test_smoke_unchanged():
    result = run_cli("--smoke")
    assert result.returncode == 0, result.stderr
    assert lines(result.stdout)[-1].startswith("kernel ok:")
    assert entry._smoke_output is cli.write


def test_write_without_stdout(monkeypatch):
    import ctypes
    written = []

    class Api:
        class GetStdHandle:
            argtypes = restype = None

            def __new__(cls, handle):
                return handle

        class WriteFile:
            argtypes = restype = None

            def __new__(cls, handle, data, size, count, overlapped):
                written.append((handle, data, size))
                return True
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **k: Api, raising=False)
    monkeypatch.setattr(sys, "stdout", None)
    cli.write("x")
    assert written == [(-11, b"x\n", 2)]
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    cli.write("é")
    assert raw.getvalue() == "é\n".encode("utf-8")


@pytest.mark.parametrize("out, size", [("x.dds", "64"), (None, "64"), ("x.png", "0")])
def test_preview_refusals(tmp_path, out, size):
    path = moved_mirror(tmp_path)
    before = sorted(p.name for p in tmp_path.iterdir())
    raw = path.read_bytes()
    target = path if out is None else tmp_path / out
    result = run_cli("preview", path, target, "--size", size)
    assert result.returncode == 2, result.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == before and path.read_bytes() == raw


def test_preview_never_falls_back_silently(tmp_path, capsys, monkeypatch):
    pytest.importorskip("PySide6")
    path = moved_mirror(tmp_path)
    out = tmp_path / "out.png"

    def no_gl(model, images, size):
        monkeypatch.setattr(preview, "gl_failure", "no context")
        return None
    monkeypatch.setattr(preview, "_render_gl", no_gl)
    assert cli.main(["preview", str(path), str(out)]) == 3
    assert "GL preview unavailable: no context; nothing was written" in capsys.readouterr().err
    assert not out.exists()


def test_preview_writes_the_gl_image(tmp_path, capsys, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtGui import QGuiApplication, QImage
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    before = set(QApplication.topLevelWidgets())
    path = moved_mirror(tmp_path)
    out = tmp_path / "out.png"
    rgba = np.random.default_rng(3).integers(0, 256, (64, 64, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    monkeypatch.setattr(preview, "_render_gl", lambda model, images, size: rgba.copy())
    assert cli.main(["preview", str(path), str(out), "--size", "64"]) == 0
    assert capsys.readouterr().out.strip() == f"Wrote {out} (64 x 64)"
    image = QImage(str(out)).convertToFormat(QImage.Format.Format_RGBA8888)
    assert (image.width(), image.height()) == (64, 64)
    pixels = np.frombuffer(image.constBits(), np.uint8).reshape(64, image.bytesPerLine())[:, :256].reshape(64, 64, 4)
    assert np.array_equal(pixels, rgba)
    assert QGuiApplication.instance() is app
    assert set(QApplication.topLevelWidgets()) == before


def test_render_preview_default_still_falls_back(tmp_path, monkeypatch):
    from tededit.document import MapDocument
    doc = MapDocument.open(moved_mirror(tmp_path))
    monkeypatch.setattr(preview, "_render_gl", lambda model, images, size: None)
    image = preview.render_preview(doc, size=16)
    assert image.shape == (16, 16, 4)
    with pytest.raises(preview.PreviewUnavailable):
        preview.render_preview(doc, size=16, require_gl=True)
    with pytest.raises(ValueError):
        preview.render_preview(object_map("space"), size=16, require_gl=True)


def test_render_gl_records_its_reason(monkeypatch):
    pytest.importorskip("PySide6")
    from tededit.ui import terrain3d

    def broken(model, images, size):
        raise RuntimeError("context lost")
    monkeypatch.setattr(terrain3d, "render_gl_preview", broken)
    assert preview._render_gl(None, {}, 8) is None and preview.gl_failure == "context lost"
    monkeypatch.setattr(terrain3d, "render_gl_preview", lambda model, images, size: None)
    assert preview._render_gl(None, {}, 8) is None and preview.gl_failure == "no desktop OpenGL 3.3 context"


def test_build_xml_catalogue_moved():
    pytest.importorskip("PySide6")
    from tededit.ui import background
    assert background.build_xml_catalogue is catalogue.build_xml_catalogue
    code = ("import sys; import tededit.catalogue, tededit.headless, tededit.cli; "
            "print('PySide6' in sys.modules)")
    probe = subprocess.run([sys.executable, "-c", code], capture_output=True, cwd=ROOT, timeout=60,
                           env=dict(os.environ, PYTHONPATH=str(ROOT)))
    assert lines(probe.stdout)[-1] == "False", probe.stderr


def test_headless_hooks_match_the_window(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from types import SimpleNamespace
    from tededit import headless, kernel, placement_tools, templates
    from tededit.document import MapDocument
    from tededit.ui.main_window import MainWindow
    crc = kernel.import_kernel_module("crc").eaw_crc32
    xml = SimpleNamespace(definitions={"PROP_A": None, "PROP_B": None})
    game = headless.Game(SimpleNamespace(root=tmp_path), {crc("PROP_A"): "PROP_A"}, xml)
    calls = []

    def footprint(data, catalogue, names, type_crc):
        calls.append(type_crc)
        if names.get(type_crc) == "PROP_A":
            return 40.0, 60.0, 0.0, 0.0
        return placement_tools.UNRESOLVED if type_crc == crc("PROP_C") else None
    monkeypatch.setattr(placement_tools, "obstacle_footprint", footprint)
    monkeypatch.setattr(placement_tools, "shield_occupation", lambda catalogue, names, t: None)
    offset = lambda catalogue, name: 4.0 if name == "PROP_A" else None  # noqa: E731
    from tededit.ui import main_window
    monkeypatch.setattr(templates, "layer_z_adjust", offset)
    monkeypatch.setattr(main_window, "layer_z_adjust", offset)
    path = mirror_map(tmp_path).path
    headless_doc = MapDocument.open(path)
    headless.attach_game(headless_doc, game)
    window = SimpleNamespace(game_data=game.data, template_provider=SimpleNamespace(xml=xml))
    window._catalogue_names = lambda catalogue: MainWindow._catalogue_names(window, catalogue)
    window_doc = MapDocument.open(path)
    window_doc.obstacle_footprint = lambda t: MainWindow._obstacle_footprint(window, t)
    window_doc.layer_z_adjust = lambda t: MainWindow._layer_z_adjust(window, t)
    assert headless_doc.obstacle_cells() == window_doc.obstacle_cells()
    assert headless_doc.obstacle_cells() and headless_doc.obstacle_footprint(crc("PROP_A")) == (40.0, 60.0, 0.0, 0.0)
    assert headless_doc.layer_z_adjust(crc("PROP_A")) == window_doc.layer_z_adjust(crc("PROP_A")) == 4.0
    count = len(calls)
    headless_doc.obstacle_footprint(crc("PROP_A"))
    assert len(calls) == count                # cached per type
    # A footprint that failed to resolve stays failed in both, and an edit
    # that consults it refuses.
    for doc in (headless_doc, window_doc):
        assert placement_tools.is_unresolved(doc.obstacle_footprint(crc("PROP_C")))
        with pytest.raises(kernel.WriteRefusal):
            doc.known_footprint(crc("PROP_C"))


def test_provider_without_a_game(tmp_path):
    from tededit import headless
    from tededit.document import MapDocument
    doc = MapDocument.open(mirror_map(tmp_path).path)
    provider = headless.provider_for(doc, None)
    assert provider.xml is None and provider.names == {} and provider.document is doc


def test_console_script_declared():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["scripts"]["tededit-cli"] == "tededit.cli:main"
    assert data["project"]["gui-scripts"] == {"tededit": "tededit.__main__:main"}


def test_symmetric_map_without_game_data_has_no_c11_object_warning(tmp_path, capsys):
    """Review I2: the mirrored Team_00/Team_01 markers have no names without
    game data; C11 reports them as not compared, never as unmatched."""
    path = mirror_map(tmp_path).path
    code, data = findings_of(capsys, path, "--mirror", "X")
    assert code == 0
    c11 = [f for f in data["findings"] if f["rule"] == "C11"]
    assert not [f for f in c11 if f["severity"] == "warning" and f["objectids"]]
    assert [f["severity"] for f in c11 if "were not compared" in f["message"]] == ["info"]


def test_a_crashing_rule_or_error_never_exits_clean(tmp_path, capsys, monkeypatch):
    """Review M3: a rule that failed to run exits 2 (the map was not fully
    checked); an unexpected error exits 2 with a message, never Python's 1."""
    from tededit import headless
    path = mirror_map(tmp_path).path

    def broken(ctx):
        raise RuntimeError("rule broke")
    monkeypatch.setitem(lint.CHECKS, "C1", broken)
    assert cli.main(["lint", str(path)]) == 2
    captured = capsys.readouterr()
    assert "Skipped: the rule failed" in captured.out
    assert captured.err.strip() == "C1 failed to run; the map was not fully checked"
    monkeypatch.undo()

    def explode(document, game):
        raise RuntimeError("provider broke")
    monkeypatch.setattr(headless, "provider_for", explode)
    assert cli.main(["lint", str(path)]) == 2
    assert "tededit lint failed:" in capsys.readouterr().err


def test_detected_game_is_named(tmp_path, capsys, monkeypatch):
    """Review M4: --mod without --game names the game folder it detected."""
    from tededit import gamedata, headless
    path = mirror_map(tmp_path).path
    monkeypatch.setattr(gamedata, "find_game_roots", lambda: [tmp_path])

    def unreadable(root, mod=None):
        raise OSError("no Data folder")
    monkeypatch.setattr(headless, "load_game", unreadable)
    assert cli.main(["lint", str(path), "--mod", str(tmp_path)]) == 2
    err = capsys.readouterr().err.splitlines()
    assert err[0] == f"Using the game folder {tmp_path} (pass --game to choose another)"
    assert err[1].startswith(f"Game data unavailable in {tmp_path}")


def test_unreadable_object_list_never_exits_clean(tmp_path, capsys):
    """Adversarial 1: a map whose object list is unreadable was not fully
    checked: exit 2 with the reason, never 0."""
    from test_document_save import fx
    path = tmp_path / "bad_objects.ted"
    path.write_bytes(fx.land_map(fx.chunk(0x44C, b"bad"), grid=fx.height_grid(16, 16)))
    assert cli.main(["lint", str(path), "--mirror", "X"]) == 2
    err = capsys.readouterr().err
    assert "the object list is unreadable" in err and "not fully checked" in err


def test_preview_never_writes_onto_the_map(tmp_path, capsys, monkeypatch):
    """Adversarial 3: a hard link to the map, or a data stream on it, is the
    map itself: exit 2 and the map's bytes unchanged."""
    path = moved_mirror(tmp_path)
    raw = path.read_bytes()
    monkeypatch.setattr(preview, "render_preview",
                        lambda *a, **k: np.zeros((8, 8, 4), np.uint8))
    link = tmp_path / "link.png"
    os.link(path, link)
    assert cli.main(["preview", str(path), str(link), "--size", "8"]) == 2
    assert "is the map itself" in capsys.readouterr().err
    assert cli.main(["preview", str(path), str(path) + ":x.png", "--size", "8"]) == 2
    assert "data stream" in capsys.readouterr().err
    assert path.read_bytes() == raw


def test_preview_size_is_capped(tmp_path, capsys):
    """Adversarial 7: an absurd --size is a usage error, not "GL unavailable"."""
    path = moved_mirror(tmp_path)
    assert cli.main(["preview", str(path), str(tmp_path / "x.png"), "--size", str(cli.MAX_SIZE + 1)]) == 2
    assert f"--size must be at most {cli.MAX_SIZE}" in capsys.readouterr().err
    assert not (tmp_path / "x.png").exists()


def _fx():
    from test_document_save import fx
    return fx


def test_unreadable_map_inputs_never_exit_clean(tmp_path, capsys):
    """a land map whose passability grid is malformed
    was not fully checked: exit 2 with the reason, with and without --full;
    a feature the map legitimately lacks (no bounds, no AI zones) is a
    plain skip and exits 0."""
    fx = _fx()
    bad = tmp_path / "bad_passability.ted"
    bad.write_bytes(fx.land_map(grid=fx.height_grid(16, 16), extra_terrain=fx.passability_chunk([1, 1, 1])))
    for extra in ((), ("--full",)):
        assert cli.main(["lint", str(bad), *extra]) == 2, extra
        err = capsys.readouterr().err
        assert "the passability grid is unreadable" in err and "not fully checked" in err, extra
    plain = tmp_path / "plain.ted"
    plain.write_bytes(fx.land_map(grid=fx.height_grid(16, 16), extra_terrain=fx.passability_chunk([1] * 256)))
    for extra in ((), ("--full",)):
        assert cli.main(["lint", str(plain), *extra]) == 0, (extra, capsys.readouterr())
        capsys.readouterr()


def test_rules_mark_unreadable_inputs_not_absent_ones(tmp_path, monkeypatch):
    """The one mechanism: a rule reports an input it could not read with
    ``unreadable``; an intentional skip or an absent feature does not."""
    doc = mirror_map(tmp_path)
    findings = {f.rule: f for f in lint.check_map(doc, None, rules=("C1", "C6", "C7", "C10"))}
    assert not any(f.unreadable for f in findings.values())
    monkeypatch.setitem(doc.errors, "passability", "payload is 12 bytes")
    monkeypatch.setattr(type(doc), "playable_bounds", lambda self: (_ for _ in ()).throw(ValueError("c:103")))
    findings = {f.rule: f for f in lint.check_map(doc, None, rules=("C1", "C6", "C8", "C10"))}
    assert findings["C1"].unreadable and "playable bounds are unreadable" in findings["C1"].message
    assert findings["C6"].unreadable and findings["C8"].unreadable
    assert not findings["C10"].unreadable


def test_unreadable_space_frame_never_exits_clean(tmp_path, capsys):
    """a space map whose world size is zero, or whose
    outer bounds contradict its dimensions, was not fully checked: exit 2,
    with and without --full; a sound space map exits 0."""
    fx = _fx()
    maps = {"zero_width": fx.space_map(dims=(0.0, 10000.0)),
            "contradictory": fx.space_map(bounds=fx.space_bounds(outer=(3000.0, 5000.0))),
            "good": fx.space_map()}
    for name, raw in maps.items():
        path = tmp_path / f"{name}.ted"
        path.write_bytes(raw)
        for extra in ((), ("--full",)):
            expected = 0 if name == "good" else 2
            assert cli.main(["lint", str(path), *extra]) == expected, (name, extra)
            err = capsys.readouterr().err
            if expected:
                assert "the map's frame" in err and "not fully checked" in err, (name, extra, err)


def test_unsupported_header_kind_never_exits_clean(tmp_path, capsys):
    """a header kind the loader does not support (99)
    is an unreadable frame, recorded centrally: lint exits 2 with and
    without --full (and with a mirror), and no rule calls it a space map."""
    fx = _fx()
    maps = {"land99": fx.land_map(kind=99, grid=fx.height_grid(16, 16),
                                  extra_terrain=fx.passability_chunk([1] * 256)),
            "space99": fx.space_map(kind=99)}
    for name, raw in maps.items():
        path = tmp_path / f"{name}.ted"
        path.write_bytes(raw)
        for extra in ((), ("--full",), ("--mirror", "X")):
            assert cli.main(["lint", str(path), *extra]) == 2, (name, extra)
            captured = capsys.readouterr()
            assert "the map's frame" in captured.err and "unsupported" in captured.err, (name, extra)
            assert "space map" not in captured.out.lower(), (name, extra, captured.out)
