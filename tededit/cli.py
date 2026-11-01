"""The headless command line (Phase 8 X6, M6 Decision 15):

    py -m tededit lint MAP [--mod DIR] [--game DIR] [--mirror MODE] [--full] [--json]
    py -m tededit preview MAP OUT.png [--size N] [--mod DIR] [--game DIR]

``lint`` runs Check map and imports no Qt; ``preview`` renders the GL lobby
preview and refuses (exit 3) rather than writing the software image. Neither
writes the map, its sidecar or the settings. Exit codes: 0 clean (warnings
allowed), 1 error findings, 2 usage or an unreadable map or game data, 3 no
GL preview. Game data loads only with ``--mod`` or ``--game``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

COMMANDS = ("lint", "preview")
OK, FINDINGS, USAGE, NO_GL = 0, 1, 2, 3
RULE_FAILED = "Skipped: the rule failed"
MAX_SIZE = 16384                 # the preview's largest edge (a larger one is a usage mistake, not "no GL")
SKIPPED_C6 = "Skipped: the balance path search runs only with --full"
JSON_FORMAT = 1


class _Usage(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    """argparse that reports a usage error to the caller (exit 2 through
    main) instead of exiting from inside the parser."""

    def error(self, message):
        raise _Usage(f"{self.prog}: {message}")


def _emit(text, stream, handle):
    data = (text + "\n").encode("utf-8")
    if stream is not None:
        buffer = getattr(stream, "buffer", None)
        if buffer is not None:
            stream.flush()
            buffer.write(data)
            buffer.flush()
        else:
            stream.write(text + "\n")
            stream.flush()
        return
    if sys.platform == "win32":
        # Windowed PyInstaller applications have no Python stdout. An
        # inherited Windows pipe still lets a subprocess caller capture it.
        import ctypes
        from ctypes import wintypes

        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.GetStdHandle.argtypes = [wintypes.DWORD]
        api.GetStdHandle.restype = wintypes.HANDLE
        api.WriteFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p,
                                 wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        api.WriteFile.restype = wintypes.BOOL
        written = wintypes.DWORD()
        api.WriteFile(api.GetStdHandle(handle), data, len(data), ctypes.byref(written), None)


def write(text: str) -> None:
    """One line of UTF-8 on stdout, whatever the console's code page."""
    _emit(text, sys.stdout, -11)


def error(text: str) -> None:
    """One line of UTF-8 on stderr."""
    _emit(text, sys.stderr, -12)


def _parser():
    from . import symmetry
    parser = _Parser(prog="tededit", description="Check or preview an EaW/FoC .ted map without the editor")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    lint = commands.add_parser("lint", help="Run Check map and print its findings")
    lint.add_argument("map", help="The .ted map")
    lint.add_argument("--mod", help="Mod folder (contains Data); loads the game data")
    lint.add_argument("--game", help="Game folder; loads the game data")
    lint.add_argument("--mirror", default="Off", choices=symmetry.MODES, help="Mirror mode for C11 (default Off)")
    lint.add_argument("--full", action="store_true", help="Also run C6, the balance path search")
    lint.add_argument("--json", action="store_true", help="Print the findings as JSON")
    preview = commands.add_parser("preview", help="Render the GL lobby preview to a PNG")
    preview.add_argument("map", help="The .ted map")
    preview.add_argument("out", help="The PNG to write")
    preview.add_argument("--size", type=int, default=512, help="Edge length in pixels (default 512)")
    preview.add_argument("--mod", help="Mod folder (contains Data); its textures are used")
    preview.add_argument("--game", help="Game folder; its textures are used")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        args = _parser().parse_args(argv)
    except _Usage as exc:
        error(str(exc))
        return USAGE
    except SystemExit as exc:          # --help printed its text
        return exc.code if isinstance(exc.code, int) else OK
    try:
        return _lint(args) if args.command == "lint" else _preview(args)
    except _Usage as exc:
        error(str(exc))
        return USAGE
    except Exception as exc:          # never Python's exit 1, which means "error findings"
        from . import kernel
        error(f"tededit {args.command} failed: {kernel.error_message(exc)}")
        return USAGE


def _open(path):
    from . import kernel
    from .document import MapDocument
    try:
        # The CLI writes nothing: the open reads the zone disk cache but
        # never writes or prunes it.
        return MapDocument.open(path, persist_cache=False)
    except Exception as exc:
        raise _Usage(f"Cannot open {path}: {kernel.error_message(exc)}") from None


def _game(args):
    """The game data ``--mod``/``--game`` ask for, None without either."""
    if not args.mod and not args.game:
        return None
    from . import headless, kernel
    from .gamedata import find_game_roots
    for label, folder in (("Mod", args.mod), ("Game", args.game)):
        if folder and not Path(folder).is_dir():
            raise _Usage(f"{label} folder {folder} does not exist")
    root = args.game or next(iter(find_game_roots()), None)
    if root is None:
        raise _Usage("No game folder found; pass --game")
    if not args.game:
        error(f"Using the game folder {root} (pass --game to choose another)")
    try:
        return headless.load_game(root, args.mod)
    except Exception as exc:
        raise _Usage(f"Game data unavailable in {root}: {kernel.error_message(exc)}") from None


def _lint(args):
    from . import headless, lint, tactical
    document = _open(args.map)
    game = _game(args)
    if game is not None:
        headless.attach_game(document, game)
    provider = headless.provider_for(document, game)
    rules = lint.RULES if args.full else tuple(rule for rule in lint.RULES if rule != "C6")
    findings = list(lint.check_map(document, provider, mod_root=Path(args.mod) if args.mod else None,
                                   rules=rules, mirror=args.mirror,
                                   tactical_table=tactical.table(None if game is None else game.data,
                                                                 document.kind == "space")))
    if not args.full:
        findings.append(lint.Finding("C6", "info", lint.CONFIDENCE["C6"], SKIPPED_C6))
    findings.sort(key=lint.sort_key)
    summary = lint.summary(findings)
    counts = {severity: sum(1 for f in findings if f.severity == severity) for severity in lint.SEVERITIES}
    if args.json:
        write(json.dumps({
            "format": JSON_FORMAT, "map": str(args.map), "summary": summary,
            "errors": counts["error"], "warnings": counts["warning"], "info": counts["info"],
            "findings": [{"rule": f.rule, "title": lint.TITLES[f.rule], "severity": f.severity,
                          "confidence": f.confidence, "message": f.message, "objectids": list(f.objectids),
                          "position": None if f.position is None else [float(v) for v in f.position]}
                         for f in findings]}, ensure_ascii=False, sort_keys=True, indent=2))
    else:
        for f in findings:
            write(f"{f.severity:<7} {f.rule:<4} {f.place}: {f.message}")
        write(summary)
    failed = [f.rule for f in findings if f.message.startswith(RULE_FAILED)]
    if failed:
        # A rule that crashed did not check the map: never a clean exit.
        error(f"{', '.join(failed)} failed to run; the map was not fully checked")
        return USAGE
    unreadable = [f"{f.rule}: {f.message.removeprefix('Skipped: ')}" for f in findings if f.unreadable]
    if unreadable:
        # A rule that could not read the map's own input did not check it.
        error(f"{'; '.join(unreadable)}; the map was not fully checked")
        return USAGE
    return FINDINGS if counts["error"] else OK


def _preview(args):
    import numpy as np
    from . import preview
    out, source = Path(args.out), Path(args.map)
    if out.suffix.lower() != ".png":
        raise _Usage(f"{out} is not a .png file")
    if args.size < 1:
        raise _Usage("--size must be at least 1")
    if args.size > MAX_SIZE:
        raise _Usage(f"--size must be at most {MAX_SIZE}")
    if ":" in out.name:
        raise _Usage(f"{out} names a data stream, not a file")
    if out.resolve() == source.resolve() or (out.exists() and source.exists() and out.samefile(source)):
        raise _Usage(f"{out} is the map itself")
    document = _open(args.map)
    game = _game(args)
    from PySide6.QtGui import QGuiApplication, QImage
    # Held for the render; no widgets, so never a QApplication.
    app = QGuiApplication.instance() or QGuiApplication([sys.argv[0]])  # noqa: F841
    try:
        rgba = preview.render_preview(document, game.data if game is not None else None, args.size,
                                      require_gl=True)
    except preview.PreviewUnavailable as exc:
        error(f"GL preview unavailable: {exc}; nothing was written")
        return NO_GL
    except ValueError as exc:
        raise _Usage(str(exc)) from None
    rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
    height, width = rgba.shape[:2]
    image = QImage(rgba.data, width, height, 4 * width, QImage.Format.Format_RGBA8888)
    if not image.save(str(out), "PNG"):
        raise _Usage(f"Could not write {out}")
    write(f"Wrote {out} ({width} x {height})")
    return OK
