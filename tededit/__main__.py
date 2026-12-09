"""Run the read-only map viewer."""

import argparse
import logging
from pathlib import Path
import sys

from . import cli
from .cli import write as _smoke_output  # stdout, or the WinAPI handle in a windowed build
from .kernel import import_kernel_module, locate_kernel

# Packaged beside the module by packaging/tededit.spec, which also stamps it on both executables.
APP_ICON_PATH: Path = Path(__file__).resolve().parent / "ui" / "app_icon.ico"

_LOG: logging.Logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["mcp"]:
        from .agent.server import main as mcp_main
        return mcp_main()
    if argv and argv[0] in cli.COMMANDS:
        # The headless commands (M6). A map file named "lint" opens as .\lint.
        return cli.main(argv)
    parser = argparse.ArgumentParser(description="View an EaW/FoC .ted map")
    parser.add_argument("path", nargs="?", help="Map to open")
    parser.add_argument("--smoke", action="store_true", help="Check bundled kernel imports and exit")
    args = parser.parse_args(argv)
    if args.smoke:
        for name in ("ted_format", "ted_edit", "ted_populate", "ted_templates"):
            import_kernel_module(name)
        _smoke_output(f"kernel ok: {locate_kernel()}")
        return 0
    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication
    from . import app_log
    from .ui import crash_report, renderer_crash_guard, startup_guard
    from .ui.main_window import MainWindow, editor_settings

    # Before this run's log starts, so this run's own lock is never mistaken for a crash.
    crashed_logs: list[Path] = app_log.find_crashed_session_logs()
    log_failure: str = ""
    try:
        app_log.start_session_log()
    except OSError as error:
        # TED-Edit still runs without a log; the dialog tells the user why there is nothing to send.
        log_failure = f"TED-Edit cannot write its log to {app_log.log_directory()}: {error}"
    # One report is enough to act on; older crashed sessions stay in the logs folder.
    report_path: Path | None = crash_report.write_crash_report(crashed_logs[-1]) if crashed_logs else None
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setWindowIcon(QIcon(str(APP_ICON_PATH)))
    settings = editor_settings()
    _LOG.info("Saved renderer %s, interface %s",
              settings.value(renderer_crash_guard.RENDERER_KEY, renderer_crash_guard.DEFAULT_RENDERER),
              settings.value("interface", "modern"))
    # The startup guard runs first: a reset renderer choice makes the Direct3D 9 fallback moot.
    startup_notice: str = startup_guard.reset_after_failed_start(settings)
    renderer_notice: str = renderer_crash_guard.fall_back_if_direct3d9_crashed(settings)
    notices: list[str] = [notice for notice in (log_failure, startup_notice, renderer_notice) if notice]
    for notice in notices:
        _LOG.warning("%s", notice)
    startup_guard.hold_startup_lock()
    window = MainWindow()
    window.show()
    QTimer.singleShot(startup_guard.STARTUP_SETTLED_MS, startup_guard.release_startup_lock)
    crash_report.show_recovery_dialog(window, report_path, notices)
    # A recovered map takes the window; a path given as well is left unopened.
    if not window.offer_recovery() and args.path:
        window.open_map(args.path)
    window.apply_saved_interface()
    exit_code: int = app.exec()
    startup_guard.release_startup_lock()
    renderer_crash_guard.release_direct3d9_lock()
    app_log.end_session_log()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
