"""Run the read-only map viewer."""

import argparse
from pathlib import Path
import sys

from . import cli
from .cli import write as _smoke_output  # stdout, or the WinAPI handle in a windowed build
from .kernel import import_kernel_module, locate_kernel

# Packaged beside the module by packaging/tededit.spec, which also stamps it on both executables.
APP_ICON_PATH: Path = Path(__file__).resolve().parent / "ui" / "app_icon.ico"


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["mcp"]:
        from .agent.server import main as mcp_main
        return mcp_main([])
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
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication
    from .ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setWindowIcon(QIcon(str(APP_ICON_PATH)))
    window = MainWindow()
    window.show()
    # A recovered map takes the window; a path given as well is left unopened.
    if not window.offer_recovery() and args.path:
        window.open_map(args.path)
    window.apply_saved_interface()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
