"""Run the read-only map viewer."""

import argparse
import sys

from PySide6.QtWidgets import QApplication

from .ui.main_window import MainWindow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="View an EaW/FoC .ted map")
    parser.add_argument("path", nargs="?", help="Map to open")
    args = parser.parse_args(argv)
    app = QApplication.instance() or QApplication([sys.argv[0]])
    window = MainWindow()
    window.show()
    if args.path:
        window.open_map(args.path)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
