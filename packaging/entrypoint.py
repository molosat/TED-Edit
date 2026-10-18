"""Absolute-import entry point for PyInstaller."""

import sys


def main():
    if '--thumbnail-worker' in sys.argv[1:]:
        from tededit.thumbnails.worker import main as worker_main
        return worker_main()
    from tededit.__main__ import main as gui_main
    return gui_main()

if __name__ == "__main__":
    raise SystemExit(main())
