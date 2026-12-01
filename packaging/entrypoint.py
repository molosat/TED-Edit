"""Absolute-import entry point for PyInstaller."""

import multiprocessing
import sys


def main():
    # The agent census's worker processes (tededit/agent/census.py) start this executable again.
    multiprocessing.freeze_support()
    if '--thumbnail-worker' in sys.argv[1:]:
        from tededit.thumbnails.worker import main as worker_main
        return worker_main()
    if '--templates-worker' in sys.argv[1:]:
        from tededit.game_templates import main as templates_main
        return templates_main()
    if '--batch-worker' in sys.argv[1:]:
        from tededit.batch_worker import main as batch_main
        return batch_main()
    from tededit.__main__ import main as gui_main
    return gui_main()

if __name__ == "__main__":
    raise SystemExit(main())
