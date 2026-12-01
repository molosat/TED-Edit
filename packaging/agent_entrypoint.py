"""Absolute-import entry point for the packaged console MCP server; no GUI startup."""

import multiprocessing

from tededit.agent.server import main

if __name__ == "__main__":
    # The agent census's worker processes (tededit/agent/census.py) start this executable again.
    multiprocessing.freeze_support()
    raise SystemExit(main())
