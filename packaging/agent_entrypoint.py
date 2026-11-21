"""Absolute-import entry point for the packaged console MCP server; no GUI startup."""

from tededit.agent.server import main

if __name__ == "__main__":
    raise SystemExit(main())
