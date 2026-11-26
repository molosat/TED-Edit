"""Report test runs that have gone on too long.

The per-test hang guard (tests/hang_guard.py) kills one test that never
returns; this catches what it cannot: a hang outside any test (collection, a
session fixture, a wrapper script's own loop) or a run that is merely far
slower than it should be. It lists every pytest process older than the limit,
skipping xdist workers (their controller is the run) and runs that carry their
own guard (tools/run_natives.py runs one native file per process under its
--timeout).

    py -3.12 tools/hang_watch.py --minutes 40            # wait; exit 1 at the first stale run
    py -3.12 tools/hang_watch.py --minutes 40 --once     # report now; exit 1 if any

Windows only: processes are read with one Get-CimInstance query."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone

QUERY = ("Get-CimInstance Win32_Process | Select-Object ProcessId, ParentProcessId, CreationDate, "
         "CommandLine | ConvertTo-Json -Compress")
# The run itself, not a shell whose command line merely contains its text:
# the executable is python, the py launcher or pytest, and pytest is the module.
EXECUTABLE = re.compile(r'^\s*"?(?:[^"]*[\\/])?(py|pythonw?[\d.]*|pytest)(?:\.exe)?"?(?:\s|$)', re.I)
MODULE = re.compile(r"\s-m\s+pytest\b")
# A native file on the command line: tools/run_natives.py starts one pytest per native
# file and kills it past its own --timeout.
GUARDED = re.compile(r"tests[\\/]test_native_\w+\.py")


@dataclass(frozen=True)
class Proc:
    pid: int
    ppid: int
    started: float  # epoch seconds
    cmd: str


def _started(value):
    """CIM dates arrive as /Date(milliseconds)/ through ConvertTo-Json."""
    match = re.search(r"\d+", str(value or ""))
    return int(match.group()) / 1000.0 if match else None


def snapshot():
    out = subprocess.run(["powershell", "-NoProfile", "-Command", QUERY],
                         capture_output=True, text=True, timeout=120, check=True).stdout
    # strict=False: command lines can hold raw control characters.
    rows = json.loads(out or "[]", strict=False)
    procs = []
    for row in rows if isinstance(rows, list) else [rows]:
        started = _started(row.get("CreationDate"))
        if started is not None:
            procs.append(Proc(int(row["ProcessId"]), int(row["ParentProcessId"] or 0), started,
                              row.get("CommandLine") or ""))
    return procs


def _is_pytest(cmd):
    match = EXECUTABLE.match(cmd)
    return bool(match) and (match.group(1).lower() == "pytest" or bool(MODULE.search(cmd)))


def _ancestors(procs, pid):
    by_pid = {proc.pid: proc for proc in procs}
    seen, current = set(), by_pid.get(pid)
    while current is not None and current.pid not in seen:
        seen.add(current.pid)
        current = by_pid.get(current.ppid)
    return seen


def stale(procs, now, minutes, own_pid=None):
    """The pytest runs older than minutes, oldest first. A run counts once:
    a py.exe launcher and the python.exe it starts share one command line, so
    only the outermost of a chain of matching processes is listed."""
    own = _ancestors(procs, own_pid) if own_pid else set()
    runs = {proc.pid: proc for proc in procs
            if _is_pytest(proc.cmd) and not GUARDED.search(proc.cmd) and proc.pid not in own}
    found = [proc for proc in runs.values()
             if proc.ppid not in runs and now - proc.started > minutes * 60]
    return sorted(found, key=lambda proc: proc.started)


def describe(proc, now):
    return f"pid {proc.pid}, running {int((now - proc.started) // 60)} min: {proc.cmd[:300]}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--minutes", type=float, default=40.0)
    parser.add_argument("--poll", type=float, default=60.0, help="seconds between checks")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    while True:
        now = datetime.now(timezone.utc).timestamp()
        found = stale(snapshot(), now, args.minutes, own_pid=os.getpid())
        if found:
            for proc in found:
                print(f"hang watch: {describe(proc, now)}", flush=True)
            return 1
        if args.once:
            print("hang watch: no stale test run", flush=True)
            return 0
        time.sleep(args.poll)


if __name__ == "__main__":
    sys.exit(main())
