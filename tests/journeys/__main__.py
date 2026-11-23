"""The journeys command line: ``py -3.12 -m tests.journeys run [--journey j01] [--repeat N]``
checks the machine, takes the machine lock, supervises each journey in a fresh editor and
then writes the report (report.py): the run prints the report's local path, then the run
folder on its last line. Exit code: 0 all journeys ok, 1 any failed,
2 environment (preflight included).

``report <run folder>`` rebuilds a run's report; ``approve <run folder>
[--journey j01] [--pass N]`` makes a run's journeys the baselines (approval.py). Both exit 2
when the argument is not a run folder under the runs root.

A run folder is %LOCALAPPDATA%\\TED-Edit\\journeys\\runs\\<UTC timestamp>\\ with one folder per
journey run: <journey id> for a single pass, <journey id>-r01, -r02, ... with --repeat, and
run.json, the commit the run started at (run_origin.py)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from .approval import (
    SHORT_COMMIT_LENGTH,
    ApprovalRefused,
    approve_pass,
    choose_pass_folder,
    default_baseline_root,
    list_run_journey_ids,
)
from .game_inputs import game_inputs_hash
from .isolation import read_owner_game_folder
from .machine_lock import (
    MachineLockHeld,
    display_kept_awake,
    held_machine_lock,
    remove_stale_own_lock,
)
from .preflight import check_preflight
from .report import (
    RunComparison,
    compare_run,
    write_report,
)
from .run_origin import RunOrigin, find_run_origin, write_run_origin
from .run_record import VERDICT_ENVIRONMENT, VERDICT_FAILED, JourneyRecord
from .runner import EXIT_ENVIRONMENT, EXIT_FAILED, EXIT_OK
from .supervisor import supervise_journey

RUNS_FOLDER_PARTS: tuple[str, ...] = ("TED-Edit", "journeys", "runs")
RUN_FOLDER_TIME_FORMAT = "%Y%m%dT%H%M%SZ"
JOURNEYS_FOLDER = Path(__file__).parent
# Journey files are j<NN>_<slug>.py; the id is the part before the first underscore.
JOURNEY_FILE_PATTERN = "j[0-9][0-9]_*.py"
REPEAT_SUFFIX_DIGITS = 2
# argparse's own exit code for a bad argument, used for a run folder argument that is not one.
EXIT_BAD_ARGUMENT = 2
LOGGER: logging.Logger = logging.getLogger(__name__)


class NotARunFolder(Exception):
    """The run folder argument does not name a run folder under the runs root."""


def list_journey_ids() -> list[str]:
    return sorted(path.stem.split("_", 1)[0] for path in JOURNEYS_FOLDER.glob(JOURNEY_FILE_PATTERN))


def runs_root() -> Path:
    return Path(os.environ["LOCALAPPDATA"]).joinpath(*RUNS_FOLDER_PARTS)


def new_run_folder() -> Path:
    return runs_root() / datetime.now(UTC).strftime(RUN_FOLDER_TIME_FORMAT)


def resolve_run_folder(argument: Path) -> Path:
    """The run folder the argument names. report and approve delete and copy inside it, so it
    must be an existing <UTC timestamp> folder directly under the runs root: ".", ".." or a
    drive root never are."""
    run_folder: Path = argument.resolve()
    try:
        datetime.strptime(run_folder.name, RUN_FOLDER_TIME_FORMAT)
    except ValueError:
        raise NotARunFolder(f"'{argument}' is not a run folder: its name must be a {RUN_FOLDER_TIME_FORMAT} "
                            "UTC timestamp") from None
    if run_folder.parent != runs_root().resolve() or not run_folder.is_dir():
        raise NotARunFolder(f"'{argument}' is not a run folder under the journeys runs folder")
    return run_folder


def journey_folder_name(journey_id: str, pass_number: int, repeat: int) -> str:
    return journey_id if repeat == 1 else f"{journey_id}-r{pass_number:0{REPEAT_SUFFIX_DIGITS}d}"


def find_game_inputs_hash() -> str:
    """The hash of the owner's game folder, or "" when none is configured: the editor then
    finds an install itself, and no hash can say which. The journeys' own mod folder is
    created empty for every run (isolation.py), so it is left out."""
    game_folder: str = read_owner_game_folder()
    return game_inputs_hash(Path(game_folder), None) if game_folder else ""


def report_preflight_failure(problems: list[str]) -> int:
    for problem in problems:
        print(f"preflight: {problem}")
    print("preflight failed: no journey ran")
    return EXIT_ENVIRONMENT


def run_journeys(journey_ids: list[str], repeat: int) -> int:
    """Check the machine, then run under the lock; the lock is taken before the run folder
    exists, so a run that cannot start leaves no folder behind."""
    stale_lock_note: str | None = remove_stale_own_lock()
    if stale_lock_note is not None:
        print(f"preflight: {stale_lock_note}")
    problems: list[str] = check_preflight()
    if problems:
        return report_preflight_failure(problems)
    try:
        with held_machine_lock(), display_kept_awake():
            run_folder, verdicts = run_journeys_under_lock(journey_ids, repeat)
    except MachineLockHeld as exc:
        return report_preflight_failure([str(exc)])
    # The report needs no machine, so it is built after the lock is released.
    try:
        report_run(run_folder)
    except Exception:
        # A broken report must not hide the run: its folder and verdicts still stand.
        LOGGER.exception("the report of run %s failed", run_folder.name)
    finally:
        print(run_folder)
    if VERDICT_FAILED in verdicts:
        return EXIT_FAILED
    return EXIT_ENVIRONMENT if VERDICT_ENVIRONMENT in verdicts else EXIT_OK


def run_journeys_under_lock(journey_ids: list[str], repeat: int) -> tuple[Path, list[str]]:
    """The run folder and each journey's verdict; prints one line per journey run."""
    run_folder: Path = new_run_folder()
    run_folder.mkdir(parents=True)
    write_run_origin(run_folder)
    inputs_hash: str = find_game_inputs_hash()
    verdicts: list[str] = []
    for pass_number in range(1, repeat + 1):
        for journey_id in journey_ids:
            folder: Path = run_folder / journey_folder_name(journey_id, pass_number, repeat)
            # The record comes back with every identity redacted, so the line is safe to print.
            record: JourneyRecord = supervise_journey(journey_id, folder, inputs_hash)
            verdicts.append(record.verdict)
            print(f"{folder.name}: {record.verdict}" + (f" - {record.message}" if record.message else ""))
    return run_folder, verdicts


def report_run(run_folder: Path) -> int:
    """Write the run's report; the last line printed is the report's local path."""
    run: RunComparison = compare_run(run_folder, default_baseline_root())
    print(write_report(run))
    return EXIT_OK


def approve_run(run_folder: Path, journey_id: str | None, pass_number: int | None) -> int:
    """Make the chosen pass of each asked journey its baseline; one line per journey."""
    journey_ids: list[str] = [journey_id] if journey_id else list_run_journey_ids(run_folder)
    if not journey_ids:
        print(f"approve: no journey recorded in {run_folder.name}", file=sys.stderr)
        return EXIT_FAILED
    origin: RunOrigin = find_run_origin(run_folder)
    exit_code: int = EXIT_OK
    for approved_id in journey_ids:
        try:
            pass_folder: Path = choose_pass_folder(run_folder, approved_id, pass_number)
        except ApprovalRefused as exc:
            print(f"approve refused: {exc}", file=sys.stderr)
            exit_code = EXIT_FAILED
            continue
        baseline_folder: Path = approve_pass(pass_folder, default_baseline_root(), origin)
        print(f"{approved_id}: approved {run_folder.name}/{pass_folder.name} at {origin.commit[:SHORT_COMMIT_LENGTH]}"
              f" ({origin.commit_source}{', dirty' if origin.is_dirty else ''}) into {baseline_folder}")
    return exit_code


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="py -3.12 -m tests.journeys", description="Scripted end-to-end journeys.")
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="run journeys and record them")
    run_parser.add_argument("--journey", choices=list_journey_ids(), help="one journey id; all journeys if left out")
    run_parser.add_argument("--repeat", type=int, default=1, help="run the journeys this many times")
    approve_parser = commands.add_parser("approve", help="make a run's journeys the approved baselines")
    approve_parser.add_argument("run_folder", type=Path)
    approve_parser.add_argument("--journey", help="one journey id; every journey in the run if left out")
    approve_parser.add_argument("--pass", dest="pass_number", type=int,
                                help="the --repeat pass to approve; the first ok pass if left out")
    report_parser = commands.add_parser("report", help="write a run's report")
    report_parser.add_argument("run_folder", type=Path)
    parsed: argparse.Namespace = parser.parse_args(arguments)
    if parsed.command == "run":
        if parsed.repeat < 1:
            parser.error("--repeat must be at least 1")
        journey_ids: list[str] = [parsed.journey] if parsed.journey else list_journey_ids()
        return run_journeys(journey_ids, parsed.repeat)
    try:
        run_folder: Path = resolve_run_folder(parsed.run_folder)
    except NotARunFolder as exc:
        print(f"{parsed.command}: {exc}", file=sys.stderr)
        return EXIT_BAD_ARGUMENT
    if parsed.command == "approve":
        return approve_run(run_folder, parsed.journey, parsed.pass_number)
    return report_run(run_folder)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
