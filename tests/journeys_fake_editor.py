"""A stand-in for the journey runner in the supervisor's tests (test_journeys_supervisor.py):
it does the runner's handshake, writes journey.json as the runner would, then ends the way it
is told to. It opens no window and runs no step.

Run as ``python tests/journeys_fake_editor.py <journey folder> <ending> [visible text]``."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Run as a script, it has only its own folder on sys.path; the imports below need the repository.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.journeys.run_record import (
    VERDICT_ENVIRONMENT,
    VERDICT_FAILED,
    VERDICT_OK,
    JourneyRecord,
    StepRecord,
    write_journey_record,
)
from tests.journeys.runner import (
    EXIT_ENVIRONMENT,
    EXIT_FAILED,
    EXIT_OK,
    FINISHED_FILE_NAME,
    GO_FILE_NAME,
    STEP_STARTED_FILE_NAME,
    WINDOW_PLACED_FILE_NAME,
    write_json_atomically,
)

JOURNEY_ID = "j99"
CLIENT_RECT: list[int] = [0, 0, 1600, 900]
GO_WAIT_SECONDS = 30
POLL_SECONDS = 0.05
# Longer than any supervisor test waits: only a kill ends it.
HANG_SECONDS = 600
# Not one of the runner's exit codes: the supervisor reads it as a crash.
CRASH_EXIT_CODE = 9
FOREGROUND_LOST_MESSAGE = "EnvironmentFailure: the editor window lost the foreground"
PROOF_FAILED_MESSAGE = "ProofFailed: the height did not change"
# hang_in_dialog starts a file-dialog step this long after the go, then hangs in it, so the
# video holds footage before the dialog.
DIALOG_STEP_DELAY_SECONDS = 3.0
# exit_in_dialog dies the same way with exit code 1, as an uncaught Python exception does.
# finish_then_hang fails step 2, writes the runner's finished marker, then never exits.
ENDINGS: tuple[str, ...] = ("foreground_lost", "crash", "hang", "hang_in_dialog", "exit_in_dialog", "ok",
                            "finish_then_hang")


def make_step(folder: Path, index: int, verdict: str, message: str, visible_text: list[str]) -> StepRecord:
    """A recorded step, after writing the runner's marker that it started."""
    started_unix_seconds: float = time.time()
    mark_step_started(folder, index, started_unix_seconds, is_not_footage=False)
    return StepRecord(index, f"step {index}", ("files.new_land",), folder / "stills" / f"{index:03d}.png", None,
                      {"visible_text": visible_text}, 1.0, verdict, message, started_unix_seconds=started_unix_seconds)


def mark_step_started(folder: Path, index: int, started_unix_seconds: float, is_not_footage: bool) -> None:
    write_json_atomically(folder / STEP_STARTED_FILE_NAME,
                          {"index": index, "name": f"step {index}", "started_unix_seconds": started_unix_seconds,
                           "not_footage": is_not_footage})


def wait_for_go(folder: Path) -> None:
    (folder / WINDOW_PLACED_FILE_NAME).write_text(json.dumps({"client_rect": CLIENT_RECT}), encoding="utf-8")
    deadline_seconds: float = time.monotonic() + GO_WAIT_SECONDS
    while not (folder / GO_FILE_NAME).exists():
        if time.monotonic() > deadline_seconds:
            sys.exit(EXIT_ENVIRONMENT)
        time.sleep(POLL_SECONDS)


def main(folder: Path, ending: str, visible_text: list[str]) -> int:
    assert ending in ENDINGS, f"unknown ending {ending!r}"
    record = JourneyRecord(JOURNEY_ID, [], None, VERDICT_FAILED, "")
    write_journey_record(record, folder)
    wait_for_go(folder)
    record.steps = [make_step(folder, 0, VERDICT_OK, "", visible_text),
                    make_step(folder, 1, VERDICT_OK, "", visible_text)]
    if ending == "foreground_lost":
        record.steps.append(make_step(folder, 2, VERDICT_ENVIRONMENT, FOREGROUND_LOST_MESSAGE, visible_text))
        record.verdict = VERDICT_ENVIRONMENT
    if ending == "finish_then_hang":
        record.steps.append(make_step(folder, 2, VERDICT_FAILED, PROOF_FAILED_MESSAGE, visible_text))
    if ending == "ok":
        record.verdict = VERDICT_OK
    write_journey_record(record, folder)
    if ending == "finish_then_hang":
        (folder / FINISHED_FILE_NAME).touch()
    if ending in ("hang_in_dialog", "exit_in_dialog"):
        time.sleep(DIALOG_STEP_DELAY_SECONDS)
        mark_step_started(folder, len(record.steps), time.time(), is_not_footage=True)
    if ending == "exit_in_dialog":
        return EXIT_FAILED
    if ending in ("hang", "hang_in_dialog", "finish_then_hang"):
        time.sleep(HANG_SECONDS)
    if ending == "crash":
        return CRASH_EXIT_CODE
    return EXIT_ENVIRONMENT if ending == "foreground_lost" else EXIT_OK


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), sys.argv[2], sys.argv[3:]))
