"""The batch worker process (M12 X12, ruling Q5): runs one batch's
maps with ``batch.run_map``, away from the editor's GIL.

Protocol, one line each way per message: the editor sends the inputs
(``batch.inputs_to_json``), then "cancel" to cancel, and "save ok" or "save
no" to answer each save request; the worker sends JSON: ``{"armed": bool}``
when a map's snippet starts or ends, ``{"save": true}`` before each save,
which then waits for the editor's answer (Ruling R16: the editor sets its
own saving flag before "save ok", and its reaper never kills a save it
admitted, Ruling R13), ``{"saving": false}`` when an admitted save failed,
``{"row": ...}`` (``batch.row_to_json``) for each map, and last
``{"peak_mb": float}``, its own peak working set (the batch's memory lives
here, not in the editor). Standard input closing (the editor ended) cancels
as well and refuses a save waiting for its answer. Anything else the run
prints goes to standard error. A worker that does not stop is killed by the
editor (``BatchJob.stop`` at close, the controller's reaper after a
Cancel).

Qt-free (P7-D9)."""

import json
import queue
import sys
import threading
from contextlib import redirect_stdout

from . import batch
from .workers import restore_standard_streams


def peak_working_set_mb():
    """This process's peak working set in MB (GetProcessMemoryInfo), or
    None off Windows. PROCESS_MEMORY_COUNTERS is read as pointer-sized
    words: the first holds cb and PageFaultCount, the second is
    PeakWorkingSetSize (64-bit Windows)."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        return None
    words = (ctypes.c_size_t * 9)()
    words[0] = ctypes.sizeof(words)
    kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD)
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(words), ctypes.sizeof(words)):
        return None
    return round(words[1] / 2 ** 20, 1)


def serve(stdin, out) -> int:
    """One batch over ``stdin`` (text lines from the editor) and ``out``
    (the protocol's JSON lines); the worker's exit status."""
    first = stdin.readline()
    if first.strip() in ("", "cancel"):
        return 2
    inputs = batch.inputs_from_json(json.loads(first))
    lock = threading.Lock()

    def emit(message):
        with lock:
            out.write(json.dumps(message, ensure_ascii=True) + "\n")
            out.flush()

    answers = queue.Queue()
    closed = threading.Event()

    def ask():
        """Ruling R16: ask the editor to save and wait for its answer; no
        once standard input has closed (the editor is gone)."""
        if closed.is_set():
            return False
        try:
            emit({"save": True})
        except (OSError, ValueError):
            return False
        return answers.get()

    job = batch.BatchJob(inputs, emit=emit, ask=ask)

    def listen():
        for line in stdin:
            text = line.strip()
            if text == "cancel":
                job.cancel()
            elif text in ("save ok", "save no"):
                if text == "save no":
                    # The editor refuses only for a pending cancel or a kill:
                    # cancel here before the answer, so no further map is
                    # opened ahead of the "cancel" line that follows.
                    job.cancel()
                answers.put(text == "save ok")
        # Standard input closed (the editor ended): a cancel, and a save
        # waiting for its answer is refused, as is every later one.
        closed.set()
        job.cancel()
        answers.put(False)

    threading.Thread(target=listen, name="tededit-batch-listen", daemon=True).start()
    job.run_inline()
    peak = peak_working_set_mb()
    if peak is not None:
        emit({"peak_mb": peak})
    return 0


def main():
    restore_standard_streams()
    out = sys.stdout
    with redirect_stdout(sys.stderr):           # nothing but the protocol on standard output
        return serve(sys.stdin, out)


if __name__ == "__main__":
    raise SystemExit(main())
