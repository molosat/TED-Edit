"""Validated placement templates derived from the install's shipped maps.

A cold build parses every shipped map in pure Python, which holds the GIL for
ten seconds or more and starves the GUI thread. ``build_in_subprocess`` runs
that scan in child processes (``python -m tededit.game_templates`` or the
frozen executable's ``--templates-worker``) and keeps only the cheap parts in
the application: validating the returned records and writing the disk cache.
"""

import atexit
import base64
from contextlib import redirect_stdout
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

from . import gamedata as game_data, kernel

_LOG = logging.getLogger(__name__)
MAP_GLOB = "DATA/ART/MAPS/*.TED"
# A worker that has not answered by then is killed; the build fails, never hangs.
DEFAULT_TIMEOUT_SECONDS = 600.
MAX_WORKERS = 4
WORKER_MEMORY_BUDGET = 512 * 2**20
# numpy's BLAS otherwise starts a thread per core in every worker and commits
# ~0.5 GB of buffers each; the scan never multiplies a matrix.
WORKER_ENVIRONMENT = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def _scan(gamedata, names, ranked_paths):
    """First record per canonical name per kind over ``ranked_paths`` in order.

    Returns ``{kind: {canonical: (normalized, has_team_entry, rank)}}`` and the
    scan counts. The rank is the map's position in the full sorted list, so
    partial scans merge back into the same first-wins order.
    """
    m = kernel._modules()
    templates = kernel.import_kernel_module("ted_templates")
    result = {}
    stats = dict(maps_scanned=0, maps_skipped=0, records_refused=0)
    for rank, path in ranked_paths:
        stats["maps_scanned"] += 1
        try:
            raw = gamedata.read(path)
            ted = m.format.parse(raw)
            pre = m.populate.preflight(ted)
            roster = m.objects.objects_roster(ted)
        except Exception:
            stats["maps_skipped"] += 1
            continue
        for obj, child in zip(roster, pre.object_list.body.children):
            name = names.get(obj.type_crc)
            if name is None:
                continue
            try:
                canonical = templates.canonical_type_name(name)
                if canonical in result.get(pre.kind, {}):
                    continue
                span = child.src_span
                normalized = templates.normalize_record(templates.upgrade_legacy_record(
                    raw[span.offset:span.offset + span.length]))
                parsed, record = templates.parse_record(normalized)
                # Adapter convention, not a claim of editor-mint provenance.
                editor_build = templates.E2_PROVEN_EDITOR_BUILD
                templates.validate_template(parsed, record, canonical, pre.kind,
                                            editor_build, editor_build)
            except templates.TemplateIndexError:
                stats["records_refused"] += 1
                continue
            result.setdefault(pre.kind, {})[canonical] = (normalized, obj.has_team_entry, rank)
    return result, stats


def build(gamedata, names):
    """Return kind/name records and counts of scanned/skipped maps and refusals."""
    ranked, stats = _scan(gamedata, names, enumerate(sorted(gamedata.list(MAP_GLOB))))
    return {kind: {name: (raw, team) for name, (raw, team, _rank) in entries.items()}
            for kind, entries in ranked.items()}, stats


def _entry(raw, team):
    return dict(record_b64=base64.b64encode(raw).decode("ascii"),
                sha256=hashlib.sha256(raw).hexdigest(), team_entry=team)


def _records_from_saved(saved, templates):
    """Revalidate serialized records; any problem raises and forces a rebuild."""
    editor_build = templates.E2_PROVEN_EDITOR_BUILD
    records = {}
    for kind, entries in saved.items():
        if kind not in ("land", "space"):
            raise ValueError("Invalid template kind")
        records[kind] = {}
        for name, entry in entries.items():
            if name != templates.canonical_type_name(name):
                raise ValueError("Invalid canonical template name")
            raw = base64.b64decode(entry["record_b64"], validate=True)
            if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError("Template cache checksum mismatch")
            if type(entry["team_entry"]) is not bool:
                raise ValueError("Invalid template team entry")
            parsed, record = templates.parse_record(raw)
            templates.validate_template(parsed, record, name, kind, editor_build, editor_build)
            records[kind][name] = (raw, entry["team_entry"])
    return records


def _write_cache(cache, records):
    temporary = None
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        saved = {kind: {name: _entry(raw, team) for name, (raw, team) in entries.items()}
                 for kind, entries in records.items()}
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache.parent,
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(saved, stream)
        temporary.replace(cache)
    except OSError:
        pass
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def load_or_build(gamedata, names, builder=None):
    """Read and revalidate a derived cache, rebuilding on any cache problem.

    ``builder(gamedata, names)`` produces the records on a miss; the default
    is the in-process ``build``.
    """
    templates = kernel.import_kernel_module("ted_templates")
    editor_build = templates.E2_PROVEN_EDITOR_BUILD
    cache = None
    try:
        cache = game_data._cache_dir() / f"templates-{gamedata._cache_key()}-v1.json"
        records = _records_from_saved(json.loads(cache.read_text(encoding="utf-8")), templates)
    except Exception:
        records, _stats = (build if builder is None else builder)(gamedata, names)
        if cache is not None:
            _write_cache(cache, records)
    # A harvested team flag is one shipped instance's (the first map read); a team-assignable class
    # always gets a team entry when placed, or the save check refuses it (capture points, 2026-11-24).
    team_assignable: frozenset[str] = frozenset(kernel.import_kernel_module("ted_populate").TEAM_ASSIGNABLE_CLASSES)
    return {kind: templates.TemplateIndex(editor_build, {
        name: templates.Template(name, kind, raw, team or name in team_assignable)
        for name, (raw, team) in entries.items()}) for kind, entries in records.items()}


# ---------------------------------------------------------------------------
# Out-of-process build

_children = set()  # every live worker, for cancel_builds and exit
_builds = set()  # running builds, so cancel_builds can mark each one cancelled
_children_lock = threading.Lock()


class BuildCancelled(RuntimeError):
    """cancel_builds stopped the build (a game switch or exit); it is not retried."""


def _kill(processes):
    for process in processes:
        try:
            process.kill()
        except OSError:
            pass


class _Build:
    """The workers of one build_in_subprocess call; a failed shard stops only these."""

    def __init__(self):
        self.processes = set()
        self.stopped = self.cancelled = False

    def _refuse(self):
        if self.cancelled:
            raise BuildCancelled("Template build cancelled")
        if self.stopped:
            raise RuntimeError("Template build stopped after another worker failed")

    def spawn(self):
        self._refuse()
        # Popen runs outside the lock (antivirus can make it slow, and a cancel
        # from the GUI thread must not wait on it); a stop or cancel that landed
        # meanwhile is seen at registration and kills the new worker.
        process = _spawn()
        with _children_lock:
            refused = self.cancelled or self.stopped
            if not refused:
                self.processes.add(process)
                _children.add(process)
        if refused:
            _kill([process])
            self._refuse()
        return process

    def release(self, process):
        with _children_lock:
            self.processes.discard(process)
            _children.discard(process)

    def stop(self, cancelled=False):
        with _children_lock:
            self.stopped = True
            self.cancelled = self.cancelled or cancelled
            processes = list(self.processes)
        _kill(processes)


def cancel_builds():
    """Kill every running template worker; their builds raise BuildCancelled and are dropped."""
    with _children_lock:
        builds, processes = list(_builds), list(_children)
    for build_ in builds:
        build_.stop(cancelled=True)
    _kill(processes)


atexit.register(cancel_builds)


def worker_command():
    if getattr(sys, "frozen", False):
        return [sys.executable, "--templates-worker"]
    return [sys.executable, "-m", "tededit.game_templates"]


def available_memory_bytes():
    """Physical memory free right now, or None where it cannot be read."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                        ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                        ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                        ("ullAvailExtendedVirtual", ctypes.c_uint64)]
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullAvailPhys)
        return None
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None


def worker_count(cpus=None, available=None):
    """Workers for this machine: half the cores, at most MAX_WORKERS, and only
    as many as leave the application's own memory alone. Measured peak per
    worker is ~150 MB; the budget leaves room for a bigger install."""
    configured = os.environ.get("TEDEDIT_TEMPLATES_WORKERS")
    if configured:
        try:
            return max(1, int(configured))
        except ValueError:
            pass
    cpus = os.cpu_count() or 1 if cpus is None else cpus
    count = min(MAX_WORKERS, cpus // 2)
    available = available_memory_bytes() if available is None else available
    if available is not None:
        count = min(count, available // WORKER_MEMORY_BUDGET)
    return max(1, count)


def _timeout():
    configured = os.environ.get("TEDEDIT_TEMPLATES_TIMEOUT")
    if configured:
        try:
            return max(0.1, float(configured))
        except ValueError:
            pass
    return DEFAULT_TIMEOUT_SECONDS


def spawn_options():
    """Environment and creation flags for a worker: no console, below-normal
    priority so the GUI and the renderer keep the CPU, single-threaded BLAS."""
    environment = dict(os.environ, **WORKER_ENVIRONMENT)
    if not getattr(sys, "frozen", False):
        # The child imports this package wherever the application was started from.
        package_parent = str(Path(__file__).resolve().parents[1])
        existing = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = package_parent + (os.pathsep + existing if existing else "")
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
    return environment, flags


def _spawn():
    environment, flags = spawn_options()
    return subprocess.Popen(worker_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=environment, creationflags=flags)


def _last_line(raw):
    lines = [line for line in raw.decode("utf-8", errors="replace").splitlines() if line.strip()]
    return lines[-1].strip() if lines else ""


def _run_worker(build_, job, timeout):
    process = build_.spawn()
    try:
        payload = json.dumps(job, ensure_ascii=True).encode("utf-8")
        try:
            out, err = process.communicate(payload, timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise RuntimeError(f"Template worker timed out after {timeout:g} s")
        if process.returncode != 0:
            _LOG.warning("Template worker failed (status %s):\n%s", process.returncode,
                         err.decode("utf-8", errors="replace"))
            detail = _last_line(err)
            raise RuntimeError(f"Template worker exited with status {process.returncode}"
                               + (f": {detail}" if detail else ""))
        try:
            result = json.loads(out)
            if (not isinstance(result, dict) or not isinstance(result.get("records"), dict)
                    or not isinstance(result.get("stats"), dict)):
                raise ValueError("not a template result")
            return result
        except (ValueError, UnicodeError) as exc:
            raise RuntimeError(f"Template worker returned bad output: {exc}") from exc
    finally:
        if process.poll() is None:
            process.kill()
        build_.release(process)


def build_in_subprocess(gamedata, names, *, workers=None, timeout=None):
    """``build`` with the map scan sharded across worker processes.

    Each worker scans an interleaved slice of the sorted map list and reports
    every winning record with its map rank; the lowest rank wins the merge, so
    the result equals a single in-process ``build``. Any worker failure, bad
    output or time-out fails the whole build and stops only its own workers;
    ``cancel_builds`` makes it raise ``BuildCancelled``. ``records_refused`` may
    count a refusal twice: a shard keeps scanning a type another shard won.
    """
    build_ = _Build()
    with _children_lock:
        _builds.add(build_)
    try:
        return _build_sharded(build_, gamedata, names, workers, timeout)
    finally:
        with _children_lock:
            _builds.discard(build_)


def _build_sharded(build_, gamedata, names, workers, timeout):
    templates = kernel.import_kernel_module("ted_templates")
    maps = sorted(gamedata.list(MAP_GLOB))
    stats = dict(maps_scanned=0, maps_skipped=0, records_refused=0)
    if not maps:
        return {}, stats
    count = max(1, min(worker_count() if workers is None else workers, len(maps)))
    timeout = _timeout() if timeout is None else timeout
    request = dict(root=str(gamedata.root), mods=[str(mod) for mod in gamedata.mods],
                   patches=bool(gamedata.patches),
                   names={str(crc): name for crc, name in names.items()})
    ranked = list(enumerate(maps))
    jobs = [dict(request, maps=ranked[index::count]) for index in range(count)]
    results = [None] * count
    errors = []

    def run(index):
        try:
            results[index] = _run_worker(build_, jobs[index], timeout)
        except Exception as exc:
            errors.append(exc)
            build_.stop()  # one failed shard fails the build: stop its siblings now

    threads = [threading.Thread(target=run, args=(index,), name=f"templates-{index}", daemon=True)
               for index in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if build_.cancelled and not errors:
        raise BuildCancelled("Template build cancelled")
    if errors:
        if build_.cancelled:
            raise BuildCancelled("Template build cancelled") from errors[0]
        raise errors[0]
    chosen = {}
    for result in results:
        for kind, entries in result["records"].items():
            winners = chosen.setdefault(kind, {})
            for name, entry in entries.items():
                current = winners.get(name)
                if current is None or entry["rank"] < current["rank"]:
                    winners[name] = entry
        for key in stats:
            stats[key] += int(result["stats"][key])
    return _records_from_saved(chosen, templates), stats


def build_out_of_process(gamedata, names):
    """``build_in_subprocess``, falling back to ``build`` here when the workers fail.

    A cancelled build is not retried. Any other failure (no interpreter to
    launch, a blocked or crashing child) costs the old GUI stall instead of
    leaving the templates unavailable until a restart.
    """
    try:
        return build_in_subprocess(gamedata, names)
    except BuildCancelled:
        raise
    except Exception:
        _LOG.warning("Template workers failed; building in process", exc_info=True)
        return build(gamedata, names)


def main(argv=None):
    """Worker entry: one JSON request on stdin, one JSON result on stdout."""
    from .workers import restore_standard_streams
    restore_standard_streams()
    if sys.platform != "win32":
        os.nice(10)  # Windows workers start below normal priority instead
    request = json.loads(sys.stdin.read())
    names = {int(crc): name for crc, name in request["names"].items()}
    # Third-party parsers must never contaminate the protocol.
    with redirect_stdout(sys.stderr):
        gamedata = game_data.GameData(request["root"], patches=request["patches"],
                                      mods=request["mods"] or None)
        ranked, stats = _scan(gamedata, names, [(int(rank), path) for rank, path in request["maps"]])
    saved = {kind: {name: dict(_entry(raw, team), rank=rank)
                    for name, (raw, team, rank) in entries.items()}
             for kind, entries in ranked.items()}
    sys.stdout.write(json.dumps(dict(records=saved, stats=stats), ensure_ascii=True))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
