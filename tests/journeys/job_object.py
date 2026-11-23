"""Ties child processes to this process's life with a Windows job object: when this process
ends, however it ends (TerminateProcess included), Windows closes the job's handle and kills
every process in it. It starts and stops no process itself.

The job is created on first use and its handle is held in _kill_on_close_job (module state)
for the life of the process, on purpose: closing that handle is what kills the children."""

from __future__ import annotations

import ctypes
import subprocess
from ctypes import wintypes

# JOBOBJECTINFOCLASS JobObjectExtendedLimitInformation, and its kill-on-close limit flag.
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
# The access AssignProcessToJobObject needs on the process handle.
PROCESS_SET_QUOTA = 0x0100
PROCESS_TERMINATE = 0x0001


class _BasicLimitInformation(ctypes.Structure):
    _fields_ = [("per_process_user_time_limit", ctypes.c_int64), ("per_job_user_time_limit", ctypes.c_int64),
                ("limit_flags", wintypes.DWORD), ("minimum_working_set_size", ctypes.c_size_t),
                ("maximum_working_set_size", ctypes.c_size_t), ("active_process_limit", wintypes.DWORD),
                ("affinity", ctypes.c_size_t), ("priority_class", wintypes.DWORD),
                ("scheduling_class", wintypes.DWORD)]


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ("read_operations", "write_operations", "other_operations",
                                                     "read_bytes", "write_bytes", "other_bytes")]


class _ExtendedLimitInformation(ctypes.Structure):
    _fields_ = [("basic_limit_information", _BasicLimitInformation), ("io_info", _IoCounters),
                ("process_memory_limit", ctypes.c_size_t), ("job_memory_limit", ctypes.c_size_t),
                ("peak_process_memory_used", ctypes.c_size_t), ("peak_job_memory_used", ctypes.c_size_t)]


_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.CreateJobObjectW.restype = wintypes.HANDLE
_kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
_kernel32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
_kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
_kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)

_kill_on_close_job: int | None = None


def kill_with_this_process(process: subprocess.Popen) -> None:
    """Put ``process`` in this process's kill-on-close job. Its later children join the job
    too, so the editor's Save As driver goes with it."""
    job: int = _ensure_job()
    process_handle: int | None = _kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, process.pid)
    if not process_handle:
        raise OSError(f"OpenProcess({process.pid}) failed (error {ctypes.get_last_error()})")
    try:
        if not _kernel32.AssignProcessToJobObject(job, process_handle):
            raise OSError(f"AssignProcessToJobObject failed (error {ctypes.get_last_error()})")
    finally:
        _kernel32.CloseHandle(process_handle)


def _ensure_job() -> int:
    global _kill_on_close_job
    if _kill_on_close_job is not None:
        return _kill_on_close_job
    job: int | None = _kernel32.CreateJobObjectW(None, None)
    if not job:
        raise OSError(f"CreateJobObjectW failed (error {ctypes.get_last_error()})")
    limits = _ExtendedLimitInformation()
    limits.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not _kernel32.SetInformationJobObject(job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                                             ctypes.byref(limits), ctypes.sizeof(limits)):
        raise OSError(f"SetInformationJobObject failed (error {ctypes.get_last_error()})")
    _kill_on_close_job = job
    return job
