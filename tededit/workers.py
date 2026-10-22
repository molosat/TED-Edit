"""Shared plumbing for TED-Edit's child worker processes."""

import os
import sys


def restore_standard_streams():
    """Windowed frozen builds omit Python streams, even with inherited handles."""
    if sys.platform != 'win32':
        return
    import ctypes
    from ctypes import wintypes
    import msvcrt
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.GetStdHandle.argtypes = (wintypes.DWORD,)
    api.GetStdHandle.restype = wintypes.HANDLE
    for name, handle_id, flags, mode in (
            ('stdin', -10, os.O_RDONLY, 'r'), ('stdout', -11, os.O_WRONLY, 'w'),
            ('stderr', -12, os.O_WRONLY, 'w')):
        if getattr(sys, name) is None:
            handle = api.GetStdHandle(handle_id)
            if handle and handle != ctypes.c_void_p(-1).value:
                fd = msvcrt.open_osfhandle(handle, flags | os.O_BINARY)
                setattr(sys, name, os.fdopen(fd, mode, encoding='utf-8', buffering=1))
