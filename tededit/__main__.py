"""Run the read-only map viewer."""

import argparse
import sys

from .kernel import import_kernel_module, locate_kernel


def _smoke_output(message: str) -> None:
    # Windowed PyInstaller applications have no Python stdout. An inherited
    # Windows pipe still permits subprocess callers to capture smoke results.
    if sys.stdout is not None:
        print(message, flush=True)
    elif sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.GetStdHandle.argtypes = [wintypes.DWORD]
        api.GetStdHandle.restype = wintypes.HANDLE
        api.WriteFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p,
                                 wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        api.WriteFile.restype = wintypes.BOOL
        data = (message + "\n").encode("utf-8")
        written = wintypes.DWORD()
        api.WriteFile(api.GetStdHandle(-11), data, len(data), ctypes.byref(written), None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="View an EaW/FoC .ted map")
    parser.add_argument("path", nargs="?", help="Map to open")
    parser.add_argument("--smoke", action="store_true", help="Check bundled kernel imports and exit")
    args = parser.parse_args(argv)
    if args.smoke:
        for name in ("ted_format", "ted_edit", "ted_populate", "ted_templates"):
            import_kernel_module(name)
        _smoke_output(f"kernel ok: {locate_kernel()}")
        return 0
    from PySide6.QtWidgets import QApplication
    from .ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([sys.argv[0]])
    window = MainWindow()
    window.show()
    # A recovered map takes the window; a path given as well is left unopened.
    if not window.offer_recovery() and args.path:
        window.open_map(args.path)
    window.apply_saved_interface()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
