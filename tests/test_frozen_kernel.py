"""Exercise kernel discovery in the frozen bundle and source checkout."""

import sys
from pathlib import Path

import pytest

from tededit import kernel
from tededit.kernel import KernelNotFound, import_kernel_module, locate_kernel


def make_kernel(root: Path) -> Path:
    package: Path = root / "eaw_formats"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "ted_format.py").write_text("MARKER = 'bundled'\n", encoding="utf-8")
    return root.resolve()


def test_frozen_kernel_uses_bundle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    bundled: Path = make_kernel(tmp_path / "kernel")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert locate_kernel() == bundled


def test_frozen_import_uses_bundle(monkeypatch, tmp_path):
    bundled = make_kernel(tmp_path / "kernel")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    # Restore any already-imported real kernel modules after the simulation.
    for name in list(sys.modules):
        if name == "eaw_formats" or name.startswith("eaw_formats."):
            monkeypatch.delitem(sys.modules, name)
    try:
        module = import_kernel_module("ted_format")
        assert module.MARKER == "bundled"
        assert Path(module.__file__).parent.parent == bundled
    finally:
        for name in list(sys.modules):
            if name == "eaw_formats" or name.startswith("eaw_formats."):
                sys.modules.pop(name)


def test_frozen_missing_bundle_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    with pytest.raises(KernelNotFound, match="Format kernel not found"):
        locate_kernel()


def test_source_run_uses_this_checkouts_kernel(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    make_kernel(tmp_path / "kernel")
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    repo_root: Path = Path(__file__).resolve().parents[1]
    assert locate_kernel() == (repo_root / "kernel").resolve()


def test_a_checkout_without_its_kernel_folder_says_so(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setattr(kernel, "__file__", str(tmp_path / "TED-Edit" / "tededit" / "kernel.py"))
    with pytest.raises(KernelNotFound, match="Format kernel not found"):
        locate_kernel()
