"""Where tededit.kernel finds the format kernel: the frozen bundle, then TEDEDIT_FORMAT_DIR, then
<repo>/kernel. Each case builds a stand-in kernel; none imports the real one."""

import sys
from pathlib import Path

import pytest

from tededit.kernel import import_kernel_module, locate_kernel, KernelNotFound


def make_kernel(root):
    package = root / "eaw_formats"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "ted_format.py").write_text("MARKER = 'bundled'\n", encoding="utf-8")
    return root.resolve()


def test_frozen_kernel_precedes_environment(monkeypatch, tmp_path):
    bundled = make_kernel(tmp_path / "kernel")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.setenv("TEDEDIT_FORMAT_DIR", str(tmp_path / "missing"))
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


def test_frozen_missing_bundle_falls_back(monkeypatch, tmp_path):
    external = make_kernel(tmp_path / "external")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.setenv("TEDEDIT_FORMAT_DIR", str(external))
    assert locate_kernel() == external


def test_non_frozen_ignores_meipass(monkeypatch, tmp_path):
    make_kernel(tmp_path / "kernel")
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.setenv("TEDEDIT_FORMAT_DIR", str(tmp_path / "missing"))
    with pytest.raises(KernelNotFound):
        locate_kernel()


def test_frozen_missing_bundle_uses_the_repo_kernel(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tededit import kernel

    in_repo: Path = make_kernel(tmp_path / "TED-Edit" / "kernel")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path / "missing-bundle"), raising=False)
    monkeypatch.delenv("TEDEDIT_FORMAT_DIR", raising=False)
    monkeypatch.setattr(kernel, "__file__", str(tmp_path / "TED-Edit" / "tededit" / "kernel.py"))
    assert locate_kernel() == in_repo


def test_the_default_kernel_is_this_checkouts_kernel_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.delenv("TEDEDIT_FORMAT_DIR", raising=False)
    repo_root: Path = Path(__file__).resolve().parents[1]
    assert locate_kernel() == (repo_root / "kernel").resolve()


def test_the_environment_overrides_the_repo_kernel(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    override: Path = make_kernel(tmp_path / "override")
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setenv("TEDEDIT_FORMAT_DIR", str(override))
    assert locate_kernel() == override


def test_a_checkout_without_its_kernel_folder_says_so(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tededit import kernel

    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.delenv("TEDEDIT_FORMAT_DIR", raising=False)
    monkeypatch.setattr(kernel, "__file__", str(tmp_path / "TED-Edit" / "tededit" / "kernel.py"))
    with pytest.raises(KernelNotFound, match="missing its kernel/ folder"):
        locate_kernel()
