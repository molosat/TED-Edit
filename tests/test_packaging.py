import importlib.util
import subprocess
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from types import ModuleType

import pytest


def build_module():
    spec = importlib.util.spec_from_file_location(
        "tededit_build", Path(__file__).resolve().parents[1] / "packaging" / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stage_only_package_sources_and_matching_native_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    build: ModuleType = build_module()
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setenv("TEDEDIT_SKIP_KERNEL_GIT", "1")
    accelerator: str = f"_ted_native{EXTENSION_SUFFIXES[0]}"
    source: Path = tmp_path / "tools" / "eaw_formats"
    for name in ("__init__.py", "ted_format.py", accelerator, "README.md",
                 "_ted_native.cp39-win_amd64.pyd", "_ted_native.pyd",
                 "tests/test_reader.py", "__pycache__/cached.py", "test_helper.py"):
        path: Path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    destination: Path = tmp_path / "packaging" / "staging" / "kernel"
    build.stage_kernel(source.parent, destination)
    assert {p.relative_to(destination).as_posix() for p in destination.rglob("*")
            if p.is_file()} == {
        "eaw_formats/__init__.py", "eaw_formats/ted_format.py",
        f"eaw_formats/{accelerator}", "KERNEL_VERSION",
    }
    assert (destination / "KERNEL_VERSION").read_text().strip() == "unknown"


def _git(repository: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repository), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def test_kernel_version_is_the_last_commit_that_changed_the_kernel(monkeypatch: pytest.MonkeyPatch,
                                                                   tmp_path: Path) -> None:
    build = build_module()
    monkeypatch.delenv("TEDEDIT_SKIP_KERNEL_GIT", raising=False)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    kernel_folder: Path = tmp_path / "kernel"
    kernel_folder.mkdir()
    (kernel_folder / "ted_format.py").write_text("MARKER = 1\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "kernel")
    kernel_commit: str = _git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "app.py").write_text("APP = 1\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "app only")
    assert build.kernel_version(kernel_folder) == kernel_commit


def test_staging_rejects_destination_outside_staging(monkeypatch, tmp_path):
    build = build_module()
    monkeypatch.setattr(build, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="inside packaging/staging"):
        build.stage_kernel(tmp_path, tmp_path / "unrelated")


def test_build_requires_the_native_renderer(tmp_path):
    build = build_module()
    with pytest.raises(FileNotFoundError, match="tedrender.dll"):
        build.require_renderer(tmp_path)
    dll = tmp_path / "tededit" / "native" / "tedrender.dll"
    dll.parent.mkdir(parents=True)
    dll.write_bytes(b"MZ")
    assert build.require_renderer(tmp_path) == dll
