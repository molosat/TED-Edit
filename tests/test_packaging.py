import importlib.util
from pathlib import Path

import pytest


def build_module():
    spec = importlib.util.spec_from_file_location(
        "tededit_build", Path(__file__).resolve().parents[1] / "packaging" / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stage_only_package_sources_and_declared_runtime_data(monkeypatch, tmp_path):
    build = build_module()
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setenv("TEDEDIT_SKIP_KERNEL_GIT", "1")
    monkeypatch.setattr(build, "RUNTIME_DATA", ("runtime.json",))
    source = tmp_path / "tools" / "eaw_formats"
    for name in ("__init__.py", "ted_format.py", "runtime.json", "README.md",
                 "tests/test_reader.py", "__pycache__/cached.py", "test_helper.py"):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    destination = tmp_path / "packaging" / "staging" / "kernel"
    build.stage_kernel(source.parent, destination)
    assert {p.relative_to(destination).as_posix() for p in destination.rglob("*")
            if p.is_file()} == {
        "eaw_formats/__init__.py", "eaw_formats/ted_format.py",
        "eaw_formats/runtime.json", "KERNEL_VERSION",
    }
    assert (destination / "KERNEL_VERSION").read_text().strip() == "unknown"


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
