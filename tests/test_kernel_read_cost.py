"""Kernel discovery and evidence caches retain their configuration boundaries."""

import dataclasses
import importlib
import sys

import pytest

from tededit import kernel


def test_module_objects_are_cached_per_configuration(monkeypatch):
    original = importlib.import_module
    calls = []

    def counted(name):
        calls.append(name)
        return original(name)

    locate = kernel.locate_kernel
    monkeypatch.setattr(kernel, "locate_kernel", lambda: locate())
    monkeypatch.setattr(importlib, "import_module", counted)
    for configuration in ("module-cache-first", "module-cache-second"):
        monkeypatch.setattr(sys, "_MEIPASS", configuration, raising=False)
        first = kernel.import_kernel_module("ted_format")
        for _ in range(20):
            assert kernel.import_kernel_module("ted_format") is first
    assert calls == ["eaw_formats.ted_format", "eaw_formats.ted_format"]


def test_module_import_failure_is_not_cached(monkeypatch):
    original = importlib.import_module
    calls = []

    def recoverable(name):
        calls.append(name)
        if len(calls) == 1:
            raise ImportError("temporarily unavailable")
        return original(name)

    locate = kernel.locate_kernel
    monkeypatch.setattr(kernel, "locate_kernel", lambda: locate())
    monkeypatch.setattr(importlib, "import_module", recoverable)
    with pytest.raises(ImportError, match="temporarily unavailable"):
        kernel.import_kernel_module("ted_format")
    module = kernel.import_kernel_module("ted_format")
    assert kernel.import_kernel_module("ted_format") is module
    assert len(calls) == 2


def test_modules_share_import_discovery_per_configuration(monkeypatch):
    locate = kernel.locate_kernel
    calls = []

    def counted():
        calls.append(1)
        return locate()

    monkeypatch.setattr(kernel, "locate_kernel", counted)
    for configuration in ("first", "second"):
        monkeypatch.setattr(sys, "_MEIPASS", configuration, raising=False)
        monkeypatch.setattr(sys, "frozen", False, raising=False)
        for _ in range(4):
            kernel._modules()
            kernel._modules(editing=False)
            kernel.import_kernel_module("ted_format")
            kernel.object_capabilities("land")
            kernel.object_capabilities("space")
    assert len(calls) == 2


def test_discovery_failure_is_retried(monkeypatch):
    locate = kernel.locate_kernel
    calls = []

    def recoverable():
        calls.append(1)
        if len(calls) == 1:
            raise kernel.KernelNotFound("temporarily unavailable")
        return locate()

    monkeypatch.setattr(kernel, "locate_kernel", recoverable)
    with pytest.raises(kernel.KernelNotFound):
        kernel._modules()
    kernel._modules()
    kernel.import_kernel_module("ted_format")
    assert len(calls) == 2


def test_object_capabilities_cache_tracks_kind_and_live_evidence(monkeypatch):
    edit = kernel.import_kernel_module("ted_edit")
    registry = kernel.import_kernel_module("ted_fields").REGISTRY
    monkeypatch.setattr(edit, "OBJECT_WRITES_VERIFIED", True)
    monkeypatch.setattr(edit, "OBJECT_DELETE_VERIFIED", True)
    for name in ("object.position", "object.rotation"):
        monkeypatch.setitem(registry, name, dataclasses.replace(registry[name], applicability="land"))
    kernel._object_capabilities.cache_clear()
    for _ in range(3):
        assert kernel.object_capabilities("land") == (True, True)
        assert kernel.object_capabilities("space") == (False, True)
    assert kernel._object_capabilities.cache_info().misses == 2
    assert kernel._object_capabilities.cache_info().hits == 4
    for name in ("object.position", "object.rotation"):
        monkeypatch.setitem(registry, name, dataclasses.replace(registry[name], applicability="both"))
    assert kernel.object_capabilities("space") == (True, True)
    monkeypatch.setattr(edit, "OBJECT_WRITES_VERIFIED", False)
    monkeypatch.setattr(edit, "OBJECT_DELETE_VERIFIED", False)
    assert kernel.object_capabilities("land") == (False, False)
