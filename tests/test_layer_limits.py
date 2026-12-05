"""Layer constants remain available for CPU-only editing without the kernel."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from tededit import kernel
from tededit.model import MapModel

DOCUMENTED_LAYER_LIMITS = (64, 63)


def test_layer_constants_use_kernel_modules(monkeypatch):
    modules = {"ted_paint": SimpleNamespace(LAYER_SLOT_COUNT=64),
               "ted_terrain": SimpleNamespace(LAYER_INDEX_MAX=63)}
    calls = []

    def import_module(name):
        calls.append(name)
        return modules[name]

    monkeypatch.setattr(kernel, "import_kernel_module", import_module)
    assert kernel.layer_slot_count() == 64
    assert kernel.layer_index_max() == 63
    assert calls == ["ted_paint", "ted_terrain"]
    modules["ted_paint"].LAYER_SLOT_COUNT = 32
    modules["ted_terrain"].LAYER_INDEX_MAX = 31
    assert kernel.layer_slot_count() == 32 and kernel.layer_index_max() == 31


def test_documented_layer_fallbacks_and_model_default(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_kernel() -> Path:
        raise kernel.KernelNotFound("Format kernel unavailable")

    monkeypatch.setattr(kernel, "locate_kernel", missing_kernel)
    assert (kernel.layer_slot_count(), kernel.layer_index_max()) == DOCUMENTED_LAYER_LIMITS
    model = MapModel(Path("empty.ted"), 0, 0, None, None, None, None)
    assert model.layer_names == ("",) * 64
