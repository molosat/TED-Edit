import dataclasses

import pytest


@pytest.fixture
def space_object_fields(monkeypatch):
    """Simulate a kernel whose object.position/rotation apply to space maps.

    The shipped kernel labels both fields land-only until the space evidence
    wave widens them; tests of the space move/rotate path opt in explicitly.
    """
    from tededit import kernel
    registry = kernel.import_kernel_module("ted_fields").REGISTRY
    for name in ("object.position", "object.rotation"):
        monkeypatch.setitem(registry, name, dataclasses.replace(registry[name], applicability="both"))
