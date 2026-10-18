"""Run with pytest -s; real kernel work and synchronous Legacy UI callbacks."""
import json
import os
from pathlib import Path
from time import perf_counter

from editing_helpers import app, fake_3d, make_window, object_map


def test_measure_object_edits(tmp_path, make_window, app):
    doc = object_map(count=1971)
    doc.path = tmp_path / "dense.ted"
    doc.path.write_bytes(doc.original_bytes)
    window = make_window()
    window.show_document(doc)
    hub = window.controllers
    hub.objects.select((11,))
    app.processEvents()
    moves, fields = [], []
    for i in range(20):
        if i in (5, 11, 17):
            hub.objects.select(range(11, 61))
            start = perf_counter()
            assert hub.objects.set_field("health", 90 - i)
            fields.append(perf_counter() - start)
            hub.objects.select((11,))
        else:
            start = perf_counter()
            assert hub.objects.move_object(11, 100 + i, 100)
            moves.append(perf_counter() - start)
    start = perf_counter()
    assert doc.save(backup=False).written
    result = dict(objects=len(doc.objects), edits=20,
                  move_seconds=sum(moves) / len(moves),
                  field_50_seconds=sum(fields) / len(fields),
                  save_seconds=perf_counter() - start)
    print(json.dumps(result, sort_keys=True))
    output = os.environ.get("TEDEDIT_BENCHMARK_OUTPUT")
    if output:
        Path(output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
