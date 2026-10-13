"""Validated placement templates derived from the install's shipped maps."""

import base64
import hashlib
import json
from pathlib import Path
import tempfile

from . import gamedata as game_data, kernel


def build(gamedata, names):
    """Return kind/name records and counts of scanned/skipped maps and refusals."""
    m = kernel._modules()
    templates = kernel.import_kernel_module("ted_templates")
    result = {}
    stats = dict(maps_scanned=0, maps_skipped=0, records_refused=0)
    for path in sorted(gamedata.list("DATA/ART/MAPS/*.TED")):
        stats["maps_scanned"] += 1
        try:
            raw = gamedata.read(path)
            ted = m.format.parse(raw)
            pre = m.populate.preflight(ted)
            roster = m.objects.objects_roster(ted)
        except Exception:
            stats["maps_skipped"] += 1
            continue
        for obj, child in zip(roster, pre.object_list.body.children):
            name = names.get(obj.type_crc)
            if name is None:
                continue
            try:
                canonical = templates.canonical_type_name(name)
                if canonical in result.get(pre.kind, {}):
                    continue
                span = child.src_span
                normalized = templates.normalize_record(templates.upgrade_legacy_record(
                    raw[span.offset:span.offset + span.length]))
                parsed, record = templates.parse_record(normalized)
                # Adapter convention, not a claim of editor-mint provenance.
                editor_build = templates.E2_PROVEN_EDITOR_BUILD
                templates.validate_template(parsed, record, canonical, pre.kind,
                                            editor_build, editor_build)
            except templates.TemplateIndexError:
                stats["records_refused"] += 1
                continue
            result.setdefault(pre.kind, {})[canonical] = (normalized, obj.has_team_entry)
    return result, stats


def load_or_build(gamedata, names):
    """Read and revalidate a derived cache, rebuilding on any cache problem."""
    templates = kernel.import_kernel_module("ted_templates")
    editor_build = templates.E2_PROVEN_EDITOR_BUILD
    cache = None
    try:
        cache = game_data._cache_dir() / f"templates-{gamedata._cache_key()}-v1.json"
        saved = json.loads(cache.read_text(encoding="utf-8"))
        records = {}
        for kind, entries in saved.items():
            if kind not in ("land", "space"):
                raise ValueError("Invalid template kind")
            records[kind] = {}
            for name, entry in entries.items():
                if name != templates.canonical_type_name(name):
                    raise ValueError("Invalid canonical template name")
                raw = base64.b64decode(entry["record_b64"], validate=True)
                if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                    raise ValueError("Template cache checksum mismatch")
                if type(entry["team_entry"]) is not bool:
                    raise ValueError("Invalid template team entry")
                parsed, record = templates.parse_record(raw)
                templates.validate_template(parsed, record, name, kind, editor_build, editor_build)
                records[kind][name] = (raw, entry["team_entry"])
    except Exception:
        records, _stats = build(gamedata, names)
        temporary = None
        try:
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                saved = {kind: {name: dict(record_b64=base64.b64encode(raw).decode("ascii"),
                                          sha256=hashlib.sha256(raw).hexdigest(), team_entry=team)
                                for name, (raw, team) in entries.items()}
                         for kind, entries in records.items()}
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache.parent,
                                                 suffix=".tmp", delete=False) as stream:
                    temporary = Path(stream.name)
                    json.dump(saved, stream)
                temporary.replace(cache)
        except OSError:
            pass
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
    return {kind: templates.TemplateIndex(editor_build, {
        name: templates.Template(name, kind, raw, team)
        for name, (raw, team) in entries.items()}) for kind, entries in records.items()}
