"""Phase 3 slice B: the ``ted-build-plan/1`` batch builder behind the kernel CLI ``build`` verb.

Design: the design notes
section 4. One declarative document yields many maps:

1. **The plan** (section 4.1) -- ``load_build_plan`` parses and validates it
   against the closed per-verb args table, the forbidden-key list, the
   name/id rules and the variant ``set`` addressing rules. Every failure is
   an exit-2 ``BuildError`` and nothing runs.
2. **Preflight** (section 4.2) -- ``run_build`` expands the variants, reads,
   hashes, parses and validates every referenced input ONCE through the
   slice A loaders (``ted_stages.load_*``) and reuses the resulting
   ``arguments`` objects for the whole batch, so a file changed after
   preflight cannot change an output; it plans and mints each distinct
   canvas base once, derives each variant's base kind and cross-checks
   every explicit stage ``kind`` against it, and resolves the output paths.
3. **Execution** (section 4.2) -- per variant, sequentially and in memory:
   the base bytes through each stage's ``ted_stages.stage_*`` kernel, then
   the final ``ted_populate.kernel_gate`` over the WHOLE composed chain,
   then the atomic ``ted_edit.install``. A refusal fails THAT variant, not
   the batch (exit 1), and nothing is written for it.

This module is a leaf, like ``ted_stages``: it imports the verb modules and
the stage layer and NEVER the kernel CLI. It performs no printing and takes no
argparse namespace; the CLI wrapper owns the flags, the exit routing and the
receipt write (section 4.3).

Every kernel and installer it reaches is resolved on its module AT CALL TIME
(``ted_stages.stage_canvas``, ``ted_edit.install``), never captured at
import: the test suites monkeypatch those module attributes.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from eaw_formats import (
    ted_edit, ted_populate, ted_skirmish, ted_stages, ted_templates,
)
from eaw_formats.ted_format import TedParseError, parse

__all__ = [
    "BUILD_PLAN_SCHEMA", "BUILD_RECEIPT_SCHEMA", "MAX_VARIANTS",
    "DEFAULT_VARIANT_ID", "BUILD_VERBS", "FORBIDDEN_ARGS", "ARG_TABLE",
    "BuildError", "Stage", "Variant", "BuildPlan", "BuildResult",
    "load_build_plan", "run_build",
]


BUILD_PLAN_SCHEMA = "ted-build-plan/1"
BUILD_RECEIPT_SCHEMA = "ted-build-receipt/1"
# Section 4.1: more than this many variants needs --allow-many.
MAX_VARIANTS = 64
# Section 4.1: no `variants` at all is one variant with this id.
DEFAULT_VARIANT_ID = "default"


class BuildError(Exception):
    """A preflight refusal: exit 2, nothing run and nothing written.

    ``error_class`` is one of section 4.3's exit-2 classes. ``stage_class``
    carries the verb's own class when this is a ``stage-input-invalid``
    wrapper around a slice A loader's refusal.
    """

    def __init__(self, error_class: str, message: str,
                 stage_class: str | None = None) -> None:
        super().__init__(message)
        self.error_class = error_class
        self.stage_class = stage_class


# ------------------------------------------------------- the closed args table


@dataclass(frozen=True)
class _ArgSpec:
    """One admitted key of section 4.1's closed table.

    ``json_type`` is checked before anything else looks at the value;
    ``path`` marks the keys (and only those) that resolve against the plan
    file's directory; ``choices`` mirrors the CLI's argparse ``choices`` for
    the scalar enums.
    """
    json_type: str
    path: bool = False
    choices: tuple = ()


_TERRAIN_ARGS = {"plan": _ArgSpec("string", path=True)}

# Section 4.1's table, verbatim. A key outside its verb's row is
# `unknown-argument`; a key in FORBIDDEN_ARGS is `forbidden-argument`.
ARG_TABLE = {
    "canvas": {
        "template": _ArgSpec("string", path=True),
        "kind": _ArgSpec("string", choices=("land", "space")),
        "mode": _ArgSpec("string", choices=("new", "grow")),
        "patches": _ArgSpec("string"),
        "dims": _ArgSpec("string"),
        "extent": _ArgSpec("string"),
        "light": _ArgSpec("string", choices=("ff", "replay")),
        "rim": _ArgSpec("string", choices=("clear", "keep")),
        # The only `store_true` CLI flag admitted anywhere (section 4.1).
        "allow-large": _ArgSpec("boolean"),
    },
    "map": {"path": _ArgSpec("string", path=True)},
    "skirmish-enable": {
        "kind": _ArgSpec("string", choices=("land", "space")),
        "donor": _ArgSpec("string", path=True),
        "site": _ArgSpec("array-of-string"),
        "scale": _ArgSpec("number"),
        "templates": _ArgSpec("string", path=True),
        "layout": _ArgSpec("string", path=True),
        "names": _ArgSpec("string", path=True),
        "name": _ArgSpec("string"),
        "num-players": _ArgSpec("integer"),
        "levels": _ArgSpec("integer"),
        "game-types": _ArgSpec("string"),
    },
    "sculpt": _TERRAIN_ARGS,
    "paint": _TERRAIN_ARGS,
    "terraform": _TERRAIN_ARGS,
    "passability": _TERRAIN_ARGS,
    "populate": {
        "plan": _ArgSpec("string", path=True),
        "templates": _ArgSpec("string", path=True),
        "kind": _ArgSpec("string", choices=("land", "space")),
        # The one synthetic arg (section 4.1): it replaces the loaded plan's
        # own seed rather than naming a file.
        "seed": _ArgSpec("integer"),
    },
    "apply": {
        "editset": _ArgSpec("string", path=True),
        "kind": _ArgSpec("string", choices=("land", "space")),
    },
}

# Section 4.1: forbidden everywhere. `maps` and `verbose` are here so an
# `apply` stage can never glob or write in place outside --out-dir (r3-C1).
FORBIDDEN_ARGS = frozenset({
    "out", "map", "maps", "backup", "force", "report", "editor-verify",
    "dry-run", "verbose"})

# Section 4.1's "Required keys". `skirmish-enable`'s required pair depends on
# the kind its base selects, so it is checked in preflight instead.
_REQUIRED_ARGS = {
    "canvas": ("template", "kind"),
    "map": ("path",),
    "sculpt": ("plan",), "paint": ("plan",), "terraform": ("plan",),
    "passability": ("plan",),
    "populate": ("plan", "templates"),
    "apply": ("editset",),
}
_SKIRMISH_REQUIRED = {"land": ("donor", "site"),
                      "space": ("templates", "layout")}
# The keys each kind REJECTS (section 5.2's pairing rule).
_SKIRMISH_REJECTED = {"land": ("templates", "layout"),
                      "space": ("donor", "site", "scale")}

BUILD_VERBS = ("skirmish-enable", "sculpt", "paint", "terraform",
               "passability", "populate", "apply")
_TERRAIN_VERBS = ("sculpt", "paint", "terraform", "passability")
# The verbs whose `kind` defaults to the base's header kind (section 4.1).
_KIND_VERBS = ("populate", "apply", "skirmish-enable")

_ROOT_KEYS = ("schema", "name", "base", "stages", "variants")
_STAGE_KEYS = ("id", "verb", "args")
_VARIANT_KEYS = ("id", "set")

# Section 4.1's name/id rule: `[A-Za-z0-9._-]{1,64}`, no leading dot, not a
# Windows device name. The output file is `<name>-<id>.ted`, so the rule is
# also what keeps a resolved output inside --out-dir.
_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")
_DEVICE_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{digit}" for digit in range(1, 10)}
    | {f"LPT{digit}" for digit in range(1, 10)})


# ------------------------------------------------------------- the plan


@dataclass(frozen=True)
class Stage:
    """One plan stage: a unique id, a build verb and its args (section 4.1)."""
    id: str
    verb: str
    args: dict


@dataclass(frozen=True)
class Variant:
    """One explicit variant: an id and its ``set`` override map."""
    id: str
    overrides: dict


@dataclass(frozen=True)
class BuildPlan:
    """A validated ``ted-build-plan/1`` document.

    ``base_section`` is ``"canvas"`` or ``"map"``; ``directory`` is the plan
    file's own directory, which every path-valued key resolves against.
    """
    path: Path
    sha256: str
    directory: Path
    name: str
    base_section: str
    base_args: dict
    stages: tuple
    variants: tuple


def _check_name(value, where: str) -> str:
    """Section 4.1's shared name/id rule (``invalid-build-plan``)."""
    if not isinstance(value, str) or not _NAME_RE.match(value):
        raise BuildError(
            "invalid-build-plan",
            f"{where} must match [A-Za-z0-9._-]{{1,64}}: {value!r}")
    if value.startswith("."):
        raise BuildError(
            "invalid-build-plan", f"{where} must not start with a dot: {value!r}")
    if value.split(".")[0].upper() in _DEVICE_NAMES:
        raise BuildError(
            "invalid-build-plan",
            f"{where} must not be a Windows device name: {value!r}")
    return value


def _check_type(spec: _ArgSpec, key: str, value, where: str) -> None:
    """The table's JSON type, then the CLI's own ``choices`` where it has one.

    A type or enum violation is ``invalid-arguments`` (section 4.3): the key
    IS admitted, so it is neither unknown nor forbidden.
    """
    ok = True
    if spec.json_type == "string":
        ok = isinstance(value, str)
    elif spec.json_type == "boolean":
        ok = isinstance(value, bool)
    elif spec.json_type == "integer":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif spec.json_type == "number":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    else:   # array-of-string
        ok = (isinstance(value, list)
              and all(isinstance(item, str) for item in value))
    if not ok:
        raise BuildError(
            "invalid-arguments",
            f"{where}: {key} must be a JSON {spec.json_type}")
    if spec.choices and value not in spec.choices:
        raise BuildError(
            "invalid-arguments",
            f"{where}: {key} must be one of {', '.join(spec.choices)}")


def _check_arg_key(verb: str, key: str, where: str) -> _ArgSpec:
    """The closed table's admission order: forbidden first, then unknown.

    Forbidden wins so `maps` and `verbose` on an apply stage report
    ``forbidden-argument``, not ``unknown-argument`` (section 7).
    """
    if key in FORBIDDEN_ARGS:
        raise BuildError(
            "forbidden-argument", f"{where}: {key} is forbidden in a build plan")
    spec = ARG_TABLE[verb].get(key)
    if spec is None:
        raise BuildError(
            "unknown-argument", f"{where}: {verb} admits no argument {key!r}")
    return spec


def _validate_args(verb: str, args, where: str, *, required: bool = True) -> None:
    """Validate one args object against the closed table (section 4.1)."""
    if not isinstance(args, dict):
        raise BuildError("invalid-build-plan", f"{where}: args must be an object")
    for key, value in args.items():
        _check_type(_check_arg_key(verb, key, where), key, value, where)
    if not required:
        return
    for key in _REQUIRED_ARGS.get(verb, ()):
        if key not in args:
            raise BuildError("missing-argument", f"{where}: {verb} needs {key}")


def _validate_base(doc, where: str) -> tuple:
    """``base`` is exactly one of ``canvas`` or ``map`` (section 4.1)."""
    if not isinstance(doc, dict) or len(doc) != 1:
        raise BuildError(
            "invalid-build-plan",
            f"{where} must hold exactly one of canvas or map")
    section, args = next(iter(doc.items()))
    if section not in ("canvas", "map"):
        raise BuildError(
            "invalid-build-plan", f"{where}: unknown base section {section!r}")
    _validate_args(section, args, f"{where}.{section}")
    return section, dict(args)


def _validate_stages(doc, where: str) -> tuple:
    if not isinstance(doc, list) or not doc:
        raise BuildError(
            "invalid-build-plan", f"{where} must be a non-empty array")
    stages = []
    seen = set()
    for index, entry in enumerate(doc):
        label = f"{where}[{index}]"
        if not isinstance(entry, dict):
            raise BuildError("invalid-build-plan", f"{label} must be an object")
        missing = [key for key in _STAGE_KEYS if key not in entry]
        if missing:
            raise BuildError(
                "invalid-build-plan",
                f"{label} is missing {', '.join(missing)}")
        extra = sorted(set(entry) - set(_STAGE_KEYS))
        if extra:
            raise BuildError(
                "invalid-build-plan",
                f"{label}: unknown stage keys {', '.join(extra)}")
        stage_id = _check_name(entry["id"], f"{label}.id")
        if stage_id in seen:
            raise BuildError(
                "invalid-build-plan", f"{label}: duplicate stage id {stage_id!r}")
        seen.add(stage_id)
        verb = entry["verb"]
        if verb not in BUILD_VERBS:
            raise BuildError(
                "unknown-verb", f"{label}: unknown verb {verb!r}")
        # `skirmish-enable`'s required pair depends on the base kind, which
        # preflight derives; the rest of its table is checked here.
        _validate_args(verb, entry["args"], f"stage {stage_id!r}",
                       required=verb != "skirmish-enable")
        stages.append(Stage(id=stage_id, verb=verb, args=dict(entry["args"])))
    return tuple(stages)


def _validate_override_key(key, stage_ids, base_section, where: str) -> tuple:
    """Section 4.1's ``set`` addressing: ``base.<canvas|map>.<arg>`` or
    ``stages.<id>.<arg>``, and nothing else. An override never reaches inside
    a referenced file -- swap the file."""
    if not isinstance(key, str):
        raise BuildError("invalid-override", f"{where}: override keys must be strings")
    parts = key.split(".")
    if len(parts) != 3:
        raise BuildError(
            "invalid-override",
            f"{where}: {key!r} must be base.<section>.<arg> or stages.<id>.<arg>")
    root, target, leaf = parts
    if root == "base":
        if target != base_section:
            raise BuildError(
                "invalid-override",
                f"{where}: {key!r} does not address this plan's base "
                f"({base_section})")
        return ("base", base_section, leaf)
    if root == "stages":
        if target not in stage_ids:
            raise BuildError(
                "invalid-override", f"{where}: {key!r} names no stage of this plan")
        return ("stages", target, leaf)
    raise BuildError(
        "invalid-override",
        f"{where}: {key!r} must start with base. or stages.")


def _validate_variants(doc, stages, base_section, where: str) -> tuple:
    """The explicit variant list (section 4.1); absent = one ``default``."""
    if doc is None:
        return (Variant(id=DEFAULT_VARIANT_ID, overrides={}),)
    if not isinstance(doc, list) or not doc:
        raise BuildError(
            "invalid-build-plan", f"{where} must be a non-empty array")
    stage_ids = {stage.id: stage for stage in stages}
    variants = []
    seen = set()
    for index, entry in enumerate(doc):
        label = f"{where}[{index}]"
        if not isinstance(entry, dict):
            raise BuildError("invalid-build-plan", f"{label} must be an object")
        if "id" not in entry:
            raise BuildError("invalid-build-plan", f"{label} is missing id")
        extra = sorted(set(entry) - set(_VARIANT_KEYS))
        if extra:
            raise BuildError(
                "invalid-build-plan",
                f"{label}: unknown variant keys {', '.join(extra)}")
        variant_id = _check_name(entry["id"], f"{label}.id")
        if variant_id in seen:
            raise BuildError(
                "invalid-build-plan",
                f"{label}: duplicate variant id {variant_id!r}")
        seen.add(variant_id)
        overrides = entry.get("set", {})
        if not isinstance(overrides, dict):
            raise BuildError(
                "invalid-override", f"{label}: set must be an object")
        resolved = {}
        for key, value in overrides.items():
            root, target, leaf = _validate_override_key(
                key, stage_ids, base_section, label)
            verb = base_section if root == "base" else stage_ids[target].verb
            _check_type(_check_arg_key(verb, leaf, f"{label}: {key}"),
                        leaf, value, f"{label}: {key}")
            resolved[key] = value
        variants.append(Variant(id=variant_id, overrides=resolved))
    return tuple(variants)


def load_build_plan(plan_path) -> BuildPlan:
    """Read and validate one ``ted-build-plan/1`` document (section 4.1).

    Raises ``BuildError`` (exit 2) for every failure: ``input-missing`` for
    an unreadable file and the section 4.3 plan classes for its contents.
    """
    path = Path(plan_path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise BuildError("input-missing", f"cannot read build plan {path}: {exc}")
    try:
        doc = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise BuildError("invalid-build-plan", f"build plan is not JSON: {exc}")
    if not isinstance(doc, dict):
        raise BuildError("invalid-build-plan", "build plan must be a JSON object")
    if doc.get("schema") != BUILD_PLAN_SCHEMA:
        raise BuildError(
            "invalid-build-plan",
            f"build plan schema must be exactly {BUILD_PLAN_SCHEMA}")
    extra = sorted(set(doc) - set(_ROOT_KEYS))
    if extra:
        raise BuildError(
            "invalid-build-plan", f"unknown plan keys: {', '.join(extra)}")
    for key in ("name", "base", "stages"):
        if key not in doc:
            raise BuildError("invalid-build-plan", f"plan is missing {key}")
    name = _check_name(doc["name"], "name")
    base_section, base_args = _validate_base(doc["base"], "base")
    stages = _validate_stages(doc["stages"], "stages")
    variants = _validate_variants(
        doc.get("variants"), stages, base_section, "variants")
    return BuildPlan(
        path=path, sha256=hashlib.sha256(raw).hexdigest(),
        directory=path.resolve().parent, name=name, base_section=base_section,
        base_args=base_args, stages=stages, variants=variants)


# ------------------------------------------------------------- the batch


@dataclass(frozen=True)
class BuildResult:
    """One batch outcome: the ``ted-build-receipt/1`` and its verdict.

    ``failed`` is true when any attempted variant refused, failed a gate or
    failed to install -- the CLI's exit 1 (section 4.3).
    """
    receipt: dict
    failed: bool


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _signature(value) -> str:
    """A stable cache key for one already-validated args object."""
    return json.dumps(value, sort_keys=True, default=str)


def _effective(args: dict, overrides: dict, prefix: str) -> dict:
    """``args`` with this variant's overrides for ``prefix`` applied.

    An override REPLACES one argument; it never reaches inside a referenced
    file (section 4.1).
    """
    resolved = dict(args)
    for key, value in overrides.items():
        root, target, leaf = key.split(".")
        if f"{root}.{target}" == prefix:
            resolved[leaf] = value
    return resolved


def _parse_sites(values, where: str) -> tuple:
    """The land skirmish anchors: repeatable ``X,Y`` in world units."""
    sites = []
    for text in values:
        parts = text.split(",")
        if len(parts) != 2:
            raise BuildError(
                "invalid-arguments", f"{where}: site entries are X,Y world units")
        try:
            sites.append((float(parts[0]), float(parts[1])))
        except ValueError:
            raise BuildError(
                "invalid-arguments", f"{where}: site components must be numbers")
    return tuple(sites)


class _Batch:
    """Preflight and execution state for one ``run_build`` call.

    Every cache here exists so section 4.2's read-once rule holds: each
    referenced input is read, hashed, parsed and validated ONCE and the
    resulting ``arguments`` object is reused for the whole batch, and each
    distinct canvas base is planned and minted once.
    """

    def __init__(self, plan: BuildPlan, out_dir: Path, *, dry_run: bool):
        self.plan = plan
        self.out_dir = out_dir
        self.dry_run = dry_run
        self.inputs: dict = {}          # realpath -> receipt row
        self._arguments: dict = {}      # (verb, signature) -> arguments object
        self._bases: dict = {}          # signature -> (base bytes, base kind)

    # -- inputs ------------------------------------------------------------

    def resolve_path(self, value: str) -> Path:
        """A path-valued key resolves against the plan file's directory."""
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = self.plan.directory / candidate
        return candidate

    def record_input(self, value: str, where: str) -> Path:
        """Read + hash one referenced input once, for the receipt's ``inputs``.

        The slice A loader parses and validates the same file afterwards;
        this read is what gives a missing file the ``input-missing`` class
        before any verb-specific loader message.
        """
        path = self.resolve_path(value)
        key = os.path.realpath(path)
        if key not in self.inputs:
            try:
                raw = path.read_bytes()
            except OSError as exc:
                raise BuildError(
                    "input-missing", f"{where}: cannot read {path}: {exc}")
            self.inputs[key] = {"path": str(path), "sha256": _digest(raw),
                                "bytes": len(raw)}
        return path

    def record_args_inputs(self, verb: str, args: dict, where: str) -> None:
        for key, value in args.items():
            if ARG_TABLE[verb][key].path:
                self.record_input(value, f"{where}: {key}")

    # -- the base ----------------------------------------------------------

    def base_bytes(self, args: dict, where: str) -> tuple:
        """``(base_bytes, kind)`` for one variant's resolved base args.

        A canvas base is planned and MINTED once per distinct base args
        (section 4.2) and the product cached; a map base is copied, never
        edited in place. Both happen in preflight, so a canvas refusal --
        including ``canvas-mint-unverified`` when the write flag is False --
        refuses the whole batch with exit 2 before anything is written.
        """
        signature = _signature(args)
        section = self.plan.base_section
        self.record_args_inputs(section, args, where)
        if signature in self._bases:
            return self._bases[signature]
        if section == "map":
            raw = self.resolve_path(args["path"]).read_bytes()
        else:
            raw = self._mint_canvas(args, where)
        planned = (raw, self._base_kind(raw, args, where))
        self._bases[signature] = planned
        return planned

    def _base_kind(self, raw: bytes, args: dict, where: str) -> str:
        if self.plan.base_section == "canvas":
            return args["kind"]
        try:
            kind = ted_populate.header_kind(parse(raw))
        except TedParseError as exc:
            raise BuildError(
                "stage-input-invalid", f"{where}: base map does not parse: {exc}")
        except ted_populate.PopulateRefusal as exc:
            raise BuildError(
                "stage-input-invalid",
                f"{where}: base map header is unreadable: {exc}",
                exc.error_class)
        if kind is None:
            raise BuildError(
                "stage-input-invalid", f"{where}: base map has no land/space kind")
        return kind

    def _mint_canvas(self, args: dict, where: str) -> bytes:
        template = self.resolve_path(args["template"])
        try:
            raw, arguments = ted_stages.load_canvas_arguments(
                template, kind=args["kind"], mode=args.get("mode", "new"),
                patches=args.get("patches"), dims=args.get("dims"),
                extent=args.get("extent"), light=args.get("light", "ff"),
                rim=args.get("rim", "clear"),
                allow_large=args.get("allow-large", False))
        except OSError as exc:
            raise BuildError(
                "input-missing", f"{where}: cannot read {template}: {exc}")
        result = ted_stages.stage_canvas(raw, arguments, dry_run=self.dry_run)
        if result.staged_bytes is None:
            raise BuildError(
                "stage-input-invalid",
                f"{where}: canvas base refused"
                + (f" ({result.error_class})" if result.error_class else "")
                + f": {result.message}",
                result.error_class)
        return result.staged_bytes

    # -- stage arguments ---------------------------------------------------

    def stage_arguments(self, stage: Stage, args: dict, kind: str, where: str):
        """The slice A ``arguments`` object for one resolved stage.

        Cached on the resolved args so two variants sharing a stage's
        arguments load, hash, parse and validate its inputs once.
        """
        signature = _signature({"kind": kind, "args": args})
        cached = self._arguments.get((stage.verb, signature))
        if cached is not None:
            return cached
        self.record_args_inputs(stage.verb, args, where)
        arguments = self._load_stage_arguments(stage, args, kind, where)
        self._arguments[(stage.verb, signature)] = arguments
        return arguments

    def _load_stage_arguments(self, stage: Stage, args: dict, kind: str,
                              where: str):
        verb = stage.verb
        try:
            if verb in _TERRAIN_VERBS:
                return ted_stages.load_terrain_plan(
                    verb, self.resolve_path(args["plan"]), verb)
            if verb == "populate":
                return self._populate_arguments(args, kind, where)
            if verb == "apply":
                return ted_stages.load_apply_editset(
                    self.resolve_path(args["editset"]), kind=kind)
            return self._skirmish_arguments(args, kind, where)
        except (ted_populate.PlanError, ted_templates.TemplateIndexError,
                ted_stages.InvalidEditSet) as exc:
            error_class = getattr(exc, "error_class", None)
            # Section 4.3 lists these three plan classes in their own right;
            # every other loader class is wrapped as stage-input-invalid.
            if error_class in ("seed-inert", "invalid-seed", "invalid-number"):
                raise BuildError(error_class, f"{where}: {exc}")
            raise BuildError(
                "stage-input-invalid", f"{where}: {exc}", error_class)
        except OSError as exc:
            raise BuildError("input-missing", f"{where}: {exc}")

    def _populate_arguments(self, args: dict, kind: str, where: str):
        plan = ted_stages.load_populate_plan(self.resolve_path(args["plan"]))
        if "seed" in args:
            plan = ted_populate.override_seed(plan, args["seed"])
        return ted_stages.load_populate_index(
            str(self.resolve_path(args["templates"])), "populate",
            plan=plan, kind=kind)

    def _skirmish_arguments(self, args: dict, kind: str, where: str):
        names = args.get("names")
        extra_names = ted_stages.load_skirmish_names(
            None if names is None else self.resolve_path(names))
        if kind == "space":
            # Design section 5.2: the template index and the layout are
            # loaded ONCE here, in preflight, like every other stage input;
            # `num-players` omitted means the layout's team count.
            return ted_stages.SkirmishArguments(
                donor=b"", extra_names=extra_names, sites=(), scale=None,
                name=args.get("name"), num_players=args.get("num-players"),
                levels=args.get("levels", ted_skirmish.DEFAULT_LEVELS),
                game_types=args.get("game-types",
                                    ted_skirmish.DEFAULT_GAME_TYPES),
                kind="space",
                index=ted_stages.load_skirmish_index(
                    str(self.resolve_path(args["templates"]))),
                layout=ted_stages.load_skirmish_layout(
                    self.resolve_path(args["layout"])))
        return ted_stages.SkirmishArguments(
            donor=ted_stages.load_skirmish_donor(
                self.resolve_path(args["donor"])),
            extra_names=extra_names,
            sites=_parse_sites(args["site"], where),
            scale=args.get("scale", 1.0),
            name=args.get("name"),
            num_players=args.get("num-players",
                                 ted_skirmish.DEFAULT_NUM_PLAYERS),
            levels=args.get("levels", ted_skirmish.DEFAULT_LEVELS),
            game_types=args.get("game-types", ted_skirmish.DEFAULT_GAME_TYPES))


def _stage_kind(stage: Stage, args: dict, base_kind: str, where: str) -> str:
    """Section 4.1: `kind` defaults to the base's header kind, and an
    explicit one that contradicts the base is a preflight refusal."""
    kind = args.get("kind")
    if kind is not None and kind != base_kind:
        raise BuildError(
            "invalid-arguments",
            f"{where}: kind {kind!r} contradicts the base's kind {base_kind!r}")
    return base_kind


def _check_skirmish_args(args: dict, kind: str, where: str) -> None:
    """The land/space pairing rule and its required pair (sections 4.1, 5.2)."""
    for key in _SKIRMISH_REJECTED[kind]:
        if key in args:
            raise BuildError(
                "invalid-arguments",
                f"{where}: {key} does not apply to a {kind} skirmish-enable")
    for key in _SKIRMISH_REQUIRED[kind]:
        if key not in args:
            raise BuildError(
                "missing-argument",
                f"{where}: a {kind} skirmish-enable needs {key}")


def _stage_call(verb: str, input_bytes: bytes, arguments, *, dry_run: bool):
    """Run one stage's slice A kernel, resolved at call time."""
    if verb in _TERRAIN_VERBS:
        return ted_stages.stage_terrain(
            verb, input_bytes, arguments, dry_run=dry_run)
    if verb == "populate":
        return ted_stages.stage_populate(input_bytes, arguments, dry_run=dry_run)
    if verb == "apply":
        return ted_stages.stage_apply(input_bytes, arguments, dry_run=dry_run)
    return ted_stages.stage_skirmish(input_bytes, arguments, dry_run=dry_run)


@dataclass
class _Planned:
    """One selected variant, fully resolved by preflight."""
    variant: Variant
    base: bytes
    stages: tuple           # ((Stage, arguments), ...)
    out_path: Path
    existed: str | None     # the pre-existing file's sha256, under --force


def _resolve_outputs(batch: _Batch, planned: list, out_dir: Path, *,
                     force: bool, report) -> None:
    """Section 4.2's output resolution: inside --out-dir by realpath, unique
    case-insensitively, aliasing no input and not the report, and -- without
    --force -- not already present."""
    root = os.path.realpath(out_dir)
    # The build plan itself counts as an input: no output may overwrite it.
    inputs = set(batch.inputs) | {os.path.realpath(batch.plan.path)}
    seen: dict = {}
    for item in planned:
        resolved = os.path.realpath(item.out_path)
        if os.path.dirname(resolved) != root:
            raise BuildError(
                "invalid-arguments",
                f"variant {item.variant.id!r}: {item.out_path} resolves "
                f"outside --out-dir")
        folded = resolved.lower()
        if folded in seen:
            raise BuildError(
                "output-collision",
                f"variants {seen[folded]!r} and {item.variant.id!r} resolve "
                f"to the same output {item.out_path}")
        seen[folded] = item.variant.id
        if resolved in inputs:
            raise BuildError(
                "output-aliases-input",
                f"variant {item.variant.id!r}: {item.out_path} is also a "
                f"plan input")
        if report is not None and resolved == os.path.realpath(report):
            raise BuildError(
                "invalid-report-path",
                f"--report resolves to the output of variant {item.variant.id!r}")
        if item.out_path.exists():
            if not force:
                raise BuildError(
                    "output-exists",
                    f"{item.out_path} exists; pass --force to overwrite it")
            item.existed = _digest(item.out_path.read_bytes())


def _check_report_path(batch: _Batch, report) -> None:
    """``--report`` may alias neither the build plan nor any input."""
    if report is None:
        return
    resolved = os.path.realpath(report)
    if resolved == os.path.realpath(batch.plan.path) or resolved in batch.inputs:
        raise BuildError(
            "invalid-report-path", "--report resolves to a build plan input")


def _preflight(plan: BuildPlan, out_dir: Path, *, only, dry_run, force,
               allow_many, report) -> tuple:
    """Everything section 4.2 does before any variant runs; any failure is a
    ``BuildError`` (exit 2) and nothing is written."""
    if not out_dir.is_dir():
        raise BuildError("out-dir-missing", f"--out-dir {out_dir} does not exist")
    if len(plan.variants) > MAX_VARIANTS and not allow_many:
        raise BuildError(
            "too-many-variants",
            f"{len(plan.variants)} variants exceed {MAX_VARIANTS}; pass "
            "--allow-many")
    selected = plan.variants
    if only:
        known = {variant.id for variant in plan.variants}
        unknown = [item for item in only if item not in known]
        if unknown:
            raise BuildError(
                "unknown-variant", f"--only names no such variant: "
                f"{', '.join(sorted(unknown))}")
        wanted = set(only)
        selected = tuple(v for v in plan.variants if v.id in wanted)

    batch = _Batch(plan, out_dir, dry_run=dry_run)
    planned = []
    for variant in selected:
        where = f"variant {variant.id!r}"
        base_args = _effective(
            plan.base_args, variant.overrides, f"base.{plan.base_section}")
        base, base_kind = batch.base_bytes(base_args, where)
        rows = []
        for stage in plan.stages:
            label = f"{where} stage {stage.id!r}"
            args = _effective(stage.args, variant.overrides, f"stages.{stage.id}")
            kind = (_stage_kind(stage, args, base_kind, label)
                    if stage.verb in _KIND_VERBS else base_kind)
            if stage.verb == "skirmish-enable":
                _check_skirmish_args(args, kind, label)
            rows.append((stage, batch.stage_arguments(stage, args, kind, label)))
        planned.append(_Planned(
            variant=variant, base=base, stages=tuple(rows),
            out_path=out_dir / f"{plan.name}-{variant.id}.ted", existed=None))

    _check_report_path(batch, report)
    _resolve_outputs(batch, planned, out_dir, force=force, report=report)
    return batch, planned


def _run_variant(item: _Planned, *, dry_run: bool, staged_sink=None) -> dict:
    """One variant, sequentially and in memory (section 4.2).

    Returns its receipt row. A refusal or gate failure fails THAT variant
    with the stage id and the verb's class; nothing is written for it, and a
    pre-existing file of that name is left untouched and recorded ``stale``.

    ``staged_sink`` is the read-only observation seam ``ted_build_evidence``
    needs (section 6): when given, it is called ``(variant id, staged bytes)``
    for every variant that passes the final gate, just before the install
    decision. It changes neither the receipt nor any other behaviour.
    """
    row = {
        "id": item.variant.id,
        "set": dict(item.variant.overrides),
        "stages": [],
        "output": None,
        "output_sha256": None,
        "promoted": False,
        "stale": False,
        "overwritten_sha256": None,
        "error_stage": None,
        "error_class": None,
        "message": None,
    }
    current = item.base
    for stage, arguments in item.stages:
        result = _stage_call(
            stage.verb, current, arguments, dry_run=dry_run)
        staged = result.staged_bytes
        row["stages"].append({
            "id": stage.id,
            "verb": stage.verb,
            "input_sha256": _digest(current),
            "output_sha256": None if staged is None else _digest(staged),
            "error_class": result.error_class,
            "receipt": result.receipt,
        })
        if staged is None:
            row["error_stage"] = stage.id
            # A classless exit 2 is an input that did not parse; here the
            # input is the previous stage's own output.
            row["error_class"] = result.error_class or "stage-input-invalid"
            row["message"] = result.message
            row["stale"] = item.existed is not None
            return row
        current = staged

    # The final gate is not a repeat of the per-stage ones: it proves the
    # WHOLE composed chain left the base's degradation count unchanged
    # (section 4.2).
    try:
        ted_populate.kernel_gate(item.base, current)
    except ted_populate.PopulateRefusal as exc:
        row["error_class"] = exc.error_class
        row["message"] = str(exc)
        row["stale"] = item.existed is not None
        return row

    row["output"] = str(item.out_path)
    row["output_sha256"] = _digest(current)
    if staged_sink is not None:
        staged_sink(item.variant.id, current)
    if dry_run:
        return row
    try:
        ted_edit.install(item.out_path, current, backup=False)
    except ted_edit.TedEditError as exc:
        row["error_class"] = "promotion-failure"
        row["message"] = str(exc)
        row["output"] = None
        row["output_sha256"] = None
        row["stale"] = item.existed is not None
        return row
    row["promoted"] = True
    row["overwritten_sha256"] = item.existed
    return row


def run_build(plan_path, out_dir, *, only=None, dry_run=False, force=False,
              fail_fast=False, allow_many=False, report=None,
              staged_sink=None) -> BuildResult:
    """Build every selected variant of one plan (design section 4).

    Raises ``BuildError`` for every preflight class (exit 2, nothing run and
    nothing written) and otherwise returns the ``ted-build-receipt/1`` plus
    the batch verdict. ``dry_run`` runs every stage and gate, ignores the
    write flags exactly as the verbs' dry-runs do, and installs nothing.

    ``staged_sink`` (defaulted, additive) observes each passing variant's
    staged bytes for ``ted_build_evidence`` (section 6); it changes nothing
    else and the CLI never passes it.
    """
    out_dir = Path(out_dir)
    plan = load_build_plan(plan_path)
    batch, planned = _preflight(
        plan, out_dir, only=only, dry_run=dry_run, force=force,
        allow_many=allow_many, report=report)

    rows = []
    failed = False
    for item in planned:
        row = _run_variant(item, dry_run=dry_run, staged_sink=staged_sink)
        rows.append(row)
        if row["error_class"] is not None:
            failed = True
            if fail_fast:
                break

    receipt = {
        "schema": BUILD_RECEIPT_SCHEMA,
        "plan": {"path": str(plan.path), "sha256": plan.sha256},
        "name": plan.name,
        "out_dir": str(out_dir),
        "dry_run": bool(dry_run),
        "force": bool(force),
        "fail_fast": bool(fail_fast),
        "inputs": list(batch.inputs.values()),
        "variants": rows,
    }
    return BuildResult(receipt=receipt, failed=failed)
