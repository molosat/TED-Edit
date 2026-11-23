"""The identity scan: finds the Windows user name, the home path or the machine name in texts
and paths a journey recorded, and redacts them, so a report that may be shared never carries
them. Findings name the identity by its kind ("user name"), never by its value. It reads no
record itself; supervisor.py gives it the record's values and fails the run on a finding."""

from __future__ import annotations

import os
import platform
import re

# Longest part of a text quoted in a finding.
EXCERPT_MAX_CHARS = 120
EXCERPT_ELLIPSIS = "..."
# A shorter user or machine name (e.g. "ed") would match inside ordinary words, so it only
# matches as a whole word or path part.
WHOLE_WORD_BELOW_CHARS = 5
# Either slash separates path parts: Qt shows Windows paths with "/".
PATH_SEPARATOR_PATTERN = r"[\\/]"
NOT_WORD_CHARACTER_BEFORE = r"(?<![0-9A-Za-z])"
NOT_WORD_CHARACTER_AFTER = r"(?![0-9A-Za-z])"
# Values under keys ending in this are content hashes (document_sha256, saved_file_sha256):
# hex digits that a hex-looking user or machine name could match by chance. They are neither
# scanned nor redacted.
HASH_KEY_SUFFIX = "_sha256"


def identity_values() -> dict[str, str]:
    """{kind: value} for this machine, home path first: it contains the user name, and the
    more specific kind names a finding better. Kinds with no value are left out."""
    candidates: dict[str, str] = {
        "home path": os.environ.get("USERPROFILE", ""),
        "user name": os.environ.get("USERNAME", ""),
        "machine name": os.environ.get("COMPUTERNAME", "") or platform.node(),
    }
    return {kind: value for kind, value in candidates.items() if value}


def identity_patterns(identities: dict[str, str] | None = None) -> dict[str, re.Pattern[str]]:
    """{kind: case-insensitive pattern} for each identity, in identity_values' order."""
    patterns: dict[str, re.Pattern[str]] = {}
    for kind, value in (identities or identity_values()).items():
        body: str = PATH_SEPARATOR_PATTERN.join(re.escape(part) for part in re.split(PATH_SEPARATOR_PATTERN, value))
        if len(value) < WHOLE_WORD_BELOW_CHARS:
            body = f"{NOT_WORD_CHARACTER_BEFORE}{body}{NOT_WORD_CHARACTER_AFTER}"
        patterns[kind] = re.compile(body, re.IGNORECASE)
    return patterns


def scan_identity(texts: list[str], paths: list[str]) -> list[str]:
    """One finding per text or path that holds an identity, e.g.
    ``visible text shows the user name: 'Saved to D:\\<user name>\\map.ted'``."""
    patterns: dict[str, re.Pattern[str]] = identity_patterns()
    findings: list[str] = []
    for where, candidates in (("visible text", texts), ("path", paths)):
        for candidate in candidates:
            kind: str | None = next((kind for kind, pattern in patterns.items() if pattern.search(candidate)), None)
            if kind is not None:
                findings.append(f"{where} shows the {kind}: '{redacted_excerpt(candidate, patterns)}'")
    return findings


def redact_identities(text: str, patterns: dict[str, re.Pattern[str]] | None = None) -> str:
    """``text`` with every identity replaced by its kind in angle brackets."""
    redacted: str = text
    for kind, pattern in (patterns or identity_patterns()).items():
        redacted = pattern.sub(f"<{kind}>", redacted)
    return redacted


def redact_json_values(value: object, patterns: dict[str, re.Pattern[str]] | None = None) -> object:
    """A copy of a JSON value with identities redacted in every string value; keys are kept."""
    patterns = patterns or identity_patterns()
    if isinstance(value, str):
        return redact_identities(value, patterns)
    if isinstance(value, dict):
        return {key: item if is_hash_key(key) else redact_json_values(item, patterns) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_json_values(item, patterns) for item in value]
    return value


def collect_json_strings(value: object) -> list[str]:
    """Every string value in a JSON value, keys left out."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for key, item in value.items() if not is_hash_key(key) for text in collect_json_strings(item)]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in collect_json_strings(item)]
    return []


def is_hash_key(key: object) -> bool:
    return isinstance(key, str) and key.endswith(HASH_KEY_SUFFIX)


def redacted_excerpt(text: str, patterns: dict[str, re.Pattern[str]]) -> str:
    redacted: str = redact_identities(text, patterns)
    if len(redacted) <= EXCERPT_MAX_CHARS:
        return redacted
    return redacted[:EXCERPT_MAX_CHARS - len(EXCERPT_ELLIPSIS)] + EXCERPT_ELLIPSIS
