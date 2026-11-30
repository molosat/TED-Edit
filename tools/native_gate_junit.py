"""Write the native runner's file and tier verdicts as JUnit XML for the gate.

Native pytest processes keep their audited configuration and evidence format.
"""

from __future__ import annotations

import re
from pathlib import Path
from xml.etree import ElementTree

INVALID_XML = re.compile(r"[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


class NativeJUnit:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.suite: ElementTree.Element = ElementTree.Element("testsuite", name="TED-Edit natives")
        self.failed_files = 0

    def record(self, label: str, problems: list[str]) -> None:
        case: ElementTree.Element = ElementTree.SubElement(
            self.suite, "testcase", classname="TED-Edit natives", name=label
        )
        if problems:
            self.failed_files += 1
            failure: ElementTree.Element = ElementTree.SubElement(
                case, "failure", message=INVALID_XML.sub("", problems[0])
            )
            failure.text = INVALID_XML.sub("", "\n".join(problems))

    def write(self, accounting: dict[str, int], elapsed_seconds: float) -> None:
        properties: ElementTree.Element = ElementTree.Element("properties")
        for name, total in sorted(accounting.items()):
            ElementTree.SubElement(properties, "property", name=name, value=str(total))
        self.suite.set("tests", str(len(self.suite)))
        self.suite.set("failures", str(self.failed_files))
        self.suite.set("errors", "0")
        self.suite.set("skipped", "0")
        self.suite.set("time", f"{elapsed_seconds:.3f}")
        self.suite.insert(0, properties)
        ElementTree.ElementTree(self.suite).write(self.path, encoding="utf-8", xml_declaration=True)
