"""A recording host for the import and export controller's headless tests
(Phase 8 M7): background jobs are recorded and run in the order a test
chooses; the options dialogs answer from a queue (a value, or a callable
taking the dialog's argument)."""

import gc
import hashlib
import weakref

import numpy as np

from tededit import grey_images, kernel
from tededit.controllers import Controllers
from tededit.controllers.base import Prompts
from tededit.session import Session


class Host:
    def __init__(self):
        self.jobs = []
        self.game_generation = 0
        self.dialogs = []          # (dialog name, argument)
        self.answers = {}          # dialog name -> list of answers

    def run_background(self, name, operation, deliver):
        # As the window: only a weak reference to the delivery is kept.
        self.jobs.append((name, operation, weakref.WeakMethod(deliver)))
        return name

    def _dialog(self, name, argument):
        self.dialogs.append((name, argument))
        queue = self.answers.get(name) or [None]
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        return answer(argument) if callable(answer) else answer

    def height_import_dialog(self, info):
        return self._dialog("height", info)

    def mask_import_dialog(self, image):
        return self._dialog("mask", image)

    def region_import_dialog(self, source, target):
        return self._dialog("region", (source, target))

    def take(self, name=None):
        """Remove and return the oldest job (named ``name`` when given)."""
        for index, job in enumerate(self.jobs):
            if name is None or job[0] == name:
                return self.jobs.pop(index)
        raise AssertionError(f"no job {name!r} in {[job[0] for job in self.jobs]}")


def run(job):
    """Run a recorded job as the window does: its result, or the exception
    it raised, goes to its delivery."""
    _name, operation, deliver = job
    try:
        result = operation()
    except Exception as exc:
        result = exc
    if isinstance(deliver, weakref.WeakMethod):
        gc.collect()           # what only the weak reference held is gone, as in the window
        deliver = deliver()
        if deliver is None:
            return None
    return deliver(result)


def drain(host):
    """Run jobs in order until none is left (each delivery may queue more)."""
    while host.jobs:
        run(host.jobs.pop(0))


def make_hub(document, host=None):
    hub = Controllers(Session(), host=host, prompts=Prompts())
    hub.session.set_document("map", document)
    hub.configure_tools(document, kernel.known_passability_codes())
    return hub


def collect(hub):
    found = []
    for controller in hub.all():
        controller.status.connect(lambda level, text: found.append((level, text)))
    return found


def digest(document):
    return hashlib.sha256(document.preview_bytes).hexdigest()


def state(document):
    """What a refusal must leave unchanged: the bytes, the history, the dirty flag."""
    return digest(document), len(document.history.labels), document.dirty


def write_png16(path, values):
    path.write_bytes(grey_images.encode_png16(np.asarray(values, dtype=np.uint16)))
    return path
