"""One background request's identity, shared by the
analysis overlays and the import and export controller (Phase 8 M7).
Qt-free."""


class Request:
    """One background request's identity, taken when it starts (a review
    an earlier run): its serial, the document and the inputs it read. The host
    keeps only a weak reference to ``deliver``, so the controller holds
    each layer's latest request; ``deliver`` hands the worker's result, or
    its failure, to the layer's handler with this identity, and the handler
    judges both by the same freshness check: an older request's failure is
    as stale as its result would be."""

    __slots__ = ("handler", "serial", "document", "inputs", "__weakref__")

    def __init__(self, handler, serial, document, inputs=None):
        self.handler, self.serial, self.document, self.inputs = handler, serial, document, inputs

    def deliver(self, result):
        return self.handler(result, self)
