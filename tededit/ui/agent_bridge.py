"""Opt-in local agent endpoint; snapshot workers never mutate the editor document."""

from __future__ import annotations

import json
import logging
import os
import secrets
import weakref
from collections.abc import Callable
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from pathlib import Path
from functools import partial
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QCoreApplication, QObject, QTimer, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket

from tededit import collector, generators, headless
from tededit.agent.bridge_protocol import (
    CHANGED_MAP,
    CLOSED_MAP,
    ENDPOINT_FILENAME,
    Endpoint,
    LineDecoder,
    MapState,
    Reply,
    Request,
    encode_frame,
    endpoint_directory,
    result_to_wire,
)
from tededit.agent.registry import (
    TOOLS,
    AgentContext,
    AgentToolError,
    SaveOptions,
    ToolSpec,
    _run_spec,
    _validate,
)
from tededit.agent.results import ToolResult
from tededit.agent.staged import (
    CachedObjectGeometry, Footprint, Occupancy, StagedTool, apply_staged_tool, detach_context, stage_tool,
)
from tededit.agent.tools_render import register_render_tools
from tededit.agent.tools_environment import read_environment_preset
from tededit.document import ENTRY_KEPT, NO_ENTRY_KEPT, MapDocument, SaveResult
from tededit.templates import TemplateProvider

from .timers import call_later

if TYPE_CHECKING:
    from .main_window import MainWindow

TOKEN_ENTROPY_BYTES = 32
ENDPOINT_FILE_MODE = 0o600
WORKER_POLL_MS = 10
WORKER_SHUTDOWN_TIMEOUT_SECONDS = 2.0
MAX_AGENT_GUI_STALL_SECONDS = 2.0
MAX_RECOMPUTES = 1
LIVE_CAPTURE_TIMEOUT_SECONDS = 10.0
CAPTURE_WAIT_SECONDS = 0.05
LOGGER: logging.Logger = logging.getLogger(__name__)


class _WorkerCollectionRelease(QObject):
    def __init__(self, owner_id: int, workers: list[Thread], shutdown: _CancelledWorkerShutdown) -> None:
        super().__init__(shutdown)
        self._owner_id: int = owner_id
        self.workers: list[Thread] = workers
        call_later(WORKER_POLL_MS, self, self._release_when_workers_exit)

    def _release_when_workers_exit(self) -> None:
        if any(worker.is_alive() for worker in self.workers):
            call_later(WORKER_POLL_MS, self, self._release_when_workers_exit)
            return
        self.return_collection()

    def return_collection(self) -> None:
        collector.return_automatic_collection(self._owner_id)
        self.deleteLater()


class _CancelledWorkerShutdown(QObject):
    """One per application, with pending worker groups as its Qt children."""

    def __init__(self, application: QCoreApplication) -> None:
        super().__init__(application)
        self._register_handlers(application)

    def _register_handlers(self, application: QCoreApplication) -> None:
        application.aboutToQuit.connect(self._on_application_about_to_quit)

    def _on_application_about_to_quit(self) -> None:
        # The last window can close before the next poll, so all groups share one quit budget.
        deadline_seconds: float = monotonic() + WORKER_SHUTDOWN_TIMEOUT_SECONDS
        pending_groups: list[_WorkerCollectionRelease] = self.findChildren(_WorkerCollectionRelease)
        workers: list[Thread] = [worker for group in pending_groups for worker in group.workers]
        for worker in workers:
            worker.join(timeout=max(0.0, deadline_seconds - monotonic()))
        running_worker_names: list[str] = [worker.name for worker in workers if worker.is_alive()]
        if running_worker_names:
            LOGGER.error(
                "Agent workers still running after %.1f seconds at shutdown: %s. "
                "Automatic collection remains disabled.",
                WORKER_SHUTDOWN_TIMEOUT_SECONDS,
                ", ".join(running_worker_names),
            )
            return
        for group in pending_groups:
            group.return_collection()


@dataclass
class PendingOperation:
    socket: QLocalSocket
    request: Request
    document: MapDocument | None
    title: str
    cancelled: Event


@dataclass
class CaptureJob:
    camera: object
    size_px: int
    game_view: bool = False
    fog: bool = True
    outcomes: Queue[object] = dataclass_field(default_factory=Queue)



@dataclass
class PendingCall:
    socket: QLocalSocket
    request: Request
    spec: ToolSpec
    context: AgentContext
    revision: int
    cancelled: Event
    outcomes: Queue[object]
    retries: int = 0
    captures: Queue[CaptureJob] = dataclass_field(default_factory=Queue)
    capture_seconds: float = 0.0
    footprint_revision: object = None
    original_limits: bool = False
    mod_folder: Path | None = None
    worker: Thread | None = None

    @property
    def title(self) -> str:
        return self.spec.title


class AgentBridge(QObject):
    # MainWindow projects these bridge facts into both shells' indicators.
    agent_connected = Signal()
    agent_disconnected = Signal()
    agent_call_started = Signal(str)
    agent_call_finished = Signal(str)

    def __init__(self, window: MainWindow, directory: Path | None = None) -> None:
        super().__init__(window)
        self.window: MainWindow = window
        self.directory: Path = directory if directory is not None else endpoint_directory()
        self.server: QLocalServer = QLocalServer(self)
        self.server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        self.token = ""
        self._decoders: dict[QLocalSocket, LineDecoder] = {}
        self._authenticated: set[QLocalSocket] = set()
        self._save_options: dict[QLocalSocket, SaveOptions] = {}
        self._identities: weakref.WeakKeyDictionary[MapDocument, str] = weakref.WeakKeyDictionary()
        self._pending: PendingCall | PendingOperation | None = None
        self._endpoint: Endpoint | None = None
        self._reply_queues: list[tuple[QLocalSocket, Queue[bytes]]] = []
        self._workers: list[Thread] = []
        self._worker_collection_owner: int | None = None
        self._worker_timer: QTimer = QTimer(self)
        self._worker_timer.setInterval(WORKER_POLL_MS)
        self._register_handlers()

    def _register_handlers(self) -> None:
        self.server.newConnection.connect(self._on_server_connection_received)
        self.window.destroyed.connect(self._on_window_destroyed)
        self._worker_timer.timeout.connect(self._on_worker_timer_timeout)

    def _on_window_destroyed(self) -> None:
        self.stop()

    @property
    def endpoint_path(self) -> Path:
        return self.directory / ENDPOINT_FILENAME

    def start(self) -> None:
        if self.server.isListening():
            return
        pipe: str = f"tededit-agent-{os.getpid()}-{uuid4().hex}"
        self.token = secrets.token_urlsafe(TOKEN_ENTROPY_BYTES)
        if not self.server.listen(pipe):
            self.token = ""
            raise AgentToolError(self.server.errorString())
        endpoint: Endpoint = {"pipe": pipe if os.name == "nt" else self.server.fullServerName(),
                              "token": self.token, "pid": os.getpid()}
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.endpoint_path.write_text(json.dumps(endpoint), encoding="utf-8")
            self.endpoint_path.chmod(ENDPOINT_FILE_MODE)
            self._endpoint = endpoint
        except OSError:
            self.server.close()
            self.endpoint_path.unlink(missing_ok=True)
            raise

    def stop(self) -> None:
        try:
            if self._pending is not None:
                self._pending.cancelled.set()
                self._finish_call(self._pending)
            for connection in tuple(self._decoders):
                connection.abort()
            self._remove_owned_endpoint()
        finally:
            self.server.close()
            self._endpoint = None
            self.token = ""
            self._authenticated.clear()
            self._save_options.clear()
            self._decoders.clear()
            self._reply_queues.clear()
            self._stop_tracking_workers()

    def _start_worker(self, worker: Thread) -> Thread:
        if self._worker_collection_owner is None:
            self._worker_collection_owner = collector.take_automatic_collection()
            self._worker_timer.start()
        worker.start()
        self._workers.append(worker)
        return worker

    def _on_worker_timer_timeout(self) -> None:
        self._workers = [worker for worker in self._workers if worker.is_alive()]
        if not self._workers:
            self._stop_tracking_workers()

    def _stop_tracking_workers(self) -> None:
        owner_id: int | None = self._worker_collection_owner
        if owner_id is None:
            return
        self._worker_timer.stop()
        workers: list[Thread] = [worker for worker in self._workers if worker.is_alive()]
        self._workers.clear()
        self._worker_collection_owner = None
        if workers:
            # The application keeps polling on the GUI thread after the bridge is destroyed.
            application: QCoreApplication | None = QCoreApplication.instance()
            assert application is not None, "The agent bridge requires a Qt application"
            shutdown: _CancelledWorkerShutdown | None = application.findChild(_CancelledWorkerShutdown)
            if shutdown is None:
                shutdown = _CancelledWorkerShutdown(application)
            _WorkerCollectionRelease(owner_id, workers, shutdown)
        else:
            collector.return_automatic_collection(owner_id)

    def _remove_owned_endpoint(self) -> None:
        if self._endpoint is None:
            return
        try:
            published: os.stat_result = self.endpoint_path.stat()
            contents: object = json.loads(self.endpoint_path.read_text(encoding="utf-8"))
            current: os.stat_result = self.endpoint_path.stat()
            # Reading may change access time; only identity and content changes indicate replacement.
            is_same_file: bool = (published.st_dev, published.st_ino, published.st_size, published.st_mtime_ns) == (
                current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)
            if contents == self._endpoint and is_same_file:
                self.endpoint_path.unlink()
        except (OSError, ValueError, UnicodeError) as error:
            LOGGER.warning("Agent endpoint cleanup failed: %s", error)

    def _on_server_connection_received(self) -> None:
        while self.server.hasPendingConnections():
            connection: QLocalSocket = self.server.nextPendingConnection()
            self._decoders[connection] = LineDecoder()
            # Socket listeners are registered together when each connection arrives.
            connection.readyRead.connect(self._on_socket_bytes_received)
            connection.disconnected.connect(self._on_socket_disconnected)

    def _on_socket_disconnected(self) -> None:
        connection: QLocalSocket = cast(QLocalSocket, self.sender())
        self._decoders.pop(connection, None)
        was_connected: bool = connection in self._authenticated
        self._authenticated.discard(connection)
        self._save_options.pop(connection, None)
        if self._pending is not None and self._pending.socket is connection:
            self._pending.cancelled.set()
            self._finish_call(self._pending)
        if was_connected and not self._authenticated:
            self.agent_disconnected.emit()
        connection.deleteLater()

    def _on_socket_bytes_received(self) -> None:
        connection: QLocalSocket = cast(QLocalSocket, self.sender())
        try:
            requests: list[dict[str, object]] = self._decoders[connection].feed(bytes(connection.readAll()))
            for request in requests:
                self._dispatch(connection, cast(Request, request))
        except AgentToolError as error:
            self._reply(connection, {"id": "", "ok": False, "error": str(error)})
            connection.disconnectFromServer()

    def _reply(self, connection: QLocalSocket, reply: Reply) -> None:
        if connection in self._decoders:
            connection.write(encode_frame(reply))
            connection.flush()

    def _queue_reply(self, connection: QLocalSocket, request_id: str, result: ToolResult,
                     has_committed_edit: bool) -> None:
        encoded: Queue[bytes] = Queue()

        def encode_reply() -> None:
            encoded.put(AgentBridge._encode_tool_reply(request_id, result, has_committed_edit))

        self._start_worker(Thread(target=encode_reply, daemon=True))
        self._reply_queues.append((connection, encoded))
        if len(self._reply_queues) == 1:
            call_later(WORKER_POLL_MS, self, self._deliver_replies)

    def _deliver_replies(self) -> None:
        waiting: list[tuple[QLocalSocket, Queue[bytes]]] = []
        for connection, encoded in self._reply_queues:
            if connection not in self._decoders:
                continue
            try:
                frame: bytes = encoded.get_nowait()
            except Empty:
                waiting.append((connection, encoded))
                continue
            connection.write(frame)
            connection.flush()
        self._reply_queues = waiting
        if waiting:
            call_later(WORKER_POLL_MS, self, self._deliver_replies)

    @staticmethod
    def _encode_tool_reply(request_id: str, result: ToolResult, has_committed_edit: bool) -> bytes:
        try:
            return encode_frame({"id": request_id, "ok": True, "result": result_to_wire(result)})
        except Exception as error:  # noqa: BLE001 - preserve the request and commit status on encoding failure.
            LOGGER.error("Agent reply encoding failed: %s", error)
            status: str = "The edit committed" if has_committed_edit else "No map edit committed"
            return encode_frame({"id": request_id, "ok": False, "error": f"{status}. The result could not be encoded."})

    def _reply_error(self, connection: QLocalSocket, request_id: str, error: Exception) -> None:
        reply: Reply = {"id": request_id, "ok": False, "error": str(error)}
        if isinstance(error, AgentToolError) and error.result is not None:
            reply["result"] = result_to_wire(error.result)
        self._reply(connection, reply)

    def _map_state(self) -> MapState:
        document: MapDocument | None = self.window.document
        identity: str | None = None
        if document is not None:
            identity = self._identities.setdefault(document, uuid4().hex)
        return {"document": identity, "path": str(document.path) if document is not None and document.path else None}

    def _validate_request(self, request: Request) -> None:
        for field in ("id", "token"):
            if not isinstance(request.get(field), str) or not request[field]:
                raise AgentToolError(f"Request {field} must be a nonempty string")
        if ("op" in request) == ("tool" in request):
            raise AgentToolError("Request needs exactly one op or tool")
        route: object = request.get("op", request.get("tool"))
        if not isinstance(route, str) or not route:
            raise AgentToolError("Request op or tool must be a nonempty string")
        if not isinstance(request.get("arguments"), dict):
            raise AgentToolError("Request arguments must be an object")
        if "tool" in request and not isinstance(request.get("document"), str):
            raise AgentToolError("Request document must be a string")

    def _authenticate(self, connection: QLocalSocket, request: Request) -> bool:
        token: str = request["token"]
        if not self.token or not secrets.compare_digest(token.encode("utf-8"), self.token.encode("ascii")):
            LOGGER.warning("Agent bridge refused an invalid token")
            self._reply_error(connection, request["id"], AgentToolError("Invalid agent bridge token"))
            connection.disconnectFromServer()
            return False
        if connection not in self._authenticated:
            self._authenticated.add(connection)
            if len(self._authenticated) == 1:
                self.agent_connected.emit()
        return True

    def _dispatch(self, connection: QLocalSocket, request: Request) -> None:
        request_id: str = request.get("id", "") if isinstance(request.get("id", ""), str) else ""
        try:
            self._validate_request(request)
            if not self._authenticate(connection, request):
                return
            if self._pending is not None:
                raise AgentToolError("An agent call is already running")
            if "op" in request:
                self._run_session_operation(connection, request)
            else:
                self._start_tool(connection, request)
        except Exception as error:
            self._reply_error(connection, request_id, error)

    def _start_tool(self, connection: QLocalSocket, request: Request) -> None:
        try:
            if request.get("document") != self._map_state()["document"] or self.window.document is None:
                raise AgentToolError(CLOSED_MAP)
            name: str = request["tool"]
            if name in ("render_view", "compare_views") and name not in TOOLS:
                register_render_tools()
            spec: ToolSpec | None = TOOLS.get(name)
            if name in ("save_map", "save_map_as"):
                spec = ToolSpec(name, "Save map", "Save map", self._load_session_schema(name), False, self._save_map)
            if spec is None:
                raise AgentToolError(f"Unknown tool {name!r}")
            arguments: dict[str, object] = request["arguments"]
            _validate(arguments, spec.resolve_schema(), name)
            save_options: SaveOptions = self._save_options.setdefault(connection, SaveOptions(
                self.window.controllers.session_controller.get("recompute_lighting")))
            context: AgentContext = AgentContext(self.window.document, self._read_game(self._read_mod_folder()),
                                                 self.window.template_provider, save_options)
            if name in ("render_view", "compare_views"):
                context.capture_view = self._capture_view
                context.capture_game_view = partial(self._capture_view, game_view=True)
            pending: PendingCall = PendingCall(connection, request, spec, context, context.document.revision, Event(), Queue())
            self._pending = pending
            self.agent_call_started.emit(spec.title)
            self._check_call(pending)
            if spec.stage_on_worker or spec.compute is not None:
                self._start_compute(pending)
            else:
                self._commit_call(pending, None)
        except Exception as error:
            self._reply_error(connection, request["id"], error)
            if self._pending is not None and self._pending.socket is connection:
                self._finish_call(self._pending)

    def _read_mod_folder(self) -> Path | None:
        folder: str = str(self.window.settings.value("modFolder", "") or "")
        return Path(folder) if folder else None

    def _read_game(self, mod_folder: Path | None) -> headless.Game | None:
        if self.window.game_data is None or self.window.template_provider.xml is None:
            return None
        return headless.Game(self.window.game_data, self.window.type_names,
                             self.window.template_provider.xml, mod_folder)

    def _capture_view(self, camera: object, size_px: int, *, game_view: bool = False, fog: bool = True) -> np.ndarray:
        from tededit.agent.render_host import (
            DEVICE_UNAVAILABLE_STATUSES,
            DeviceUnavailable,
        )
        from tededit.d3d.camera import EditorCamera
        from tededit.d3d.renderer import RendererError

        view: object = self.window.terrain_view
        capture: Callable[..., np.ndarray] | None = getattr(view, "capture_agent_frame", None)
        if capture is None:
            raise DeviceUnavailable("The editor's game-shader device is unavailable")
        try:
            return capture(cast(EditorCamera, camera), size_px, game_view=game_view, fog=fog)
        except RendererError as error:
            if error.status in DEVICE_UNAVAILABLE_STATUSES:
                raise DeviceUnavailable(str(error)) from error
            raise

    def _run_session_operation(self, connection: QLocalSocket, request: Request) -> None:
        operation: str = request["op"]
        arguments: dict[str, object] = request["arguments"]
        if operation not in ("hello", "close", "open", "new_land_map", "new_space_map"):
            raise AgentToolError(f"Unknown bridge operation {operation!r}")
        _validate(arguments, self._load_session_schema(operation), operation)
        pending: PendingOperation = PendingOperation(connection, request, self.window.document,
                                                     operation.replace("_", " ").title(), Event())
        self._pending = pending
        try:
            self.agent_call_started.emit(pending.title)
            result: MapState = self._session_operation(pending)
            self._reply(connection, {"id": request["id"], "ok": True, "result": result})
        finally:
            self._finish_call(pending)

    @staticmethod
    def _load_session_schema(operation: str) -> dict[str, object]:
        from tededit.agent.tools_sessions import register_session_tools

        if "new_land_map" not in TOOLS:
            register_session_tools()
        if operation == "hello":
            schema: dict[str, object] = {"type": "object", "additionalProperties": False}
        else:
            name: str = {"open": "open_map", "close": "close_map"}.get(operation, operation)
            if name not in ("open_map", "close_map", "new_land_map", "new_space_map", "save_map", "save_map_as"):
                raise AgentToolError(f"Unknown bridge operation {operation!r}")
            schema = deepcopy(TOOLS[name].input_schema)
            schema["required"] = [key for key in schema["required"] if key not in ("mode", "session")]
            schema["properties"].pop("session", None)
            if operation == "open":
                schema["required"] = ["path"]
            if "mode" in schema["properties"]:
                schema["properties"]["mode"] = {"type": "string", "enum": ["live"]}
        return schema

    def _session_operation(self, pending: PendingOperation) -> MapState:
        operation: str = pending.request["op"]
        arguments: dict[str, object] = pending.request["arguments"]
        self._check_call(pending)
        if operation in ("hello", "close"):
            return self._map_state()
        self.window._end_stroke()
        confirmed: bool = self.window._confirm_unsaved()
        self._check_call(pending)
        if not confirmed:
            raise AgentToolError("Changing the map was cancelled")
        if operation == "open":
            path: Path = Path(str(arguments["path"]))
            if path.suffix.lower() != ".ted":
                raise AgentToolError("Map paths must end in .ted")
            self.window._opening()
            document: MapDocument = MapDocument.open(path)
        elif operation == "new_land_map":
            document = MapDocument.new("land", patches=f"{arguments['width_patches']}x{arguments['height_patches']}")
            if "environment_preset" in arguments:
                game: headless.Game | None = None
                if self.window.game_data is not None:
                    game = headless.Game(self.window.game_data, self.window.type_names,
                                         self.window.template_provider.xml)
                document.load_environment_set(read_environment_preset(game, str(arguments["environment_preset"])))
        else:
            document = MapDocument.new("space", extent=f"{arguments['width']}x{arguments['height']}")
        self._check_call(pending)
        self.window.show_document(document)
        if operation == "open":
            self.window._remember(path)
        return self._map_state()

    def _start_compute(self, pending: PendingCall) -> None:
        document: MapDocument = pending.context.document
        pending.revision = document.revision
        arguments: dict[str, object] = pending.request.get("arguments", {})
        if pending.spec.stage_on_worker:
            self._start_staged_tool(pending, arguments)
            return
        captured: object | None = None
        snapshot_context: AgentContext | None = None
        if pending.spec.name in ("render_view", "compare_views"):
            def check_cancelled() -> None:
                if pending.cancelled.is_set():
                    raise AgentToolError("Agent call cancelled")

            def capture(camera: object, size_px: int, *, game_view: bool = False, fog: bool = True) -> np.ndarray:
                check_cancelled()
                job: CaptureJob = CaptureJob(camera, size_px, game_view, fog)
                pending.captures.put(job)
                while True:
                    check_cancelled()
                    try:
                        outcome: object = job.outcomes.get(timeout=CAPTURE_WAIT_SECONDS)
                    except Empty:
                        continue
                    if isinstance(outcome, Exception):
                        raise outcome
                    return cast(np.ndarray, outcome)

            snapshot_context = replace(
                pending.context, check_cancelled=check_cancelled, capture_view=capture,
                capture_game_view=partial(capture, game_view=True),
                render_diagnostics=pending.context.render_diagnostics,
            )
            worker: Thread = Thread(
                target=self._compute_review, args=(pending, snapshot_context, arguments), daemon=True,
            )
            pending.worker = self._start_worker(worker)
            call_later(WORKER_POLL_MS, self, self._poll_compute, pending)
            return
        if pending.spec.capture is not None:
            captured = pending.spec.capture(pending.context, arguments)
        else:
            # Preview bytes include object/field edits; brush planes are owned separately.
            snapshot: MapDocument = MapDocument.from_bytes(document.preview_bytes, persist_cache=False)
            for name in ("heights", "layers", "passability", "light"):
                plane: np.ndarray | None = getattr(document, name)
                setattr(snapshot, name, document._readonly(plane))
            snapshot.sidecar = document.sidecar
            snapshot.revision = document.revision
            provider: TemplateProvider = copy(pending.context.provider)
            provider.document = snapshot
            provider.names = dict(provider.names)
            provider.game = dict(provider.game)
            def check_cancelled() -> None:
                if pending.cancelled.is_set():
                    raise AgentToolError("Agent call cancelled")

            snapshot_context = replace(pending.context, document=snapshot, provider=provider,
                                       check_cancelled=check_cancelled)
        worker: Thread = Thread(target=self._compute, args=(pending, snapshot_context, captured, arguments), daemon=True)
        pending.worker = self._start_worker(worker)
        call_later(WORKER_POLL_MS, self, self._poll_compute, pending)

    def _start_staged_tool(self, pending: PendingCall, arguments: dict[str, object]) -> None:
        document: MapDocument = pending.context.document
        if document.history.stroke is not None:
            raise AgentToolError("Finish the current edit before the agent runs")
        pending.original_limits = document.original_limits
        pending.mod_folder = self._read_mod_folder()
        pending.footprint_revision = document.footprint_revision()
        types: set[int] = {record.type_crc for record in document.objects}
        footprints: dict[int, Footprint] = {
            type_crc: document.obstacle_footprint(type_crc) for type_crc in types
            if self.window._footprint_cached(type_crc)
        }
        occupancies: dict[int, Occupancy | None] = {type_crc: document.occupancy(type_crc) for type_crc in types}
        geometry: CachedObjectGeometry = CachedObjectGeometry(footprints, occupancies, pending.footprint_revision)
        cancelled: Event = pending.cancelled

        def check_cancelled() -> None:
            if cancelled.is_set():
                raise AgentToolError("Agent call cancelled")

        context: AgentContext = replace(pending.context, game=self._read_game(pending.mod_folder),
                                        provider=self.window.template_provider)
        snapshot: AgentContext = detach_context(context, geometry, check_cancelled)
        # The worker owns only Python inputs and a queue, so Stop can release the socket and window immediately.
        worker: Thread = Thread(target=self._compute_staged, args=(snapshot, pending.spec, arguments, geometry,
                                pending.outcomes), daemon=True)
        pending.worker = self._start_worker(worker)
        call_later(WORKER_POLL_MS, self, self._poll_compute, pending)

    @staticmethod
    def _compute_staged(snapshot: AgentContext, spec: ToolSpec, arguments: dict[str, object],
                        geometry: CachedObjectGeometry, outcomes: Queue[object]) -> None:
        try:
            check_cancelled: Callable[[], None] | None = snapshot.check_cancelled
            assert check_cancelled is not None, "Live snapshots have a cancellation check"
            check_cancelled()
            outcome: StagedTool | Exception = stage_tool(snapshot, spec, arguments, geometry)
            check_cancelled()
        except Exception as error:  # noqa: BLE001 - deliver the tool failure through the normal bridge path.
            outcome = error
        outcomes.put(outcome)

    @staticmethod
    def _compute_review(pending: PendingCall, context: AgentContext,
                        arguments: dict[str, object]) -> None:
        try:
            captured: object = pending.spec.capture(context, arguments)
            outcome: object = pending.spec.compute(captured)
        except Exception as error:  # noqa: BLE001 - transport tool failures across the worker boundary.
            outcome = error
        pending.outcomes.put(outcome)

    def _capture_next_view(self, pending: PendingCall) -> None:
        try:
            job: CaptureJob = pending.captures.get_nowait()
        except Empty:
            return
        started_seconds: float = monotonic()
        try:
            self._check_call(pending)
            if pending.capture_seconds >= LIVE_CAPTURE_TIMEOUT_SECONDS:
                raise AgentToolError("Live capture time limit exceeded")
            try:
                image: np.ndarray = self._capture_view(job.camera, job.size_px, game_view=job.game_view, fog=job.fog)
            finally:
                pending.capture_seconds += monotonic() - started_seconds
            if pending.capture_seconds >= LIVE_CAPTURE_TIMEOUT_SECONDS:
                raise AgentToolError("Live capture time limit exceeded during device readback")
            diagnostics: Callable[[], list[str]] | None = getattr(
                self.window.terrain_view, "agent_capture_diagnostics", None,
            )
            if diagnostics is not None:
                pending.context.render_diagnostics.extend(diagnostics())
            job.outcomes.put(image)
        except Exception as error:  # noqa: BLE001 - return device failures to the waiting worker.
            if pending.capture_seconds >= LIVE_CAPTURE_TIMEOUT_SECONDS:
                error = AgentToolError(f"Live capture time limit exceeded: {error}")
            job.outcomes.put(error)

    @staticmethod
    def _compute(pending: PendingCall, snapshot: AgentContext | None, captured: object,
                 arguments: dict[str, object]) -> None:
        try:
            outcome: object = (pending.spec.compute(captured) if pending.spec.capture is not None
                               else pending.spec.compute(snapshot, arguments))
        except Exception as error:
            outcome = error
        pending.outcomes.put(outcome)

    def _poll_compute(self, pending: PendingCall) -> None:
        if self._pending is not pending:
            return
        try:
            self._check_call(pending)
            self._capture_next_view(pending)
            worker: Thread | None = pending.worker
            assert worker is not None, "A compute poll must follow a worker launch"
            # Check liveness before reading the queue so an exiting worker's last outcome is visible.
            is_running: bool = worker.is_alive()
            try:
                outcome: object = pending.outcomes.get_nowait()
            except Empty:
                if not is_running:
                    raise AgentToolError("The agent worker exited without a result") from None
                call_later(WORKER_POLL_MS, self, self._poll_compute, pending)
                return
            document: MapDocument = pending.context.document
            if document.revision != pending.revision or self._have_staged_inputs_changed(pending):
                if pending.retries >= MAX_RECOMPUTES:
                    raise AgentToolError(CHANGED_MAP)
                pending.retries += 1
                self._start_compute(pending)
                return
            if isinstance(outcome, Exception):
                raise outcome
            # Existing previews bind their source by weakref; only a verified revision
            # may transfer that binding from the isolated snapshot to the live map.
            if isinstance(outcome, (generators.PaintPreview, generators.ErosionPreview)):
                outcome = replace(outcome, inputs=replace(outcome.inputs, document=weakref.ref(pending.context.document)))
            else:
                from tededit.agent.tools_objects import ScatterPreview
                if isinstance(outcome, ScatterPreview):
                    outcome = replace(outcome, document=weakref.ref(pending.context.document))
            self._commit_call(pending, outcome)
        except Exception as error:
            pending.cancelled.set()
            try:
                self._reply_error(pending.socket, pending.request["id"], error)
            finally:
                self._finish_call(pending)

    def _have_staged_inputs_changed(self, pending: PendingCall) -> bool:
        if not pending.spec.stage_on_worker:
            return False
        document: MapDocument = pending.context.document
        # These editor settings can change without a document edit or a new geometry cache.
        settings_changed: bool = (document.original_limits != pending.original_limits
                                  or self._read_mod_folder() != pending.mod_folder)
        return settings_changed or document.footprint_revision() != pending.footprint_revision

    def _check_call(self, pending: PendingCall | PendingOperation) -> None:
        if pending.cancelled.is_set():
            raise AgentToolError("Agent call cancelled")
        is_connected: bool = bool(self.token) and self.server.isListening() and pending.socket in self._decoders
        if not is_connected:
            raise AgentToolError(CLOSED_MAP)
        document: MapDocument | None = (pending.context.document if isinstance(pending, PendingCall)
                                         else pending.document)
        if self.window.document is not document:
            raise AgentToolError(CLOSED_MAP)

    def _commit_call(self, pending: PendingCall, outcome: object) -> None:
        self._check_call(pending)
        if pending.context.document.history.stroke is not None:
            raise AgentToolError("Finish the current edit before the agent runs")

        has_committed_edit: bool = False
        if isinstance(outcome, StagedTool):
            document: MapDocument = pending.context.document
            result: ToolResult = apply_staged_tool(document, pending.spec, outcome)
            has_committed_edit = pending.spec.mutates and document._run_verdict in (ENTRY_KEPT, NO_ENTRY_KEPT)
        else:
            result = self._run_and_check_call(pending, outcome)
        request_id: str = pending.request["id"]
        if pending.spec.stage_on_worker or pending.spec.name in ("render_view", "compare_views"):
            self._queue_reply(pending.socket, request_id, result, has_committed_edit)
        else:
            self._reply(pending.socket, {"id": request_id, "ok": True, "result": result_to_wire(result)})
        self._finish_call(pending)

    def _run_and_check_call(self, pending: PendingCall, outcome: object) -> ToolResult:
        def commit_checked(context: AgentContext, arguments: dict[str, object]) -> ToolResult:
            result: ToolResult = (pending.spec.commit(context, outcome) if pending.spec.compute is not None
                                  else pending.spec.run(context, arguments))
            self._check_call(pending)
            return result

        def check_cancelled() -> None:
            self._check_call(pending)

        context: AgentContext = replace(pending.context, check_cancelled=check_cancelled)
        return _run_spec(context, replace(pending.spec, run=commit_checked), pending.request.get("arguments", {}))

    def _save_map(self, context: AgentContext, arguments: dict[str, object]) -> ToolResult:
        document: MapDocument = context.document
        if "path" in arguments:
            target: Path = Path(str(arguments["path"]))
            if target.suffix.lower() != ".ted":
                raise AgentToolError("Map paths must end in .ted")
            saved: SaveResult = document.save_copy(target, backup=True,
                recompute_lighting=context.save_options.recompute_lighting)
        else:
            if document.path is None:
                raise AgentToolError("This map has no path; use save_map_as")
            saved = document.save(backup=True, bake_when_clean=True,
                                  recompute_lighting=context.save_options.recompute_lighting)
        if saved.sidecar_error is not None:
            raise AgentToolError(saved.sidecar_error)
        return ToolResult(f"Saved {saved.path}", {"path": str(document.path) if document.path else None,
            "written": saved.written, "backup_path": str(saved.backup_path) if saved.backup_path else None})

    def _finish_call(self, pending: PendingCall | PendingOperation) -> None:
        if self._pending is pending:
            self._pending = None
            self.agent_call_finished.emit(pending.title)
