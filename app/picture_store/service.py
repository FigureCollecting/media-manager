"""The four calls of media.pictures.v1: what they take, the one fixed code they refuse with, and their log line.

The code is the whole status message. Nothing a decoder, the provider or a bug said ever leaves with an answer or
goes into a log line.
"""

from __future__ import annotations

import hashlib
import io
import math
import queue
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent import futures
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from typing import Any, TypeVar

import grpc
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import SpanKind

from ..pictures import Code, PictureStepFault, Refused
from ..telemetry import process_logger
from ..telemetry.tracing import elapsed_ms, extract_context
from .bucket import StorageError
from .config import IDENTITY
from .desk import Budget, Busy, Desk, Room, Stopped, Ticket
from .identity import NoIdentity, Tenants, UnknownIdentity, caller
from .store import AlreadyExists, FileInfo, Manifest, NotFound, PictureStore, is_picture_id
from .v1 import pictures_pb2 as pb

T = TypeVar("T")
Status = grpc.StatusCode

MAX_BYTES = 20 * 1024 * 1024
MAX_CHUNK = 64 * 1024
MAX_PAGE, DEFAULT_PAGE = 1000, 100
#: The largest message gRPC reads at all: a chunk and its frame. Beyond it, gRPC itself answers RESOURCE_EXHAUSTED.
MAX_MESSAGE = MAX_CHUNK + 4 * 1024
#: Answer this long before the caller's deadline: after it, nobody hears the code.
MARGIN = 0.5

# Every limit below is one tenant's own, so that nothing it does can hold up another.
#
#: Calls in progress. One more is refused at once, before any message of it is read. Each put may hold a whole picture
#: in memory while it arrives.
CALLS = {"PutPicture": 3, "GetRendition": 28, "DeletePicture": 16, "ListPictures": 8}
#: One put at a time, from its last chunk to its manifest: the tenant's decoder takes one picture. All others may wait.
PUTTING = Room("putting", places=1, waiting=CALLS["PutPicture"])
#: Each of these holds a whole file in memory.
READING = Room("reading", places=4, waiting=24)
#: Beyond every tenant's calls: for refusing the calls over the limit.
SPARE_THREADS = 16
SERVICE = pb.DESCRIPTOR.services_by_name["PictureStoreService"]


@dataclass(frozen=True)
class Times:
    """Seconds. The caller's own deadline holds too, where it is earlier."""

    #: How long a call waits for its turn.
    patience: float = 10
    #: How long a caller may take to say what it wants.
    first: float = 5
    #: How long a put may send nothing.
    silence: float = 15
    longest_put: float = 300
    longest_delete: float = 60
    longest_list: float = 30
    #: How long a caller may take to read a file.
    longest_read: float = 30


def threads_for(tenants: int) -> int:
    return tenants * sum(CALLS.values()) + SPARE_THREADS


#: What the log calls each fault of the picture step. Somebody must look at the first decoder_forbidden_call.
FAULT_WORDS = {
    "the decoder is not reachable": "decoder_unreachable",
    "the decoder did not answer in time": "decoder_late",
    "the decoder broke off": "decoder_broke_off",
    "the decoder answered nonsense": "decoder_nonsense",
    "the decoder made a forbidden call": "decoder_forbidden_call",
    "the decoder ended abnormally": "decoder_died",
    "the decoder's answer is not five clean files": "decoder_unclean_files",
    "the step did not give the five files": "decoder_wrong_files",
}

RENDITIONS: dict[pb.Rendition, str] = {
    pb.RENDITION_WEBP_512: "webp-512",
    pb.RENDITION_WEBP_1024: "webp-1024",
    pb.RENDITION_WEBP_1600: "webp-1600",
    pb.RENDITION_JPEG_1024: "jpeg-1024",
    pb.RENDITION_JPEG_2048: "master-2048",
}


class Malformed(Exception):
    """The caller does not keep to the contract. It is a bug there, and no retry helps."""


class Inbox:
    """A call's messages, read on a thread of their own, so that the call can stop waiting for them.

    gRPC may show a caller that has gone as a plain end of its messages. So an end proves nothing: only the size and
    the hash say that the picture is whole.
    """

    _END = object()
    _GONE = object()

    def __init__(self, messages: Iterable[Any]) -> None:
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=2)
        self._closed = threading.Event()
        threading.Thread(target=self._read, args=(messages,), daemon=True).start()

    def _read(self, messages: Iterable[Any]) -> None:
        last = self._END
        try:
            for message in messages:
                if not self._offer(message):
                    return
        except Exception:  # the call is over: cancelled, cut off, or past its deadline
            last = self._GONE
        self._offer(last)

    def _offer(self, item: Any) -> bool:
        while not self._closed.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def next(self, budget: Budget, ticket: Ticket, silence: float = math.inf) -> Any:
        """The next message, if it comes within ``silence`` seconds; None after the last one."""
        quiet = Budget(silence)
        while True:
            ticket.check()
            left = min(budget.left(), quiet.left())
            if not left:
                raise Refused(Code.TIMED_OUT)
            try:
                item = self._queue.get(timeout=min(left, 0.05))
            except queue.Empty:
                continue
            if item is self._GONE:
                raise Stopped(by_delete=False)
            return None if item is self._END else item

    def close(self) -> None:
        self._closed.set()


class PictureService:
    """Every call takes its messages as a stream, also where the contract has one single message (on the wire that is
    the same). Otherwise gRPC waits for that message itself, for ever, on a thread that no limit of ours counts.
    """

    def __init__(self, tenants: Tenants, desk: Desk, **times: float) -> None:
        self._tenants = tenants
        self._desk = desk
        self._times = Times(**times)
        self.threads = threads_for(len(tenants.names()))
        self._counts: dict[str, Counter[str]] = {name: Counter() for name in tenants.names()}
        self._counting = threading.Lock()

    # --- the calls --------------------------------------------------------------------------------

    def PutPicture(  # noqa: N802
        self, messages: Iterable[pb.PutPictureRequest], context: grpc.ServicerContext
    ) -> pb.PutPictureResponse:
        budget = Budget(_time_left(context, self._times.longest_put))

        def work(
            store: PictureStore, line: dict[str, Any], first: pb.PutPictureRequest, inbox: Inbox
        ) -> pb.PutPictureResponse:
            head = _head(first)
            line["picture_id"] = head.picture_id
            if head.size_bytes > MAX_BYTES:
                raise Refused(Code.TOO_MANY_BYTES)
            with self._desk.put((store.tenant, head.picture_id)) as ticket:
                if not context.add_callback(lambda: self._desk.caller_gone(ticket)):
                    raise Stopped(by_delete=False)
                manifest = self._receive(store, head, inbox, ticket, budget, line)
            line["pipeline_version"] = manifest.pipeline_version
            return pb.PutPictureResponse(
                picture_id=head.picture_id,
                renditions=[_info(manifest.file(name), kind) for kind, name in RENDITIONS.items()],
                pipeline_version=manifest.pipeline_version,
            )

        with ExitStack() as held:
            return self._answer("PutPicture", context, messages, held, work)

    def _receive(
        self,
        store: PictureStore,
        head: pb.PutPictureRequest.Head,
        inbox: Inbox,
        ticket: Ticket,
        budget: Budget,
        line: dict[str, Any],
    ) -> Manifest:
        # Everything first, then the place: the bytes come at the speed of somebody's phone, and the tenant's next
        # picture must not wait for that.
        data = _body(head, inbox, ticket, budget, self._times.silence)
        line["bytes_in"] = len(data)
        patience = min(self._times.patience, budget.left())
        with self._desk.place(_of(PUTTING, store), patience, ticket):
            return store.put(head.picture_id, data, ticket, budget)

    def GetRendition(  # noqa: N802
        self, messages: Iterable[pb.GetRenditionRequest], context: grpc.ServicerContext
    ) -> Iterator[pb.GetRenditionResponse]:
        # The reader's places are kept until the last chunk has left: they bound the memory all readers hold.
        with ExitStack() as held:

            def work(
                store: PictureStore,
                line: dict[str, Any],
                request: pb.GetRenditionRequest,
                inbox: Inbox,
            ) -> tuple[pb.GetRenditionResponse, bytes]:
                line["picture_id"] = _picture_id(request.picture_id)
                if request.rendition not in RENDITIONS:
                    raise Malformed
                line["rendition"] = RENDITIONS[request.rendition]
                held.enter_context(self._desk.place(_of(READING, store), self._times.patience))
                info, data = store.get(request.picture_id, RENDITIONS[request.rendition])
                line["bytes_out"] = len(data)
                answer = pb.GetRenditionResponse(info=_info(info, request.rendition))
                held.enter_context(self._cut_off(context, store.tenant, request.picture_id))
                return answer, data

            answer, data = self._answer("GetRendition", context, messages, held, work)
            yield answer
            for at in range(0, len(data), MAX_CHUNK):
                yield pb.GetRenditionResponse(chunk=data[at : at + MAX_CHUNK])

    @contextmanager
    def _cut_off(
        self, context: grpc.ServicerContext, tenant: str, picture_id: str
    ) -> Iterator[None]:
        """End the call if its caller has not read everything in time. While it does not read, this thread is stuck
        inside gRPC, so another one must do it; the caller, if it still is one, hears CANCELLED."""

        def cut() -> None:
            context.cancel()
            process_logger().warn("", event="rpc.cut_off", tenant=tenant, picture_id=picture_id)

        timer = threading.Timer(self._times.longest_read, cut)
        timer.daemon = True
        timer.start()
        try:
            yield
        finally:
            timer.cancel()

    def DeletePicture(  # noqa: N802
        self, messages: Iterable[pb.DeletePictureRequest], context: grpc.ServicerContext
    ) -> pb.DeletePictureResponse:
        def work(
            store: PictureStore,
            line: dict[str, Any],
            request: pb.DeletePictureRequest,
            inbox: Inbox,
        ) -> pb.DeletePictureResponse:
            line["picture_id"] = _picture_id(request.picture_id)
            seconds = _time_left(context, self._times.longest_delete)
            count = store.delete(request.picture_id, seconds)
            line["objects_deleted"] = count
            return pb.DeletePictureResponse(objects_deleted=count)

        with ExitStack() as held:
            return self._answer("DeletePicture", context, messages, held, work)

    def ListPictures(  # noqa: N802
        self, messages: Iterable[pb.ListPicturesRequest], context: grpc.ServicerContext
    ) -> pb.ListPicturesResponse:
        def work(
            store: PictureStore, line: dict[str, Any], request: pb.ListPicturesRequest, inbox: Inbox
        ) -> pb.ListPicturesResponse:
            if request.page_size < 0:
                raise Malformed
            size = min(request.page_size or DEFAULT_PAGE, MAX_PAGE)
            after = _after(request.page_token, store.tenant) if request.page_token else None
            budget = Budget(_time_left(context, self._times.longest_list))
            ids, more = store.page(size, after, budget)
            line["pictures"] = len(ids)
            token = _token(ids[-1], store.tenant) if more else ""
            return pb.ListPicturesResponse(picture_ids=ids, next_page_token=token)

        with ExitStack() as held:
            return self._answer("ListPictures", context, messages, held, work)

    # --- what they share --------------------------------------------------------------------------

    def _answer(
        self,
        method: str,
        context: grpc.ServicerContext,
        messages: Iterable[Any],
        held: ExitStack,
        work: Callable[[PictureStore, dict[str, Any], Any, Inbox], T],
    ) -> T:
        """Who calls, its place, its first message, the work, one log line, and the status.

        Nothing of a call is read before its tenant has a place for it. The place is given back with ``held``. ``work``
        adds its own fields to the line.
        """
        metadata = tuple(context.invocation_metadata() or ())
        parent = extract_context({k: v for k, v in metadata if isinstance(v, str)})
        call = f"/{SERVICE.full_name}/{method}"
        span = trace.get_tracer(__name__).start_span(call, context=parent, kind=SpanKind.SERVER)
        token = otel_context.attach(trace.set_span_in_context(span, parent))
        began = time.perf_counter()
        line: dict[str, Any] = {}
        status, message = Status.OK, ""
        try:
            line["peer"] = "unmeshed"
            identity = caller(metadata)
            line["peer"] = identity if IDENTITY.fullmatch(identity) else "invalid"
            store = self._tenants.of(identity)
            line["tenant"] = store.tenant
            held.enter_context(self._desk.place(_of(Room(method, CALLS[method], 0), store), 0))
            inbox = Inbox(messages)
            held.callback(inbox.close)
            first = inbox.next(Budget(_time_left(context, self._times.first)), Ticket())
            if first is None:
                raise Malformed
            result = work(store, line, first, inbox)
        except Exception as error:
            status, message = _status(error)
            line["refused"] = message
            if isinstance(error, StorageError | Busy):
                line["reason"] = error.reason
            elif isinstance(error, PictureStepFault):
                line["reason"] = FAULT_WORDS.get(str(error), "decoder_fault")
            elif status is Status.INTERNAL:
                line["reason"] = type(error).__name__
        finally:
            line["duration_ms"] = elapsed_ms(began)
            self._write_line(method, call, status, line)
            span.end()
            otel_context.detach(token)
        if status is not Status.OK:
            context.abort(status, message)
        return result

    def _write_line(
        self, method: str, call: str, status: grpc.StatusCode, line: dict[str, Any]
    ) -> None:
        code = "canceled" if status is Status.CANCELLED else status.name.lower()
        if "tenant" in line:
            with self._counting:
                counts = self._counts[line["tenant"]]
                counts[f"{_snake(method)}_{code}"] += 1
                for field in ("bytes_in", "bytes_out", "objects_deleted"):
                    if line.get(field):
                        counts[field] += line[field]
        level = "info"
        if status is not Status.OK:
            ours = status in (Status.INTERNAL, Status.UNAVAILABLE)
            level = "error" if ours else "warn"
        process_logger().log(level, "", {"event": "rpc.in", "call": call, "code": code, **line})

    def write_counters(self) -> None:
        """One line per tenant with its counts since this process started."""
        with self._counting:
            counted = {tenant: dict(counts) for tenant, counts in self._counts.items()}
        for tenant, counts in sorted(counted.items()):
            process_logger().info("", event="app.counters", tenant=tenant, **counts)


def _status(error: Exception) -> tuple[grpc.StatusCode, str]:
    match error:
        case NoIdentity():
            return Status.UNAUTHENTICATED, "UNAUTHENTICATED"
        case UnknownIdentity():
            return Status.PERMISSION_DENIED, "PERMISSION_DENIED"
        case Refused(code=Code.TIMED_OUT):
            return Status.DEADLINE_EXCEEDED, "TIMED_OUT"
        case Refused(code=code):
            return Status.INVALID_ARGUMENT, code.value
        case Malformed():
            return Status.INVALID_ARGUMENT, "MALFORMED_REQUEST"
        case Stopped(by_delete=True):
            return Status.FAILED_PRECONDITION, "STOPPED_BY_DELETE"
        case Stopped():
            return Status.CANCELLED, "CANCELLED"  # nobody is listening any more
        case AlreadyExists():
            return Status.ALREADY_EXISTS, "ALREADY_EXISTS"
        case NotFound():
            return Status.NOT_FOUND, "NOT_FOUND"
        case Busy() | StorageError() | PictureStepFault():
            return Status.UNAVAILABLE, "UNAVAILABLE"
    return Status.INTERNAL, "INTERNAL"


def _time_left(context: grpc.ServicerContext, most: float) -> float:
    given = context.time_remaining()
    return most if given is None else min(most, max(given - MARGIN, given / 2))


def _of(room: Room, store: PictureStore) -> Room:
    return replace(room, tenant=store.tenant)


def _picture_id(text: str) -> str:
    if not is_picture_id(text):
        raise Malformed
    return text


def _head(message: pb.PutPictureRequest) -> pb.PutPictureRequest.Head:
    if message.WhichOneof("part") != "head":
        raise Malformed
    head = message.head
    _picture_id(head.picture_id)
    if head.size_bytes < 0 or len(head.sha256) != 32:
        raise Malformed
    return head


def _body(
    head: pb.PutPictureRequest.Head, inbox: Inbox, ticket: Ticket, budget: Budget, silence: float
) -> bytes:
    """The bytes announced by ``head``, in memory only."""
    sent = io.BytesIO()  # unlike a bytearray, it gives its bytes away without a second copy
    while (message := inbox.next(budget, ticket, silence)) is not None:
        if message.WhichOneof("part") != "chunk" or len(message.chunk) > MAX_CHUNK:
            raise Malformed
        sent.write(message.chunk)
        if sent.tell() > head.size_bytes:
            raise Refused(Code.HASH_MISMATCH)
    data = sent.getvalue()
    if len(data) != head.size_bytes or hashlib.sha256(data).digest() != head.sha256:
        raise Refused(Code.HASH_MISMATCH)
    return data


def _info(info: FileInfo, rendition: pb.Rendition) -> pb.RenditionInfo:
    return pb.RenditionInfo(
        rendition=rendition,
        mime_type=info.mime_type,
        width=info.width,
        height=info.height,
        size_bytes=info.size_bytes,
        sha256=bytes.fromhex(info.sha256),
    )


def _token(last: str, tenant: str) -> str:
    """Where the next page starts, tied to its tenant. It is no secret: a listing never leaves its own bucket."""
    return f"{last}.{hashlib.sha256(f'{tenant}/{last}'.encode()).hexdigest()[:16]}"


def _after(token: str, tenant: str) -> str:
    last = token.partition(".")[0]
    if not is_picture_id(last) or token != _token(last, tenant):
        raise Malformed
    return last


def _snake(method: str) -> str:
    return "".join(f"_{c.lower()}" if c.isupper() else c for c in method).lstrip("_")


REQUESTS: dict[str, Any] = {
    "PutPicture": pb.PutPictureRequest,
    "GetRendition": pb.GetRenditionRequest,
    "DeletePicture": pb.DeletePictureRequest,
    "ListPictures": pb.ListPicturesRequest,
}


def _handler(service: PictureService, method: str) -> Any:
    many = SERVICE.methods_by_name[method].server_streaming
    kind = grpc.stream_stream_rpc_method_handler if many else grpc.stream_unary_rpc_method_handler
    return kind(
        getattr(service, method),
        request_deserializer=REQUESTS[method].FromString,
        response_serializer=lambda message: message.SerializeToString(),
    )


def add_to_server(service: PictureService, address: str) -> tuple[grpc.Server, int]:
    # gRPC's own limits on calls and streams count all tenants together (the mesh may bring them over one connection),
    # so one tenant could use them up for the others. CALLS does that work instead.
    server = grpc.server(
        futures.ThreadPoolExecutor(service.threads, thread_name_prefix="call"),
        options=[
            ("grpc.max_receive_message_length", MAX_MESSAGE),
            # Keep the 64 KiB window of each connection and call. gRPC would let it grow with the traffic, and then
            # holds megabytes for every call, also for those that were refused unread.
            ("grpc.http2.bdp_probe", 0),
            # A second process on the same port must fail, not share the calls.
            ("grpc.so_reuseport", 0),
        ],
    )
    handlers = {method: _handler(service, method) for method in REQUESTS}
    server.add_generic_rpc_handlers(
        (grpc.method_handlers_generic_handler(SERVICE.full_name, handlers),)
    )
    return server, server.add_insecure_port(address)
