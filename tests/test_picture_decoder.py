"""The decoder in its own container: the server, its client, and what becomes of a dead, slow or lying one."""

from __future__ import annotations

import contextlib
import inspect
import os
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from app.pictures import (
    Cancelled,
    Code,
    Limits,
    PictureDecoder,
    PictureStepFault,
    Refused,
    client,
    make_renditions,
    probe,
    server,
    step,
)

import picture_fixtures as fx

JPEG = fx.jpeg(fx.blocks(60, 40))
SLEEP = "import time\ntime.sleep(60)"
#: Room for a busy machine, in seconds. What these limits tell apart is an answer and a wait of a minute or more.
SLACK = 10
ROOT = Path(step.__file__).resolve().parents[2]


@pytest.fixture()
def path(tmp_path: Path) -> str:
    return str(tmp_path / "decoder.sock")


@contextlib.contextmanager
def started(path: str, program: str = "") -> Iterator[subprocess.Popen[bytes]]:
    """The server as its container runs it: a process of its own. ``program`` stands in for its first lines."""
    command = [sys.executable, "-m", "app.pictures.server", path]
    if program:
        command = [sys.executable, "-c", program, path]
    with subprocess.Popen(
        command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ) as process:
        try:
            until = time.monotonic() + 30
            while not os.path.exists(path):
                assert process.poll() is None and time.monotonic() < until
                time.sleep(0.02)
            yield process
        finally:
            process.kill()


@contextlib.contextmanager
def in_thread(path: str) -> Iterator[None]:
    """The same server inside this process, where a test can change its parts."""
    with server.listen(path) as listener:

        def work() -> None:
            with contextlib.suppress(OSError):  # the listener was shut down: the test is over
                server.serve(listener)

        thread = threading.Thread(target=work)
        thread.start()
        try:
            yield
        finally:
            listener.shutdown(socket.SHUT_RDWR)
            thread.join(10)
            assert not thread.is_alive()


@contextlib.contextmanager
def impostor(
    path: str, behave: Callable[[socket.socket], None], request: bytes = JPEG
) -> Iterator[None]:
    """Something at the decoder's address that takes one whole request and then does what ``behave`` does."""
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(path)
        listener.listen()

        def work() -> None:
            line, _ = listener.accept()
            with line, contextlib.suppress(OSError):
                seen = b""
                while not seen.endswith(request):
                    seen += line.recv(65536)
                behave(line)

        thread = threading.Thread(target=work)
        thread.start()
        try:
            yield
        finally:
            thread.join(20)
            assert not thread.is_alive()


def no_child_is_left() -> bool:
    try:
        os.waitpid(-1, os.WNOHANG)
    except ChildProcessError:
        return True
    return False


# --- the same answers as the step itself --------------------------------------------------------------------------


def test_the_client_has_the_signature_of_the_step() -> None:
    remote = PictureDecoder("x").make_renditions
    assert inspect.signature(remote) == inspect.signature(make_renditions)


def test_the_server_answers_as_the_step_does(path: str) -> None:
    names = [
        "jpeg, all metadata and a tail",
        "png, all metadata and a tail",
        "webp, all metadata and a tail",
        "heic, all metadata and a tail",
        "heic, 48 MP as a phone tiles it",
    ]
    with started(path) as process:
        decoder = PictureDecoder(path)
        for name in names:
            data = fx.TABLE[name][0]()
            assert decoder.make_renditions(data) == make_renditions(data), name
        for name, (make, code) in fx.TABLE.items():
            if code is not None:
                with pytest.raises(Refused) as refused:
                    decoder.make_renditions(make())
                assert refused.value.code is Code[code], name
        with socket.socket(socket.AF_UNIX) as line:
            # A caller that breaks off leaves no trace either.
            line.connect(path)
            line.sendall(b"PIC1")
        assert len(decoder.make_renditions(JPEG).renditions) == 5
        process.terminate()
        assert process.wait(10) == 0
        assert process.stdout is not None and process.stdout.read() == b""


def test_the_key_holders_process_loads_no_decoder() -> None:
    code = "import sys, app.pictures; print('pyvips' in sys.modules, 'cffi' in sys.modules)"
    said = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, check=True)
    assert said.stdout == b"False False\n"


# --- a dead, slow or lying decoder is our fault, never a hang, never a picture ------------------------------------


def fault(path: str, limits: Limits | None = None) -> tuple[str, float]:
    before = time.monotonic()
    with pytest.raises(PictureStepFault) as failed:
        PictureDecoder(path).make_renditions(JPEG, limits=limits or Limits(wall_seconds=10))
    return str(failed.value), time.monotonic() - before


def test_no_decoder_at_all(path: str) -> None:
    said, seconds = fault(path)
    assert said == "the decoder is not reachable" and seconds < SLACK


def test_a_socket_nobody_listens_on(path: str) -> None:
    with socket.socket(socket.AF_UNIX) as left_over:
        left_over.bind(path)
    said, seconds = fault(path)
    assert said == "the decoder is not reachable" and seconds < SLACK


def test_a_decoder_whose_queue_is_full(path: str) -> None:
    with socket.socket(socket.AF_UNIX) as listener, contextlib.ExitStack() as waiting:
        listener.bind(path)
        listener.listen(0)
        with contextlib.suppress(BlockingIOError):
            for _ in range(10):
                line = waiting.enter_context(socket.socket(socket.AF_UNIX))
                line.setblocking(False)
                line.connect(path)
        said, seconds = fault(path)
    assert said == "the decoder is not reachable"
    assert seconds < client.GRACE_SECONDS + SLACK


def test_a_decoder_that_never_answers(path: str) -> None:
    def only_listen(line: socket.socket) -> None:
        line.recv(1)

    with impostor(path, only_listen):
        said, seconds = fault(path, Limits(wall_seconds=0.5))
    assert said == "the decoder did not answer in time"
    assert seconds < 0.5 + client.GRACE_SECONDS + SLACK


def test_a_decoder_that_never_reads(path: str) -> None:
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(path)
        listener.listen()
        big = fx.png_bomb(64) + bytes(4 << 20)
        with pytest.raises(PictureStepFault, match="did not answer in time"):
            PictureDecoder(path).make_renditions(big, limits=Limits(wall_seconds=0.2))


def test_a_decoder_that_drips(path: str) -> None:
    """Each byte arrives in time; the whole never does."""

    def drip(line: socket.socket) -> None:
        for byte in server.ANSWER.pack(server.MAGIC, 0, 1000) + bytes(1000):
            line.send(bytes([byte]))
            time.sleep(0.05)

    with impostor(path, drip):
        said, seconds = fault(path, Limits(wall_seconds=0.5))
    assert said == "the decoder did not answer in time"
    assert seconds < 0.5 + client.GRACE_SECONDS + SLACK


def true_answer() -> bytes:
    status, said = step.spawn(JPEG, "jpeg", Limits())
    return server.ANSWER.pack(server.MAGIC, status, len(said)) + said


@pytest.mark.parametrize("share", [0.0, 0.001, 0.3, 0.9, 0.9999])
def test_a_half_answer_is_never_a_picture(path: str, share: float) -> None:
    whole = true_answer()
    part = whole[: int(len(whole) * share)]
    assert len(part) < len(whole)
    with impostor(path, lambda line: line.sendall(part)):
        said, seconds = fault(path)
    assert said == "the decoder broke off" and seconds < SLACK


@pytest.mark.parametrize(
    ("spoil", "said"),
    [
        (lambda a: b"HTTP" + a[4:], "the decoder answered nonsense"),
        (
            lambda a: server.ANSWER.pack(server.MAGIC, 0, 33 << 20) + a[server.ANSWER.size :],
            "the decoder answered nonsense",
        ),
        (
            lambda a: a[: server.ANSWER.size] + bytes(len(a) - server.ANSWER.size),
            "the decoder's answer is not five clean files",
        ),
        (lambda a: server.ANSWER.pack(server.MAGIC, 77, 0), "the decoder ended abnormally"),
    ],
)
def test_an_answer_that_is_not_ours_is_never_a_picture(
    path: str, spoil: Callable[[bytes], bytes], said: str
) -> None:
    answer = spoil(true_answer())
    with impostor(path, lambda line: line.sendall(answer)):
        assert fault(path)[0] == said


def test_the_whole_answer_from_the_same_impostor_is_taken(path: str) -> None:
    """The control for the tests above: nothing but the spoiling makes them fail."""
    whole = true_answer()
    with impostor(path, lambda line: line.sendall(whole)):
        assert PictureDecoder(path).make_renditions(JPEG) == make_renditions(JPEG)


def test_a_decoder_killed_at_work(path: str) -> None:
    data = fx.phone_heic()
    with started(path) as process:
        threading.Timer(0.3, process.kill).start()
        before = time.monotonic()
        with pytest.raises(PictureStepFault, match="broke off"):
            PictureDecoder(path).make_renditions(data)
        assert time.monotonic() - before < 15


# --- cancel and time ----------------------------------------------------------------------------------------------


def cancelled_soon(call: Callable[[threading.Event], object]) -> float:
    cancel = threading.Event()
    threading.Timer(0.5, cancel.set).start()
    before = time.monotonic()
    with pytest.raises(Cancelled):
        call(cancel)
    return time.monotonic() - before - 0.5


def test_a_cancelled_step_kills_its_child(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(step, "BOOT", SLEEP)
    assert cancelled_soon(lambda c: make_renditions(JPEG, cancel=c)) < SLACK
    assert no_child_is_left()


def test_a_cancelled_client_frees_the_server(path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    boot = step.BOOT
    monkeypatch.setattr(step, "BOOT", SLEEP)
    with in_thread(path):
        decoder = PictureDecoder(path)
        assert cancelled_soon(lambda c: decoder.make_renditions(JPEG, cancel=c)) < SLACK
        monkeypatch.setattr(step, "BOOT", boot)
        before = time.monotonic()
        assert len(decoder.make_renditions(JPEG).renditions) == 5
        assert time.monotonic() - before < 10
    assert no_child_is_left()


def test_an_event_that_is_already_set_starts_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(step.subprocess, "Popen", lambda *_a, **_k: pytest.fail("started"))
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        make_renditions(JPEG, cancel=cancel)


def test_an_event_that_stays_clear_changes_nothing(path: str) -> None:
    with in_thread(path):
        made = PictureDecoder(path).make_renditions(JPEG, cancel=threading.Event())
    assert made == make_renditions(JPEG, cancel=threading.Event())


def test_part_of_a_second_is_a_time_limit(path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(step, "BOOT", SLEEP)
    left: list[float] = []
    wait = step._wait

    def noted(process: object, until: float, cancel: object) -> int:
        left.append(until - time.monotonic())
        return wait(process, until, cancel)

    monkeypatch.setattr(step, "_wait", noted)
    with in_thread(path):
        for decode in (make_renditions, PictureDecoder(path).make_renditions):
            before = time.monotonic()
            with pytest.raises(Refused) as refused:
                decode(JPEG, limits=Limits(wall_seconds=1.2))
            assert refused.value.code is Code.TIMED_OUT
            assert 1.2 <= time.monotonic() - before < SLACK
    assert all(seconds <= 1.2 for seconds in left) and len(left) == 2
    assert no_child_is_left()


def test_no_child_survives_an_error_in_the_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    class Broken:
        calls = 0

        def is_set(self) -> bool:
            self.calls += 1
            if self.calls > 1:
                raise KeyboardInterrupt
            return False

    monkeypatch.setattr(step, "BOOT", SLEEP)
    before = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        step.spawn(JPEG, "jpeg", Limits(), Broken())
    assert time.monotonic() - before < SLACK
    assert no_child_is_left()


# --- the server's own rules ---------------------------------------------------------------------------------------


def asked(kind: bytes = b"jpeg", length: int = len(JPEG), magic: bytes = server.MAGIC) -> bytes:
    return server.REQUEST.pack(magic, kind, 2**40, 2**40, 2**40, 2**30, 1e9, length)


def test_nobody_can_ask_for_more_than_the_servers_own_limits(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    given: list[Limits] = []

    def note(_data: bytes, _kind: str, limits: Limits, _cancel: object) -> tuple[int, bytes]:
        given.append(limits)
        return 10, b""

    monkeypatch.setattr(server, "spawn", note)
    with in_thread(path), socket.socket(socket.AF_UNIX) as line:
        line.connect(path)
        line.sendall(asked() + JPEG)
        assert line.recv(100) == server.ANSWER.pack(server.MAGIC, 10, 0)
        less = Limits(max_pixels=7, wall_seconds=1.5)
        with pytest.raises(Refused):
            PictureDecoder(path).make_renditions(JPEG, limits=less)
    assert given == [Limits(), less]


@pytest.mark.parametrize(
    "request_bytes",
    [
        b"",
        b"GET / HTTP/1.1\r\n\r\n" + bytes(200),
        asked(magic=b"PIC0") + JPEG,
        asked(kind=b"gif ") + JPEG,
        asked(length=(20 << 20) + 1) + JPEG,
        asked()[:10],
        asked() + JPEG[:-1],
    ],
)
def test_a_bad_request_gets_no_answer_and_stops_nothing(
    path: str, request_bytes: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    with in_thread(path):
        with monkeypatch.context() as patch, socket.socket(socket.AF_UNIX) as line:
            patch.setattr(server, "spawn", lambda *_a: pytest.fail("a child was started"))
            line.connect(path)
            line.sendall(request_bytes)
            line.shutdown(socket.SHUT_WR)
            line.settimeout(5)
            with contextlib.suppress(ConnectionResetError):
                assert line.recv(100) == b""
        assert len(PictureDecoder(path).make_renditions(JPEG).renditions) == 5


@pytest.mark.parametrize(
    "header",
    [asked(length=(20 << 20) + 1), asked(magic=b"PIC0"), asked(kind=b"gif ")],
    ids=["too long", "other magic", "other type"],
)
def test_a_request_that_cannot_be_served_is_hung_up_on_at_once(path: str, header: bytes) -> None:
    """Not after the time it may take to hand over the picture, which never comes."""
    with in_thread(path), socket.socket(socket.AF_UNIX) as line:
        line.connect(path)
        line.sendall(header)
        line.settimeout(server.REQUEST_SECONDS / 4)
        assert line.recv(1) == b""


#: A server whose second child is broken, in the way the last argument says; every other one is the real child.
WITH_A_BROKEN_CHILD = """
import sys
from app.pictures import server, step
real, count = step.spawn, []
def spawn(data, kind, limits, cancel=None):
    count.append(1)
    return real(data, kind, limits, cancel, boot=BROKEN if len(count) == 2 else None)
server.spawn = spawn
server.main(sys.argv[1])
"""


@pytest.mark.parametrize(
    "attack",
    [
        "ctypes.CDLL(None).sigqueue(PARENT, signal.SIGKILL, None)",
        "ctypes.CDLL(None).sigqueue(PARENT, signal.SIGSTOP, None)",
        "os.kill(PARENT, signal.SIGKILL)",
        "resource.prlimit(PARENT, resource.RLIMIT_FSIZE, (0, 0))",
        "resource.prlimit(PARENT, resource.RLIMIT_CPU, (1, 1))",
        "os.unlink({path!r})",
        "ctypes.CDLL(None).shmget(0x1234, 4096, 0o1600)",
    ],
)
def test_a_broken_child_harms_no_later_picture(path: str, attack: str) -> None:
    before = "import ctypes, os, resource, signal\nPARENT = os.getppid()\n"
    body = f"{before}confine(); warm_up(); seal()\n{attack.format(path=path)}\nos._exit(0)\n"
    broken = step.BOOT.replace("\nrun()\n", f"\n{body}")
    with started(path, f"BROKEN = {broken!r}{WITH_A_BROKEN_CHILD}") as process:
        decoder = PictureDecoder(path)
        good = make_renditions(JPEG)
        assert decoder.make_renditions(JPEG) == good
        with pytest.raises(PictureStepFault, match="^the decoder made a forbidden call$"):
            decoder.make_renditions(JPEG)
        for _ in range(2):
            assert decoder.make_renditions(JPEG) == good
        assert process.poll() is None


def test_a_silent_caller_does_not_hold_the_server(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "REQUEST_SECONDS", 0.5)
    with in_thread(path), socket.socket(socket.AF_UNIX) as silent:
        silent.connect(path)
        before = time.monotonic()
        assert len(PictureDecoder(path).make_renditions(JPEG).renditions) == 5
        silent.settimeout(5)
        assert silent.recv(1) == b""  # hung up on, not kept
        assert time.monotonic() - before < 10


def test_a_server_that_cannot_start_a_child_stays_up(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: object) -> None:
        raise OSError("PLANTED")

    with in_thread(path):
        with monkeypatch.context() as patch:
            patch.setattr(server, "spawn", broken)
            assert fault(path)[0] == "the decoder broke off"
        assert len(PictureDecoder(path).make_renditions(JPEG).renditions) == 5


def test_only_owner_and_group_may_use_the_socket(path: str) -> None:
    before = os.umask(0)
    try:
        with server.listen(path):
            assert stat.S_IMODE(os.stat(path).st_mode) == 0o660
        assert os.umask(0) == 0
    finally:
        os.umask(before)


def test_a_socket_left_by_a_crash_is_replaced_but_a_file_is_not(path: str) -> None:
    with server.listen(path):
        pass
    assert stat.S_ISSOCK(os.stat(path).st_mode)
    with in_thread(path):
        assert len(PictureDecoder(path).make_renditions(JPEG).renditions) == 5
    os.unlink(path)
    Path(path).write_text("keep me")
    with pytest.raises(OSError):
        server.listen(path)
    assert Path(path).read_text() == "keep me"


def test_the_stop_signal_ends_the_server_and_its_child(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A container's first process ignores the stop signal unless it handles it."""
    handled = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(step, "BOOT", SLEEP)

    def ask() -> None:
        with contextlib.suppress(PictureStepFault):
            PictureDecoder(path).make_renditions(JPEG)

    caller = threading.Thread(target=ask)
    threading.Timer(0.3, caller.start).start()
    threading.Timer(1.5, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
    before = time.monotonic()
    try:
        with pytest.raises(SystemExit) as stopped:
            server.main(path)
    finally:
        signal.signal(signal.SIGTERM, handled)
    assert stopped.value.code == 0
    assert 1 < time.monotonic() - before < 1 + SLACK
    caller.join(10)
    assert no_child_is_left()


def asked_together(path: str, callers: int) -> list[str]:
    """What ``callers`` hear who ask at the same moment."""
    answers: list[str] = []

    def ask() -> None:
        try:
            PictureDecoder(path).make_renditions(JPEG, limits=Limits(wall_seconds=8))
            answers.append("five files")
        except (PictureStepFault, Refused) as error:
            answers.append(str(error))

    asking = [threading.Thread(target=ask) for _ in range(callers)]
    for thread in asking:
        thread.start()
    for thread in asking:
        thread.join()
    return sorted(answers)


def test_one_picture_at_a_time_and_one_that_waits(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A third is turned away at once: each picture that waits takes room in the container's memory."""
    now, most = [0], [0]

    def count(*_: object) -> tuple[int, bytes]:
        now[0] += 1
        most[0] = max(most[0], now[0])
        time.sleep(2)
        now[0] -= 1
        return 10, b""

    monkeypatch.setattr(server, "spawn", count)
    with in_thread(path):
        assert asked_together(path, 3) == ["UNDECODABLE", "UNDECODABLE", "the decoder broke off"]
        assert most == [1]
        assert asked_together(path, 2) == ["UNDECODABLE"] * 2  # the places are free again


def test_who_hangs_up_while_waiting_is_not_served(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    begun: list[float] = []

    def slow(*_: object) -> tuple[int, bytes]:
        begun.append(time.monotonic())
        time.sleep(4)
        return 10, b""

    monkeypatch.setattr(server, "spawn", slow)
    with in_thread(path):
        first = threading.Thread(target=asked_together, args=(path, 1))
        first.start()
        time.sleep(0.4)
        cancelled_soon(lambda c: PictureDecoder(path).make_renditions(JPEG, cancel=c))
        first.join()
        time.sleep(0.3)
    assert len(begun) == 1


def test_an_error_while_waiting_for_callers_ends_the_server() -> None:
    """Started again it is whole; going on, it would only look so."""
    with socket.socket(socket.AF_UNIX) as not_listening, pytest.raises(OSError):
        server.serve(not_listening)


# --- is it alive? -------------------------------------------------------------------------------------------------


def test_a_decoder_says_that_it_is_alive_also_at_work(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(step, "BOOT", SLEEP)
    with in_thread(path):
        assert probe.is_alive(path)
        working = threading.Thread(target=asked_together, args=(path, 2))
        working.start()
        for _ in range(10):
            assert probe.is_alive(path)
            time.sleep(0.1)
        assert working.is_alive()
        working.join()


def test_a_decoder_stuck_at_one_picture_is_not_alive(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No picture may take so long: its time limit, its way back, and something to spare."""
    longest = Limits().wall_seconds + server.REQUEST_SECONDS
    assert longest < server.STUCK_SECONDS
    monkeypatch.setattr(server, "STUCK_SECONDS", 2)
    done = threading.Event()
    monkeypatch.setattr(server, "spawn", lambda *_: done.wait(60) and (10, b""))
    with in_thread(path):
        working = threading.Thread(target=asked_together, args=(path, 1))
        working.start()
        time.sleep(0.2)
        assert probe.is_alive(path)
        time.sleep(2.5)
        assert not probe.is_alive(path)
        done.set()
        working.join()
        assert probe.is_alive(path)


def test_a_socket_alone_is_not_alive(path: str) -> None:
    assert not probe.is_alive(path)
    with socket.socket(socket.AF_UNIX) as silent:
        silent.bind(path)
        assert not probe.is_alive(path)
        silent.listen()
        before = time.monotonic()
        assert not probe.is_alive(path, seconds=0.5)
        assert time.monotonic() - before < SLACK


@pytest.mark.parametrize(
    ("answer", "alive"),
    [
        (server.ANSWER.pack(server.MAGIC, 0, 0), True),
        (server.ANSWER.pack(server.MAGIC, 1, 0), False),
        (server.ANSWER.pack(b"PIC0", 0, 0), False),
        (server.ANSWER.pack(server.MAGIC, 0, 0)[:-1], False),
        (b"", False),
    ],
)
def test_only_the_right_answer_counts(path: str, answer: bytes, alive: bool) -> None:
    with impostor(path, lambda line: line.sendall(answer), request=probe.QUESTION):
        assert probe.is_alive(path) is alive


def test_a_frozen_server_is_not_alive(path: str) -> None:
    with started(path) as process:
        command = [sys.executable, "-m", "app.pictures.probe", path]
        assert subprocess.run(command, cwd=ROOT, capture_output=True).returncode == 0
        process.send_signal(signal.SIGSTOP)
        before = time.monotonic()
        asked = subprocess.run(command, cwd=ROOT, capture_output=True)
        assert (asked.returncode, asked.stdout, asked.stderr) == (1, b"", b"")
        assert time.monotonic() - before < 5 + SLACK
        process.send_signal(signal.SIGCONT)
        assert subprocess.run(command, cwd=ROOT, capture_output=True).returncode == 0


def test_the_wire_numbers_are_fixed() -> None:
    """Both ends ship in one image today; a change of form must change the magic bytes."""
    assert (server.MAGIC, server.REQUEST.format, server.ANSWER.format) == (
        b"PIC1",
        ">4s4s4QdQ",
        ">4siQ",
    )
    assert struct.calcsize(server.REQUEST.format) == 56
