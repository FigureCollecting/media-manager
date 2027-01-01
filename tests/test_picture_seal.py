"""The sealed child may make the few system calls that decoding needs. Any other ends it (app.pictures.child)."""

from __future__ import annotations

import errno
import signal
from unittest.mock import MagicMock

import pytest
from app.pictures import Limits, PictureStepFault, child, make_renditions, step

import picture_fixtures as fx
from test_picture_confinement import answers, attempt, run

FORBIDDEN = (-signal.SIGSYS, b"")

#: Every call that a sealed child survives when it makes it with zeros. Written out here, not read from the code: a
#: call more or less is a decision. Measured with strace on libvips 8.15 and 8.16 (glibc 2.39 and 2.41).
SURVIVED = {
    # seen while decoding
    "brk munmap madvise mmap mprotect futex set_robust_list rseq exit exit_group getpid gettid "
    "rt_sigaction rt_sigprocmask write clone3 openat",
    # not seen there, but the C library may turn to them on another machine or when it reports an error
    "mremap sched_yield sched_getaffinity restart_syscall clock_gettime gettimeofday clock_nanosleep "
    "nanosleep getrandom sysinfo rt_sigreturn sigaltstack writev open",
}

EVERY_CALL = """
lib = ctypes.CDLL("libseccomp.so.2")
name_of = lib.seccomp_syscall_resolve_num_arch
name_of.restype = ctypes.c_char_p
libc = ctypes.CDLL(None)
survived = []
for number in range(500):
    child = os.fork()
    if child == 0:
        seal()
        libc.syscall(ctypes.c_long(number), 0, 0, 0, 0, 0, 0)
        os._exit(0)
    if os.waitpid(child, 0)[1] != signal.SIGSYS:
        survived.append((name_of(0, number) or str(number).encode()).decode())
os.write(1, " ".join(survived).encode())
"""


def test_of_all_calls_only_these_are_survived() -> None:
    status, said = run(EVERY_CALL, Limits(cpu_seconds=60), sealed=False)
    assert status == 0
    # Two calls never reach a filter on newer x86 kernels, which refuse them to anyone but their own probes. Seen on
    # 7.0: 335 ends the child with SIGILL, 336 answers EPROTO. Kernel 6.6 knows neither, and the filter ends the child.
    survived = set(said.decode().split()) - {"uretprobe", "335", "uprobe", "336"}
    assert survived == {name for group in SURVIVED for name in group.split()}


def call(text: str) -> str:
    return f"ctypes.CDLL(None).{text}"


@pytest.mark.parametrize(
    ("what", "statement"),
    [
        ("fork", "os.fork()"),
        ("run a program", "os.execv('/bin/true', ['true'])"),
        ("spawn a program", "os.posix_spawn('/bin/true', ['true'], {})"),
        ("ask who its parent is", "os.getppid()"),
        ("signal its parent", "os.kill(PARENT, 0)"),
        ("signal a thread of its parent", call("tgkill(PARENT, PARENT, 0)")),
        ("queue a signal to its parent", call("sigqueue(PARENT, 0, None)")),
        ("read its parent's limits", "resource.prlimit(PARENT, resource.RLIMIT_FSIZE)"),
        ("change its parent's priority", "os.setpriority(os.PRIO_PROCESS, PARENT, 0)"),
        ("see where its parent runs", "os.sched_getaffinity(PARENT)"),
        ("remove a file", "os.unlink('/tmp/none')"),
        ("rename a file", "os.rename('/tmp/none', '/tmp/one')"),
        ("look at a file", "os.stat('/etc/passwd')"),
        ("leave shared memory", call("shmget(0x1234, 4096, 0o1600)")),
        ("leave a message queue", call("msgget(0x1234, 0o1600)")),
        ("open a socket", "socket.socket()"),
        ("open a local socket", "socket.socket(socket.AF_UNIX)"),
        ("connect", call("connect(0, None, 0)")),
        ("make its memory readable to others", call("prctl(4, 1, 0, 0, 0)")),
        ("map memory it can run", call("mmap(None, 4096, 7, 0x22, -1, 0)")),
        ("make memory one it can run", call("mprotect(None, 4096, 5)")),
    ],
)
def test_the_sealed_child_dies_if_it_tries_to(what: str, statement: str) -> None:
    assert run(attempt(statement)) == FORBIDDEN, what


@pytest.mark.parametrize(
    "statement",
    [
        "os.kill(PARENT, 0)",
        call("sigqueue(PARENT, 0, None)"),
        "resource.prlimit(PARENT, resource.RLIMIT_FSIZE)",
        "os.sched_getaffinity(PARENT)",
        "os.stat('/etc/passwd')",
        "socket.socket()",
        call("shmget(0x1234, 4096, 0o1600)"),
        call("mmap(None, 4096, 7, 0x22, -1, 0)"),
    ],
)
def test_before_the_seal_the_same_lines_work(statement: str) -> None:
    """The control for the test above: nothing but the seal stops them."""
    assert run(attempt(statement), sealed=False) == (0, b"done")


@pytest.mark.parametrize("file", ["/etc/passwd", "/proc/self/environ"])
def test_the_sealed_child_opens_no_file(file: str) -> None:
    """An error and not its end: the C library tries to open files while it decodes, and goes on without."""
    assert run(attempt(f"os.open({file!r}, os.O_RDONLY)")) == (0, b"EMFILE")


def test_the_list_is_handed_over_as_written_here(monkeypatch: pytest.MonkeyPatch) -> None:
    """Around a container lies another filter, which may hide what ours lets through. This reads our own."""
    kept: dict[str, int] = {}

    def add(_rules: object, action: int, name: bytes, *_condition: object) -> int:
        assert name.decode() not in kept
        kept[name.decode()] = action
        return 0

    answers(monkeypatch, 0)
    library = child.ctypes.CDLL(None)
    library.seccomp_syscall_resolve_name = lambda name: name
    library.seccomp_rule_add_array = MagicMock(side_effect=add)
    monkeypatch.setattr(child.resource, "setrlimit", lambda *_: None)
    child.seal()
    library.seccomp_init.assert_called_once_with(0x80000000)  # any other call ends the process
    refused = {"clone3": 0x50000 | errno.ENOSYS}
    refused |= dict.fromkeys(("open", "openat"), 0x50000 | errno.EMFILE)
    under_a_condition = {"clone", "prctl", "tgkill"}  # with zeros they end the child
    allowed = {name for group in SURVIVED for name in group.split()} | under_a_condition
    assert kept == dict.fromkeys(allowed, 0x7FFF0000) | refused


def test_clone3_does_not_exist_for_the_sealed_child() -> None:
    """It could start a process, and the filter cannot see its flags. Told this, the C library uses clone."""
    body = (
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "flags = ctypes.create_string_buffer(88)\n"
        "libc.syscall(ctypes.c_long(435), flags, ctypes.c_size_t(88))\n"
        "os.write(1, errno.errorcode[ctypes.get_errno()].encode())"
    )
    assert run(body) == (0, b"ENOSYS")


def test_the_seal_holds_for_a_thread_that_was_there_before() -> None:
    body = (
        "go = threading.Event()\n"
        "def late():\n    go.wait(); socket.socket(); os.write(1, b'open')\n"
        "t = threading.Thread(target=late); t.start()\n"
        "seal(); go.set(); t.join(); os.write(1, b'alive')"
    )
    assert run(body, sealed=False) == FORBIDDEN


def test_what_a_thread_does_it_may_do() -> None:
    # One writer at the end: a memory file has no lock for writers who come at the same moment.
    body = (
        "ran = []\n"
        "def work():\n    b = bytearray(40 << 20); time.sleep(0.01); ran.append(b'ran')\n"
        "ts = [threading.Thread(target=work) for _ in range(3)]\n"
        "for t in ts: t.start()\nfor t in ts: t.join()\n"
        "os.write(1, b''.join(ran))"
    )
    assert run(body) == (0, b"ranranran")


def test_the_c_library_may_still_end_the_child_itself() -> None:
    """Broken memory ends in abort(): that is the picture's doing, and must not look like a forbidden call."""
    assert run("os.abort()") == (-signal.SIGABRT, b"")


def test_a_forbidden_call_is_our_fault_and_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    """If a new libvips needs one more call, every picture fails: that must not read as bad pictures."""
    boot = step.BOOT.replace("\nrun()\n", "\nconfine(); seal()\nopen(0)\n")
    monkeypatch.setattr(step, "BOOT", boot)
    with pytest.raises(PictureStepFault, match="^the decoder made a forbidden call$"):
        make_renditions(fx.jpeg(fx.blocks(60, 40)))


@pytest.mark.parametrize("number", [-1, 1])
def test_a_filter_that_is_not_accepted_stops_the_child(
    number: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers(monkeypatch, number)
    monkeypatch.setattr(child.resource, "setrlimit", lambda *_: None)
    with pytest.raises(OSError, match="system call filter"):
        child.seal()
