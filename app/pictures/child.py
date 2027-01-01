"""The confined child that decodes one picture: started by ``step.spawn``, it answers with files or an exit number.

Order matters. It takes its limits, loads the decoder, reads the picture's bytes, and seals itself. Only then does
anything look at those bytes. A sealed child can open nothing, and of all system calls it may make only the few that
decoding needs (``_ALLOWED``): any other one ends it. So whatever a picture makes of the decoder, it cannot start a
program, reach a network, touch a file, or signal, read or change another process, its parent included.
"""

from __future__ import annotations

import ctypes
import errno
import os
import resource
import struct
import sys
from typing import NamedTuple

from .outcome import Code, Refused

#: The child's exit numbers. Anything else that is not 0 is our own failure.
EXIT_FAULT = 3
EXIT = {Code.UNDECODABLE: 10, Code.TOO_MANY_PIXELS: 11}

#: Measured with strace over every kind of picture the tests make, on libvips 8.15 and 8.16; the rest is what the C
#: library may turn to on another machine. None of them reaches beyond the child, whatever it is given.
_ALLOWED = (
    "brk munmap mremap madvise "  # memory
    "futex set_robust_list rseq sched_yield restart_syscall exit exit_group "  # threads and the end
    "getpid gettid clock_gettime gettimeofday clock_nanosleep nanosleep getrandom sysinfo "
    "rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack "  # its own signal handlers
    "write writev"  # the answer, to a descriptor it already has
)


class _Only(NamedTuple):
    """A call that is allowed if, of its argument number ``arg``, the bits in ``mask`` are ``value``."""

    call: str
    arg: int
    mask: int
    value: int


# From <seccomp.h>, <sys/prctl.h>, <sys/mman.h> and <linux/sched.h>.
_KILL_PROCESS = 0x80000000
_ERRNO = 0x00050000
_ALLOW = 0x7FFF0000
_MASKED_EQUAL = 7
_ALL_THREADS = 4
_PR_SET_DUMPABLE, _PR_SET_NAME = 4, 15
_PROT_EXEC = 4
_CLONE_THREAD = 0x00010000
_INT = 0xFFFFFFFF


class _Compare(ctypes.Structure):
    """struct scmp_arg_cmp: (argument & a) == b."""

    _fields_ = [
        ("arg", ctypes.c_uint),
        ("op", ctypes.c_int),
        ("a", ctypes.c_uint64),
        ("b", ctypes.c_uint64),
    ]


def main() -> int:
    try:
        confine()
        warm_up()
        data = read_input()
        seal()
    except Exception:
        return EXIT_FAULT
    try:
        write_output(render(data))
    except Refused as refused:
        return EXIT[refused.code]
    except Exception:  # the decoder's words stay here: they may quote the picture
        return EXIT[Code.UNDECODABLE]
    return 0


def confine() -> None:
    memory, output, cpu = map(int, sys.argv[3:6])
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_FSIZE, (output, output))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    # No core dump (it would hold the picture), also where core_pattern is a pipe and RLIMIT_CORE is ignored.
    if ctypes.CDLL(None).prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise OSError("still dumpable")


def warm_up() -> None:
    """Load the decoder and everything it reads from disk."""
    from .decode import allow_only

    allow_only(sys.argv[1])


def read_input() -> bytes:
    with open(0, "rb", closefd=False) as source:
        return source.read()


def seal() -> None:
    """From here on: no new descriptor, and no system call but the allowed ones, in this thread and every other."""
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_attr_set.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    add = lib.seccomp_rule_add_array
    add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p]
    number = lib.seccomp_syscall_resolve_name

    rules = lib.seccomp_init(_KILL_PROCESS)
    failed = [lib.seccomp_attr_set(rules, _ALL_THREADS, 1)]
    failed += [add(rules, _ALLOW, number(name.encode()), 0, None) for name in _ALLOWED.split()]
    for only in (
        _Only("mmap", 2, _PROT_EXEC, 0),
        _Only("mprotect", 2, _PROT_EXEC, 0),
        _Only("clone", 0, _CLONE_THREAD, _CLONE_THREAD),
        _Only("prctl", 0, _INT, _PR_SET_NAME),
        _Only("sched_getaffinity", 0, _INT, 0),
        _Only("tgkill", 0, _INT, os.getpid()),  # abort() signals the process it runs in
    ):
        rule = _Compare(only.arg, _MASKED_EQUAL, only.mask, only.value)
        failed.append(add(rules, _ALLOW, number(only.call.encode()), 1, ctypes.byref(rule)))
    # clone3 hides its flags behind a pointer: say it does not exist, and the C library uses clone.
    failed.append(add(rules, _ERRNO | errno.ENOSYS, number(b"clone3"), 0, None))
    # The C library tries to open files while it decodes, and goes on without them.
    for name in (b"open", b"openat"):
        failed.append(add(rules, _ERRNO | errno.EMFILE, number(name), 0, None))
    resource.setrlimit(resource.RLIMIT_NOFILE, (0, 0))
    if any(failed) or lib.seccomp_load(rules) != 0:
        raise OSError("the system call filter was not accepted")


def render(data: bytes) -> bytes:
    from .decode import five_files

    files = five_files(data, int(sys.argv[2]))
    return b"".join(struct.pack(">III", w, h, len(made)) + made for w, h, made in files)


def write_output(said: bytes) -> None:
    rest = memoryview(said)
    while rest:
        rest = rest[os.write(1, rest) :]


def run() -> None:  # pragma: no cover -- ends the process; every end-to-end test goes through it
    # Not sys.exit: a crash in a library's clean-up must not spoil an answer that is already written.
    os._exit(main())
