"""The decoder child: what it may not do, how it dies, and what its parent makes of that (app.pictures)."""

from __future__ import annotations

import io
import os
import signal
import struct
import time
import tracemalloc
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import pyvips
from app.pictures import (
    Code,
    Limits,
    PictureStepFault,
    Refused,
    child,
    clean,
    make_renditions,
    sniff,
    step,
)
from PIL import Image

import picture_fixtures as fx

SMALL = Limits(cpu_seconds=2, wall_seconds=20)


def run(body: str, limits: Limits = SMALL, *, sealed: bool = True) -> tuple[int, bytes]:
    """``body`` in a child that is confined, warmed up and (unless told otherwise) sealed as the real one."""
    modules = "import ctypes, errno, os, resource, signal, socket, threading, time\n"
    # Asked for now: a sealed child may not even do that, and would die there and not where the test means.
    modules += "PARENT = os.getppid()\n"
    seal = "seal()" if sealed else ""
    code = step.BOOT.replace("\nrun()\n", f"\nconfine(); warm_up()\n{modules}{seal}\n{body}\n")
    assert code != step.BOOT
    return step.spawn(b"", "jpeg", limits, boot=code)


def attempt(statement: str) -> str:
    """Python that runs ``statement`` and prints the error number it met, or ``done``."""
    return (
        f"try:\n    {statement}\n    os.write(1, b'done')\n"
        "except OSError as e:\n    os.write(1, errno.errorcode[e.errno].encode())"
    )


def test_the_harness_itself_can_print() -> None:
    assert run(attempt("pass")) == (0, b"done")


def test_only_the_loader_for_the_type_is_open() -> None:
    body = (
        "import pyvips\n"
        "for name in ('jpegload_buffer', 'pngload_buffer', 'gifload_buffer', 'svgload_buffer'):\n"
        "    try: getattr(pyvips.Image, name)(b'x')\n"
        "    except pyvips.Error as e: os.write(1, b'B' if 'operation is blocked' in str(e) else b'-')"
    )
    assert run(body) == (0, b"-BBB")


def test_the_environment_holds_only_decoder_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BUCKET_KEY", "PLANTED-IN-PARENT")
    status, said = run("os.write(1, ' '.join(os.environ).encode())")
    assert status == 0
    assert set(said.decode().split()) - {"LC_CTYPE"} == set(step.ENVIRONMENT)
    assert step.ENVIRONMENT == {
        "MALLOC_ARENA_MAX": "2",
        "VIPS_BLOCK_UNTRUSTED": "1",
        "VIPS_CONCURRENCY": "1",
    }


def test_no_other_descriptor_reaches_the_child(tmp_path: Path) -> None:
    with open(tmp_path / "held", "w") as held:
        os.set_inheritable(held.fileno(), True)
        assert run(attempt(f"os.fstat({held.fileno()})"), sealed=False) == (0, b"EBADF")


def test_memory_stops_at_the_limit() -> None:
    body = "import os\ntry:\n    b = bytearray({n} << 20); os.write(1, b'got')\nexcept MemoryError:\n    os.write(1, b'refused')"
    limits = Limits(max_memory=512 << 20, cpu_seconds=10)
    assert run(body.format(n=600), limits) == (0, b"refused")
    assert run(body.format(n=100), limits) == (0, b"got")


def test_output_stops_at_the_limit() -> None:
    body = "import os\ntry:\n    n = os.write(1, bytes(5000)); n += os.write(1, bytes(5000))\nexcept OSError:\n    os._exit(9)"
    status, said = run(body, Limits(max_output=4096))
    assert status == 9
    assert len(said) == 4096


def test_cpu_time_stops_at_the_limit() -> None:
    before = time.monotonic()
    status, _ = run("while True: pass", Limits(cpu_seconds=1, wall_seconds=60))
    assert status == -signal.SIGXCPU
    assert time.monotonic() - before < 55


def test_an_idle_child_is_killed_and_reaped() -> None:
    assert run("time.sleep(60)", Limits(wall_seconds=3)) == (step.OUT_OF_TIME, b"")
    with pytest.raises(ChildProcessError):
        os.waitpid(-1, os.WNOHANG)


def test_the_real_step_dies_at_its_own_limits() -> None:
    """The limits reach the real decode: a picture that is fine by default fails under a smaller cap."""
    data = fx.phone_heic(planted=False)
    with pytest.raises(Refused) as refused:
        make_renditions(data, limits=Limits(max_memory=300 << 20))
    assert refused.value.code is Code.UNDECODABLE


# --- what the parent makes of an end ------------------------------------------------------------------------------

JPEG = fx.jpeg(fx.blocks(60, 40))


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (child.EXIT[Code.UNDECODABLE], Code.UNDECODABLE),
        (child.EXIT[Code.TOO_MANY_PIXELS], Code.TOO_MANY_PIXELS),
        (-signal.SIGXCPU, Code.TIMED_OUT),
        (-signal.SIGSEGV, Code.UNDECODABLE),
        (-signal.SIGABRT, Code.UNDECODABLE),
        (-signal.SIGTRAP, Code.UNDECODABLE),  # GLib ends a program so when memory runs out
    ],
)
def test_each_end_of_the_child_has_one_code(
    status: int, code: Code, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(step, "spawn", lambda *a, **k: (status, b""))
    with pytest.raises(Refused) as refused:
        make_renditions(JPEG)
    assert refused.value.code is code


@pytest.mark.parametrize("status", [1, 2, child.EXIT_FAULT, 77, -signal.SIGKILL])
def test_our_own_failure_is_never_blamed_on_the_picture(
    status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(step, "spawn", lambda *a, **k: (status, b"PLANTED"))
    with pytest.raises(PictureStepFault) as fault:
        make_renditions(JPEG)
    assert str(fault.value) == "the decoder ended abnormally"


def test_a_child_that_cannot_start_is_our_failure() -> None:
    status, _ = step.spawn(b"", "jpeg", SMALL, boot="raise SystemExit('PLANTED')")
    assert status == 1


GOOD = [(r.width, r.height, r.data) for r in make_renditions(JPEG).renditions]


def framed(files: list[tuple[int, int, bytes]]) -> bytes:
    return b"".join(struct.pack(">III", w, h, len(d)) + d for w, h, d in files)


def swapped(index: int, file: tuple[int, int, bytes]) -> list[tuple[int, int, bytes]]:
    return [file if i == index else good for i, good in enumerate(GOOD)]


@pytest.mark.parametrize(
    "said",
    [
        b"",
        framed(GOOD[:4]),
        framed([*GOOD, GOOD[0]]),
        framed(GOOD)[:-1],
        framed(GOOD) + b"\0",
        framed(swapped(0, GOOD[1])),
        framed(swapped(1, GOOD[0])),
        framed(swapped(0, (60, 40, GOOD[0][2] + b"tail"))),
        framed(swapped(0, (60, 40, GOOD[0][2] + b"\0"))),
        framed(swapped(0, (60, 40, fx.planted_jpeg(fx.blocks(60, 40))))),
        framed(swapped(0, (60, 40, fx.jpeg(fx.blocks(60, 40), comment=b"PLANTED-COMMENT")))),
        framed(swapped(1, (60, 40, fx.planted_webp(fx.blocks(60, 40))))),
        framed(swapped(0, (4000, 40, GOOD[0][2]))),
        framed(swapped(0, (0, 40, GOOD[0][2]))),
    ],
)
def test_the_parent_does_not_trust_what_the_child_says(
    said: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(step, "spawn", lambda *a, **k: (0, framed(GOOD)))
    assert len(make_renditions(JPEG).renditions) == 5
    monkeypatch.setattr(step, "spawn", lambda *a, **k: (0, said))
    with pytest.raises(PictureStepFault) as fault:
        make_renditions(JPEG)
    assert str(fault.value) == "the decoder's answer is not five clean files"


@pytest.mark.parametrize("cut", [0, 1, 3, 5, 21, 200, -2, -1])
def test_a_cut_output_is_never_clean(cut: int) -> None:
    whole_jpeg, whole_webp = GOOD[0][2], GOOD[1][2]
    assert clean.clean_size("image/jpeg", whole_jpeg) == (60, 40)
    assert clean.clean_size("image/webp", whole_webp) == (60, 40)
    assert clean.clean_size("image/jpeg", whole_jpeg[:cut]) is None
    assert clean.clean_size("image/webp", whole_webp[:cut]) is None


def claiming(index: int, width: int, height: int) -> bytes:
    """A good output whose own header says another size."""
    data = bytearray(GOOD[index][2])
    if index == 0:
        at = data.index(b"\xff\xc0") + 5
        data[at : at + 4] = struct.pack(">HH", height, width)
    else:
        at = data.index(b"\x9d\x01\x2a") + 3
        data[at : at + 4] = struct.pack("<HH", width, height)
    return bytes(data)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("size", [(16000, 16000), (61, 40), (60, 41), (40, 60), (0, 0)])
def test_the_size_inside_a_file_must_be_the_one_announced(
    index: int, size: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Who opens the file later believes its header, not us."""
    assert claiming(index, 60, 40) == GOOD[index][2]
    answer = framed(swapped(index, (60, 40, claiming(index, *size))))
    monkeypatch.setattr(step, "spawn", lambda *a, **k: (0, answer))
    with pytest.raises(PictureStepFault, match="not five clean files"):
        make_renditions(JPEG)


def jpeg_part(marker: int, body: bytes = b"") -> bytes:
    return struct.pack(">BBH", 0xFF, marker, len(body) + 2) + body


@pytest.mark.parametrize(
    "data",
    [
        b"\xff\xd8\xff\xd9",
        b"\xff\xd8" + jpeg_part(0xC0) + b"\xff\xd9",
        b"\xff\xd8" + jpeg_part(0xC0, b"\x08\0\x28\0\x3c\x03") * 2 + b"\xff\xd9",
        b"RIFF\x0c\0\0\0WEBPVP8 \0\0\0\0",
    ],
)
def test_a_file_without_one_size_is_not_clean(data: bytes) -> None:
    mime = "image/webp" if data.startswith(b"RIFF") else "image/jpeg"
    assert clean.clean_size(mime, data) is None


def test_a_file_may_be_neither_too_wide_nor_too_high(monkeypatch: pytest.MonkeyPatch) -> None:
    for size in ((4000, 40), (40, 4000)):
        file = fx.jpeg(fx.blocks(*size))
        assert clean.clean_size("image/jpeg", file) == size
        answer = framed(swapped(0, (*size, file)))
        monkeypatch.setattr(step, "spawn", lambda *a, answer=answer, **k: (0, answer))
        with pytest.raises(PictureStepFault, match="not five clean files"):
            make_renditions(JPEG)


@pytest.mark.parametrize("wrong", [-2, 2, 1 << 20])
def test_a_webp_must_be_as_long_as_it_says(wrong: int) -> None:
    good = GOOD[1][2]
    said = struct.unpack("<I", good[4:8])[0]
    assert clean.clean_size("image/webp", good) == (60, 40)
    spoilt = good[:4] + struct.pack("<I", said + wrong) + good[8:]
    assert clean.clean_size("image/webp", spoilt) is None


def test_a_jpeg_header_may_hold_no_thumbnail() -> None:
    rest = GOOD[0][2][2:]
    jfif = b"JFIF\0\1\1\0\0\1\0\1"
    plain = b"\xff\xd8" + jpeg_part(0xE0, jfif + b"\0\0") + rest
    assert clean.clean_size("image/jpeg", plain) == (60, 40)
    thumbnail = b"\xff\xd8" + jpeg_part(0xE0, jfif + b"\1\1" + b"abc") + rest
    assert clean.clean_size("image/jpeg", thumbnail) is None


def test_a_jpeg_holds_no_segment_but_the_few_a_picture_needs() -> None:
    good, needed = GOOD[0][2], {0xC4, 0xDA, 0xDB, 0xDD}
    for marker in range(1, 0xFF):
        spoilt = good[:2] + jpeg_part(marker, b"12345678") + good[2:]
        taken = clean.clean_size("image/jpeg", spoilt) is not None
        assert taken == (marker in needed), hex(marker)
    assert clean.clean_size("image/jpeg", fx.progressive(fx.blocks(60, 40))) is None


def test_no_word_of_the_decoder_gets_out(capfd: pytest.CaptureFixture[str]) -> None:
    assert run("os.write(2, b'PLANTED'); os.write(1, b'said')") == (0, b"said")
    assert capfd.readouterr() == ("", "")


def riff(body: bytes) -> bytes:
    return b"RIFF" + struct.pack("<I", len(body) + 4) + b"WEBP" + body


@pytest.mark.parametrize(
    ("mime", "data"),
    [
        ("image/webp", riff((b"XXXX" + bytes(4)) * (31 << 17))),
        ("image/webp", riff((b"VP8 " + bytes(4)) * (31 << 17))),
        ("image/jpeg", b"\xff\xd8" + jpeg_part(0xDB) * (31 << 18)),
        ("image/jpeg", b"\xff\xd8" + jpeg_part(0xDA) + b"\xff\0" * (31 << 19)),
        ("image/jpeg", b"\xff\xd8" + (jpeg_part(0xDA) + b"\0") * (31 << 17)),
    ],
    ids=["empty chunks", "empty pictures", "empty tables", "stuffed bytes", "empty scans"],
)
def test_a_hostile_answer_costs_its_reader_next_to_nothing(mime: str, data: bytes) -> None:
    """This runs in the process that holds the keys: 31 MiB of tiny parts must cost neither its memory nor its time."""
    tracemalloc.start()
    before = time.monotonic()
    try:
        assert clean.clean_size(mime, data) is None
        took, peak = time.monotonic() - before, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1 << 20
    assert took < 1


def test_many_item_types_cost_the_caller_no_memory() -> None:
    entries = b"".join(
        struct.pack(">I4sIHHI", 20, b"infe", 2 << 24, 0, 0, number) for number in range(200_000)
    )
    table = struct.pack(">I4sIH", len(entries) + 14, b"iinf", 0, 0) + entries
    data = ftyp() + struct.pack(">I4sI", len(table) + 12, b"meta", 0) + table
    tracemalloc.start()
    try:
        assert sniff.picture_type(data) == "heic"
        assert tracemalloc.get_traced_memory()[1] < 1 << 20
    finally:
        tracemalloc.stop()


# --- the child's own functions, in this process -------------------------------------------------------------------


def test_the_child_sets_its_limits_before_it_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(child, "confine", lambda: calls.append("confine"))
    monkeypatch.setattr(child, "warm_up", lambda: calls.append("warm_up"))
    monkeypatch.setattr(child, "seal", lambda: calls.append("seal"))
    monkeypatch.setattr(child, "read_input", lambda: calls.append("read") or JPEG)
    monkeypatch.setattr(child, "write_output", lambda said: calls.append(f"write {len(said) > 0}"))
    monkeypatch.setattr(child.sys, "argv", ["-c", "jpeg", *map(str, Limits().for_child())])
    assert child.main() == 0
    assert calls == ["confine", "warm_up", "read", "seal", "write True"]


@pytest.mark.parametrize(
    ("stage", "error", "status"),
    [
        ("confine", OSError("PLANTED"), child.EXIT_FAULT),
        ("warm_up", ImportError("PLANTED"), child.EXIT_FAULT),
        ("render", ValueError("PLANTED"), child.EXIT[Code.UNDECODABLE]),
        ("render", MemoryError(), child.EXIT[Code.UNDECODABLE]),
        ("render", Refused(Code.TOO_MANY_PIXELS), child.EXIT[Code.TOO_MANY_PIXELS]),
        ("write_output", OSError("PLANTED"), child.EXIT[Code.UNDECODABLE]),
    ],
)
def test_the_child_answers_every_error_with_a_number(
    stage: str,
    error: Exception,
    status: int,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    def fail(*_args: object) -> None:
        raise error

    for name in ("confine", "warm_up", "seal", "write_output"):
        monkeypatch.setattr(child, name, lambda *_: None)
    monkeypatch.setattr(child, "read_input", lambda: JPEG)
    monkeypatch.setattr(child, stage, fail)
    monkeypatch.setattr(child.sys, "argv", ["-c", "jpeg", *map(str, Limits().for_child())])
    assert child.main() == status
    assert capfd.readouterr() == ("", "")


def answers(monkeypatch: pytest.MonkeyPatch, number: int) -> None:
    """Every C function the child calls answers ``number``; no limit really changes in this process."""
    library = MagicMock()
    for name in ("prctl", "seccomp_attr_set", "seccomp_load", "seccomp_rule_add_array"):
        getattr(library, name).return_value = number
    monkeypatch.setattr(child.ctypes, "CDLL", lambda *_a, **_k: library)


def test_the_limits_come_from_the_command_line(monkeypatch: pytest.MonkeyPatch) -> None:
    kept: dict[int, tuple[int, int]] = {}
    answers(monkeypatch, 0)
    monkeypatch.setattr(child.resource, "setrlimit", kept.__setitem__)
    monkeypatch.setattr(child.sys, "argv", ["-c", "jpeg", *map(str, Limits().for_child())])
    child.confine()
    child.seal()
    assert kept == {
        child.resource.RLIMIT_AS: (768 << 20, 768 << 20),
        child.resource.RLIMIT_FSIZE: (32 << 20, 32 << 20),
        child.resource.RLIMIT_CPU: (30, 31),
        child.resource.RLIMIT_NOFILE: (0, 0),
    }


def test_a_child_that_stays_dumpable_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    answers(monkeypatch, -1)
    monkeypatch.setattr(child.resource, "setrlimit", lambda *_: None)
    monkeypatch.setattr(child.sys, "argv", ["-c", "jpeg", *map(str, Limits().for_child())])
    with pytest.raises(OSError, match="dumpable"):
        child.confine()


@pytest.mark.parametrize("kind", ["jpeg", "heic"])
def test_every_loader_is_blocked_before_one_is_opened(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.pictures import decode

    said: list[tuple[str, bool]] = []
    monkeypatch.setattr(decode.pyvips, "operation_block_set", lambda *a: said.append(a))
    monkeypatch.setattr(child.sys, "argv", ["-c", kind])
    child.warm_up()
    names = {"jpeg": "VipsForeignLoadJpeg", "heic": "VipsForeignLoadHeif"}
    assert said == [("VipsForeignLoad", True), (names[kind], False)]


def test_the_picture_and_the_answer_are_the_two_descriptors(tmp_path: Path) -> None:
    kept = os.dup(0), os.dup(1)
    with open(tmp_path / "in", "w+b") as source, open(tmp_path / "out", "w+b") as answer:
        source.write(b"picture")
        source.seek(0)
        os.dup2(source.fileno(), 0)
        os.dup2(answer.fileno(), 1)
        try:
            read = child.read_input()
            child.write_output(b"answer")
        finally:
            for number, descriptor in enumerate(kept):
                os.dup2(descriptor, number)
                os.close(descriptor)
    assert read == b"picture"
    assert (tmp_path / "out").read_bytes() == b"answer"


def test_the_header_alone_refuses_a_bomb(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refused before a pixel is asked for: the step that decodes is never reached."""
    from app.pictures import decode

    monkeypatch.setattr(decode, "_master", lambda *_: pytest.fail("decoded"))
    with pytest.raises(Refused) as refused:
        decode.five_files(fx.png_bomb(), Limits().max_pixels)
    assert refused.value.code is Code.TOO_MANY_PIXELS


@pytest.mark.parametrize(
    "name", [n for n, (_, c) in fx.TABLE.items() if c in {"ANIMATED", "UNSUPPORTED_FORMAT"}]
)
def test_what_the_bytes_already_tell_starts_no_child(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(step, "spawn", lambda *_a, **_k: pytest.fail("a child was started"))
    with pytest.raises(Refused):
        make_renditions(fx.TABLE[name][0]())


def ftyp(brand: bytes = b"mif1") -> bytes:
    return struct.pack(">I", 16) + b"ftyp" + brand + bytes(4)


def item_table(codec: bytes, version: int) -> bytes:
    """A meta box listing one item, in either of the two layouts of the item table."""
    wide = version == 3
    entry = bytes([version, 0, 0, 0]) + bytes(4 if wide else 2) + bytes(2) + codec + b"\0"
    entry = struct.pack(">I", len(entry) + 8) + b"infe" + entry
    table = (b"\1\0\0\0" + bytes(4) if wide else bytes(4) + bytes(2)) + entry
    table = struct.pack(">I", len(table) + 8) + b"iinf" + table
    return bytes(4) + table


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize(("codec", "kind"), [(b"hvc1", "heic"), (b"av01", None), (b"unci", None)])
def test_the_codec_is_read_from_the_item_table(
    codec: bytes, kind: str | None, version: int
) -> None:
    body = item_table(codec, version)
    short = struct.pack(">I", len(body) + 8) + b"meta" + body
    to_the_end = struct.pack(">I", 0) + b"meta" + body
    long = struct.pack(">I", 1) + b"meta" + struct.pack(">Q", len(body) + 16) + body
    for meta in (short, to_the_end, long):
        assert sniff.picture_type(ftyp() + meta) == kind


def test_many_boxes_take_no_time_to_read() -> None:
    """This runs in the caller's own process: a crafted file must not hold it."""
    meta = struct.pack(">I", 12) + b"meta" + bytes(4)
    before = time.monotonic()
    assert sniff.picture_type(ftyp() + meta * 30_000) == "heic"
    # It was minutes when each search ran to the end of the file.
    assert time.monotonic() - before < 10


def test_a_box_that_claims_no_room_ends_the_search() -> None:
    assert sniff.picture_type(ftyp() + struct.pack(">I", 4) + b"meta" + bytes(40)) == "heic"


def test_a_large_webp_is_scaled_while_it_is_decoded() -> None:
    from app.pictures import decode

    files = decode.five_files(fx.webp(fx.blocks(6000, 3000)), 18_000_000)
    assert [(w, h) for w, h, _ in files][0] == (2048, 1024)
    with pytest.raises(pyvips.Error):
        decode.five_files(fx.webp(fx.soft(6000, 3000))[:-20000], 18_000_000)


def test_transparency_becomes_white() -> None:
    from app.pictures import decode

    files = decode.five_files(fx.png(Image.new("RGBA", (30, 20), (9, 9, 9, 0))), 600)
    assert Image.open(io.BytesIO(files[0][2])).getpixel((5, 5)) == (255, 255, 255)


@pytest.mark.parametrize(
    ("data", "kind"),
    [
        (b"\x89PNG\r\n\x1a\n", "png"),
        (b"\x89PNG\r\n\x1a\n" + bytes(12) * 3, "png"),
        (fx.webp(fx.blocks(60, 40))[:40], "webp"),
    ],
)
def test_a_file_without_frames_is_not_animated(data: bytes, kind: str) -> None:
    assert not sniff.is_animated(data, kind)
