"""The picture store with the real decoder in a process of its own: what goes in over gRPC, and what then lies in the
bucket. It needs libvips, as the image and CI have it."""

from __future__ import annotations

import ctypes.util
import hashlib
import io
import os
import signal
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import grpc
import pytest
from app.picture_store.bucket import MAX_OBJECT
from app.picture_store.v1 import pictures_pb2 as pb
from app.pictures import PIPELINE_VERSION, PictureDecoder
from moto import mock_aws
from PIL import Image

from picture_fakes import (
    BETA,
    BUCKET,
    Kit,
    answer_of,
    ended,
    made_up_buckets,
    new_id,
    wait_until,
    whole,
)
from picture_fixtures import (
    PLANTED,
    animated,
    blocks,
    phone_heic,
    planted_jpeg,
    planted_png,
    planted_webp,
    png,
    png_bomb,
    progressive,
    soft,
)
from test_picture_decoder import started

pytestmark = pytest.mark.skipif(
    ctypes.util.find_library("vips") is None, reason="libvips is not installed"
)
Code = grpc.StatusCode


def socket_of(folder: Path, tenant: str) -> str:
    return str(folder / f"{tenant}.sock")


@pytest.fixture()
def decoders(tmp_path: Path) -> Iterator[dict[str, subprocess.Popen[bytes]]]:
    """One decoder for each tenant, each a process of its own at a socket of its own."""
    with (
        started(socket_of(tmp_path, "alpha")) as first,
        started(socket_of(tmp_path, "alpha-x")) as second,
    ):
        yield {"alpha": first, "alpha-x": second}


@pytest.fixture()
def kit(tmp_path: Path, decoders: dict[str, subprocess.Popen[bytes]]) -> Iterator[Kit]:
    with mock_aws():
        running = Kit(
            made_up_buckets(),
            make=lambda tenant: PictureDecoder(socket_of(tmp_path, tenant)).make_renditions,
        )
        yield running
        running.stop()


def timed(put: Callable[[], Any]) -> float:
    began = time.monotonic()
    assert len(put().renditions) == 5
    return time.monotonic() - began


def stored(kit: Kit) -> dict[str, bytes]:
    keys = kit.keys()
    return {key: kit.admin.get_object(Bucket=BUCKET, Key=key)["Body"].read() for key in keys}


@pytest.mark.parametrize(
    "make",
    [
        lambda: planted_jpeg(blocks(), 6),
        lambda: planted_png(blocks()),
        lambda: planted_webp(blocks()),
        phone_heic,
    ],
    ids=["jpeg", "png", "webp", "heic"],
)
def test_nothing_planted_in_a_picture_reaches_the_bucket_or_a_reader(kit: Kit, make: Any) -> None:
    data = make()
    there = {name for name, mark in PLANTED.items() if mark in data}
    assert len(there) >= 3, "the fixture must carry what the test looks for"
    picture_id = new_id()
    answer = kit.put(picture_id, data, timeout=60)
    assert answer.pipeline_version == PIPELINE_VERSION
    objects = stored(kit)
    assert len(objects) == 6
    for key, content in objects.items():
        assert not {name for name, mark in PLANTED.items() if mark in content}, key
        assert data[:4096] not in content
    for info in answer.renditions:
        given, body, _ = kit.get(picture_id, info.rendition)
        assert given == info and info.sha256 == hashlib.sha256(body).digest()
        picture = Image.open(io.BytesIO(body))
        assert picture.size == (info.width, info.height)
        assert picture.get_format_mimetype() == info.mime_type
        assert not picture.getexif() and "icc_profile" not in picture.info
    assert kit.delete(picture_id) == 6
    assert kit.keys() == []


@pytest.mark.parametrize(
    ("make", "code"),
    [
        (lambda: b"GIF89a and then text", "UNSUPPORTED_FORMAT"),
        (lambda: b"", "UNSUPPORTED_FORMAT"),
        (png_bomb, "TOO_MANY_PIXELS"),
        (lambda: animated("webp"), "ANIMATED"),
        (lambda: planted_jpeg(blocks())[:3000], "UNDECODABLE"),
    ],
    ids=["other type", "empty", "bomb", "animated", "cut short"],
)
def test_a_refusal_of_the_real_step_is_the_whole_message(kit: Kit, make: Any, code: str) -> None:
    assert answer_of(lambda: kit.put(new_id(), make(), timeout=60)) == (Code.INVALID_ARGUMENT, code)
    assert kit.keys() == []


def test_a_delete_ends_the_real_decoder_in_the_middle(kit: Kit) -> None:
    slow, picture_id = phone_heic(), new_id()
    put = kit.put_later(whole(picture_id, slow), timeout=60)
    wait_until(lambda: ("list_objects_v2", f"alpha/{picture_id}/") in kit.s3.calls)
    time.sleep(0.1)  # the next thing it does is to call the decoder, which needs most of a second
    assert kit.delete(picture_id) == 0
    assert ended(put) == (Code.FAILED_PRECONDITION, "STOPPED_BY_DELETE")
    assert kit.keys() == []
    # The decoder is free for the next one.
    assert len(kit.put(new_id(), planted_png(blocks()), timeout=60).renditions) == 5


@pytest.mark.parametrize("trouble", ["dead", "frozen"])
def test_one_tenants_decoder_in_trouble_is_nobody_elses(
    kit: Kit, decoders: dict[str, subprocess.Popen[bytes]], tmp_path: Path, trouble: str
) -> None:
    data, kept = planted_png(blocks()), new_id()
    kit.put(kept, data, timeout=60)
    normal = timed(lambda: kit.put(new_id(), data, who=BETA, timeout=60))
    if trouble == "dead":
        decoders["alpha"].kill()
        decoders["alpha"].wait(10)
    else:
        decoders["alpha"].send_signal(signal.SIGSTOP)

    began = time.monotonic()
    failing = kit.put_later(whole(new_id(), data), timeout=6)
    # The other tenant, at the same moment: its usual time.
    for _ in range(3):
        assert timed(lambda: kit.put(new_id(), data, who=BETA, timeout=60)) < 2 * normal + 0.5
    # The tenant itself: a clear "try later" before its own deadline, and everything but a put goes on.
    assert ended(failing) == (Code.UNAVAILABLE, "UNAVAILABLE")
    assert time.monotonic() - began < 6
    assert kit.get(kept, pb.RENDITION_JPEG_2048)[1]
    assert kit.page() == ([kept], "")
    assert len(kit.names(kept)) == 6 == len(kit.keys())

    # The decoder comes back: the next put works, and the store was not started again.
    if trouble == "frozen":
        decoders["alpha"].send_signal(signal.SIGCONT)
        assert len(kit.put(new_id(), data, timeout=60).renditions) == 5
    else:
        with started(str(tmp_path / "new.sock")):
            os.replace(tmp_path / "new.sock", socket_of(tmp_path, "alpha"))
            assert len(kit.put(new_id(), data, timeout=60).renditions) == 5
    assert kit.delete(kept) == 6


@pytest.mark.parametrize("levels", ["any value", "black or white"])
def test_the_noisiest_picture_fits_into_what_the_store_takes(kit: Kit, levels: str) -> None:
    # Nothing compresses worse: its files are the largest the decoder can give.
    values = os.urandom(2048 * 2048 * 3)
    if levels == "black or white":
        values = values.translate(bytes(255 * (value % 2) for value in range(256)))
    data = png(Image.frombytes("RGB", (2048, 2048), values))
    assert len(data) <= 20 * 1024 * 1024
    picture_id = new_id()
    answer = kit.put(picture_id, data, timeout=75)
    sizes = [info.size_bytes for info in answer.renditions]
    assert 4 * 1024 * 1024 < sum(sizes) < MAX_OBJECT, sizes
    assert len(kit.get(picture_id, pb.RENDITION_JPEG_2048)[1]) == max(sizes)


def test_one_tenants_heavy_picture_does_not_slow_down_the_other(kit: Kit) -> None:
    data = planted_png(blocks())
    normal = timed(lambda: kit.put(new_id(), data, who=BETA, timeout=60))
    heavy = kit.put_later(
        whole(new_id(), progressive(soft(8064, 6048).convert("CMYK"))), timeout=75
    )
    wait_until(lambda: any(op == "list_objects_v2" for op, _ in kit.s3.calls))
    assert timed(lambda: kit.put(new_id(), data, who=BETA, timeout=60)) < 2 * normal + 0.5
    assert not heavy.done(), "the heavy picture must still be at work for this to say anything"
    assert len(heavy.result().renditions) == 5
