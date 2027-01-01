"""The picture step end to end: bytes in, five clean files or one fixed code out (app.pictures)."""

from __future__ import annotations

import hashlib
import io
import logging
import struct
import zlib

import numpy as np
import pytest
from app.pictures import Code, Limits, Pictures, Refused, make_renditions
from PIL import Image, ImageOps

import picture_fixtures as fx

EXPECTED = [
    ("master-2048", "image/jpeg", 2048),
    ("webp-512", "image/webp", 512),
    ("webp-1024", "image/webp", 1024),
    ("webp-1600", "image/webp", 1600),
    ("jpeg-1024", "image/jpeg", 1024),
]


def opened(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))


def fitted(width: int, height: int, edge: int) -> tuple[int, int]:
    scale = min(1.0, edge / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def assert_five_clean_files(made: Pictures, source: bytes, size: tuple[int, int]) -> None:
    assert [(r.name, r.mime) for r in made.renditions] == [(n, m) for n, m, _ in EXPECTED]
    for rendition, (_name, mime, edge) in zip(made.renditions, EXPECTED, strict=True):
        with opened(rendition.data) as picture:
            assert picture.get_format_mimetype() == mime
            assert picture.mode == "RGB"
            assert picture.size == (rendition.width, rendition.height)
            wanted = fitted(*size, edge)
            assert abs(picture.width - wanted[0]) <= 1 and abs(picture.height - wanted[1]) <= 1
            assert picture.width <= min(size[0], edge) and picture.height <= min(size[1], edge)
            assert not {"exif", "icc_profile", "xmp", "comment", "photoshop"} & set(picture.info)
            assert len(picture.getexif()) == 0
        for what, mark in fx.PLANTED.items():
            assert mark not in rendition.data, what
    assert made.source_sha256 == hashlib.sha256(source).hexdigest()


def corners(data: bytes) -> list[tuple[int, ...]]:
    """The six blocks of the reference picture, read at their centres."""
    with opened(data) as picture:
        rgb = picture.convert("RGB")
        w, h = rgb.size
        return [
            rgb.getpixel((w * (2 * x + 1) // 6, h * (2 * y + 1) // 4))
            for y in range(2)
            for x in range(3)
        ]


def close(a: tuple[int, ...], b: tuple[int, ...], within: int = 5) -> bool:
    return all(abs(p - q) <= within for p, q in zip(a, b, strict=True))


REFERENCE = [fx.RGB[name] for row in fx.BLOCKS for name in row]


# --- every fixture, one outcome -----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(fx.TABLE))
def test_every_fixture_gives_five_clean_files_or_its_one_code(name: str) -> None:
    make, code = fx.TABLE[name]
    data = make()
    if code is None:
        heic = {
            "heic, all metadata and a tail": (1536, 1024),
            "heic, 48 MP as a phone tiles it": (8064, 6048),
        }
        size = heic.get(name)  # Pillow has no HEIC reader
        if size is None:
            with opened(data) as source:
                turned = source.getexif().get(0x0112, 1) > 4
                size = source.size[::-1] if turned else source.size
        assert_five_clean_files(make_renditions(data), data, size)
    else:
        with pytest.raises(Refused) as refused:
            make_renditions(data)
        assert refused.value.code is Code[code]


def test_the_codes_are_the_agreed_seven() -> None:
    assert {c.value for c in Code} == {
        "UNSUPPORTED_FORMAT",
        "TOO_MANY_BYTES",
        "TOO_MANY_PIXELS",
        "UNDECODABLE",
        "HASH_MISMATCH",
        "ANIMATED",
        "TIMED_OUT",
    }


# --- metadata: proved present in the input first ------------------------------------------------------------------


def inputs_of(kind: str, data: bytes) -> dict[str, bytes]:
    """What an ordinary reader finds in the input, by kind of metadata."""
    if kind == "heic":  # Pillow has no HEIC reader: the parts are stored as they are
        return dict.fromkeys(("exif", "gps", "xmp", "icc", "thumbnail"), data)
    with opened(data) as picture:
        tags = picture.getexif()
        gps = tags.get_ifd(0x8825)
        assert [float(v) for v in gps[2]] == [12.0, 34.0, 56.78]
        found = {
            "exif": tags[0x010F].encode(),
            "gps": struct.pack(">6I", *(n for v in gps[2] for n in (v.numerator, v.denominator)))
            and fx.DEGREES_NORTH,
            "icc": picture.info["icc_profile"],
        }
        picture.load()
        found["thumbnail"] = picture.info.get("exif", data)
        if kind == "jpeg":
            found["comment"] = picture.info["comment"]
            found["iptc"] = data
        xmp = picture.info.get("xmp") or picture.info.get("XML:com.adobe.xmp", "").encode()
        found["xmp"] = xmp
    return found


@pytest.mark.parametrize(
    ("kind", "data"),
    [
        ("jpeg", fx.planted_jpeg(fx.blocks())),
        ("png", fx.planted_png(fx.blocks())),
        ("webp", fx.planted_webp(fx.blocks())),
        ("heic", fx.heic([*map(list, fx.BLOCKS)], planted=True)),
    ],
)
def test_metadata_is_in_the_input_and_gone_from_every_output(kind: str, data: bytes) -> None:
    found = inputs_of(kind, data)
    marks = {**fx.PLANTED, "gps": fx.DEGREES_NORTH}
    for what, where in found.items():
        assert marks[what] in where, f"{what} is not in the input: the test would prove nothing"
    assert data.endswith(fx.TAIL)
    assert_five_clean_files(make_renditions(data), data, (1536, 1024))


def test_xmp_location_without_any_exif_is_gone_too() -> None:
    data = fx.webp(fx.blocks(), xmp=fx.XMP)
    with opened(data) as picture:
        assert b"GPSLatitude" in picture.info["xmp"] and "exif" not in picture.info
    assert_five_clean_files(make_renditions(data), data, (1536, 1024))


def test_colours_hidden_under_full_transparency_do_not_come_back() -> None:
    rgba = np.zeros((400, 600, 4), np.uint8)
    rgba[:, :300] = (*fx.RGB["blue"], 255)
    rgba[:, 300:] = (*fx.RGB["red"], 0)
    data = fx.png(Image.fromarray(rgba))
    with opened(data) as picture:
        assert picture.getpixel((500, 200)) == (*fx.RGB["red"], 0)
    for rendition in make_renditions(data).renditions:
        with opened(rendition.data) as picture:
            w, h = picture.size
            assert close(picture.getpixel((w * 5 // 6, h // 2)), (255, 255, 255))
            assert close(picture.getpixel((w // 6, h // 2)), fx.RGB["blue"])


def test_a_large_embedded_thumbnail_never_stands_in_for_the_picture() -> None:
    """A cropped or edited photo can still carry its first version as a thumbnail."""
    rows = [["blue"] * 6 for _ in range(6)]
    data = fx.heic(rows, thumbnail="yellow")
    assert b"thmb" in data
    for rendition in make_renditions(data).renditions:
        with opened(rendition.data) as picture:
            centre = picture.getpixel((picture.width // 2, picture.height // 2))
            assert close(centre, fx.RGB["blue"])


@pytest.mark.parametrize("kind", ["jpeg", "heic"])
def test_of_several_pictures_in_a_file_only_the_primary_is_used(kind: str) -> None:
    """Depth maps, previews and bursts: the rest is dropped, and is no animation."""
    if kind == "heic":
        data = fx.heic([["blue"] * 2], other_first="yellow")
    else:
        out = io.BytesIO()
        flat = [Image.new("RGB", (1024, 512), fx.RGB[name]) for name in ("blue", "yellow")]
        flat[0].save(out, "MPO", save_all=True, append_images=flat[1:])
        data = out.getvalue()
        with opened(data) as several:
            assert several.n_frames == 2
    made = make_renditions(data)
    assert_five_clean_files(made, data, (1024, 512))
    for rendition in made.renditions:
        with opened(rendition.data) as picture:
            assert close(picture.getpixel((9, 9)), fx.RGB["blue"])


# --- orientation --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("kind", ["jpeg", "png", "webp"])
def test_all_eight_orientations_match_one_reference(kind: str, orientation: int) -> None:
    picture = fx.stored(fx.blocks(), orientation)
    data = {
        "jpeg": lambda: fx.oriented_jpeg(orientation),
        "png": lambda: fx.png(picture, fx.chunk(b"eXIf", fx.exif(orientation))),
        "webp": lambda: fx.webp(picture, exif=b"Exif\0\0" + fx.exif(orientation)),
    }[kind]()
    with opened(data) as source:
        assert source.getexif()[0x0112] == orientation
        upright = ImageOps.exif_transpose(source).convert("RGB")
        assert upright.size == (1536, 1024)
    for rendition in make_renditions(data).renditions:
        assert rendition.width > rendition.height
        assert all(map(close, corners(rendition.data), REFERENCE))


@pytest.mark.parametrize("exif_too", [True, False])
@pytest.mark.parametrize("orientation", range(1, 9))
def test_a_heic_turned_in_container_and_exif_is_turned_once(
    orientation: int, exif_too: bool
) -> None:
    data = fx.oriented_heic(orientation, exif_too=exif_too)
    assert (b"irot" in data or b"imir" in data) == (orientation != 1)
    assert (fx.exif(orientation) in data) == exif_too
    for rendition in make_renditions(data).renditions:
        assert rendition.width > rendition.height
        assert all(map(close, corners(rendition.data), REFERENCE))


# --- colour -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["jpeg", "png", "webp", "heic"])
def test_a_display_p3_pixel_is_converted_not_dropped(kind: str) -> None:
    flat = Image.new("RGB", (1200, 800), fx.P3_RED)
    data = {
        "jpeg": lambda: fx.planted_jpeg(flat),
        "png": lambda: fx.planted_png(flat),
        "webp": lambda: fx.planted_webp(flat),
        "heic": lambda: fx.heic([["p3red"] * 2], planted=True),
    }[kind]()
    if kind != "heic":
        with opened(data) as source:
            assert close(source.convert("RGB").getpixel((600, 400)), (185, 71, 65), 2)
    for rendition in make_renditions(data).renditions:
        with opened(rendition.data) as picture:
            centre = picture.getpixel((picture.width // 2, picture.height // 2))
            assert close(centre, (200, 60, 60), 3)


def test_a_pixel_without_a_profile_is_left_alone() -> None:
    data = fx.png(Image.new("RGB", (1200, 800), fx.P3_RED))
    for rendition in make_renditions(data).renditions:
        with opened(rendition.data) as picture:
            assert close(picture.getpixel((5, 5)), (185, 71, 65), 3)


def test_a_broken_profile_is_ignored() -> None:
    broken = fx.chunk(b"iCCP", b"x\0\0" + zlib.compress(b"PLANTED-PROFILE" * 20))
    data = fx.png(fx.blocks(), broken)
    made = make_renditions(data)
    assert_five_clean_files(made, data, (1536, 1024))
    assert all(map(close, corners(made.renditions[0].data), REFERENCE))


# --- limits and codes ---------------------------------------------------------------------------------------------


def test_the_byte_limit_is_exact() -> None:
    small = fx.jpeg(fx.blocks(60, 40))
    limits = Limits(max_bytes=len(small))
    assert len(make_renditions(small, limits=limits).renditions) == 5
    with pytest.raises(Refused) as refused:
        make_renditions(small + b"\0", limits=limits)
    assert refused.value.code is Code.TOO_MANY_BYTES
    assert Limits().max_bytes == 20 * 1024 * 1024
    assert Limits().max_pixels == 50_000_000


def test_a_picture_that_is_not_the_announced_one_is_refused() -> None:
    data = fx.jpeg(fx.blocks(60, 40))
    digest = hashlib.sha256(data).hexdigest()
    assert make_renditions(data, sha256=digest).source_sha256 == digest
    with pytest.raises(Refused) as refused:
        make_renditions(data + b"\0", sha256=digest)
    assert refused.value.code is Code.HASH_MISMATCH


def test_the_same_bytes_give_the_same_files() -> None:
    data = fx.planted_jpeg(fx.blocks())
    assert make_renditions(data) == make_renditions(data)


@pytest.mark.parametrize("name", ["jpeg, all metadata and a tail", "jpeg, cut short", "text"])
def test_nothing_about_the_picture_is_logged_or_raised(
    name: str, caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
) -> None:
    caplog.set_level(logging.DEBUG)
    raised = ""
    try:
        make_renditions(fx.TABLE[name][0]())
    except Refused as refused:
        raised = str(refused)
        assert refused.__cause__ is None and refused.__context__ is None
    assert raised in {"", *(c.value for c in Code)}
    assert caplog.records == []
    out, err = capfd.readouterr()
    assert (out, err) == ("", "")
