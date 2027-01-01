"""The only place an uploaded picture is decoded. Runs in the confined child (``child.py``), never in the parent."""

from __future__ import annotations

import pyvips

from .outcome import SIZES, Code, Refused

_LOADERS = {
    "jpeg": "VipsForeignLoadJpeg",
    "png": "VipsForeignLoadPng",
    "webp": "VipsForeignLoadWebp",
    "heic": "VipsForeignLoadHeif",
}
_WHITE = [255, 255, 255]


def allow_only(kind: str) -> None:
    """Block every libvips loader but the one for ``kind``.

    Naming a loader also makes libvips set it up, HEVC plugin included: the sealed child could not open that later.
    """
    pyvips.operation_block_set("VipsForeignLoad", True)
    pyvips.operation_block_set(_LOADERS[kind], False)


def five_files(data: bytes, max_pixels: int) -> list[tuple[int, int, bytes]]:
    """``(width, height, bytes)`` for each of ``SIZES``.

    ``fail_on="error"`` refuses a file that is cut short but not one with stray bytes, as some phones write them.
    """
    image = _opened(data)
    # Only the header has been read so far.
    if image.width * image.height > max_pixels:
        raise Refused(Code.TOO_MANY_PIXELS)
    shrink = 2 * SIZES[0].edge / max(image.width, image.height)
    if shrink < 1 and image.get("vips-loader").startswith("webpload"):
        # A 48 MP WebP does not fit in the child's memory at full size, and its decoder can scale as it goes. Twice
        # the size of the master leaves the fine work to libvips.
        image = _opened(data, scale=shrink)
    master = _master(image)
    return [_file(master, size.mime, size.edge, size.quality) for size in SIZES]


def _opened(data: bytes, **options: float) -> pyvips.Image:
    return pyvips.Image.new_from_buffer(data, "", access="sequential", fail_on="error", **options)


def _master(image: pyvips.Image) -> pyvips.Image:
    """Upright, sRGB, opaque, 2048 px at most, all pixels decoded.

    ``thumbnail_image`` applies the EXIF orientation once. For a HEIC, libvips has already applied the container's
    turn and dropped the EXIF one. ``thumbnail_buffer`` will not do, though it is quicker: it lets a file that is cut
    short pass whatever its ``fail_on`` says, and may take a HEIC's embedded thumbnail for the picture.
    """
    edge = SIZES[0].edge
    small = image.thumbnail_image(edge, height=edge, size="down", export_profile="srgb")
    if small.hasalpha():
        small = small.flatten(background=_WHITE)
    return small.colourspace("srgb").cast("uchar").copy_memory()


def _file(master: pyvips.Image, mime: str, edge: int, quality: int) -> tuple[int, int, bytes]:
    image = master.thumbnail_image(edge, height=edge, size="down")
    if mime == "image/jpeg":
        data = image.jpegsave_buffer(Q=quality, keep="none", optimize_coding=True)
    else:
        data = image.webpsave_buffer(Q=quality, keep="none")
    return image.width, image.height, data
