"""Synthetic pictures for the picture step (app.pictures). Every byte is made here; no real photo is involved.

The EXIF, GPS, XMP, ICC and HEIF parts are written by hand, so a test can plant exact bytes and show they were in
the input before it claims they are gone from the output. To look at them: ``python tests/picture_fixtures.py DIR``.
"""

from __future__ import annotations

import base64
import io
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

HEVC = json.loads((Path(__file__).parent / "fixtures/pictures/hevc_tiles.json").read_text())
TILE = HEVC["size"]
RGB = {name: tuple(value) for name, value in HEVC["colours"].items()}
#: The upright reference picture: 3 x 2 blocks, no two alike, so every orientation is told apart.
BLOCKS = (("red", "green", "blue"), ("yellow", "cyan", "grey"))
P3_RED = RGB["p3red"]

#: A made-up place, as the GPS directory stores it: the bytes a test looks for again in the output.
DEGREES_NORTH = struct.pack(">6I", 12, 1, 34, 1, 5678, 100)
DEGREES_EAST = struct.pack(">6I", 98, 1, 7, 1, 6543, 100)
THUMBNAIL_MARK = b"PLANTED-THUMBNAIL"
TAIL = b"<script>PLANTED-TAIL</script>PK\x03\x04PLANTED-ZIP"
XMP = (
    b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><exif:GPSLatitude>12,34.5678N PLANTED-XMP</exif:GPSLatitude>'
    b"</x:xmpmeta>"
)
#: Everything planted that must never reach an output.
PLANTED = {
    "exif": b"PLANTED-CAMERA",
    "artist": b"PLANTED-ARTIST",
    "degrees north": DEGREES_NORTH,
    "degrees east": DEGREES_EAST,
    "thumbnail": THUMBNAIL_MARK,
    "xmp": b"PLANTED-XMP",
    "icc": b"PLANTED-PROFILE",
    "comment": b"PLANTED-COMMENT",
    "iptc": b"PLANTED-IPTC",
    "tail": b"PLANTED-TAIL",
    "zip": b"PLANTED-ZIP",
}


# --- pixels -------------------------------------------------------------------------------------------------------


def blocks(width: int = 1536, height: int = 1024) -> Image.Image:
    small = Image.new("RGB", (3, 2))
    for y, row in enumerate(BLOCKS):
        for x, name in enumerate(row):
            small.putpixel((x, y), RGB[name])
    return small.resize((width, height), Image.Resampling.NEAREST)


#: What a file with EXIF orientation N stores: the upright picture put through the INVERSE of N's correction.
STORED = {
    1: None,
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,
}


def stored(picture: Image.Image, orientation: int) -> Image.Image:
    step = STORED[orientation]
    return picture if step is None else picture.transpose(step)


def noise(width: int, height: int) -> Image.Image:
    small = np.random.default_rng(7).integers(0, 255, (height // 8, width // 8, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((width, height), Image.Resampling.BICUBIC)


# --- metadata -----------------------------------------------------------------------------------------------------


def _entry(tag: int, kind: int, count: int, value: bytes) -> bytes:
    return struct.pack(">HHI", tag, kind, count) + value.ljust(4, b"\0")


def exif(orientation: int = 1) -> bytes:
    """A TIFF block: camera, artist, orientation, a GPS directory and an embedded thumbnail."""
    camera, artist = b"PLANTED-CAMERA\0", b"PLANTED-ARTIST\0"
    thumb = jpeg(Image.new("RGB", (16, 16), RGB["red"]), comment=THUMBNAIL_MARK)
    heap_at = 8 + (2 + 4 * 12 + 4) + (2 + 4 * 12 + 4) + (2 + 3 * 12 + 4)
    gps_at, ifd1_at = 8 + 54, 8 + 54 + 54
    offsets, heap = [], b""
    for blob in (camera, artist, DEGREES_NORTH, DEGREES_EAST, thumb):
        offsets.append(heap_at + len(heap))
        heap += blob + b"\0" * (len(blob) % 2)
    at = [struct.pack(">I", offset) for offset in offsets]
    ifd0 = [
        _entry(0x010F, 2, len(camera), at[0]),
        _entry(0x0112, 3, 1, struct.pack(">H", orientation)),
        _entry(0x013B, 2, len(artist), at[1]),
        _entry(0x8825, 4, 1, struct.pack(">I", gps_at)),
    ]
    gps = [
        _entry(1, 2, 2, b"N\0"),
        _entry(2, 5, 3, at[2]),
        _entry(3, 2, 2, b"W\0"),
        _entry(4, 5, 3, at[3]),
    ]
    ifd1 = [
        _entry(0x0103, 3, 1, struct.pack(">H", 6)),
        _entry(0x0201, 4, 1, at[4]),
        _entry(0x0202, 4, 1, struct.pack(">I", len(thumb))),
    ]
    out = b"MM\0*" + struct.pack(">I", 8)
    for entries, following in ((ifd0, ifd1_at), (gps, 0), (ifd1, 0)):
        out += struct.pack(">H", len(entries)) + b"".join(entries) + struct.pack(">I", following)
    return out + heap


def p3_profile() -> bytes:
    """A minimal Display P3 matrix profile whose description is a planted string."""

    def xyz(*values: float) -> bytes:
        return b"XYZ \0\0\0\0" + struct.pack(">3i", *(round(v * 65536) for v in values))

    def srgb(v: float) -> float:
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    curve = b"curv\0\0\0\0" + struct.pack(">I", 1024)
    curve += b"".join(struct.pack(">H", round(srgb(i / 1023) * 65535)) for i in range(1024))
    name = b"PLANTED-PROFILE\0"
    desc = b"desc\0\0\0\0" + struct.pack(">I", len(name)) + name + b"\0" * 78
    tags = {
        b"desc": desc,
        b"cprt": b"text\0\0\0\0PLANTED-PROFILE\0",
        b"wtpt": xyz(0.9642, 1.0, 0.8249),
        b"rXYZ": xyz(0.5151, 0.2412, -0.0011),
        b"gXYZ": xyz(0.2920, 0.6922, 0.0419),
        b"bXYZ": xyz(0.1571, 0.0666, 0.7841),
        b"rTRC": curve,
        b"gTRC": curve,
        b"bTRC": curve,
    }
    at = 128 + 4 + 12 * len(tags)
    table, body = struct.pack(">I", len(tags)), b""
    for tag, data in tags.items():
        table += tag + struct.pack(">II", at + len(body), len(data))
        body += data + b"\0" * (-len(data) % 4)
    header = struct.pack(">I4sI", at + len(body), b"none", 0x02400000) + b"mntrRGB XYZ "
    header += struct.pack(">6H", 2026, 1, 1, 0, 0, 0) + b"acsp" + b"\0" * 28
    header += struct.pack(">3i", 63190, 65536, 54061)
    return header.ljust(128, b"\0") + table + body


# --- JPEG ---------------------------------------------------------------------------------------------------------


def jpeg(
    picture: Image.Image, *, comment: bytes = b"", quality: int = 92, **options: object
) -> bytes:
    out = io.BytesIO()
    if comment:
        options["comment"] = comment
    picture.save(out, "JPEG", quality=quality, **options)
    return out.getvalue()


def planted_jpeg(picture: Image.Image, orientation: int = 1) -> bytes:
    """``picture`` with every kind of metadata a JPEG carries, and script and zip bytes after its end."""
    plain = jpeg(picture, comment=b"PLANTED-COMMENT", icc_profile=p3_profile(), subsampling=0)
    parts = [
        (0xE1, b"Exif\0\0" + exif(orientation)),
        (0xE1, b"http://ns.adobe.com/xap/1.0/\0" + XMP),
        (0xED, b"Photoshop 3.0\0" + b"8BIM\x04\x04\0\0\0\0\0\x0fPLANTED-IPTC\0\0\0\0"),
    ]
    head = b"".join(struct.pack(">BBH", 0xFF, m, len(b) + 2) + b for m, b in parts)
    return plain[:2] + head + plain[2:] + TAIL


def oriented_jpeg(orientation: int) -> bytes:
    return jpeg(stored(blocks(), orientation), exif=b"Exif\0\0" + exif(orientation), subsampling=0)


def jpeg_claiming(width: int, height: int) -> bytes:
    """A small JPEG whose header claims another size."""
    data = bytearray(jpeg(Image.new("RGB", (16, 16))))
    at = data.index(b"\xff\xc0")
    data[at + 5 : at + 9] = struct.pack(">HH", height, width)
    return bytes(data)


# --- PNG ----------------------------------------------------------------------------------------------------------


def chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def png(picture: Image.Image, *extra: bytes) -> bytes:
    """``picture`` as a PNG with ``extra`` chunks right after its header."""
    out = io.BytesIO()
    picture.save(out, "PNG")
    data = out.getvalue()
    return data[:33] + b"".join(extra) + data[33:]


def planted_png(picture: Image.Image, orientation: int = 1) -> bytes:
    return (
        png(
            picture,
            chunk(b"iCCP", b"PLANTED-PROFILE\0\0" + zlib.compress(p3_profile())),
            chunk(b"eXIf", exif(orientation)),
            chunk(b"tEXt", b"Comment\0PLANTED-COMMENT"),
            chunk(b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + XMP),
        )
        + TAIL
    )


def png_bomb(side: int = 16000) -> bytes:
    """A real, valid PNG of ``side`` squared grey pixels in well under a megabyte."""
    packer = zlib.compressobj(9)
    row = b"\0" * (side + 1)
    body = b"".join(packer.compress(row) for _ in range(side)) + packer.flush()
    head = struct.pack(">IIBBBBB", side, side, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", body) + chunk(b"IEND", b"")


def animated(kind: str, frames: int = 2) -> bytes:
    pictures = [Image.new("RGB", (64, 64), RGB[name]) for name in ("red", "blue", "green")][:frames]
    out = io.BytesIO()
    pictures[0].save(out, kind, save_all=True, append_images=pictures[1:], duration=100)
    return out.getvalue()


# --- WebP ---------------------------------------------------------------------------------------------------------


def webp(picture: Image.Image, **options: object) -> bytes:
    out = io.BytesIO()
    picture.save(out, "WEBP", quality=92, **options)
    return out.getvalue()


def planted_webp(picture: Image.Image, orientation: int = 1) -> bytes:
    tags = b"Exif\0\0" + exif(orientation)
    return webp(picture, exif=tags, xmp=XMP, icc_profile=p3_profile()) + TAIL


# --- HEIC ---------------------------------------------------------------------------------------------------------


def _box(kind: bytes, *parts: bytes) -> bytes:
    body = b"".join(parts)
    return struct.pack(">I", len(body) + 8) + kind + body


def _full(kind: bytes, version: int, flags: int, *parts: bytes) -> bytes:
    return _box(kind, struct.pack(">I", version << 24 | flags), *parts)


def _nals(name: str) -> list[bytes]:
    stream = base64.b64decode(HEVC["annexb"][name]).replace(b"\0\0\0\1", b"\0\0\1")
    return [unit for unit in stream.split(b"\0\0\1") if unit]


def _hvcc(units: list[bytes]) -> bytes:
    by_type = {unit[0] >> 1 & 63: unit for unit in units}
    sps = by_type[33].replace(b"\0\0\3", b"\0\0")
    head = b"\1" + sps[3:15] + b"\xf0\0\xfc\xfd\xf8\xf8\0\0\x0f\3"
    arrays = [struct.pack(">BHH", 0x80 | t, 1, len(by_type[t])) + by_type[t] for t in (32, 33, 34)]
    return _box(b"hvcC", head, *arrays)


#: EXIF orientation -> HEIF transforms: quarter turns anticlockwise, then a mirror (0 top-bottom, 1 left-right).
TRANSFORMS = {
    1: (0, None),
    2: (0, 1),
    3: (2, None),
    4: (0, 0),
    5: (1, 0),
    6: (3, None),
    7: (3, 0),
    8: (1, None),
}


def heic(
    rows: list[list[str]],
    *,
    size: tuple[int, int] | None = None,
    orientation: int = 1,
    exif_orientation: int | None = None,
    planted: bool = False,
    thumbnail: str | None = None,
    other_first: str | None = None,
    brand: bytes = b"heic",
    codec: bytes = b"hvc1",
) -> bytes:
    """A HEIC tiled as a phone writes it: hidden 512 px HEVC tiles and one grid item that is the picture.

    ``orientation`` goes into the container (irot, imir), ``exif_orientation`` into the EXIF item. ``thumbnail``
    adds a second picture, one 2560 x 2560 grid of that colour, marked as the thumbnail of the first.
    ``other_first`` puts a whole other picture of that colour before the primary one, as in a burst.
    """
    width, height = size or (TILE * len(rows[0]), TILE * len(rows))
    names = [name for row in rows for name in row]
    data: list[bytes] = []
    items: list[tuple[bytes, int, bytes]] = []  # item type, index into data, entry suffix

    def add(kind: bytes, blob: bytes, suffix: bytes = b"") -> int:
        if blob not in data:
            data.append(blob)
        items.append((kind, data.index(blob), suffix))
        return len(items)

    def grid(cells: list[str], columns: int, w: int, h: int) -> tuple[int, list[int]]:
        tiles = []
        for name in cells:
            picture = [u for u in _nals(name) if u[0] >> 1 & 63 < 32]
            tiles.append(add(codec, b"".join(struct.pack(">I", len(u)) + u for u in picture)))
        head = struct.pack(">BBBBHH", 0, 0, len(cells) // columns - 1, columns - 1, w, h)
        return add(b"grid", head), tiles

    # Every tile has the same size and settings, so one configuration box serves them all.
    config = _hvcc(_nals(names[0])) if codec == b"hvc1" else _box(b"av1C", b"\x81\x05\x0c\0")
    props = [config, _full(b"ispe", 0, 0, struct.pack(">II", TILE, TILE))]
    props += [
        _full(b"ispe", 0, 0, struct.pack(">II", width, height)),
        _full(b"pixi", 0, 0, b"\3\x08\x08\x08"),
    ]
    main_props = [3, 4]
    refs: list[bytes] = []
    uses: dict[int, list[int]] = {}

    def square(name: str, across: int) -> int:
        """Another picture in the file: ``across`` x ``across`` tiles of one colour."""
        side = across * TILE
        item, parts = grid([name] * across**2, across, side, side)
        props.append(_full(b"ispe", 0, 0, struct.pack(">II", side, side)))
        uses.update(dict.fromkeys(parts, [0x81, 2]) | {item: [len(props), 4]})
        refs.append(_box(b"dimg", struct.pack(f">HH{len(parts)}H", item, len(parts), *parts)))
        return item

    if other_first:
        square(other_first, 2)
    main, tiles = grid(names, len(rows[0]), width, height)
    refs.append(_box(b"dimg", struct.pack(f">HH{len(tiles)}H", main, len(tiles), *tiles)))
    uses.update(dict.fromkeys(tiles, [0x81, 2]))
    if planted:
        props.append(_box(b"colr", b"prof", p3_profile()))
        main_props.append(len(props))
    turns, mirror = TRANSFORMS[orientation]
    if turns:
        props.append(_box(b"irot", bytes([turns])))
        main_props.append(0x80 | len(props))
    if mirror is not None:
        props.append(_box(b"imir", bytes([mirror])))
        main_props.append(0x80 | len(props))
    uses[main] = main_props
    if planted or exif_orientation is not None:
        item = add(b"Exif", struct.pack(">I", 6) + b"Exif\0\0" + exif(exif_orientation or 1))
        refs.append(_box(b"cdsc", struct.pack(">HHH", item, 1, main)))
    if planted:
        item = add(b"mime", XMP, b"application/rdf+xml\0")
        refs.append(_box(b"cdsc", struct.pack(">HHH", item, 1, main)))
    if thumbnail:
        refs.append(_box(b"thmb", struct.pack(">HHH", square(thumbnail, 5), 1, main)))

    infos = []
    for number, (kind, _index, suffix) in enumerate(items, 1):
        hidden = int(kind == codec)
        infos.append(_full(b"infe", 2, hidden, struct.pack(">HH", number, 0), kind, b"\0", suffix))
    links = [
        struct.pack(">HB", number, len(used)) + bytes(used) for number, used in sorted(uses.items())
    ]

    def meta(base: int) -> bytes:
        starts = [base + sum(len(d) for d in data[:i]) for i in range(len(data))]
        places = [
            struct.pack(">HHHII", number, 0, 1, starts[index], len(data[index]))
            for number, (_kind, index, _suffix) in enumerate(items, 1)
        ]
        return _full(
            b"meta",
            0,
            0,
            _full(b"hdlr", 0, 0, b"\0\0\0\0pict", b"\0" * 13),
            _full(b"pitm", 0, 0, struct.pack(">H", main)),
            _full(b"iloc", 0, 0, b"\x44\0", struct.pack(">H", len(items)), *places),
            _full(b"iinf", 0, 0, struct.pack(">H", len(items)), *infos),
            _full(b"iref", 0, 0, *refs),
            _box(
                b"iprp",
                _box(b"ipco", *props),
                _full(b"ipma", 0, 0, struct.pack(">I", len(links)), *links),
            ),
        )

    head = _box(b"ftyp", brand, b"\0\0\0\0", b"mif1", brand)
    base = len(head) + len(meta(0)) + 8
    return head + meta(base) + _box(b"mdat", *data) + (TAIL if planted else b"")


def oriented_heic(orientation: int, *, exif_too: bool = True) -> bytes:
    """The reference picture stored turned, with the turn in the container and, by default, in the EXIF too."""
    table = np.array(BLOCKS, dtype=object)
    turned = {
        1: table,
        2: table[:, ::-1],
        3: table[::-1, ::-1],
        4: table[::-1],
        5: table.T,
        6: np.rot90(table, 1),
        7: table[::-1, ::-1].T,
        8: np.rot90(table, -1),
    }[orientation]
    return heic(
        turned.tolist(),
        orientation=orientation,
        exif_orientation=orientation if exif_too else None,
    )


def phone_heic(planted: bool = True) -> bytes:
    """8064 x 6048, a 48 MP phone's size: 16 x 12 tiles, the last row and column cut."""
    names = ["red", "green", "blue", "yellow", "cyan", "grey"]
    rows = [[names[(x + y) % 6] for x in range(16)] for y in range(12)]
    return heic(rows, size=(8064, 6048), planted=planted)


# --- the harness table --------------------------------------------------------------------------------------------


def soft(width: int, height: int) -> Image.Image:
    """Detail a photo might have, without the bytes that pure noise costs."""
    return noise(width // 8, height // 8).resize((width, height))


def progressive(picture: Image.Image) -> bytes:
    """The JPEG that costs a decoder most: it must hold every coefficient before the first pixel."""
    return jpeg(picture, quality=88, progressive=True, subsampling=0)


#: name -> (maker, the refusal it must give or None for five clean files)
TABLE = {
    "jpeg, all metadata and a tail": (lambda: planted_jpeg(blocks(3000, 2000)), None),
    "png, all metadata and a tail": (lambda: planted_png(blocks()), None),
    "webp, all metadata and a tail": (lambda: planted_webp(blocks()), None),
    "heic, all metadata and a tail": (lambda: heic([*map(list, BLOCKS)], planted=True), None),
    "heic, 48 MP as a phone tiles it": (phone_heic, None),
    "jpeg, 48 MP progressive 4:4:4": (lambda: progressive(noise(8064, 6048)), None),
    "jpeg, 48 MP progressive CMYK": (lambda: progressive(soft(8064, 6048).convert("CMYK")), None),
    "webp, 48 MP turned": (lambda: webp(soft(8064, 6048), exif=b"Exif\0\0" + exif(6)), None),
    "jpeg, grey": (lambda: jpeg(blocks().convert("L")), None),
    "jpeg, CMYK": (lambda: jpeg(blocks().convert("CMYK")), None),
    "png, palette": (lambda: png(blocks().quantize(8)), None),
    "png, 16 bit grey": (lambda: png(Image.fromarray(np.full((40, 60), 40000, np.uint16))), None),
    "png, 1 x 1": (lambda: png(Image.new("RGB", (1, 1), RGB["red"])), None),
    "png, 20000 x 1": (lambda: png(Image.new("RGB", (20000, 1), RGB["red"])), None),
    "png, one-frame APNG": (lambda: png(blocks(), chunk(b"acTL", struct.pack(">II", 1, 0))), None),
    "png, 256 MP bomb": (png_bomb, "TOO_MANY_PIXELS"),
    "jpeg, header one row over the limit": (lambda: jpeg_claiming(10000, 5001), "TOO_MANY_PIXELS"),
    "jpeg, header exactly at the limit": (lambda: jpeg_claiming(10000, 5000), None),
    "jpeg, stray bytes before its end": (lambda: jpeg(blocks())[:-2] + b"\0\0\0\xff\xd9", None),
    "png, two frames": (lambda: animated("PNG"), "ANIMATED"),
    "webp, two frames": (lambda: animated("WEBP"), "ANIMATED"),
    "heif sequence": (lambda: heic([["red"]], brand=b"msf1"), "ANIMATED"),
    "jpeg, cut short": (lambda: jpeg(noise(1600, 1200))[:60000], "UNDECODABLE"),
    "png, cut short": (lambda: png(noise(800, 600))[:60000], "UNDECODABLE"),
    "webp, cut short": (lambda: webp(noise(1600, 1200))[:20000], "UNDECODABLE"),
    "heic, cut short": (lambda: heic([["red", "blue"]])[:-150], "UNDECODABLE"),
    "jpeg, two bytes": (lambda: b"\xff\xd8\xff", "UNDECODABLE"),
    "avif": (lambda: heic([["red"]], brand=b"avif"), "UNSUPPORTED_FORMAT"),
    "heic brand, AV1 inside": (lambda: heic([["red"]], codec=b"av01"), "UNSUPPORTED_FORMAT"),
    "gif": (lambda: animated("GIF"), "UNSUPPORTED_FORMAT"),
    "svg": (
        lambda: b'<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"/>',
        "UNSUPPORTED_FORMAT",
    ),
    "pdf": (lambda: b"%PDF-1.7\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF", "UNSUPPORTED_FORMAT"),
    "text": (lambda: b"not a picture, whatever its name says\n", "UNSUPPORTED_FORMAT"),
    "empty": (lambda: b"", "UNSUPPORTED_FORMAT"),
}


if __name__ == "__main__":
    target = Path(sys.argv[1])
    target.mkdir(parents=True, exist_ok=True)
    for index, (name, (make, _code)) in enumerate(TABLE.items()):
        label = name.replace(",", "").replace(" ", "-")
        (target / f"{index:02d}-{label}.{label.split('-')[0]}").write_bytes(make())
