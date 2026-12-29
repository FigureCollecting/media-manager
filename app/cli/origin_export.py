"""The spine's captures, exported for ``masks record-origins``
(app.workers.origin_repair). The queries are printed by ``mask_batch sql``
and run by the operator, read only; ``OriginExport`` reads what they gave.

AN EXPORT IS WHOLE OR IT IS REFUSED. A capture missing from it could hide the
origin that refuses a picture, so every way to lose one shows:

- each row says how many rows its original has (``captures``) and how many
  were left out for a figure that is not active (``inactive``), and whether
  any was suppressed;
- each range of originals ends in a mark with its row count, and every mark
  names how many ranges there are;
- every range is read in one transaction and carries its time: parts of two
  exports never pass as one."""

from __future__ import annotations

import datetime as dt
import json
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..workers.origin_repair import OriginRow

_SHA256 = re.compile(r"[0-9a-f]{64}")
#: The whole spine, in ranges.
ALL_PREFIXES = tuple("0123456789abcdef")
_CLASSES = (None, "manufacturer_press", "retailer_studio", "user_photo", "unknown")

_HEAD = """BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY;
\\pset tuples_only on
\\pset footer off
"""
_TAIL = "ROLLBACK;\n"

_SUPPRESSED = "(pi.state = 'suppressed' OR pi.suppressed_at IS NOT NULL)"
#: The originals a person listed on the spine as no photo (its migration 0060):
#: a store's "no image" graphic. Read once a statement; an empty list leaves
#: every original in.
_LISTED = "ARRAY(SELECT x.sha256 FROM not_a_photo x WHERE x.removed_at IS NULL)"
#: Whether the original is a photo at all; every query for work asks it.
A_PHOTO = f"b.sha256 <> ALL ({_LISTED})"
#: Each merged figure and the entry it ended at, through every later merge.
#: One whose merges never end (a loop) has no entry here, and is not active.
_MERGED = """moved(id, head) AS (
  SELECT id, redirect_to_product_id FROM product WHERE redirect_to_product_id IS NOT NULL
  UNION
  SELECT m.id, p.redirect_to_product_id
  FROM moved m JOIN product p ON p.id = m.head
  WHERE p.redirect_to_product_id IS NOT NULL
),
heads(id, head) AS (
  SELECT m.id, m.head FROM moved m JOIN product p ON p.id = m.head
  WHERE p.redirect_to_product_id IS NULL
),
families(head, members) AS (
  SELECT head, json_agg(id ORDER BY id) FROM (
    SELECT id, head FROM heads UNION SELECT head, head FROM heads
  ) f GROUP BY head
)"""
#: ``f``: the entry that says whether a capture's figure is active: the figure
#: itself, or where its merges ended.
_FIGURE_JOINS = """LEFT JOIN heads h ON h.id = pi.product_id
  LEFT JOIN product f ON f.id = coalesce(h.head, pi.product_id)
  LEFT JOIN raw.capture c ON c.id = pi.origin_capture_id AND c.fetched_at = pi.origin_captured_at
  LEFT JOIN raw.url u ON u.id = c.url_id"""


def empty_originals_sql() -> str:
    """On the MEDIA database: the originals whose image has no gallery link
    at all, one sha a line; input to ``origins-outcomes``."""
    return (
        _HEAD
        + """-- The captured originals with no gallery link (media db).
SELECT i.sha256
FROM images i
WHERE i.pixel_sha256 IS NOT NULL
  AND i.deleted_at IS NULL
  AND NOT EXISTS (SELECT 1 FROM figure_galleries g WHERE g.image_id = i.id)
ORDER BY i.sha256;
"""
        + _TAIL
    )


def origins_outcomes_sql(original_lines: Iterable[str]) -> str:
    """On the SPINE database: how many of those originals (with no gallery
    link) the spine places every capture of (``complete``: they get their
    links), and how many not, by the first reason (they stay refused)."""
    shas = sorted({s for line in original_lines if _SHA256.fullmatch(s := line.strip())})
    if not shas:
        raise ValueError("no originals in the input")
    values = ",\n  ".join(f"(decode('{sha}', 'hex'))" for sha in shas)
    return (
        _HEAD
        + f"""-- The originals with no gallery link, by what the spine says (spine db).
WITH RECURSIVE {_MERGED},
originals(sha) AS MATERIALIZED (VALUES
  {values}
),
judged AS MATERIALIZED (
  SELECT o.sha, CASE
      WHEN count(pi.id) = 0 THEN 'no_capture'
      WHEN bool_or({_SUPPRESSED}) THEN 'suppressed'
      WHEN bool_or(b.visibility IS DISTINCT FROM 'visible') THEN 'hidden'
      WHEN o.sha = ANY ({_LISTED}) THEN 'not_a_photo'
      WHEN bool_or(f.status IS DISTINCT FROM 'active') THEN 'inactive_figure'
      WHEN bool_or(coalesce(u.url, '') = '') THEN 'no_address'
      ELSE 'complete' END AS outcome
  FROM originals o
  LEFT JOIN product_image pi ON pi.blob_sha256 = o.sha
  LEFT JOIN raw.blob b ON b.sha256 = o.sha
  {_FIGURE_JOINS}
  GROUP BY o.sha
)
SELECT outcome, count(*) FROM judged GROUP BY outcome ORDER BY outcome;
"""
        + _TAIL
    )


def _range(prefix: str) -> str:
    """The originals whose sha starts with ``prefix``, as an index range."""
    where = f"pi.blob_sha256 >= '\\x{prefix.ljust(64, '0')}'::bytea"
    if set(prefix) != {"f"}:
        after = f"{int(prefix, 16) + 1:0{len(prefix)}x}"
        where += f" AND pi.blob_sha256 < '\\x{after.ljust(64, '0')}'::bytea"
    return where


def _range_sql(prefix: str, parts: int) -> str:
    return f"""-- Where the originals {prefix}... were captured (spine db).
WITH RECURSIVE {_MERGED},
captured AS MATERIALIZED (
  SELECT pi.id, pi.blob_sha256, pi.product_id, h.head IS NOT NULL AS merged,
    coalesce(m.members, '[]') AS family, s.site, pi.source_class,
    nullif(u.url, '') AS url, {_SUPPRESSED} AS gone,
    NOT {_SUPPRESSED} AND f.status IS DISTINCT FROM 'active' AS idle
  FROM product_image pi
  JOIN source s ON s.id = pi.source_id
  JOIN raw.blob b ON b.sha256 = pi.blob_sha256 AND b.visibility = 'visible'
    AND {A_PHOTO}
  {_FIGURE_JOINS}
  LEFT JOIN families m ON m.head = f.id
  WHERE {_range(prefix)}
),
counted AS MATERIALIZED (
  SELECT *, bool_or(gone) OVER original AS suppressed,
    count(*) FILTER (WHERE idle) OVER original AS inactive,
    count(*) FILTER (WHERE NOT gone AND NOT idle) OVER original AS captures
  FROM captured
  WINDOW original AS (PARTITION BY blob_sha256)
)
SELECT line FROM (
  SELECT 0 AS is_mark, blob_sha256, product_id, id, json_build_object(
    'blob_sha256', encode(blob_sha256, 'hex'), 'product_id', product_id,
    'merged', merged, 'family', family, 'url', url, 'source', site, 'source_class', source_class,
    'suppressed', suppressed, 'inactive', inactive, 'captures', captures) AS line
  FROM counted WHERE NOT gone AND NOT idle
  UNION ALL
  SELECT 1, NULL, NULL, NULL, json_build_object(
    'end', '{prefix}', 'parts', {parts}, 'exported_at', now(),
    'rows', count(*) FILTER (WHERE NOT gone AND NOT idle),
    'left_out_suppressed', count(*) FILTER (WHERE gone),
    'left_out_inactive_figure', count(*) FILTER (WHERE idle))
  FROM captured
) lines
ORDER BY is_mark, blob_sha256, product_id, id;
"""


def origins_worklist_sql(prefixes: Sequence[str] = ALL_PREFIXES) -> str:
    """On the SPINE database: every capture of the originals whose sha starts
    with one of ``prefixes`` (hex; by default the whole spine), whatever its
    site or its source's permission: an origin that refuses a mask must be
    recorded like any other. Left out whole: an original that is hidden or
    listed as no photo. Left out, and counted: a suppressed capture, and
    one of a figure that is not active (a merged one is as active as the entry
    its merges end at). ``product_id`` is the figure it was captured for,
    merged or not, as the seeders record it; ``family``, for looking up
    removals, every figure merged together with it, itself included (empty
    when none was). ``url`` is null for a capture without an address. One
    transaction, so one time and one view of the spine for all of it."""
    for prefix in prefixes:
        if not re.fullmatch(r"[0-9a-f]{1,8}", prefix):
            raise ValueError(f"bad prefix {prefix!r}: want 1 to 8 lowercase hex characters")
    ordered = sorted(prefixes)
    for one, other in zip(ordered, ordered[1:], strict=False):
        if other.startswith(one):
            raise ValueError(f"prefix {other!r} is inside {one!r}")
    if not ordered:
        raise ValueError("no prefix")
    return _HEAD + "".join(_range_sql(p, len(ordered)) for p in ordered) + _TAIL


def _whole_number(row: Mapping[str, Any], key: str, where: str) -> int:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{where}: {key} must be a whole number")
    return value


def _text(row: Mapping[str, Any], key: str, where: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: {key} must be a non-empty string")
    return value


def _row(row: Mapping[str, Any], where: str) -> OriginRow:
    sha = _text(row, "blob_sha256", where)
    if not _SHA256.fullmatch(sha):
        raise ValueError(f"{where}: blob_sha256 must be 64 lowercase hex characters")
    if not isinstance(row.get("suppressed"), bool):
        raise ValueError(f"{where}: suppressed must be true or false")
    if "source_class" not in row or row["source_class"] not in _CLASSES:
        raise ValueError(f"{where}: source_class must be null or one the spine knows")
    if "url" not in row:  # null is a capture without an address; a row that lost its is not
        raise ValueError(f"{where}: url is missing")
    if not isinstance(row.get("merged"), bool):
        raise ValueError(f"{where}: merged must be true or false")
    family = row.get("family")
    if not isinstance(family, list) or not all(isinstance(f, str) and f for f in family):
        raise ValueError(f"{where}: family must be a list of figures")
    if family and row.get("product_id") not in family:
        raise ValueError(f"{where}: product_id is not in its family")
    if row["merged"] and not family:
        raise ValueError(f"{where}: a merged figure has a family")
    return OriginRow(
        blob_sha256=sha,
        product_id=_text(row, "product_id", where),
        url=None if row["url"] is None else _text(row, "url", where),
        source=_text(row, "source", where),
        source_class=row["source_class"],
        suppressed=row["suppressed"],
        inactive=_whole_number(row, "inactive", where),
        captures=_whole_number(row, "captures", where),
        merged=row["merged"],
        family=tuple(family),
    )


#: How old an export may be when its links are written: a picture suppressed
#: since is not known to it.
MAX_AGE = dt.timedelta(hours=24)
#: How far the spine's clock may be ahead of this one.
CLOCKS_DIFFER = dt.timedelta(minutes=5)


def _doubt(exported_at: str) -> str | None:
    """Why an export of that time may not be applied now, if it may not."""
    try:
        time = dt.datetime.fromisoformat(exported_at)
    except ValueError:
        return f"exported_at {exported_at!r} is not a time"
    if time.tzinfo is None:
        return f"exported_at {exported_at} is without a time zone"
    age = dt.datetime.now(dt.UTC) - time
    if age > MAX_AGE:
        return f"the export of {exported_at} is older than 24 hours"
    if age < -CLOCKS_DIFFER:
        return f"the export of {exported_at} is from the future"
    return None


class OriginExport:
    """The rows of an export's files, one at a time in file order (the whole
    spine's would not fit a list). ``ValueError``, naming the file, for
    anything that is not one whole export; the last checks come after the
    last row, so a caller writes nothing before it has read them all.
    ``summary`` is complete then. ``to_apply``, for a run that writes: refuse
    a trial of some ranges too (it must not end well over a part of them),
    and an export that is not of the last day (else only told in
    ``summary``, under ``apply_refuses``)."""

    def __init__(self, paths: Sequence[Path], *, to_apply: bool = False) -> None:
        self._paths = paths
        self._to_apply = to_apply
        self._doubt: str | None = None
        self._ranges: dict[str, str] = {}  # prefix -> the file it was read from
        self._parts: set[int] = set()
        self._times: set[str] = set()
        self._left_out = {"left_out_suppressed": 0, "left_out_inactive_figure": 0}

    @property
    def summary(self) -> dict[str, Any]:
        return {
            "exported_at": min(self._times, default=None),
            "ranges": " ".join(sorted(self._ranges)),
            **self._left_out,
            "apply_refuses": self._doubt,
        }

    def __iter__(self) -> Iterator[OriginRow]:
        for path in self._paths:
            yield from self._file(Path(path))
        if len(self._parts) != 1 or self._parts != {len(self._ranges)}:
            raise ValueError(
                f"the export is not whole: {len(self._ranges)} ranges read, "
                f"{sorted(self._parts)} expected"
            )
        self._doubt = _doubt(min(self._times))
        if self._ranges.keys() != set(ALL_PREFIXES):
            trial = (
                f"the export is a trial of {' '.join(sorted(self._ranges))}, not the whole spine"
            )
            self._doubt = self._doubt or trial
        if self._to_apply and self._doubt:
            raise ValueError(self._doubt)

    def _file(self, path: Path) -> Iterator[OriginRow]:
        rows = 0  # since the last mark
        marks = 0
        with path.open() as lines:
            for n, line in enumerate(lines, 1):
                if not line.lstrip().startswith("{"):
                    continue  # psql's own lines
                where = f"{path} line {n}"
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    raise ValueError(f"{where}: not a JSON object") from None
                if "end" in row:
                    self._mark(row, rows, path, where)
                    rows, marks = 0, marks + 1
                    continue
                rows += 1
                yield _row(row, where)
        if rows or not marks:
            raise ValueError(f"{path}: cut short, no end mark after its last {rows} rows")

    def _mark(self, mark: Mapping[str, Any], rows: int, path: Path, where: str) -> None:
        prefix = _text(mark, "end", where)
        if _whole_number(mark, "rows", where) != rows:
            raise ValueError(
                f"{where}: range {prefix} has {rows} rows, its mark says {mark['rows']}"
            )
        if prefix in self._ranges:
            raise ValueError(
                f"{where}: range {prefix} was read from {self._ranges[prefix]} already"
            )
        self._ranges[prefix] = str(path)
        self._parts.add(_whole_number(mark, "parts", where))
        self._times.add(_text(mark, "exported_at", where))
        if len(self._times) > 1:
            raise ValueError(f"{where}: parts of different exports: {sorted(self._times)}")
        for key in self._left_out:
            self._left_out[key] += _whole_number(mark, key, where)
