"""The origin's ``/d/<parent sha>/<size>``: a photo's or a mask's stored sizes
under the parent's own address.

THE PARENT IS JUDGED, NEVER THE SIZE. ``TestEveryPublicationCase`` runs each
case of tests/test_derivative_origin.py again, unchanged, on pictures large
enough to have all five sizes: wherever that file asks for a photo or a mask,
its client here also asks for every size of it, which must be served exactly
while the parent is.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import re
from collections.abc import Generator
from typing import Any

import numpy as np
import pytest
from app.config import Settings, get_settings
from app.db import get_db
from app.derivative_main import app as origin_app
from app.derivative_main import get_object_store
from app.models import Image as ImageModel
from app.models import PublicObject, PublicTier
from app.object_store import LocalObjectStore
from app.workers.mask_policy import ImageOrigin
from app.workers.mask_seed import seed_clean_image
from app.workers.tiers import (
    LADDER,
    PARENT_KINDS,
    TIER_PIPELINE_VERSION,
    mint_parent,
    register_public_tier,
    tier_key,
)
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import event
from sqlalchemy.orm import Session

import test_derivative_origin as origin
from test_derivative_origin import seeded, shop_registered, store  # noqa: F401  (fixtures)

SERVED = Settings(environment="test", media_tiers_served=True)


def _assert_404(resp: Any) -> None:
    assert resp.status_code == 404
    assert resp.headers["cache-control"] == "no-store"
    assert resp.content == b""
    origin._hardening(resp)


# --------------------------------------------------------------------------
# every publication case, per size
# --------------------------------------------------------------------------


class _Large:
    """PIL's Image as test_derivative_origin draws with it, every picture 35
    times as large: 40 x 60 becomes 1,400 x 2,100, which has all five sizes."""

    @staticmethod
    def fromarray(arr: np.ndarray, mode: str | None = None) -> Image.Image:
        return Image.fromarray(arr.repeat(35, axis=0).repeat(35, axis=1))

    def __getattr__(self, name: str) -> Any:
        return getattr(Image, name)


class _EverySize:
    """The origin's client; a GET of ``/d/<sha>`` also asks for each size of
    that sha and compares it with the answer the sha itself got."""

    def __init__(self, client: TestClient, db: Session, objects: LocalObjectStore) -> None:
        self._client = client
        self._db = db
        self._objects = objects

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def get(self, url: str, **options: Any) -> Any:
        resp = self._client.get(url, **options)
        address = re.fullmatch(r"/d/([0-9a-f]{64})", url)
        if address:
            self._compare(address[1], resp.status_code)
        return resp

    def _compare(self, sha: str, status: int) -> None:
        parent = self._db.get(PublicObject, sha)
        has_sizes = parent is not None and parent.kind in PARENT_KINDS
        if has_sizes:
            outcome = mint_parent(self._db, self._objects, sha)
            self._db.commit()
            assert [t.long_edge_px for t in outcome.tiers] == list(LADDER), outcome
        judged_by = origin_app.dependency_overrides[get_settings]
        settings = judged_by().model_copy(update={"media_tiers_served": True})
        origin_app.dependency_overrides[get_settings] = lambda: settings
        try:
            for size in LADDER:
                resp = self._client.get(f"/d/{sha}/{size}")
                if status != 200 or not has_sizes:
                    _assert_404(resp)
                    continue
                row = self._db.get(PublicTier, (sha, TIER_PIPELINE_VERSION, size))
                assert row is not None
                assert resp.status_code == 200, (size, resp.status_code)
                assert hashlib.sha256(resp.content).hexdigest() == row.sha256
        finally:
            origin_app.dependency_overrides[get_settings] = judged_by


class TestEveryPublicationCase(origin.TestNotFound):
    @pytest.fixture(autouse=True)
    def _large(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(origin, "Image", _Large())

    @pytest.fixture()
    def client(
        self,
        _large: None,
        db_session: Session,
        store: LocalObjectStore,  # noqa: F811
    ) -> Generator[_EverySize, None, None]:
        origin_app.dependency_overrides[get_db] = lambda: db_session
        origin_app.dependency_overrides[get_object_store] = lambda: store
        origin_app.dependency_overrides[get_settings] = lambda: Settings(environment="test")
        yield _EverySize(TestClient(origin_app, raise_server_exceptions=False), db_session, store)
        origin_app.dependency_overrides.clear()

    def test_the_photo_and_the_mask_of_these_cases_are_served_in_five_sizes(
        self,
        client: _EverySize,
        seeded: dict[str, str],  # noqa: F811
    ) -> None:
        """The cases above compare something: here each size answers 200."""
        for which in ("clean", "mask"):
            assert client.get(f"/d/{seeded[which]}").status_code == 200


# --------------------------------------------------------------------------
# the address
# --------------------------------------------------------------------------


@pytest.fixture()
def client(
    db_session: Session,
    store: LocalObjectStore,  # noqa: F811
) -> Generator[TestClient, None, None]:
    origin_app.dependency_overrides[get_db] = lambda: db_session
    origin_app.dependency_overrides[get_object_store] = lambda: store
    origin_app.dependency_overrides[get_settings] = lambda: SERVED
    yield TestClient(origin_app, raise_server_exceptions=False)
    origin_app.dependency_overrides.clear()


def _seed(db: Session, objects: LocalObjectStore, width: int, height: int) -> str:
    """A clean copy of a graded width x height picture; its sha."""
    arr = np.empty((height, width, 3), dtype=np.uint8)
    arr[..., 0] = np.linspace(0, 255, width, dtype=np.uint8)
    arr[..., 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    arr[..., 2] = 90
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", compress_level=1)
    url = origin.ITEM.format(n=1)
    return seed_clean_image(
        db,
        objects,
        buf.getvalue(),
        origins=[ImageOrigin(url=url, source="mfc")],
        figure_id=f"f:{width}x{height}",
    ).sha256


@pytest.fixture()
def photo(db_session: Session, store: LocalObjectStore) -> str:  # noqa: F811
    """An 850 x 600 photo with all its sizes: 128, 256, 512 and 850."""
    sha = _seed(db_session, store, 850, 600)
    assert mint_parent(db_session, store, sha).minted == 4
    db_session.commit()
    return sha


def _row(db: Session, parent: str, edge: int) -> PublicTier:
    row = db.get(PublicTier, (parent, TIER_PIPELINE_VERSION, edge))
    assert row is not None
    return row


class TestAddress:
    @pytest.mark.parametrize(("name", "edge"), [(128, 128), (256, 256), (512, 512), (1024, 850)])
    def test_a_size_answers_its_own_bytes_with_a_photos_headers(
        self, client: TestClient, photo: str, db_session: Session, name: int, edge: int
    ) -> None:
        row = _row(db_session, photo, edge)
        resp = client.get(f"/d/{photo}/{name}")
        assert resp.status_code == 200
        assert hashlib.sha256(resp.content).hexdigest() == row.sha256
        whole = client.get(f"/d/{photo}")
        own = {"content-type": "image/webp", "etag": f'"{row.sha256}"'}
        own["content-length"] = str(row.bytes)
        assert dict(resp.headers) == {**dict(whole.headers), **own}
        assert resp.headers["cache-control"] == "public, max-age=31536000, immutable"
        head = client.head(f"/d/{photo}/{name}")
        assert head.status_code == 200 and head.content == b""
        assert dict(head.headers) == dict(resp.headers)

    def test_a_name_that_would_enlarge_or_repeat_is_a_404(
        self, client: TestClient, photo: str
    ) -> None:
        """850 px is named 1024; 2048 would be a second address of that file."""
        _assert_404(client.get(f"/d/{photo}/2048"))

    def test_a_photo_past_the_ladder_has_no_file_at_its_own_size(
        self,
        client: TestClient,
        db_session: Session,
        store: LocalObjectStore,  # noqa: F811
    ) -> None:
        sha = _seed(db_session, store, 2100, 40)
        mint_parent(db_session, store, sha)
        db_session.commit()
        got = [Image.open(io.BytesIO(client.get(f"/d/{sha}/{n}").content)).width for n in LADDER]
        assert got == list(LADDER)

    def test_a_size_not_made_yet_is_a_404_until_it_is(
        self,
        client: TestClient,
        db_session: Session,
        store: LocalObjectStore,  # noqa: F811
    ) -> None:
        """An 850 px photo made with max_edge 512 has no 850 px file yet."""
        sha = _seed(db_session, store, 850, 600)
        _assert_404(client.get(f"/d/{sha}/512"))
        mint_parent(db_session, store, sha, max_edge=512)
        db_session.commit()
        assert client.get(f"/d/{sha}/512").status_code == 200
        _assert_404(client.get(f"/d/{sha}/1024"))
        mint_parent(db_session, store, sha)
        db_session.commit()
        assert client.get(f"/d/{sha}/1024").status_code == 200

    def test_a_size_of_another_pipeline_version_is_not_served(
        self,
        client: TestClient,
        db_session: Session,
        store: LocalObjectStore,  # noqa: F811
    ) -> None:
        sha = _seed(db_session, store, 850, 600)
        register_public_tier(
            db_session,
            sha256="5" * 64,
            parent_sha256=sha,
            pipeline_version="mm-tier-other",
            long_edge_px=512,
            size=1,
            width=512,
            height=361,
        )
        db_session.commit()
        _assert_404(client.get(f"/d/{sha}/512"))

    def test_a_parent_whose_row_is_gone_is_a_404(
        self, client: TestClient, photo: str, db_session: Session
    ) -> None:
        db_session.delete(db_session.get(PublicObject, photo))
        db_session.commit()
        db_session.expire_all()
        _assert_404(client.get(f"/d/{photo}/512"))

    def test_a_sizes_own_address_has_no_sizes(
        self, client: TestClient, photo: str, db_session: Session
    ) -> None:
        own = _row(db_session, photo, 512).sha256
        assert client.get(f"/d/{own}").status_code == 200
        for name in LADDER:
            _assert_404(client.get(f"/d/{own}/{name}"))

    def test_a_soft_deleted_capture_of_a_sizes_own_bytes_takes_that_size_offline(
        self, client: TestClient, photo: str, db_session: Session
    ) -> None:
        capture = ImageModel(
            sha256=_row(db_session, photo, 512).sha256, mime="image/webp", storage_key="orig/again"
        )
        db_session.add(capture)
        db_session.commit()
        assert client.get(f"/d/{photo}/512").status_code == 200
        capture.deleted_at = dt.datetime.now(dt.UTC)
        db_session.commit()
        _assert_404(client.get(f"/d/{photo}/512"))
        assert client.get(f"/d/{photo}/256").status_code == 200

    @pytest.mark.parametrize(
        "tail",
        ["/0", "/64", "/640", "/850", "/4096", "/0512", "/5120", "/-512", "/512/", "/512/512"]
        + ["//512", "/512.webp", "/512?w=1", "/%3512", "/51%32", "%2F512", "/512%0A", "/５12"],
    )
    def test_anything_but_the_five_names_never_reaches_the_database(
        self, client: TestClient, photo: str, tail: str
    ) -> None:
        def _no_db() -> Session:
            raise AssertionError("database touched")

        origin_app.dependency_overrides[get_db] = _no_db
        _assert_404(client.get(f"/d/{photo}{tail}"))

    @pytest.mark.parametrize(("query", "status"), [(b"", 200), (b"raw=1", 404)])
    def test_a_query_is_refused_on_the_servers_own_shape(
        self, client: TestClient, photo: str, query: bytes, status: int
    ) -> None:
        path = f"/d/{photo}/512"
        assert origin._asgi_get(path, raw_path=path.encode(), query=query) == status

    @pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
    def test_any_other_method_is_a_404(self, client: TestClient, photo: str, method: str) -> None:
        _assert_404(client.request(method, f"/d/{photo}/512"))

    def test_off_every_size_is_a_404_and_nothing_is_read(
        self, client: TestClient, photo: str, db_session: Session
    ) -> None:
        origin_app.dependency_overrides[get_settings] = lambda: Settings(environment="test")
        statements: list[str] = []

        def record(*args: Any) -> None:
            statements.append(args[2])

        event.listen(db_session.get_bind(), "before_cursor_execute", record)
        try:
            for name in LADDER:
                _assert_404(client.get(f"/d/{photo}/{name}"))
        finally:
            event.remove(db_session.get_bind(), "before_cursor_execute", record)
        assert statements == []
        assert client.get(f"/d/{photo}").status_code == 200


class TestReads:
    def test_a_size_reads_its_own_object_and_never_the_parents(
        self,
        client: TestClient,
        photo: str,
        db_session: Session,
        store: LocalObjectStore,  # noqa: F811
    ) -> None:
        keys: list[str] = []

        class _Recording:
            def get(self, key: str) -> bytes:
                keys.append(key)
                return store.get(key)

        origin_app.dependency_overrides[get_object_store] = lambda: _Recording()
        db_session.expire_all()
        statements: list[str] = []

        def record(*args: Any) -> None:
            statements.append(args[2])

        event.listen(db_session.get_bind(), "before_cursor_execute", record)
        try:
            assert client.get(f"/d/{photo}/512").status_code == 200
        finally:
            event.remove(db_session.get_bind(), "before_cursor_execute", record)
        assert keys == [_row(db_session, photo, 512).storage_key]
        assert len(statements) == 7, statements

    def test_the_log_names_the_template_never_the_address(
        self, client: TestClient, photo: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with client:  # the lifespan sets up the log
            capsys.readouterr()
            client.get(f"/d/{photo}/512")
            client.get(f"/d/{photo}/2048")
            out = capsys.readouterr().out
        lines = [json.loads(line) for line in out.splitlines() if '"http.in"' in line]
        assert [(x["call"], x["code"]) for x in lines] == [
            ("GET /d/{sha256}/{size}", "200"),
            ("GET /d/{sha256}/{size}", "404"),
        ]
        assert not [x for x in lines if photo in json.dumps(x)]


class TestFaults:
    def _assert_500(self, resp: Any) -> None:
        assert resp.status_code == 500 and resp.content == b""
        assert resp.headers["cache-control"] == "no-store"
        origin._hardening(resp)

    def test_bytes_that_are_not_the_sizes_are_never_sent(
        self,
        client: TestClient,
        photo: str,
        db_session: Session,
        store: LocalObjectStore,  # noqa: F811
    ) -> None:
        other = store.get(_row(db_session, photo, 256).storage_key)
        store.put(tier_key(_row(db_session, photo, 512).sha256), other, "image/webp")
        self._assert_500(client.get(f"/d/{photo}/512"))

    def test_a_store_failure_is_never_cached(self, client: TestClient, photo: str) -> None:
        class _Down:
            def get(self, key: str) -> bytes:
                raise ConnectionError("s3://bucket/tiers/key unreachable")

        origin_app.dependency_overrides[get_object_store] = lambda: _Down()
        self._assert_500(client.get(f"/d/{photo}/512"))

    def test_a_judgment_that_raises_is_never_cached(
        self, client: TestClient, photo: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from app import publication

        def _raises(*args: Any, **kwargs: Any) -> bool:
            raise RuntimeError("postgresql://user:pw@db/mm unreachable")

        monkeypatch.setattr(publication, "servable", _raises)
        self._assert_500(client.get(f"/d/{photo}/512"))
