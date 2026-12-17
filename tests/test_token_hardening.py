"""Sign-in token hardening (MM-TOKEN-HARDEN): one class per refused token shape.

Every refusal is the same answer a caller already gets for a bad token: 401 with
{"detail": "authentication required"} on an access route and 401 with
{"detail": "invalid or expired refresh token"} on /auth/refresh. Each case is a
token that is sound in every respect but the one it is named for, so it can only
be refused for that reason.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from app import auth
from app.auth import create_refresh_token, create_token, decode_token, issue_dev_token
from app.boot_guard import boot_violations
from app.config import Settings
from app.deps import get_auth_ctx
from app.models import ServiceClient
from fastapi import FastAPI
from starlette.requests import Request

REPO = Path(__file__).resolve().parent.parent
SECRET = "test-secret"  # conftest sets JWT_SECRET to this for get_auth_ctx
HS = {"alg": "HS256", "typ": "JWT"}
# Tokens are built at import; the full suite can take over 10 minutes before it reaches them.
DAY = 86400
ACCESS_401 = (401, {"detail": "authentication required"})
REFRESH_401 = (401, {"detail": "invalid or expired refresh token"})


@pytest.fixture()
def settings() -> Settings:
    return Settings(
        database_url="sqlite://",
        redis_url="redis://localhost:6379/15",
        s3_endpoint_url="http://localhost:9000",
        environment="test",
        jwt_secret=SECRET,
        allow_dev_tokens=True,
    )


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _signed(payload: dict[str, object] | str, header: object = HS) -> str:
    h = _b64(json.dumps(header).encode())
    body = payload if isinstance(payload, str) else json.dumps(payload)
    p = _b64(body.encode())
    sig = _b64(hmac.new(SECRET.encode(), f"{h}.{p}".encode(), hashlib.sha256).digest())
    return f"{h}.{p}.{sig}"


def _claims(token_type: str = "access", **extra: object) -> dict[str, object]:
    now = int(time.time())
    claims: dict[str, object] = {"sub": "user-1", "exp": now + DAY, "iat": now, "type": token_type}
    claims.update(extra)
    return {k: v for k, v in claims.items() if v is not None}


def _get(client, token: str) -> tuple[int, object]:
    r = client.get("/images/99999", headers={"Authorization": f"Bearer {token}"})
    return r.status_code, r.json()


def _refresh(client, token: str) -> tuple[int, object]:
    r = client.post("/auth/refresh", json={"refresh_token": token})
    return r.status_code, r.json()


PAST_AUTH = 404  # /images/99999 does not exist: the request got past authentication
MAX_TOKEN_BYTES = 8192


class TestTokenType:
    """Scope 1: an access route takes only type=access, /auth/refresh only type=refresh."""

    def test_a_minted_access_token_says_access_and_passes(self, client, settings) -> None:
        token = create_token(settings, subject="user-1", tenant_id="t1")
        assert decode_token(settings, token)["type"] == "access"  # type: ignore[index]
        assert _get(client, token)[0] == PAST_AUTH

    def test_a_refresh_token_is_refused_on_an_access_route(self, client, settings) -> None:
        token = create_refresh_token(settings, subject="user-1", tenant_id="t1")
        assert decode_token(settings, token) is None
        assert _get(client, token) == ACCESS_401

    @pytest.mark.parametrize("token_type", [None, "", "refresh", "Access", "id", 1])
    def test_any_other_type_is_refused_on_an_access_route(self, client, token_type) -> None:
        claims = _claims()
        if token_type is None:
            del claims["type"]
        else:
            claims["type"] = token_type
        assert _get(client, _signed(claims)) == ACCESS_401

    def test_an_access_token_is_refused_by_refresh(self, client, settings) -> None:
        token = create_token(settings, subject="user-1", tenant_id="t1")
        assert decode_token(settings, token, token_type="refresh") is None
        assert _refresh(client, token) == REFRESH_401

    def test_a_refresh_token_is_accepted_by_refresh(self, client, settings) -> None:
        token = create_refresh_token(settings, subject="user-1", tenant_id="t1")
        assert decode_token(settings, token, token_type="refresh")["sub"] == "user-1"  # type: ignore[index]
        assert _refresh(client, token)[0] == 200

    def test_dev_tokens_say_access(self, db_session, settings) -> None:
        for token in (
            issue_dev_token(db_session, settings, user_id="u1", tenant_id="t1"),
            issue_dev_token(db_session, settings, aud="service:backend"),
        ):
            assert decode_token(settings, token)["type"] == "access"  # type: ignore[index]


class TestRequiredClaims:
    """Scope 2: no sub or no exp is refused like any other bad token; sub is never "None"."""

    @pytest.mark.parametrize(
        "claims",
        [
            _claims(sub=None),
            _claims(exp=None),
            f'{{"sub": null, "exp": {int(time.time()) + DAY}, "type": "access"}}',
        ],
        ids=["no sub", "no exp", "sub null"],
    )
    def test_access_route_answers_401(self, client, settings, claims) -> None:
        token = _signed(claims)
        assert decode_token(settings, token) is None
        assert _get(client, token) == ACCESS_401

    @pytest.mark.parametrize("missing", ["sub", "exp"])
    def test_refresh_answers_401(self, client, missing: str) -> None:
        assert _refresh(client, _signed(_claims("refresh", **{missing: None}))) == REFRESH_401

    def test_a_missing_sub_never_becomes_the_text_none(self) -> None:
        token = _signed(_claims(sub=None))
        scope = {"type": "http", "headers": [(b"authorization", f"Bearer {token}".encode())]}
        assert get_auth_ctx(Request(scope)) is None


class TestBootGuardAlgorithm:
    """Scope 3: JWT_ALGORITHM other than HS256 is refused in every environment."""

    REASON = "JWT_ALGORITHM must be HS256"

    @pytest.mark.parametrize("environment", ["development", "test", "production"])
    @pytest.mark.parametrize(
        "alg", ["HS512", "HS384", "none", "RS256", "ES256", "hs256", " HS256", "HS256 ", ""]
    )
    def test_other_algorithms_are_refused(self, environment: str, alg: str) -> None:
        secret = secrets.token_urlsafe(48)
        st = Settings(environment=environment, jwt_secret=secret, jwt_algorithm=alg)  # type: ignore[arg-type]
        found = boot_violations(st, FastAPI())
        assert self.REASON in found
        assert all(secret not in reason and alg not in reason.split() for reason in found)

    @pytest.mark.parametrize("environment", ["development", "test", "production"])
    def test_hs256_is_not_refused(self, environment: str) -> None:
        st = Settings(environment=environment, jwt_secret=secrets.token_urlsafe(48))  # type: ignore[arg-type]
        assert self.REASON not in boot_violations(st, FastAPI())

    def test_the_module_refuses_to_start_in_development(self) -> None:
        secret = secrets.token_urlsafe(48)
        run = subprocess.run(
            [sys.executable, "-c", "import app.main"],
            cwd=REPO,
            env={
                "PATH": os.environ.get("PATH", ""),
                "HOME": os.environ.get("HOME", ""),
                "DATABASE_URL": "sqlite://",
                "ENVIRONMENT": "development",
                "JWT_SECRET": secret,
                "JWT_ALGORITHM": "HS512",
            },
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert run.returncode != 0
        assert "BootRefused" in run.stderr and self.REASON in run.stderr
        assert secret not in run.stderr + run.stdout


def _token_of_length(n: int) -> str:
    """A sound access token exactly n characters long (padded with a claim)."""
    for pad in range(n):
        for spaces in range(3):
            body = json.dumps(_claims(pad="a" * pad)).replace(",", "," + " " * spaces, 1)
            token = _signed(body)
            if len(token) == n:
                return token
            if len(token) > n + 8:
                break
    raise AssertionError(n)


class TestSizeCap:
    """Scope 4: a token over 8 KB is refused before it is decoded."""

    def test_the_cap_is_8_kb(self) -> None:
        assert auth.MAX_TOKEN_BYTES == MAX_TOKEN_BYTES

    def test_a_token_at_the_cap_is_decoded(self, client, settings) -> None:
        token = _token_of_length(MAX_TOKEN_BYTES)
        assert decode_token(settings, token) is not None
        assert _get(client, token)[0] == PAST_AUTH

    def test_a_token_over_the_cap_never_reaches_the_decoder(
        self, client, settings, caplog: pytest.LogCaptureFixture
    ) -> None:
        token = _token_of_length(MAX_TOKEN_BYTES + 1)
        with patch.object(auth.jwt, "decode", wraps=auth.jwt.decode) as spy:
            with caplog.at_level(logging.WARNING, logger="app.auth"):
                assert decode_token(settings, token) is None
            [record] = [r for r in caplog.records if r.getMessage() == "jwt_decode_failed"]
            assert record.error == "TokenTooLarge"  # type: ignore[attr-defined]
            assert _get(client, token) == ACCESS_401
            assert _refresh(client, _token_of_length(MAX_TOKEN_BYTES + 1)) == REFRESH_401
            spy.assert_not_called()

    def test_tokens_we_mint_are_far_below_the_cap(self, db_session, settings) -> None:
        db_session.add(
            ServiceClient(name="backend", secret_hash="h", scopes=" ".join(["assets:read"] * 20))
        )
        db_session.flush()
        uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        minted = [
            create_token(settings, subject=uuid, tenant_id=uuid, scopes=["assets:read"] * 20),
            create_refresh_token(settings, subject=uuid, tenant_id=uuid),
            issue_dev_token(db_session, settings, aud="service:backend"),
        ]
        assert max(len(t) for t in minted) < MAX_TOKEN_BYTES // 8


class TestNoServerError:
    """Scope 5: shapes that gave a 500 now give the usual refusal."""

    @pytest.mark.parametrize("scopes", [5, "assets:read", [1], {"a": 1}, None])
    def test_scopes_that_are_not_a_list_of_strings(self, client, settings, scopes) -> None:
        claims = _claims()
        claims["scopes"] = scopes
        token = _signed(claims)
        assert decode_token(settings, token) is None
        assert _get(client, token) == ACCESS_401

    def test_a_lone_surrogate_in_the_refresh_body_is_401(self, client) -> None:
        r = client.post(
            "/auth/refresh",
            content=b'{"refresh_token": "\\ud800"}',
            headers={"content-type": "application/json"},
        )
        assert (r.status_code, r.json()) == REFRESH_401

    def test_a_non_ascii_token_is_refused_before_decoding(self, settings) -> None:
        with patch.object(auth.jwt, "decode") as spy:
            assert decode_token(settings, "é" + _signed(_claims())) is None
            spy.assert_not_called()


class TestPins:
    """Scope 6: zero leeway on exp, no iat in the future, log lines carry the class only."""

    def test_zero_leeway_on_exp(self, settings) -> None:
        assert decode_token(settings, _signed(_claims(exp=int(time.time()) - 1))) is None

    def test_an_iat_in_the_future_is_refused(self, settings) -> None:
        now = int(time.time())
        assert decode_token(settings, _signed(_claims(iat=now + 60))) is None
        assert decode_token(settings, _signed(_claims(iat=now))) is not None

    @pytest.mark.parametrize(
        ("claims", "error"),
        [
            (_claims(exp=1), "ExpiredSignatureError"),
            (_claims(sub=None), "MissingRequiredClaimError"),
            (_claims("refresh"), "WrongTokenType"),
            (_claims(scopes=7), "InvalidScopes"),
        ],
        ids=["expired", "no sub", "wrong type", "bad scopes"],
    )
    def test_the_log_line_carries_the_error_class_only(
        self, settings, caplog: pytest.LogCaptureFixture, claims, error: str
    ) -> None:
        # A bare record's attributes, plus what formatting adds (message, asctime).
        plain = set(logging.LogRecord("n", 0, "p", 0, "m", None, None).__dict__)
        plain |= {"message", "asctime"}
        with caplog.at_level(logging.DEBUG, logger="app.auth"):
            assert decode_token(settings, _signed(claims)) is None
        [record] = [r for r in caplog.records if r.name == "app.auth"]
        assert record.getMessage() == "jwt_decode_failed"
        assert set(record.__dict__) - plain == {"error"}
        assert record.error == error  # type: ignore[attr-defined]


class TestServiceTokens:
    """Scope 7: the dev path mints service tokens without an aud the API refuses."""

    def test_a_dev_service_token_has_no_aud_and_is_accepted(self, client, db_session) -> None:
        db_session.add(ServiceClient(name="backend", secret_hash="h", scopes="assets:read"))
        db_session.flush()
        r = client.post("/auth/dev-token", json={"aud": "service:backend"})
        token = r.json()["token"]
        payload = json.loads(base64.urlsafe_b64decode(token.split(".")[1] + "=="))
        assert "aud" not in payload
        assert (payload["sub"], payload["scopes"]) == ("service:backend", ["assets:read"])
        assert _get(client, token)[0] == 404
