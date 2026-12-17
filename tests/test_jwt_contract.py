"""The token contract that held under python-jose, held under PyJWT (DEPS-1).

python-jose was replaced (a critical advisory with no fix, and its ecdsa
dependency had another). These tests pin what a caller sees, so the swap is
visible if it changes anything: tokens minted before the swap still verify,
every rejected token class still gets the same 401 and body, and a rejection
log line names the error class only, never the token or the secret.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from app.auth import create_refresh_token, create_token, decode_token
from app.config import Settings

SECRET = "test-secret"  # conftest sets JWT_SECRET to this for get_auth_ctx
NOW = int(time.time())
HS = {"alg": "HS256", "typ": "JWT"}

# Minted by python-jose 3.5.0 (the library this replaced) with SECRET:
# {"sub": "user-1", "exp": 4102444800, "iat": 1797000000, "ten": "t1", "scopes": ["a", "b"]}.
JOSE_ACCESS = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
    "eyJzdWIiOiJ1c2VyLTEiLCJleHAiOjQxMDI0NDQ4MDAsImlhdCI6MTc5NzAwMDAwMCwidGVuIjoidDEiLCJzY29wZXMiOlsiYSIsImIiXX0."
    "jhgYslAOAteKEB_2FLZ__YdVOtUXvsA6Ka_KhPQiMF0"
)
JOSE_ACCESS_CLAIMS = {
    "sub": "user-1",
    "exp": 4102444800,
    "iat": 1797000000,
    "ten": "t1",
    "scopes": ["a", "b"],
}


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _signed(header: object, payload: object | str, key: str = SECRET, alg: str = "HS256") -> str:
    """Sign any header/payload shape by hand (a raw str payload is used verbatim)."""
    h = _b64(json.dumps(header).encode())
    body = payload if isinstance(payload, str) else json.dumps(payload)
    p = _b64(body.encode())
    digest = {"HS256": hashlib.sha256, "HS384": hashlib.sha384, "HS512": hashlib.sha512}[alg]
    sig = _b64(hmac.new(key.encode(), f"{h}.{p}".encode(), digest).digest())
    return f"{h}.{p}.{sig}"


def _claims(**extra: object) -> dict[str, object]:
    claims: dict[str, object] = {"sub": "user-1", "exp": NOW + 600, "iat": NOW}
    claims.update(extra)
    return {k: v for k, v in claims.items() if v is not None}


_VALID = _signed(HS, _claims())
# Deep enough to exhaust the JSON decoder's recursion limit (100 KB, before any signature check).
_DEEP_HEADER = _b64(b"[" * 50000 + b"]" * 50000)
_ALG_NONE = f"{_b64(b'{"alg": "none"}')}.{_b64(json.dumps(_claims()).encode())}."

# Every token class python-jose rejected, rejected the same way after the swap.
REJECTED = {
    "expired": _signed(HS, _claims(exp=NOW - 10)),
    "not yet valid (nbf)": _signed(HS, _claims(nbf=NOW + 600)),
    "wrong signature": _signed(HS, _claims(), key="another-secret"),
    "alg none": _ALG_NONE,
    "alg HS384": _signed({"alg": "HS384"}, _claims(), alg="HS384"),
    "alg HS512": _signed({"alg": "HS512"}, _claims(), alg="HS512"),
    "alg RS256 header": _signed({"alg": "RS256"}, _claims()),
    "tampered payload": ".".join(
        [
            _VALID.split(".")[0],
            _b64(json.dumps(_claims(sub="admin")).encode()),
            _VALID.split(".")[2],
        ]
    ),
    "sub int": _signed(HS, _claims(sub=123)),
    "sub list": _signed(HS, _claims(sub=["a"])),
    "sub null": _signed(HS, '{"sub": null, "exp": %d}' % (NOW + 600)),
    "iat not a number": _signed(HS, _claims(iat="now")),
    "aud with none expected": _signed(HS, _claims(aud="service:x")),
    "jti int": _signed(HS, _claims(jti=5)),
    "payload not an object": _signed(HS, "[1, 2]"),
    "malformed": "not.a.valid.jwt",
    "two segments": "abc.def",
    "signature stripped": _VALID.rsplit(".", 1)[0] + ".",
    "empty": "",
    # python-jose raised (a 500) on these; PyJWT rejects them as invalid.
    "exp Infinity": _signed(HS, '{"sub": "u", "exp": Infinity}'),
    "iat Infinity": _signed(HS, '{"sub": "u", "exp": %d, "iat": Infinity}' % (NOW + 600)),
    "unsigned deeply nested header": f"{_DEEP_HEADER}.e30.x",
}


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


class TestTokensMintedBeforeTheSwap:
    def test_a_python_jose_token_verifies(self, settings: Settings) -> None:
        assert decode_token(settings, JOSE_ACCESS) == JOSE_ACCESS_CLAIMS

    def test_create_token_mints_the_bytes_python_jose_did(self, settings: Settings) -> None:
        # iat 1797000000 + 38424080 minutes = exp 4102444800: JOSE_ACCESS's claims.
        with patch("app.auth.dt.datetime", dt_at(1797000000)):
            token = create_token(
                settings, subject="user-1", tenant_id="t1", scopes=["a", "b"], ttl_minutes=38424080
            )
        assert token == JOSE_ACCESS

    def test_refresh_token_round_trips(self, settings: Settings) -> None:
        claims = decode_token(settings, create_refresh_token(settings, subject="u", tenant_id="t"))
        assert claims is not None
        assert (claims["sub"], claims["ten"], claims["type"]) == ("u", "t", "refresh")

    def test_refresh_token_without_tenant_has_no_ten(self, settings: Settings) -> None:
        claims = decode_token(settings, create_refresh_token(settings, subject="u"))
        assert claims is not None
        assert "ten" not in claims


def dt_at(epoch: int) -> type:
    import datetime as dt

    class _Frozen(dt.datetime):
        @classmethod
        def now(cls, tz: dt.tzinfo | None = None) -> dt.datetime:  # type: ignore[override]
            return dt.datetime.fromtimestamp(epoch, tz)

    return _Frozen


class TestRejections:
    @pytest.mark.parametrize("token", REJECTED.values(), ids=REJECTED.keys())
    def test_decode_token_returns_none(self, settings: Settings, token: str) -> None:
        assert decode_token(settings, token) is None

    @pytest.mark.parametrize("token", REJECTED.values(), ids=REJECTED.keys())
    def test_a_protected_route_answers_401(self, client, token: str) -> None:
        r = client.get("/images/1", headers={"Authorization": f"Bearer {token}"})
        assert (r.status_code, r.json()) == (401, {"detail": "authentication required"})

    @pytest.mark.parametrize("token", REJECTED.values(), ids=REJECTED.keys())
    def test_refresh_answers_401(self, client, token: str) -> None:
        r = client.post("/auth/refresh", json={"refresh_token": token})
        assert (r.status_code, r.json()) == (401, {"detail": "invalid or expired refresh token"})


class TestAcceptedAsBefore:
    """Classes python-jose accepted: still accepted (parity), named so a change is seen."""

    @pytest.mark.parametrize(
        "claims",
        [
            _claims(sub=None),  # no sub: deps.get_auth_ctx reads it as the string "None"
            _claims(exp=None),  # no exp: never expires (we always mint one)
            _claims(iat=None),
            _claims(exp=str(NOW + 600)),
            _claims(kid="k1"),
        ],
        ids=["missing sub", "missing exp", "missing iat", "exp numeric string", "extra claim"],
    )
    def test_still_accepted(self, settings: Settings, claims: dict[str, object]) -> None:
        assert decode_token(settings, _signed(HS, claims)) == claims


class TestRejectionLog:
    def test_names_the_error_class_only(
        self, settings: Settings, caplog: pytest.LogCaptureFixture
    ) -> None:
        token = REJECTED["expired"]
        with caplog.at_level(logging.WARNING, logger="app.auth"):
            assert decode_token(settings, token) is None
        [record] = [r for r in caplog.records if r.getMessage() == "jwt_decode_failed"]
        assert record.error == "ExpiredSignatureError"  # type: ignore[attr-defined]

    @pytest.mark.parametrize("token", REJECTED.values(), ids=REJECTED.keys())
    def test_never_carries_the_token_or_secret(
        self, settings: Settings, caplog: pytest.LogCaptureFixture, token: str
    ) -> None:
        with caplog.at_level(logging.DEBUG):
            decode_token(settings, token)
        text = " ".join(f"{r.getMessage()} {r.__dict__}" for r in caplog.records)
        assert SECRET not in text
        for segment in token.split("."):
            if len(segment) > 8:
                assert segment not in text


def test_python_jose_is_not_imported() -> None:
    """The auth path loads PyJWT, never python-jose (or its ecdsa dependency)."""
    probe = (
        "import sys, app.auth, app.deps, app.routes.auth_routes;"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in {'jose', 'ecdsa'}))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=Path(__file__).resolve().parents[1],
        env={"ENVIRONMENT": "test", "JWT_SECRET": SECRET, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert out.stdout.strip() == "[]"
