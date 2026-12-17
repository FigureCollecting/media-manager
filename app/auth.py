from __future__ import annotations

import datetime as dt
import logging
from typing import Any

import jwt
from sqlalchemy.orm import Session

from .config import Settings
from .models import ServiceClient

logger = logging.getLogger(__name__)


def create_token(
    settings: Settings,
    *,
    subject: str,
    tenant_id: str | None = None,
    scopes: list[str] | None = None,
    audience: str | None = None,
    ttl_minutes: int | None = None,
) -> str:
    now = dt.datetime.now(dt.UTC)
    exp = now + dt.timedelta(minutes=ttl_minutes or settings.token_exp_minutes)
    payload: dict[str, Any] = {
        "sub": subject,
        "exp": int(exp.timestamp()),
        "iat": int(now.timestamp()),
    }
    if tenant_id:
        payload["ten"] = tenant_id
    if scopes:
        payload["scopes"] = scopes
    if audience:
        payload["aud"] = audience
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def create_refresh_token(
    settings: Settings,
    *,
    subject: str,
    tenant_id: str | None = None,
) -> str:
    now = dt.datetime.now(dt.UTC)
    exp = now + dt.timedelta(minutes=settings.refresh_token_exp_minutes)
    payload: dict[str, Any] = {
        "sub": subject,
        "exp": int(exp.timestamp()),
        "iat": int(now.timestamp()),
        "type": "refresh",
    }
    if tenant_id:
        payload["ten"] = tenant_id
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_token(settings: Settings, token: str) -> dict[str, Any] | None:
    try:
        return jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    except jwt.PyJWTError as e:
        # The class names the reason; the message can echo token content (a header value).
        logger.warning("jwt_decode_failed", extra={"error": type(e).__name__})
        return None


def issue_dev_token(
    db: Session,
    settings: Settings,
    *,
    user_id: str | None = None,
    tenant_id: str | None = None,
    aud: str | None = None,
) -> str:
    if aud and aud.startswith("service:"):
        # service token with scopes looked up from DB
        name = aud.split(":", 1)[1]
        svc = db.query(ServiceClient).filter(ServiceClient.name == name).one_or_none()
        scopes = []
        if svc and svc.scopes:
            scopes = [s.strip() for s in svc.scopes.split(" ") if s.strip()]
        return create_token(settings, subject=f"service:{name}", audience=aud, scopes=scopes)
    # user token
    if not user_id:
        raise ValueError("user_id required for user tokens")
    if user_id.startswith("service:"):
        # deps.get_auth_ctx flags any "service:" subject as a globally
        # trusted service principal -- copying such a user_id verbatim into
        # the subject would let anyone mint service trust via the user path.
        # Legit service tokens go through the aud="service:..." path above.
        raise ValueError("user_id must not start with 'service:'")
    return create_token(settings, subject=user_id, tenant_id=tenant_id, scopes=[])
