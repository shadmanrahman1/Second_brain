"""
Lightweight per-request auth via Appwrite session JWT.

Frontend sends `X-Appwrite-JWT: <jwt>` on every API call. The backend exchanges
that JWT for a user identity (cached for the request's lifetime) and exposes
`request.state.user_id`. Use `get_current_user_id` as a FastAPI dependency
on protected routes.

Public routes (health, models catalog) skip this check.
"""

import logging
import threading
import time
from dataclasses import dataclass

from appwrite.client import Client
from appwrite.services.account import Account
from fastapi import Header, HTTPException, status

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class _UserCacheEntry:
    user_id: str
    expires_at: float


# In-memory JWT → user_id cache. Appwrite JWTs are short-lived (~15min) so
# revalidating on every request wastes bandwidth and adds latency. We cache
# for a conservative 60s so revocation propagates quickly.
_jwt_cache: dict[str, _UserCacheEntry] = {}
_jwt_cache_lock = threading.Lock()
_JWT_CACHE_TTL_SECONDS = 60.0


def appwrite_configured() -> bool:
    p = (settings.appwrite_project_id or "").strip().lower()
    k = (settings.appwrite_api_key or "").strip().lower()
    return bool(p and k and "your_" not in p and "your_" not in k)


def _resolve_user_id(jwt: str) -> str:
    """Return the Appwrite user id for the given JWT, raising HTTP 401 on failure."""
    now = time.time()

    cached = _jwt_cache.get(jwt)
    if cached and cached.expires_at > now:
        return cached.user_id

    if not appwrite_configured():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Appwrite is not configured on this server; use local workspace mode.",
        )

    client = Client()
    client.set_endpoint(settings.appwrite_endpoint)
    client.set_project(settings.appwrite_project_id)
    client.set_jwt(jwt)
    account = Account(client)

    try:
        user = account.get()
    except Exception as exc:
        logger.info("rejected request with invalid/expired JWT: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session. Please sign in again.",
        ) from exc

    user_dict = user if isinstance(user, dict) else getattr(user, "to_dict", lambda: {})()
    user_id = (user_dict.get("$id") or user_dict.get("id") or "").strip()
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unable to resolve user identity.",
        )

    with _jwt_cache_lock:
        _jwt_cache[jwt] = _UserCacheEntry(
            user_id=user_id,
            expires_at=now + _JWT_CACHE_TTL_SECONDS,
        )

    return user_id


async def get_current_user_id(
    x_appwrite_jwt: str | None = Header(default=None, alias="X-Appwrite-JWT"),
    x_local_user: str | None = Header(default=None, alias="X-Local-User"),
) -> str:
    """FastAPI dependency: returns the authenticated Appwrite user_id or explicit local workspace user."""
    jwt = (x_appwrite_jwt or "").strip()
    if jwt:
        return _resolve_user_id(jwt)
    local_user = (x_local_user or "").strip()
    if local_user:
        return local_user
    if not appwrite_configured():
        return "local-user"
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing X-Appwrite-JWT or X-Local-User header. Sign in or choose Local Workspace.",
    )


async def get_optional_user_id(
    x_appwrite_jwt: str | None = Header(default=None, alias="X-Appwrite-JWT"),
    x_local_user: str | None = Header(default=None, alias="X-Local-User"),
) -> str | None:
    """FastAPI dependency: returns user_id from JWT if valid, else X-Local-User, else 'local-user' when local-only."""
    jwt = (x_appwrite_jwt or "").strip()
    if jwt:
        try:
            return _resolve_user_id(jwt)
        except HTTPException:
            return None
    local_user = (x_local_user or "").strip()
    if local_user:
        return local_user
    return "local-user"
