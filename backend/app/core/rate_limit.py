"""Per-caller rate limiting for login, uploads and the LLM endpoints.

Three things here are easy to get wrong in a way that looks like it works.

1. Behind a proxy, every caller has the same IP
-----------------------------------------------
Cloud Run and Render terminate TLS in front of the app, so
`request.client.host` is the platform's load balancer and *every* user
shares it. A per-IP limiter would then throttle the whole world together:
one busy user locks everyone out, and the limit reads as working because it
does fire.

The real client is in `X-Forwarded-For`. That header is also trivially
forged by whoever is calling, so trusting it unconditionally hands an
attacker an unlimited bypass - set a new value per request and every one
looks like a different client. So it is trusted only when
`TRUST_PROXY_HEADERS` is on, which is a deployment statement that something
in front of this app overwrites the header. Locally it is off, and the
socket address is used.

2. An IP is the wrong key once the caller is known
--------------------------------------------------
For login it is the only key available - there is no user yet, and that is
exactly the endpoint brute force cares about. After authentication the user
id is better: it survives a phone moving between wifi and mobile data, and
it stops one person on a shared NAT from spending everyone else's budget.
So authenticated limits key on the user and fall back to the address.

3. The counters are per process
-------------------------------
Storage is in-memory, because the plan deliberately dropped Redis. A host
running N instances therefore enforces N times each limit, and a
scale-to-zero restart forgets the counters entirely. That is acceptable for
portfolio traffic and would not be for real abuse; it is written down here
rather than discovered later. Moving to Redis means changing
`storage_uri` and nothing else.
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import Request
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.responses import JSONResponse

from app.core.config import settings

logger = logging.getLogger(__name__)


def client_address(request: Request) -> str:
    """The caller's IP, honouring X-Forwarded-For only behind a trusted proxy.

    The leftmost entry is the original client: Cloud Run and Render both
    prepend it and append their own hops. That is also why this must stay
    behind a setting - with no proxy in front, the leftmost entry is just
    whatever the caller typed.
    """
    if settings.TRUST_PROXY_HEADERS:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            first = forwarded.split(",")[0].strip()
            if first:
                return first
    return get_remote_address(request) or "unknown"


def caller_key(request: Request) -> str:
    """User id when authenticated, else the address.

    Read from the request *cookie* rather than from a resolved User, because
    the limiter runs before the endpoint's dependencies: there is no session
    to look the user up in yet. The token is not verified here, which is
    fine for this purpose - a forged token produces a key that is still
    stable per forger, and anything it could unlock is still behind real
    authentication downstream.
    """
    token = request.cookies.get("careai_token")
    if token:
        subject = _subject_of(token)
        if subject:
            return f"user:{subject}"
    return f"ip:{client_address(request)}"


def _subject_of(token: str) -> Optional[str]:
    """The `sub` claim, or None. Never raises."""
    try:
        from jose import jwt
        payload = jwt.decode(
            token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM],
            options={"verify_exp": False},
        )
        subject = payload.get("sub")
        return str(subject) if subject else None
    except Exception:
        return None


# `enabled` is a real switch rather than a huge limit: the test suite turns
# it off so that one test's requests cannot exhaust another's budget, and
# ordering between tests is not something to have to think about.
# headers_enabled is off deliberately. slowapi adds X-RateLimit-* by
# mutating whatever the endpoint *returns*, and raises if that is not a
# starlette Response - but most endpoints here return a Pydantic model or
# an ORM row, which FastAPI serialises afterwards. Turning it on made every
# upload 500 with "parameter `response` must be an instance of
# starlette.responses.Response"; the test suite caught it.
#
# Little is lost: the header clients actually act on is Retry-After, and
# rate_limit_handler sets that on the 429 itself.
limiter = Limiter(
    key_func=caller_key,
    enabled=settings.RATE_LIMIT_ENABLED,
    storage_uri="memory://",
    headers_enabled=False,
)


def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """429 with a Retry-After, and a log line naming the key that tripped.

    The log is what makes a limit debuggable: without it, a user reporting
    "it stopped working" is indistinguishable from a bug.
    """
    key = caller_key(request)
    logger.warning("Rate limit hit on %s by %s (%s)",
                   request.url.path, key, exc.detail)
    return JSONResponse(
        status_code=429,
        content={
            "detail": "Too many requests. Please wait and try again.",
            "limit": str(exc.detail),
        },
        headers={"Retry-After": "60"},
    )
