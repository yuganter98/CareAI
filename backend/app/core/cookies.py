"""One definition of how the login cookie is set, shared by login and logout.

A cookie is deleted by setting it again with the same name, path, domain,
Secure and SameSite. Get any of those wrong and the browser keeps the old
one: `delete_cookie` quietly does nothing and the user stays logged in
after clicking log out. The two call sites were already drifting - login
set `secure` from the environment while logout passed only `samesite="lax"`
- so this exists to make them impossible to write differently.
"""
from __future__ import annotations

from typing import Dict

from app.core.config import settings


def cookie_policy() -> Dict[str, object]:
    """`secure` and `samesite` for the auth cookie, from the environment.

    The deployment puts the frontend on Vercel and the API on Cloud Run,
    which are different registrable domains, so the browser treats every API
    call as cross-site and will not send a Lax cookie with it. SameSite=None
    is what makes it travel - and browsers only honour SameSite=None on a
    Secure cookie, so the two have to be decided together rather than
    configured separately.

    Locally there is no HTTPS, so Secure would stop the cookie working at
    all; development gets Lax, which is fine because the frontend and API
    are both on localhost and therefore same-site.
    """
    is_production = settings.ENVIRONMENT == "production"

    samesite = (settings.COOKIE_SAMESITE or "").strip().lower()
    if not samesite:
        samesite = "none" if is_production else "lax"

    # Never emit the combination browsers silently drop.
    secure = is_production or samesite == "none"

    return {"secure": secure, "samesite": samesite}


def set_auth_cookie(response, token: str) -> None:
    response.set_cookie(
        key="careai_token",
        value=token,
        httponly=True,
        max_age=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        path="/",
        **cookie_policy(),
    )


def clear_auth_cookie(response) -> None:
    """Delete it with exactly the attributes it was set with."""
    policy = cookie_policy()
    response.delete_cookie(
        key="careai_token",
        path="/",
        httponly=True,
        **policy,
    )
