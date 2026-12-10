"""Minting and checking per-user API tokens.

These exist for the MCP server (app/mcp/). The web app authenticates with a
short-lived JWT in an HttpOnly cookie, which is right for a browser and
unusable for anything else: an MCP client is a separate long-running process
configured once from a JSON file, with no session and no way to complete a
login form.

The shape of the credential
---------------------------
    careai_pat_<43 url-safe characters>

`secrets.token_urlsafe(32)` gives 256 bits of entropy, which is what makes
the fast hash in `hash_token` sound - see the note on ApiToken in
app/db/models.py. The `careai_pat_` prefix is there so that a token leaked
into a log, a paste or a commit is *recognisable* as a CareAI credential by
a secret scanner, rather than looking like any other base64 blob. That is the
only reason; it buys no security on its own.

What this module deliberately does not do
-----------------------------------------
No scopes, and no expiry. Both are real features of a grown-up token system
and both are absent here, because the MCP server exposes read-only tools over
one user's own data and a scope that can only ever say "all of it" is
decoration. Adding `scopes` as a column nobody checks would be worse than
leaving it out: it would read, to anyone auditing this, as a restriction that
exists. If a write tool is ever added, scopes have to arrive with it.
"""
from __future__ import annotations

import hashlib
import secrets
import uuid
from datetime import datetime, timedelta
from typing import Optional, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import ApiToken, User

# Recognisable on sight, and greppable in a secret scanner's rules.
TOKEN_PREFIX = "careai_pat_"

# 32 bytes -> 43 url-safe characters.
TOKEN_BYTES = 32

# How much of the plaintext is stored in the clear for display. Eight
# characters of a 256-bit secret identifies a token in a list and is useless
# to anyone who steals the table.
DISPLAY_CHARS = 8

# last_used_at is written at most this often per token. Without this every
# single MCP tool call costs a row update, which for a chatty client is a
# write per keystroke-ish interaction and buys nothing: this column answers
# "is this token still in use?", and five-minute resolution answers it.
LAST_USED_RESOLUTION = timedelta(minutes=5)


def hash_token(plaintext: str) -> str:
    """The stored form of a token: hex SHA-256 of the exact plaintext."""
    return hashlib.sha256(plaintext.encode("utf-8")).hexdigest()


def generate_token() -> Tuple[str, str, str]:
    """A new token as (plaintext, hash, display).

    `display` is the first DISPLAY_CHARS characters of the random part, not of
    the whole string: every token starts with the same TOKEN_PREFIX, so
    storing that would identify nothing.

    The plaintext is returned to the caller once and never stored.
    """
    secret = secrets.token_urlsafe(TOKEN_BYTES)
    plaintext = TOKEN_PREFIX + secret
    return plaintext, hash_token(plaintext), secret[:DISPLAY_CHARS]


def looks_like_token(value: Optional[str]) -> bool:
    """Cheap shape check, used to reject obvious non-tokens without a query.

    Not a security boundary - `resolve_token` is. This only keeps a stray
    cookie or an empty Authorization header from reaching the database.
    """
    return bool(value) and value.startswith(TOKEN_PREFIX) and len(value) > len(TOKEN_PREFIX) + 20


async def create_token(db: AsyncSession, user: User, name: str) -> Tuple[ApiToken, str]:
    """Mint a token for `user`. Returns the row and the plaintext.

    The plaintext is the caller's only chance to see it.
    """
    plaintext, digest, display = generate_token()
    row = ApiToken(
        user_id=user.id,
        name=(name or "").strip() or "unnamed",
        token_hash=digest,
        prefix=display,
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return row, plaintext


async def resolve_token(db: AsyncSession, plaintext: Optional[str]) -> Optional[User]:
    """The user this token authenticates, or None.

    None covers every failure - absent, malformed, unknown, revoked - on
    purpose. The caller cannot tell a revoked token from one that never
    existed, so an attacker holding a guess learns nothing from the
    difference.
    """
    if not looks_like_token(plaintext):
        return None

    result = await db.execute(
        select(ApiToken).where(ApiToken.token_hash == hash_token(plaintext))
    )
    token: Optional[ApiToken] = result.scalars().first()
    if token is None or token.revoked_at is not None:
        return None

    user_result = await db.execute(select(User).where(User.id == token.user_id))
    user: Optional[User] = user_result.scalars().first()
    if user is None:
        # The token outlived its user. Treat as unauthenticated rather than
        # erroring: there is no account to act for.
        return None

    await _touch(db, token)
    return user


async def _touch(db: AsyncSession, token: ApiToken) -> None:
    """Record that the token was used, at LAST_USED_RESOLUTION granularity.

    Never raises. A failure to write a usage timestamp must not fail the call
    the user actually made.
    """
    now = datetime.utcnow()
    if token.last_used_at is not None and now - token.last_used_at < LAST_USED_RESOLUTION:
        return
    try:
        token.last_used_at = now
        await db.commit()
    except Exception:
        await db.rollback()


async def revoke_token(db: AsyncSession, user: User, token_id: str) -> bool:
    """Revoke one of `user`'s tokens. False if it is not theirs or not found.

    Scoped by user_id in the query, so a valid token id belonging to someone
    else is indistinguishable from one that does not exist.
    """
    try:
        token_uuid = uuid.UUID(str(token_id))
    except (ValueError, AttributeError, TypeError):
        return False

    result = await db.execute(
        select(ApiToken).where(
            ApiToken.id == token_uuid,
            ApiToken.user_id == user.id,
        )
    )
    token: Optional[ApiToken] = result.scalars().first()
    if token is None:
        return False

    if token.revoked_at is None:
        token.revoked_at = datetime.utcnow()
        await db.commit()
    return True
