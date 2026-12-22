"""
Where a graph run's progress is saved, so a failed run resumes instead of
starting over.

That matters here because a report run makes three or four LLM calls and the
first is the expensive one. Without a checkpointer, a crash between the
analyzer and the insights agent re-pays for the analysis.

Durable, on Postgres
--------------------
`AsyncPostgresSaver`, over a `psycopg` connection pool opened at app startup
and closed at shutdown. The tables (`checkpoints`, `checkpoint_writes`,
`checkpoint_blobs`, ...) are created by `setup()`, which is idempotent.

Three things the first, untested version of this file got wrong - which is
why it was labelled untested rather than claimed to work:

1. It used the **sync** `PostgresSaver`. The graph is driven by `ainvoke`, so
   the saver has to be the async one or every checkpoint write blocks the
   event loop (and, in langgraph 1.x, is refused outright).
2. `from_conn_string` returns an **async context manager**, not a saver.
   Treating its return value as the saver would have failed on first use.
3. Nothing called `setup()`, so the tables would never have existed.

A second driver, deliberately
-----------------------------
The app reaches Postgres through SQLAlchemy + `asyncpg`; this needs `psycopg`.
Two drivers and two pools against one database is a real cost, and it is paid
on purpose: `langgraph-checkpoint-postgres` is written against psycopg, and
reimplementing its schema over asyncpg to avoid a dependency would be a much
larger thing to get wrong.

Degrading
---------
If the pool cannot be opened - no database, wrong URL, package missing - the
graph falls back to `MemorySaver` and then to no checkpointer at all. Losing
the ability to resume is not a reason to refuse to analyse a report, so this
never raises into a request.
"""
from __future__ import annotations

import logging
import sys
from typing import Any, Optional

from app.core.config import settings

logger = logging.getLogger(__name__)

# Set once at startup and reused for the process's lifetime. The pool is held
# so shutdown can close it; the saver is what the graph is compiled with.
_pool: Optional[Any] = None
_saver: Optional[Any] = None
_kind: str = "none"


# asyncpg spells the TLS parameter `ssl`; libpq - and so psycopg - spells it
# `sslmode`, and rejects `ssl` outright rather than ignoring it. The two share
# the mode names (require, disable, prefer, allow, verify-ca, verify-full);
# only asyncpg's booleans need a translation.
_SSL_VALUE_ALIASES = {"true": "require", "1": "require",
                      "false": "disable", "0": "disable"}


def psycopg_url(database_url: str) -> str:
    """The app's SQLAlchemy URL as psycopg wants it.

    SQLAlchemy carries the driver in the scheme (`postgresql+asyncpg://`);
    psycopg accepts a plain libpq URI. Host, port, database and every other
    query parameter are left alone.

    The one parameter that cannot be left alone is `ssl`. The app's
    `DATABASE_URL` is written for asyncpg, so a managed Postgres that requires
    TLS appears as `?ssl=require` - and psycopg does not merely ignore that, it
    refuses the whole connection with `invalid URI query parameter: "ssl"`.

    That failure is quiet in the worst way. `init_checkpointer` catches it,
    falls back to a MemorySaver and carries on, so the app serves traffic and
    nothing looks broken - but graph runs are no longer durable, which is the
    entire reason this module exists, and the pool spends its retry budget
    before giving up, adding ten seconds to every cold start. It ran that way
    in production until the startup logs were read line by line.

    An explicit `sslmode` always wins: if the caller wrote one, `ssl` is
    dropped rather than allowed to contradict it.
    """
    url = str(database_url)
    scheme, _, rest = url.partition("://")
    # Strip a +driver suffix from the scheme only, never from the rest of the
    # URL, where a '+' can legitimately appear in a password.
    scheme = scheme.split("+", 1)[0]
    if scheme == "postgres":
        scheme = "postgresql"
    if not rest:
        return url

    head, sep, query = rest.partition("?")
    if sep and "ssl" in query:
        pairs = [p for p in query.split("&") if p]
        has_sslmode = any(p.split("=", 1)[0] == "sslmode" for p in pairs)
        kept = []
        for pair in pairs:
            key, _, value = pair.partition("=")
            if key != "ssl":
                kept.append(pair)
                continue
            if has_sslmode:
                continue            # an explicit sslmode wins
            kept.append(f"sslmode={_SSL_VALUE_ALIASES.get(value.lower(), value)}")
        query = "&".join(kept)
        rest = f"{head}?{query}" if query else head

    return f"{scheme}://{rest}"


async def init_checkpointer() -> Optional[Any]:
    """Open the durable checkpointer. Called once, from the app's lifespan.

    Returns the saver, or a MemorySaver, or None. Never raises.
    """
    global _pool, _saver, _kind
    if _saver is not None:
        return _saver

    saver = await _try_postgres()
    if saver is not None:
        _saver, _kind = saver, "postgres"
        return _saver

    fallback = _memory()
    _saver, _kind = fallback, "memory" if fallback is not None else "none"
    return _saver


async def _try_postgres() -> Optional[Any]:
    global _pool
    if not getattr(settings, "DATABASE_URL", None):
        logger.info("No DATABASE_URL; graph checkpointing will be in-memory.")
        return None
    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from psycopg_pool import AsyncConnectionPool
    except ImportError as exc:
        logger.info("Postgres checkpointing unavailable (%s); "
                    "falling back to in-memory.", exc)
        return None

    # psycopg's async mode cannot run on Windows' default ProactorEventLoop.
    # Checked up front because the alternative is a ten-second pool timeout
    # preceded by sixteen identical driver errors, which says nothing about
    # the cause. Linux - CI and deployment - is unaffected.
    if sys.platform == "win32":
        import asyncio
        loop = asyncio.get_running_loop()
        if type(loop).__name__ == "ProactorEventLoop":
            logger.warning(
                "Durable checkpointing is unavailable on this event loop: "
                "psycopg's async mode cannot use Windows' default "
                "ProactorEventLoop. Falling back to in-memory. To enable it "
                "locally, start the process with "
                "asyncio.WindowsSelectorEventLoopPolicy(), or run on Linux "
                "as CI and deployment do.")
            return None

    try:
        pool = AsyncConnectionPool(
            conninfo=psycopg_url(settings.DATABASE_URL),
            max_size=4,
            open=False,
            # The saver writes JSON itself and expects no row factory; the
            # pool must also not wrap each connection in a transaction that
            # outlives a single write.
            kwargs={"autocommit": True, "prepare_threshold": 0},
        )
        await pool.open(wait=True, timeout=10)
        saver = AsyncPostgresSaver(pool)
        # Idempotent: creates the checkpoint tables if they are absent, and
        # migrates them if langgraph's schema has moved on.
        await saver.setup()
    except Exception as exc:
        logger.warning("Postgres checkpointer could not be opened (%s); "
                       "falling back to in-memory.", exc)
        if _pool is not None:
            await close_checkpointer()
        return None

    _pool = pool
    logger.info("Graph checkpointing: Postgres (durable).")
    return saver


def _memory() -> Optional[Any]:
    try:
        from langgraph.checkpoint.memory import MemorySaver
    except ImportError:
        logger.warning("No checkpointer available; graph runs cannot resume.")
        return None
    logger.info("Graph checkpointing: in-memory (per process, not durable).")
    return MemorySaver()


def current_checkpointer() -> Optional[Any]:
    """The saver already set up, or a memory one if startup never ran.

    The fallback keeps a graph usable in a test or a script that never went
    through the app's lifespan; it is not how a server should get here.
    """
    global _saver, _kind
    if _saver is None:
        _saver, _kind = _memory(), "memory"
    return _saver


def checkpointer_kind() -> str:
    """"postgres", "memory" or "none" - for logs and the health endpoint."""
    return _kind


async def close_checkpointer() -> None:
    """Close the pool at shutdown. Safe to call when nothing was opened."""
    global _pool, _saver, _kind
    if _pool is not None:
        try:
            await _pool.close()
        except Exception as exc:
            logger.warning("Closing the checkpointer pool failed: %s", exc)
    _pool, _saver, _kind = None, None, "none"
