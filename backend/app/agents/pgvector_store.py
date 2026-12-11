"""The retrieval index in Postgres, as an alternative to the local FAISS file.

Why this exists
---------------
`rag_pipeline.py` keeps its index in two files next to the process:
`faiss_index.bin` and `faiss_metadata.npy`. That is fine on a laptop and
fatal on Cloud Run or Render, where the filesystem is ephemeral and the
instance scales to zero. After the first cold start the index is simply
gone - and it fails *silently*, because `init_faiss_index()` creates an
empty index, every search returns nothing, and the Copilot answers from no
context at all. A demo that works for ten minutes and then quietly stops
citing anything is worse than one that crashes.

Both halves of retrieval live in those files, not just the vectors: BM25
reads the same `faiss_metadata.npy`. So moving the vectors alone would fix
nothing. This module moves both.

What is deliberately identical
------------------------------
This is meant to be a *correctness no-op*: the same questions must come back
with the same chunks in the same order, so that `eval/`'s existing numbers
are the proof it worked. Three decisions follow from that, and each is a
place where the obvious choice would have changed the results:

1. **No ANN index.** `IndexFlatL2` is exact brute force, so pgvector has to
   be exact too. An HNSW or IVFFlat index would be approximate and would
   quietly change which chunks come back - a real option, but a separate
   change that has to be measured on its own. At this corpus size (1,606
   chunks) the sequential scan is not worth optimising away blind.

2. **Squared distance.** FAISS `IndexFlatL2` returns the *square* of the L2
   distance; pgvector's `<->` returns the distance itself. Verified, not
   assumed. `_similarity` is fed `d * d` here so the `score` field matches
   what the FAISS path produced. Ranking is unaffected either way - the
   transform is monotonic and RRF uses ranks - but the score is surfaced in
   API responses and in the MCP `search_reports` tool, so it should not
   change under the user.

3. **The same BM25 code.** Candidate rows are fetched with a `WHERE` clause
   and ranked by `rag_pipeline.rank_bm25`, the identical function the FAISS
   path uses. BM25 statistics here were always computed over the candidate
   set - one patient's chunks - never over the global corpus, which is what
   makes swapping the storage underneath provably neutral.

What genuinely improves
-----------------------
The over-fetch loop disappears. `search_similar_chunks` in the FAISS path
cannot filter inside the search, so it fetches a wide window and widens it
until enough of the caller's own chunks survive; its docstring calls that a
stopgap and names this as the fix. Here ownership is a `WHERE` clause on the
same scan, so the filter is applied before the limit by construction and
there is nothing to widen.

Known limitation
----------------
These functions are synchronous, because every caller is. The app's request
path is async, so a query here blocks the event loop - as the FAISS read and
the embedding `encode()` already do today, so it is not a regression, but it
is a real ceiling. Moving retrieval to a threadpool, or to the async engine
the rest of the app uses, is the next step and is not attempted here: doing
it in the same change would mean the eval could no longer attribute a
difference to the storage swap alone.
"""
from __future__ import annotations

import atexit
import json
import logging
import threading
from typing import Any, Dict, List, Optional, Sequence, Set

from app.core.config import settings

logger = logging.getLogger(__name__)

TABLE = "rag_chunks"

# Matches rag_pipeline.EMBEDDING_DIM. Declared again rather than imported so
# that importing this module does not drag in faiss.
EMBEDDING_DIM = 384

_pool = None
_pool_lock = threading.Lock()

# Whether ensure_schema() has already run in this process. Without it,
# embed_and_store would issue CREATE EXTENSION / CREATE TABLE before every
# single report - 800-odd needless round trips during a full index build,
# each one a network hop to a managed Postgres.
_schema_ready = False


# ── connection ──────────────────────────────────────────────────────────

def dsn() -> str:
    """A psycopg-shaped DSN from the app's SQLAlchemy URL.

    The app talks to Postgres with asyncpg (`postgresql+asyncpg://...`),
    which psycopg does not understand. Retrieval is synchronous, so it needs
    the sync driver; psycopg is already present as a dependency of
    langgraph-checkpoint-postgres rather than being added for this.
    """
    explicit = getattr(settings, "PGVECTOR_DSN", "") or ""
    if explicit:
        return explicit
    url = str(settings.DATABASE_URL)
    return url.replace("postgresql+asyncpg://", "postgresql://").replace(
        "postgresql+psycopg://", "postgresql://")


def get_pool():
    """A lazily-created connection pool, shared by every call."""
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                from psycopg_pool import ConnectionPool
                _pool = ConnectionPool(
                    dsn(), min_size=1, max_size=4, open=True,
                    kwargs={"autocommit": True},
                )
                # Without this the pool's worker threads outlive the
                # interpreter's shutdown and psycopg prints "couldn't stop
                # thread ... within 5.0 seconds" after every script that
                # touched retrieval. Harmless, but it makes a clean eval
                # run look like it ended badly.
                atexit.register(reset_pool)
    return _pool


def reset_pool() -> None:
    """Drop the pool. Used by tests and after a DSN change."""
    global _pool, _schema_ready
    _schema_ready = False
    with _pool_lock:
        if _pool is not None:
            try:
                _pool.close()
            except Exception:
                pass
        _pool = None


def ensure_schema(force: bool = False) -> None:
    """Create the extension, table and indexes if they are not there.

    Idempotent, so it is safe to call on startup and from the migration
    script. Deliberately creates no vector index - see the module docstring.

    After the first success this is a no-op for the life of the process
    unless `force` is set; the DDL is cheap but the round trip is not, and
    indexing a corpus calls it once per report.
    """
    global _schema_ready
    if _schema_ready and not force:
        return

    with get_pool().connection() as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE} (
                chunk_id  TEXT PRIMARY KEY,
                report_id TEXT NOT NULL,
                page      INTEGER NOT NULL,
                content   TEXT NOT NULL,
                embedding vector({EMBEDDING_DIM}) NOT NULL
            )
        """)
        # Every search filters on report_id, and with no vector index this
        # is what keeps the scan proportional to one patient's chunks
        # instead of the whole corpus.
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS ix_{TABLE}_report_id "
            f"ON {TABLE} (report_id)")

    _schema_ready = True


# ── writing ─────────────────────────────────────────────────────────────

def store_chunks(rows: Sequence[Dict[str, Any]], embeddings) -> int:
    """Replace a report's chunks with `rows`.

    `rows` carry chunk_id, report_id, page and chunk (the text); `embeddings`
    is a parallel sequence of vectors. Matches the FAISS path's behaviour
    that re-processing a report replaces its vectors rather than duplicating
    them.
    """
    if not rows:
        return 0

    report_ids = {str(r["report_id"]) for r in rows}
    payload = [
        (
            str(r["chunk_id"]),
            str(r["report_id"]),
            int(r.get("page") or 1),
            str(r.get("chunk") or ""),
            _as_vector(embedding),
        )
        for r, embedding in zip(rows, embeddings)
    ]

    with get_pool().connection() as conn:
        with conn.transaction():
            for report_id in report_ids:
                conn.execute(f"DELETE FROM {TABLE} WHERE report_id = %s",
                             (report_id,))
            conn.cursor().executemany(
                f"INSERT INTO {TABLE} "
                f"(chunk_id, report_id, page, content, embedding) "
                f"VALUES (%s, %s, %s, %s, %s) "
                f"ON CONFLICT (chunk_id) DO UPDATE SET "
                f"  report_id = EXCLUDED.report_id, "
                f"  page      = EXCLUDED.page, "
                f"  content   = EXCLUDED.content, "
                f"  embedding = EXCLUDED.embedding",
                payload,
            )
    logger.info("pgvector: stored %d chunks for %d report(s)",
                len(payload), len(report_ids))
    return len(payload)


def delete_report_vectors(report_id: str) -> int:
    with get_pool().connection() as conn:
        cur = conn.execute(f"DELETE FROM {TABLE} WHERE report_id = %s",
                           (str(report_id),))
        return cur.rowcount or 0


def count_chunks(report_id: Optional[str] = None) -> int:
    with get_pool().connection() as conn:
        if report_id is None:
            cur = conn.execute(f"SELECT count(*) FROM {TABLE}")
        else:
            cur = conn.execute(
                f"SELECT count(*) FROM {TABLE} WHERE report_id = %s",
                (str(report_id),))
        row = cur.fetchone()
        return int(row[0]) if row else 0


def _as_vector(embedding) -> str:
    """pgvector's text input form, '[1,2,3]'.

    Sent as a string rather than through pgvector's psycopg adapter so that
    registering a type on every pooled connection is not a prerequisite for
    a write succeeding.
    """
    values = [float(x) for x in list(embedding)]
    return "[" + ",".join(repr(v) for v in values) + "]"


# ── reading ─────────────────────────────────────────────────────────────

def _hit(chunk_id, report_id, page, content) -> Dict[str, Any]:
    """The dict shape every caller already expects from the FAISS path."""
    return {
        "chunk_id": chunk_id,
        "report_id": str(report_id),
        "page": page,
        "chunk": content,
    }


def search_similar_chunks(query: str, top_k: int = 3,
                          allowed: Optional[Set[str]] = None,
                          query_embedding=None) -> List[Dict[str, Any]]:
    """Nearest chunks to `query`, filtered to `allowed` before the limit.

    No over-fetch: the ownership filter and the ordering happen in one scan,
    which is the thing the FAISS implementation could not do.
    """
    if allowed is not None and not allowed:
        return []

    if query_embedding is None:
        from app.agents.rag_pipeline import get_embedding_model
        query_embedding = get_embedding_model().encode([query])[0]
    vector = _as_vector(query_embedding)

    sql = (f"SELECT chunk_id, report_id, page, content, "
           f"       embedding <-> %s::vector AS distance "
           f"FROM {TABLE} ")
    params: List[Any] = [vector]
    if allowed is not None:
        sql += "WHERE report_id = ANY(%s) "
        params.append(list(allowed))
    sql += "ORDER BY distance ASC LIMIT %s"
    params.append(int(top_k))

    with get_pool().connection() as conn:
        rows = conn.execute(sql, params).fetchall()

    results = []
    for chunk_id, report_id, page, content, distance in rows:
        hit = _hit(chunk_id, report_id, page, content)
        # FAISS returns squared L2 and _similarity was written against that,
        # so square pgvector's plain distance before converting. Verified
        # against faiss.IndexFlatL2, not assumed.
        d = float(distance)
        hit["score"] = 1.0 / (1.0 + d * d)
        results.append(hit)
    return results


def bm25_search(query: str, top_k: int = 5,
                allowed: Optional[Set[str]] = None,
                k1: float = 1.5, b: float = 0.75) -> List[Dict[str, Any]]:
    """BM25 over the caller's chunks, fetched from Postgres.

    The ranking is `rag_pipeline.rank_bm25` - the same function the FAISS
    path calls, not a reimplementation. Postgres full-text search was the
    obvious alternative and is not used: `ts_rank` is a different algorithm
    with different term weighting, so it would have changed the measured
    bm25 and hybrid numbers and turned a verifiable no-op into a change
    nobody could attribute.

    The cost is that one patient's chunk text crosses the wire per query.
    That is fine at this scale and is the thing to revisit first if the
    corpus grows: the fix is a `tsvector` pre-filter to shrink the candidate
    set, measured as its own change.
    """
    if allowed is not None and not allowed:
        return []

    sql = f"SELECT chunk_id, report_id, page, content FROM {TABLE} "
    params: List[Any] = []
    if allowed is not None:
        sql += "WHERE report_id = ANY(%s)"
        params.append(list(allowed))

    with get_pool().connection() as conn:
        rows = conn.execute(sql, params).fetchall()

    corpus = [_hit(*row) for row in rows]

    from app.agents.rag_pipeline import rank_bm25
    return rank_bm25(corpus, query, top_k=top_k, k1=k1, b=b)


def fetch_all_for_reports(allowed: Optional[Set[str]] = None):
    """Every stored chunk for `allowed`, embeddings included.

    Only the eval harness uses this, to rank a patient's chunks in Python
    and check that Postgres's own ordering agrees. Keeping that check
    honest is why the embedding comes back rather than just the text: an
    oracle built from the same `ORDER BY embedding <-> ...` it is meant to
    verify would prove nothing.

    Not for the request path - it reads a whole patient's vectors.
    """
    sql = (f"SELECT chunk_id, report_id, page, content, embedding::text "
           f"FROM {TABLE} ")
    params: List[Any] = []
    if allowed is not None:
        if not allowed:
            return []
        sql += "WHERE report_id = ANY(%s)"
        params.append(list(allowed))

    with get_pool().connection() as conn:
        rows = conn.execute(sql, params).fetchall()

    out = []
    for chunk_id, report_id, page, content, embedding in rows:
        hit = _hit(chunk_id, report_id, page, content)
        # pgvector's text form is '[0.1,0.2,...]', which is valid JSON.
        hit["embedding"] = json.loads(embedding)
        out.append(hit)
    return out
