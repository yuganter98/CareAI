"""
Migration: create the pgvector retrieval table, and optionally backfill it
from an existing local FAISS index.

Run: python scripts/migrate_pgvector.py [--backfill] [--dsn ...]

Creating the table is safe and idempotent. `--backfill` reads
`faiss_metadata.npy` from the current directory, re-embeds every chunk and
writes it to Postgres; it does not read the FAISS vectors themselves,
because the metadata file is the only place the chunk text lives and
re-embedding it is both simpler and verifiable.

Re-embedding is deterministic for a fixed model, so a backfill reproduces
the vectors the local index already held. If the embedding model is ever
changed, the whole table has to be rebuilt anyway.
"""
import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.agents import pgvector_store


def backfill() -> int:
    """Copy every chunk in the local FAISS metadata file into Postgres."""
    from app.agents.rag_pipeline import get_embedding_model, load_metadata

    metadata = load_metadata()
    if not metadata:
        print("No local FAISS metadata found; nothing to backfill.")
        print("(Looked for faiss_metadata.npy in the current directory.)")
        return 0

    # Grouped per report so a failure part-way leaves whole reports done
    # rather than half of one: store_chunks deletes a report's rows before
    # inserting, so a retry of the same report is clean.
    by_report = {}
    for row in metadata:
        by_report.setdefault(str(row.get("report_id")), []).append(row)

    model = get_embedding_model()
    written = 0
    for i, (report_id, rows) in enumerate(sorted(by_report.items()), start=1):
        embeddings = model.encode([r.get("chunk", "") for r in rows])
        written += pgvector_store.store_chunks(rows, embeddings)
        print(f"  [{i}/{len(by_report)}] {report_id}: {len(rows)} chunks")

    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backfill", action="store_true",
                        help="copy the local FAISS index's chunks into Postgres")
    parser.add_argument("--dsn", default=None,
                        help="override the connection string (else from DATABASE_URL)")
    args = parser.parse_args()

    if args.dsn:
        os.environ["PGVECTOR_DSN"] = args.dsn
        from app.core.config import settings
        settings.PGVECTOR_DSN = args.dsn
        pgvector_store.reset_pool()

    print(f"Connecting to {_safe(pgvector_store.dsn())}")
    print("Creating extension and table...")
    pgvector_store.ensure_schema()
    print(f"Ready: table {pgvector_store.TABLE}, "
          f"{pgvector_store.count_chunks()} chunk(s) present.")

    if args.backfill:
        print("\nBackfilling from the local FAISS metadata...")
        written = backfill()
        print(f"\nBackfill complete: {written} chunk(s) written, "
              f"{pgvector_store.count_chunks()} now in the table.")

    print()
    print("No vector index is created, on purpose: IndexFlatL2 is exact, so")
    print("pgvector stays exact too and the retrieval numbers are comparable.")
    print("An HNSW index is a separate change that has to be measured.")
    print()
    print("Set VECTOR_BACKEND=pgvector to use it.")
    return 0


def _safe(url: str) -> str:
    """The DSN with its password hidden, for printing."""
    if "@" not in url:
        return url
    head, _, tail = url.rpartition("@")
    scheme, sep, creds = head.partition("://")
    if ":" in creds:
        user, _, _pw = creds.partition(":")
        creds = f"{user}:***"
    return f"{scheme}{sep}{creds}@{tail}"


if __name__ == "__main__":
    raise SystemExit(main())
