"""
Migration: store extracted report text in Postgres instead of on disk.

Adds reports.pages, reports.extracted_at and reports.page_count, and drops
the NOT NULL on reports.file_url.

Run: python scripts/migrate_report_pages.py

Why file_url becomes nullable
-----------------------------
It was the path to the uploaded bytes, and the only thing carrying text
from the upload request to the one that processed the report. On Cloud Run
or Render those are different containers, or the same one after a
scale-to-zero restart, so the path pointed at a file that was not there and
processing failed on a report that had uploaded perfectly. The text now
lives in `pages`; the file is scratch space, deleted once it is read, and
the column is NULL for everything uploaded since.

No backfill
-----------
Existing rows keep their file_url and their pages stay NULL. Where the file
is still on disk - a local database, typically - the first call to process
that report re-reads it and stores the pages then
(app/services/extraction.py::pages_for_report). Where the file is already
gone, nothing can recover the text and the report has to be re-uploaded;
the API says so rather than returning a 500.

Backfilling here would mean this script reading the upload directory, which
is exactly the assumption that does not hold on the hosts this migration
exists for.
"""
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config import settings


async def migrate():
    print("Running report pages migration...")
    engine = create_async_engine(settings.DATABASE_URL)

    async with engine.begin() as conn:
        await conn.execute(text(
            "ALTER TABLE reports ADD COLUMN IF NOT EXISTS pages JSONB"))
        await conn.execute(text(
            "ALTER TABLE reports ADD COLUMN IF NOT EXISTS extracted_at TIMESTAMP"))
        await conn.execute(text(
            "ALTER TABLE reports ADD COLUMN IF NOT EXISTS page_count INTEGER"))
        # Safe to repeat: dropping a constraint that is not there is a no-op
        # in Postgres for DROP NOT NULL on an already-nullable column.
        await conn.execute(text(
            "ALTER TABLE reports ALTER COLUMN file_url DROP NOT NULL"))

        result = await conn.execute(text(
            "SELECT count(*) FILTER (WHERE pages IS NOT NULL) AS extracted, "
            "       count(*) FILTER (WHERE pages IS NULL) AS pending, "
            "       count(*) AS total "
            "FROM reports"))
        extracted, pending, total = result.one()

    await engine.dispose()

    print(f"Migration complete: {total} report(s), "
          f"{extracted} with stored text, {pending} without.")
    if pending:
        print()
        print(f"The {pending} without stored text are from before this change.")
        print("Each is backfilled the next time it is processed, if its")
        print("uploaded file is still on local disk. Where it is not, the")
        print("report must be re-uploaded - the text is not recoverable.")


if __name__ == "__main__":
    asyncio.run(migrate())
