"""
Migration: add reports.report_date, the date on the document itself.
Run: python scripts/migrate_report_dates.py

Until now a reading's recorded_at defaulted to the moment the row was
written, so "glucose over time" was really "glucose by upload order". Upload a
year of old reports in one sitting and every point lands within the same
minute - a flat line, in whatever order the files happened to be opened.

The column is nullable and is left NULL for existing rows. Backfilling would
mean re-running extraction over every stored report: an LLM call each, paid
for, to recover a date that may not be in the document at all. Those rows keep
the upload time they already had, which is what they have always displayed.

Nothing is rewritten. A migration that silently restamped historical readings
with newly guessed dates would change the clinical record on the strength of a
model's reading of old text, and there would be no way to tell afterwards
which dates were measured and which were inferred. New reports get the better
behaviour; old ones keep the honest, imprecise one.

Re-runnable: ADD COLUMN IF NOT EXISTS, and no data is touched.
"""
import asyncio
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config import settings


async def migrate():
    print("Running reports.report_date migration...")
    engine = create_async_engine(settings.DATABASE_URL)

    async with engine.begin() as conn:
        await conn.execute(text(
            "ALTER TABLE reports ADD COLUMN IF NOT EXISTS report_date TIMESTAMP;"
        ))

        dated, total = (await conn.execute(text(
            "SELECT count(report_date), count(*) FROM reports;"
        ))).one()

    await engine.dispose()
    print(f"Migration complete: reports.report_date ready "
          f"({dated} of {total} reports carry a date; the rest fall back to "
          f"uploaded_at, as before).")


if __name__ == "__main__":
    asyncio.run(migrate())
