"""Getting a report's text, from the database rather than from the disk.

The bug this exists to close
----------------------------
Uploading and processing were two separate requests, and the file was the
only thing carrying text between them:

    POST /reports/upload       wrote the bytes to local disk, stored the path
    POST /ai/process-report    read that path back, later

On a laptop that is fine. On Cloud Run or Render it is not: the filesystem
is ephemeral and per-instance, so the second request can land on a
different container, or on the same one after a scale-to-zero restart, and
the file is simply gone. The user, who uploaded successfully a moment ago,
gets `500 Extraction core failed`.

This is the same shape of problem as keeping the FAISS index in a local
file, and it is the second half of making the app deployable.

What changed
------------
Extraction happens inside the upload request and the pages are stored on
the row. The file becomes scratch space: written, read once, deleted. Every
later reader takes the text from Postgres, so nothing downstream depends on
which instance served the upload.

This does not make the upload slower overall. The work has only moved: it
used to happen in `process-report`, which the client called immediately
afterwards and which then also waited on the LLM. Doing it at upload also
means an unreadable file is rejected while the user is still looking at the
upload, rather than failing later on a report that appeared to arrive.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

Page = Dict[str, Any]


class ExtractionFailed(Exception):
    """The file could not be turned into any text."""


def extract_pages(file_path: str, file_type: str) -> List[Page]:
    """Pages from a file on disk, or raise.

    Wraps the extractor so the "no text at all" case is a named failure
    rather than an empty list that reads as a valid empty document and goes
    on to produce a report nothing can answer questions about.
    """
    from app.agents.extractor import extract_report_pages

    try:
        pages = extract_report_pages(file_path, file_type=file_type)
    except Exception as exc:
        raise ExtractionFailed(str(exc)) from exc

    if not pages or not any((p.get("text") or "").strip() for p in pages):
        raise ExtractionFailed(
            "No readable text was found. If this is a scanned image, the "
            "OCR step may not be available in this deployment."
        )
    return pages


def page_text(pages: List[Page]) -> str:
    """The whole document as one string, in page order."""
    from app.agents.extractor import join_pages
    return join_pages(pages)


async def pages_for_report(db, report) -> List[Page]:
    """This report's pages, preferring the stored copy.

    Falls back to re-reading the file for rows written before extraction
    moved into the upload, and backfills them on the way past so the
    fallback is needed at most once per report. The backfill is best-effort:
    failing to persist it must not fail the request that only wanted to
    read.
    """
    if report.pages:
        return list(report.pages)

    path = report.file_url
    if path and os.path.exists(path):
        pages = extract_pages(path, report.file_type)
        await _backfill(db, report, pages)
        return pages

    # Neither a stored copy nor a readable file. For a row created before
    # this change on an ephemeral host, this is the expected end state, so
    # the message says what to do rather than just reporting a failure.
    raise ExtractionFailed(
        "This report has no stored text and its uploaded file is no longer "
        "available. It was uploaded before extraction was made durable, or "
        "on an instance whose local disk has since been recycled. "
        "Re-upload the file to process it."
    )


async def _backfill(db, report, pages: List[Page]) -> None:
    """Store pages on an older row. Never raises."""
    try:
        report.pages = pages
        report.page_count = len(pages)
        report.extracted_at = datetime.utcnow()
        await db.commit()
        logger.info("Backfilled extracted pages for report %s", report.id)
    except Exception as exc:
        logger.warning("Could not backfill pages for report %s: %s",
                       report.id, exc)
        try:
            await db.rollback()
        except Exception:
            pass
