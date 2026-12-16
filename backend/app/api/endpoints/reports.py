import logging
from datetime import datetime

from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, status, Request
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from typing import Any, List, Optional
import uuid

from app.api.deps import get_current_user
from app.db.session import get_db
from app.core.config import settings
from app.core.rate_limit import limiter
from app.services.extraction import ExtractionFailed, extract_pages
from app.db.models import User, Report
from app.schemas.report import ReportResponse
from app.services.upload import detect_file_type, remove_stored_file, save_upload_file

logger = logging.getLogger(__name__)

router = APIRouter()

# Uploads cost disk, extraction and eventually LLM calls, so this is the
# cheapest place to stop one account spending the whole budget.
@router.post("/upload", response_model=ReportResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit(settings.RATE_LIMIT_UPLOAD)
async def upload_report(
    request: Request,
    file: UploadFile = File(...),
    # Kept for backwards compatibility with older clients; the server now
    # derives the type from the validated file extension instead of trusting it.
    file_type: Optional[str] = Form(default=None),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user)
) -> Any:
    _, detected_type = detect_file_type(file.filename)

    # Validate + save physical file to disk. The digest comes from the same
    # streaming pass, so this costs no extra read.
    file_path, content_hash = await save_upload_file(file)

    # Re-uploading a file the user already has returns the existing report
    # rather than paying for extraction, metric extraction and analysis again.
    # The bytes just written are discarded; the stored copy is already there.
    existing = await db.execute(
        select(Report).where(
            Report.user_id == current_user.id,
            Report.content_sha256 == content_hash,
        )
    )
    duplicate = existing.scalars().first()
    if duplicate is not None:
        remove_stored_file(file_path)
        logger.info("Duplicate upload by user %s; returning report %s",
                    current_user.id, duplicate.id)
        return duplicate

    # Extract now, while the file is certainly here.
    #
    # It used to be extracted later, by /ai/process-report, which re-read
    # this path in a separate request. On an ephemeral, multi-instance host
    # that request can land somewhere the file never existed, so a report
    # that uploaded cleanly fails to process with nothing to point at. The
    # text is the durable artifact; the file is scratch space.
    try:
        pages = extract_pages(file_path, detected_type)
    except ExtractionFailed as exc:
        remove_stored_file(file_path)
        # 422, not 500: the request was well-formed and the file was
        # accepted, it just holds nothing we can read. The user can act on
        # that - 500 invites them to retry the same file forever.
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Could not read this report: {exc}",
        )

    # Save record metadata to PostgreSQL database
    report = Report(
        user_id=current_user.id,
        # No path: the bytes are deleted below, and a path to a file that is
        # not there is worse than nothing - it is what made the old failure
        # look like a disk problem instead of a design one.
        file_url=None,
        file_type=detected_type,
        content_sha256=content_hash,
        pages=pages,
        page_count=len(pages),
        extracted_at=datetime.utcnow(),
    )
    db.add(report)
    try:
        await db.commit()
    except IntegrityError:
        # Two uploads of the same file racing each other: the unique
        # constraint is the real guard, since the SELECT above can run before
        # the other request commits. Fall back to the row that won.
        await db.rollback()
        remove_stored_file(file_path)
        existing = await db.execute(
            select(Report).where(
                Report.user_id == current_user.id,
                Report.content_sha256 == content_hash,
            )
        )
        duplicate = existing.scalars().first()
        if duplicate is None:
            raise
        return duplicate
    await db.refresh(report)

    # The text is committed, so the bytes have no further use. Deleting
    # them is also the storage plan: the free tier has no durable disk, and
    # keeping originals would need object storage that nothing here needs.
    remove_stored_file(file_path)

    return report

@router.get("/my-reports", response_model=List[ReportResponse])
async def get_my_reports(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user)
) -> Any:
    result = await db.execute(select(Report).where(Report.user_id == current_user.id))
    reports = result.scalars().all()
    # Ensure it returns as a proper list mapping to schemas
    return list(reports)

@router.get("/compare/{report_id}")
async def compare_report(
    report_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user)
) -> Any:
    from app.analytics.comparison_engine import compare_report_metrics
    try:
        comparisons = await compare_report_metrics(db, report_id, str(current_user.id))
        return comparisons
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Comparison engine failed: {e}")

@router.delete("/{report_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_report(
    report_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user)
) -> None:
    try:
        report_uuid = uuid.UUID(report_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid report ID format.")
    
    result = await db.execute(
        select(Report).where(Report.id == report_uuid, Report.user_id == current_user.id)
    )
    report = result.scalars().first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found or access denied.")
    
    file_path = report.file_url
    await db.delete(report)
    await db.commit()

    # Clean up artefacts outside the database so deleted reports don't
    # linger on disk or keep surfacing in RAG / Copilot answers.
    remove_stored_file(file_path)
    try:
        from app.agents.rag_pipeline import delete_report_vectors
        delete_report_vectors(str(report_uuid))
    except Exception as e:
        print(f"Warning: could not remove FAISS vectors for report {report_uuid}: {e}")
