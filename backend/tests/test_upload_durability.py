"""A report must stay processable after the machine that received it is gone.

The bug these pin shut: uploading wrote the file to local disk and stored
the path, and processing re-read that path in a *separate* request. On
Cloud Run or Render the two can run on different instances, or on the same
one after a scale-to-zero restart, so the file is not there and a report
that uploaded cleanly fails to process. Nothing in the old tests could
catch it, because on one machine with one process the file is always there.

So the tests that matter here are the ones that never let the file exist at
processing time:

  * TestProcessingDoesNotTouchTheDisk - the stored text is used and the
    filesystem is not consulted at all;
  * TestWhenTheFileIsGone - the ephemeral case end to end, which is a
    clear 422 rather than a 500;
  * TestTheFileIsNotKept - the upload leaves nothing behind, because the
    free tier has no durable disk to leave it on.
"""
import io
import os
import uuid
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.api.deps import get_current_user
from app.db.session import get_db
from app.main import app
from app.services.extraction import (ExtractionFailed, extract_pages,
                                     page_text, pages_for_report)
from tests.conftest import make_mock_db

PAGES = [{"page": 1, "text": "Glucose 260 mg/dL"},
         {"page": 2, "text": "Hemoglobin 13 g/dL"}]


def report(**overrides):
    row = SimpleNamespace(
        id=uuid.uuid4(), user_id=uuid.uuid4(), file_url=None,
        file_type="pdf", pages=None, page_count=None, extracted_at=None,
    )
    for k, v in overrides.items():
        setattr(row, k, v)
    return row


# ── turning a file into pages ───────────────────────────────────────────

class TestExtractPages:
    def test_pages_come_back_for_a_readable_file(self):
        with patch("app.agents.extractor.extract_report_pages",
                   return_value=PAGES):
            assert extract_pages("any.pdf", "pdf") == PAGES

    def test_an_extractor_error_becomes_a_named_failure(self):
        with patch("app.agents.extractor.extract_report_pages",
                   side_effect=RuntimeError("corrupt xref table")):
            with pytest.raises(ExtractionFailed) as err:
                extract_pages("any.pdf", "pdf")
        assert "corrupt xref" in str(err.value)

    def test_no_pages_is_a_failure_not_an_empty_document(self):
        """An empty list would otherwise read as a valid empty report and
        produce a row nothing can answer questions about."""
        with patch("app.agents.extractor.extract_report_pages",
                   return_value=[]):
            with pytest.raises(ExtractionFailed):
                extract_pages("any.pdf", "pdf")

    def test_pages_of_only_whitespace_count_as_no_text(self):
        """The subtle one: a scan with no OCR yields pages that exist and
        say nothing, which is not the same as a document."""
        with patch("app.agents.extractor.extract_report_pages",
                   return_value=[{"page": 1, "text": "   \n  "}]):
            with pytest.raises(ExtractionFailed) as err:
                extract_pages("scan.png", "image")
        assert "ocr" in str(err.value).lower()

    def test_one_page_with_text_among_blanks_is_enough(self):
        pages = [{"page": 1, "text": "  "}, {"page": 2, "text": "Glucose 260"}]
        with patch("app.agents.extractor.extract_report_pages",
                   return_value=pages):
            assert extract_pages("any.pdf", "pdf") == pages

    def test_page_text_joins_in_order(self):
        assert page_text(PAGES) == "Glucose 260 mg/dL\nHemoglobin 13 g/dL"


# ── reading a report's text ─────────────────────────────────────────────

@pytest.mark.asyncio
class TestProcessingDoesNotTouchTheDisk:
    async def test_stored_pages_are_used_without_any_file_access(self):
        row = report(pages=PAGES, page_count=2, extracted_at=datetime.utcnow())
        db = make_mock_db()

        with patch("os.path.exists",
                   side_effect=AssertionError("the filesystem was consulted")):
            assert await pages_for_report(db, row) == PAGES

    async def test_stored_pages_win_even_when_a_file_is_still_there(self):
        """A legacy row that has since been backfilled must not re-extract:
        the stored copy is the source of truth."""
        row = report(pages=PAGES, file_url="/tmp/still-here.pdf")
        db = make_mock_db()

        with patch("app.agents.extractor.extract_report_pages") as extractor:
            assert await pages_for_report(db, row) == PAGES
        assert extractor.call_count == 0


@pytest.mark.asyncio
class TestLegacyRowsAreBackfilled:
    async def test_an_old_row_with_its_file_is_extracted_and_stored(self, tmp_path):
        path = tmp_path / "old.pdf"
        path.write_bytes(b"%PDF-1.4 whatever")
        row = report(file_url=str(path))
        db = make_mock_db()

        with patch("app.agents.extractor.extract_report_pages",
                   return_value=PAGES):
            assert await pages_for_report(db, row) == PAGES

        assert row.pages == PAGES, "the row should keep the text it just read"
        assert row.page_count == 2
        assert row.extracted_at is not None
        assert db.commit.await_count == 1

    async def test_a_failed_backfill_still_returns_the_text(self, tmp_path):
        """Persisting is a convenience. Failing to persist must not fail the
        request that only wanted to read."""
        path = tmp_path / "old.pdf"
        path.write_bytes(b"%PDF-1.4 whatever")
        row = report(file_url=str(path))
        db = make_mock_db()
        db.commit = AsyncMock(side_effect=RuntimeError("connection lost"))
        db.rollback = AsyncMock()

        with patch("app.agents.extractor.extract_report_pages",
                   return_value=PAGES):
            assert await pages_for_report(db, row) == PAGES
        assert db.rollback.await_count == 1


@pytest.mark.asyncio
class TestWhenTheFileIsGone:
    async def test_a_row_with_neither_text_nor_file_explains_itself(self):
        """Exactly the ephemeral-host case: the path was written by another
        instance and means nothing here."""
        row = report(file_url="/app/uploads/written-on-another-instance.pdf")
        with pytest.raises(ExtractionFailed) as err:
            await pages_for_report(make_mock_db(), row)

        message = str(err.value)
        assert "no longer available" in message
        assert "Re-upload" in message, "the user needs to know what to do"

    async def test_a_row_with_no_path_at_all_explains_itself(self):
        with pytest.raises(ExtractionFailed):
            await pages_for_report(make_mock_db(), report(file_url=None))


# ── the upload request ──────────────────────────────────────────────────

@pytest.mark.asyncio
class TestTheUploadStoresTextAndKeepsNothing:
    @pytest.fixture
    def authed(self, mock_user, tmp_path, monkeypatch):
        monkeypatch.setattr("app.core.config.settings.UPLOAD_DIR", str(tmp_path))
        app.dependency_overrides[get_current_user] = lambda: mock_user

        db = make_mock_db()

        async def refresh(obj):
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()
            if getattr(obj, "uploaded_at", None) is None:
                obj.uploaded_at = datetime.utcnow()
        db.refresh = AsyncMock(side_effect=refresh)
        app.dependency_overrides[get_db] = lambda: db

        yield db, tmp_path
        app.dependency_overrides.clear()

    async def _upload(self, client):
        return await client.post(
            "/api/v1/reports/upload",
            files={"file": ("report.pdf", io.BytesIO(b"%PDF-1.4 x" * 4),
                            "application/pdf")},
        )

    async def test_a_good_upload_stores_pages_and_no_path(
            self, async_client, authed):
        db, tmp_path = authed
        with patch("app.api.endpoints.reports.extract_pages",
                   return_value=PAGES):
            response = await self._upload(async_client)

        assert response.status_code == 201
        body = response.json()
        assert body["file_url"] is None
        assert body["page_count"] == 2
        assert body["extracted_at"] is not None

        stored = db.add.call_args.args[0]
        assert stored.pages == PAGES

    async def test_the_uploaded_bytes_are_deleted(self, async_client, authed):
        _db, tmp_path = authed
        with patch("app.api.endpoints.reports.extract_pages",
                   return_value=PAGES):
            await self._upload(async_client)

        assert list(tmp_path.iterdir()) == [], (
            "the free tier has no durable disk; the text is the artifact")

    async def test_an_unreadable_file_is_rejected_at_upload(
            self, async_client, authed):
        """Better here than three requests later, on a report the user
        believes arrived."""
        db, tmp_path = authed
        with patch("app.api.endpoints.reports.extract_pages",
                   side_effect=ExtractionFailed("no text layer")):
            response = await self._upload(async_client)

        assert response.status_code == 422
        assert "no text layer" in response.json()["detail"]

    async def test_a_rejected_upload_stores_nothing_and_leaves_nothing(
            self, async_client, authed):
        db, tmp_path = authed
        with patch("app.api.endpoints.reports.extract_pages",
                   side_effect=ExtractionFailed("no text layer")):
            await self._upload(async_client)

        assert db.add.call_count == 0, "no row for a report that cannot be read"
        assert list(tmp_path.iterdir()) == []


# ── the endpoint that used to 500 ───────────────────────────────────────

@pytest.mark.asyncio
class TestProcessReportOnAnEphemeralHost:
    @pytest.fixture
    def authed(self, mock_user):
        app.dependency_overrides[get_current_user] = lambda: mock_user
        yield
        app.dependency_overrides.clear()

    async def test_a_missing_file_is_422_with_advice_not_500(
            self, async_client, authed, mock_user):
        """The old behaviour was `500 Extraction core failed`, which reads
        as a server fault and invites an endless retry."""
        row = report(user_id=mock_user.id, file_url="/gone/elsewhere.pdf")
        db = make_mock_db(first_result=row)
        app.dependency_overrides[get_db] = lambda: db

        response = await async_client.post(
            "/api/v1/ai/process-report",
            json={"report_id": str(row.id)})

        assert response.status_code == 422
        assert "Re-upload" in response.json()["detail"]
