"""
extract_metrics() was split out of extract_and_store_metrics() so the eval
harness can score the real prompt without a database. These cover the split:
parsing behaviour, and that the storing path still stores.
"""
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.analytics import metrics_extractor as me


def _llm_returning(content: str):
    """A stand-in chat completion that replies with `content`."""
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=response)
    return client


class TestExtractMetrics:

    async def test_parses_a_clean_json_reply(self):
        reply = '{"metrics": [{"name": "Glucose", "value": 212, "unit": "mg/dL"}]}'
        with patch.object(me, "openai_client", _llm_returning(reply)):
            out = await me.extract_metrics("Glucose 212 mg/dL")
        assert out == [{"name": "glucose", "value": 212.0, "unit": "mg/dL"}]

    async def test_tolerates_prose_around_the_json(self):
        reply = 'Sure!\n```json\n{"metrics": [{"name": "hemoglobin", "value": "11.2", "unit": "g/dL"}]}\n```'
        with patch.object(me, "openai_client", _llm_returning(reply)):
            out = await me.extract_metrics("...")
        assert out == [{"name": "hemoglobin", "value": 11.2, "unit": "g/dL"}]

    async def test_drops_entries_whose_value_is_not_a_number(self):
        reply = ('{"metrics": [{"name": "glucose", "value": "not measured", "unit": "mg/dL"},'
                 ' {"name": "creatinine", "value": 1.1, "unit": "mg/dL"}]}')
        with patch.object(me, "openai_client", _llm_returning(reply)):
            out = await me.extract_metrics("...")
        assert [m["name"] for m in out] == ["creatinine"]

    async def test_malformed_json_returns_nothing_rather_than_raising(self):
        with patch.object(me, "openai_client", _llm_returning("the model rambled")):
            out = await me.extract_metrics("...")
        assert out == []

    async def test_no_llm_configured_returns_nothing(self):
        with patch.object(me, "openai_client", None):
            assert await me.extract_metrics("...") == []


REPORT_ID = "11111111-1111-1111-1111-111111111111"
USER_ID = "22222222-2222-2222-2222-222222222222"


def _db(report=None):
    """A session stand-in whose `get` returns `report`."""
    db = MagicMock()
    db.add = MagicMock()
    db.commit = AsyncMock()
    db.get = AsyncMock(return_value=report)
    return db


def _report(uploaded_at=datetime(2026, 12, 21, 8, 57)):
    return SimpleNamespace(uploaded_at=uploaded_at, report_date=None)


class TestExtractAndStore:

    async def test_stores_one_row_per_extracted_metric(self):
        db = _db(_report())
        extracted = [
            {"name": "glucose", "value": 212.0, "unit": "mg/dL"},
            {"name": "hemoglobin", "value": 11.2, "unit": "g/dL"},
        ]
        with patch.object(me, "extract_metrics_and_date",
                          AsyncMock(return_value=(extracted, None))):
            stored = await me.extract_and_store_metrics(
                db, REPORT_ID, USER_ID, "report text")

        assert len(stored) == 2
        assert db.add.call_count == 2
        db.commit.assert_awaited_once()
        assert {m.metric_name for m in stored} == {"glucose", "hemoglobin"}

    async def test_nothing_extracted_means_no_commit(self):
        db = _db(_report())
        with patch.object(me, "extract_metrics_and_date",
                          AsyncMock(return_value=([], None))):
            stored = await me.extract_and_store_metrics(
                db, REPORT_ID, USER_ID, "report text")

        assert stored == []
        db.commit.assert_not_awaited()


class TestTheDateOnTheDocumentWins:
    """The bug: every reading was stamped with the upload time, so a year of
    back-dated reports uploaded in one sitting drew a flat line."""

    async def test_readings_carry_the_collection_date_not_the_upload_time(self):
        collected = datetime(2022, 10, 4)
        db = _db(_report(uploaded_at=datetime(2026, 12, 21, 8, 57)))
        extracted = [{"name": "glucose", "value": 212.0, "unit": "mg/dL"}]
        with patch.object(me, "extract_metrics_and_date",
                          AsyncMock(return_value=(extracted, collected))):
            stored = await me.extract_and_store_metrics(
                db, REPORT_ID, USER_ID, "...")

        assert stored[0].recorded_at == collected

    async def test_the_date_is_written_back_to_the_report(self):
        collected = datetime(2022, 10, 4)
        report = _report()
        db = _db(report)
        with patch.object(me, "extract_metrics_and_date",
                          AsyncMock(return_value=([], collected))):
            await me.extract_and_store_metrics(db, REPORT_ID, USER_ID, "...")

        assert report.report_date == collected
        # No metrics, but the date is still worth persisting.
        db.commit.assert_awaited_once()

    async def test_no_date_found_falls_back_to_the_upload_time(self):
        uploaded = datetime(2026, 12, 21, 8, 57)
        db = _db(_report(uploaded_at=uploaded))
        extracted = [{"name": "glucose", "value": 212.0, "unit": "mg/dL"}]
        with patch.object(me, "extract_metrics_and_date",
                          AsyncMock(return_value=(extracted, None))):
            stored = await me.extract_and_store_metrics(
                db, REPORT_ID, USER_ID, "...")

        assert stored[0].recorded_at == uploaded

    async def test_every_reading_from_one_report_shares_a_timestamp(self):
        # Letting the column default fire would evaluate utcnow() per row and
        # spread one report's readings across the insert loop.
        db = _db(_report())
        extracted = [{"name": n, "value": 1.0, "unit": "x"}
                     for n in ("glucose", "hemoglobin", "creatinine")]
        with patch.object(me, "extract_metrics_and_date",
                          AsyncMock(return_value=(extracted, None))):
            stored = await me.extract_and_store_metrics(
                db, REPORT_ID, USER_ID, "...")

        assert len({m.recorded_at for m in stored}) == 1

    async def test_a_missing_report_row_still_stores_metrics(self):
        # db.get returning None must not take the extraction down with it.
        db = _db(None)
        extracted = [{"name": "glucose", "value": 212.0, "unit": "mg/dL"}]
        with patch.object(me, "extract_metrics_and_date",
                          AsyncMock(return_value=(extracted, None))):
            stored = await me.extract_and_store_metrics(
                db, REPORT_ID, USER_ID, "...")

        assert len(stored) == 1
        assert stored[0].recorded_at is not None

    async def test_out_of_order_upload_still_sorts_by_collection_date(self):
        # The scenario a patient actually hits: last year's report uploaded
        # after this year's. Ordering must follow the readings, not the files.
        older, newer = datetime(2022, 10, 4), datetime(2024, 3, 11)
        rows = []
        for collected in (newer, older):          # uploaded newest first
            db = _db(_report())
            with patch.object(me, "extract_metrics_and_date", AsyncMock(
                    return_value=([{"name": "glucose", "value": 1.0,
                                    "unit": "mg/dL"}], collected))):
                rows += await me.extract_and_store_metrics(
                    db, REPORT_ID, USER_ID, "...")

        assert [r.recorded_at for r in rows] == [newer, older]
        assert [r.recorded_at for r in sorted(rows, key=lambda r: r.recorded_at)] \
            == [older, newer]


class TestParseReportDate:

    def test_accepts_an_iso_date(self):
        assert me.parse_report_date("2022-10-04") == datetime(2022, 10, 4)
        assert me.parse_report_date("  2022-10-04  ") == datetime(2022, 10, 4)

    def test_rejects_ambiguous_and_unparseable_forms(self):
        # 04/10/2022 is two different days depending on the reader, and a
        # wrong date silently reorders a patient's history.
        for raw in ("04/10/2022", "Oct 4, 2022", "4th October", "", "   ",
                    "not a date", "2022-13-45"):
            assert me.parse_report_date(raw) is None

    def test_rejects_non_strings(self):
        for raw in (None, 20221004, {"date": "2022-10-04"}, ["2022-10-04"]):
            assert me.parse_report_date(raw) is None

    def test_rejects_a_future_date(self):
        ahead = (datetime.utcnow() + timedelta(days=30)).strftime("%Y-%m-%d")
        assert me.parse_report_date(ahead) is None

    def test_allows_today(self):
        today = datetime.utcnow().strftime("%Y-%m-%d")
        assert me.parse_report_date(today) is not None

    def test_rejects_an_implausible_year(self):
        assert me.parse_report_date("0202-10-04") is None


class TestDateExtraction:

    async def test_reads_collected_on_from_the_reply(self):
        reply = ('{"metrics": [{"name": "glucose", "value": 212, "unit": "mg/dL"}],'
                 ' "collected_on": "2022-10-04"}')
        with patch.object(me, "openai_client", _llm_returning(reply)):
            metrics, date = await me.extract_metrics_and_date("...")
        assert metrics[0]["name"] == "glucose"
        assert date == datetime(2022, 10, 4)

    async def test_a_null_date_is_not_an_error(self):
        reply = '{"metrics": [], "collected_on": null}'
        with patch.object(me, "openai_client", _llm_returning(reply)):
            metrics, date = await me.extract_metrics_and_date("...")
        assert (metrics, date) == ([], None)

    async def test_a_reply_without_the_key_still_yields_metrics(self):
        # Older prompts, or a model that ignores the instruction.
        reply = '{"metrics": [{"name": "glucose", "value": 212, "unit": "mg/dL"}]}'
        with patch.object(me, "openai_client", _llm_returning(reply)):
            metrics, date = await me.extract_metrics_and_date("...")
        assert len(metrics) == 1 and date is None

    async def test_a_bad_date_does_not_cost_the_metrics(self):
        reply = ('{"metrics": [{"name": "glucose", "value": 212, "unit": "mg/dL"}],'
                 ' "collected_on": "sometime last autumn"}')
        with patch.object(me, "openai_client", _llm_returning(reply)):
            metrics, date = await me.extract_metrics_and_date("...")
        assert len(metrics) == 1 and date is None

    async def test_extract_metrics_keeps_its_list_only_contract(self):
        # The eval harness scores this signature; adding the date must not
        # change what it returns.
        reply = ('{"metrics": [{"name": "glucose", "value": 212, "unit": "mg/dL"}],'
                 ' "collected_on": "2022-10-04"}')
        with patch.object(me, "openai_client", _llm_returning(reply)):
            out = await me.extract_metrics("...")
        assert out == [{"name": "glucose", "value": 212.0, "unit": "mg/dL"}]
