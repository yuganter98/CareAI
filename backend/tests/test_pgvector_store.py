"""Tests for the pgvector retrieval backend.

Most of these run with no database. What they are really guarding is that
the migration is a *no-op in behaviour*: the same chunks, in the same order,
with the same scores, whichever backend is configured. Three groups carry
most of that weight:

  * TestTheSwitch - that the default is still faiss, so a fresh clone and
    the CI retrieval gate keep working with no Postgres at all.
  * TestTheQueryShape - that ownership is a WHERE clause applied before the
    LIMIT, which is the thing the FAISS path could not do, and that an empty
    ownership set never reaches the database.
  * TestScoresMatchFaiss - that the score conversion accounts for FAISS
    returning *squared* L2 while pgvector's <-> returns the distance.

The live round-trip at the bottom runs only when a pgvector database is
configured, and skips otherwise.
"""
import math
import os
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.agents import pgvector_store
from app.agents.rag_pipeline import _similarity, rank_bm25


# ── helpers ─────────────────────────────────────────────────────────────

class FakeCursor:
    def __init__(self, rows=(), rowcount=0):
        self._rows = list(rows)
        self.rowcount = rowcount

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def executemany(self, sql, params):
        self.executed_many = (sql, list(params))


class FakeConnection:
    """Captures the SQL the store issues, so a test can assert on its shape."""

    def __init__(self, rows=()):
        self.rows = list(rows)
        self.statements = []

    def execute(self, sql, params=None):
        self.statements.append((" ".join(str(sql).split()), params))
        return FakeCursor(self.rows, rowcount=len(self.rows))

    def cursor(self):
        return FakeCursor()

    def transaction(self):
        return MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: False)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def pool_returning(connection):
    pool = MagicMock()
    pool.connection.return_value = connection
    return pool


@pytest.fixture
def no_pool():
    """Make sure no test leaves a real pool behind."""
    yield
    pgvector_store.reset_pool()


# ── the switch ──────────────────────────────────────────────────────────

class TestTheSwitch:
    def test_the_default_backend_is_faiss(self):
        """A fresh clone and the CI retrieval gate have no database. If this
        ever defaults to pgvector, the blocking gate breaks."""
        from app.core.config import Settings
        assert Settings.model_fields["VECTOR_BACKEND"].default == "faiss"

    def test_the_switch_is_read_per_call_not_at_import(self, monkeypatch):
        from app.agents import rag_pipeline
        from app.core.config import settings

        monkeypatch.setattr(settings, "VECTOR_BACKEND", "faiss")
        assert rag_pipeline._use_pgvector() is False
        monkeypatch.setattr(settings, "VECTOR_BACKEND", "pgvector")
        assert rag_pipeline._use_pgvector() is True

    @pytest.mark.parametrize("value,expected", [
        ("pgvector", True), ("PGVECTOR", True), ("PgVector", True),
        ("faiss", False), ("", False), ("postgres", False),
    ])
    def test_the_switch_is_case_insensitive_and_strict(
            self, monkeypatch, value, expected):
        from app.agents import rag_pipeline
        from app.core.config import settings
        monkeypatch.setattr(settings, "VECTOR_BACKEND", value)
        assert rag_pipeline._use_pgvector() is expected

    def test_search_delegates_when_pgvector_is_on(self, monkeypatch):
        from app.agents import rag_pipeline
        from app.core.config import settings
        monkeypatch.setattr(settings, "VECTOR_BACKEND", "pgvector")

        with patch.object(pgvector_store, "search_similar_chunks",
                          return_value=[{"chunk": "x"}]) as delegate, \
             patch.object(rag_pipeline, "init_faiss_index") as faiss_index:
            out = rag_pipeline.search_similar_chunks("glucose", top_k=5,
                                                     filter_report_ids=["r1"])

        assert out == [{"chunk": "x"}]
        assert delegate.call_count == 1
        assert faiss_index.call_count == 0, "the FAISS index must not be touched"

    def test_bm25_delegates_when_pgvector_is_on(self, monkeypatch):
        from app.agents import rag_pipeline
        from app.core.config import settings
        monkeypatch.setattr(settings, "VECTOR_BACKEND", "pgvector")

        with patch.object(pgvector_store, "bm25_search",
                          return_value=[{"chunk": "y"}]) as delegate, \
             patch.object(rag_pipeline, "load_metadata") as local_file:
            out = rag_pipeline.bm25_search("glucose", filter_report_ids=["r1"])

        assert out == [{"chunk": "y"}]
        assert delegate.call_count == 1
        assert local_file.call_count == 0, "the local metadata file must not be read"

    def test_delete_delegates_when_pgvector_is_on(self, monkeypatch):
        from app.agents import rag_pipeline
        from app.core.config import settings
        monkeypatch.setattr(settings, "VECTOR_BACKEND", "pgvector")

        with patch.object(pgvector_store, "delete_report_vectors",
                          return_value=3) as delegate:
            assert rag_pipeline.delete_report_vectors("r1") == 3
        assert delegate.call_count == 1

    def test_nothing_delegates_when_the_backend_is_faiss(self, monkeypatch):
        from app.agents import rag_pipeline
        from app.core.config import settings
        monkeypatch.setattr(settings, "VECTOR_BACKEND", "faiss")

        with patch.object(pgvector_store, "search_similar_chunks") as delegate:
            rag_pipeline.search_similar_chunks("glucose", filter_report_ids=[])
        assert delegate.call_count == 0


# ── the DSN ─────────────────────────────────────────────────────────────

class TestTheDsn:
    def test_an_asyncpg_url_becomes_a_psycopg_one(self, monkeypatch):
        from app.core.config import settings
        monkeypatch.setattr(settings, "PGVECTOR_DSN", "")
        monkeypatch.setattr(
            settings, "DATABASE_URL",
            "postgresql+asyncpg://u:p@host:5432/db")
        assert pgvector_store.dsn() == "postgresql://u:p@host:5432/db"

    def test_a_psycopg_url_is_also_normalised(self, monkeypatch):
        from app.core.config import settings
        monkeypatch.setattr(settings, "PGVECTOR_DSN", "")
        monkeypatch.setattr(
            settings, "DATABASE_URL",
            "postgresql+psycopg://u:p@host:5432/db")
        assert pgvector_store.dsn() == "postgresql://u:p@host:5432/db"

    def test_an_explicit_dsn_wins(self, monkeypatch):
        from app.core.config import settings
        monkeypatch.setattr(settings, "PGVECTOR_DSN",
                            "postgresql://elsewhere/db")
        monkeypatch.setattr(settings, "DATABASE_URL",
                            "postgresql+asyncpg://u:p@host:5432/db")
        assert pgvector_store.dsn() == "postgresql://elsewhere/db"


# ── vector encoding ─────────────────────────────────────────────────────

class TestVectorEncoding:
    def test_a_vector_is_rendered_in_pgvector_text_form(self):
        assert pgvector_store._as_vector([1.0, 2.5, -3.0]) == "[1.0,2.5,-3.0]"

    def test_numpy_floats_survive(self):
        np = pytest.importorskip("numpy")
        out = pgvector_store._as_vector(np.array([0.1, 0.2], dtype="float32"))
        assert out.startswith("[") and out.endswith("]")
        assert len(out.split(",")) == 2

    def test_the_rendered_vector_round_trips_to_the_same_floats(self):
        import json
        values = [0.123456789, -0.987654321, 1e-8]
        assert json.loads(pgvector_store._as_vector(values)) == values


# ── the query shape ─────────────────────────────────────────────────────

class TestTheQueryShape:
    def test_ownership_is_a_where_clause_before_the_limit(self, no_pool):
        conn = FakeConnection(rows=[])
        with patch.object(pgvector_store, "get_pool",
                          return_value=pool_returning(conn)):
            pgvector_store.search_similar_chunks(
                "glucose", top_k=5, allowed={"r1", "r2"},
                query_embedding=[0.0] * 384)

        sql, params = conn.statements[0]
        assert "WHERE report_id = ANY(" in sql
        assert sql.index("WHERE") < sql.index("ORDER BY") < sql.index("LIMIT")
        assert 5 in params

    def test_there_is_no_over_fetch(self, no_pool):
        """The FAISS path fetched max(top_k*20, 128) and widened. Here the
        filter is inside the scan, so the LIMIT is exactly top_k."""
        conn = FakeConnection(rows=[])
        with patch.object(pgvector_store, "get_pool",
                          return_value=pool_returning(conn)):
            pgvector_store.search_similar_chunks(
                "glucose", top_k=3, allowed={"r1"},
                query_embedding=[0.0] * 384)

        _sql, params = conn.statements[0]
        assert params[-1] == 3
        assert len(conn.statements) == 1, "one scan, no widening loop"

    def test_no_vector_index_is_created(self, no_pool):
        """IndexFlatL2 is exact, so pgvector must stay exact for the numbers
        to be comparable. An HNSW index would be approximate."""
        conn = FakeConnection(rows=[])
        with patch.object(pgvector_store, "get_pool",
                          return_value=pool_returning(conn)):
            pgvector_store.ensure_schema()

        created = " ".join(sql for sql, _ in conn.statements).lower()
        assert "hnsw" not in created
        assert "ivfflat" not in created
        assert "create index" in created, "the report_id index should exist"
        assert "report_id" in created

    def test_the_schema_is_only_created_once_per_process(self, no_pool):
        """Indexing calls embed_and_store per report. Without this guard
        that is a CREATE EXTENSION round trip per report - 800-odd network
        hops to a managed Postgres for no reason."""
        conn = FakeConnection(rows=[])
        with patch.object(pgvector_store, "get_pool",
                          return_value=pool_returning(conn)):
            pgvector_store.ensure_schema()
            first = len(conn.statements)
            pgvector_store.ensure_schema()
            pgvector_store.ensure_schema()
            assert len(conn.statements) == first, "schema re-created needlessly"

            pgvector_store.ensure_schema(force=True)
            assert len(conn.statements) > first, "force should still work"

    def test_an_empty_ownership_set_never_reaches_the_database(self, no_pool):
        """An explicit empty set means "this user owns nothing", which must
        return nothing rather than searching everyone's reports."""
        with patch.object(pgvector_store, "get_pool") as pool:
            assert pgvector_store.search_similar_chunks(
                "glucose", allowed=set()) == []
            assert pgvector_store.bm25_search("glucose", allowed=set()) == []
        assert pool.call_count == 0

    def test_no_filter_means_no_where_clause(self, no_pool):
        conn = FakeConnection(rows=[])
        with patch.object(pgvector_store, "get_pool",
                          return_value=pool_returning(conn)):
            pgvector_store.search_similar_chunks(
                "glucose", allowed=None, query_embedding=[0.0] * 384)
        sql, _ = conn.statements[0]
        assert "WHERE" not in sql

    def test_storing_replaces_a_reports_previous_chunks(self, no_pool):
        conn = FakeConnection()
        rows = [{"chunk_id": "r1:1:0", "report_id": "r1", "page": 1, "chunk": "a"}]
        with patch.object(pgvector_store, "get_pool",
                          return_value=pool_returning(conn)):
            pgvector_store.store_chunks(rows, [[0.0] * 384])

        deletes = [s for s, _ in conn.statements if s.startswith("DELETE")]
        assert len(deletes) == 1, "re-processing must replace, not duplicate"
        assert "report_id = %s" in deletes[0]


# ── score parity with FAISS ─────────────────────────────────────────────

class TestScoresMatchFaiss:
    def test_the_distance_is_squared_before_conversion(self, no_pool):
        """faiss.IndexFlatL2 returns squared L2; pgvector's <-> returns the
        distance. Verified against faiss directly, not assumed - so a plain
        1/(1+d) here would silently change every score the API returns."""
        conn = FakeConnection(rows=[("c1", "r1", 1, "text", 5.0)])
        with patch.object(pgvector_store, "get_pool",
                          return_value=pool_returning(conn)):
            hits = pgvector_store.search_similar_chunks(
                "glucose", allowed={"r1"}, query_embedding=[0.0] * 384)

        # FAISS would have reported 25.0 for the same pair of points.
        assert hits[0]["score"] == pytest.approx(_similarity(25.0))
        assert hits[0]["score"] != pytest.approx(_similarity(5.0))

    def test_a_zero_distance_scores_one(self, no_pool):
        conn = FakeConnection(rows=[("c1", "r1", 1, "text", 0.0)])
        with patch.object(pgvector_store, "get_pool",
                          return_value=pool_returning(conn)):
            hits = pgvector_store.search_similar_chunks(
                "q", allowed={"r1"}, query_embedding=[0.0] * 384)
        assert hits[0]["score"] == pytest.approx(1.0)

    def test_scores_fall_as_distance_grows(self, no_pool):
        conn = FakeConnection(rows=[
            ("a", "r1", 1, "near", 1.0),
            ("b", "r1", 1, "far", 4.0),
        ])
        with patch.object(pgvector_store, "get_pool",
                          return_value=pool_returning(conn)):
            hits = pgvector_store.search_similar_chunks(
                "q", allowed={"r1"}, query_embedding=[0.0] * 384)
        assert hits[0]["score"] > hits[1]["score"]

    def test_the_hit_shape_matches_what_callers_expect(self, no_pool):
        conn = FakeConnection(rows=[("r1:2:0", "r1", 2, "Glucose 260", 1.0)])
        with patch.object(pgvector_store, "get_pool",
                          return_value=pool_returning(conn)):
            hit = pgvector_store.search_similar_chunks(
                "q", allowed={"r1"}, query_embedding=[0.0] * 384)[0]

        # The MCP tool, the copilot and the eval all read these four keys.
        assert set(hit) == {"chunk_id", "report_id", "page", "chunk", "score"}
        assert hit["chunk"] == "Glucose 260"
        assert hit["page"] == 2


# ── BM25 parity ─────────────────────────────────────────────────────────

class TestBm25IsTheSameRanking:
    CORPUS = [
        {"chunk_id": "a", "report_id": "r1", "page": 1,
         "chunk": "glucose 260 mg/dL fasting"},
        {"chunk_id": "b", "report_id": "r1", "page": 2,
         "chunk": "hemoglobin 13.1 g/dL"},
        {"chunk_id": "c", "report_id": "r1", "page": 3,
         "chunk": "glucose 88 mg/dL random"},
    ]

    def test_the_store_ranks_with_rag_pipelines_own_function(self, no_pool):
        """Not a reimplementation: the same callable. If this is ever
        replaced by ts_rank the measured bm25 and hybrid numbers move."""
        rows = [(c["chunk_id"], c["report_id"], c["page"], c["chunk"])
                for c in self.CORPUS]
        conn = FakeConnection(rows=rows)

        with patch.object(pgvector_store, "get_pool",
                          return_value=pool_returning(conn)):
            from_store = pgvector_store.bm25_search(
                "glucose", top_k=5, allowed={"r1"})

        direct = rank_bm25(self.CORPUS, "glucose", top_k=5)
        assert [h["chunk_id"] for h in from_store] == [h["chunk_id"] for h in direct]
        assert [h["score"] for h in from_store] == [h["score"] for h in direct]

    def test_statistics_are_candidate_local_which_is_why_this_works(self):
        """BM25 here was always scored over the candidate set, never the
        global corpus. That is precisely what makes swapping the storage
        underneath neutral - so it is worth a test of its own."""
        one_patient = rank_bm25(self.CORPUS, "glucose", top_k=5)
        with_a_stranger = rank_bm25(
            self.CORPUS + [{"chunk_id": "z", "report_id": "r9", "page": 1,
                            "chunk": "glucose glucose glucose"}],
            "glucose", top_k=5)
        # Adding another patient's chunk changes the idf, so the scores for
        # the same documents differ. The storage layer is what must keep
        # strangers out of the candidate set.
        assert one_patient[0]["score"] != with_a_stranger[0]["score"]

    def test_an_empty_corpus_ranks_to_nothing(self):
        assert rank_bm25([], "glucose") == []

    def test_a_query_of_only_punctuation_ranks_to_nothing(self):
        assert rank_bm25(self.CORPUS, "???") == []


# ── a real database, when one is configured ─────────────────────────────

LIVE_DSN = os.environ.get("CAREAI_TEST_PGVECTOR_DSN", "")


@pytest.mark.skipif(not LIVE_DSN,
                    reason="set CAREAI_TEST_PGVECTOR_DSN to a pgvector database")
class TestAgainstARealDatabase:
    """The round trip, against an actual Postgres with the extension.

    Skipped by default so the suite stays runnable with no database, which
    is also how CI runs it. This is the part that proves the SQL is valid
    rather than merely well-shaped.
    """

    @pytest.fixture(autouse=True)
    def schema(self, monkeypatch):
        from app.core.config import settings
        monkeypatch.setattr(settings, "PGVECTOR_DSN", LIVE_DSN)
        pgvector_store.reset_pool()
        pgvector_store.ensure_schema()
        yield
        pgvector_store.reset_pool()

    def test_store_search_and_delete(self):
        report = f"test-{uuid.uuid4()}"
        rows = [
            {"chunk_id": f"{report}:1:0", "report_id": report, "page": 1,
             "chunk": "glucose 260 mg/dL"},
            {"chunk_id": f"{report}:2:0", "report_id": report, "page": 2,
             "chunk": "hemoglobin 13 g/dL"},
        ]
        near = [1.0] + [0.0] * 383
        far = [0.0, 1.0] + [0.0] * 382

        assert pgvector_store.store_chunks(rows, [near, far]) == 2
        assert pgvector_store.count_chunks(report) == 2

        hits = pgvector_store.search_similar_chunks(
            "anything", top_k=2, allowed={report}, query_embedding=near)
        assert [h["page"] for h in hits] == [1, 2], "nearest first"
        assert hits[0]["score"] == pytest.approx(1.0), "exact match scores 1"

        lexical = pgvector_store.bm25_search("hemoglobin", allowed={report})
        assert lexical and lexical[0]["page"] == 2

        assert pgvector_store.delete_report_vectors(report) == 2
        assert pgvector_store.count_chunks(report) == 0

    def test_another_patients_chunks_are_never_returned(self):
        mine, theirs = f"mine-{uuid.uuid4()}", f"theirs-{uuid.uuid4()}"
        vector = [1.0] + [0.0] * 383
        pgvector_store.store_chunks(
            [{"chunk_id": f"{mine}:1:0", "report_id": mine, "page": 1,
              "chunk": "my glucose result"}], [vector])
        pgvector_store.store_chunks(
            [{"chunk_id": f"{theirs}:1:0", "report_id": theirs, "page": 1,
              "chunk": "their glucose result"}], [vector])
        try:
            hits = pgvector_store.search_similar_chunks(
                "glucose", top_k=10, allowed={mine}, query_embedding=vector)
            assert [h["report_id"] for h in hits] == [mine]

            lexical = pgvector_store.bm25_search(
                "glucose", top_k=10, allowed={mine})
            assert [h["report_id"] for h in lexical] == [mine]
        finally:
            pgvector_store.delete_report_vectors(mine)
            pgvector_store.delete_report_vectors(theirs)

    def test_restoring_a_report_replaces_rather_than_duplicates(self):
        report = f"test-{uuid.uuid4()}"
        row = [{"chunk_id": f"{report}:1:0", "report_id": report, "page": 1,
                "chunk": "first"}]
        try:
            pgvector_store.store_chunks(row, [[1.0] + [0.0] * 383])
            pgvector_store.store_chunks(row, [[1.0] + [0.0] * 383])
            assert pgvector_store.count_chunks(report) == 1
        finally:
            pgvector_store.delete_report_vectors(report)
