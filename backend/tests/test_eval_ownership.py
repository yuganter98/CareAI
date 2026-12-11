"""The eval harness must not ask the search index who owns a report.

This is a regression test for a bug that produced a *whole table of zeros*
and looked like a broken vector store.

`_patient_report_ids` stands in for the app's ownership query. In the app
that is a `user_id` filter against Postgres; it has nothing to do with where
the vectors are kept. But the harness read it off `faiss_metadata.npy` -
correct only by accident, because FAISS happened to keep that file.

Under `VECTOR_BACKEND=pgvector` the file is empty. Every patient resolved to
zero reports, every filtered path was handed an explicit empty allow-list
(which correctly means "this user owns nothing"), and the retrieval table
read 0.0% across the board. The one path that does not filter,
`copilot_path_before`, scored its usual 1.2% - which is what showed the
store was fine and the harness was not.

A storage swap must not be able to change the answer to "whose report is
this?". These tests pin that.
"""
import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_harness():
    path = REPO_ROOT / "eval" / "run_eval.py"
    spec = importlib.util.spec_from_file_location("eval_run_eval_ownership", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


H = _load_harness()

CORPUS = [
    {"report_id": "SYN0001-R01", "patient_id": "SYN0001"},
    {"report_id": "SYN0001-R02", "patient_id": "SYN0001"},
    {"report_id": "SYN0002-R01", "patient_id": "SYN0002"},
]


@pytest.fixture(autouse=True)
def clean_corpus():
    H.set_corpus_report_ids([])
    yield
    H.set_corpus_report_ids([])


class TestOwnershipComesFromTheCorpus:

    def test_a_patients_reports_are_found_without_touching_the_index(self):
        H.set_corpus_report_ids(CORPUS)

        with patch("app.agents.rag_pipeline.load_metadata") as index_file:
            assert H._patient_report_ids("SYN0001") == [
                "SYN0001-R01", "SYN0001-R02"]
        assert index_file.call_count == 0, (
            "ownership must not be read from the search index")

    def test_an_empty_index_does_not_erase_ownership(self):
        """The exact failure: the backend keeps no local metadata file, so
        the index looks empty. Ownership must be unaffected."""
        H.set_corpus_report_ids(CORPUS)

        with patch("app.agents.rag_pipeline.load_metadata", return_value=[]):
            assert H._patient_report_ids("SYN0002") == ["SYN0002-R01"]

    def test_one_patient_never_sees_anothers_reports(self):
        H.set_corpus_report_ids(CORPUS)
        assert "SYN0002-R01" not in H._patient_report_ids("SYN0001")

    def test_an_unknown_patient_owns_nothing(self):
        H.set_corpus_report_ids(CORPUS)
        assert H._patient_report_ids("SYN9999") == []

    def test_it_falls_back_to_the_index_when_no_corpus_is_set(self):
        """Keeps the helpers usable when the module is driven directly,
        rather than silently returning nothing."""
        with patch("app.agents.rag_pipeline.load_metadata",
                   return_value=[{"report_id": "SYN0003-R01"}]):
            assert H._patient_report_ids("SYN0003") == ["SYN0003-R01"]

    def test_the_corpus_is_deduplicated_and_sorted(self):
        H.set_corpus_report_ids(CORPUS + CORPUS)
        assert H._patient_report_ids("SYN0001") == [
            "SYN0001-R01", "SYN0001-R02"]


class TestTheChunkCountFollowsTheBackend:

    def test_it_reads_the_local_file_under_faiss(self):
        with patch("app.agents.rag_pipeline._use_pgvector", return_value=False), \
             patch("app.agents.rag_pipeline.load_metadata",
                   return_value=[{"report_id": "a"}, {"report_id": "b"}]):
            assert H._indexed_chunk_count() == 2

    def test_it_asks_postgres_under_pgvector(self):
        """Reporting "803 reports, 0 chunks" was how the original bug
        announced itself, and it was the index count looking in the wrong
        place rather than anything failing to be written."""
        from app.agents import pgvector_store

        with patch("app.agents.rag_pipeline._use_pgvector", return_value=True), \
             patch.object(pgvector_store, "count_chunks", return_value=1606), \
             patch("app.agents.rag_pipeline.load_metadata") as index_file:
            assert H._indexed_chunk_count() == 1606
        assert index_file.call_count == 0


class TestIndexingClearsOnlyTheActiveBackend:
    """Building the pgvector index must not delete the FAISS one.

    It did, and the consequence was invisible until much later: the next
    FAISS run scored 0.0% on every path, which reads as a catastrophic
    regression rather than as "the index file you are searching is not
    there any more".
    """

    def test_a_pgvector_build_leaves_the_faiss_files_alone(self, tmp_path):
        import app.agents.rag_pipeline as rag
        from app.agents import pgvector_store

        index_file = tmp_path / "faiss_index.bin"
        meta_file = tmp_path / "faiss_metadata.npy"
        index_file.write_bytes(b"not really an index")
        meta_file.write_bytes(b"not really metadata")

        with patch.object(rag, "FAISS_INDEX_PATH", str(index_file)), \
             patch.object(rag, "METADATA_PATH", str(meta_file)), \
             patch.object(rag, "_use_pgvector", return_value=True), \
             patch.object(pgvector_store, "ensure_schema"), \
             patch.object(pgvector_store, "delete_report_vectors") as drop, \
             patch.object(pgvector_store, "count_chunks", return_value=2), \
             patch("app.agents.extractor.extract_report_pages",
                   return_value=[{"page": 1, "text": "x"}]), \
             patch.object(rag, "embed_and_store"):
            H.stage_index(tmp_path, [{"report_id": "SYN0001-R01",
                                      "file": "f.pdf", "file_type": "pdf"}],
                          verbose=False)

        assert index_file.exists(), "a pgvector build deleted the FAISS index"
        assert meta_file.exists()
        assert drop.call_count == 1, "it should clear its own rows instead"

    def test_a_faiss_build_still_starts_from_empty(self, tmp_path):
        import app.agents.rag_pipeline as rag

        index_file = tmp_path / "faiss_index.bin"
        index_file.write_bytes(b"stale")

        with patch.object(rag, "FAISS_INDEX_PATH", str(index_file)), \
             patch.object(rag, "METADATA_PATH", str(tmp_path / "m.npy")), \
             patch.object(rag, "_use_pgvector", return_value=False), \
             patch("app.agents.extractor.extract_report_pages",
                   return_value=[{"page": 1, "text": "x"}]), \
             patch.object(rag, "embed_and_store"), \
             patch.object(rag, "init_faiss_index"), \
             patch.object(rag, "load_metadata", return_value=[]):
            H.stage_index(tmp_path, [{"report_id": "SYN0001-R01",
                                      "file": "f.pdf", "file_type": "pdf"}],
                          verbose=False)

        assert not index_file.exists(), "a rebuild must not inherit old vectors"
