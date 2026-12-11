"""Tests for the embedding backend switch.

The swap from sentence-transformers to fastembed is meant to change the
*runtime* and nothing else: same model, same 384 dimensions, same vectors
to float32 rounding. These tests pin the parts of that which do not need
either model downloaded.

The real equivalence check needs both stacks installed and both models on
disk, so it lives at the bottom behind an opt-in environment variable and
skips by default - the same shape as the live pgvector tests. The measured
result is in eval/EXPERIMENTS.md: cosine 1.0, max elementwise difference
1.7e-07.
"""
import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.agents import rag_pipeline


@pytest.fixture(autouse=True)
def fresh_model():
    """No cached model leaks between tests, in either direction."""
    rag_pipeline.reset_embedding_model()
    yield
    rag_pipeline.reset_embedding_model()


class TestTheSwitch:
    def test_the_default_is_fastembed(self):
        """requirements.txt no longer ships torch, so the default has to be
        the backend that is actually installed."""
        from app.core.config import Settings
        assert Settings.model_fields["EMBEDDING_BACKEND"].default == "fastembed"

    @pytest.mark.parametrize("value,expected", [
        ("fastembed", True), ("FastEmbed", True), ("onnx", True), ("ONNX", True),
        ("sentence-transformers", False), ("sentence_transformers", False),
        ("torch", False),
    ])
    def test_the_backend_names_it_accepts(self, monkeypatch, value, expected):
        from app.core.config import settings
        monkeypatch.setattr(settings, "EMBEDDING_BACKEND", value)
        assert rag_pipeline._use_onnx_embeddings() is expected

    def test_the_switch_is_read_per_call(self, monkeypatch):
        from app.core.config import settings
        monkeypatch.setattr(settings, "EMBEDDING_BACKEND", "fastembed")
        assert rag_pipeline._use_onnx_embeddings() is True
        monkeypatch.setattr(settings, "EMBEDDING_BACKEND", "sentence-transformers")
        assert rag_pipeline._use_onnx_embeddings() is False

    def test_the_model_is_cached_across_calls(self, monkeypatch):
        from app.core.config import settings
        monkeypatch.setattr(settings, "EMBEDDING_BACKEND", "fastembed")

        with patch.object(rag_pipeline, "_load_embedding_model",
                          return_value="a-model") as load:
            assert rag_pipeline.get_embedding_model() == "a-model"
            assert rag_pipeline.get_embedding_model() == "a-model"
        assert load.call_count == 1, "the model should load once per process"

    def test_resetting_forces_a_reload(self, monkeypatch):
        with patch.object(rag_pipeline, "_load_embedding_model",
                          side_effect=["first", "second"]):
            assert rag_pipeline.get_embedding_model() == "first"
            rag_pipeline.reset_embedding_model()
            assert rag_pipeline.get_embedding_model() == "second"


class TestTheAdapter:
    """fastembed yields a generator of 1-D arrays; callers expect (n, 384)."""

    def test_encode_returns_a_two_dimensional_float32_array(self):
        fake = MagicMock()
        fake.embed.return_value = iter([
            np.ones(384, dtype="float64"), np.zeros(384, dtype="float64")])

        out = rag_pipeline._FastEmbedAdapter(fake).encode(["a", "b"])

        assert out.shape == (2, rag_pipeline.EMBEDDING_DIM)
        assert out.dtype == np.float32, "FAISS and pgvector both want float32"

    def test_a_single_text_still_comes_back_two_dimensional(self):
        """Every call site passes a list and indexes the result as a matrix,
        including the single-query search path."""
        fake = MagicMock()
        fake.embed.return_value = iter([np.ones(384, dtype="float32")])

        out = rag_pipeline._FastEmbedAdapter(fake).encode(["only one"])
        assert out.shape == (1, 384)

    def test_a_generator_argument_is_materialised(self):
        fake = MagicMock()
        fake.embed.return_value = iter([np.ones(384, dtype="float32")])

        rag_pipeline._FastEmbedAdapter(fake).encode(iter(["a"]))
        passed = fake.embed.call_args.args[0]
        assert passed == ["a"], "fastembed should receive a list, not a generator"


class TestSelectingSentenceTransformers:
    def test_a_missing_install_explains_itself(self, monkeypatch):
        """It was removed from requirements.txt on purpose, so the error
        should say that rather than look like a broken environment."""
        from app.core.config import settings
        monkeypatch.setattr(settings, "EMBEDDING_BACKEND", "sentence-transformers")

        import builtins
        real_import = builtins.__import__

        def no_sentence_transformers(name, *args, **kwargs):
            if name.startswith("sentence_transformers"):
                raise ImportError("No module named 'sentence_transformers'")
            return real_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", no_sentence_transformers):
            with pytest.raises(RuntimeError) as err:
                rag_pipeline._load_embedding_model()

        message = str(err.value)
        assert "requirements.txt" in message
        assert "pip install sentence-transformers" in message
        assert "EMBEDDING_BACKEND=fastembed" in message

    def test_it_is_used_when_selected_and_present(self, monkeypatch):
        from app.core.config import settings
        monkeypatch.setattr(settings, "EMBEDDING_BACKEND", "sentence-transformers")

        sentinel = object()
        fake_module = MagicMock()
        fake_module.SentenceTransformer.return_value = sentinel

        with patch.dict("sys.modules", {"sentence_transformers": fake_module}):
            assert rag_pipeline._load_embedding_model() is sentinel

        fake_module.SentenceTransformer.assert_called_once_with(
            rag_pipeline.EMBEDDING_MODEL_NAME)


class TestTheTwoModelIdsAgree:
    def test_they_name_the_same_weights(self):
        """Different hub ids for the same model - easy to let drift apart."""
        assert rag_pipeline.ONNX_EMBEDDING_MODEL_NAME.endswith(
            rag_pipeline.EMBEDDING_MODEL_NAME)

    def test_the_dimension_is_declared_once(self):
        assert rag_pipeline.EMBEDDING_DIM == 384


# ── the equivalence check itself, opt-in ────────────────────────────────

@pytest.mark.skipif(
    not os.environ.get("CAREAI_TEST_EMBEDDING_PARITY"),
    reason="set CAREAI_TEST_EMBEDDING_PARITY=1 (needs both stacks and a download)")
class TestTheTwoBackendsAgree:
    """The claim the whole change rests on, checked end to end.

    Skipped by default: it needs sentence-transformers and torch installed
    alongside fastembed, which is precisely the combination this change
    exists to avoid shipping.
    """

    TEXTS = [
        "Glucose (Fasting): 260 mg/dL   Reference range: 70 - 100 mg/dL",
        "Hemoglobin: 9.1 g/dL  Reference: 12.0 - 17.5 g/dL",
        "Blood Pressure: 190/115 mmHg recorded at the clinic",
        "How has my HbA1c changed since March?",
    ]

    def test_the_vectors_match_to_float32_rounding(self):
        from fastembed import TextEmbedding
        from sentence_transformers import SentenceTransformer

        st = np.array(SentenceTransformer(
            rag_pipeline.EMBEDDING_MODEL_NAME).encode(self.TEXTS), dtype="float64")
        fe = np.array(list(TextEmbedding(
            rag_pipeline.ONNX_EMBEDDING_MODEL_NAME).embed(self.TEXTS)),
            dtype="float64")

        assert st.shape == fe.shape == (len(self.TEXTS), 384)

        cosine = (st * fe).sum(axis=1) / (
            np.linalg.norm(st, axis=1) * np.linalg.norm(fe, axis=1))
        assert cosine.min() > 1 - 1e-6, f"vectors diverged: {cosine}"
        assert np.abs(st - fe).max() < 1e-5

    def test_both_return_normalised_vectors(self):
        """The L2-to-score conversion assumes it, and so does the choice to
        compare the two with cosine."""
        from fastembed import TextEmbedding
        from sentence_transformers import SentenceTransformer

        for vectors in (
            np.array(SentenceTransformer(
                rag_pipeline.EMBEDDING_MODEL_NAME).encode(self.TEXTS)),
            np.array(list(TextEmbedding(
                rag_pipeline.ONNX_EMBEDDING_MODEL_NAME).embed(self.TEXTS))),
        ):
            norms = np.linalg.norm(vectors, axis=1)
            assert np.allclose(norms, 1.0, atol=1e-5)

    def test_they_rank_the_same_documents_the_same_way(self):
        """What retrieval actually depends on, as distinct from the vectors
        being close."""
        from fastembed import TextEmbedding
        from sentence_transformers import SentenceTransformer

        st = np.array(SentenceTransformer(
            rag_pipeline.EMBEDDING_MODEL_NAME).encode(self.TEXTS))
        fe = np.array(list(TextEmbedding(
            rag_pipeline.ONNX_EMBEDDING_MODEL_NAME).embed(self.TEXTS)))

        query, docs = -1, slice(0, 3)
        st_order = np.argsort(((st[docs] - st[query]) ** 2).sum(axis=1))
        fe_order = np.argsort(((fe[docs] - fe[query]) ** 2).sum(axis=1))
        assert list(st_order) == list(fe_order)
