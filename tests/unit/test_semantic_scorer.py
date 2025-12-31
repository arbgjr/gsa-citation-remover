"""Unit tests for semantic scorers."""

import pytest

from gsa_citation_remover.semantic_scorer import FallbackSemanticScorer, SBERTSemanticScorer


class TestFallbackSemanticScorer:
    """Tests for FallbackSemanticScorer (lexical similarity)."""

    def test_initialization_default(self):
        """Test default initialization."""
        scorer = FallbackSemanticScorer()
        assert scorer.ngram_size == 3

    def test_initialization_custom(self):
        """Test custom ngram size."""
        scorer = FallbackSemanticScorer(ngram_size=5)
        assert scorer.ngram_size == 5

    def test_identical_texts(self):
        """Test similarity for identical texts."""
        scorer = FallbackSemanticScorer()
        similarity = scorer.compute_similarity("identical text", "identical text")
        assert similarity == 1.0

    def test_empty_texts(self):
        """Test similarity with empty texts."""
        scorer = FallbackSemanticScorer()

        assert scorer.compute_similarity("", "text") == 0.0
        assert scorer.compute_similarity("text", "") == 0.0
        assert scorer.compute_similarity("", "") == 0.0
        assert scorer.compute_similarity("   ", "text") == 0.0

    def test_similar_texts(self):
        """Test similarity for similar texts."""
        scorer = FallbackSemanticScorer()

        text1 = "The quick brown fox jumps over the lazy dog."
        text2 = "The quick brown fox leaps over the lazy dog."

        similarity = scorer.compute_similarity(text1, text2)

        # Should be high but not perfect
        assert 0.5 < similarity < 1.0

    def test_different_texts(self):
        """Test similarity for very different texts."""
        scorer = FallbackSemanticScorer()

        text1 = "Hello world!"
        text2 = "Xyz abc 123"

        similarity = scorer.compute_similarity(text1, text2)

        # Should be low
        assert 0.0 <= similarity < 0.5

    def test_batch_similarity(self):
        """Test batch similarity computation."""
        scorer = FallbackSemanticScorer()

        reference = "The quick brown fox."
        candidates = [
            "The quick brown fox.",  # Identical
            "The quick brown dog.",  # Similar
            "Completely different text.",  # Different
        ]

        similarities = scorer.compute_batch_similarity(reference, candidates)

        assert len(similarities) == 3
        assert similarities[0] == 1.0  # Identical
        assert similarities[1] > similarities[2]  # Similar > Different

    def test_batch_similarity_empty(self):
        """Test batch similarity with empty candidates."""
        scorer = FallbackSemanticScorer()

        similarities = scorer.compute_batch_similarity("reference", [])
        assert similarities == []

    def test_batch_similarity_empty_reference(self):
        """Test batch similarity with empty reference."""
        scorer = FallbackSemanticScorer()

        similarities = scorer.compute_batch_similarity("", ["a", "b"])
        assert similarities == [0.0, 0.0]

    def test_ngrams_extraction(self):
        """Test n-gram extraction."""
        scorer = FallbackSemanticScorer(ngram_size=3)

        ngrams = scorer._get_ngrams("hello")

        # 'hello' has ngrams: 'hel', 'ell', 'llo'
        assert "hel" in ngrams
        assert "ell" in ngrams
        assert "llo" in ngrams
        assert len(ngrams) == 3

    def test_ngrams_short_text(self):
        """Test n-gram extraction for short text."""
        scorer = FallbackSemanticScorer(ngram_size=3)

        # Text shorter than ngram size
        ngrams = scorer._get_ngrams("hi")
        assert ngrams == {"hi"}


class TestSBERTSemanticScorer:
    """Tests for SBERTSemanticScorer.

    Note: These tests may be skipped if sentence-transformers is not installed.
    """

    def test_initialization(self):
        """Test initialization with default model."""
        scorer = SBERTSemanticScorer()
        assert scorer.model_name == "all-MiniLM-L6-v2"
        assert scorer._initialized is False

    def test_initialization_custom_model(self):
        """Test initialization with custom model."""
        scorer = SBERTSemanticScorer(model_name="paraphrase-MiniLM-L6-v2")
        assert scorer.model_name == "paraphrase-MiniLM-L6-v2"

    def test_identical_texts(self):
        """Test similarity for identical texts (without model)."""
        scorer = SBERTSemanticScorer()

        # Identical texts should return 1.0 without loading model
        similarity = scorer.compute_similarity("same", "same")
        assert similarity == 1.0

    def test_empty_texts(self):
        """Test similarity with empty texts."""
        scorer = SBERTSemanticScorer()

        assert scorer.compute_similarity("", "text") == 0.0
        assert scorer.compute_similarity("text", "") == 0.0
        assert scorer.compute_similarity("", "") == 0.0

    def test_get_model_info_uninitialized(self):
        """Test model info before initialization."""
        scorer = SBERTSemanticScorer()
        info = scorer.get_model_info()

        assert info["model_name"] == "all-MiniLM-L6-v2"
        assert info["initialized"] is False
        assert info["embedding_dimension"] is None

    @pytest.mark.skipif(
        True,  # Skip by default - enable when sentence-transformers is installed
        reason="Requires sentence-transformers",
    )
    def test_compute_similarity_with_model(self):
        """Test actual similarity computation with SBERT model."""
        scorer = SBERTSemanticScorer()

        text1 = "The cat sits on the mat."
        text2 = "A cat is sitting on a mat."
        text3 = "The stock market crashed today."

        sim_similar = scorer.compute_similarity(text1, text2)
        sim_different = scorer.compute_similarity(text1, text3)

        # Similar texts should have higher similarity
        assert sim_similar > sim_different
        assert sim_similar > 0.7
        assert sim_different < 0.5

    @pytest.mark.skipif(
        True,  # Skip by default - enable when sentence-transformers is installed
        reason="Requires sentence-transformers",
    )
    def test_batch_similarity_with_model(self):
        """Test batch similarity with SBERT model."""
        scorer = SBERTSemanticScorer()

        reference = "Machine learning is transforming technology."
        candidates = [
            "ML is revolutionizing tech.",  # Similar
            "The weather is nice today.",  # Different
        ]

        similarities = scorer.compute_batch_similarity(reference, candidates)

        assert len(similarities) == 2
        assert similarities[0] > similarities[1]


class TestScorerFallback:
    """Tests for scorer fallback behavior."""

    def test_fallback_provides_same_interface(self):
        """Test that fallback has same interface as SBERT scorer."""
        sbert = SBERTSemanticScorer()
        fallback = FallbackSemanticScorer()

        # Both should have these methods
        assert hasattr(sbert, "compute_similarity")
        assert hasattr(sbert, "compute_batch_similarity")
        assert hasattr(fallback, "compute_similarity")
        assert hasattr(fallback, "compute_batch_similarity")

    def test_fallback_reasonable_results(self):
        """Test that fallback produces reasonable similarity scores."""
        fallback = FallbackSemanticScorer()

        # Very similar texts
        sim1 = fallback.compute_similarity(
            "The quick brown fox jumps.",
            "The quick brown fox leaps.",
        )

        # Very different texts
        sim2 = fallback.compute_similarity(
            "The quick brown fox jumps.",
            "12345 xyz abc!",
        )

        # Similar should be higher
        assert sim1 > sim2
