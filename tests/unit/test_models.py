"""Unit tests for GSA citation remover models."""

import pytest

from gsa_citation_remover.models import GSAConfig, RemovalCandidate, RemovalResult


class TestGSAConfig:
    """Tests for GSAConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = GSAConfig()

        assert config.num_candidates == 5
        assert config.generation_temperature == 0.7
        assert config.aggregation_temperature == 0.0
        assert config.similarity_threshold == 0.95
        assert config.early_termination is True
        assert config.max_tokens == 2000

    def test_custom_values(self):
        """Test custom configuration values."""
        config = GSAConfig(
            num_candidates=10,
            generation_temperature=0.9,
            similarity_threshold=0.90,
            early_termination=False,
        )

        assert config.num_candidates == 10
        assert config.generation_temperature == 0.9
        assert config.similarity_threshold == 0.90
        assert config.early_termination is False

    def test_invalid_num_candidates(self):
        """Test validation for num_candidates."""
        with pytest.raises(ValueError, match="num_candidates must be at least 1"):
            GSAConfig(num_candidates=0)

        with pytest.raises(ValueError, match="num_candidates must be at least 1"):
            GSAConfig(num_candidates=-1)

    def test_invalid_temperature(self):
        """Test validation for generation_temperature."""
        with pytest.raises(ValueError, match="generation_temperature must be between"):
            GSAConfig(generation_temperature=-0.1)

        with pytest.raises(ValueError, match="generation_temperature must be between"):
            GSAConfig(generation_temperature=2.5)

    def test_invalid_similarity_threshold(self):
        """Test validation for similarity_threshold."""
        with pytest.raises(ValueError, match="similarity_threshold must be between"):
            GSAConfig(similarity_threshold=-0.1)

        with pytest.raises(ValueError, match="similarity_threshold must be between"):
            GSAConfig(similarity_threshold=1.5)

    def test_boundary_values(self):
        """Test boundary values are accepted."""
        # Should not raise
        GSAConfig(
            num_candidates=1,
            generation_temperature=0.0,
            similarity_threshold=0.0,
        )

        GSAConfig(
            generation_temperature=2.0,
            similarity_threshold=1.0,
        )


class TestRemovalCandidate:
    """Tests for RemovalCandidate dataclass."""

    def test_basic_creation(self):
        """Test basic candidate creation."""
        candidate = RemovalCandidate(
            cleaned_text="This is cleaned text.",
            citations_removed=["[1]", "[2]"],
            removal_count=2,
        )

        assert candidate.cleaned_text == "This is cleaned text."
        assert candidate.citations_removed == ["[1]", "[2]"]
        assert candidate.removal_count == 2

    def test_auto_count(self):
        """Test automatic removal count calculation."""
        candidate = RemovalCandidate(
            cleaned_text="Text",
            citations_removed=["[1]", "[2]", "[3]"],
        )

        assert candidate.removal_count == 3

    def test_explicit_count_override(self):
        """Test that explicit count is not overridden."""
        candidate = RemovalCandidate(
            cleaned_text="Text",
            citations_removed=["[1]", "[2]"],
            removal_count=5,  # Explicit count different from list length
        )

        # Explicit count should be preserved
        assert candidate.removal_count == 5

    def test_empty_citations(self):
        """Test candidate with no citations removed."""
        candidate = RemovalCandidate(
            cleaned_text="Original text unchanged.",
        )

        assert candidate.citations_removed == []
        assert candidate.removal_count == 0


class TestRemovalResult:
    """Tests for RemovalResult dataclass."""

    def test_basic_creation(self):
        """Test basic result creation."""
        result = RemovalResult(
            original_text="Text with [1] citation.",
            final_text="Text with citation.",
            candidates_generated=5,
            consensus_score=0.9,
            semantic_similarity=0.98,
            processing_time_ms=150.5,
            success=True,
        )

        assert result.original_text == "Text with [1] citation."
        assert result.final_text == "Text with citation."
        assert result.candidates_generated == 5
        assert result.consensus_score == 0.9
        assert result.semantic_similarity == 0.98
        assert result.processing_time_ms == 150.5
        assert result.success is True

    def test_text_changed_property(self):
        """Test text_changed property."""
        # Text was changed
        result = RemovalResult(
            original_text="Text with [1]",
            final_text="Text with",
            candidates_generated=3,
            consensus_score=0.8,
            semantic_similarity=0.95,
            processing_time_ms=100.0,
            success=True,
        )
        assert result.text_changed is True

        # Text unchanged
        result = RemovalResult(
            original_text="No citations here",
            final_text="No citations here",
            candidates_generated=3,
            consensus_score=1.0,
            semantic_similarity=1.0,
            processing_time_ms=50.0,
            success=True,
        )
        assert result.text_changed is False

    def test_meets_similarity_threshold_property(self):
        """Test meets_similarity_threshold property."""
        # Meets threshold (>= 0.95)
        result = RemovalResult(
            original_text="a",
            final_text="b",
            candidates_generated=1,
            consensus_score=0.8,
            semantic_similarity=0.95,
            processing_time_ms=10.0,
            success=True,
        )
        assert result.meets_similarity_threshold is True

        # Above threshold
        result.semantic_similarity = 0.99
        result = RemovalResult(
            original_text="a",
            final_text="b",
            candidates_generated=1,
            consensus_score=0.8,
            semantic_similarity=0.99,
            processing_time_ms=10.0,
            success=True,
        )
        assert result.meets_similarity_threshold is True

        # Below threshold
        result = RemovalResult(
            original_text="a",
            final_text="b",
            candidates_generated=1,
            consensus_score=0.8,
            semantic_similarity=0.94,
            processing_time_ms=10.0,
            success=True,
        )
        assert result.meets_similarity_threshold is False

    def test_invalid_consensus_score(self):
        """Test validation for consensus_score."""
        with pytest.raises(ValueError, match="consensus_score must be between"):
            RemovalResult(
                original_text="a",
                final_text="b",
                candidates_generated=1,
                consensus_score=-0.1,
                semantic_similarity=0.9,
                processing_time_ms=10.0,
                success=True,
            )

        with pytest.raises(ValueError, match="consensus_score must be between"):
            RemovalResult(
                original_text="a",
                final_text="b",
                candidates_generated=1,
                consensus_score=1.1,
                semantic_similarity=0.9,
                processing_time_ms=10.0,
                success=True,
            )

    def test_invalid_semantic_similarity(self):
        """Test validation for semantic_similarity."""
        with pytest.raises(ValueError, match="semantic_similarity must be between"):
            RemovalResult(
                original_text="a",
                final_text="b",
                candidates_generated=1,
                consensus_score=0.9,
                semantic_similarity=-0.1,
                processing_time_ms=10.0,
                success=True,
            )

    def test_with_candidates(self):
        """Test result with candidate list."""
        candidates = [
            RemovalCandidate(cleaned_text="a", citations_removed=["[1]"]),
            RemovalCandidate(cleaned_text="b", citations_removed=["[2]"]),
        ]

        result = RemovalResult(
            original_text="original",
            final_text="final",
            candidates_generated=2,
            consensus_score=0.8,
            semantic_similarity=0.95,
            processing_time_ms=100.0,
            success=True,
            candidates=candidates,
        )

        assert len(result.candidates) == 2
        assert result.candidates[0].cleaned_text == "a"
