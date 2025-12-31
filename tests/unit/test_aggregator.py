"""Unit tests for VotingAggregator."""

import pytest

from gsa_citation_remover.aggregator import VotingAggregator
from gsa_citation_remover.exceptions import AggregationError
from gsa_citation_remover.models import RemovalCandidate


class TestVotingAggregator:
    """Tests for VotingAggregator."""

    def test_initialization_default(self):
        """Test default initialization."""
        aggregator = VotingAggregator()
        assert aggregator.min_consensus_ratio == 0.5

    def test_initialization_custom(self):
        """Test custom initialization."""
        aggregator = VotingAggregator(min_consensus_ratio=0.7)
        assert aggregator.min_consensus_ratio == 0.7

    def test_invalid_consensus_ratio(self):
        """Test validation of min_consensus_ratio."""
        with pytest.raises(ValueError, match="min_consensus_ratio must be between"):
            VotingAggregator(min_consensus_ratio=-0.1)

        with pytest.raises(ValueError, match="min_consensus_ratio must be between"):
            VotingAggregator(min_consensus_ratio=1.5)

    def test_aggregate_empty_candidates(self):
        """Test aggregation with empty candidate list."""
        aggregator = VotingAggregator()

        with pytest.raises(AggregationError, match="No candidates to aggregate"):
            aggregator.aggregate([])

    def test_aggregate_single_candidate(self):
        """Test aggregation with single candidate."""
        aggregator = VotingAggregator()

        candidates = [
            RemovalCandidate(
                cleaned_text="Single candidate text.",
                citations_removed=["[1]"],
            )
        ]

        text, score = aggregator.aggregate(candidates)

        assert text == "Single candidate text."
        assert score == 1.0

    def test_aggregate_unanimous_candidates(self, unanimous_candidates):
        """Test aggregation when all candidates agree."""
        aggregator = VotingAggregator()

        text, score = aggregator.aggregate(unanimous_candidates)

        assert text == "This is the cleaned text without any citations."
        assert score == 1.0

    def test_aggregate_majority_agreement(self):
        """Test aggregation with majority agreement."""
        aggregator = VotingAggregator()

        candidates = [
            RemovalCandidate(cleaned_text="The result is correct."),
            RemovalCandidate(cleaned_text="The result is correct."),
            RemovalCandidate(cleaned_text="The result is wrong."),
        ]

        text, score = aggregator.aggregate(candidates)

        # Should favor the majority
        assert "result is" in text
        # Score should be high but not perfect
        assert 0.5 < score <= 1.0

    def test_aggregate_varying_lengths(self):
        """Test aggregation with varying text lengths."""
        aggregator = VotingAggregator()

        candidates = [
            RemovalCandidate(cleaned_text="Short text."),
            RemovalCandidate(cleaned_text="Medium length text here."),
            RemovalCandidate(cleaned_text="This is a longer piece of text."),
        ]

        text, score = aggregator.aggregate(candidates)

        # Should produce some result
        assert len(text) > 0
        assert 0.0 < score <= 1.0

    def test_compute_agreement_matrix(self):
        """Test agreement matrix computation."""
        aggregator = VotingAggregator()

        candidates = [
            RemovalCandidate(cleaned_text="Same text."),
            RemovalCandidate(cleaned_text="Same text."),
            RemovalCandidate(cleaned_text="Different."),
        ]

        matrix = aggregator.compute_agreement_matrix(candidates)

        # Check matrix dimensions
        assert len(matrix) == 3
        assert all(len(row) == 3 for row in matrix)

        # Diagonal should be 1.0
        assert matrix[0][0] == 1.0
        assert matrix[1][1] == 1.0
        assert matrix[2][2] == 1.0

        # Identical texts should have high similarity
        assert matrix[0][1] == 1.0
        assert matrix[1][0] == 1.0

        # Different texts should have lower similarity
        assert matrix[0][2] < 1.0
        assert matrix[2][0] < 1.0

    def test_compute_text_similarity_identical(self):
        """Test text similarity for identical texts."""
        aggregator = VotingAggregator()

        similarity = aggregator._compute_text_similarity(
            "Exact same text.",
            "Exact same text.",
        )

        assert similarity == 1.0

    def test_compute_text_similarity_different(self):
        """Test text similarity for different texts."""
        aggregator = VotingAggregator()

        similarity = aggregator._compute_text_similarity(
            "First text here.",
            "Completely different content.",
        )

        assert 0.0 <= similarity < 1.0

    def test_compute_text_similarity_empty(self):
        """Test text similarity with empty texts."""
        aggregator = VotingAggregator()

        assert aggregator._compute_text_similarity("", "text") == 0.0
        assert aggregator._compute_text_similarity("text", "") == 0.0
        assert aggregator._compute_text_similarity("", "") == 0.0

    def test_normalize_text(self):
        """Test text normalization."""
        aggregator = VotingAggregator()

        # Multiple spaces normalized to single
        assert aggregator._normalize_text("too   many    spaces") == "too many spaces"

        # Leading/trailing whitespace removed
        assert aggregator._normalize_text("  trimmed  ") == "trimmed"

        # Newlines normalized
        assert aggregator._normalize_text("line1\n\nline2") == "line1 line2"


class TestCharacterLevelVoting:
    """Tests for character-level voting functionality."""

    def test_character_voting_identical_texts(self):
        """Test voting when all texts are identical."""
        aggregator = VotingAggregator()

        texts = ["abc", "abc", "abc"]
        result, score = aggregator._character_level_voting(texts)

        assert result == "abc"
        assert score == 1.0

    def test_character_voting_majority(self):
        """Test voting with majority agreement."""
        aggregator = VotingAggregator()

        # 2/3 agree on 'a' at position 0
        texts = ["abc", "abc", "xbc"]
        result, score = aggregator._character_level_voting(texts)

        assert result.startswith("a")
        assert score > 0.5

    def test_character_voting_empty(self):
        """Test voting with empty list."""
        aggregator = VotingAggregator()

        result, score = aggregator._character_level_voting([])

        assert result == ""
        assert score == 0.0

    def test_character_voting_single_text(self):
        """Test voting with single text."""
        aggregator = VotingAggregator()

        texts = ["single"]
        result, score = aggregator._character_level_voting(texts)

        assert result == "single"
        assert score == 1.0
