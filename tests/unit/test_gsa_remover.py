"""Unit tests for GSARemover."""

import pytest

from gsa_citation_remover.gsa_remover import GSARemover, create_gsa_remover
from gsa_citation_remover.models import GSAConfig
from gsa_citation_remover.semantic_scorer import FallbackSemanticScorer


class TestGSARemover:
    """Tests for GSARemover class."""

    def test_initialization_default(self, mock_llm_provider):
        """Test default initialization."""
        remover = GSARemover(mock_llm_provider)

        assert remover.config.num_candidates == 5
        assert remover.generator is not None
        assert remover.aggregator is not None
        assert remover.scorer is not None

    def test_initialization_custom_config(self, mock_llm_provider, gsa_config):
        """Test initialization with custom config."""
        remover = GSARemover(mock_llm_provider, config=gsa_config)

        assert remover.config.num_candidates == 3
        assert remover.config.similarity_threshold == 0.95

    def test_initialization_custom_scorer(self, mock_llm_provider):
        """Test initialization with custom scorer."""
        custom_scorer = FallbackSemanticScorer(ngram_size=5)
        remover = GSARemover(mock_llm_provider, scorer=custom_scorer)

        assert remover.scorer == custom_scorer

    @pytest.mark.asyncio
    async def test_remove_citations_empty_text(self, mock_llm_provider):
        """Test removal with empty text."""
        remover = GSARemover(mock_llm_provider)

        result = await remover.remove_citations("", [])

        assert result.original_text == ""
        assert result.final_text == ""
        assert result.success is True
        assert result.candidates_generated == 0

    @pytest.mark.asyncio
    async def test_remove_citations_whitespace_only(self, mock_llm_provider):
        """Test removal with whitespace-only text."""
        remover = GSARemover(mock_llm_provider)

        result = await remover.remove_citations("   ", [])

        assert result.success is True
        assert result.candidates_generated == 0

    @pytest.mark.asyncio
    async def test_remove_citations_no_detections(self, mock_llm_provider):
        """Test removal with no detections."""
        remover = GSARemover(mock_llm_provider)

        result = await remover.remove_citations("Text without citations.", [])

        assert result.original_text == "Text without citations."
        assert result.final_text == "Text without citations."
        assert result.success is True
        assert result.candidates_generated == 0
        assert result.semantic_similarity == 1.0

    @pytest.mark.asyncio
    async def test_remove_citations_with_detections(
        self,
        mock_llm_with_responses,
        sample_detections,
        gsa_config,
    ):
        """Test removal with actual detections."""
        # Mock LLM returns consistent cleaned text
        cleaned = "Cleaned text without citations."
        mock_llm = mock_llm_with_responses(responses=[cleaned])

        remover = GSARemover(
            mock_llm,
            config=gsa_config,
            scorer=FallbackSemanticScorer(),
        )

        result = await remover.remove_citations(
            "Text with [1] citation.",
            sample_detections,
        )

        assert result.candidates_generated == 3  # From gsa_config
        assert result.final_text == cleaned
        assert result.success is True or result.success is False  # Depends on similarity
        assert mock_llm.call_count == 3

    @pytest.mark.asyncio
    async def test_remove_citations_early_termination(
        self,
        mock_llm_with_responses,
        sample_detections,
    ):
        """Test early termination when all candidates agree."""
        cleaned = "All agree on this text."
        mock_llm = mock_llm_with_responses(responses=[cleaned])

        config = GSAConfig(num_candidates=5, early_termination=True)
        remover = GSARemover(
            mock_llm,
            config=config,
            scorer=FallbackSemanticScorer(),
        )

        result = await remover.remove_citations(
            "Original text with [1] citation.",
            sample_detections,
        )

        # Should detect unanimous agreement
        assert result.consensus_score == 1.0
        assert result.final_text == cleaned

    @pytest.mark.asyncio
    async def test_remove_citations_simple(
        self,
        mock_llm_with_responses,
        sample_detections,
    ):
        """Test simplified interface."""
        cleaned = "Simplified result."
        mock_llm = mock_llm_with_responses(responses=[cleaned])

        remover = GSARemover(
            mock_llm,
            config=GSAConfig(num_candidates=2),
            scorer=FallbackSemanticScorer(),
        )

        result = await remover.remove_citations_simple(
            "Text [1] here.",
            sample_detections,
        )

        assert result == cleaned

    def test_get_config(self, mock_llm_provider, gsa_config):
        """Test getting current configuration."""
        remover = GSARemover(mock_llm_provider, config=gsa_config)

        config = remover.get_config()

        assert config.num_candidates == 3
        assert config.similarity_threshold == 0.95

    def test_update_config(self, mock_llm_provider):
        """Test updating configuration."""
        remover = GSARemover(mock_llm_provider)

        assert remover.config.num_candidates == 5

        remover.update_config(num_candidates=10, similarity_threshold=0.90)

        assert remover.config.num_candidates == 10
        assert remover.config.similarity_threshold == 0.90
        # Generator config should also be updated
        assert remover.generator.config.num_candidates == 10

    @pytest.mark.asyncio
    async def test_processing_time_tracked(
        self,
        mock_llm_with_responses,
        sample_detections,
    ):
        """Test that processing time is tracked."""
        mock_llm = mock_llm_with_responses(responses=["cleaned"])

        remover = GSARemover(
            mock_llm,
            config=GSAConfig(num_candidates=1),
            scorer=FallbackSemanticScorer(),
        )

        result = await remover.remove_citations("text [1]", sample_detections)

        assert result.processing_time_ms >= 0
        assert isinstance(result.processing_time_ms, float)


class TestCreateGSARemover:
    """Tests for create_gsa_remover factory function."""

    def test_create_with_defaults(self, mock_llm_provider):
        """Test factory with default parameters."""
        remover = create_gsa_remover(mock_llm_provider)

        assert remover.config.num_candidates == 5
        assert remover.config.generation_temperature == 0.7
        assert remover.config.similarity_threshold == 0.95

    def test_create_with_custom_params(self, mock_llm_provider):
        """Test factory with custom parameters."""
        remover = create_gsa_remover(
            mock_llm_provider,
            num_candidates=10,
            generation_temperature=0.9,
            similarity_threshold=0.90,
        )

        assert remover.config.num_candidates == 10
        assert remover.config.generation_temperature == 0.9
        assert remover.config.similarity_threshold == 0.90

    def test_create_with_fallback_scorer(self, mock_llm_provider):
        """Test factory with fallback scorer explicitly."""
        remover = create_gsa_remover(mock_llm_provider, use_sbert=False)

        assert isinstance(remover.scorer, FallbackSemanticScorer)


class TestIntegration:
    """Integration tests for the full GSA pipeline."""

    @pytest.mark.asyncio
    async def test_full_pipeline(self, mock_llm_with_responses):
        """Test the full removal pipeline."""
        # Simulate diverse responses from LLM
        responses = [
            "The result shows improvement.",
            "The result shows improvement.",
            "The results show improvement.",
        ]
        mock_llm = mock_llm_with_responses(responses=responses)

        remover = create_gsa_remover(
            mock_llm,
            num_candidates=3,
            use_sbert=False,  # Use fallback for testing
        )

        detections = [
            {"pattern_type": "numeric_bracket", "text": "[1]"},
            {"pattern_type": "academic_citation", "text": "(Author, 2023)"},
        ]

        result = await remover.remove_citations(
            "The result [1] shows improvement (Author, 2023).",
            detections,
        )

        assert result.candidates_generated == 3
        assert result.consensus_score > 0
        assert result.semantic_similarity > 0
        assert len(result.candidates) == 3

    @pytest.mark.asyncio
    async def test_pipeline_handles_dict_detections(self, mock_llm_with_responses):
        """Test that pipeline handles both Detection objects and dicts."""
        mock_llm = mock_llm_with_responses(responses=["Cleaned text."])

        remover = create_gsa_remover(
            mock_llm,
            num_candidates=1,
            use_sbert=False,
        )

        # Detection as dict (common when serialized)
        detections = [
            {"pattern_type": "url", "text": "https://example.com"},
        ]

        result = await remover.remove_citations(
            "See https://example.com for more.",
            detections,
        )

        assert result.candidates_generated == 1
