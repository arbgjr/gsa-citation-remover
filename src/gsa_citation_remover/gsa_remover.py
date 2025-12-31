"""Main GSA citation remover orchestrator.

Coordinates the full GSA pipeline:
1. Generate K diverse candidates
2. Aggregate via voting
3. Validate semantic similarity
4. Return final result

Based on:
- GSA (arXiv:2501.09498): K diverse generators + voting aggregation
- Self-Correction Paradigms (arXiv:2511.09381): Frontloaded gains, semantic drift detection
"""

import time
from typing import Any

from gsa_citation_remover.aggregator import VotingAggregator
from gsa_citation_remover.exceptions import RemovalError, SemanticScoringError
from gsa_citation_remover.generator import CandidateGenerator
from gsa_citation_remover.models import GSAConfig, RemovalResult
from gsa_citation_remover.protocols import (
    AggregatorProtocol,
    LLMProviderProtocol,
    RemoverProtocol,
    SemanticScorerProtocol,
)
from gsa_citation_remover.semantic_scorer import FallbackSemanticScorer, SBERTSemanticScorer


class GSARemover(RemoverProtocol):
    """Main GSA citation removal orchestrator.

    Implements the full GSA pipeline for removing citations from text
    while preserving semantic meaning. Uses K diverse candidate generation,
    voting-based aggregation, and semantic similarity validation.

    Attributes:
        config: GSA configuration settings
        generator: Candidate generator component
        aggregator: Voting aggregator component
        scorer: Semantic similarity scorer
    """

    def __init__(
        self,
        llm_provider: LLMProviderProtocol,
        config: GSAConfig | None = None,
        aggregator: AggregatorProtocol | None = None,
        scorer: SemanticScorerProtocol | None = None,
    ) -> None:
        """Initialize the GSA remover.

        Args:
            llm_provider: LLM provider for candidate generation
            config: GSA configuration (uses defaults if None)
            aggregator: Custom aggregator (uses VotingAggregator if None)
            scorer: Custom scorer (uses SBERTSemanticScorer if None)
        """
        self.config = config or GSAConfig()
        self.generator = CandidateGenerator(llm_provider, self.config)
        self.aggregator = aggregator or VotingAggregator()
        self.scorer = scorer or self._create_scorer()

    def _create_scorer(self) -> SemanticScorerProtocol:
        """Create semantic scorer with fallback.

        Returns:
            SBERT scorer if available, otherwise fallback scorer
        """
        try:
            scorer = SBERTSemanticScorer()
            # Try to load model to verify it works
            scorer._ensure_model_loaded()
            return scorer
        except SemanticScoringError:
            # Fall back to lexical similarity
            return FallbackSemanticScorer()

    async def remove_citations(
        self,
        text: str,
        detections: list[Any],
    ) -> RemovalResult:
        """Remove detected citations from text using GSA.

        The full pipeline:
        1. Generate K diverse candidates using LLM
        2. Aggregate candidates via character-level voting
        3. Compute semantic similarity to original
        4. Return result with metadata

        Args:
            text: The text to clean
            detections: List of Detection objects from citation-detector

        Returns:
            RemovalResult with cleaned text and metadata

        Raises:
            RemovalError: If citation removal fails
        """
        start_time = time.time()

        # Handle empty input
        if not text.strip():
            return RemovalResult(
                original_text=text,
                final_text=text,
                candidates_generated=0,
                consensus_score=1.0,
                semantic_similarity=1.0,
                processing_time_ms=0.0,
                success=True,
                candidates=[],
            )

        # Handle no detections
        if not detections:
            return RemovalResult(
                original_text=text,
                final_text=text,
                candidates_generated=0,
                consensus_score=1.0,
                semantic_similarity=1.0,
                processing_time_ms=(time.time() - start_time) * 1000,
                success=True,
                candidates=[],
            )

        try:
            # Step 1: Generate K diverse candidates
            candidates = await self.generator.generate_candidates(text, detections)

            # Early termination: Check if all candidates agree
            if self.config.early_termination:
                unique_texts = set(c.cleaned_text for c in candidates)
                if len(unique_texts) == 1:
                    final_text = candidates[0].cleaned_text
                    similarity = self.scorer.compute_similarity(text, final_text)
                    return RemovalResult(
                        original_text=text,
                        final_text=final_text,
                        candidates_generated=len(candidates),
                        consensus_score=1.0,
                        semantic_similarity=similarity,
                        processing_time_ms=(time.time() - start_time) * 1000,
                        success=similarity >= self.config.similarity_threshold,
                        candidates=candidates,
                    )

            # Step 2: Aggregate via voting
            final_text, consensus_score = self.aggregator.aggregate(candidates)

            # Step 3: Compute semantic similarity
            semantic_similarity = self.scorer.compute_similarity(text, final_text)

            # Step 4: Determine success
            success = (
                semantic_similarity >= self.config.similarity_threshold
                and consensus_score >= 0.5
            )

            processing_time_ms = (time.time() - start_time) * 1000

            return RemovalResult(
                original_text=text,
                final_text=final_text,
                candidates_generated=len(candidates),
                consensus_score=consensus_score,
                semantic_similarity=semantic_similarity,
                processing_time_ms=processing_time_ms,
                success=success,
                candidates=candidates,
            )

        except Exception as e:
            raise RemovalError(f"Citation removal failed: {e}") from e

    async def remove_citations_simple(
        self,
        text: str,
        detections: list[Any],
    ) -> str:
        """Simplified interface that returns only the cleaned text.

        Args:
            text: The text to clean
            detections: List of Detection objects

        Returns:
            Cleaned text with citations removed

        Raises:
            RemovalError: If removal fails
        """
        result = await self.remove_citations(text, detections)
        return result.final_text

    def get_config(self) -> GSAConfig:
        """Get current configuration.

        Returns:
            Current GSAConfig
        """
        return self.config

    def update_config(self, **kwargs) -> None:
        """Update configuration parameters.

        Args:
            **kwargs: Configuration parameters to update
        """
        current_dict = {
            "num_candidates": self.config.num_candidates,
            "generation_temperature": self.config.generation_temperature,
            "aggregation_temperature": self.config.aggregation_temperature,
            "similarity_threshold": self.config.similarity_threshold,
            "early_termination": self.config.early_termination,
            "max_tokens": self.config.max_tokens,
        }
        current_dict.update(kwargs)
        self.config = GSAConfig(**current_dict)
        # Update generator config too
        self.generator.config = self.config


def create_gsa_remover(
    llm_provider: LLMProviderProtocol,
    num_candidates: int = 5,
    generation_temperature: float = 0.7,
    similarity_threshold: float = 0.95,
    use_sbert: bool = True,
) -> GSARemover:
    """Factory function to create a configured GSARemover.

    Args:
        llm_provider: LLM provider for generation
        num_candidates: Number of diverse candidates (K)
        generation_temperature: Temperature for diverse generation
        similarity_threshold: Minimum semantic similarity required
        use_sbert: Whether to use SBERT for similarity (True) or fallback (False)

    Returns:
        Configured GSARemover instance
    """
    config = GSAConfig(
        num_candidates=num_candidates,
        generation_temperature=generation_temperature,
        similarity_threshold=similarity_threshold,
    )

    scorer: SemanticScorerProtocol
    if use_sbert:
        try:
            scorer = SBERTSemanticScorer()
            scorer._ensure_model_loaded()
        except SemanticScoringError:
            scorer = FallbackSemanticScorer()
    else:
        scorer = FallbackSemanticScorer()

    return GSARemover(
        llm_provider=llm_provider,
        config=config,
        scorer=scorer,
    )