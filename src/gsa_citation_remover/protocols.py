"""Protocol definitions for GSA citation removal."""

from typing import Any, Protocol

from gsa_citation_remover.models import RemovalCandidate, RemovalResult


class LLMProviderProtocol(Protocol):
    """Protocol for LLM providers used in candidate generation."""

    async def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> str:
        """Generate text completion.

        Args:
            prompt: The prompt to complete
            temperature: Sampling temperature (0.0 - 2.0)
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text
        """
        ...


class RemoverProtocol(Protocol):
    """Protocol for citation removal implementations."""

    async def remove_citations(
        self,
        text: str,
        detections: list[Any],
    ) -> RemovalResult:
        """Remove detected citations from text.

        Args:
            text: The text to clean
            detections: List of Detection objects from citation-detector

        Returns:
            RemovalResult with cleaned text and metadata
        """
        ...


class SemanticScorerProtocol(Protocol):
    """Protocol for semantic similarity scoring."""

    def compute_similarity(self, text1: str, text2: str) -> float:
        """Compute semantic similarity between two texts.

        Args:
            text1: First text
            text2: Second text

        Returns:
            Similarity score (0.0 - 1.0)
        """
        ...

    def compute_batch_similarity(self, reference: str, candidates: list[str]) -> list[float]:
        """Compute similarity between reference and multiple candidates.

        Args:
            reference: Reference text
            candidates: List of candidate texts

        Returns:
            List of similarity scores
        """
        ...


class AggregatorProtocol(Protocol):
    """Protocol for candidate aggregation."""

    def aggregate(self, candidates: list[RemovalCandidate]) -> tuple[str, float]:
        """Aggregate multiple candidates into a single result.

        Args:
            candidates: List of RemovalCandidate objects

        Returns:
            Tuple of (aggregated_text, consensus_score)
        """
        ...