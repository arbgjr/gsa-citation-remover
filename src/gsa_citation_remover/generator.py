"""Candidate generator for GSA citation removal.

Generates K diverse candidates using an LLM with high temperature.
Based on GSA (arXiv:2501.09498): Multiple diverse generators for robustness.
"""

import asyncio
from typing import Any

from gsa_citation_remover.exceptions import GenerationError
from gsa_citation_remover.models import GSAConfig, RemovalCandidate
from gsa_citation_remover.protocols import LLMProviderProtocol


class CandidateGenerator:
    """Generates diverse citation removal candidates using LLM.

    The generator creates K independent candidates using high temperature
    to maximize diversity. Each candidate attempts to remove citations
    while preserving semantic meaning.

    Attributes:
        llm_provider: LLM provider for text generation
        config: GSA configuration settings
    """

    REMOVAL_PROMPT = """You are a precise text editor. Your task is to remove citations and references from the following text while preserving ALL other content exactly as written.

RULES:
1. Remove citation markers like [1], [2], (Author, 2023), (1), etc.
2. Remove inline references like "according to Smith" or "as noted in"
3. Remove footnote markers like *, †, ‡
4. Remove URLs that are citations (not content URLs)
5. DO NOT change any other words, punctuation, or formatting
6. DO NOT add any new content
7. DO NOT summarize or paraphrase
8. Preserve the exact sentence structure after removal

TEXT TO CLEAN:
{text}

DETECTED CITATIONS TO REMOVE:
{detections}

OUTPUT (cleaned text only, no explanations):"""

    def __init__(
        self,
        llm_provider: LLMProviderProtocol,
        config: GSAConfig | None = None,
    ) -> None:
        """Initialize the candidate generator.

        Args:
            llm_provider: LLM provider implementing LLMProviderProtocol
            config: GSA configuration (uses defaults if None)
        """
        self.llm_provider = llm_provider
        self.config = config or GSAConfig()

    async def generate_candidates(
        self,
        text: str,
        detections: list[Any],
    ) -> list[RemovalCandidate]:
        """Generate K diverse candidates for citation removal.

        Args:
            text: Original text with citations
            detections: List of Detection objects from citation-detector

        Returns:
            List of RemovalCandidate objects

        Raises:
            GenerationError: If candidate generation fails
        """
        if not text.strip():
            return [RemovalCandidate(cleaned_text=text, citations_removed=[], removal_count=0)]

        if not detections:
            return [RemovalCandidate(cleaned_text=text, citations_removed=[], removal_count=0)]

        # Format detections for the prompt
        detection_texts = self._format_detections(detections)

        # Generate K candidates concurrently
        tasks = [
            self._generate_single_candidate(text, detection_texts, i)
            for i in range(self.config.num_candidates)
        ]

        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
        except Exception as e:
            raise GenerationError(f"Failed to generate candidates: {e}") from e

        # Process results, filtering out failures
        candidates = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                # Log but don't fail - we may have enough successful candidates
                continue
            if result:
                candidates.append(result)

        if not candidates:
            raise GenerationError("All candidate generations failed")

        return candidates

    async def _generate_single_candidate(
        self,
        text: str,
        detection_texts: str,
        candidate_index: int,
    ) -> RemovalCandidate:
        """Generate a single removal candidate.

        Args:
            text: Original text
            detection_texts: Formatted detection information
            candidate_index: Index of this candidate (for logging)

        Returns:
            RemovalCandidate with cleaned text
        """
        prompt = self.REMOVAL_PROMPT.format(
            text=text,
            detections=detection_texts,
        )

        try:
            cleaned_text = await self.llm_provider.generate(
                prompt=prompt,
                temperature=self.config.generation_temperature,
                max_tokens=self.config.max_tokens,
            )

            # Extract citations that were removed
            citations_removed = self._extract_removed_citations(text, cleaned_text)

            return RemovalCandidate(
                cleaned_text=cleaned_text.strip(),
                citations_removed=citations_removed,
                removal_count=len(citations_removed),
            )
        except Exception as e:
            raise GenerationError(f"Candidate {candidate_index} generation failed: {e}") from e

    def _format_detections(self, detections: list[Any]) -> str:
        """Format detections for inclusion in prompt.

        Args:
            detections: List of Detection objects

        Returns:
            Formatted string describing detections
        """
        lines = []
        for det in detections:
            # Handle both Detection objects and dicts
            if hasattr(det, "text"):
                text = det.text
                pattern_type = getattr(det, "pattern_type", "unknown")
                if hasattr(pattern_type, "value"):
                    pattern_type = pattern_type.value
            elif isinstance(det, dict):
                text = det.get("text", "")
                pattern_type = det.get("pattern_type", "unknown")
            else:
                continue

            lines.append(f"- '{text}' (type: {pattern_type})")

        return "\n".join(lines) if lines else "No specific citations detected"

    def _extract_removed_citations(
        self,
        original: str,
        cleaned: str,
    ) -> list[str]:
        """Extract list of citations that were removed.

        Args:
            original: Original text
            cleaned: Cleaned text

        Returns:
            List of citation strings that were removed
        """
        # Simple approach: find substrings in original not in cleaned
        # This is a heuristic - the actual removed citations come from detections
        removed = []

        # Common citation patterns to check
        import re

        patterns = [
            r"\[\d+\]",  # [1], [2], etc.
            r"\(\d+\)",  # (1), (2), etc.
            r"\([A-Z][a-z]+(?:\s+(?:et\s+al\.?|&\s+[A-Z][a-z]+))?,\s*\d{4}\)",  # (Author, 2023)
        ]

        for pattern in patterns:
            matches = re.findall(pattern, original)
            for match in matches:
                if match not in cleaned:
                    removed.append(match)

        return removed