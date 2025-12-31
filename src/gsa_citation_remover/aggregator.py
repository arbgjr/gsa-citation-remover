"""Voting aggregator for GSA citation removal.

Implements character-level voting to aggregate multiple candidates
into a single consensus result.

Based on GSA (arXiv:2501.09498): Voting-based aggregation for robustness.
"""

from collections import Counter

from gsa_citation_remover.exceptions import AggregationError
from gsa_citation_remover.models import RemovalCandidate
from gsa_citation_remover.protocols import AggregatorProtocol


class VotingAggregator(AggregatorProtocol):
    """Aggregates multiple candidates using character-level voting.

    The aggregator uses a majority voting scheme at the character level
    to produce a consensus result. This helps filter out hallucinations
    and inconsistent removals.

    Attributes:
        min_consensus_ratio: Minimum ratio of candidates that must agree
    """

    def __init__(self, min_consensus_ratio: float = 0.5) -> None:
        """Initialize the voting aggregator.

        Args:
            min_consensus_ratio: Minimum ratio for character consensus (0.0-1.0)
        """
        if not 0.0 <= min_consensus_ratio <= 1.0:
            raise ValueError("min_consensus_ratio must be between 0.0 and 1.0")
        self.min_consensus_ratio = min_consensus_ratio

    def aggregate(self, candidates: list[RemovalCandidate]) -> tuple[str, float]:
        """Aggregate multiple candidates into a single consensus result.

        Uses character-level voting where each position votes for the
        most common character across all candidates.

        Args:
            candidates: List of RemovalCandidate objects

        Returns:
            Tuple of (aggregated_text, consensus_score)

        Raises:
            AggregationError: If aggregation fails
        """
        if not candidates:
            raise AggregationError("No candidates to aggregate")

        if len(candidates) == 1:
            return candidates[0].cleaned_text, 1.0

        texts = [c.cleaned_text for c in candidates]

        # Check for unanimous agreement (common case)
        if len(set(texts)) == 1:
            return texts[0], 1.0

        try:
            aggregated, score = self._character_level_voting(texts)
            return aggregated, score
        except Exception as e:
            raise AggregationError(f"Character-level voting failed: {e}") from e

    def _character_level_voting(self, texts: list[str]) -> tuple[str, float]:
        """Perform character-level majority voting.

        Args:
            texts: List of candidate texts

        Returns:
            Tuple of (consensus_text, consensus_score)
        """
        if not texts:
            return "", 0.0

        # Normalize texts for comparison
        normalized = [self._normalize_text(t) for t in texts]

        # Find the median length to handle length variations
        lengths = sorted(len(t) for t in normalized)
        target_length = lengths[len(lengths) // 2]

        # Pad or truncate texts to target length
        padded = []
        for text in normalized:
            if len(text) < target_length:
                # Pad with spaces
                padded.append(text + " " * (target_length - len(text)))
            else:
                padded.append(text[:target_length])

        # Vote at each character position
        result_chars = []
        total_agreement = 0
        num_candidates = len(padded)

        for pos in range(target_length):
            chars_at_pos = [t[pos] for t in padded]
            counter = Counter(chars_at_pos)
            most_common_char, count = counter.most_common(1)[0]

            # Check if majority agrees
            agreement_ratio = count / num_candidates
            if agreement_ratio >= self.min_consensus_ratio:
                result_chars.append(most_common_char)
                total_agreement += agreement_ratio
            else:
                # Use the most common anyway but note disagreement
                result_chars.append(most_common_char)
                total_agreement += agreement_ratio

        # Calculate overall consensus score
        consensus_score = total_agreement / target_length if target_length > 0 else 1.0

        # Clean up result
        result = "".join(result_chars).strip()

        return result, min(consensus_score, 1.0)

    def _normalize_text(self, text: str) -> str:
        """Normalize text for comparison.

        Args:
            text: Input text

        Returns:
            Normalized text
        """
        # Normalize whitespace
        import re

        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def compute_agreement_matrix(
        self,
        candidates: list[RemovalCandidate],
    ) -> list[list[float]]:
        """Compute pairwise agreement between all candidates.

        Args:
            candidates: List of candidates

        Returns:
            Matrix of pairwise agreement scores
        """
        n = len(candidates)
        matrix = [[0.0] * n for _ in range(n)]

        for i in range(n):
            for j in range(n):
                if i == j:
                    matrix[i][j] = 1.0
                else:
                    text_i = candidates[i].cleaned_text
                    text_j = candidates[j].cleaned_text
                    matrix[i][j] = self._compute_text_similarity(text_i, text_j)

        return matrix

    def _compute_text_similarity(self, text1: str, text2: str) -> float:
        """Compute simple text similarity between two texts.

        Uses character-level Jaccard similarity as a fast approximation.

        Args:
            text1: First text
            text2: Second text

        Returns:
            Similarity score (0.0-1.0)
        """
        if text1 == text2:
            return 1.0

        if not text1 or not text2:
            return 0.0

        # Use character n-grams for comparison
        n = 3  # trigrams
        ngrams1 = set(text1[i : i + n] for i in range(len(text1) - n + 1))
        ngrams2 = set(text2[i : i + n] for i in range(len(text2) - n + 1))

        if not ngrams1 or not ngrams2:
            return 0.0

        intersection = len(ngrams1 & ngrams2)
        union = len(ngrams1 | ngrams2)

        return intersection / union if union > 0 else 0.0