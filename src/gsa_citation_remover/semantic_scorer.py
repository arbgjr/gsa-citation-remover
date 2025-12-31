"""Semantic similarity scorer using SBERT.

Computes semantic similarity between original and cleaned texts
to ensure meaning preservation during citation removal.

Based on Self-Correction Paradigms (arXiv:2511.09381): Semantic drift detection.
"""

import numpy as np
from numpy.typing import NDArray

from gsa_citation_remover.exceptions import SemanticScoringError
from gsa_citation_remover.protocols import SemanticScorerProtocol


class SBERTSemanticScorer(SemanticScorerProtocol):
    """Computes semantic similarity using Sentence-BERT.

    Uses the all-MiniLM-L6-v2 model for efficient semantic encoding
    and cosine similarity computation.

    Attributes:
        model: SentenceTransformer model instance
        model_name: Name of the SBERT model
    """

    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(self, model_name: str | None = None) -> None:
        """Initialize the semantic scorer.

        Args:
            model_name: SBERT model name (uses default if None)

        Raises:
            SemanticScoringError: If model loading fails
        """
        self.model_name = model_name or self.DEFAULT_MODEL
        self._model = None
        self._initialized = False

    def _ensure_model_loaded(self) -> None:
        """Ensure the SBERT model is loaded (lazy loading)."""
        if self._initialized:
            return

        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            self._initialized = True
        except ImportError as e:
            raise SemanticScoringError(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            ) from e
        except Exception as e:
            raise SemanticScoringError(f"Failed to load SBERT model '{self.model_name}': {e}") from e

    def compute_similarity(self, text1: str, text2: str) -> float:
        """Compute semantic similarity between two texts.

        Args:
            text1: First text
            text2: Second text

        Returns:
            Similarity score (0.0 - 1.0)

        Raises:
            SemanticScoringError: If similarity computation fails
        """
        if not text1.strip() or not text2.strip():
            return 0.0

        if text1 == text2:
            return 1.0

        try:
            self._ensure_model_loaded()

            # Encode both texts
            embeddings = self._model.encode([text1, text2], convert_to_numpy=True)

            # Compute cosine similarity
            similarity = self._cosine_similarity(embeddings[0], embeddings[1])

            # Ensure result is in [0, 1] range
            return float(max(0.0, min(1.0, similarity)))

        except SemanticScoringError:
            raise
        except Exception as e:
            raise SemanticScoringError(f"Failed to compute similarity: {e}") from e

    def compute_batch_similarity(
        self,
        reference: str,
        candidates: list[str],
    ) -> list[float]:
        """Compute similarity between reference and multiple candidates.

        More efficient than calling compute_similarity multiple times
        as it encodes all texts in a single batch.

        Args:
            reference: Reference text
            candidates: List of candidate texts

        Returns:
            List of similarity scores for each candidate

        Raises:
            SemanticScoringError: If batch computation fails
        """
        if not candidates:
            return []

        if not reference.strip():
            return [0.0] * len(candidates)

        try:
            self._ensure_model_loaded()

            # Encode reference and all candidates together
            all_texts = [reference] + candidates
            embeddings = self._model.encode(all_texts, convert_to_numpy=True)

            ref_embedding = embeddings[0]
            candidate_embeddings = embeddings[1:]

            # Compute similarities
            similarities = []
            for cand_embedding in candidate_embeddings:
                sim = self._cosine_similarity(ref_embedding, cand_embedding)
                similarities.append(float(max(0.0, min(1.0, sim))))

            return similarities

        except SemanticScoringError:
            raise
        except Exception as e:
            raise SemanticScoringError(f"Failed to compute batch similarity: {e}") from e

    def _cosine_similarity(
        self,
        vec1: NDArray[np.float32],
        vec2: NDArray[np.float32],
    ) -> float:
        """Compute cosine similarity between two vectors.

        Args:
            vec1: First vector
            vec2: Second vector

        Returns:
            Cosine similarity (-1.0 to 1.0, normalized to 0.0-1.0)
        """
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        # Cosine similarity is in [-1, 1], normalize to [0, 1]
        cos_sim = dot_product / (norm1 * norm2)
        return (cos_sim + 1) / 2

    def get_model_info(self) -> dict:
        """Get information about the loaded model.

        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.model_name,
            "initialized": self._initialized,
            "embedding_dimension": (
                self._model.get_sentence_embedding_dimension()
                if self._initialized and self._model
                else None
            ),
        }


class FallbackSemanticScorer(SemanticScorerProtocol):
    """Fallback scorer using simple lexical similarity.

    Used when SBERT is not available or fails to load.
    Uses character n-gram based Jaccard similarity.
    """

    def __init__(self, ngram_size: int = 3) -> None:
        """Initialize fallback scorer.

        Args:
            ngram_size: Size of character n-grams for comparison
        """
        self.ngram_size = ngram_size

    def compute_similarity(self, text1: str, text2: str) -> float:
        """Compute lexical similarity between two texts.

        Args:
            text1: First text
            text2: Second text

        Returns:
            Similarity score (0.0 - 1.0)
        """
        if not text1.strip() or not text2.strip():
            return 0.0

        if text1 == text2:
            return 1.0

        ngrams1 = self._get_ngrams(text1.lower())
        ngrams2 = self._get_ngrams(text2.lower())

        if not ngrams1 or not ngrams2:
            return 0.0

        intersection = len(ngrams1 & ngrams2)
        union = len(ngrams1 | ngrams2)

        return intersection / union if union > 0 else 0.0

    def compute_batch_similarity(
        self,
        reference: str,
        candidates: list[str],
    ) -> list[float]:
        """Compute similarity between reference and candidates.

        Args:
            reference: Reference text
            candidates: List of candidate texts

        Returns:
            List of similarity scores
        """
        return [self.compute_similarity(reference, cand) for cand in candidates]

    def _get_ngrams(self, text: str) -> set[str]:
        """Extract character n-grams from text.

        Args:
            text: Input text

        Returns:
            Set of n-gram strings
        """
        n = self.ngram_size
        if len(text) < n:
            return {text}
        return {text[i : i + n] for i in range(len(text) - n + 1)}