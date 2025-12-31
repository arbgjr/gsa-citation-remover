"""Data models for GSA citation removal."""

from dataclasses import dataclass, field


@dataclass
class GSAConfig:
    """Configuration for GSA citation removal.

    Attributes:
        num_candidates: Number of diverse candidates to generate (K)
        generation_temperature: Temperature for diverse generation (higher = more diverse)
        aggregation_temperature: Temperature for aggregation (0 = greedy)
        similarity_threshold: Minimum semantic similarity required
        early_termination: Stop early if all candidates agree
        max_tokens: Maximum tokens per candidate
    """

    num_candidates: int = 5
    generation_temperature: float = 0.7
    aggregation_temperature: float = 0.0
    similarity_threshold: float = 0.95
    early_termination: bool = True
    max_tokens: int = 2000

    def __post_init__(self) -> None:
        """Validate configuration."""
        if self.num_candidates < 1:
            raise ValueError("num_candidates must be at least 1")
        if not 0.0 <= self.generation_temperature <= 2.0:
            raise ValueError("generation_temperature must be between 0.0 and 2.0")
        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0.0 and 1.0")


@dataclass
class RemovalCandidate:
    """A generated candidate for text with citations removed.

    Attributes:
        cleaned_text: The text with citations removed
        citations_removed: List of citation texts that were removed
        removal_count: Number of citations removed
    """

    cleaned_text: str
    citations_removed: list[str] = field(default_factory=list)
    removal_count: int = 0

    def __post_init__(self) -> None:
        """Calculate removal count if not provided."""
        if self.removal_count == 0 and self.citations_removed:
            self.removal_count = len(self.citations_removed)


@dataclass
class RemovalResult:
    """Final result after GSA voting and aggregation.

    Attributes:
        original_text: The original input text
        final_text: The final cleaned text
        candidates_generated: Number of candidates that were generated
        consensus_score: Agreement score among candidates (0.0 - 1.0)
        semantic_similarity: Similarity between original and final (0.0 - 1.0)
        processing_time_ms: Total processing time in milliseconds
        success: Whether removal was successful
        candidates: Individual candidates (for debugging)
    """

    original_text: str
    final_text: str
    candidates_generated: int
    consensus_score: float
    semantic_similarity: float
    processing_time_ms: float
    success: bool
    candidates: list[RemovalCandidate] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate result data."""
        if not 0.0 <= self.consensus_score <= 1.0:
            raise ValueError("consensus_score must be between 0.0 and 1.0")
        if not 0.0 <= self.semantic_similarity <= 1.0:
            raise ValueError("semantic_similarity must be between 0.0 and 1.0")

    @property
    def text_changed(self) -> bool:
        """Check if the text was actually modified."""
        return self.original_text != self.final_text

    @property
    def meets_similarity_threshold(self) -> bool:
        """Check if semantic similarity meets the default threshold (0.95)."""
        return self.semantic_similarity >= 0.95