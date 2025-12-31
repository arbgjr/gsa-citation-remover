"""Pytest fixtures for GSA citation remover tests."""

from dataclasses import dataclass
from typing import Any

import pytest

from gsa_citation_remover.models import GSAConfig, RemovalCandidate


@dataclass
class MockDetection:
    """Mock detection for testing."""

    pattern_type: str
    pattern_name: str
    text: str
    start: int
    end: int
    confidence: float
    priority: str


class MockLLMProvider:
    """Mock LLM provider for testing.

    NOTE: This mock is ONLY for unit tests, not production code.
    """

    def __init__(self, responses: list[str] | None = None):
        """Initialize with optional predefined responses."""
        self.responses = responses or []
        self.call_count = 0
        self.prompts: list[str] = []

    async def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> str:
        """Generate mock response."""
        self.prompts.append(prompt)
        self.call_count += 1

        if self.responses:
            # Cycle through responses
            idx = (self.call_count - 1) % len(self.responses)
            return self.responses[idx]

        # Default: return text with citations removed
        # Simple mock behavior for testing
        return "This is cleaned text without citations."


@pytest.fixture
def mock_llm_provider() -> MockLLMProvider:
    """Create a mock LLM provider."""
    return MockLLMProvider()


@pytest.fixture
def mock_llm_with_responses() -> type[MockLLMProvider]:
    """Factory for creating mock LLM with specific responses."""
    return MockLLMProvider


@pytest.fixture
def sample_detections() -> list[MockDetection]:
    """Sample detections for testing."""
    return [
        MockDetection(
            pattern_type="numeric_bracket",
            pattern_name="citation_bracket",
            text="[1]",
            start=10,
            end=13,
            confidence=0.95,
            priority="high",
        ),
        MockDetection(
            pattern_type="academic_citation",
            pattern_name="author_year",
            text="(Smith, 2023)",
            start=50,
            end=63,
            confidence=0.90,
            priority="high",
        ),
    ]


@pytest.fixture
def sample_text_with_citations() -> str:
    """Sample text with various citations."""
    return (
        "According to the study [1], machine learning has shown remarkable progress. "
        "Recent research (Smith, 2023) confirms these findings. "
        "Multiple sources [2][3] support this conclusion. "
        "As noted by Johnson et al. (2022), the results are significant."
    )


@pytest.fixture
def expected_cleaned_text() -> str:
    """Expected text after citation removal."""
    return (
        "According to the study, machine learning has shown remarkable progress. "
        "Recent research confirms these findings. "
        "Multiple sources support this conclusion. "
        "As noted, the results are significant."
    )


@pytest.fixture
def gsa_config() -> GSAConfig:
    """Default GSA configuration for testing."""
    return GSAConfig(
        num_candidates=3,  # Fewer candidates for faster tests
        generation_temperature=0.7,
        similarity_threshold=0.95,
        early_termination=True,
    )


@pytest.fixture
def sample_candidates() -> list[RemovalCandidate]:
    """Sample removal candidates for aggregation testing."""
    return [
        RemovalCandidate(
            cleaned_text="This is the cleaned text.",
            citations_removed=["[1]", "[2]"],
            removal_count=2,
        ),
        RemovalCandidate(
            cleaned_text="This is the cleaned text.",
            citations_removed=["[1]", "[2]"],
            removal_count=2,
        ),
        RemovalCandidate(
            cleaned_text="This is the cleaned text slightly different.",
            citations_removed=["[1]"],
            removal_count=1,
        ),
    ]


@pytest.fixture
def unanimous_candidates() -> list[RemovalCandidate]:
    """Candidates that all agree (for early termination testing)."""
    text = "This is the cleaned text without any citations."
    return [
        RemovalCandidate(
            cleaned_text=text,
            citations_removed=["[1]", "(Author, 2023)"],
            removal_count=2,
        )
        for _ in range(3)
    ]