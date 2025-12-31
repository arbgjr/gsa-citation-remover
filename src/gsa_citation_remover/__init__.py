"""
GSA Citation Remover - Generative Self-Aggregation for citation removal.

This package implements GSA (Generative Self-Aggregation) for removing citations
from LLM-generated text while preserving semantic meaning.

Based on research:
- GSA (arXiv:2501.09498): K diverse generators + voting aggregation
- Self-Correction Paradigms (arXiv:2511.09381): Frontloaded gains, semantic drift
"""

__version__ = "1.0.0"

from gsa_citation_remover.models import GSAConfig, RemovalCandidate, RemovalResult
from gsa_citation_remover.protocols import (
    AggregatorProtocol,
    LLMProviderProtocol,
    RemoverProtocol,
    SemanticScorerProtocol,
)
from gsa_citation_remover.exceptions import (
    AggregationError,
    GenerationError,
    RemovalError,
    SemanticScoringError,
)
from gsa_citation_remover.generator import CandidateGenerator
from gsa_citation_remover.aggregator import VotingAggregator
from gsa_citation_remover.semantic_scorer import FallbackSemanticScorer, SBERTSemanticScorer
from gsa_citation_remover.gsa_remover import GSARemover, create_gsa_remover

__all__ = [
    # Version
    "__version__",
    # Models
    "GSAConfig",
    "RemovalCandidate",
    "RemovalResult",
    # Protocols
    "AggregatorProtocol",
    "LLMProviderProtocol",
    "RemoverProtocol",
    "SemanticScorerProtocol",
    # Exceptions
    "AggregationError",
    "GenerationError",
    "RemovalError",
    "SemanticScoringError",
    # Components
    "CandidateGenerator",
    "VotingAggregator",
    "SBERTSemanticScorer",
    "FallbackSemanticScorer",
    # Main
    "GSARemover",
    "create_gsa_remover",
]