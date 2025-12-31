# GSA Citation Remover

A Python package implementing **Generative Self-Aggregation (GSA)** for removing citations from LLM-generated text while preserving semantic meaning.

## Overview

GSA Citation Remover uses a multi-candidate generation and voting aggregation approach to reliably remove citations from text. This approach is based on research that shows:

1. **Multiple diverse candidates** (K generators with high temperature) provide robustness
2. **Voting-based aggregation** filters out hallucinations and inconsistencies
3. **Semantic similarity validation** ensures meaning preservation

### Research Foundation

- **GSA (arXiv:2501.09498)**: K diverse generators + voting aggregation for self-correction
- **Self-Correction Paradigms (arXiv:2511.09381)**: Frontloaded gains and semantic drift detection

## Installation

```bash
pip install gsa-citation-remover
```

Or with all optional dependencies:

```bash
pip install gsa-citation-remover[sbert]
```

## Quick Start

```python
import asyncio
from gsa_citation_remover import GSARemover, GSAConfig

# Your LLM provider must implement LLMProviderProtocol
class MyLLMProvider:
    async def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 2000) -> str:
        # Your LLM implementation
        ...

async def main():
    # Create remover with default configuration
    provider = MyLLMProvider()
    remover = GSARemover(provider)

    # Detections from citation-detector package
    detections = [
        {"pattern_type": "numeric_bracket", "text": "[1]", "start": 10, "end": 13}
    ]

    # Remove citations
    result = await remover.remove_citations(
        text="According to the study [1], the results are significant.",
        detections=detections
    )

    print(f"Original: {result.original_text}")
    print(f"Cleaned: {result.final_text}")
    print(f"Consensus: {result.consensus_score:.2f}")
    print(f"Similarity: {result.semantic_similarity:.2f}")

asyncio.run(main())
```

## Configuration

```python
from gsa_citation_remover import GSAConfig

config = GSAConfig(
    num_candidates=5,              # Number of diverse candidates (K)
    generation_temperature=0.7,     # Temperature for diverse generation
    aggregation_temperature=0.0,    # Temperature for aggregation (0 = greedy)
    similarity_threshold=0.95,      # Minimum semantic similarity required
    early_termination=True,         # Stop early if all candidates agree
    max_tokens=2000,                # Maximum tokens per candidate
)
```

## Components

### GSARemover

Main orchestrator that coordinates the full pipeline:

```python
from gsa_citation_remover import GSARemover

remover = GSARemover(
    llm_provider=my_provider,
    config=my_config,
    aggregator=custom_aggregator,  # Optional
    scorer=custom_scorer,           # Optional
)
```

### CandidateGenerator

Generates K diverse candidates using high-temperature LLM sampling:

```python
from gsa_citation_remover import CandidateGenerator

generator = CandidateGenerator(llm_provider, config)
candidates = await generator.generate_candidates(text, detections)
```

### VotingAggregator

Aggregates candidates using character-level voting:

```python
from gsa_citation_remover import VotingAggregator

aggregator = VotingAggregator(min_consensus_ratio=0.5)
final_text, consensus_score = aggregator.aggregate(candidates)
```

### Semantic Scorers

Two implementations for semantic similarity:

```python
from gsa_citation_remover import SBERTSemanticScorer, FallbackSemanticScorer

# SBERT-based (requires sentence-transformers)
scorer = SBERTSemanticScorer(model_name="all-MiniLM-L6-v2")

# Fallback (lexical similarity, no dependencies)
scorer = FallbackSemanticScorer(ngram_size=3)
```

## Factory Function

For quick setup:

```python
from gsa_citation_remover import create_gsa_remover

remover = create_gsa_remover(
    llm_provider=my_provider,
    num_candidates=5,
    generation_temperature=0.7,
    similarity_threshold=0.95,
    use_sbert=True,
)
```

## Result Structure

```python
@dataclass
class RemovalResult:
    original_text: str           # Input text
    final_text: str              # Cleaned text
    candidates_generated: int     # Number of candidates
    consensus_score: float        # Agreement score (0.0-1.0)
    semantic_similarity: float    # Similarity to original (0.0-1.0)
    processing_time_ms: float     # Processing time
    success: bool                 # Whether removal was successful
    candidates: list              # Individual candidates (for debugging)
```

## Protocol Interfaces

The package uses protocols for dependency injection:

```python
class LLMProviderProtocol(Protocol):
    async def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> str: ...

class SemanticScorerProtocol(Protocol):
    def compute_similarity(self, text1: str, text2: str) -> float: ...
    def compute_batch_similarity(self, reference: str, candidates: list[str]) -> list[float]: ...
```

## Integration with citation-detector

```python
from citation_detector import HybridDetector
from gsa_citation_remover import GSARemover

# First detect citations
detector = HybridDetector()
detections = detector.detect(text)

# Then remove them
remover = GSARemover(llm_provider)
result = await remover.remove_citations(text, detections)
```

## Error Handling

```python
from gsa_citation_remover import (
    RemovalError,
    GenerationError,
    AggregationError,
    SemanticScoringError,
)

try:
    result = await remover.remove_citations(text, detections)
except GenerationError as e:
    print(f"Candidate generation failed: {e}")
except AggregationError as e:
    print(f"Voting aggregation failed: {e}")
except SemanticScoringError as e:
    print(f"Semantic scoring failed: {e}")
except RemovalError as e:
    print(f"Citation removal failed: {e}")
```

## License

MIT License - see [LICENSE.md](LICENSE.md) for details.