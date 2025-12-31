"""Exceptions for GSA citation removal."""


class GSARemoverError(Exception):
    """Base exception for GSA remover errors."""


class RemovalError(GSARemoverError):
    """Raised when citation removal fails."""


class GenerationError(GSARemoverError):
    """Raised when candidate generation fails."""


class AggregationError(GSARemoverError):
    """Raised when candidate aggregation fails."""


class SemanticScoringError(GSARemoverError):
    """Raised when semantic scoring fails."""