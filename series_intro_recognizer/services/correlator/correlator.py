"""Compatibility imports for the correlator module."""
from series_intro_recognizer.backends.cupy.correlator import (  # noqa: F401
    CrossCorrelationResult,
    _get_best_offsets_pair,
    calculate_correlation,
)
