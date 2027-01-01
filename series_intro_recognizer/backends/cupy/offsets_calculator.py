import logging

import cupy as cp  # type: ignore

from series_intro_recognizer.backends.cupy.types import GpuFloatArray
from series_intro_recognizer.backends.selection import positive_correlations
from series_intro_recognizer.config import Config
from series_intro_recognizer.helpers.telemetry import telemetry
from series_intro_recognizer.services.offset_scan import longest_sequence_with_gaps

logger = logging.getLogger(__name__)

def _longest_sequence_with_gaps(
        arr: GpuFloatArray,
        max_gap_length: int,
        min_continuous_length: int,
        max_ignored_trailing_length: int) -> tuple[int, int]:
    """Find the longest qualifying run on CPU, allowing short gaps."""
    return longest_sequence_with_gaps(cp.asnumpy(arr), max_gap_length, min_continuous_length,
                                      max_ignored_trailing_length)


def _find_offsets(corr_values: GpuFloatArray, cfg: Config) -> tuple[int, int] | None:
    bools = positive_correlations(corr_values, cfg, cp)
    if bools is None:
        return None

    start, end = _longest_sequence_with_gaps(
        bools,
        cfg.offset_calculator_max_gap_intervals,
        cfg.offset_calculator_min_continuous_positive_intervals,
        cfg.offset_calculator_max_ignored_trailing_positive_intervals,
    )

    if start < 0:
        logger.warning('No correlation sequence contains enough continuous positive values. Skipping.')
        return None

    # Try to include the next element, because the end is exclusive
    # However, it would be incorrect if the end is at the last element,
    # so we need to check if it is the case.
    return start, min(end + 1, corr_values.size)


def find_offsets(corr_values: GpuFloatArray, cfg: Config) -> tuple[int, int] | None:
    with telemetry.measure('find_offsets'):
        return _find_offsets(corr_values, cfg)
