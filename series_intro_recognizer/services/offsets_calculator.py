import logging

import cupy as cp  # type: ignore

from series_intro_recognizer.config import Config
from series_intro_recognizer.helpers.telemetry import telemetry
from series_intro_recognizer.tp.tp import GpuFloatArray, GpuFloat

logger = logging.getLogger(__name__)

def _get_threshold(corr_values: GpuFloatArray) -> GpuFloat | None:
    max_limit = cp.mean(corr_values) + 2 * cp.std(corr_values)
    filtered = corr_values[corr_values < max_limit]

    if filtered.shape[0] == 0:
        logger.debug('All correlations are above the maximum limit')
        return None

    return cp.max(filtered) / 2


def _longest_sequence_with_gaps(
        arr: GpuFloatArray,
        max_gap_length: int,
        min_continuous_length: int,
        max_ignored_trailing_length: int) -> tuple[int, int]:
    """Find the longest qualifying run on CPU, allowing short gaps."""
    values = cp.asnumpy(arr)
    start = end = before_end = best_start = best_end = -1
    run = max_run = before_max = last_run = gap = 0

    def candidate() -> tuple[int, int]:
        if max_ignored_trailing_length > 0 and before_end >= start and last_run <= max_ignored_trailing_length:
            return before_end, before_max
        return end, max_run

    for i, value in enumerate(values):
        if value:
            if start == -1:
                start = i
            if gap > 0:
                before_end, before_max, run = end, max_run, 0
            end = i
            run += 1
            last_run = run
            max_run = max(max_run, run)
            gap = 0
        elif start != -1:
            run = 0
            gap += 1
            if gap > max_gap_length:
                ce, cm = candidate()
                if cm >= min_continuous_length and (best_start == -1 or ce - start > best_end - best_start):
                    best_start, best_end = start, ce
                start = end = before_end = -1
                run = max_run = before_max = last_run = gap = 0
    ce, cm = candidate()
    if start != -1 and cm >= min_continuous_length and ce - start > best_end - best_start:
        best_start, best_end = start, ce
    return int(best_start), int(best_end)


def _find_offsets(corr_values: GpuFloatArray, cfg: Config) -> tuple[int, int] | None:
    if corr_values.size == 0:
        logger.warning('No correlation values provided. Skipping.')
        return None

    too_close = cp.allclose(corr_values, corr_values[0], rtol=cfg.offset_searcher_similarity_too_close_coeff)
    if too_close:
        logger.warning('The found correlations are too close to each other. Skipping.')
        return None

    threshold = _get_threshold(corr_values)
    if threshold is None:
        logger.warning('Could not determine a valid threshold for correlations. Skipping.')
        return None

    bools = cp.asarray(corr_values > threshold)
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
