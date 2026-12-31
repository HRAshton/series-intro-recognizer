"""Host-side selection of lag candidates and correlation intervals."""
import numpy as np
from numpy.typing import NDArray
from typing import cast

from series_intro_recognizer.config import Config
from series_intro_recognizer.services.offset_scan import longest_sequence_with_gaps

FloatArray = NDArray[np.float32]


def _cluster_choice(rows: FloatArray, keys: FloatArray) -> FloatArray | None:
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    if not len(counts) or int(counts.max()) <= 1:
        return None
    mask = counts[inverse] == counts.max()
    return cast(FloatArray, rows[int(np.argmax(np.where(mask, rows[:, 2], -np.inf)))])


def best_offset_pair(rows: FloatArray, cfg: Config) -> FloatArray:
    """Match CuPy's exact-lag, bucketed-lag, then best-score preference."""
    if not cfg.correlator_always_choose_best_score:
        lags = rows[:, 1] - rows[:, 0]
        choice = _cluster_choice(rows, lags)
        if choice is not None:
            return choice
        tolerance = cfg.correlator_lag_tolerance_beats
        if tolerance > 0:
            choice = _cluster_choice(rows, np.rint(lags / tolerance))
            if choice is not None:
                return choice
    return cast(FloatArray, rows[int(np.argmax(rows[:, 2]))])


def find_correlation_offsets(values: FloatArray, cfg: Config) -> tuple[int, int] | None:
    """Apply the existing threshold and sequence rules to correlation values."""
    if not values.size or np.allclose(values, values[0], rtol=cfg.offset_searcher_similarity_too_close_coeff):
        return None
    limit = np.mean(values) + np.float32(2) * np.std(values)
    filtered = values[values < limit]
    if not filtered.size:
        return None
    threshold = np.max(filtered) / np.float32(2)
    start, end = longest_sequence_with_gaps(
        values > threshold, cfg.offset_calculator_max_gap_intervals,
        cfg.offset_calculator_min_continuous_positive_intervals,
        cfg.offset_calculator_max_ignored_trailing_positive_intervals,
    )
    if start < 0:
        return None
    return start, min(end + 1, values.size)
