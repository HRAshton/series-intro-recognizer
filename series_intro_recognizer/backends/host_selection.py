"""NumPy selection and interval extraction for host-side backends."""
from typing import cast

import numpy as np
from numpy.typing import NDArray

from series_intro_recognizer.backends.selection import (
    positive_correlations,
    select_offset_pair,
)
from series_intro_recognizer.config import Config
from series_intro_recognizer.services.offset_scan import longest_sequence_with_gaps

FloatArray = NDArray[np.float32]


def best_offset_pair(rows: FloatArray, cfg: Config) -> FloatArray:
    return cast(FloatArray, select_offset_pair(rows, cfg, np))


def find_correlation_offsets(values: FloatArray, cfg: Config) -> tuple[int, int] | None:
    mask = positive_correlations(values, cfg, np)
    if mask is None:
        return None
    start, end = longest_sequence_with_gaps(
        mask, cfg.offset_calculator_max_gap_intervals,
        cfg.offset_calculator_min_continuous_positive_intervals,
        cfg.offset_calculator_max_ignored_trailing_positive_intervals,
    )
    if start < 0:
        return None
    return start, min(end + 1, values.size)
