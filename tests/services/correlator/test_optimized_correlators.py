from typing import Any

import cupy as cp  # type: ignore
import numpy as np
import pytest

from series_intro_recognizer.backends.cupy.async_correlator import (
    correlation_with_async_moving_window,
)
from series_intro_recognizer.backends.cupy.offsets_calculator import (
    _longest_sequence_with_gaps,
)
from series_intro_recognizer.backends.cupy.sync_correlator import (
    _normalize_fragments,
    correlation_with_sync_moving_window,
)
from series_intro_recognizer.config import Config


@pytest.mark.parametrize('length,second_length', [(128, 168), (139, 179), (256, 256), (128, 32)])
@pytest.mark.parametrize('dtype', [cp.float32, cp.float64])
def test_async_matches_individual_correlations(length: int, second_length: int, dtype: Any) -> None:
    cfg = Config(rate=128, async_correlator_segment_secs=0.5, min_intro_length_secs=1)
    rng = cp.random.default_rng(17)
    a = rng.standard_normal(length).astype(dtype)
    b = rng.standard_normal(second_length).astype(dtype)
    size = cfg.min_segment_length_beats
    indices = cp.arange((length + size - 1) // size) * size
    fragments = a[indices[:, None] + cp.arange(size)]
    correlations = cp.array([cp.correlate(b, fragment, mode='valid') for fragment in fragments])
    expected = cp.stack((indices, cp.argmax(correlations, axis=1), cp.max(correlations, axis=1)),
                        axis=-1, dtype=cp.float32)
    actual = correlation_with_async_moving_window(a, b, cfg)
    np.testing.assert_array_equal(cp.asnumpy(actual[:, :2]), cp.asnumpy(expected[:, :2]))
    np.testing.assert_allclose(cp.asnumpy(actual[:, 2]), cp.asnumpy(expected[:, 2]), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize('dtype', [cp.float32, cp.float64])
def test_sync_matches_individual_correlations(dtype: Any) -> None:
    cfg = Config(rate=128, async_correlator_segment_secs=0.5, min_intro_length_secs=1, precision_secs=0.25)
    rng = cp.random.default_rng(42)
    a = rng.standard_normal(521).astype(dtype)
    b = rng.standard_normal(540).astype(dtype)
    size = cfg.precision_beats
    frames = a.size // size
    x = _normalize_fragments(a[:frames * size].reshape(frames, size))
    y = _normalize_fragments(b[:frames * size].reshape(frames, size))
    peaks = cp.array([cp.max(cp.correlate(i, j, mode='full')) for i, j in zip(x, y)])
    expected = cp.stack((cp.arange(frames) * size, peaks), axis=-1, dtype=cp.float32)
    np.testing.assert_allclose(cp.asnumpy(correlation_with_sync_moving_window(a, b, cfg)),
                               cp.asnumpy(expected), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize('values,gap,minimum,ignored,expected', [
    ([], 1, 2, 0, (-1, -1)),
    ([0, 1, 1, 0, 1, 1, 0, 0], 1, 2, 0, (1, 5)),
    ([0, 1, 0, 0, 1, 1], 1, 2, 0, (4, 5)),
    ([1, 1, 0, 1, 0, 0, 1, 1], 1, 2, 1, (0, 1)),
    ([1, 0, 0, 1, 0, 0], 1, 2, 0, (-1, -1)),
])
def test_longest_sequence_on_cpu(values: list[int], gap: int, minimum: int,
                                 ignored: int, expected: tuple[int, int]) -> None:
    assert _longest_sequence_with_gaps(cp.asarray(values, dtype=cp.bool_), gap, minimum, ignored) == expected
