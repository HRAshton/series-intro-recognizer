import os

import numpy as np
import pytest

from series_intro_recognizer.backends.host_selection import (
    best_offset_pair,
    find_correlation_offsets,
)
from series_intro_recognizer.config import Config


def test_host_selection_prefers_repeated_lag() -> None:
    rows = np.array([[0, 10, .5], [100, 110, .7], [200, 500, .9]], dtype=np.float32)
    np.testing.assert_array_equal(best_offset_pair(rows, Config()), rows[1])


def test_host_selection_rejects_empty_and_constant_correlations() -> None:
    cfg = Config.preset_anime_ending()
    assert find_correlation_offsets(np.array([], dtype=np.float32), cfg) is None
    assert find_correlation_offsets(np.ones(20, dtype=np.float32), cfg) is None


@pytest.mark.skipif(os.getenv('SIR_TEST_OPENCL') != '1', reason='requires an OpenCL device and optional dependencies')
def test_vkfft_correlations_match_cupy() -> None:
    import cupy as cp  # type: ignore

    from series_intro_recognizer.backends.cupy.async_correlator import (
        correlation_with_async_moving_window,
    )
    from series_intro_recognizer.backends.cupy.sync_correlator import (
        correlation_with_sync_moving_window,
    )
    from series_intro_recognizer.backends.vkfft.backend import VkFFTBackend

    cfg = Config(rate=256, async_correlator_segment_secs=.5, min_intro_length_secs=1, precision_secs=.125)
    rng = np.random.default_rng(15)
    a = rng.standard_normal(521).astype(np.float32)
    b = rng.standard_normal(601).astype(np.float32)
    backend = VkFFTBackend(platform_index=int(os.getenv('SIR_OPENCL_PLATFORM', '0')))
    try:
        async_expected = cp.asnumpy(correlation_with_async_moving_window(cp.asarray(a), cp.asarray(b), cfg))
        async_actual = backend.fft.async_correlations(a, b, cfg.min_segment_length_beats, cfg.rate)
        np.testing.assert_array_equal(async_actual[:, :2], async_expected[:, :2])
        np.testing.assert_allclose(async_actual[:, 2], async_expected[:, 2], rtol=3e-5, atol=3e-5)
        sync_expected = cp.asnumpy(correlation_with_sync_moving_window(cp.asarray(a), cp.asarray(b), cfg))
        sync_actual = backend.fft.sync_correlations(a, b, cfg.precision_beats)
        np.testing.assert_allclose(sync_actual, sync_expected, rtol=3e-5, atol=3e-5)
    finally:
        backend.release_cached_memory()


@pytest.mark.skipif(os.getenv('SIR_TEST_OPENCL') != '1', reason='requires an OpenCL device and optional dependencies')
def test_vkfft_reuses_plans_across_series_and_length_buckets() -> None:
    from series_intro_recognizer.backends.vkfft.backend import VkFFTBackend

    backend = VkFFTBackend(platform_index=int(os.getenv('SIR_OPENCL_PLATFORM', '0')))
    try:
        plan = backend.fft._get_async_plan(1370, 137)
        assert plan.length >= 1371
        backend.finish_series()
        assert backend.fft._get_async_plan(1371, 137) is plan
        backend.release_cached_memory()
        assert backend.fft.async_plan is None
        large = backend.fft._get_async_plan(10000, 137)
        assert backend.fft._get_async_plan(1370, 137) is not large
    finally:
        backend.release_cached_memory()
