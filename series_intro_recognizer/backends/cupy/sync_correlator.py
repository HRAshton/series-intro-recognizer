import logging

import cupy as cp  # type: ignore
from cupyx.scipy.fft import next_fast_len  # type: ignore

from series_intro_recognizer.backends.cupy.types import GpuFloatArray, GpuStack
from series_intro_recognizer.config import Config
from series_intro_recognizer.helpers.telemetry import telemetry

logger = logging.getLogger(__name__)


def _normalize_fragments(fragments: GpuFloatArray) -> GpuFloatArray:
    mean = cp.mean(fragments, axis=1, keepdims=True)
    std = cp.std(fragments, axis=1, keepdims=True)
    centered = fragments - mean
    mask = std > 1e-8
    zero = cp.asarray(0, dtype=fragments.dtype)
    return cp.where(mask, centered / std, zero)


def _correlation_with_sync_moving_window(audio1: GpuFloatArray, audio2: GpuFloatArray, cfg: Config) \
    -> GpuStack[GpuFloatArray, GpuFloatArray, None]:
    if cp.get_array_module(audio1) != cp or cp.get_array_module(audio2) != cp:
        raise ValueError('audios must be on GPU')

    if audio1.shape[0] > audio2.shape[0]:
        raise ValueError('audio2 must not be shorter than audio1')

    num_frames = audio1.shape[0] // cfg.precision_beats

    offsets = cp.arange(num_frames) * cfg.precision_beats
    if num_frames == 0:
        return cp.empty((0, 2), dtype=cp.float32)

    size = cfg.precision_beats
    nfft = next_fast_len(2 * size - 1)
    peaks = []
    # Bound temporary FFT storage for long aligned recordings.
    for start in range(0, num_frames, 8):
        indices = offsets[start:start + 8, None] + cp.arange(size)
        fragments1 = _normalize_fragments(audio1[indices])
        fragments2 = _normalize_fragments(audio2[indices])
        corr = cp.fft.irfft(cp.fft.rfft(fragments1, n=nfft, axis=-1) *
                            cp.fft.rfft(fragments2[:, ::-1], n=nfft, axis=-1), n=nfft, axis=-1)
        peaks.append(cp.max(corr[:, :2 * size - 1], axis=-1))

    max_correlations = cp.concatenate(peaks)
    results = cp.stack((offsets, max_correlations), axis=-1, dtype=cp.float32)

    return results


def correlation_with_sync_moving_window(audio1: GpuFloatArray, audio2: GpuFloatArray, cfg: Config) \
    -> GpuStack[GpuFloatArray, GpuFloatArray, None]:
    with telemetry.measure('sync_correlator'):
        return _correlation_with_sync_moving_window(audio1, audio2, cfg)
