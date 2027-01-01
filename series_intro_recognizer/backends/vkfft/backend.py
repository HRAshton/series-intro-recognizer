"""Optional VkFFT/OpenCL implementation of the correlation backend."""
import logging
import os
from typing import Any, cast

import numpy as np

from series_intro_recognizer.backends.host_selection import (
    FloatArray,
    best_offset_pair,
    find_correlation_offsets,
)
from series_intro_recognizer.backends.interface import PairOffsets
from series_intro_recognizer.backends.vkfft.opencl_fft import OpenCLFFT
from series_intro_recognizer.config import Config

logger = logging.getLogger(__name__)


class VkFFTBackend:
    """Use OpenCL for FFTs and NumPy for selection and interval calculations.

    With no platform index, device_index selects among GPUs from all platforms.
    With a platform index, it selects among that platform's devices.
    One instance owns its OpenCL queue and is intended for sequential use.
    """

    def __init__(self, platform_index: int | None = None, device_index: int = 0) -> None:
        self.fft = OpenCLFFT(platform_index, device_index)

    @property
    def device_name(self) -> str:
        return str(self.fft.device.name)

    def prepare_audio(self, audio: np.ndarray[Any, np.dtype[np.float64]]) -> FloatArray:
        if audio.shape[0] == 0:
            raise ValueError('Empty audio passed.')
        data = np.asarray(audio, dtype=np.float32)
        data = data - np.mean(data)
        with np.errstate(divide='ignore', invalid='ignore'):
            return cast(FloatArray, data / np.max(np.abs(data)))

    def sample_count(self, audio: FloatArray) -> int:
        return len(audio)

    def find_pair_offsets(self, idx1: int, audio1: FloatArray, idx2: int, audio2: FloatArray,
                          cfg: Config) -> PairOffsets | None:
        rows = self.fft.async_correlations(audio1, audio2, cfg.min_segment_length_beats, cfg.rate)
        best = best_offset_pair(rows, cfg)
        diff = np.float32(best[0] - best[1])
        length = min(len(audio1), len(audio2)) - abs(int(diff))
        if length <= 0:
            return None
        start1, start2 = max(0, int(diff)), max(0, -int(diff))
        a = audio1[start1:start1 + length]
        b = audio2[start2:start2 + length]
        if not len(a) or len(a) != len(b):
            return None
        offset1 = np.maximum(np.float32(0), diff / np.float32(cfg.rate))
        offset2 = np.maximum(np.float32(0), -diff / np.float32(cfg.rate))
        correlations = self.fft.sync_correlations(a, b, cfg.precision_beats)
        if cfg.save_intermediate_results:
            os.makedirs('correlations', exist_ok=True)
            logger.info('Saving correlations for %s and %s...', idx1, idx2)
            with open(f'correlations/{idx1}_{idx2}_{offset1:.3f}_{offset2:.3f}.csv', 'w') as stream:
                stream.write('\n'.join(f'{row[0]},{row[1]}' for row in correlations))
        indices = find_correlation_offsets(correlations[:, 1], cfg)
        if indices is None:
            return None
        begin, end = (index * cfg.precision_secs for index in indices)
        seconds = (float(offset1 + begin), float(offset1 + end), float(offset2 + begin), float(offset2 + end))
        return PairOffsets(indices, seconds)

    def release_cached_memory(self) -> None:
        """Release reusable FFT plans and their device buffers explicitly."""
        self.fft.release()

    def finish_series(self) -> None:
        """Complete work while keeping FFT plans available for the next series."""
        self.fft.queue.finish()
