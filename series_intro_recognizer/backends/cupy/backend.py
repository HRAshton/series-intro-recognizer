"""CuPy implementation of the correlation backend."""
import logging
import os
from typing import Any

import cupy as cp  # type: ignore
import numpy as np

from series_intro_recognizer.backends.cupy.correlator import (
    CrossCorrelationResult,
    calculate_correlation,
)
from series_intro_recognizer.backends.cupy.offsets_calculator import find_offsets
from series_intro_recognizer.backends.cupy.types import GpuFloatArray
from series_intro_recognizer.backends.interface import PairOffsets
from series_intro_recognizer.config import Config

logger = logging.getLogger(__name__)


def _save_corr_result(file1: int, file2: int, result: CrossCorrelationResult, cfg: Config) -> None:
    if not cfg.save_intermediate_results:
        return

    if not os.path.exists('correlations'):
        os.makedirs('correlations')

    logger.info('Saving correlations for %s and %s...', file1, file2)
    with open(f'correlations/{file1}_{file2}_{result[0]:.3f}_{result[1]:.3f}.csv', 'w') as f:
        results = []
        for corr in result[2]:
            results.append(f'{corr[0]},{corr[1]}')
        f.write('\n'.join(results))


class CupyBackend:
    def prepare_audio(self, audio: np.ndarray[Any, np.dtype[np.float64]]) -> GpuFloatArray:
        if audio.shape[0] == 0:
            raise ValueError('Empty audio passed.')

        gpu_audio = cp.asarray(audio, dtype=cp.float32)
        gpu_audio = gpu_audio - cp.mean(gpu_audio)
        gpu_audio = gpu_audio / cp.max(cp.abs(gpu_audio))
        return gpu_audio

    def sample_count(self, audio: GpuFloatArray) -> int:
        return int(audio.shape[0])

    def find_pair_offsets(self, idx1: int, audio1: GpuFloatArray, idx2: int, audio2: GpuFloatArray,
                          cfg: Config) -> PairOffsets | None:
        corr_result = calculate_correlation(audio1, audio2, cfg)
        if corr_result is None:
            return None
        _save_corr_result(idx1, idx2, corr_result, cfg)

        offsets_result = find_offsets(corr_result[2][:, 1], cfg)
        if offsets_result is None:
            return None

        offset1_secs, offset2_secs, _ = corr_result
        begin1_secs = float(offset1_secs + offsets_result[0] * cfg.precision_secs)
        end1_secs = float(offset1_secs + offsets_result[1] * cfg.precision_secs)
        begin2_secs = float(offset2_secs + offsets_result[0] * cfg.precision_secs)
        end2_secs = float(offset2_secs + offsets_result[1] * cfg.precision_secs)
        return PairOffsets(offsets_result, (begin1_secs, end1_secs, begin2_secs, end2_secs))

    def release_cached_memory(self) -> None:
        cp.get_default_memory_pool().free_all_blocks()

    def finish_series(self) -> None:
        self.release_cached_memory()
