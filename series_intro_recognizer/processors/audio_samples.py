import logging
import os
from collections.abc import Iterator
from typing import Any

import numpy as np

from series_intro_recognizer.backends.interface import CorrelationBackend
from series_intro_recognizer.config import Config
from series_intro_recognizer.helpers.cached_iterator import iterate_with_cache
from series_intro_recognizer.services.best_offset_finder import find_best_offset
from series_intro_recognizer.services.interval_improver import improve_interval
from series_intro_recognizer.tp.interval import Interval

logger = logging.getLogger(__name__)


def _save_offsets_result(file1: int, file2: int, result: tuple[int, int], cfg: Config) -> None:
    if not cfg.save_intermediate_results:
        return

    if not os.path.exists('offsets'):
        os.makedirs('offsets')

    logger.info('Saving offsets for %s and %s...', file1, file2)
    with open(f'offsets/{file1}.csv', 'a') as f:
        f.write(f'{file2},{result[0]},{result[1]}\n')
    with open(f'offsets/{file2}.csv', 'a') as f:
        f.write(f'{file1},{result[0]},{result[1]}\n')


def _find_offsets_for_episode[AudioT](idx1: int, audio1: AudioT, idx2: int, audio2: AudioT,
                                      cfg: Config, backend: CorrelationBackend[AudioT]) \
        -> tuple[Interval, Interval] | None:
    size1, size2 = backend.sample_count(audio1), backend.sample_count(audio2)
    if size1 < cfg.min_segment_length_beats or size2 < cfg.min_segment_length_beats:
        logger.warning('One of the audios is shorter than %s secs: %s, %s. Skipping.',
                       cfg.async_correlator_segment_secs, size1, size2)
        return None

    offsets = backend.find_pair_offsets(idx1, audio1, idx2, audio2, cfg)
    if offsets is None:
        return None
    _save_offsets_result(idx1, idx2, offsets.indices, cfg)
    begin1_secs, end1_secs, begin2_secs, end2_secs = offsets.seconds
    interval1 = Interval(begin1_secs, end1_secs)
    interval2 = Interval(begin2_secs, end2_secs)

    audio1_duration = size1 / cfg.rate
    audio2_duration = size2 / cfg.rate
    improved_interval1 = improve_interval(interval1, audio1_duration, cfg)
    improved_interval2 = improve_interval(interval2, audio2_duration, cfg)

    logger.debug('Found offsets: %s, %s for %s and %s',
                 improved_interval1, improved_interval2, idx1, idx2)

    return improved_interval1, improved_interval2


def _find_offsets_for_episodes[AudioT](audios: Iterator[np.ndarray[Any, np.dtype[np.float64]]],
                                      cfg: Config, backend: CorrelationBackend[AudioT]) -> dict[int, dict[int, Interval]]:
    pairs = iterate_with_cache(map(backend.prepare_audio, audios), cfg.series_window)
    results: dict[int, dict[int, Interval]] = {}
    for pair1, pair2 in pairs:
        idx1, audio1 = pair1
        idx2, audio2 = pair2
        logger.info('Processing %s and %s...', idx1, idx2)

        results.setdefault(idx1, {})
        results.setdefault(idx2, {})

        result = _find_offsets_for_episode(idx1, audio1, idx2, audio2, cfg, backend)
        if result is None:
            continue

        a1_in_range = cfg.min_intro_length_secs <= result[0].end - result[0].start <= cfg.max_intro_length_secs
        a2_in_range = cfg.min_intro_length_secs <= result[1].end - result[1].start <= cfg.max_intro_length_secs
        if not a1_in_range or not a2_in_range:
            logger.warning('Found offsets are too short or too long: %s, %s for %s and %s. Skipping.',
                           result[0], result[1], idx1, idx2)
            continue

        results[idx1][idx2] = result[0]
        results[idx2][idx1] = result[1]

    backend.finish_series()

    return results


def _find_most_likely_offsets(offsets_by_files: dict[int, dict[int, Interval]], cfg: Config) -> dict[int, Interval]:
    """
    Returns the most likely offsets for each audio file.
    """
    true_offsets_by_files: dict[int, Interval] = {}
    for idx, offsets in offsets_by_files.items():
        true_offsets_by_files[idx] = find_best_offset(list(offsets.values()), cfg)
        logger.debug('For %s: %.1f, %.1f (%.1fs)',
                     idx,
                     true_offsets_by_files[idx].start, true_offsets_by_files[idx].end,
                     true_offsets_by_files[idx].end - true_offsets_by_files[idx].start)

    return true_offsets_by_files


def recognise_from_audio_samples(audios: Iterator[np.ndarray[Any, np.dtype[np.float64]]],
                                 cfg: Config) -> list[Interval]:
    """
    Recognises series openings from a list of audio arrays.
    :param audios: list of audio arrays
    :param cfg: configuration
    :return: list of recognised intervals
    """
    from series_intro_recognizer.backends.cupy.backend import CupyBackend

    return recognise_from_audio_samples_with_backend(audios, cfg, CupyBackend())


def recognise_from_audio_samples_with_backend[AudioT](
    audios: Iterator[np.ndarray[Any, np.dtype[np.float64]]], cfg: Config, backend: CorrelationBackend[AudioT],
) -> list[Interval]:
    """Recognise audio using the supplied computational backend."""
    offsets_by_files = _find_offsets_for_episodes(audios, cfg, backend)
    true_offsets = _find_most_likely_offsets(offsets_by_files, cfg)
    logger.info('Results: %s', true_offsets)

    results = list(true_offsets.values())

    # Check if all indices are present in the correct order
    for i in range(len(results)):
        assert results[i] == true_offsets[i]

    return results
