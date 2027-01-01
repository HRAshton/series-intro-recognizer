import math

import numpy as np
import pytest

from series_intro_recognizer.backends.interface import PairOffsets
from series_intro_recognizer.config import Config
from series_intro_recognizer.processors.audio_samples import recognise_from_audio_samples_with_backend
from series_intro_recognizer.services.best_offset_finder import _find_best_interval, find_best_offset
from series_intro_recognizer.tp.interval import Interval


def is_missing(interval: Interval) -> bool:
    return math.isnan(interval.start) and math.isnan(interval.end)


@pytest.mark.parametrize('offsets, accepted', [
    ([], False),
    ([Interval(10, 40)], False),
    ([Interval(10, 40), Interval(10.1, 40.1)], True),
    ([Interval(10, 40), Interval(60, 90)], False),
    ([Interval(10, 40), Interval(10, 60)], False),
    ([Interval(10, 40), Interval(20, 40)], False),
    ([Interval(10, 40), Interval(10.2, 40.2), Interval(10.4, 40.4)], True),
])
def test_requires_consistent_boundaries(offsets: list[Interval], accepted: bool) -> None:
    result = find_best_offset(offsets, Config(min_confirming_episodes=2))
    assert is_missing(result) is not accepted


def test_nearby_chain_does_not_supply_three_confirmations() -> None:
    offsets = [Interval(10 + d, 40 + d) for d in (0, 0.2, 0.4)]
    assert is_missing(find_best_offset(offsets, Config(min_confirming_episodes=3)))


def test_legacy_aggregation_is_unchanged() -> None:
    cfg = Config()
    offsets = [Interval(10, 40), Interval(60, 90), Interval(10.1, 41)]
    assert find_best_offset(offsets, cfg) == _find_best_interval(offsets, cfg)
    assert find_best_offset([Interval(10, 40)], cfg) == Interval(10, 40)


def test_invalid_threshold() -> None:
    with pytest.raises(ValueError, match='min_confirming_episodes'):
        Config(min_confirming_episodes=0)


class SixEpisodeBackend:
    def __init__(self) -> None:
        self.pairs: list[tuple[int, int]] = []
        self.finished = False

    def prepare_audio(self, audio: np.ndarray) -> int:
        return len(audio)

    def sample_count(self, audio: int) -> int:
        return audio

    def find_pair_offsets(self, idx1: int, audio1: int, idx2: int, audio2: int,
                          cfg: Config) -> PairOffsets | None:
        self.pairs.append((idx1, idx2))
        if idx1 == 0:
            if idx2 == 1:
                return PairOffsets((0, 1), (10, 40, 100, 130))
            if idx2 == 2:
                return PairOffsets((0, 1), (60, 90, 100, 130))
            return None
        return PairOffsets((0, 1), (100, 130, 100, 130))

    def finish_series(self) -> None:
        self.finished = True


def test_six_episodes_keep_order_and_do_not_repeat_pairs() -> None:
    backend = SixEpisodeBackend()
    cfg = Config(rate=10, async_correlator_segment_secs=1, adjustment_threshold=False,
                 min_confirming_episodes=2)
    result = recognise_from_audio_samples_with_backend((np.ones(2000) for _ in range(6)), cfg, backend)
    assert len(result) == 6
    assert is_missing(result[0])
    assert result[1:] == [Interval(100, 130)] * 5
    assert backend.pairs == [(i, j) for i in range(6) for j in range(i + 1, 6)]
    assert backend.finished
