import numpy as np

from series_intro_recognizer.backends.interface import PairOffsets
from series_intro_recognizer.config import Config
from series_intro_recognizer.processors.audio_samples import recognise_from_audio_samples_with_backend
from series_intro_recognizer.tp.interval import Interval


class RecordingBackend:
    def __init__(self) -> None:
        self.pairs: list[tuple[int, int]] = []
        self.released = False

    def prepare_audio(self, audio: np.ndarray[tuple[int, ...], np.dtype[np.float64]]) -> int:
        return len(audio)

    def sample_count(self, audio: int) -> int:
        return audio

    def find_pair_offsets(self, idx1: int, audio1: int, idx2: int, audio2: int,
                          cfg: Config) -> PairOffsets | None:
        self.pairs.append((idx1, idx2))
        return PairOffsets((0, 60), (2.0, 32.0, 3.0, 33.0))

    def release_cached_memory(self) -> None:
        self.released = True


def test_recognition_uses_backend_for_preparation_and_pair_offsets() -> None:
    backend = RecordingBackend()
    cfg = Config(rate=10, async_correlator_segment_secs=1, adjustment_threshold=False)
    audios = iter(np.ones(500, dtype=np.float64) for _ in range(3))

    result = recognise_from_audio_samples_with_backend(audios, cfg, backend)

    assert backend.pairs == [(0, 1), (0, 2), (1, 2)]
    assert backend.released
    assert len(result) == 3
    assert result[0] == Interval(2.0, 32.0)
    assert result[2] == Interval(3.0, 33.0)
