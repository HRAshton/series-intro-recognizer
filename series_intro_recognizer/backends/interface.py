"""Interface between recognition orchestration and numerical backends."""
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from series_intro_recognizer.config import Config


@dataclass(frozen=True)
class PairOffsets:
    """Window indices and corresponding start/end seconds in both inputs."""

    indices: tuple[int, int]
    seconds: tuple[float, float, float, float]


class CorrelationBackend[AudioT](Protocol):
    """Owns the representation and numerical operations on prepared audio."""

    def prepare_audio(self, audio: np.ndarray[Any, np.dtype[np.float64]]) -> AudioT: ...

    def sample_count(self, audio: AudioT) -> int: ...

    def find_pair_offsets(self, idx1: int, audio1: AudioT, idx2: int, audio2: AudioT,
                          cfg: Config) -> PairOffsets | None: ...

    def finish_series(self) -> None:
        """Finish queued work after a series; reusable plans may be retained."""
        ...
