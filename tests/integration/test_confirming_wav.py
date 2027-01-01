import math
import os
from dataclasses import replace
from pathlib import Path

import pytest

from series_intro_recognizer.config import Config
from series_intro_recognizer.processors.audio_files import _load
from series_intro_recognizer.processors.audio_samples import _find_most_likely_offsets, _find_offsets_for_episodes


@pytest.mark.skipif(os.environ.get('SIR_RUN_WAV_REGRESSION') != '1',
                    reason='Requires the six benchmark WAVs and a CUDA device')
def test_six_wav_confirmation_regression() -> None:
    from series_intro_recognizer.backends.cupy.backend import CupyBackend

    files = [Path('benchmarks') / f'episode-{i}.wav' for i in range(1, 7)]
    cfg = Config()
    pairs = _find_offsets_for_episodes((_load(path, None, None, cfg) for path in files), cfg, CupyBackend())
    original = _find_most_likely_offsets(pairs, cfg)
    filtered = _find_most_likely_offsets(pairs, replace(cfg, min_confirming_episodes=2))

    assert list(filtered) == list(original) == list(range(6))
    assert math.isfinite(original[0].start)
    assert math.isnan(filtered[0].start) and math.isnan(filtered[0].end)
    assert all(filtered[i] == original[i] for i in range(1, 6))
