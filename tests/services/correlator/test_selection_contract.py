import numpy as np
import pytest

from series_intro_recognizer.backends.host_selection import (
    best_offset_pair,
    find_correlation_offsets,
)
from series_intro_recognizer.backends.selection import (
    positive_correlations,
    select_offset_pair,
)
from series_intro_recognizer.config import Config


@pytest.mark.parametrize('rows,always_best,expected', [
    ([[0, 10, .5], [100, 110, .7], [200, 220, .9], [300, 320, .6]], False, 2),
    ([[0, 10, .5], [100, 110, .7], [200, 500, .9]], False, 1),
    ([[0, 10, .5], [100, 110, .7], [200, 500, .9]], True, 2),
    ([[0, 10, .5], [100, 130, .7], [200, 500, .9]], False, 2),
])
def test_selection_contract(rows: list[list[float]], always_best: bool, expected: int) -> None:
    cfg = Config(correlator_always_choose_best_score=always_best)
    data = np.asarray(rows, dtype=np.float32)
    np.testing.assert_array_equal(best_offset_pair(data, cfg), data[expected])

    import cupy as cp  # type: ignore

    gpu = cp.asarray(data)
    selected = select_offset_pair(gpu, cfg, cp)
    assert isinstance(selected, cp.ndarray)
    np.testing.assert_array_equal(cp.asnumpy(selected), data[expected])


def test_threshold_contract() -> None:
    import cupy as cp  # type: ignore

    cfg = Config.preset_anime_ending()
    for values in (np.ones(20, dtype=np.float32),
                   np.array([0, 1, 2, 9, 10, 9, 0, 1, 0], dtype=np.float32)):
        host = positive_correlations(values, cfg, np)
        device = positive_correlations(cp.asarray(values), cfg, cp)
        if host is None:
            assert device is None
        else:
            assert isinstance(device, cp.ndarray)
            np.testing.assert_array_equal(cp.asnumpy(device), host)
        assert find_correlation_offsets(values, cfg) is None or host is not None
