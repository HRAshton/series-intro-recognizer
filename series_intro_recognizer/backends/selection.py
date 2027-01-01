"""Selection rules shared by NumPy and CuPy without moving arrays between devices."""
from typing import Any

from series_intro_recognizer.config import Config


def _cluster_choice(rows: Any, keys: Any, xp: Any) -> Any:
    _, inverse, counts = xp.unique(keys, return_inverse=True, return_counts=True)
    if not len(counts) or int(counts.max()) <= 1:
        return None
    mask = counts[inverse] == counts.max()
    return rows[xp.argmax(xp.where(mask, rows[:, 2], -xp.inf))]


def select_offset_pair(rows: Any, cfg: Config, xp: Any) -> Any:
    if not cfg.correlator_always_choose_best_score:
        lags = rows[:, 1] - rows[:, 0]
        choice = _cluster_choice(rows, lags, xp)
        if choice is not None:
            return choice
        tolerance = cfg.correlator_lag_tolerance_beats
        if tolerance > 0:
            choice = _cluster_choice(rows, xp.rint(lags / tolerance), xp)
            if choice is not None:
                return choice
    return rows[xp.argmax(rows[:, 2])]


def positive_correlations(values: Any, cfg: Config, xp: Any) -> Any:
    """Return the threshold mask, or None when no interval can be selected."""
    if not values.size or xp.allclose(values, values[0], rtol=cfg.offset_searcher_similarity_too_close_coeff):
        return None
    limit = xp.mean(values) + 2 * xp.std(values)
    filtered = values[values < limit]
    if not filtered.size:
        return None
    return values > xp.max(filtered) / 2
