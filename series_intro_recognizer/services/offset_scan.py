"""Find a qualifying sequence in a host-side correlation mask."""
from collections.abc import Iterable


def longest_sequence_with_gaps(values: Iterable[bool], max_gap_length: int, min_continuous_length: int,
                               max_ignored_trailing_length: int) -> tuple[int, int]:
    start = end = before_end = best_start = best_end = -1
    run = max_run = before_max = last_run = gap = 0

    def candidate() -> tuple[int, int]:
        if max_ignored_trailing_length > 0 and before_end >= start and last_run <= max_ignored_trailing_length:
            return before_end, before_max
        return end, max_run

    for i, value in enumerate(values):
        if value:
            if start == -1:
                start = i
            if gap > 0:
                before_end, before_max, run = end, max_run, 0
            end = i
            run += 1
            last_run = run
            max_run = max(max_run, run)
            gap = 0
        elif start != -1:
            run = 0
            gap += 1
            if gap > max_gap_length:
                ce, cm = candidate()
                if cm >= min_continuous_length and (best_start == -1 or ce - start > best_end - best_start):
                    best_start, best_end = start, ce
                start = end = before_end = -1
                run = max_run = before_max = last_run = gap = 0
    ce, cm = candidate()
    if start != -1 and cm >= min_continuous_length and ce - start > best_end - best_start:
        best_start, best_end = start, ce
    return int(best_start), int(best_end)
