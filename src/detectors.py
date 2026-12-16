"""
Deterministic detectors of glycemic episodes and patterns. They are the
source of truth of the verifiers and the upper bound of faithfulness for the
LLM in E1, so their definitions are operational and stated here:

- episode: a maximal run of consecutive readings beyond a threshold with no
  gap longer than EPISODE_MAX_GAP between them; a single 15-min reading is
  enough (consensus: >= 15 min);
- nocturnal hypoglycemia: in at least NOCTURNAL_RATE of the observed nights
  (00:00-06:00 with enough readings) a reading is below 70 mg/dL;
- dawn phenomenon: the median over days of the rise from 02:30-04:00 to
  06:00-07:30 is at least DAWN_RISE mg/dL, ignoring nights with a reading
  below 70 mg/dL (a nocturnal hypo followed by a rebound is not a dawn rise).

Every detector returns None when the window does not hold enough data to
decide.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from windows import (
    HYPER_LEVEL_1,
    HYPER_LEVEL_2,
    HYPO_LEVEL_1,
    HYPO_LEVEL_2,
    READING_INTERVAL,
)

EPISODE_MAX_GAP = pd.Timedelta(minutes=30)
EPISODE_THRESHOLDS = {
    'hypo_l1': (HYPO_LEVEL_1, 'below'),
    'hypo_l2': (HYPO_LEVEL_2, 'below'),
    'hyper_l1': (HYPER_LEVEL_1, 'above'),
    'hyper_l2': (HYPER_LEVEL_2, 'above'),
}

NIGHT_START, NIGHT_END = pd.Timedelta(hours=0), pd.Timedelta(hours=6)
NIGHT_MIN_COVERAGE = 0.7
NOCTURNAL_MIN_NIGHTS = 5
NOCTURNAL_RATE = 0.2

DAWN_BEFORE = (pd.Timedelta(hours=2, minutes=30), pd.Timedelta(hours=4))
DAWN_AFTER = (pd.Timedelta(hours=6), pd.Timedelta(hours=7, minutes=30))
DAWN_MIN_READINGS = 3
DAWN_MIN_DAYS = 5
DAWN_RISE = 20.0


@dataclass(frozen=True)
class PatternResult:
    present: bool
    support: int
    statistic: float


def _beyond(values: np.ndarray, event: str) -> np.ndarray:
    threshold, side = EPISODE_THRESHOLDS[event]
    return values < threshold if side == 'below' else values > threshold


def count_episodes(times: np.ndarray, values: np.ndarray, event: str) -> int:
    """Episodes of the given kind in the readings (times sorted)."""
    if len(values) == 0:
        return 0
    beyond = _beyond(values, event)
    gaps = np.diff(times) > EPISODE_MAX_GAP.to_timedelta64()
    continues = np.concatenate([[False], beyond[:-1] & ~gaps])
    return int((beyond & ~continues).sum())


@dataclass(frozen=True)
class Episode:
    event: str
    start: pd.Timestamp
    end: pd.Timestamp
    readings: int
    extreme: float


def find_episodes(times: np.ndarray, values: np.ndarray, event: str) -> list[Episode]:
    """The episodes counted by count_episodes, with first and last reading and nadir or peak."""
    beyond = _beyond(values, event)
    max_gap = EPISODE_MAX_GAP.to_timedelta64()
    runs: list[list[int]] = []
    for index in np.flatnonzero(beyond):
        if runs and runs[-1][-1] == index - 1 and times[index] - times[index - 1] <= max_gap:
            runs[-1].append(index)
        else:
            runs.append([index])
    extreme = np.min if EPISODE_THRESHOLDS[event][1] == 'below' else np.max
    return [
        Episode(event, pd.Timestamp(times[run[0]]), pd.Timestamp(times[run[-1]]), len(run), float(extreme(values[run])))
        for run in runs
    ]


def _days(times: np.ndarray) -> np.ndarray:
    return times.astype('datetime64[D]')


def _time_of_day(times: np.ndarray) -> np.ndarray:
    return times - _days(times).astype('datetime64[ns]')


def _complete_days(start: pd.Timestamp, end: pd.Timestamp, day_start: pd.Timedelta, day_end: pd.Timedelta) -> np.ndarray:
    """Days d whose interval [d + day_start, d + day_end) lies in (start, end]."""
    first = (start - day_start).ceil('D')
    if first + day_start <= start:
        first += pd.Timedelta(days=1)
    last = (end - day_end).floor('D')
    if last < first:
        return np.array([], dtype='datetime64[D]')
    return np.arange(first.to_datetime64(), (last + pd.Timedelta(days=1)).to_datetime64(), np.timedelta64(1, 'D')).astype('datetime64[D]')


def nocturnal_hypo(times: np.ndarray, values: np.ndarray, start: pd.Timestamp, end: pd.Timestamp) -> PatternResult | None:
    nights = _complete_days(start, end, NIGHT_START, NIGHT_END)
    time_of_day = _time_of_day(times)
    at_night = (time_of_day >= NIGHT_START.to_timedelta64()) & (time_of_day < NIGHT_END.to_timedelta64())
    night_times, night_values = times[at_night], values[at_night]
    night_days = _days(night_times)
    slots = (night_times.astype(np.int64) // READING_INTERVAL.value)
    expected_slots = (NIGHT_END - NIGHT_START) / READING_INTERVAL

    observed, with_hypo = 0, 0
    for night in nights:
        in_night = night_days == night
        if len(np.unique(slots[in_night])) / expected_slots < NIGHT_MIN_COVERAGE:
            continue
        observed += 1
        with_hypo += bool((night_values[in_night] < HYPO_LEVEL_1).any())
    if observed < NOCTURNAL_MIN_NIGHTS:
        return None
    rate = with_hypo / observed
    return PatternResult(present=rate >= NOCTURNAL_RATE, support=observed, statistic=rate)


def dawn_phenomenon(times: np.ndarray, values: np.ndarray, start: pd.Timestamp, end: pd.Timestamp) -> PatternResult | None:
    days = _complete_days(start, end, NIGHT_START, DAWN_AFTER[1])
    time_of_day = _time_of_day(times)
    reading_days = _days(times)

    def between(bounds):
        return (time_of_day >= bounds[0].to_timedelta64()) & (time_of_day < bounds[1].to_timedelta64())

    before, after = between(DAWN_BEFORE), between(DAWN_AFTER)
    night = between((NIGHT_START, DAWN_AFTER[1]))
    rises = []
    for day in days:
        on_day = reading_days == day
        if (values[on_day & night] < HYPO_LEVEL_1).any():
            continue
        early, late = values[on_day & before], values[on_day & after]
        if len(early) < DAWN_MIN_READINGS or len(late) < DAWN_MIN_READINGS:
            continue
        rises.append(float(np.median(late) - np.median(early)))
    if len(rises) < DAWN_MIN_DAYS:
        return None
    rise = float(np.median(rises))
    return PatternResult(present=rise >= DAWN_RISE, support=len(rises), statistic=rise)


PATTERN_DETECTORS = {
    'nocturnal_hypo': nocturnal_hypo,
    'dawn_phenomenon': dawn_phenomenon,
}
