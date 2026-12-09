"""
Time windows over the glucose series and glycemic metrics computed on them.

The labels of preprocess.py count the horizon in rows, as in FGCS. Claims
about time ("a hypoglycemia in the next hour", "during the night") need
windows in minutes instead: extra NFC scans make 4 rows shorter than 60 min,
and a gap makes them longer. Every function takes the measurements as
received by a DT (columns timestamp and Measurement), so that a verifier reads
the same series as the DT.

Thresholds follow the international consensus on time in range
(Battelino et al., Diabetes Care 2019).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

READING_INTERVAL = pd.Timedelta(minutes=15)
SENSOR_MIN, SENSOR_MAX = 40, 500
HYPO_LEVEL_1, HYPO_LEVEL_2 = 70, 54
HYPER_LEVEL_1, HYPER_LEVEL_2 = 180, 250


def in_window(measurements: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Measurements with start < timestamp <= end."""
    timestamps = measurements['timestamp']
    return measurements[(timestamps > start) & (timestamps <= end)]


def _slots(timestamps) -> np.ndarray:
    times = np.asarray(timestamps, dtype='datetime64[ns]').astype(np.int64)
    return times // READING_INTERVAL.value


def coverage(measurements: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """
    Fraction of the 15-min slots of (start, end] that contain at least one
    reading: extra scans do not raise it, gaps lower it. Slots are aligned to
    multiples of 15 min, so the value is approximate at the window borders.
    """
    expected = (end - start) / READING_INTERVAL
    if expected <= 0:
        return 0.0
    window = in_window(measurements, start, end)
    return min(1.0, len(np.unique(_slots(window['timestamp']))) / expected)


@dataclass(frozen=True)
class GlycemicMetrics:
    readings: int
    mean: float
    sd: float
    cv: float
    gmi: float
    time_in_range: float
    time_below_70: float
    time_below_54: float
    time_above_180: float
    time_above_250: float
    censored_low: int
    censored_high: int


def glycemic_metrics(values: pd.Series | np.ndarray) -> GlycemicMetrics | None:
    """
    Consensus metrics on a set of readings (times as fractions of readings).
    Values at the sensor limits (40 and 500 mg/dL) are censored: the true
    value can be lower or higher, so the mean and SD are bounds, not estimates.
    """
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return None
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return GlycemicMetrics(
        readings=len(values),
        mean=mean,
        sd=sd,
        cv=sd / mean,
        gmi=3.31 + 0.02392 * mean,
        time_in_range=float(((values >= HYPO_LEVEL_1) & (values <= HYPER_LEVEL_1)).mean()),
        time_below_70=float((values < HYPO_LEVEL_1).mean()),
        time_below_54=float((values < HYPO_LEVEL_2).mean()),
        time_above_180=float((values > HYPER_LEVEL_1).mean()),
        time_above_250=float((values > HYPER_LEVEL_2).mean()),
        censored_low=int((values <= SENSOR_MIN).sum()),
        censored_high=int((values >= SENSOR_MAX).sum()),
    )


def future_window_labels(
    timestamps: pd.Series, values: pd.Series, horizon: pd.Timedelta,
) -> pd.DataFrame:
    """
    For every reading at time t, the readings in (t, t + horizon]:
        target_any        hypo if one is < 70, otherwise hyper if one is > 180, otherwise normal
        future_readings   how many there are
        coverage          fraction of the 15-min slots of the window with a reading
    The label is missing when the window ends after the last reading of the
    patient or contains no reading (a gap): there is nothing to verify against.
    """
    times = timestamps.to_numpy(dtype='datetime64[ns]')
    values = values.to_numpy(dtype=float)
    if len(times) == 0:
        return pd.DataFrame(columns=['target_any', 'future_readings', 'coverage'], index=timestamps.index)
    first = np.searchsorted(times, times, side='right')
    last = np.searchsorted(times, times + horizon.to_timedelta64(), side='right')

    hypo_count = np.concatenate([[0], np.cumsum(values < HYPO_LEVEL_1)])
    hyper_count = np.concatenate([[0], np.cumsum(values > HYPER_LEVEL_1)])
    has_hypo = hypo_count[last] - hypo_count[first] > 0
    has_hyper = hyper_count[last] - hyper_count[first] > 0
    readings = np.maximum(last - first, 0)

    slots = _slots(times)
    new_slot = np.concatenate([[0], np.cumsum(slots[1:] != slots[:-1])])
    distinct_slots = np.where(readings > 0, new_slot[np.maximum(last - 1, 0)] - new_slot[np.minimum(first, len(times) - 1)] + 1, 0)
    coverages = np.minimum(1.0, distinct_slots / (horizon / READING_INTERVAL))

    observable = (times + horizon.to_timedelta64() <= times[-1]) & (readings > 0)
    target = np.where(has_hypo, 'hypo', np.where(has_hyper, 'hyper', 'normal'))
    return pd.DataFrame({
        'target_any': pd.Series(target, dtype=object).where(observable).to_numpy(),
        'future_readings': readings,
        'coverage': coverages,
    }, index=timestamps.index)
