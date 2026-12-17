"""
Window predictors for E2, the risk of nocturnal hypoglycemia judged in the
evening: whether a reading below 70 mg/dL falls in a window (start, end] that
begins after the decision time (00:00-06:00 of the coming night, judged at
22:00). They are the baselines of the operational LLM and read only the
observed state, at the decision time:

- HistoricalFrequencyPredictor: Laplace-smoothed share of the past nights
  (the same window shifted back by whole days) with a hypoglycemia, over the
  look-back or over the whole history; it abstains with too few observed
  nights;
- LogisticPredictor: a logistic regression on the evening features of
  night_features, fitted on the development patients by e2_evaluate.py fit;
  a feature the DT has no data for (no reading in the last hour, which is
  common with scan-based sensors) takes the development mean.

The patient split between development (fitting, thresholds, prompt tuning)
and test (every reported metric) is a hash of the patient id, so it does not
depend on the order in which the patients are replayed.
"""
import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from detectors import count_episodes
from model_set import ObservedView
from windows import HYPO_LEVEL_1

MAX_READING_AGE = pd.Timedelta(minutes=60)
DAY_START = pd.Timedelta(hours=6)
EVENING_SPAN = pd.Timedelta(hours=4)
EVENING_FEATURES = ('history_rate', 'glucose_now', 'trend_30min', 'day_min', 'day_hypo_episodes', 'evening_mean')
HBA1C_FEATURE = 'hba1c'


@dataclass(frozen=True)
class NightHistory:
    nights: int
    with_hypo: int

    @property
    def rate(self) -> float:
        return (self.with_hypo + 1) / (self.nights + 2)


def past_nights(view: ObservedView, now: pd.Timestamp, start: pd.Timestamp, end: pd.Timestamp,
                lookback: pd.Timedelta | None, min_coverage: float) -> NightHistory:
    """The window shifted back by whole days, fully observed by now and inside the look-back."""
    glycemic = view.glycemic
    times, _ = glycemic.window(pd.Timestamp.min, now)
    if len(times) == 0:
        return NightHistory(0, 0)
    earliest = pd.Timestamp(times[0]) if lookback is None else now - lookback
    nights = with_hypo = 0
    shift = pd.Timedelta(days=1)
    while end - shift <= now and start - shift >= earliest:
        night_start, night_end = start - shift, end - shift
        shift += pd.Timedelta(days=1)
        if glycemic.coverage(night_start, night_end) < min_coverage:
            continue
        _, values = glycemic.window(night_start, night_end)
        nights += 1
        with_hypo += bool((values < HYPO_LEVEL_1).any())
    return NightHistory(nights, with_hypo)


def night_features(view: ObservedView, now: pd.Timestamp, start: pd.Timestamp, end: pd.Timestamp,
                   lookback: pd.Timedelta | None, min_coverage: float) -> dict:
    """Evening features at now (lookback None: history over every past night); None where the DT has no data."""
    glycemic = view.glycemic
    history = past_nights(view, now, start, end, lookback, min_coverage)
    _, recent = glycemic.window(now - MAX_READING_AGE, now)
    day_times, day_values = glycemic.window(now.floor('D') + DAY_START, now) if now - now.floor('D') > DAY_START else (np.array([]), np.array([]))
    _, evening = glycemic.window(now - EVENING_SPAN, now)
    hba1c = view.clinical.latest_hba1c(until=now)
    trend = glycemic.trend(now)
    return {
        'history_nights': history.nights,
        'history_rate': round(history.rate, 4),
        'glucose_now': float(recent[-1]) if len(recent) else None,
        'trend_30min': round(float(trend), 3) if trend is not None else None,
        'day_min': float(day_values.min()) if len(day_values) else None,
        'day_hypo_episodes': count_episodes(day_times, day_values, 'hypo_l1') if len(day_values) else 0,
        'evening_mean': round(float(evening.mean()), 1) if len(evening) else None,
        HBA1C_FEATURE: float(hba1c['Value']) if hba1c is not None else None,
    }


@dataclass(frozen=True)
class WindowPrediction:
    probability: float
    details: dict = field(default_factory=dict)


class WindowPredictor(ABC):
    predictor_id: str

    @abstractmethod
    def predict(self, features: dict) -> WindowPrediction | None:
        """Probability of a hypoglycemia in the window, or None to abstain."""


class HistoricalFrequencyPredictor(WindowPredictor):
    """Reads history_nights / history_rate of the features it is given."""

    def __init__(self, predictor_id: str, min_nights: int):
        self.predictor_id = predictor_id
        self._min_nights = min_nights

    def predict(self, features: dict) -> WindowPrediction | None:
        if features['history_nights'] < self._min_nights:
            return None
        return WindowPrediction(features['history_rate'], {'nights': features['history_nights']})


@dataclass(frozen=True)
class LogisticModel:
    features: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    coef: np.ndarray
    intercept: float
    meta: dict = field(default_factory=dict)

    def probability(self, row: dict) -> float:
        """A missing feature takes the development mean (0 after standardisation)."""
        x = np.array([np.nan if row.get(name) is None else float(row[name]) for name in self.features])
        z = np.nan_to_num((x - self.mean) / self.std, nan=0.0)
        return float(_sigmoid(self.intercept + z @ self.coef))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({
            'features': list(self.features), 'mean': self.mean.tolist(), 'std': self.std.tolist(),
            'coef': self.coef.tolist(), 'intercept': self.intercept, 'meta': self.meta,
        }, indent=2))

    @staticmethod
    def load(path: str | Path) -> 'LogisticModel':
        values = json.loads(Path(path).read_text())
        return LogisticModel(
            tuple(values['features']), np.array(values['mean']), np.array(values['std']),
            np.array(values['coef']), float(values['intercept']), values.get('meta', {}),
        )


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_logistic(x: np.ndarray, y: np.ndarray, features: tuple[str, ...], l2: float = 1.0, iterations: int = 50) -> LogisticModel:
    """L2-penalised logistic regression on standardised features, by Newton's method; NaN = mean."""
    mean, std = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
    std[~(std > 0)] = 1.0
    mean = np.nan_to_num(mean)
    design = np.column_stack([np.ones(len(x)), np.nan_to_num((x - mean) / std, nan=0.0)])
    penalty = np.diag([0.0] + [l2] * x.shape[1])
    weights = np.zeros(design.shape[1])
    for _ in range(iterations):
        p = _sigmoid(design @ weights)
        gradient = design.T @ (p - y) + penalty @ weights
        hessian = design.T @ (design * (p * (1 - p))[:, None]) + penalty
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if np.abs(step).max() < 1e-8:
            break
    missing = {name: int(count) for name, count in zip(features, np.isnan(x).sum(axis=0), strict=True)}
    return LogisticModel(features, mean, std, weights[1:], float(weights[0]),
                         {'rows': int(len(y)), 'positives': int(y.sum()), 'l2': l2, 'missing': missing})


class LogisticPredictor(WindowPredictor):
    predictor_id = 'logistic'

    def __init__(self, model: LogisticModel):
        self._model = model

    def predict(self, features: dict) -> WindowPrediction | None:
        missing = [name for name in self._model.features if features.get(name) is None]
        return WindowPrediction(self._model.probability(features), {'imputed': missing} if missing else {})


def is_development(patient_id: str, split_seed: int = 0, fraction: float = 0.3) -> bool:
    digest = hashlib.sha256(f'{split_seed}:{patient_id}'.encode()).digest()
    return int.from_bytes(digest[:8], 'big') / 2**64 < fraction
