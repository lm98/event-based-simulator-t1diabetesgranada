"""
Short-term glucose predictors whose output a context function can show to an
LLM (kappa "features" and the predict_glucose tool of kappa "tools_predictor").

PersistencePredictor extrapolates the last reading along its 30-min trend and
is the placeholder of the LSTM of FGCS/JBHI, which will implement the same
interface. A predictor reads only the observed state, at the current time.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd

from model_set import ObservedView
from windows import HYPER_LEVEL_1, HYPO_LEVEL_1

MAX_READING_AGE = pd.Timedelta(minutes=30)


@dataclass(frozen=True)
class Prediction:
    predictor_id: str
    made_at: pd.Timestamp
    horizon: pd.Timedelta
    hypo_expected: bool
    hyper_expected: bool
    # Predictor-specific values (projected glucose, class probabilities, ...)
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            'predictor': self.predictor_id,
            'made_at': f'{self.made_at:%Y-%m-%d %H:%M}',
            'horizon_min': int(self.horizon / pd.Timedelta(minutes=1)),
            'hypo_expected': self.hypo_expected,
            'hyper_expected': self.hyper_expected,
            **self.details,
        }


class Predictor(ABC):
    predictor_id: str

    @abstractmethod
    def predict(self, view: ObservedView, now: pd.Timestamp, horizon: pd.Timedelta) -> Prediction | None:
        """Prediction for (now, now + horizon], or None without a recent reading."""


class PersistencePredictor(Predictor):
    predictor_id = 'persistence'

    def predict(self, view: ObservedView, now: pd.Timestamp, horizon: pd.Timedelta) -> Prediction | None:
        times, values = view.glycemic.window(now - MAX_READING_AGE, now)
        if len(times) == 0:
            return None
        last = (pd.Timestamp(times[-1]), float(values[-1]))
        trend = view.glycemic.trend(now) or 0.0
        projected = last[1] + trend * horizon.total_seconds() / 60
        return Prediction(
            predictor_id=self.predictor_id,
            made_at=now,
            horizon=horizon,
            hypo_expected=bool(projected < HYPO_LEVEL_1),
            hyper_expected=bool(projected > HYPER_LEVEL_1),
            details={'projected_glucose': round(float(projected), 1), 'trend_mg_dl_per_min': round(float(trend), 2)},
        )


PREDICTORS = {
    'persistence': PersistencePredictor,
}


def build_predictor(name: str) -> Predictor:
    if name not in PREDICTORS:
        raise ValueError(f'Unknown predictor {name!r}')
    return PREDICTORS[name]()
