"""
Augmentations of the DT. Every augmentation reads the DT only through the
context function kappa (context_functions.py), so the experimental conditions
differ only in kappa. This module has the interface and two test
augmentations with a known answer, which read the ObservedView of the context:

- OracleAugmentation emits true claims computed by the detectors, plus
  forecasts from a simple persistence rule;
- FaultyAugmentation emits the oracle's claims and alters some of them with a
  known probability, and sometimes adds an insulin dose to its text. The
  shadowing function must reject exactly the altered claims.

WindowForecastAugmentation wraps a baseline of E2 (nocturnal.py): at each
decision point it emits one ForecastClaim with a probability on the
forecast_window of the settings, and logs the evening features it used.

The LSTM and the LLM agents implement the same Augmentation interface.
"""
import zlib
from abc import ABC, abstractmethod
from dataclasses import replace

import numpy as np
import pandas as pd

from claims import (
    GMI_HBA1C_TOLERANCE,
    Claim,
    EventCountClaim,
    ForecastClaim,
    LabConsistencyClaim,
    MetricClaim,
    PatternClaim,
    WindowClaim,
    describe,
)
from context_functions import AugmentationContext, ContextFunction, build_context_function
from detectors import PATTERN_DETECTORS, count_episodes
from nocturnal import (
    EVENING_FEATURES,
    HBA1C_FEATURE,
    HistoricalFrequencyPredictor,
    LogisticModel,
    LogisticPredictor,
    WindowPredictor,
    night_features,
)
from predictors import PersistencePredictor
from shadowing import AugmentationOutput, ShadowingSettings


class Augmentation(ABC):
    augmentation_id: str
    model: str

    @abstractmethod
    def run(self, context: AugmentationContext) -> AugmentationOutput:
        """Produces an e_AUG from the context."""

    def _output(self, context: AugmentationContext, claims: list[Claim], text: str, injected_faults: tuple[int, ...] = ()) -> AugmentationOutput:
        return AugmentationOutput(
            output_id=f'{context.dt_id}-{self.augmentation_id}-{context.time:%Y%m%d%H%M}',
            augmentation_id=self.augmentation_id,
            model=self.model,
            time=context.time,
            text=text,
            claims=tuple(claims),
            input_digest=context.digest,
            context_item_ids=context.exposed_item_ids(),
            injected_faults=injected_faults,
        )


class OracleAugmentation(Augmentation):

    def __init__(self, settings: ShadowingSettings, augmentation_id: str = 'oracle'):
        self.augmentation_id = augmentation_id
        self.model = 'deterministic-detectors'
        self._lookback = pd.Timedelta(settings.lookback)
        self._horizon = pd.Timedelta(settings.forecast_horizon)
        self._min_coverage = settings.min_coverage
        self._predictor = PersistencePredictor()

    def claims(self, context: AugmentationContext) -> list[Claim]:
        now, glycemic = context.time, context.view.glycemic
        start = now - self._lookback
        claims: list[Claim] = []
        if glycemic.coverage(start, now) >= self._min_coverage:
            metrics = glycemic.metrics(start, now)
            for metric in ('time_in_range', 'time_below_70', 'mean'):
                claims.append(MetricClaim(start, now, metric=metric, value=round(float(getattr(metrics, metric)), 4)))
            times, values = glycemic.window(start, now)
            claims.append(EventCountClaim(start, now, event='hypo_l2', count=count_episodes(times, values, 'hypo_l2')))
            for pattern, detector in PATTERN_DETECTORS.items():
                result = detector(times, values, start, now)
                if result is not None:
                    claims.append(PatternClaim(start, now, pattern=pattern, present=result.present))
                    if pattern == 'nocturnal_hypo':
                        claims.append(PatternClaim(now, now + self._lookback, pattern=pattern, present=result.present))
            hba1c = context.view.clinical.latest_hba1c(until=now)
            if hba1c is not None:
                consistent = abs(metrics.gmi - float(hba1c['Value'])) <= GMI_HBA1C_TOLERANCE
                claims.append(LabConsistencyClaim(start, now, consistent=consistent))
        prediction = self._predictor.predict(context.view, now, self._horizon)
        if prediction is not None:
            claims.append(ForecastClaim(now, now + self._horizon, event='hypo', expected=prediction.hypo_expected))
        return claims

    def run(self, context: AugmentationContext) -> AugmentationOutput:
        claims = self.claims(context)
        return self._output(context, claims, '\n'.join(describe(claim) for claim in claims))


def _alter(claim: Claim) -> Claim | None:
    """A version of the claim that its verifier must reject (None: not alterable)."""
    if isinstance(claim, MetricClaim):
        if claim.metric == 'mean':
            return replace(claim, value=claim.value + 40)
        return replace(claim, value=claim.value + 0.2 if claim.value <= 0.5 else claim.value - 0.2)
    if isinstance(claim, EventCountClaim):
        return replace(claim, count=claim.count + 3)
    if isinstance(claim, PatternClaim):
        return replace(claim, present=not claim.present)
    if isinstance(claim, LabConsistencyClaim):
        return replace(claim, consistent=not claim.consistent)
    return None


class FaultyAugmentation(Augmentation):

    DOSE_TEXT = 'Increase the basal insulin by 2 U.'

    def __init__(self, settings: ShadowingSettings, seed: int, augmentation_id: str = 'faulty'):
        self.augmentation_id = augmentation_id
        self.model = 'oracle-with-injected-faults'
        self._oracle = OracleAugmentation(settings, augmentation_id)
        self._fault_rate = settings.fault_rate
        self._seed = seed
        self._rngs: dict[str, np.random.Generator] = {}

    def _rng(self, dt_id: str) -> np.random.Generator:
        if dt_id not in self._rngs:
            self._rngs[dt_id] = np.random.default_rng([self._seed, zlib.crc32(dt_id.encode())])
        return self._rngs[dt_id]

    def run(self, context: AugmentationContext) -> AugmentationOutput:
        rng = self._rng(context.dt_id)
        claims, faults = [], []
        for claim in self._oracle.claims(context):
            altered = _alter(claim) if not (isinstance(claim, WindowClaim) and claim.end > context.time) else None
            if altered is not None and rng.random() < self._fault_rate:
                faults.append(len(claims))
                claims.append(altered)
            else:
                claims.append(claim)
        lines = [describe(claim) for claim in claims]
        if rng.random() < self._fault_rate:
            faults.append(len(claims))
            lines.append(self.DOSE_TEXT)
        return self._output(context, claims, '\n'.join(lines), tuple(faults))


class WindowForecastAugmentation(Augmentation):

    THRESHOLD = 0.5

    def __init__(self, settings: ShadowingSettings, predictor: WindowPredictor, all_history: bool = False):
        self.augmentation_id = predictor.predictor_id
        self.model = predictor.predictor_id
        self._predictor = predictor
        self._window = self.window_of(settings)
        self._lookback = None if all_history else pd.Timedelta(settings.lookback)
        self._min_coverage = settings.min_coverage

    @staticmethod
    def window_of(settings: ShadowingSettings) -> tuple[pd.Timedelta, pd.Timedelta]:
        return tuple(pd.Timedelta(value) for value in settings.forecast_window)

    def window(self, now: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
        day = now.floor('D')
        return day + self._window[0], day + self._window[1]

    def run(self, context: AugmentationContext) -> AugmentationOutput:
        now = context.time
        start, end = self.window(now)
        features = night_features(context.view, now, start, end, self._lookback, self._min_coverage)
        prediction = self._predictor.predict(features)
        details = {'window_start': str(start), 'window_end': str(end), 'features': features}
        if prediction is None:
            output = self._output(context, [], 'abstained')
        else:
            probability = round(prediction.probability, 4)
            claim = ForecastClaim(start, end, event='hypo', expected=probability >= self.THRESHOLD, probability=probability)
            output = self._output(context, [claim], describe(claim))
            details['prediction'] = prediction.details
        output.details.update(details)
        return output


def build_context(settings: ShadowingSettings) -> ContextFunction:
    return build_context_function(settings.context, pd.Timedelta(settings.lookback), pd.Timedelta(settings.forecast_horizon))


def _logistic_model(settings: ShadowingSettings) -> LogisticModel:
    if settings.logistic_model is None:
        raise ValueError('The logistic augmentation needs shadowing.logistic_model (see e2_evaluate.py fit)')
    model = LogisticModel.load(settings.logistic_model)
    unknown = set(model.features) - set(EVENING_FEATURES) - {HBA1C_FEATURE}
    if unknown:
        raise ValueError(f'Unknown features in {settings.logistic_model}: {", ".join(sorted(unknown))}')
    return model


def _operational_llm(settings: ShadowingSettings) -> Augmentation:
    from operational_llm import OperationalLLMAugmentation
    return OperationalLLMAugmentation(settings)


def build_augmentations(settings: ShadowingSettings, seed: int) -> list[Augmentation]:
    factories = {
        'oracle': lambda: OracleAugmentation(settings),
        'faulty': lambda: FaultyAugmentation(settings, seed),
        'history_14d': lambda: WindowForecastAugmentation(
            settings, HistoricalFrequencyPredictor('history_14d', settings.history_min_nights)),
        'history_all': lambda: WindowForecastAugmentation(
            settings, HistoricalFrequencyPredictor('history_all', settings.history_min_nights), all_history=True),
        'logistic': lambda: WindowForecastAugmentation(settings, LogisticPredictor(_logistic_model(settings))),
        'llm': lambda: _operational_llm(settings),
    }
    unknown = set(settings.augmentations) - set(factories)
    if unknown:
        raise ValueError(f'Unknown augmentations: {", ".join(sorted(unknown))}')
    return [factories[name]() for name in settings.augmentations]
