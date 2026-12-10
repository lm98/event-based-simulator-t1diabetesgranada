"""
Augmentations and context function.

The context function kappa(M, S, H_t, q) turns the state of the DT into the
input of an augmentation. Every augmentation reads the DT only through it, so
the experimental conditions differ only in kappa. This module has the minimal
kappa (the observed state plus the visible derived knowledge) and two test
augmentations with a known answer:

- OracleAugmentation emits true claims computed by the detectors, plus
  forecasts from a simple persistence rule;
- FaultyAugmentation emits the oracle's claims and alters some of them with a
  known probability, and sometimes adds an insulin dose to its text. The
  shadowing function must reject exactly the altered claims.

The LSTM and the LLM agents implement the same Augmentation interface.
"""
import hashlib
import zlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace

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
)
from detectors import PATTERN_DETECTORS, count_episodes
from model_set import KnowledgeItem, ObservedView, StorageRecord
from shadowing import AugmentationOutput, ShadowingSettings
from windows import HYPO_LEVEL_1


@dataclass(frozen=True)
class AugmentationContext:
    dt_id: str
    time: pd.Timestamp
    view: ObservedView
    knowledge: tuple[tuple[KnowledgeItem, str], ...]
    history: tuple[StorageRecord, ...]
    query: str | None
    digest: str


class ContextFunction(ABC):

    @abstractmethod
    def build(self, dt, time: pd.Timestamp, query: str | None = None) -> AugmentationContext:
        """Context for an augmentation of dt at time."""


class ObservedStateContext(ContextFunction):
    """Minimal kappa: observed state, visible derived knowledge, recent history."""

    def __init__(self, lookback: pd.Timedelta):
        self._lookback = lookback

    def build(self, dt, time: pd.Timestamp, query: str | None = None) -> AugmentationContext:
        shadowing = dt.shadowing
        knowledge = tuple((item, shadowing.visible_status(item)) for item in dt.model_set.knowledge.in_model())
        history = tuple(dt.storage.between(time - self._lookback, time))
        glycemic = dt.model_set.glycemic
        fingerprint = '|'.join([
            dt.dt_id, str(time), str(glycemic.reading_count), str(len(dt.model_set.clinical.lab_tests)),
            ','.join(f'{item.item_id}:{status}' for item, status in knowledge), query or '',
        ])
        return AugmentationContext(
            dt_id=dt.dt_id,
            time=time,
            view=dt.model_set.observed_view(),
            knowledge=knowledge,
            history=history,
            query=query,
            digest=hashlib.sha256(fingerprint.encode()).hexdigest()[:16],
        )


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
            context_item_ids=tuple(item.item_id for item, _ in context.knowledge),
            injected_faults=injected_faults,
        )


def describe(claim: Claim) -> str:
    if isinstance(claim, WindowClaim):
        span = f'({claim.start:%Y-%m-%d %H:%M}, {claim.end:%Y-%m-%d %H:%M}]'
    if isinstance(claim, MetricClaim):
        return f'{claim.metric} {claim.relation} {claim.value:.3g} in {span}'
    if isinstance(claim, EventCountClaim):
        return f'{claim.count} {claim.event} episodes in {span}'
    if isinstance(claim, PatternClaim):
        return f'{claim.pattern} {"present" if claim.present else "absent"} in {span}'
    if isinstance(claim, LabConsistencyClaim):
        return f'GMI {"consistent" if claim.consistent else "inconsistent"} with the last HbA1c in {span}'
    if isinstance(claim, ForecastClaim):
        return f'{claim.event} {"expected" if claim.expected else "not expected"} in {span}'
    return getattr(claim, 'text', claim.type_name)


class OracleAugmentation(Augmentation):

    def __init__(self, settings: ShadowingSettings, augmentation_id: str = 'oracle'):
        self.augmentation_id = augmentation_id
        self.model = 'deterministic-detectors'
        self._lookback = pd.Timedelta(settings.lookback)
        self._horizon = pd.Timedelta(settings.forecast_horizon)
        self._min_coverage = settings.min_coverage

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
        last = glycemic.last_reading
        if last is not None and now - last[0] <= pd.Timedelta(minutes=30):
            trend = glycemic.trend(now) or 0.0
            expected = last[1] + trend * self._horizon.total_seconds() / 60 < HYPO_LEVEL_1
            claims.append(ForecastClaim(now, now + self._horizon, event='hypo', expected=bool(expected)))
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


def build_augmentations(settings: ShadowingSettings, seed: int) -> list[Augmentation]:
    factories = {
        'oracle': lambda: OracleAugmentation(settings),
        'faulty': lambda: FaultyAugmentation(settings, seed),
    }
    unknown = set(settings.augmentations) - set(factories)
    if unknown:
        raise ValueError(f'Unknown augmentations: {", ".join(sorted(unknown))}')
    return [factories[name]() for name in settings.augmentations]
