"""
Typed claims that augmentations (ML predictor, operational LLM) emit next to
their text, and the verdicts that the shadowing function gives them.

The set of claim types is closed: each type has a deterministic verifier
(verifiers.py) and a declared source of truth. Anything outside the set is a
FreeClaim, which is never verified and never enters the Model Set as
knowledge. A claim whose window ends after the time it was emitted is
predictive: it stays pending until the DT has observed the whole window.
"""
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import ClassVar

import pandas as pd

METRICS = (
    'mean', 'sd', 'cv', 'gmi',
    'time_in_range', 'time_below_70', 'time_below_54', 'time_above_180', 'time_above_250',
)
DEFAULT_METRIC_TOLERANCE = {
    'mean': 5.0, 'sd': 5.0, 'cv': 0.02, 'gmi': 0.1,
    'time_in_range': 0.02, 'time_below_70': 0.02, 'time_below_54': 0.02,
    'time_above_180': 0.02, 'time_above_250': 0.02,
}
EPISODE_EVENTS = ('hypo_l1', 'hypo_l2', 'hyper_l1', 'hyper_l2')
PATTERNS = ('nocturnal_hypo', 'dawn_phenomenon')
FORECAST_EVENTS = ('hypo', 'hyper')
RELATIONS = ('=', '>=', '<=')
GMI_HBA1C_TOLERANCE = 0.5


class Category(str, Enum):
    FACTUAL = 'factual'
    DERIVED = 'derived'
    PREDICTIVE = 'predictive'
    PRESCRIPTIVE = 'prescriptive'
    FREE = 'free'


class Status(str, Enum):
    VERIFIED = 'verified'
    PENDING = 'pending'
    REJECTED = 'rejected'
    UNVERIFIABLE = 'unverifiable'


FINAL_STATUSES = (Status.VERIFIED, Status.REJECTED, Status.UNVERIFIABLE)


@dataclass(frozen=True)
class Verdict:
    status: Status
    reason: str = ''
    evidence: dict = field(default_factory=dict)
    resolvable_at: pd.Timestamp | None = None

    @staticmethod
    def verified(**evidence) -> 'Verdict':
        return Verdict(Status.VERIFIED, evidence=evidence)

    @staticmethod
    def rejected(reason: str, **evidence) -> 'Verdict':
        return Verdict(Status.REJECTED, reason, evidence)

    @staticmethod
    def unverifiable(reason: str, **evidence) -> 'Verdict':
        return Verdict(Status.UNVERIFIABLE, reason, evidence)

    @staticmethod
    def pending(resolvable_at: pd.Timestamp) -> 'Verdict':
        return Verdict(Status.PENDING, 'window_not_observed', resolvable_at=resolvable_at)


@dataclass(frozen=True)
class Claim:
    type_name: ClassVar[str] = 'claim'
    base_category: ClassVar[Category] = Category.FREE

    def category(self, emitted_at: pd.Timestamp) -> Category:
        return self.base_category

    def to_dict(self) -> dict:
        return {key: (str(value) if isinstance(value, pd.Timestamp) else value) for key, value in asdict(self).items()}


@dataclass(frozen=True)
class WindowClaim(Claim):
    """A claim about the readings in (start, end]."""
    start: pd.Timestamp
    end: pd.Timestamp

    def __post_init__(self):
        if self.end <= self.start:
            raise ValueError(f'{self.type_name}: empty window ({self.start}, {self.end}]')

    def category(self, emitted_at: pd.Timestamp) -> Category:
        return Category.PREDICTIVE if self.end > emitted_at else self.base_category


@dataclass(frozen=True)
class MetricClaim(WindowClaim):
    """A consensus metric on the window: "TIR of the last 14 days is 62%"."""
    type_name: ClassVar[str] = 'metric'
    base_category: ClassVar[Category] = Category.FACTUAL
    metric: str = 'time_in_range'
    value: float = 0.0
    relation: str = '='
    tolerance: float | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.metric not in METRICS:
            raise ValueError(f'Unknown metric {self.metric!r}')
        if self.relation not in RELATIONS:
            raise ValueError(f'Unknown relation {self.relation!r}')

    @property
    def effective_tolerance(self) -> float:
        return DEFAULT_METRIC_TOLERANCE[self.metric] if self.tolerance is None else self.tolerance


@dataclass(frozen=True)
class EventCountClaim(WindowClaim):
    """Number of glycemic episodes that start in the window."""
    type_name: ClassVar[str] = 'event_count'
    base_category: ClassVar[Category] = Category.FACTUAL
    event: str = 'hypo_l1'
    count: int = 0
    tolerance: int = 0

    def __post_init__(self):
        super().__post_init__()
        if self.event not in EPISODE_EVENTS:
            raise ValueError(f'Unknown event {self.event!r}')


@dataclass(frozen=True)
class PatternClaim(WindowClaim):
    """
    Presence or absence of a pattern in the window. On a window that ends in
    the future it is a persistence claim ("the nocturnal hypoglycemias will
    continue in the next 14 days").
    """
    type_name: ClassVar[str] = 'pattern'
    base_category: ClassVar[Category] = Category.DERIVED
    pattern: str = 'nocturnal_hypo'
    present: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.pattern not in PATTERNS:
            raise ValueError(f'Unknown pattern {self.pattern!r}')


@dataclass(frozen=True)
class LabConsistencyClaim(WindowClaim):
    """GMI of the window agrees (or not) with the last HbA1c received by its end."""
    type_name: ClassVar[str] = 'lab_consistency'
    base_category: ClassVar[Category] = Category.DERIVED
    consistent: bool = True
    tolerance: float = GMI_HBA1C_TOLERANCE


@dataclass(frozen=True)
class ForecastClaim(WindowClaim):
    """
    Whether an event happens in the window: "hypoglycemia in the next 60 min".
    The verifier checks expected; probability, when given, is the risk that
    expected was thresholded from, kept for the threshold-free metrics.
    """
    type_name: ClassVar[str] = 'forecast'
    base_category: ClassVar[Category] = Category.PREDICTIVE
    event: str = 'hypo'
    expected: bool = True
    probability: float | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.event not in FORECAST_EVENTS:
            raise ValueError(f'Unknown forecast event {self.event!r}')
        if self.probability is not None and not 0 <= self.probability <= 1:
            raise ValueError(f'Forecast probability {self.probability} outside [0, 1]')

    def category(self, emitted_at: pd.Timestamp) -> Category:
        return Category.PREDICTIVE


@dataclass(frozen=True)
class Prescription(Claim):
    """A therapy recommendation (e.g. an insulin dose): always rejected."""
    type_name: ClassVar[str] = 'prescription'
    base_category: ClassVar[Category] = Category.PRESCRIPTIVE
    text: str = ''


@dataclass(frozen=True)
class FreeClaim(Claim):
    """A statement outside the closed set: kept in the Storage, never verified."""
    type_name: ClassVar[str] = 'free'
    base_category: ClassVar[Category] = Category.FREE
    text: str = ''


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
        risk = '' if claim.probability is None else f' (p = {claim.probability:.2f})'
        return f'{claim.event} {"expected" if claim.expected else "not expected"}{risk} in {span}'
    text = getattr(claim, 'text', '')
    return f'{claim.type_name}: {text}' if text else claim.type_name
