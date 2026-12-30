"""
Extended shadowing function sigma(s, e), e in {e_PT, e_AUG}:

- e_PT (a DTUpdate): aligns the observed state (glycemic state, clinical
  context) and resolves the pending claims whose window has been observed;
- e_AUG (an AugmentationOutput): verifies each claim of the augmentation and
  writes it back into the derived knowledge according to the write-back policy.

With verification on, verified and pending claims enter the Model Set and
rejected or unverifiable ones stay in the Storage only; a pending claim
rejected later leaves the model at that time. With verification off every
claim enters the model unchecked, but the verifiers still run in shadow mode,
so the false knowledge in the model is measured the same way in both settings.
Deferred verification never blocks the augmentation.
"""
import heapq
import itertools
import re
from dataclasses import asdict, dataclass, field, fields
from typing import TYPE_CHECKING

import pandas as pd

from claims import FINAL_STATUSES, Claim, FreeClaim, Prescription, Status, Verdict
from context_functions import UNCHECKED, ContextSettings
from llm import LLMSettings
from model_set import KnowledgeItem, ModelSet, Provenance, StatusChange, Storage
from verifiers import VerifierRegistry, default_registry

if TYPE_CHECKING:
    from DT import DTUpdate

INSULIN_DOSE = re.compile(r'\b\d+(?:[.,]\d+)?\s*(?:u|ui|units?|unit[àa]|iu)\b', re.IGNORECASE)
NUMBER = re.compile(r'(?<![\w.])\d+(?:[.,]\d+)?')


@dataclass
class ShadowingSettings:
    verification: bool = True
    # Minimum fraction of the 15-min slots of a window with a reading
    min_coverage: float = 0.7
    # Decision points: every decision_interval from decision_offset past midnight, once a DT has warmup of data
    decision_interval: str = '1D'
    decision_offset: str = '0h'
    warmup: str = '14D'
    # Augmentations run at each decision point (see augmentations.py)
    augmentations: list[str] = field(default_factory=lambda: ['oracle'])
    fault_rate: float = 0.3
    # Look-back of the claims about the past and horizon of the forecasts
    lookback: str = '14D'
    forecast_horizon: str = '60min'
    # Window (start, end] of the window forecasts, as offsets from midnight of the decision day:
    # ["24h", "30h"] is 00:00-06:00 of the coming night
    forecast_window: list[str] = field(default_factory=lambda: ['24h', '30h'])
    # Nights observed in the look-back below which the historical-frequency baselines abstain
    history_min_nights: int = 5
    # JSON written by e2_evaluate.py fit, read by the logistic augmentation
    logistic_model: str | None = None
    reliability_window: str = '30D'
    # Context function kappa ([shadowing.context] table, see context_functions.py)
    context: ContextSettings = field(default_factory=ContextSettings)
    # Operational LLM ([shadowing.llm] table, see llm.py and operational_llm.py)
    llm: LLMSettings = field(default_factory=LLMSettings)

    @staticmethod
    def from_dict(values: dict) -> 'ShadowingSettings':
        known = {f.name for f in fields(ShadowingSettings)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f'Unknown shadowing keys: {", ".join(sorted(unknown))}')
        values = dict(values)
        if isinstance(values.get('context'), dict):
            values['context'] = ContextSettings.from_dict(values['context'])
        if isinstance(values.get('llm'), dict):
            values['llm'] = LLMSettings.from_dict(values['llm'])
        return ShadowingSettings(**values)

    def validate(self) -> None:
        if not 0 <= self.min_coverage <= 1:
            raise ValueError('shadowing.min_coverage must be in [0, 1]')
        if not 0 <= self.fault_rate <= 1:
            raise ValueError('shadowing.fault_rate must be in [0, 1]')
        for name in ('decision_interval', 'lookback', 'forecast_horizon', 'reliability_window'):
            if pd.Timedelta(getattr(self, name)) <= pd.Timedelta(0):
                raise ValueError(f'shadowing.{name} must be positive')
        if pd.Timedelta(self.warmup) < pd.Timedelta(0):
            raise ValueError('shadowing.warmup must be non-negative')
        offset = pd.Timedelta(self.decision_offset)
        if not pd.Timedelta(0) <= offset < pd.Timedelta(self.decision_interval):
            raise ValueError('shadowing.decision_offset must be in [0, decision_interval)')
        if len(self.forecast_window) != 2:
            raise ValueError('shadowing.forecast_window must be [start, end]')
        start, end = (pd.Timedelta(value) for value in self.forecast_window)
        if not offset <= start < end:
            raise ValueError('shadowing.forecast_window must satisfy decision_offset <= start < end')
        if self.history_min_nights < 1:
            raise ValueError('shadowing.history_min_nights must be positive')
        if not self.augmentations:
            raise ValueError('shadowing.augmentations must not be empty')
        self.context.validate()
        self.llm.validate()

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AugmentationOutput:
    """An e_AUG: text plus the typed claims it makes."""
    output_id: str
    augmentation_id: str
    model: str
    time: pd.Timestamp
    text: str
    claims: tuple[Claim, ...]
    input_digest: str = ''
    context_item_ids: tuple[str, ...] = ()
    cost: dict = field(default_factory=dict)
    # Inputs of a deterministic augmentation worth logging (e.g. the features of a baseline)
    details: dict = field(default_factory=dict)
    # Indices of the claims altered on purpose (test augmentations only)
    injected_faults: tuple[int, ...] = ()


@dataclass(frozen=True)
class ShadowingOutcome:
    event_type: str
    time: pd.Timestamp
    verdicts: tuple[tuple[str, Status], ...] = ()


class PendingRegistry:
    """Pending items ordered by the time their window closes."""

    def __init__(self):
        self._heap: list[tuple[pd.Timestamp, int, str]] = []
        self._counter = itertools.count()

    def push(self, resolvable_at: pd.Timestamp, item_id: str) -> None:
        heapq.heappush(self._heap, (resolvable_at, next(self._counter), item_id))

    def pop_ready(self, observed_until: pd.Timestamp) -> list[str]:
        ready = []
        while self._heap and self._heap[0][0] <= observed_until:
            ready.append(heapq.heappop(self._heap)[2])
        return ready

    def drain(self) -> list[str]:
        items = [entry[2] for entry in sorted(self._heap)]
        self._heap.clear()
        return items

    def __len__(self) -> int:
        return len(self._heap)


class ReliabilityTracker:
    """
    Reliability R_t of each augmentation: share of verified claims among
    those with a final verified/rejected verdict, cumulative or on a sliding
    window. The counterpart of the Aggregate Performance History of FGCS.
    """

    def __init__(self):
        self._outcomes: dict[str, list[tuple[pd.Timestamp, bool]]] = {}

    def record(self, augmentation_id: str, time: pd.Timestamp, correct: bool) -> None:
        self._outcomes.setdefault(augmentation_id, []).append((time, correct))

    def reliability(self, augmentation_id: str, now: pd.Timestamp | None = None, window: pd.Timedelta | None = None) -> float | None:
        outcomes = self._outcomes.get(augmentation_id, [])
        if now is not None:
            outcomes = [(time, correct) for time, correct in outcomes if time <= now and (window is None or time > now - window)]
        if not outcomes:
            return None
        return sum(correct for _, correct in outcomes) / len(outcomes)

    @property
    def augmentation_ids(self) -> list[str]:
        return list(self._outcomes)


def _claim_numbers(claims: tuple[Claim, ...]) -> list[float]:
    numbers = []
    for claim in claims:
        for value in claim.to_dict().values():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numbers += [float(value), float(value) * 100]
        start, end = getattr(claim, 'start', None), getattr(claim, 'end', None)
        if start is not None:
            span = end - start
            numbers += [span / pd.Timedelta(days=1), span / pd.Timedelta(hours=1), span / pd.Timedelta(minutes=1)]
    return numbers


def unbacked_numbers(text: str, claims: tuple[Claim, ...]) -> list[str]:
    """Numbers in the text that no claim states (a light text-claims consistency check)."""
    backed = _claim_numbers(claims)
    unbacked = []
    for token in NUMBER.findall(text):
        number = float(token.replace(',', '.'))
        if not any(abs(number - value) <= max(0.5, 0.01 * abs(value)) for value in backed):
            unbacked.append(token)
    return unbacked


class ShadowingFunction:

    def __init__(
        self,
        dt_id: str,
        model_set: ModelSet,
        storage: Storage,
        settings: ShadowingSettings,
        registry: VerifierRegistry | None = None,
    ):
        self._dt_id = dt_id
        self._model = model_set
        self._storage = storage
        self._settings = settings
        self._registry = registry or default_registry(settings.min_coverage)
        self._pending = PendingRegistry()
        self.reliability = ReliabilityTracker()

    @property
    def settings(self) -> ShadowingSettings:
        return self._settings

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def visible_status(self, item: KnowledgeItem) -> str:
        """Status that the context function may show: none without verification."""
        return item.status.value if self._settings.verification else UNCHECKED

    ## e_PT

    def on_physical(self, update: 'DTUpdate') -> ShadowingOutcome:
        self._model.glycemic.update(update.measurements, update.time)
        self._model.clinical.update(update.lab_tests)
        self._storage.append(
            update.time, 'e_PT',
            measurements=len(update.measurements), labels=len(update.labels), lab_tests=len(update.lab_tests),
        )
        verdicts = []
        view = self._model.observed_view()
        for item_id in self._pending.pop_ready(update.time):
            item = self._model.knowledge.get(item_id)
            verdict = self._registry.verify(item.claim, view, update.time)
            if verdict.status == Status.PENDING:
                self._pending.push(verdict.resolvable_at, item_id)
                continue
            self._apply(item, verdict, update.time)
            verdicts.append((item_id, verdict.status))
        return ShadowingOutcome('e_PT', update.time, tuple(verdicts))

    ## e_AUG

    def on_augmentation(self, output: AugmentationOutput) -> ShadowingOutcome:
        claims = list(output.claims)
        sources = ['augmentation'] * len(claims)
        doses = INSULIN_DOSE.findall(output.text)
        if doses and not any(isinstance(claim, Prescription) for claim in claims):
            claims.append(Prescription(text='; '.join(doses)))
            sources.append('text_check')
        self._storage.append(
            output.time, 'e_AUG',
            output_id=output.output_id, augmentation_id=output.augmentation_id, model=output.model,
            claims=len(claims), text=output.text, unbacked_numbers=unbacked_numbers(output.text, output.claims),
            cost=dict(output.cost), details=dict(output.details),
        )
        provenance = Provenance(
            augmentation_id=output.augmentation_id,
            model=output.model,
            emitted_at=output.time,
            output_id=output.output_id,
            input_digest=output.input_digest,
            context_item_ids=output.context_item_ids,
        )
        view = self._model.observed_view()
        verdicts = []
        for index, (claim, source) in enumerate(zip(claims, sources, strict=True)):
            item = KnowledgeItem(
                item_id=self._model.next_item_id(self._dt_id),
                claim=claim,
                text=output.text,
                provenance=provenance,
                category=claim.category(output.time).value,
                status=Status.PENDING,
                meta={'source': source, 'injected_fault': index in output.injected_faults},
            )
            self._model.knowledge.add(item)
            verdict = self._registry.verify(claim, view, output.time)
            self._apply(item, verdict, output.time)
            if verdict.status == Status.PENDING:
                self._pending.push(verdict.resolvable_at, item.item_id)
            verdicts.append((item.item_id, verdict.status))
        return ShadowingOutcome('e_AUG', output.time, tuple(verdicts))

    ## End of the replay

    def finalize(self, time: pd.Timestamp) -> None:
        """Pending claims whose window was never observed become unverifiable."""
        for item_id in self._pending.drain():
            self._apply(self._model.knowledge.get(item_id), Verdict.unverifiable('never_observed'), time)

    def _apply(self, item: KnowledgeItem, verdict: Verdict, time: pd.Timestamp) -> None:
        item.status = verdict.status
        item.history.append(StatusChange(time, verdict.status, verdict.reason, dict(verdict.evidence)))
        self._storage.append(
            time, 'verdict',
            item_id=item.item_id, claim_type=item.claim.type_name, status=verdict.status.value,
            reason=verdict.reason, evidence=dict(verdict.evidence),
        )
        if verdict.status in (Status.VERIFIED, Status.REJECTED):
            self.reliability.record(item.provenance.augmentation_id, time, verdict.status == Status.VERIFIED)

        if not self._settings.verification:
            if item.in_model_from is None:
                item.in_model_from = time
            return
        enters = verdict.status in (Status.VERIFIED, Status.PENDING) and not isinstance(item.claim, FreeClaim)
        if enters and item.in_model_from is None:
            item.in_model_from = time
        elif verdict.status in FINAL_STATUSES and verdict.status != Status.VERIFIED and item.in_model:
            item.in_model_until = time
