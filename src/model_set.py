"""
Model Set M and Storage S of the Human Digital Twin (GoodIT 2025, extended):

- GlycemicState: fast timescale, the CGM readings received so far;
- ClinicalContextModel: slow timescale, demographics, diagnoses and lab tests;
- DerivedKnowledge: knowledge produced by the augmentations, each item with
  its provenance and verification status;
- Storage: append-only log of the events and of the outcomes of the
  shadowing function (the history H_t).

Only the shadowing function writes them. Verifiers receive an ObservedView,
which exposes the first two models and never the derived knowledge.
"""
import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from claims import Claim, Status
from clinical_context import HBA1C, PatientContext
from windows import READING_INTERVAL, GlycemicMetrics, glycemic_metrics

TREND_SPAN = pd.Timedelta(minutes=30)


class GlycemicState:

    def __init__(self):
        self._time_buffer = np.empty(1024, dtype='datetime64[ns]')
        self._value_buffer = np.empty(1024, dtype=float)
        self._count = 0
        self._observed_until: pd.Timestamp | None = None

    @property
    def _times(self) -> np.ndarray:
        return self._time_buffer[:self._count]

    @property
    def _values(self) -> np.ndarray:
        return self._value_buffer[:self._count]

    def update(self, measurements: pd.DataFrame, time: pd.Timestamp) -> None:
        new = len(measurements)
        if new:
            needed = self._count + new
            if needed > len(self._time_buffer):
                capacity = max(needed, 2 * len(self._time_buffer))
                self._time_buffer = np.resize(self._time_buffer, capacity)
                self._value_buffer = np.resize(self._value_buffer, capacity)
            self._time_buffer[self._count:needed] = measurements['timestamp'].to_numpy(dtype='datetime64[ns]')
            self._value_buffer[self._count:needed] = measurements['Measurement'].to_numpy(dtype=float)
            self._count = needed
        self._observed_until = time

    @property
    def observed_until(self) -> pd.Timestamp | None:
        """Every reading up to this time has been received."""
        return self._observed_until

    @property
    def reading_count(self) -> int:
        return len(self._values)

    @property
    def last_reading(self) -> tuple[pd.Timestamp, float] | None:
        if len(self._values) == 0:
            return None
        return pd.Timestamp(self._times[-1]), float(self._values[-1])

    def _bounds(self, start: pd.Timestamp, end: pd.Timestamp) -> tuple[int, int]:
        return (
            int(self._times.searchsorted(start.to_datetime64(), side='right')),
            int(self._times.searchsorted(end.to_datetime64(), side='right')),
        )

    def window(self, start: pd.Timestamp, end: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
        """Times and values of the readings in (start, end]."""
        first, last = self._bounds(start, end)
        return self._times[first:last], self._values[first:last]

    def coverage(self, start: pd.Timestamp, end: pd.Timestamp) -> float:
        expected = (end - start) / READING_INTERVAL
        if expected <= 0:
            return 0.0
        times, _ = self.window(start, end)
        return min(1.0, len(np.unique(times.astype(np.int64) // READING_INTERVAL.value)) / expected)

    def metrics(self, start: pd.Timestamp, end: pd.Timestamp) -> GlycemicMetrics | None:
        return glycemic_metrics(self.window(start, end)[1])

    def trend(self, time: pd.Timestamp, span: pd.Timedelta = TREND_SPAN) -> float | None:
        """Slope in mg/dL per minute of the readings in (time - span, time]."""
        times, values = self.window(time - span, time)
        if len(values) < 2:
            return None
        minutes = (times - times[0]).astype('timedelta64[s]').astype(float) / 60
        if minutes[-1] == 0:
            return None
        return float(np.polyfit(minutes, values, 1)[0])


class ClinicalContextModel:

    def __init__(self, context: PatientContext | None):
        self._context = context
        self._lab_tests = pd.DataFrame(columns=context.lab_tests.columns if context is not None else ['available_at'])

    def update(self, lab_tests: pd.DataFrame) -> None:
        if not lab_tests.empty:
            self._lab_tests = lab_tests if self._lab_tests.empty else pd.concat([self._lab_tests, lab_tests], ignore_index=True)

    @property
    def sex(self) -> str | None:
        return self._context.sex if self._context is not None else None

    def age_at(self, time: pd.Timestamp) -> int | None:
        return self._context.age_at(time) if self._context is not None else None

    @property
    def diagnoses(self) -> pd.DataFrame:
        return self._context.diagnoses if self._context is not None else pd.DataFrame(columns=['Code', 'Description'])

    @property
    def lab_tests(self) -> pd.DataFrame:
        return self._lab_tests

    def latest_lab(self, name: str, until: pd.Timestamp | None = None) -> pd.Series | None:
        """Last valid result of a lab test available by until (default: received so far)."""
        labs = self._lab_tests
        if labs.empty:
            return None
        selected = (labs['Name'] == name) & labs['valid']
        if until is not None:
            selected &= labs['available_at'] <= until
        rows = labs[selected]
        return None if rows.empty else rows.iloc[-1]

    def latest_hba1c(self, until: pd.Timestamp | None = None) -> pd.Series | None:
        return self.latest_lab(HBA1C, until)


@dataclass(frozen=True)
class ObservedView:
    """What verifiers may read: the observed state, never the derived knowledge."""
    glycemic: GlycemicState
    clinical: ClinicalContextModel


@dataclass(frozen=True)
class Provenance:
    augmentation_id: str
    model: str
    emitted_at: pd.Timestamp
    output_id: str
    input_digest: str
    context_item_ids: tuple[str, ...] = ()


@dataclass
class StatusChange:
    time: pd.Timestamp
    status: Status
    reason: str = ''
    evidence: dict = field(default_factory=dict)


@dataclass
class KnowledgeItem:
    item_id: str
    claim: Claim
    text: str
    provenance: Provenance
    category: str
    status: Status
    history: list[StatusChange] = field(default_factory=list)
    in_model_from: pd.Timestamp | None = None
    in_model_until: pd.Timestamp | None = None
    meta: dict = field(default_factory=dict)

    @property
    def in_model(self) -> bool:
        return self.in_model_from is not None and self.in_model_until is None

    @property
    def resolved_at(self) -> pd.Timestamp | None:
        return self.history[-1].time if self.history and self.status != Status.PENDING else None


class DerivedKnowledge:

    def __init__(self):
        self._items: dict[str, KnowledgeItem] = {}

    def add(self, item: KnowledgeItem) -> None:
        self._items[item.item_id] = item

    def get(self, item_id: str) -> KnowledgeItem:
        return self._items[item_id]

    @property
    def all_items(self) -> list[KnowledgeItem]:
        """Every item ever produced, in the model or not (for logging)."""
        return list(self._items.values())

    def in_model(self) -> list[KnowledgeItem]:
        return [item for item in self._items.values() if item.in_model]


@dataclass(frozen=True)
class StorageRecord:
    time: pd.Timestamp
    event_type: str
    data: dict


class Storage:

    def __init__(self):
        self._records: list[StorageRecord] = []

    def append(self, time: pd.Timestamp, event_type: str, **data) -> None:
        self._records.append(StorageRecord(time, event_type, data))

    @property
    def records(self) -> list[StorageRecord]:
        return list(self._records)

    def between(self, start: pd.Timestamp, end: pd.Timestamp) -> list[StorageRecord]:
        return [record for record in self._records if start < record.time <= end]


class ModelSet:

    def __init__(self, context: PatientContext | None):
        self.glycemic = GlycemicState()
        self.clinical = ClinicalContextModel(context)
        self.knowledge = DerivedKnowledge()
        self._item_ids = itertools.count()

    def observed_view(self) -> ObservedView:
        return ObservedView(self.glycemic, self.clinical)

    def next_item_id(self, dt_id: str) -> str:
        return f'{dt_id}-K{next(self._item_ids):05d}'
