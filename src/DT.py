from dataclasses import dataclass, field

import pandas as pd

from clinical_context import PatientContext
from dataset import load_patient_data
from model_set import ModelSet, Storage
from shadowing import AugmentationOutput, ShadowingFunction, ShadowingOutcome, ShadowingSettings

_NEVER = pd.Timestamp.max


@dataclass(frozen=True)
class DTUpdate:
    """Data received by a DT at one synchronisation with its patient."""
    dt_id: str
    time: pd.Timestamp
    # Measurements acquired since the previous synchronisation
    measurements: pd.DataFrame
    # Rows whose label became observable since the previous synchronisation
    labels: pd.DataFrame
    # Lab test results available since the previous synchronisation (empty
    # when the simulation has no clinical context)
    lab_tests: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def is_empty(self) -> bool:
        return self.measurements.empty and self.labels.empty and self.lab_tests.empty


class DT:
    """
    Digital Twin of a patient. It replays the patient's measurements over
    time: at each synchronisation (sync) it receives the measurements acquired
    up to the current simulation time, the labels that have become observable
    by then and, with a clinical context, the lab test results available by
    then. It never sees data from the future. The static part of the context
    (sex, birth year, diagnoses) is known from its creation.

    With shadowing settings the DT also has a Model Set, a Storage and the
    extended shadowing function: sync() is its Physical Interface, and
    shadow() applies sigma to an e_PT (the DTUpdate) or an e_AUG.
    """

    def __init__(
        self,
        dt_id: str,
        data_path: str,
        label_column: str,
        label_horizon_steps: int,
        label_horizon: pd.Timedelta | None = None,
        context: PatientContext | None = None,
        shadowing: ShadowingSettings | None = None,
    ):
        self._dt_id = dt_id
        self._label_column = label_column
        self._data = load_patient_data(data_path, label_column, label_horizon_steps, label_horizon)
        self._has_label = self._data[label_column].notna().to_numpy()
        self._label_observed_at = self._data['label_observed_at'].fillna(_NEVER).to_numpy()
        self._context = context
        self._lab_tests = context.lab_tests if context is not None else pd.DataFrame(columns=['available_at'])
        self._received_lab_tests = 0
        self._observable_labels = 0
        self._is_active = False
        self._activated_at = None
        self._deactivated_at = None
        self._dt_aggregate = None
        # Synchronisation state: time of the last sync and number of rows received
        self._last_sync_time = None
        self._acquired_rows = 0
        self._model_set = None
        self._storage = None
        self._shadowing = None
        if shadowing is not None:
            self._model_set = ModelSet(context)
            self._storage = Storage()
            self._shadowing = ShadowingFunction(dt_id, self._model_set, self._storage, shadowing)

    @property
    def dt_id(self) -> str:
        return self._dt_id

    @property
    def label_column(self) -> str:
        return self._label_column

    def activate(self, current_time: pd.Timestamp) -> None:
        self._is_active = True
        self._activated_at = current_time

    def deactivate(self, current_time: pd.Timestamp) -> None:
        self._is_active = False
        self._deactivated_at = current_time

    @property
    def is_active(self) -> bool:
        return self._is_active

    @property
    def activated_at(self) -> pd.Timestamp | None:
        return self._activated_at

    @property
    def deactivated_at(self) -> pd.Timestamp | None:
        return self._deactivated_at

    @property
    def dt_aggregate(self):
        return self._dt_aggregate

    @dt_aggregate.setter
    def dt_aggregate(self, dta) -> None:
        self._dt_aggregate = dta

    @property
    def last_sync_time(self) -> pd.Timestamp | None:
        return self._last_sync_time

    @property
    def context(self) -> PatientContext | None:
        return self._context

    @property
    def model_set(self) -> ModelSet | None:
        return self._model_set

    @property
    def storage(self) -> Storage | None:
        return self._storage

    @property
    def shadowing(self) -> ShadowingFunction | None:
        return self._shadowing

    def shadow(self, event: 'DTUpdate | AugmentationOutput') -> ShadowingOutcome:
        if self._shadowing is None:
            raise RuntimeError(f'DT {self._dt_id} has no shadowing function')
        if isinstance(event, DTUpdate):
            return self._shadowing.on_physical(event)
        if isinstance(event, AugmentationOutput):
            return self._shadowing.on_augmentation(event)
        raise TypeError(f'Unknown event for the shadowing function: {type(event).__name__}')

    def _labeled_rows(self, current_time: pd.Timestamp) -> int:
        return int(self._label_observed_at.searchsorted(current_time.to_datetime64(), side='right'))

    def _rows_with_label(self, start: int, end: int) -> pd.DataFrame:
        rows = self._data.iloc[start:end]
        has_label = self._has_label[start:end]
        return rows if has_label.all() else rows[has_label]

    def has_pending_data(self, current_time: pd.Timestamp) -> bool:
        """True if some measurement up to current_time has not been received yet."""
        return self._data['timestamp'].searchsorted(current_time, side='right') > self._acquired_rows

    def sync(self, current_time: pd.Timestamp) -> DTUpdate:
        """Receives the measurements acquired in (last sync, current_time]."""
        if self._last_sync_time is not None and current_time < self._last_sync_time:
            raise ValueError(
                f'DT {self._dt_id}: cannot synchronise at {current_time}, '
                f'already synchronised at {self._last_sync_time}'
            )
        acquired_rows = int(self._data['timestamp'].searchsorted(current_time, side='right'))
        new_measurements = self._data.iloc[self._acquired_rows:acquired_rows]
        observable_labels = self._labeled_rows(current_time)
        new_labels = self._rows_with_label(self._observable_labels, observable_labels)
        received_lab_tests = int(self._lab_tests['available_at'].searchsorted(current_time, side='right'))
        new_lab_tests = self._lab_tests.iloc[self._received_lab_tests:received_lab_tests]
        self._acquired_rows = acquired_rows
        self._observable_labels = observable_labels
        self._received_lab_tests = received_lab_tests
        self._last_sync_time = current_time
        return DTUpdate(
            dt_id=self._dt_id,
            time=current_time,
            measurements=new_measurements,
            labels=new_labels,
            lab_tests=new_lab_tests,
        )

    @property
    def measurements(self) -> pd.DataFrame:
        """Every measurement received so far."""
        return self._data.iloc[:self._acquired_rows]

    @property
    def labeled_measurements(self) -> pd.DataFrame:
        """Measurements received so far whose label is already observable."""
        return self._rows_with_label(0, self._observable_labels)

    @property
    def lab_tests(self) -> pd.DataFrame:
        """Lab test results received so far."""
        return self._lab_tests.iloc[:self._received_lab_tests]

    @property
    def measurement_count(self) -> int:
        return self._acquired_rows

    @property
    def total_measurement_count(self) -> int:
        """Measurements of the whole patient history (received or not)."""
        return len(self._data)

    def __repr__(self) -> str:
        return f'DT({self._dt_id})'
