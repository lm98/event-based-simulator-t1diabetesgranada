import heapq
import itertools
from abc import ABC
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from clinical_context import ClinicalContext
from DT import DT, DTUpdate
from DTAggregate import DTAggregate
from SimulationConfig import SimulationConfig

# Order of the events that happen at the same time: a patient becomes active
# before the DTs synchronise and becomes inactive after them, so that the
# measurements acquired at that instant are received. Custom events (e.g.
# scheduled by a monitor) should use a priority >= 3 to be processed after the
# synchronisation of the same instant.
PRIORITY_PATIENT_ACTIVE = 0
PRIORITY_SYNC = 1
PRIORITY_PATIENT_INACTIVE = 2
PRIORITY_AUGMENTATION = 3


@dataclass(order=True)
class Event:
    time: pd.Timestamp
    priority: int
    event_type: str = field(compare=False)
    payload: dict = field(compare=False, default_factory=dict)


class EventQueue:
    """Events ordered by (time, priority); events with the same key keep their insertion order."""

    def __init__(self):
        self._heap = []
        self._counter = itertools.count()

    def push(self, event: Event):
        heapq.heappush(self._heap, (event.time, event.priority, next(self._counter), event))

    def pop(self) -> Event:
        return heapq.heappop(self._heap)[-1]

    def empty(self) -> bool:
        return len(self._heap) == 0

    def __len__(self) -> int:
        return len(self._heap)


class SimulationState:
    def __init__(self):
        self.active_patients: set[str] = set()
        self.local_dts: dict[str, DT] = {}
        self.last_sync_time: pd.Timestamp | None = None
        # Data received by each DT at the last synchronisation, by DT id
        self.last_updates: dict[str, DTUpdate] = {}


class Monitor(ABC):
    """
    Observer of the simulation. Monitors are notified after every processed
    event and can read the state of the simulator (DTs, DTAs, last updates)
    and schedule new events.
    """

    def __init__(self, simulator: 'Simulator'):
        self._simulator = simulator
        self._simulator.add_monitor(self)

    def on_start(self) -> None:
        """Called when the simulation starts"""

    def on_finish(self) -> None:
        """Called when the simulation ends"""

    def on_event(self, event: Event) -> None:
        """Called after an event has been processed"""


class Simulator:
    """
    Discrete-event simulator that replays the T1DiabetesGranada measurements
    over time. Patients become active at their first measurement and inactive
    at their last one; every sync_interval each DT synchronises with its
    patient (SYNC event) and receives the data acquired since the previous
    synchronisation. DTs are grouped in DTAs (one per hospital).
    """

    def __init__(self,
                 experiment: str,
                 starting_time: pd.Timestamp,
                 ending_time: pd.Timestamp,
                 config: SimulationConfig,
                 seed: int,
                 mapping_dtas_dts: dict[str, list[str]],
                 clinical_context: ClinicalContext | None = None):
        self._queue = EventQueue()
        self._clinical_context = clinical_context
        self._label_horizon = pd.Timedelta(config.label_horizon) if config.label_horizon else None
        self.seed = seed
        self._config = config
        self.time = starting_time
        self._starting_time = starting_time
        self._ending_time = ending_time
        self._sync_interval = pd.Timedelta(config.sync_interval)
        self._state = SimulationState()
        self._handlers: dict[str, Callable[[Event], None]] = {
            'PATIENT_BECOMES_ACTIVE': self.__handle_patient_becomes_active,
            'PATIENT_BECOMES_INACTIVE': self.__handle_patient_becomes_inactive,
            'SYNC': self.__handle_sync,
        }
        self._dtas = {
            dta_id: DTAggregate(dta_id, config.retain_inactive_patient_data)
            for dta_id in mapping_dtas_dts
        }
        self._mapping_dtas_dts = mapping_dtas_dts
        self._dta_by_dt = {
            dt_id: dta_id
            for dta_id, dt_ids in mapping_dtas_dts.items()
            for dt_id in dt_ids
        }
        self._monitors: list[Monitor] = []
        self._experiment = experiment
        self._output_dir = Path(config.data_export_path) / experiment
        # Deactivated DTs that still have to receive their last measurements
        self._dts_to_flush: set[str] = set()

    ## Scheduling and extension points

    def schedule_event(self, event: Event) -> bool:
        if event.time > self._ending_time:
            return False
        self._queue.push(event)
        return True

    def register_handler(self, event_type: str, handler: Callable[[Event], None]) -> None:
        """Adds the handler of a new event type (e.g. events scheduled by a monitor)."""
        if event_type in self._handlers:
            raise ValueError(f'A handler for {event_type} is already registered')
        self._handlers[event_type] = handler

    def add_monitor(self, monitor: Monitor) -> None:
        self._monitors.append(monitor)

    ## Read-only access for monitors

    @property
    def state(self) -> SimulationState:
        return self._state

    @property
    def config(self) -> SimulationConfig:
        return self._config

    @property
    def starting_time(self) -> pd.Timestamp:
        return self._starting_time

    @property
    def ending_time(self) -> pd.Timestamp:
        return self._ending_time

    @property
    def sync_interval(self) -> pd.Timedelta:
        return self._sync_interval

    @property
    def experiment(self) -> str:
        return self._experiment

    @property
    def output_dir(self) -> Path:
        return self._output_dir

    @property
    def clinical_context(self) -> ClinicalContext | None:
        return self._clinical_context

    @property
    def dtas(self) -> dict[str, DTAggregate]:
        return dict(self._dtas)

    @property
    def dta_ids(self) -> list[str]:
        return list(self._dtas.keys())

    def dta(self, dta_id: str) -> DTAggregate:
        return self._dtas[dta_id]

    def dta_id_for_dt(self, dt_id: str) -> str:
        try:
            return self._dta_by_dt[dt_id]
        except KeyError:
            raise KeyError(f'No DTA found for DT {dt_id}') from None

    def dta_population_size(self, dta_id: str) -> int:
        """Number of patients assigned to the institution of a DTA."""
        return len(self._mapping_dtas_dts.get(dta_id, []))

    @property
    def dts(self) -> dict[str, DT]:
        """Every DT created so far (active or not), by id."""
        return dict(self._state.local_dts)

    ## Main loop

    def start(self):
        for monitor in self._monitors:
            monitor.on_start()

        self.__schedule_sync(min(self._starting_time.ceil(self._sync_interval), self._ending_time))

        while not self._queue.empty():
            event = self._queue.pop()
            self.time = event.time
            self.__dispatch(event)

            for monitor in self._monitors:
                monitor.on_event(event)

        for monitor in self._monitors:
            monitor.on_finish()

    def __dispatch(self, event: Event):
        try:
            handler = self._handlers[event.event_type]
        except KeyError:
            raise ValueError(f'No handler registered for event type {event.event_type}') from None
        handler(event)

    ## Handlers

    def __handle_patient_becomes_active(self, event: Event):
        patient_id = event.payload['patient_id']
        current_time = event.time

        if patient_id in self._state.active_patients:
            return

        print(f'========= Patient {patient_id} becoming active at:{current_time} =========')

        if patient_id not in self._state.local_dts:
            data_path = event.payload.get('path') or f'{self._config.data_folder}/{patient_id}.csv'
            self._state.local_dts[patient_id] = DT(
                patient_id,
                data_path,
                self._config.label_column,
                self._config.label_horizon_steps,
                self._label_horizon,
                self._clinical_context.for_patient(patient_id) if self._clinical_context is not None else None,
                self._config.shadowing,
            )

        local_dt = self._state.local_dts[patient_id]
        local_dt.activate(current_time)
        self._state.active_patients.add(patient_id)
        self._dtas[self.dta_id_for_dt(patient_id)].register_active_dt(local_dt)

    def __handle_patient_becomes_inactive(self, event: Event):
        patient_id = event.payload['patient_id']
        if patient_id not in self._state.active_patients:
            return

        print(f'========= Patient {patient_id} becoming inactive at:{event.time} =========')

        dt = self._state.local_dts[patient_id]
        dt.deactivate(event.time)
        self._dtas[self.dta_id_for_dt(patient_id)].unregister_active_dt(patient_id)
        self._state.active_patients.remove(patient_id)
        # Measurements acquired after the last synchronisation are received at the next one
        self._dts_to_flush.add(patient_id)

    def __handle_sync(self, event: Event):
        current_time = event.time
        dt_ids = sorted(self._state.active_patients | self._dts_to_flush)
        self._state.last_updates = {
            dt_id: self._state.local_dts[dt_id].sync(current_time)
            for dt_id in dt_ids
        }
        for dt_id, update in self._state.last_updates.items():
            dt = self._state.local_dts[dt_id]
            if dt.shadowing is not None:
                dt.shadow(update)
        self._state.last_sync_time = current_time
        self._dts_to_flush.clear()
        if current_time < self._ending_time:
            self.__schedule_sync(min(current_time + self._sync_interval, self._ending_time))

    def __schedule_sync(self, time: pd.Timestamp) -> None:
        self.schedule_event(Event(time=time, priority=PRIORITY_SYNC, event_type='SYNC'))
