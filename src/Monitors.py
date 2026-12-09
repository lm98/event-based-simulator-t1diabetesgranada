import numpy as np
import pandas as pd

from dataset import CLASS_NAMES
from simulator import Event, Monitor, Simulator


class ReplayLogMonitor(Monitor):
    """
    Logs what the DTAs receive at every synchronisation: one row per SYNC
    event and DTA with the number of active DTs, of new measurements and of
    new observable labels (also per class), and the size of the local data set.
    Written to replay_log-seed_<seed>.csv when the simulation ends.

    It is also a minimal template for new monitors: react to the events in
    on_event and read the data from simulator.state.last_updates.
    """

    def __init__(self, simulator: Simulator, filename: str | None = None) -> None:
        super().__init__(simulator)
        self._filename = filename or f'replay_log-seed_{simulator.seed}.csv'
        self._rows: list[dict] = []

    def on_event(self, event: Event) -> None:
        if event.event_type != 'SYNC':
            return

        updates_by_dta: dict[str, list] = {dta_id: [] for dta_id in self._simulator.dta_ids}
        for dt_id, update in self._simulator.state.last_updates.items():
            updates_by_dta[self._simulator.dta_id_for_dt(dt_id)].append(update)

        label_column = self._simulator.config.label_column
        for dta_id, updates in updates_by_dta.items():
            dta = self._simulator.dta(dta_id)
            label_counts = {name: 0 for name in CLASS_NAMES}
            new_labels = [update.labels[label_column].to_numpy(dtype=str) for update in updates if not update.labels.empty]
            if new_labels:
                names, counts = np.unique(np.concatenate(new_labels), return_counts=True)
                for name, count in zip(names, counts, strict=True):
                    label_counts[str(name)] = label_counts.get(str(name), 0) + int(count)
            self._rows.append({
                'time': event.time,
                'dta_id': dta_id,
                'active_dts': len(dta.active_dts),
                'registered_dts': len(dta.registered_dts),
                'synced_dts': sum(1 for update in updates if not update.measurements.empty),
                'new_measurements': sum(len(update.measurements) for update in updates),
                'new_labels': sum(len(update.labels) for update in updates),
                'new_lab_tests': sum(len(update.lab_tests) for update in updates),
                **{f'new_labels_{name}': count for name, count in label_counts.items()},
                'total_measurements': dta.measurement_count,
            })

    def on_finish(self) -> None:
        output_dir = self._simulator.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self._rows).to_csv(output_dir / self._filename, index=False)
