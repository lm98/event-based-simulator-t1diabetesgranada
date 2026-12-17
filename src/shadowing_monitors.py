"""
Monitors that drive and log the extended shadowing:

- DecisionPointScheduler schedules the AUGMENTATION events (priority 3, after
  the synchronisation of the same instant): at each decision point every
  augmentation runs on every active DT with enough data, through the context
  function of the [shadowing.context] table, and its output is applied to the DT as an e_AUG;
- ShadowingLogMonitor closes the deferred verification at the end of the
  replay and writes one row per claim, one per augmentation output and the
  reliability R_t of each augmentation over time.
"""
import json
import time as wallclock

import pandas as pd

from augmentations import Augmentation, build_context
from context_functions import ContextFunction
from simulator import PRIORITY_AUGMENTATION, Event, Monitor, Simulator

AUGMENTATION = 'AUGMENTATION'


def first_decision(start: pd.Timestamp, interval: pd.Timedelta, offset: pd.Timedelta) -> pd.Timestamp:
    """First time at or after start that is offset past a multiple of interval."""
    first = start.floor(interval) + offset
    return first if first >= start else first + interval


class DecisionPointScheduler(Monitor):

    def __init__(self, simulator: Simulator, augmentations: list[Augmentation], context_function: ContextFunction | None = None):
        super().__init__(simulator)
        settings = simulator.config.shadowing
        if settings is None:
            raise ValueError('DecisionPointScheduler requires shadowing settings')
        self._augmentations = augmentations
        self._context_function = context_function or build_context(settings)
        self._interval = pd.Timedelta(settings.decision_interval)
        self._offset = pd.Timedelta(settings.decision_offset)
        self._warmup = pd.Timedelta(settings.warmup)
        simulator.register_handler(AUGMENTATION, self._handle)

    def on_start(self) -> None:
        self._schedule(first_decision(self._simulator.starting_time, self._interval, self._offset))

    def _schedule(self, time: pd.Timestamp) -> None:
        self._simulator.schedule_event(Event(time=time, priority=PRIORITY_AUGMENTATION, event_type=AUGMENTATION))

    def eligible_dts(self, time: pd.Timestamp) -> list:
        dts = self._simulator.dts
        return [
            dts[dt_id] for dt_id in sorted(self._simulator.state.active_patients)
            if dts[dt_id].shadowing is not None and time - dts[dt_id].activated_at >= self._warmup
        ]

    def _handle(self, event: Event) -> None:
        for dt in self.eligible_dts(event.time):
            for augmentation in self._augmentations:
                context = self._context_function.build(dt, event.time)
                started = wallclock.perf_counter()
                output = augmentation.run(context)
                latency = wallclock.perf_counter() - started
                output.cost.setdefault('latency_s', round(latency, 6))
                output.cost.setdefault('kappa', context.kappa)
                output.cost.setdefault('context_chars', len(context.text()))
                if context.tools is not None:
                    output.cost.setdefault('tool_calls', len(context.tools.calls))
                dt.shadow(output)
        self._schedule(event.time + self._interval)


def _json(value) -> str:
    return json.dumps(value, default=str, sort_keys=True)


class ShadowingLogMonitor(Monitor):

    def __init__(self, simulator: Simulator):
        super().__init__(simulator)
        self.claims = pd.DataFrame()
        self.outputs = pd.DataFrame()
        self.reliability = pd.DataFrame()

    def on_finish(self) -> None:
        end = self._simulator.ending_time
        dts = [dt for dt in self._simulator.dts.values() if dt.shadowing is not None]
        for dt in dts:
            dt.shadowing.finalize(end)

        verification = self._simulator.config.shadowing.verification
        claim_rows, output_rows = [], []
        for dt in dts:
            for item in dt.model_set.knowledge.all_items:
                claim = item.claim
                last = item.history[-1]
                claim_rows.append({
                    'dt_id': dt.dt_id,
                    'item_id': item.item_id,
                    'augmentation_id': item.provenance.augmentation_id,
                    'model': item.provenance.model,
                    'output_id': item.provenance.output_id,
                    'claim_type': claim.type_name,
                    'category': item.category,
                    'emitted_at': item.provenance.emitted_at,
                    'window_start': getattr(claim, 'start', None),
                    'window_end': getattr(claim, 'end', None),
                    'claim': _json(claim.to_dict()),
                    'source': item.meta.get('source'),
                    'injected_fault': item.meta.get('injected_fault', False),
                    'immediate_status': item.history[0].status.value,
                    'status': item.status.value,
                    'reason': last.reason,
                    'evidence': _json(last.evidence),
                    'resolved_at': item.resolved_at,
                    'verification': verification,
                    'in_model_from': item.in_model_from,
                    'in_model_until': item.in_model_until,
                    'context_items': len(item.provenance.context_item_ids),
                })
            for record in dt.storage.records:
                if record.event_type == 'e_AUG':
                    output_rows.append({
                        'dt_id': dt.dt_id,
                        'time': record.time,
                        'output_id': record.data['output_id'],
                        'augmentation_id': record.data['augmentation_id'],
                        'claims': record.data['claims'],
                        'unbacked_numbers': len(record.data['unbacked_numbers']),
                        'cost': _json(record.data['cost']),
                        'details': _json(record.data.get('details', {})),
                    })
        self.claims = pd.DataFrame(claim_rows)
        self.outputs = pd.DataFrame(output_rows)
        self.reliability = self._reliability_over_time()

        output_dir = self._simulator.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        seed = self._simulator.seed
        self.claims.to_csv(output_dir / f'claims-seed_{seed}.csv', index=False)
        self.outputs.to_csv(output_dir / f'augmentation_outputs-seed_{seed}.csv', index=False)
        self.reliability.to_csv(output_dir / f'reliability-seed_{seed}.csv', index=False)

    def _reliability_over_time(self) -> pd.DataFrame:
        """Cumulative R_t of each augmentation, by day, over every DT."""
        if self.claims.empty:
            return pd.DataFrame(columns=['augmentation_id', 'day', 'decided', 'verified', 'reliability'])
        decided = self.claims[self.claims['status'].isin(['verified', 'rejected'])].copy()
        if decided.empty:
            return pd.DataFrame(columns=['augmentation_id', 'day', 'decided', 'verified', 'reliability'])
        decided['day'] = pd.to_datetime(decided['resolved_at']).dt.floor('D')
        decided['verified'] = decided['status'] == 'verified'
        daily = decided.groupby(['augmentation_id', 'day'])['verified'].agg(decided='size', verified='sum').reset_index()
        daily[['decided', 'verified']] = daily.groupby('augmentation_id')[['decided', 'verified']].cumsum()
        daily['reliability'] = daily['verified'] / daily['decided']
        return daily
