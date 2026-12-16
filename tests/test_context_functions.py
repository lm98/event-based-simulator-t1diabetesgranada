"""
Context functions kappa: what each condition shows, that no condition sees
past the decision time, the tools of the Digital Interface and the knowledge
that reaches the context.
"""
import json
import re
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from tests import _path  # noqa: F401

from augmentations import OracleAugmentation
from claims import ForecastClaim, MetricClaim
from clinical_context import HBA1C, PatientContext
from context_functions import KAPPAS, ContextSettings, build_context_function
from detectors import count_episodes, find_episodes
from DT import DTUpdate
from model_set import ModelSet, Storage
from shadowing import AugmentationOutput, ShadowingFunction, ShadowingSettings
from SimulationConfig import load_config
from windows import glycemic_metrics

T0 = pd.Timestamp('2020-01-01 00:00')
NOW = T0 + pd.Timedelta(days=3)
LOOKBACK = pd.Timedelta(days=2)
HORIZON = pd.Timedelta(minutes=60)


def series(days: int = 4, seed: int = 0) -> pd.DataFrame:
    times = pd.date_range(T0 + pd.Timedelta(minutes=15), T0 + pd.Timedelta(days=days), freq='15min')
    rng = np.random.default_rng(seed)
    hours = times.hour.to_numpy() + times.minute.to_numpy() / 60
    values = 150 + 60 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 25, len(times))
    values[(hours >= 2) & (hours < 3)] = 55
    return pd.DataFrame({'timestamp': times, 'Measurement': np.clip(np.round(values), 40, 500)})


def patient_context() -> PatientContext:
    labs = pd.DataFrame({
        'available_at': [T0 + pd.Timedelta(hours=23), NOW + pd.Timedelta(days=1)],
        'Reception_date': ['2020-01-01', '2020-01-04'],
        'Name': [HBA1C, 'Creatinine'],
        'Value': [7.1, 0.8],
        'Unit': ['%', 'mg/dL'],
        'valid': [True, True],
    })
    diagnoses = pd.DataFrame({'Code': ['250.01'], 'Description': ['Type 1 diabetes']})
    return PatientContext('P', 'F', 1990, diagnoses, labs)


def twin(verification: bool = True, received_until: pd.Timestamp = NOW + pd.Timedelta(hours=2)):
    """A DT whose model has received the readings up to received_until."""
    context = patient_context()
    model, storage = ModelSet(context), Storage()
    sigma = ShadowingFunction('P', model, storage, ShadowingSettings(verification=verification))
    data = series()
    received = data[data['timestamp'] <= received_until]
    labs = context.lab_tests[context.lab_tests['available_at'] <= received_until]
    sigma.on_physical(DTUpdate('P', received_until, received, pd.DataFrame(), labs))
    return SimpleNamespace(dt_id='P', model_set=model, storage=storage, shadowing=sigma), data


def kappa(name: str, **settings):
    return build_context_function(ContextSettings(kappa=name, **settings), LOOKBACK, HORIZON)


class ContextFunctionTest(unittest.TestCase):

    def test_no_condition_sees_past_the_decision_time(self):
        dt, data = twin()
        later = data[data['timestamp'] > NOW]['timestamp']
        self.assertGreater(len(later), 0)
        for name in KAPPAS:
            text = kappa(name).build(dt, NOW).text()
            self.assertNotIn('Creatinine', text, name)
            for time in later:
                self.assertNotIn(f'{time:%Y-%m-%d %H:%M}', text, name)
        raw = kappa('raw').build(dt, NOW).text()
        self.assertIn(f'{NOW:%Y-%m-%d} ({NOW:%a}): 00:00 ', raw)
        self.assertNotIn(f'{NOW:%Y-%m-%d} ({NOW:%a}): 00:00 {data["Measurement"].iloc[-1]:g}, 00:15', raw)
        tools = kappa('tools').build(dt, NOW).tools
        readings = json.loads(tools.call('get_readings', {'start': '6h', 'end': '2099-01-01 00:00'}))
        self.assertEqual(pd.Timestamp(readings[-1][0]), NOW)
        self.assertNotIn('Creatinine', tools.call('get_lab_tests'))

    def test_raw_serializes_every_reading_of_the_lookback_and_nothing_derived(self):
        dt, data = twin()
        text = kappa('raw', derived_knowledge=False).build(dt, NOW).text()
        window = data[(data['timestamp'] > NOW - LOOKBACK) & (data['timestamp'] <= NOW)]
        day_lines = [line for line in text.splitlines() if re.match(r'^\d{4}-\d{2}-\d{2} \(', line)]
        serialized = sum(line.count(',') + 1 for line in day_lines if 'no readings' not in line)
        self.assertEqual(serialized, len(window))
        for derived in ('mean', 'TIR', 'Episodes', 'profile', 'prediction'):
            self.assertNotIn(derived, text)
        self.assertIn(f'{HBA1C}, 7.1, %', text)

    def test_state_shows_the_metrics_of_the_model(self):
        dt, data = twin()
        context = kappa('state').build(dt, NOW)
        window = data[(data['timestamp'] > NOW - LOOKBACK) & (data['timestamp'] <= NOW)]
        metrics = glycemic_metrics(window['Measurement'])
        self.assertIn(f'| {metrics.readings} |', context.text())
        self.assertIn(f'| {round(100 * metrics.time_in_range, 1):g} |', context.text())
        self.assertIn('(0 min ago)', context.text())
        self.assertEqual([s.name for s in context.sections], ['header', 'current', 'metrics', 'clinical', 'derived_knowledge'])

    def test_features_list_episodes_but_never_pattern_verdicts(self):
        dt, data = twin()
        context = kappa('features', derived_knowledge=False).build(dt, NOW)
        names = [section.name for section in context.sections]
        self.assertEqual(names[3:], ['episodes_hypo_l1', 'episodes_hyper_l2', 'hourly_profile', 'daily_summary', 'prediction', 'clinical'])
        hypo = next(section for section in context.sections if section.name == 'episodes_hypo_l1')
        window = data[(data['timestamp'] > NOW - LOOKBACK) & (data['timestamp'] <= NOW)]
        times = window['timestamp'].to_numpy(dtype='datetime64[ns]')
        expected = count_episodes(times, window['Measurement'].to_numpy(dtype=float), 'hypo_l1')
        self.assertEqual(len(hypo.body.splitlines()) - 2, expected)
        for verdict in ('nocturnal', 'dawn', 'consistent', 'present', 'absent'):
            self.assertNotIn(verdict, context.text())

    def test_slow_context_is_factor_b(self):
        dt, _ = twin()
        for name in KAPPAS:
            context = kappa(name, slow_context=False).build(dt, NOW)
            self.assertNotIn('Clinical context', context.text())
            self.assertNotIn(HBA1C, context.text())
            if context.tools is not None:
                self.assertNotIn('get_lab_tests', context.tools.names)
                self.assertNotIn('get_patient_profile', context.tools.names)

    def test_tools_return_errors_to_the_agent(self):
        dt, _ = twin()
        tools = kappa('tools').build(dt, NOW).tools
        self.assertNotIn('predict_glucose', tools.names)
        self.assertIn('error', json.loads(tools.call('predict_glucose')))
        self.assertIn('error', json.loads(tools.call('get_readings', {'start': '5D'})))
        self.assertIn('error', json.loads(tools.call('get_readings', '{"start": ')))
        self.assertIn('error', json.loads(tools.call('get_episodes', {'kind': 'hypo_l3'})))
        self.assertIn('error', json.loads(tools.call('get_metrics', {'window': '1D'})))
        self.assertEqual(len(json.loads(tools.call('get_readings', '{"start": "1h"}'))), 4)
        self.assertEqual([call.ok for call in tools.calls], [False] * 5 + [True])
        json.dumps(tools.schemas())

        with_predictor = kappa('tools_predictor').build(dt, NOW).tools
        prediction = json.loads(with_predictor.call('predict_glucose'))
        self.assertEqual(prediction['horizon_min'], 60)
        self.assertEqual(prediction['made_at'], f'{NOW:%Y-%m-%d %H:%M}')

    def test_digest_depends_on_what_is_shown(self):
        dt, _ = twin()
        digests = {name: kappa(name).build(dt, NOW).digest for name in KAPPAS}
        self.assertEqual(len(set(digests.values())), len(KAPPAS))
        self.assertEqual(kappa('state').build(dt, NOW).digest, digests['state'])
        self.assertNotEqual(kappa('state', slow_context=False).build(dt, NOW).digest, digests['state'])


class KnowledgeInContextTest(unittest.TestCase):

    def emit(self, dt, time, *claims):
        dt.shadowing.on_augmentation(AugmentationOutput(
            output_id=f'o-{time:%d%H}', augmentation_id='test', model='m', time=time, text='free text of the augmentation', claims=claims,
        ))

    def test_status_window_and_provenance(self):
        dt, _ = twin(received_until=NOW)
        day1 = T0 + pd.Timedelta(days=1)
        self.emit(dt, day1, MetricClaim(T0, day1, metric='mean', value=10))
        self.emit(dt, NOW, MetricClaim(NOW - pd.Timedelta(hours=6), NOW, metric='mean', value=1), ForecastClaim(NOW, NOW + HORIZON))
        dt.shadowing.on_augmentation(AugmentationOutput(
            output_id='o-true', augmentation_id='oracle', model='m', time=NOW, text='',
            claims=tuple(OracleAugmentation(ShadowingSettings(lookback='1D')).claims(kappa('state').build(dt, NOW))[:1]),
        ))
        text = kappa('state').build(dt, NOW).text()
        self.assertIn('[pending] hypo expected', text)
        self.assertIn('[verified] time_in_range', text)
        self.assertNotIn('free text', text)
        self.assertNotIn('= 1 in', text)
        self.assertNotIn('[pending]', kappa('state', show_pending=False).build(dt, NOW).text())
        self.assertIn('(none)', kappa('state', knowledge_window='1h').build(dt, NOW - pd.Timedelta(minutes=1)).text())

        tools = kappa('tools').build(dt, NOW)
        self.assertEqual(tools.exposed_item_ids(), ())
        listed = json.loads(tools.tools.call('get_derived_knowledge', {'status': 'pending'}))
        self.assertEqual([item['status'] for item in listed], ['pending'])
        self.assertEqual(tools.exposed_item_ids(), (listed[0]['id'],))

    def test_without_verification_false_items_are_shown_unchecked(self):
        dt, _ = twin(verification=False, received_until=NOW)
        self.emit(dt, NOW, MetricClaim(NOW - pd.Timedelta(hours=6), NOW, metric='mean', value=1))
        text = kappa('features').build(dt, NOW).text()
        self.assertIn('[unchecked] mean = 1 in', text)
        tools = kappa('tools').build(dt, NOW).tools
        schema = next(s for s in tools.schemas() if s['function']['name'] == 'get_derived_knowledge')
        self.assertEqual(schema['function']['parameters']['properties']['status']['enum'], ['unchecked'])

    def test_max_knowledge_items_keeps_the_most_recent(self):
        dt, _ = twin(received_until=NOW)
        for hours in range(10):
            time = NOW - pd.Timedelta(hours=10 - hours)
            self.emit(dt, time, MetricClaim(time - pd.Timedelta(hours=6), time, metric='time_below_70', value=0.5, relation='<='))
        context = kappa('state', max_knowledge_items=3).build(dt, NOW)
        self.assertEqual(len(context.knowledge), 3)
        self.assertEqual(context.knowledge[-1][0].provenance.emitted_at, NOW - pd.Timedelta(hours=1))
        self.assertEqual(len(kappa('state', max_knowledge_items=0).build(dt, NOW).knowledge), 0)


class EpisodesAndConfigTest(unittest.TestCase):

    def test_find_episodes_agrees_with_count_episodes(self):
        data = series(days=4, seed=7)
        times = data['timestamp'].to_numpy(dtype='datetime64[ns]')
        values = data['Measurement'].to_numpy(dtype=float)
        times[100:] += np.timedelta64(2, 'h')
        for event in ('hypo_l1', 'hypo_l2', 'hyper_l1', 'hyper_l2'):
            episodes = find_episodes(times, values, event)
            self.assertEqual(len(episodes), count_episodes(times, values, event))
            if event == 'hypo_l1':
                self.assertEqual(sum(episode.readings for episode in episodes), int((values < 70).sum()))
                self.assertTrue(all(episode.extreme < 70 for episode in episodes))

    def test_context_table_and_overrides(self):
        config = load_config(overrides=['shadowing={context={kappa="raw", slow_context=false}}'])
        self.assertEqual(config.shadowing.context.kappa, 'raw')
        self.assertFalse(config.shadowing.context.slow_context)
        merged = load_config('configs/shadowing-synthetic.toml', ['shadowing={context={kappa="tools"}}'])
        self.assertEqual(merged.shadowing.context.kappa, 'tools')
        self.assertEqual(merged.shadowing.augmentations, ['oracle', 'faulty'])
        with self.assertRaises(ValueError):
            load_config(overrides=['shadowing={context={kappa="prompt"}}'])
        with self.assertRaises(ValueError):
            load_config(overrides=['shadowing={context={window="1D"}}'])


if __name__ == '__main__':
    unittest.main()
