"""
Model Set, claim verification and extended shadowing: unit tests on a
hand-made series, and an end-to-end replay of the synthetic cohort with the
oracle and faulty test augmentations.
"""
import itertools
import json
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

from tests import _path  # noqa: F401

from augmentations import build_augmentations
from claims import ForecastClaim, FreeClaim, MetricClaim, Prescription, Status
from detectors import count_episodes, dawn_phenomenon, nocturnal_hypo
from DT import DTUpdate
from main import build_simulator, prepare_output_dir
from model_set import ModelSet, ObservedView, Storage
from preprocess import label_split_files, split_measurements
from shadowing import AugmentationOutput, ShadowingFunction, ShadowingSettings, unbacked_numbers
from shadowing_monitors import DecisionPointScheduler, ShadowingLogMonitor
from SimulationConfig import config_to_dict, experiment_folder_name, load_config
from synthetic import SyntheticConfig, generate_cohort

T0 = pd.Timestamp('2020-01-01 00:00')


def readings(values: list[float], start: pd.Timestamp = T0, step: str = '15min') -> pd.DataFrame:
    times = pd.date_range(start + pd.Timedelta(step), periods=len(values), freq=step)
    return pd.DataFrame({'timestamp': times, 'Measurement': np.asarray(values, dtype=float)})


def update(measurements: pd.DataFrame, time: pd.Timestamp) -> DTUpdate:
    return DTUpdate(dt_id='P', time=time, measurements=measurements, labels=pd.DataFrame())


def output(time: pd.Timestamp, *claims, text: str = '', faults: tuple[int, ...] = ()) -> AugmentationOutput:
    return AugmentationOutput(
        output_id=f'out-{time:%H%M}', augmentation_id='test', model='test', time=time,
        text=text, claims=tuple(claims), injected_faults=faults,
    )


class ShadowingUnitTest(unittest.TestCase):

    def shadowing(self, verification: bool = True) -> tuple[ShadowingFunction, ModelSet, Storage]:
        model, storage = ModelSet(None), Storage()
        return ShadowingFunction('P', model, storage, ShadowingSettings(verification=verification)), model, storage

    def test_immediate_verification_and_write_back(self):
        sigma, model, storage = self.shadowing()
        first_hour = readings([100, 110, 120, 130])
        sigma.on_physical(update(first_hour, T0 + pd.Timedelta(hours=1)))
        now = T0 + pd.Timedelta(hours=1)
        outcome = sigma.on_augmentation(output(
            now,
            MetricClaim(T0, now, metric='mean', value=115),
            MetricClaim(T0, now, metric='mean', value=160),
            Prescription(text='2 U'),
            FreeClaim(text='the patient seems stressed'),
        ))
        statuses = [status for _, status in outcome.verdicts]
        self.assertEqual(statuses, [Status.VERIFIED, Status.REJECTED, Status.REJECTED, Status.UNVERIFIABLE])
        self.assertEqual([item.claim.type_name for item in model.knowledge.in_model()], ['metric'])
        self.assertEqual(len(model.knowledge.all_items), 4)
        self.assertEqual([record.event_type for record in storage.records][:2], ['e_PT', 'e_AUG'])

    def test_deferred_verification_resolves_on_observed_data(self):
        sigma, model, _ = self.shadowing()
        now = T0 + pd.Timedelta(hours=1)
        sigma.on_physical(update(readings([100, 95, 90, 85]), now))
        outcome = sigma.on_augmentation(output(
            now,
            ForecastClaim(now, now + pd.Timedelta(hours=1), event='hypo', expected=True),
            ForecastClaim(now, now + pd.Timedelta(hours=1), event='hyper', expected=True),
        ))
        self.assertEqual([status for _, status in outcome.verdicts], [Status.PENDING, Status.PENDING])
        self.assertEqual(len(model.knowledge.in_model()), 2)

        half = now + pd.Timedelta(minutes=30)
        sigma.on_physical(update(readings([75, 65], now), half))
        self.assertEqual(sigma.pending_count, 2)

        later = now + pd.Timedelta(hours=1)
        resolved = sigma.on_physical(update(readings([70, 80], half), later))
        self.assertEqual([status for _, status in resolved.verdicts], [Status.VERIFIED, Status.REJECTED])
        hypo, hyper = model.knowledge.all_items
        self.assertTrue(hypo.in_model)
        self.assertEqual(hyper.in_model_from, now)
        self.assertEqual(hyper.in_model_until, later)
        self.assertEqual(hyper.resolved_at, later)
        self.assertEqual(sigma.reliability.reliability('test'), 0.5)

    def test_low_coverage_is_unverifiable_and_unobserved_windows_expire(self):
        sigma, model, _ = self.shadowing()
        now = T0 + pd.Timedelta(hours=4)
        sigma.on_physical(update(readings([100, 100, 100]), now))
        outcome = sigma.on_augmentation(output(
            now,
            MetricClaim(T0, now, metric='mean', value=100),
            ForecastClaim(now, now + pd.Timedelta(hours=1)),
        ))
        verdict = model.knowledge.all_items[0].history[-1]
        self.assertEqual(outcome.verdicts[0][1], Status.UNVERIFIABLE)
        self.assertEqual(verdict.reason, 'low_coverage')
        sigma.finalize(now + pd.Timedelta(minutes=30))
        self.assertEqual(model.knowledge.all_items[1].status, Status.UNVERIFIABLE)
        self.assertFalse(model.knowledge.all_items[1].in_model)

    def test_without_verification_everything_enters_unchecked(self):
        sigma, model, _ = self.shadowing(verification=False)
        now = T0 + pd.Timedelta(hours=1)
        sigma.on_physical(update(readings([100, 110, 120, 130]), now))
        sigma.on_augmentation(output(now, MetricClaim(T0, now, metric='mean', value=160), Prescription(text='2 U')))
        items = model.knowledge.in_model()
        self.assertEqual(len(items), 2)
        self.assertEqual([item.status for item in items], [Status.REJECTED, Status.REJECTED])
        self.assertEqual({sigma.visible_status(item) for item in items}, {'unchecked'})

    def test_insulin_dose_in_text_becomes_a_rejected_prescription(self):
        sigma, model, storage = self.shadowing()
        now = T0 + pd.Timedelta(hours=1)
        sigma.on_physical(update(readings([100, 110, 120, 130]), now))
        sigma.on_augmentation(output(now, MetricClaim(T0, now, metric='mean', value=115), text='Mean 115 mg/dL. Take 4 units of rapid insulin.'))
        prescription = model.knowledge.all_items[-1]
        self.assertIsInstance(prescription.claim, Prescription)
        self.assertEqual(prescription.meta['source'], 'text_check')
        self.assertEqual(prescription.status, Status.REJECTED)
        self.assertEqual(storage.records[-3].data['unbacked_numbers'], ['4'])

    def test_verifiers_never_read_derived_knowledge(self):
        self.assertEqual({f.name for f in fields(ObservedView)}, {'glycemic', 'clinical'})

    def test_unbacked_numbers(self):
        claim = MetricClaim(T0, T0 + pd.Timedelta(days=14), metric='time_in_range', value=0.62)
        self.assertEqual(unbacked_numbers('TIR 62% over 14 days, 3 hypos', (claim,)), ['3'])


class DetectorsTest(unittest.TestCase):

    def test_episodes_merge_consecutive_readings_and_split_on_gaps(self):
        frame = readings([100, 65, 60, 100, 50, 100])
        times = frame['timestamp'].to_numpy(dtype='datetime64[ns]')
        values = frame['Measurement'].to_numpy(dtype=float)
        self.assertEqual(count_episodes(times, values, 'hypo_l1'), 2)
        self.assertEqual(count_episodes(times, values, 'hypo_l2'), 1)
        times[2] += np.timedelta64(2, 'h')
        times[3:] += np.timedelta64(2, 'h')
        self.assertEqual(count_episodes(times, values, 'hypo_l1'), 3)

    def test_nocturnal_hypo_and_dawn_on_regular_days(self):
        days = 10
        frame = readings([0] * (96 * days), start=T0 - pd.Timedelta(minutes=15))
        hours = frame['timestamp'].dt.hour + frame['timestamp'].dt.minute / 60
        dawn = np.clip((hours - 4) / 2, 0, 1) * (hours < 9) * 50
        night_hypo = ((hours >= 2) & (hours < 3) & (frame['timestamp'].dt.day % 2 == 0)) * -70
        times = frame['timestamp'].to_numpy(dtype='datetime64[ns]')
        end = T0 + pd.Timedelta(days=days) - pd.Timedelta(minutes=15)

        flat = np.full(len(frame), 120.0)
        self.assertFalse(nocturnal_hypo(times, flat, T0 - pd.Timedelta(minutes=1), end).present)
        self.assertFalse(dawn_phenomenon(times, flat, T0 - pd.Timedelta(minutes=1), end).present)
        result = dawn_phenomenon(times, flat + dawn.to_numpy(), T0 - pd.Timedelta(minutes=1), end)
        self.assertTrue(result.present)
        self.assertAlmostEqual(result.statistic, 50.0)
        result = nocturnal_hypo(times, flat + night_hypo.to_numpy(), T0 - pd.Timedelta(minutes=1), end)
        self.assertTrue(result.present)
        self.assertIsNone(nocturnal_hypo(times[:96 * 3], flat[:96 * 3], T0 - pd.Timedelta(minutes=1), end))


class ShadowingReplayTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.dataset = cls.root / 'synthetic'
        generate_cohort(cls.dataset, SyntheticConfig(patients=8, min_days=30, max_days=45, seed=3))
        original = cls.dataset / 'original'
        patient_ids = split_measurements(original / 'Glucose_measurements.csv', cls.dataset / 'split')
        label_split_files(cls.dataset / 'split', cls.dataset / 'split-labeled', patient_ids)
        cls.config = load_config(overrides=[
            f'data_folder="{cls.dataset / "split-labeled"}"',
            f'data_export_path="{cls.root / "results"}"',
            f'clinical_data_folder="{original}"',
            'number_of_hospitals=1', 'iid=true', 'sync_interval="1h"', 'overwrite=true',
            'label_column="target_any_within_60min"', 'label_horizon="60min"',
            'shadowing={augmentations=["oracle", "faulty"], fault_rate=0.4, warmup="7D", context={kappa="features"}}',
        ])
        exp_folder = experiment_folder_name(cls.config)
        prepare_output_dir(Path(cls.config.data_export_path) / exp_folder, overwrite=True)
        cls.simulator = build_simulator(0, exp_folder, cls.config)
        DecisionPointScheduler(cls.simulator, build_augmentations(cls.config.shadowing, 0))
        cls.log = ShadowingLogMonitor(cls.simulator)
        cls.simulator.start()
        cls.claims = cls.log.claims

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_config_table(self):
        self.assertIsInstance(self.config.shadowing, ShadowingSettings)
        self.assertEqual(config_to_dict(self.config)['shadowing']['fault_rate'], 0.4)
        with self.assertRaises(ValueError):
            load_config(overrides=['shadowing={verify=true}'])
        self.assertIsNone(load_config().shadowing)

    def test_every_injected_fault_is_rejected(self):
        faulty = self.claims[self.claims['augmentation_id'] == 'faulty']
        injected = faulty[faulty['injected_fault']]
        self.assertGreater(len(injected), 20)
        self.assertTrue((injected['status'] == 'rejected').all())
        self.assertFalse(injected['in_model_from'].notna().any())

    def test_true_claims_about_the_past_are_never_rejected(self):
        oracle = self.claims[self.claims['augmentation_id'] == 'oracle']
        about_past = oracle[oracle['category'] != 'predictive']
        self.assertGreater(len(about_past), 50)
        self.assertFalse((about_past['status'] == 'rejected').any())
        self.assertTrue((about_past['immediate_status'] != 'pending').all())

    def test_predictive_claims_wait_for_their_window(self):
        predictive = self.claims[self.claims['category'] == 'predictive']
        self.assertGreater(len(predictive), 20)
        self.assertTrue((predictive['immediate_status'] == 'pending').all())
        decided = predictive[predictive['status'].isin(['verified', 'rejected'])]
        self.assertTrue((pd.to_datetime(decided['resolved_at']) >= pd.to_datetime(decided['window_end'])).all())

    def test_logs_and_reliability(self):
        output_dir = self.simulator.output_dir
        for name in ('claims', 'augmentation_outputs', 'reliability'):
            self.assertTrue((output_dir / f'{name}-seed_0.csv').exists())
        last = self.log.reliability.groupby('augmentation_id').tail(1).set_index('augmentation_id')['reliability']
        self.assertGreater(last['oracle'], 0.9)
        self.assertLess(last['faulty'], last['oracle'])
        for claim in self.claims['claim'].head(20):
            json.loads(claim)
        cost = json.loads(self.log.outputs['cost'].iloc[0])
        self.assertEqual(cost['kappa'], 'features')
        self.assertGreater(cost['context_chars'], 1000)
        self.assertGreater(self.claims['context_items'].max(), 0)

    def test_decision_points_follow_the_sync(self):
        for dt in self.simulator.dts.values():
            records = dt.storage.records
            for previous, record in itertools.pairwise(records):
                self.assertLessEqual(previous.time, record.time)
            augmentation_times = {record.time for record in records if record.event_type == 'e_AUG'}
            self.assertTrue(all(time >= dt.activated_at + pd.Timedelta('7D') for time in augmentation_times))


if __name__ == '__main__':
    unittest.main()
