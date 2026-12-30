"""
E2, nocturnal hypoglycemia risk judged in the evening: decision offset,
window forecasts with a probability, the baselines and their features, the
logistic fit, the metrics, and an end-to-end replay with fit and evaluation.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests import _path  # noqa: F401

from augmentations import WindowForecastAugmentation, build_augmentations
from claims import ForecastClaim, Status, describe
from e2_evaluate import augmentation_summary, auroc, average_precision, ece, evaluate, night_table, threshold_for_alarm_rate, threshold_for_sensitivity, _claims, _outputs
from main import build_simulator, prepare_output_dir
from model_set import ModelSet, Storage
from nocturnal import (
    EVENING_FEATURES,
    HistoricalFrequencyPredictor,
    LogisticModel,
    LogisticPredictor,
    fit_logistic,
    is_development,
    night_features,
    past_nights,
)
from preprocess import label_split_files, split_measurements
from shadowing import ShadowingFunction, ShadowingSettings
from shadowing_monitors import DecisionPointScheduler, ShadowingLogMonitor, first_decision
from SimulationConfig import experiment_folder_name, load_config
from synthetic import SyntheticConfig, generate_cohort
from tests.test_shadowing import output, readings, update

T0 = pd.Timestamp('2020-01-01 00:00')
NIGHTS_WITH_HYPO = {1, 3}


def three_nights() -> pd.DataFrame:
    """Four days of 15-min readings at 120 mg/dL, with a 60 mg/dL reading at 03:00 of the nights in NIGHTS_WITH_HYPO."""
    frame = readings([120.0] * (4 * 96))
    for night in NIGHTS_WITH_HYPO:
        frame.loc[frame['timestamp'] == T0 + pd.Timedelta(days=night, hours=3), 'Measurement'] = 60.0
    return frame


class DecisionOffsetTest(unittest.TestCase):

    def test_first_decision(self):
        day, offset = pd.Timedelta(days=1), pd.Timedelta(hours=22)
        self.assertEqual(first_decision(pd.Timestamp('2020-01-01 08:13'), day, offset), pd.Timestamp('2020-01-01 22:00'))
        self.assertEqual(first_decision(pd.Timestamp('2020-01-01 22:30'), day, offset), pd.Timestamp('2020-01-02 22:00'))
        self.assertEqual(first_decision(pd.Timestamp('2020-01-01 08:13'), day, pd.Timedelta(0)), pd.Timestamp('2020-01-02 00:00'))
        self.assertEqual(first_decision(pd.Timestamp('2020-01-01 00:00'), day, pd.Timedelta(0)), pd.Timestamp('2020-01-01 00:00'))

    def test_settings_validation(self):
        ShadowingSettings(decision_offset='22h').validate()
        for values in ({'decision_offset': '25h'}, {'decision_offset': '22h', 'forecast_window': ['20h', '30h']},
                       {'forecast_window': ['30h', '24h']}, {'forecast_window': ['24h']}, {'history_min_nights': 0}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ShadowingSettings(**values).validate()


class WindowForecastClaimTest(unittest.TestCase):

    def test_probability_is_validated_and_described(self):
        night = (T0 + pd.Timedelta(days=1), T0 + pd.Timedelta(days=1, hours=6))
        claim = ForecastClaim(*night, probability=0.35, expected=False)
        self.assertIn('p = 0.35', describe(claim))
        self.assertIsNone(ForecastClaim(*night).probability)
        with self.assertRaises(ValueError):
            ForecastClaim(*night, probability=1.2)

    def test_future_window_stays_pending_until_the_night_is_observed(self):
        model, storage = ModelSet(None), Storage()
        sigma = ShadowingFunction('P', model, storage, ShadowingSettings())
        evening = T0 + pd.Timedelta(hours=22)
        sigma.on_physical(update(readings([120.0] * 88), evening))
        claim = ForecastClaim(T0 + pd.Timedelta(days=1), T0 + pd.Timedelta(days=1, hours=6), expected=True, probability=0.7)
        outcome = sigma.on_augmentation(output(evening, claim))
        self.assertEqual([status for _, status in outcome.verdicts], [Status.PENDING])
        sigma.on_physical(update(readings([120.0] * 32, start=evening), evening + pd.Timedelta(hours=8)))
        item = model.knowledge.all_items[0]
        self.assertEqual(item.status, Status.REJECTED)
        self.assertEqual(item.history[-1].reason, 'false_alarm')


class BaselineTest(unittest.TestCase):

    def setUp(self):
        self.model = ModelSet(None)
        self.now = T0 + pd.Timedelta(days=3, hours=22)
        frame = three_nights()
        self.model.glycemic.update(frame[frame['timestamp'] <= self.now], self.now)
        self.night = (T0 + pd.Timedelta(days=4), T0 + pd.Timedelta(days=4, hours=6))

    def test_past_nights_count_observed_hypos(self):
        history = past_nights(self.model.observed_view(), self.now, *self.night, pd.Timedelta(days=14), 0.7)
        self.assertEqual((history.nights, history.with_hypo), (4, 2))
        self.assertAlmostEqual(history.rate, 3 / 6)
        short = past_nights(self.model.observed_view(), self.now, *self.night, pd.Timedelta(hours=23), 0.7)
        self.assertEqual((short.nights, short.with_hypo), (1, 1))

    def test_evening_features(self):
        features = night_features(self.model.observed_view(), self.now, *self.night, pd.Timedelta(days=14), 0.7)
        self.assertEqual(set(EVENING_FEATURES) | {'history_nights', 'hba1c'}, set(features))
        self.assertEqual(features['glucose_now'], 120.0)
        self.assertEqual(features['day_min'], 120.0)
        self.assertEqual(features['day_hypo_episodes'], 0)
        self.assertIsNone(features['hba1c'])

    def test_historical_frequency_abstains_with_few_nights(self):
        features = {'history_nights': 3, 'history_rate': 0.6}
        self.assertIsNone(HistoricalFrequencyPredictor('h', min_nights=5).predict(features))
        self.assertEqual(HistoricalFrequencyPredictor('h', min_nights=3).predict(features).probability, 0.6)

    def test_augmentation_emits_one_claim_on_the_coming_night(self):
        settings = ShadowingSettings(decision_offset='22h', history_min_nights=2)
        augmentation = WindowForecastAugmentation(settings, HistoricalFrequencyPredictor('history_14d', 2))
        context = type('Context', (), {'time': self.now, 'view': self.model.observed_view(), 'dt_id': 'P', 'digest': '',
                                        'exposed_item_ids': lambda self: ()})()
        result = augmentation.run(context)
        (claim,) = result.claims
        self.assertEqual((claim.start, claim.end), self.night)
        self.assertEqual((claim.probability, claim.expected), (0.5, True))
        self.assertEqual(result.details['features']['history_nights'], 4)


class LogisticTest(unittest.TestCase):

    def test_fit_recovers_the_direction_of_the_effects(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(2000, 2))
        y = (rng.random(2000) < 1 / (1 + np.exp(-(2 * x[:, 0] - x[:, 1])))).astype(float)
        model = fit_logistic(x, y, ('a', 'b'), l2=0.1)
        self.assertGreater(model.coef[0], 1.5)
        self.assertLess(model.coef[1], -0.5)

    def test_missing_features_take_the_mean_and_survive_a_round_trip(self):
        x = np.array([[0.0, 1.0], [2.0, np.nan], [4.0, 3.0], [6.0, 5.0]])
        model = fit_logistic(x, np.array([0.0, 0.0, 1.0, 1.0]), ('a', 'b'))
        self.assertEqual(model.meta['missing'], {'a': 0, 'b': 1})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.json'
            model.save(path)
            loaded = LogisticModel.load(path)
        prediction = LogisticPredictor(loaded).predict({'a': 3.0, 'b': None})
        self.assertAlmostEqual(prediction.probability, loaded.probability({'a': 3.0, 'b': 3.0}))
        self.assertEqual(prediction.details, {'imputed': ['b']})

    def test_split_is_stable_and_near_the_fraction(self):
        patients = [f'P{index}' for index in range(2000)]
        dev = [patient for patient in patients if is_development(patient, 0, 0.3)]
        self.assertAlmostEqual(len(dev) / len(patients), 0.3, delta=0.03)
        self.assertEqual(dev, [patient for patient in patients if is_development(patient, 0, 0.3)])


class MetricsTest(unittest.TestCase):

    def test_ranking_metrics(self):
        y = np.array([True, False, True, False])
        self.assertEqual(auroc(y, np.array([0.9, 0.1, 0.8, 0.2])), 1.0)
        self.assertEqual(auroc(y, np.array([0.5, 0.5, 0.5, 0.5])), 0.5)
        self.assertAlmostEqual(average_precision(y, np.array([0.9, 0.8, 0.7, 0.1])), (1 + 2 / 3) / 2)
        self.assertTrue(np.isnan(auroc(np.array([True, True]), np.array([0.1, 0.2]))))

    def test_calibration_and_thresholds(self):
        y = np.array([True, False, True, False, False])
        p = np.array([0.9, 0.6, 0.4, 0.2, 0.1])
        self.assertAlmostEqual(ece(np.array([True, False]), np.array([1.0, 0.0])), 0.0)
        self.assertEqual(threshold_for_sensitivity(y, p, 1.0), 0.4)
        self.assertEqual(threshold_for_sensitivity(y, p, 0.5), 0.9)
        self.assertEqual(threshold_for_alarm_rate(p, 0.4), 0.6)


class NocturnalReplayTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        dataset = root / 'synthetic'
        generate_cohort(dataset, SyntheticConfig(patients=12, min_days=30, max_days=40, seed=5))
        patient_ids = split_measurements(dataset / 'original' / 'Glucose_measurements.csv', dataset / 'split')
        label_split_files(dataset / 'split', dataset / 'split-labeled', patient_ids)
        cls.config = load_config(overrides=[
            f'data_folder="{dataset / "split-labeled"}"', f'data_export_path="{root / "results"}"',
            f'clinical_data_folder="{dataset / "original"}"',
            'number_of_hospitals=1', 'iid=true', 'sync_interval="1h"', 'overwrite=true',
            'label_column="target_any_within_60min"', 'label_horizon="60min"',
            'shadowing={augmentations=["history_14d", "history_all"], decision_offset="22h", warmup="7D", context={kappa="state"}}',
        ])
        folder = experiment_folder_name(cls.config)
        cls.run_dir = Path(cls.config.data_export_path) / folder
        prepare_output_dir(cls.run_dir, overwrite=True)
        simulator = build_simulator(0, folder, cls.config)
        DecisionPointScheduler(simulator, build_augmentations(cls.config.shadowing, 0))
        cls.log = ShadowingLogMonitor(simulator)
        simulator.start()

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_one_forecast_per_evening_on_the_coming_night(self):
        claims = self.log.claims
        emitted = pd.to_datetime(claims['emitted_at'])
        self.assertTrue(((emitted.dt.hour == 22) & (emitted.dt.minute == 0)).all())
        start, end = pd.to_datetime(claims['window_start']), pd.to_datetime(claims['window_end'])
        self.assertTrue((start == emitted.dt.normalize() + pd.Timedelta(days=1)).all())
        self.assertTrue((end - start == pd.Timedelta(hours=6)).all())
        self.assertFalse(claims.duplicated(['dt_id', 'augmentation_id', 'emitted_at']).any())
        self.assertFalse((claims['status'] == 'pending').any())

    def test_methods_agree_on_the_outcome_of_a_night(self):
        decided = self.log.claims[self.log.claims['status'].isin(['verified', 'rejected'])].copy()
        decided['observed'] = decided['evidence'].map(lambda evidence: json.loads(evidence)['observed'])
        self.assertTrue((decided.groupby(['dt_id', 'window_start'])['observed'].nunique() == 1).all())

    def test_fit_and_evaluate(self):
        claims, outputs = _claims(self.run_dir, 0), _outputs(self.run_dir, 0)
        table = night_table(claims, outputs)
        self.assertEqual(len(table), len(outputs[['dt_id', 'window_start']].drop_duplicates()))
        metrics, thresholds, summary = evaluate(table, ['history_14d', 'history_all'], 'history_14d', 0, 0.3, 20, 0)
        self.assertEqual(set(metrics['method']), {'history_14d', 'history_all'})
        self.assertEqual(len(thresholds), 6)
        self.assertGreater(summary['test_nights'], 0)
        self.assertTrue(metrics['auroc'].between(0, 1).all())
        augmentations = augmentation_summary(self.run_dir, 0).set_index('augmentation_id')
        self.assertLessEqual(augmentations.loc['history_all', 'abstained'], augmentations.loc['history_14d', 'abstained'])
        self.assertIn('mean_latency_s', augmentations.columns)
