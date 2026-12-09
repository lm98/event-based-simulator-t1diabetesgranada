"""
Synthetic cohort, slow clinical context and time-window labels, end to end:
synthetic.py -> preprocess.py -> replay with clinical_data_folder.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests import _path  # noqa: F401

from clinical_context import BIOCHEMICAL_UNITS, HBA1C, load_clinical_context, select_patients
from main import build_simulator, prepare_output_dir
from preprocess import label_split_files, split_measurements
from simulator import Event, Monitor
from SimulationConfig import experiment_folder_name, load_config
from synthetic import SyntheticConfig, generate_cohort
from windows import coverage, future_window_labels, glycemic_metrics


class UpdateRecorder(Monitor):

    def __init__(self, simulator):
        super().__init__(simulator)
        self.lab_tests = []
        self.labels = []

    def on_event(self, event: Event) -> None:
        if event.event_type != 'SYNC':
            return
        for dt_id, update in self._simulator.state.last_updates.items():
            self.lab_tests.append(update.lab_tests.assign(dt_id=dt_id, received_at=event.time))
            self.labels.append(update.labels.assign(dt_id=dt_id, received_at=event.time))


class SyntheticCohortTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.dataset = cls.root / 'synthetic'
        generate_cohort(cls.dataset, SyntheticConfig(patients=12, min_days=15, max_days=40, seed=1))
        cls.original = cls.dataset / 'original'
        patient_ids = split_measurements(cls.original / 'Glucose_measurements.csv', cls.dataset / 'split')
        label_split_files(cls.dataset / 'split', cls.dataset / 'split-labeled', patient_ids)
        cls.glucose = pd.read_csv(cls.original / 'Glucose_measurements.csv')
        cls.context = load_clinical_context(cls.original)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_schema_and_irregularities(self):
        info = pd.read_csv(self.original / 'Patient_info.csv')
        self.assertEqual(len(info.columns), 11)
        self.assertEqual(list(pd.read_csv(self.original / 'Diagnostics.csv').columns), ['Patient_ID', 'Code', 'Description'])
        self.assertTrue(self.glucose['Measurement'].between(40, 500).all())
        timestamps = pd.to_datetime(self.glucose['Measurement_date'] + ' ' + self.glucose['Measurement_time'])
        gaps = timestamps.groupby(self.glucose['Patient_ID']).diff().dropna()
        self.assertGreater((gaps < pd.Timedelta(minutes=14)).mean(), 0.02)
        self.assertGreater((gaps > pd.Timedelta(minutes=17)).sum(), 0)
        counts = info.set_index('Patient_ID')['Number_of_measurements']
        self.assertTrue(counts.equals(self.glucose.groupby('Patient_ID').size().reindex(counts.index)))

    def test_lab_tests_have_units_and_end_of_day_availability(self):
        labs = self.context.lab_tests
        self.assertTrue(labs['Name'].isin(list(BIOCHEMICAL_UNITS)).all())
        self.assertEqual(labs.loc[labs['Name'] == HBA1C, 'Unit'].unique().tolist(), ['%'])
        self.assertTrue((labs['available_at'] - pd.to_datetime(labs['Reception_date']) == pd.Timedelta('23:59:59')).all())

    def test_patient_selection(self):
        everyone = select_patients(self.context)
        selected = select_patients(self.context, min_days_with_measures=20, require_diagnoses=True, require_hba1c=True)
        self.assertLessEqual(set(selected), set(everyone))
        info = self.context.patients.loc[selected]
        self.assertTrue((info['Number_of_days_with_measures'] >= 20).all())
        self.assertTrue((info['Number_of_diagnostics'] > 0).all())
        self.assertTrue(set(selected) <= set(self.context.lab_tests.loc[self.context.lab_tests['Name'] == HBA1C, 'Patient_ID']))

    def test_replay_with_clinical_context_and_time_labels(self):
        config = load_config(overrides=[
            f'data_folder="{self.dataset / "split-labeled"}"',
            f'data_export_path="{self.root / "results"}"',
            f'clinical_data_folder="{self.original}"',
            'number_of_hospitals=1', 'iid=true', 'sync_interval="1h"', 'overwrite=true',
            'label_column="target_any_within_60min"', 'label_horizon="60min"',
            'require_lab_tests=true',
        ])
        exp_folder = experiment_folder_name(config)
        prepare_output_dir(Path(config.data_export_path) / exp_folder, overwrite=True)
        simulator = build_simulator(0, exp_folder, config)
        recorder = UpdateRecorder(simulator)
        simulator.start()

        labs = pd.concat(recorder.lab_tests, ignore_index=True)
        self.assertFalse(labs.empty)
        self.assertTrue((labs['available_at'] <= labs['received_at']).all())
        self.assertFalse(labs.duplicated(['dt_id', 'available_at', 'Name']).any())

        labels = pd.concat(recorder.labels, ignore_index=True)
        delay = labels['received_at'] - labels['timestamp']
        self.assertTrue((delay >= pd.Timedelta(minutes=60)).all())
        self.assertTrue((delay < pd.Timedelta(minutes=120)).all())
        for dt in simulator.dts.values():
            self.assertEqual(dt.context.patient_id, dt.dt_id)
            self.assertTrue(dt.context.diagnoses.columns.tolist() == ['Code', 'Description'])

    def test_selection_requires_clinical_data(self):
        with self.assertRaises(ValueError):
            load_config(overrides=['require_hba1c=true'])


class WindowsTest(unittest.TestCase):

    def test_time_labels_ignore_extra_scans_and_gaps(self):
        timestamps = pd.Series(pd.to_datetime([
            '2020-01-01 00:00', '2020-01-01 00:05', '2020-01-01 00:10', '2020-01-01 00:15',
            '2020-01-01 00:20', '2020-01-01 03:00', '2020-01-01 03:15', '2020-01-01 03:30',
            '2020-01-01 04:00', '2020-01-01 05:00',
        ]))
        values = pd.Series([100, 100, 100, 100, 100, 60, 100, 100, 100, 100])
        labels = future_window_labels(timestamps, values, pd.Timedelta(minutes=60))
        self.assertEqual(labels['target_any'].iloc[0], 'normal')
        self.assertEqual(labels['coverage'].iloc[0], 0.5)
        self.assertEqual(labels['future_readings'].iloc[4], 0)
        self.assertTrue(pd.isna(labels['target_any'].iloc[4]))
        self.assertEqual(labels['target_any'].iloc[5], 'normal')
        self.assertTrue(pd.isna(labels['target_any'].iloc[-1]))

        three_hours = future_window_labels(timestamps, values, pd.Timedelta(hours=3))
        self.assertEqual(three_hours['target_any'].iloc[1], 'hypo')

    def test_coverage_and_metrics(self):
        measurements = pd.DataFrame({
            'timestamp': pd.date_range('2020-01-01 00:15', periods=4, freq='15min'),
            'Measurement': [40, 60, 150, 260],
        })
        self.assertEqual(coverage(measurements, pd.Timestamp('2020-01-01'), pd.Timestamp('2020-01-01 01:00')), 1.0)
        self.assertEqual(coverage(measurements, pd.Timestamp('2020-01-01'), pd.Timestamp('2020-01-01 02:00')), 0.5)
        metrics = glycemic_metrics(measurements['Measurement'])
        self.assertEqual(metrics.censored_low, 1)
        self.assertEqual(metrics.time_below_54, 0.25)
        self.assertEqual(metrics.time_below_70, 0.5)
        self.assertEqual(metrics.time_above_250, 0.25)
        self.assertAlmostEqual(metrics.gmi, 3.31 + 0.02392 * np.mean([40, 60, 150, 260]))
        self.assertIsNone(glycemic_metrics([]))


if __name__ == '__main__':
    unittest.main()
