"""
Access to the per-patient labeled files built by preprocess.py
(T1DiabetesGranada/split-labeled/<Patient_ID>.csv).
"""
import glob
from pathlib import Path

import pandas as pd

CLASS_NAMES = ('hypo', 'normal', 'hyper')
DEFAULT_LABEL_COLUMN = 'target_any_within_t'


def _parse_timestamps(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df['Measurement_date'] + ' ' + df['Measurement_time'])


def load_patients(data_folder: str) -> tuple[list[dict], pd.Timestamp, pd.Timestamp]:
    """
    Time range of every patient file in data_folder, without keeping the data
    in memory (each DT loads its own file when it is created).
    Returns the patients and the global first and last measurement times.
    """
    patients = []
    for path in sorted(glob.glob(f'{data_folder}/*.csv')):
        df = pd.read_csv(
            path,
            usecols=['Patient_ID', 'Measurement_date', 'Measurement_time'],
            dtype=str,
        )
        if df.empty:
            continue
        timestamps = _parse_timestamps(df)
        patients.append({
            'patient_id': str(df['Patient_ID'].iloc[0]),
            'path': path,
            'min_time': timestamps.min(),
            'max_time': timestamps.max(),
        })
    if not patients:
        raise FileNotFoundError(f'No patient files found in {Path(data_folder).resolve()}')
    global_min = min(patient['min_time'] for patient in patients)
    global_max = max(patient['max_time'] for patient in patients)
    return patients, global_min, global_max


def load_patient_data(
    path: str,
    label_column: str = DEFAULT_LABEL_COLUMN,
    label_horizon_steps: int = 0,
    label_horizon: pd.Timedelta | None = None,
) -> pd.DataFrame:
    """
    Measurements of one patient in temporal order, with columns:
        timestamp, Measurement, <label_column>, label_observed_at

    label_observed_at is when the label of a row can be known. A label that
    looks label_horizon_steps rows ahead is known once those rows have been
    acquired, at the time of the row label_horizon_steps positions later (NaT
    if it does not exist). A label on a time window (label_horizon, e.g. 60
    min) is known at the end of the window, timestamp + label_horizon.
    """
    df = pd.read_csv(
        path,
        usecols=['Measurement_date', 'Measurement_time', 'Measurement', label_column],
        dtype={'Measurement_date': str, 'Measurement_time': str},
    )
    df['timestamp'] = _parse_timestamps(df)
    df = (
        df.dropna(subset=['timestamp', 'Measurement'])
        .sort_values('timestamp', kind='stable')
        .reset_index(drop=True)
    )
    if label_horizon is not None:
        df['label_observed_at'] = df['timestamp'] + label_horizon
    elif label_horizon_steps > 0:
        df['label_observed_at'] = df['timestamp'].shift(-label_horizon_steps)
    else:
        df['label_observed_at'] = df['timestamp']
    return df[['timestamp', 'Measurement', label_column, 'label_observed_at']]
